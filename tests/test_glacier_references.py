"""GLACIER outputs compared against references captured on the dgl 2.1 stack.

The references under ``tests/references/glacier`` were produced before dgl was
removed (see ``docs/adr/0001-remove-dgl-glacier-first.md``) and cannot be
regenerated afterwards. ``tests/references/glacier/README.md`` explains how
they were captured.
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from rdkit import Chem

pytest.importorskip("torch")

from ms_pred.glacier.dataset import TreeProcessor

REFERENCE_DIR = Path(__file__).parent / "references" / "glacier"

# MassSpecGym GLACIER checkpoint; override the location with GLACIER_MASSSPECGYM_CHECKPOINT.
CHECKPOINT = Path(
    os.environ.get("GLACIER_MASSSPECGYM_CHECKPOINT", Path(__file__).parents[1] / "weights" / "best.ckpt")
)

# pe_embed_k of the MassSpecGym GLACIER checkpoint.
PE_K = 14

# Must match capture.py: peaks merged by rounded m/z, merged peaks below the floor not stored.
MZ_DECIMALS = 4
INTENSITY_FLOOR = 1e-3

_rwpe = np.load(REFERENCE_DIR / "rwpe.npz")
_RWPE_CASES = [(str(smi), _rwpe[f"pe_{i:03d}"]) for i, smi in enumerate(_rwpe["smiles"])]

_molecules = pd.read_csv(REFERENCE_DIR / "molecules.tsv", sep="\t")
_peaks = pd.read_csv(REFERENCE_DIR / "spectra.tsv", sep="\t", float_precision="round_trip").groupby("name")
_SPECTRA_CASES = [
    (row, _peaks.get_group(row.name).set_index("mz")["intensity"]) for row in _molecules.itertuples(index=False)
]


@pytest.fixture(scope="module")
def massspecgym_model():
    if not CHECKPOINT.exists():
        pytest.skip(f"GLACIER MassSpecGym checkpoint not found at {CHECKPOINT}")
    import torch

    from ms_pred.glacier.joint_model import JointModel

    # Fragment selection flips on ~1e-7 float noise, and the CPU thread count alone
    # produces that much (up to 1.4 intensity difference with the default thread count).
    # The references were captured single-threaded, so predict single-threaded.
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield JointModel.load_from_checkpoint(CHECKPOINT, map_location="cpu")
    torch.set_num_threads(threads)


@pytest.mark.slow
@pytest.mark.parametrize("molecule,expected", _SPECTRA_CASES, ids=[row.name for row, _ in _SPECTRA_CASES])
def test_massspecgym_checkpoint_predicts_reference_spectrum(massspecgym_model, molecule, expected):
    spec = massspecgym_model.predict_mol(
        molecule.smiles, float(molecule.collision_energy), molecule.adduct, "cpu", instrument=molecule.instrument
    )["spec"].numpy()
    predicted = pd.Series(spec[:, 1]).groupby(np.round(spec[:, 0], MZ_DECIMALS)).sum()

    # Peaks below the floor were not stored, so clip both sides to it: a peak that
    # sits just above the floor on one side and just below on the other still matches.
    mz_union = predicted.index.union(expected.index)
    np.testing.assert_allclose(
        predicted.reindex(mz_union, fill_value=0.0).clip(lower=INTENSITY_FLOOR).to_numpy(),
        expected.reindex(mz_union, fill_value=0.0).clip(lower=INTENSITY_FLOOR).to_numpy(),
        rtol=0,
        atol=1e-5,
    )


@pytest.mark.parametrize("smiles,expected", _RWPE_CASES, ids=[smi for smi, _ in _RWPE_CASES])
def test_graphormer_input_random_walk_pe_matches_dgl_reference(smiles, expected):
    processor = TreeProcessor(pe_embed_k=PE_K, root_encode="graphormer")
    x = processor.create_graphormer_input(Chem.MolFromSmiles(smiles))["x"]
    np.testing.assert_allclose(x[:, -PE_K:].numpy(), expected, rtol=0, atol=1e-6)
