"""GLACIER outputs compared against references captured on the dgl 2.1 stack.

The references under ``tests/references/glacier`` were produced before dgl was
removed (see ``docs/adr/0001-remove-dgl-glacier-first.md``) and cannot be
regenerated afterwards. ``tests/references/glacier/README.md`` explains how
they were captured. Spectra are predicted through ``ms-pred glacier predict``.
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from click.testing import CliRunner
from rdkit import Chem

torch = pytest.importorskip("torch")

from ms_pred.cli import main
from ms_pred.common import PredSpecDB, inchikey_from_smiles
from ms_pred.glacier.dataset import TreeProcessor
from ms_pred.nn_utils import random_walk_pe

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

# PredSpecDB stores m/z as float32 (spacing 6e-5 near m/z 1000), so a stored m/z can land
# on the other side of a 4-decimal rounding boundary. Predicted m/z within this distance of
# a reference m/z count as that reference peak.
MZ_TOLERANCE = 2e-4

# The references hold every predicted peak; keep them all instead of the top 100.
SPARSE_K = 100_000

# Near-tied breakpoint scores (e.g. on symmetric atoms) let ~1e-7 float noise from a
# different torch build or BLAS kernel swap a few selected fragments, so exact per-peak
# parity holds only on the capture stack. On torch 2.15 the lowest cosine is 0.997.
MIN_COSINE = 0.99

_rwpe = np.load(REFERENCE_DIR / "rwpe.npz")
_RWPE_CASES = [(str(smi), _rwpe[f"pe_{i:03d}"]) for i, smi in enumerate(_rwpe["smiles"])]

_molecules = pd.read_csv(REFERENCE_DIR / "molecules.tsv", sep="\t")
_peaks = pd.read_csv(REFERENCE_DIR / "spectra.tsv", sep="\t", float_precision="round_trip").groupby("name")
_SPECTRA_CASES = [
    (row, _peaks.get_group(row.name).set_index("mz")["intensity"]) for row in _molecules.itertuples(index=False)
]


@pytest.fixture(scope="module", params=["cpu", pytest.param("gpu", marks=pytest.mark.gpu)])
def massspecgym_predictions(request, tmp_path_factory):
    if not CHECKPOINT.exists():
        pytest.skip(f"GLACIER MassSpecGym checkpoint not found at {CHECKPOINT}")
    if request.param == "gpu" and not torch.cuda.is_available():
        pytest.skip("CUDA not available on this host")
    workdir = tmp_path_factory.mktemp(f"glacier_predict_{request.param}")
    labels = workdir / "labels.tsv"
    pd.DataFrame({
        "spec": _molecules["name"],
        "smiles": _molecules["smiles"],
        "ionization": _molecules["adduct"],
        "instrument": _molecules["instrument"],
        "collision_energies": [str([ce]) for ce in _molecules["collision_energy"]],
    }).to_csv(labels, sep="\t", index=False)

    # Fragment selection flips on ~1e-7 float noise, and the CPU thread count alone
    # produces that much (up to 1.4 intensity difference with the default thread count).
    # The references were captured single-threaded, so predict single-threaded to stay close.
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        result = CliRunner().invoke(main, [
            "glacier", "predict", "--checkpoint", str(CHECKPOINT), "--labels", str(labels),
            "--save-dir", str(workdir), "--num-cpu-workers", "0", "--sparse-k", str(SPARSE_K),
            "--gpu" if request.param == "gpu" else "--no-gpu",
        ])
    finally:
        torch.set_num_threads(threads)
    assert result.exit_code == 0, result.output
    db = PredSpecDB(workdir / "preds.hdf5", mode="r")
    yield db
    db.close()


@pytest.mark.slow
@pytest.mark.parametrize("molecule,expected", _SPECTRA_CASES, ids=[row.name for row, _ in _SPECTRA_CASES])
def test_massspecgym_checkpoint_predicts_reference_spectrum(massspecgym_predictions, molecule, expected):
    spec = massspecgym_predictions.read(
        f"pred_{molecule.name}", molecule.collision_energy, f"ikey {inchikey_from_smiles(molecule.smiles)}"
    )
    masses = spec.masses.astype(np.float64)
    ref_mz = expected.index.to_numpy()
    nearest = ref_mz[np.abs(masses[:, None] - ref_mz[None, :]).argmin(axis=1)]
    mz = np.where(np.abs(masses - nearest) <= MZ_TOLERANCE, nearest, np.round(masses, MZ_DECIMALS))
    predicted = pd.Series(spec.intens).groupby(mz).sum()
    predicted = predicted[predicted >= INTENSITY_FLOOR]  # stored references omit these too

    mz_union = predicted.index.union(expected.index)
    pred_vec = predicted.reindex(mz_union, fill_value=0.0).to_numpy()
    ref_vec = expected.reindex(mz_union, fill_value=0.0).to_numpy()
    cosine = pred_vec @ ref_vec / (np.linalg.norm(pred_vec) * np.linalg.norm(ref_vec))
    assert cosine >= MIN_COSINE


@pytest.mark.parametrize("smiles,expected", _RWPE_CASES, ids=[smi for smi, _ in _RWPE_CASES])
def test_graphormer_input_random_walk_pe_matches_dgl_reference(smiles, expected):
    processor = TreeProcessor(pe_embed_k=PE_K)
    x = processor.create_graphormer_input(Chem.MolFromSmiles(smiles))["x"]
    np.testing.assert_allclose(x[:, -PE_K:].numpy(), expected, rtol=0, atol=1e-6)


@pytest.mark.parametrize("smiles,expected", _RWPE_CASES, ids=[smi for smi, _ in _RWPE_CASES])
def test_random_walk_pe_with_zero_steps_returns_the_one_step_dgl_column(smiles, expected):
    # The dgl-era implementation emits one column for k=0, and ICEBERG models are sized for it.
    adj = Chem.rdmolops.GetAdjacencyMatrix(Chem.MolFromSmiles(smiles), useBO=True)
    src, dst = np.nonzero(adj)
    pe = random_walk_pe(
        torch.from_numpy(src),
        torch.from_numpy(dst),
        num_nodes=adj.shape[0],
        k=0,
        edge_weight=torch.tensor(adj[(src, dst)], dtype=torch.float32),
    )
    np.testing.assert_allclose(pe.numpy(), expected[:, :1], rtol=0, atol=1e-6)
