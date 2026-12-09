"""Capture GLACIER reference outputs on the dgl 2.1 stack.

Run from the repository root with the ``cpu`` extra installed (torch 2.2.1, dgl 2.1.0):

    python tests/references/glacier/capture.py rwpe
    python tests/references/glacier/capture.py spectra --checkpoint weights/best.ckpt

Writes ``rwpe.npz``, ``molecules.tsv`` and ``spectra.tsv`` next to this file. They are
consumed by ``tests/test_glacier_references.py``; see ``README.md`` here for provenance.

It calls the dgl-based ``nn_utils.random_walk_pe`` and GLACIER code of commit c636997,
which this script must be run against; later commits replaced both.
"""
import argparse
import platform
import sys
from pathlib import Path

import dgl
import numpy as np
import pandas as pd
import torch
from rdkit import Chem

from ms_pred import nn_utils

OUT_DIR = Path(__file__).parent

# pe_embed_k of the MassSpecGym GLACIER checkpoint.
PE_K = 14

# Peaks are merged by m/z rounded to MZ_DECIMALS; merged peaks below INTENSITY_FLOOR
# are not stored. The test applies the same merge and floor.
MZ_DECIMALS = 4
INTENSITY_FLOOR = 1e-3

# Covers bond-order edge weights (single/double/triple/aromatic), a molecule that
# is a single isolated atom, and an isolated atom inside a multi-atom graph.
RWPE_SMILES = [
    "C",  # methane: one atom, no edges
    "CC",  # ethane
    "C=CC#N",  # acrylonitrile: single, double, triple bonds
    "c1ccccc1",  # benzene: aromatic (1.5) bonds
    "CC(=O)[O-].[Na+]",  # sodium acetate: isolated Na next to a connected fragment
    "Cn1cnc2c1c(=O)n(C)c(=O)n2C",  # caffeine: fused aromatic rings
    "CC(=O)Oc1ccccc1C(=O)O",  # aspirin
]

ADDUCT = "[M+H]+"

# (name, SMILES, collision energy, instrument); all predicted as ADDUCT.
SPECTRA_MOLECULES = [
    ("aspirin", "CC(=O)Oc1ccccc1C(=O)O", 20.0, "Orbitrap"),
    ("caffeine", "Cn1cnc2c1c(=O)n(C)c(=O)n2C", 30.0, "Orbitrap"),
    ("paracetamol", "CC(=O)Nc1ccc(O)cc1", 40.0, "Orbitrap"),
    ("ibuprofen", "CC(C)Cc1ccc(cc1)C(C)C(=O)O", 25.0, "QTOF"),
    ("glucose", "OC[C@H]1OC(O)[C@H](O)[C@@H](O)[C@@H]1O", 20.0, "Orbitrap"),
    ("tryptophan", "N[C@@H](Cc1c[nH]c2ccccc12)C(=O)O", 35.0, "Orbitrap"),
    ("nicotine", "CN1CCC[C@H]1c1cccnc1", 45.0, "QTOF"),
    ("diclofenac", "OC(=O)Cc1ccccc1Nc1c(Cl)cccc1Cl", 30.0, "Orbitrap"),
    ("chlorpromazine", "CN(C)CCCN1c2ccccc2Sc2ccc(Cl)cc21", 50.0, "Orbitrap"),
    ("fluoxetine", "CNCCC(Oc1ccc(cc1)C(F)(F)F)c1ccccc1", 20.0, "QTOF"),
    ("quercetin", "O=c1c(O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12", 40.0, "Orbitrap"),
    ("amp", "Nc1ncnc2c1ncn2[C@@H]1O[C@H](COP(=O)(O)O)[C@@H](O)[C@H]1O", 30.0, "Orbitrap"),
    ("sulfamethoxazole", "Cc1cc(NS(=O)(=O)c2ccc(N)cc2)no1", 35.0, "Orbitrap"),
    ("metformin", "CN(C)C(=N)NC(=N)N", 25.0, "Orbitrap"),
    ("testosterone", "C[C@]12CC[C@H]3[C@@H](CCC4=CC(=O)CC[C@@]34C)[C@@H]1CC[C@@H]2O", 30.0, "QTOF"),
    ("erlotinib", "COCCOc1cc2ncnc(Nc3cccc(c3)C#C)c2cc1OCCOC", 40.0, "Orbitrap"),
    ("bromhexine", "CN(C1CCCCC1)Cc1cc(Br)cc(Br)c1N", 30.0, "Orbitrap"),
    ("citric_acid", "OC(=O)CC(O)(CC(=O)O)C(=O)O", 15.0, "Orbitrap"),
    ("phenylalanine", "N[C@@H](Cc1ccccc1)C(=O)O", 60.0, "Orbitrap"),
    ("lidocaine", "CCN(CC)CC(=O)Nc1c(C)cccc1C", 20.0, "Orbitrap"),
]


def capture_rwpe() -> None:
    arrays = {"smiles": np.array(RWPE_SMILES)}
    for i, smi in enumerate(RWPE_SMILES):
        mol = Chem.RemoveHs(Chem.MolFromSmiles(smi))
        adj = Chem.rdmolops.GetAdjacencyMatrix(mol, useBO=True)
        src, dst = np.nonzero(adj)
        graph = dgl.graph((src, dst), num_nodes=adj.shape[0])
        graph.edata["e_ind"] = torch.tensor(adj[(src, dst)], dtype=torch.float32)
        pe = nn_utils.random_walk_pe(graph, k=PE_K, eweight_name="e_ind")
        arrays[f"pe_{i:03d}"] = pe.numpy()
    np.savez(OUT_DIR / "rwpe.npz", **arrays)


def capture_spectra(checkpoint: Path) -> None:
    from ms_pred.glacier.joint_model import JointModel

    model = JointModel.load_from_checkpoint(checkpoint, map_location="cpu")
    molecules, peaks = [], []
    for name, smi, ce, instrument in SPECTRA_MOLECULES:
        canonical = Chem.MolToSmiles(Chem.RemoveHs(Chem.MolFromSmiles(smi)))
        molecules.append((name, canonical, ADDUCT, instrument, ce))
        spec = model.predict_mol(canonical, ce, ADDUCT, "cpu", instrument=instrument)["spec"].numpy()
        merged = pd.Series(spec[:, 1]).groupby(np.round(spec[:, 0], MZ_DECIMALS)).sum()
        peaks.extend((name, mz, inten) for mz, inten in merged[merged >= INTENSITY_FLOOR].items())
    pd.DataFrame(molecules, columns=["name", "smiles", "adduct", "instrument", "collision_energy"]).to_csv(
        OUT_DIR / "molecules.tsv", sep="\t", index=False
    )
    pd.DataFrame(peaks, columns=["name", "mz", "intensity"]).to_csv(
        OUT_DIR / "spectra.tsv", sep="\t", index=False, float_format="%.17g"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("rwpe")
    spectra = sub.add_parser("spectra")
    spectra.add_argument("--checkpoint", type=Path, required=True)
    args = parser.parse_args()

    torch.set_num_threads(1)
    if args.command == "rwpe":
        capture_rwpe()
    else:
        capture_spectra(args.checkpoint)

    import pytorch_lightning
    import rdkit
    import torch_scatter

    print(f"python {sys.version.split()[0]} on {platform.platform()} ({platform.machine()})")
    print(
        f"torch {torch.__version__}, dgl {dgl.__version__}, torch_scatter {torch_scatter.__version__}, "
        f"pytorch_lightning {pytorch_lightning.__version__}, numpy {np.__version__}, rdkit {rdkit.__version__}"
    )


if __name__ == "__main__":
    main()
