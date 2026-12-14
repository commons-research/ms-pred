"""``data_scripts/dag/magma_coverage.py``: the share of labels spectra MAGMA left without a tree."""
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from ms_pred import common

SCRIPT = Path(__file__).resolve().parents[1] / "data_scripts" / "dag" / "magma_coverage.py"

#           spec  adduct     CEs        fold     has a tree
SPECTRA = [("A1", "[M+H]+", "['20.0']", "train", True),   # CE 20.0 -> tree key "A1_collision 20"
           ("A2", "[M+H]+", "['20']", "train", False),
           ("A3", "[M+H]+", "['30']", "train", False),
           ("A4", "[M-H]-", "['30']", "val", True),
           ("A5", "[M-H]-", "['30']", "val", False),
           ("A6", "[M+Na]+", "['40']", "test", False),
           ("A7", "[M+H]+", "['20', '40']", "test", True)]  # annotated: one of its energies has a tree


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    root = tmp_path_factory.mktemp("coverage")
    pd.DataFrame([dict(spec=spec, ionization=adduct, collision_energies=ces, smiles="C", instrument="Orbitrap")
                  for spec, adduct, ces, _, _ in SPECTRA]).to_csv(root / "labels.tsv", sep="\t", index=False)
    (root / "splits").mkdir()
    pd.DataFrame({"spec": [s[0] for s in SPECTRA], "Fold_0": [s[3] for s in SPECTRA]}).to_csv(
        root / "splits" / "mces10.tsv", sep="\t", index=False)
    (root / "magma_outputs").mkdir()
    trees = common.HDF5Dataset(root / "magma_outputs" / "magma_tree_with_inten.hdf5", mode="w")
    for key in ("A1_collision 20", "A4_collision 30", "A7_collision 40", "unrelated_collision 20"):
        trees.write_str(key, "{}")
    trees.close()
    return root


def coverage(dataset, *args):
    result = subprocess.run([sys.executable, str(SCRIPT), "--dataset-dir", str(dataset), "--split", "mces10", *args],
                            text=True, capture_output=True)
    assert result.returncode == 0, result.stderr
    return result


def rows(dataset, split="mces10"):
    table = pd.read_csv(dataset / "magma_outputs" / f"magma_coverage_{split}.tsv", sep="\t")
    return {(r.group, r.value): (r.spectra, r.annotated, r.unannotated, r.unannotated_share)
            for r in table.itertuples()}


def test_default_folds_report_unannotated_spectra_overall_per_polarity_and_per_adduct(dataset):
    result = coverage(dataset)
    assert rows(dataset) == {
        ("overall", "all"): (5, 2, 3, 0.6),
        ("polarity", "positive"): (3, 1, 2, pytest.approx(2 / 3)),
        ("polarity", "negative"): (2, 1, 1, 0.5),
        ("adduct", "[M+H]+"): (3, 1, 2, pytest.approx(2 / 3)),
        ("adduct", "[M-H]-"): (2, 1, 1, 0.5),
    }
    assert "3 of 5" in result.stdout


def test_folds_are_selectable(dataset):
    coverage(dataset, "--folds", "test")
    assert rows(dataset) == {
        ("overall", "all"): (2, 1, 1, 0.5),
        ("polarity", "positive"): (2, 1, 1, 0.5),
        ("adduct", "[M+H]+"): (1, 1, 0, 0.0),
        ("adduct", "[M+Na]+"): (1, 0, 1, 1.0),
    }
