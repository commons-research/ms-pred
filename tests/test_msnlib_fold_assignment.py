"""Fold assignment of the MSnLib dataset builder: stratified, rebalanced towards 80/10/10, largest cluster in train.

Two levels. The fold assignment function is driven with synthetic cluster inputs (a few thousand molecules in
many small clusters, or one giant cluster), because producing that through real MCES would take hours. The
giant-cluster case is also driven through the builder command on a small table of real molecules, where
MCES is cheap: twenty n-alkanes chain into one cluster that holds more than 80% of the molecules.
"""
import importlib.util
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "data_scripts" / "create_msnlib_dataset.py"


@pytest.fixture(scope="module")
def builder():
    spec = importlib.util.spec_from_file_location("create_msnlib_dataset", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def synthetic_clusters(seed=1, n_clusters=1500):
    """Cluster id per molecule (many small clusters, one slightly larger) and a stratification label per molecule."""
    rng = np.random.default_rng(seed)
    sizes = rng.integers(1, 6, n_clusters)
    sizes[0] = 40
    clusters = np.repeat(np.arange(n_clusters), sizes)
    strata = rng.choice(np.array(["[M+H]+/positive/1", "[M+H]+/positive/3", "[M-H]-/negative/1", "[M+Na]+/positive/2"],
                                 dtype=object), len(clusters), p=[0.6, 0.3, 0.1, 0.0])
    # a rare stratum of 30 molecules, in 30 different clusters
    strata[np.cumsum(sizes)[np.arange(100, 400, 10)] - 1] = "[M+Na]+/positive/2"
    return clusters, strata


def shares(folds):
    return {fold: float(np.mean(folds == fold)) for fold in ("train", "val", "test")}


def test_many_small_clusters_land_near_80_10_10(builder):
    clusters, strata = synthetic_clusters()
    got = shares(builder.assign_folds(clusters, strata, seed=0))
    assert got["train"] == pytest.approx(0.8, abs=0.03)
    assert got["val"] == pytest.approx(0.1, abs=0.03)
    assert got["test"] == pytest.approx(0.1, abs=0.03)


def test_a_cluster_is_never_split_across_folds(builder):
    clusters, strata = synthetic_clusters()
    folds = builder.assign_folds(clusters, strata, seed=0)
    for cluster in np.unique(clusters):
        assert len(set(folds[clusters == cluster])) == 1


def test_largest_cluster_is_always_in_train(builder):
    for seed in range(8):
        clusters, strata = synthetic_clusters(seed=seed)
        folds = builder.assign_folds(clusters, strata, seed=seed)
        assert set(folds[clusters == 0]) == {"train"}  # cluster 0 is the largest


def test_assignment_is_deterministic_for_a_seed_and_varies_with_it(builder):
    clusters, strata = synthetic_clusters()
    first = builder.assign_folds(clusters, strata, seed=3)
    assert (builder.assign_folds(clusters, strata, seed=3) == first).all()
    assert (builder.assign_folds(clusters, strata, seed=4) != first).any()


def test_rare_stratum_is_spread_over_validation_and_test(builder):
    clusters, strata = synthetic_clusters()
    for seed in range(5):
        folds = builder.assign_folds(clusters, strata, seed=seed)
        rare = strata == "[M+Na]+/positive/2"
        assert rare.sum() == 30
        # 10% of 30 is 3: stratification keeps both folds close to it (random cluster assignment would not)
        assert 2 <= (folds[rare] == "val").sum() <= 4
        assert 2 <= (folds[rare] == "test").sum() <= 4


def test_a_giant_cluster_above_80_percent_still_gives_a_valid_split(builder):
    sizes = [900] + [1] * 60 + [2] * 20  # 900 of 1000 molecules in one cluster
    clusters = np.repeat(np.arange(len(sizes)), sizes)
    strata = np.where(np.arange(len(clusters)) % 2, "[M+H]+/positive/1", "[M-H]-/negative/1")
    folds = builder.assign_folds(clusters, strata, seed=0)
    assert set(folds[clusters == 0]) == {"train"}
    got = shares(folds)
    assert got["train"] >= 0.9
    assert got["val"] > 0 and got["test"] > 0
    assert sum(got.values()) == pytest.approx(1.0)


def test_a_mid_sized_giant_cluster_leaves_validation_and_test_near_ten_percent(builder):
    sizes = [650] + [1] * 350  # the other 35% would give ~4% folds if cut in ten
    clusters = np.repeat(np.arange(len(sizes)), sizes)
    strata = np.where(np.arange(len(clusters)) % 3, "[M+H]+/positive/1", "[M-H]-/negative/1")
    got = shares(builder.assign_folds(clusters, strata, seed=0))
    assert got["val"] == pytest.approx(0.1, abs=0.03)
    assert got["test"] == pytest.approx(0.1, abs=0.03)


@pytest.mark.parametrize("sizes", [[5], [5, 1], [5, 1, 1], [3, 3]])
def test_tiny_inputs_still_split_whole_clusters(builder, sizes):
    clusters = np.repeat(np.arange(len(sizes)), sizes)
    folds = builder.assign_folds(clusters, np.array(["a"] * len(clusters)), seed=0)
    assert len(folds) == len(clusters)
    assert set(folds) <= {"train", "val", "test"}
    for cluster in range(len(sizes)):
        assert len(set(folds[clusters == cluster])) == 1


# ---- through the builder command, with real MCES --------------------------------------------------------

pytest.importorskip("myopic_mces")
pytest.importorskip("pulp")
from rdkit import Chem  # noqa: E402

OTHERS = {
    "caffeine": "Cn1cnc2c1c(=O)n(C)c(=O)n2C",
    "diazepam": "CN1C(=O)CN=C(c2ccccc2)c2cc(Cl)ccc12",
    "nicotine": "CN1CCCC1c1cccnc1",
}
ALKANES = {f"C{n}": "C" * n for n in range(10, 30)}  # 20 alkanes: one chain-linked MCES cluster


def giant_cluster_table():
    rows = []
    for name, smiles in {**ALKANES, **OTHERS}.items():
        for adduct, nce in (("[M+H]+", "30.0"), ("[M+H]+", "60.0")) if name in ALKANES else (("[M+H]+", "30.0"),):
            rows.append(dict(
                identifier=f"MSnLibID{len(rows) + 1:07d}", mzs="50.0,60.5", intensities="0.5,1.0", smiles=smiles,
                inchikey=Chem.MolToInchiKey(Chem.MolFromSmiles(smiles)), formula="C1", precursor_mz=100.5,
                adduct=adduct, instrument_type="Orbitrap", source_instrument="Orbitrap ID-X", collision_energy=nce,
                ionmode="positive", charge=1, mslevel=2, quality_chimeric="PASSED", spectype="SINGLE_BEST_SCAN",
                description="ENAMDISC"))
    return rows


@pytest.fixture(scope="module")
def giant_build(tmp_path_factory):
    root = tmp_path_factory.mktemp("giant")
    table = root / "msnlib_ms2.parquet"
    rows = giant_cluster_table()
    pd.DataFrame(rows).to_parquet(table)
    result = subprocess.run([sys.executable, str(SCRIPT), str(table), "--data-root", str(root), "--seed", "0"],
                            text=True, capture_output=True)
    assert result.returncode == 0, result.stderr
    labels = pd.read_csv(root / "msnlib" / "labels.tsv", sep="\t", dtype=str, keep_default_na=False)
    split = pd.read_csv(root / "msnlib" / "splits" / "mces10.tsv", sep="\t")
    return dict(root=root, dataset=root / "msnlib", stdout=result.stdout, labels=labels, split=split)


def test_giant_cluster_goes_to_train_and_every_fold_is_used(giant_build):
    labels, split = giant_build["labels"], giant_build["split"]
    fold_of = dict(zip(split["spec"], split["Fold_0"]))
    molecule_folds = {}
    for spec, key in zip(labels["spec"], labels["inchikey"]):
        molecule_folds.setdefault(key, set()).add(fold_of[spec])
    assert all(len(folds) == 1 for folds in molecule_folds.values())
    alkane_keys = {Chem.MolToInchiKey(Chem.MolFromSmiles(s)).split("-")[0] for s in ALKANES.values()}
    assert {fold for key in alkane_keys for fold in molecule_folds[key]} == {"train"}
    assert set(split["Fold_0"]) == {"train", "val", "test"}


def test_report_is_saved_with_the_dataset_and_shows_the_giant_cluster(giant_build):
    report = pd.read_csv(giant_build["dataset"] / "mces10_fold_report.tsv", sep="\t").set_index("fold")
    assert {"molecules", "molecule_share", "spectra", "spectra_share", "clusters", "largest_cluster_share"} \
        <= set(report.columns)
    assert list(report.index) == ["train", "val", "test", "all"]
    assert report.loc["all", "molecules"] == 23 and report.loc["all", "spectra"] == 43
    assert report.loc["all", "clusters"] == 4  # the alkane chain and three isolated molecules
    assert report.loc["val", "molecules"] == 1 and report.loc["test", "molecules"] == 1
    assert report.loc["train", "molecules"] == 21 and report.loc["train", "spectra"] == 41
    assert report.loc["train", "molecule_share"] == pytest.approx(21 / 23)
    assert report.loc["val", "spectra"] + report.loc["test", "spectra"] == 2
    assert report["largest_cluster_share"].iloc[0] == pytest.approx(20 / 23)
    assert report["largest_cluster_share"].iloc[0] > 0.8


def test_fold_proportions_are_printed(giant_build):
    out = giant_build["stdout"]
    assert "largest cluster" in out
    for fold in ("train", "val", "test"):
        assert fold in out
