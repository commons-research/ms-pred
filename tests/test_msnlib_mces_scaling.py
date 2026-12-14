"""Scaled MCES in the MSnLib dataset builder: resumable blocks, worker pool, timing sample.

Everything goes through the builder command on a small table of real molecules. The blocks persisted under
``<dataset>/mces_blocks`` are compared with MCES distances computed independently by the solver.
"""
import itertools
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("myopic_mces")
pytest.importorskip("pulp")
from rdkit import Chem  # noqa: E402

from ms_pred import common  # noqa: E402
from ms_pred.common.mces_utils import load_mces_solver  # noqa: E402

SCRIPT = Path(__file__).resolve().parents[1] / "data_scripts" / "create_msnlib_dataset.py"

# Closer than 10: caffeine/theophylline, ibuprofen/ibuprofen methyl ester, naphthalene/decane. All other pairs are >= 10.
SMILES = {
    "caffeine": "Cn1cnc2c1c(=O)n(C)c(=O)n2C",
    "theophylline": "Cn1c2nc[nH]c2c(=O)n(C)c1=O",
    "ibuprofen": "CC(C)Cc1ccc(cc1)C(C)C(=O)O",
    "ibuprofen_me": "CC(C)Cc1ccc(cc1)C(C)C(=O)OC",
    "naphthalene": "c1ccc2ccccc2c1",
    "decane": "CCCCCCCCCC",
    "glucose": "OCC1OC(O)C(O)C(O)C1O",
    "diazepam": "CN1C(=O)CN=C(c2ccccc2)c2cc(Cl)ccc12",
    "nicotine": "CN1CCCC1c1cccnc1",
    "alanine": "C[C@H](N)C(=O)O",
}
BLOCK_SIZE = "3"  # 10 molecules -> 4 chunks -> 10 blocks


def write_table(path):
    rows = []
    for number, smiles in enumerate(SMILES.values(), start=1):
        rows.append(dict(
            identifier=f"MSnLibID{number:07d}", mzs="50.0,60.5", intensities="0.5,1.0", smiles=smiles,
            inchikey=Chem.MolToInchiKey(Chem.MolFromSmiles(smiles)), formula="C1", precursor_mz=100.5,
            adduct="[M+H]+", instrument_type="Orbitrap", source_instrument="Orbitrap ID-X",
            collision_energy="30.0", ionmode="positive", charge=1, mslevel=2, quality_chimeric="PASSED",
            spectype="SINGLE_BEST_SCAN", description="ENAMDISC"))
    pd.DataFrame(rows).to_parquet(path)


def run_builder(table, root, *args, check=True):
    result = subprocess.run([sys.executable, str(SCRIPT), str(table), "--data-root", str(root), *args],
                            text=True, capture_output=True)
    if check:
        assert result.returncode == 0, result.stderr
    return result


@pytest.fixture(scope="module")
def table(tmp_path_factory):
    path = tmp_path_factory.mktemp("table") / "msnlib_ms2.parquet"
    write_table(path)
    return path


@pytest.fixture(scope="module")
def reference(tmp_path_factory, table):
    """An uninterrupted build with two workers, and the molecule order its block indices refer to."""
    root = tmp_path_factory.mktemp("reference")
    result = run_builder(table, root, "--workers", "2", "--block-size", BLOCK_SIZE)
    dataset = root / "msnlib"
    labels = pd.read_csv(dataset / "labels.tsv", sep="\t", dtype=str)
    molecules = labels.drop_duplicates("inchikey").sort_values("inchikey")["smiles"].tolist()
    return dict(root=root, dataset=dataset, molecules=molecules, stdout=result.stdout)


def split_of(dataset, name="mces10"):
    return pd.read_csv(dataset / "splits" / f"{name}.tsv", sep="\t").set_index("spec")["Fold_0"].to_dict()


def persisted_pairs(dataset):
    pairs = set()
    for block in sorted((dataset / "mces_blocks").glob("*.npz")):
        with np.load(block) as data:
            pairs |= {tuple(int(x) for x in pair) for pair in data["pairs"]}
    return pairs


def exact_distances(molecules):
    """Exact MCES distance of every pair, straight from the solver, indexed like the builder's blocks."""
    mces, solver = load_mces_solver()
    return {(i, j): mces(molecules[i], molecules[j], threshold=-1, solver=solver, solver_options=dict(msg=0))[1]
            for i, j in itertools.combinations(range(len(molecules)), 2)}


@pytest.fixture(scope="module")
def exact(reference):
    return exact_distances(reference["molecules"])


def test_persisted_blocks_hold_exactly_the_pairs_closer_than_10(reference, exact):
    expected = {pair for pair, distance in exact.items() if distance < 10}
    assert len(expected) == 3
    assert persisted_pairs(reference["dataset"]) == expected


def test_each_requested_worker_process_computes_blocks(reference):
    pids = set()
    for block in (reference["dataset"] / "mces_blocks").glob("*.npz"):
        with np.load(block) as data:
            pids.add(int(data["worker_pid"]))
    assert len(pids) == 2


def test_rerun_after_deleting_one_block_recomputes_only_that_block_and_gives_the_same_split(reference, table):
    blocks = sorted((reference["dataset"] / "mces_blocks").glob("*.npz"))
    assert len(blocks) == 10
    before = {block.name: block.stat().st_mtime_ns for block in blocks}
    victim = blocks[4]
    victim.unlink()

    run_builder(table, reference["root"], "--workers", "2", "--block-size", BLOCK_SIZE, "--overwrite")

    after = {block.name: block.stat().st_mtime_ns for block in (reference["dataset"] / "mces_blocks").glob("*.npz")}
    assert set(after) == set(before)
    assert [name for name in after if after[name] != before[name]] == [victim.name]

    fresh = reference["root"].parent / "fresh"
    run_builder(table, fresh, "--workers", "1", "--block-size", BLOCK_SIZE)
    assert split_of(reference["dataset"]) == split_of(fresh / "msnlib")


EARLY_OUTPUTS = ("labels.tsv", "filter_counts.tsv", "spec_files.hdf5")
SPLIT_OUTPUTS = ("splits/mces10.tsv", "mces10_fold_report.tsv")


def read_spec_files(dataset):
    h5 = common.HDF5Dataset(dataset / "spec_files.hdf5")
    try:
        return {name: h5.read_str(name) for name in h5.get_all_names()}
    finally:
        h5.close()


def interrupt(dataset, block_index=4):
    """Make a finished build look interrupted: no split or fold report, and one MCES block missing."""
    for name in SPLIT_OUTPUTS:
        (dataset / name).unlink()
    victim = sorted((dataset / "mces_blocks").glob("*.npz"))[block_index]
    victim.unlink()
    return victim


def test_rerun_of_an_interrupted_build_resumes_without_overwrite_and_gives_the_same_split(table, tmp_path):
    run_builder(table, tmp_path, "--workers", "2", "--block-size", BLOCK_SIZE)
    dataset = tmp_path / "msnlib"
    split = split_of(dataset)
    early = {name: (dataset / name).read_bytes() for name in ("labels.tsv", "filter_counts.tsv")}
    spectra = read_spec_files(dataset)
    blocks = {block.name: block.stat().st_mtime_ns for block in (dataset / "mces_blocks").glob("*.npz")}
    victim = interrupt(dataset)

    result = run_builder(table, tmp_path, "--workers", "2", "--block-size", BLOCK_SIZE)

    assert "1 to compute" in result.stdout
    assert split_of(dataset) == split
    assert (dataset / "mces10_fold_report.tsv").exists()
    assert {name: (dataset / name).read_bytes() for name in early} == early
    assert read_spec_files(dataset) == spectra
    after = {block.name: block.stat().st_mtime_ns for block in (dataset / "mces_blocks").glob("*.npz")}
    assert [name for name in after if after[name] != blocks.get(name)] == [victim.name]


def test_a_finished_build_is_refused_without_overwrite_and_left_untouched(table, tmp_path):
    run_builder(table, tmp_path, "--block-size", BLOCK_SIZE)
    dataset = tmp_path / "msnlib"
    before = {path: path.stat().st_mtime_ns for path in dataset.rglob("*") if path.is_file()}

    refused = run_builder(table, tmp_path, "--block-size", BLOCK_SIZE, check=False)

    assert refused.returncode != 0
    assert "--overwrite" in refused.stderr
    assert {path: path.stat().st_mtime_ns for path in dataset.rglob("*") if path.is_file()} == before


def test_blocks_of_another_table_are_refused_and_overwrite_discards_them(table, tmp_path):
    run_builder(table, tmp_path, "--block-size", BLOCK_SIZE)
    dataset = tmp_path / "msnlib"
    interrupt(dataset)
    other_table = tmp_path / "other.parquet"
    other = pd.read_parquet(table).iloc[:-1]
    other.to_parquet(other_table)

    refused = run_builder(other_table, tmp_path, "--block-size", BLOCK_SIZE, check=False)
    assert refused.returncode != 0
    assert "--overwrite" in refused.stderr

    run_builder(other_table, tmp_path, "--block-size", BLOCK_SIZE, "--overwrite")
    labels = pd.read_csv(dataset / "labels.tsv", sep="\t", dtype=str)
    assert len(labels) == len(other)
    assert len(persisted_pairs(dataset)) == 3


def test_labels_counts_and_spectra_exist_while_mces_is_not_done(table, tmp_path):
    # Blocks of another table make the MCES step refuse, which stands in for a build that is still computing it.
    run_builder(table, tmp_path, "--block-size", BLOCK_SIZE)
    dataset = tmp_path / "msnlib"
    interrupt(dataset)
    for name in EARLY_OUTPUTS:
        (dataset / name).unlink()
    (dataset / "mces_blocks" / "manifest.json").write_text("{}")

    refused = run_builder(table, tmp_path, "--block-size", BLOCK_SIZE, check=False)

    assert refused.returncode != 0
    assert all((dataset / name).exists() for name in EARLY_OUTPUTS)
    assert not any((dataset / name).exists() for name in SPLIT_OUTPUTS)


def test_cross_fold_molecules_are_still_at_least_10_apart(reference, exact):
    labels = pd.read_csv(reference["dataset"] / "labels.tsv", sep="\t", dtype=str)
    index = {smiles: i for i, smiles in enumerate(reference["molecules"])}
    fold_of = {index[smiles]: fold for smiles, fold in
               zip(labels["smiles"], labels["spec"].map(split_of(reference["dataset"])))}
    cross_fold = [distance for (i, j), distance in exact.items() if fold_of[i] != fold_of[j]]
    assert cross_fold
    assert min(cross_fold) >= 10


def test_sample_mode_reports_throughput_cores_and_extrapolation_and_writes_nothing(table, tmp_path):
    result = run_builder(table, tmp_path, "--sample-pairs", "20", "--workers", "2")
    out = result.stdout
    assert not (tmp_path / "msnlib").exists()
    assert re.search(r"on 2 cores", out)
    assert float(re.search(r"([\d.]+) pairs/s", out).group(1)) > 0
    assert re.search(r"Full run: 45 pairs over 10 molecules, estimated wall time", out)


def test_a_timed_out_pair_is_kept_as_a_close_pair(table, tmp_path, exact):
    # A time limit that no solver run can meet: every pair the cheap bounds cannot discard times out.
    run_builder(table, tmp_path, "--block-size", BLOCK_SIZE, "--pair-time-limit", "0.001")
    dataset = tmp_path / "msnlib"
    expected = {pair for pair, distance in exact.items() if distance < 10}
    assert expected <= persisted_pairs(dataset)
