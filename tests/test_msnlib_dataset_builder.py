"""The MSnLib dataset builder: labels, MCES split and filter counts from a small MSnLib-shaped table.

The molecules are small but real, with MCES distances worked out by hand: caffeine/theophylline,
ibuprofen/its methyl ester and naphthalene/decane are each closer than 10 (one cluster); every other
pair of molecules is at least 10 apart.
"""
import itertools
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

MOLECULES = {
    "caffeine": "Cn1cnc2c1c(=O)n(C)c(=O)n2C",
    "theophylline": "Cn1c2nc[nH]c2c(=O)n(C)c1=O",
    "ibuprofen": "CC(C)Cc1ccc(cc1)C(C)C(=O)O",
    "ibuprofen_me": "CC(C)Cc1ccc(cc1)C(C)C(=O)OC",
    "naphthalene": "c1ccc2ccccc2c1",
    "decane": "CCCCCCCCCC",
    "glucose": "OCC1OC(O)C(O)C(O)C1O",
    "diazepam": "CN1C(=O)CN=C(c2ccccc2)c2cc(Cl)ccc12",
    "nicotine": "CN1CCCC1c1cccnc1",
    "alanine": "C[C@H](N)C(=O)O",  # the D enantiomer below shares its 2D InChIKey block
    "alanine_d": "C[C@@H](N)C(=O)O",
    "phenol": "Oc1ccccc1",  # only has merged spectra, so no kept spectrum
}
SAME_MOLECULE = {"alanine_d": "alanine"}
CLOSE_PAIRS = [("caffeine", "theophylline"), ("ibuprofen", "ibuprofen_me"), ("naphthalene", "decane")]


def inchikey(smiles):
    return Chem.MolToInchiKey(Chem.MolFromSmiles(smiles))


def build_rows():
    """Return (rows, kept) with ``kept`` mapping each spectrum that must survive to (molecule, adduct, nce)."""
    rows, kept = [], {}

    def add(mol, adduct, nce, spectype="SINGLE_BEST_SCAN", quality="PASSED", sublib="ENAMDISC",
            keep=True, expected_adduct=None):
        ident = f"MSnLibID{len(rows) + 1:07d}"
        smiles = MOLECULES[mol]
        rows.append(dict(
            identifier=ident, mzs=f"{50 + len(rows)}.0,60.5,100.25", intensities=f"0.5,1.0,0.{len(rows) + 10}", smiles=smiles,
            inchikey=inchikey(smiles), formula="C1", precursor_mz=100.5, adduct=adduct,
            instrument_type="Orbitrap", source_instrument="Orbitrap ID-X", collision_energy=nce,
            ionmode="positive" if adduct.endswith("+") else "negative", charge=1, mslevel=2,
            quality_chimeric=quality, spectype=spectype, description=sublib))
        if keep:
            kept[ident] = (SAME_MOLECULE.get(mol, mol), expected_adduct or adduct, nce)

    for nce in ("20.0", "30.0", "60.0"):
        add("caffeine", "[M+H]+", nce)
    add("caffeine", "[M-H]-", "30.0")
    add("caffeine", "[M+FA]-", "30.0", expected_adduct="[M+CHO2]-")
    add("caffeine", "[M+H]+", "20.0,30.0,60.0", spectype="ALL_ENERGIES", keep=False)
    add("caffeine", "[M+H]+", "45.0", quality="CHIMERIC", keep=False)
    add("theophylline", "[M+H]+", "30.0")
    add("theophylline", "[M-H2O]+", "30.0", keep=False)
    add("theophylline", "[M]-", "30.0", keep=False)
    add("ibuprofen", "[M+Cl]-", "20.0")
    add("ibuprofen", "[M+Na]+", "30.0")
    add("ibuprofen_me", "[M+NH4]+", "30.0")
    add("ibuprofen_me", "[M+NH4]+", "30.0", spectype="SAME_ENERGY", keep=False)
    add("naphthalene", "[M]+", "30.0")
    add("decane", "[M+H-H2O]+", "20.0")
    add("glucose", "[M+Na]+", "60.0")
    add("glucose", "[M+Na]+", "45.0", spectype="SINGLE_SCAN", keep=False)  # ENAMDISC has SINGLE_BEST_SCAN
    add("diazepam", "[M+H]+", "20.0")
    add("diazepam", "[M+H]+", "45.0")
    add("diazepam", "[M+H-2H2O]+", "45.0")
    for nce in ("30.0", "60.0"):  # TMHTSNP has no SINGLE_BEST_SCAN: SINGLE_SCAN stands in
        add("nicotine", "[M+H]+", nce, spectype="SINGLE_SCAN", sublib="TMHTSNP")
    add("nicotine", "[M+H]+", "30.0", spectype="ALL_MSN_TO_PSEUDO_MS2", sublib="TMHTSNP", keep=False)
    add("alanine", "[M+H]+", "30.0")
    add("alanine_d", "[M-H]-", "30.0")
    add("phenol", "[M-H]-", "30.0", spectype="ALL_ENERGIES", keep=False)
    return rows, kept


def run_builder(table, data_root, *args):
    result = subprocess.run([sys.executable, str(SCRIPT), str(table), "--data-root", str(data_root), *args],
                            text=True, capture_output=True)
    assert result.returncode == 0, result.stderr
    return result


@pytest.fixture(scope="module")
def build(tmp_path_factory):
    rows, kept = build_rows()
    root = tmp_path_factory.mktemp("data")
    table = root / "msnlib_ms2.parquet"
    pd.DataFrame(rows).to_parquet(table)
    run_builder(table, root, "--seed", "0")
    return dict(root=root, table=table, rows=rows, kept=kept, dataset=root / "msnlib")


@pytest.fixture(scope="module")
def labels(build):
    return pd.read_csv(build["dataset"] / "labels.tsv", sep="\t", dtype=str, keep_default_na=False)


@pytest.fixture(scope="module")
def folds(build):
    split = pd.read_csv(build["dataset"] / "splits" / "mces10.tsv", sep="\t")
    return dict(zip(split["spec"], split["Fold_0"]))


def test_labels_hold_only_kept_spectra_with_mapped_adducts_and_recorded_nce(build, labels):
    kept = build["kept"]
    assert sorted(labels["spec"]) == sorted(kept)
    by_spec = labels.set_index("spec")
    for spec, (_, adduct, nce) in kept.items():
        assert by_spec.loc[spec, "ionization"] == adduct
        assert by_spec.loc[spec, "collision_energies"] == str([nce])
    assert not set(labels["ionization"]) & {"[M-H2O]+", "[M]-", "[M+FA]-"}
    assert set(labels["instrument"]) == {"Orbitrap"}


def test_labels_carry_polarity_and_sub_library(build, labels):
    by_spec = labels.set_index("spec")
    sources = {row["identifier"]: row for row in build["rows"]}
    for spec in by_spec.index:
        assert by_spec.loc[spec, "polarity"] == sources[spec]["ionmode"]
        assert by_spec.loc[spec, "sub_library"] == sources[spec]["description"]
    assert {"spec", "smiles", "ionization", "collision_energies", "instrument"} <= set(labels.columns)


def test_spec_files_hold_one_ms_entry_per_label_that_parses_back_to_the_tables_peaks(build, labels):
    sources = {row["identifier"]: row for row in build["rows"]}
    spec_files = common.HDF5Dataset(build["dataset"] / "spec_files.hdf5")
    try:
        assert sorted(spec_files.get_all_names()) == sorted(f"{spec}.ms" for spec in labels["spec"])
        for _, label in labels.iterrows():
            source = sources[label["spec"]]
            text = spec_files.read_str(f"{label['spec']}.ms")
            meta, spectra = common.parse_spectra(text.split("\n"))
            assert meta["compound"] == label["spec"]
            assert meta["ionization"] == label["ionization"]
            assert meta["smiles"] == label["smiles"]
            assert float(meta["parentmass"]) == source["precursor_mz"]
            assert f">collision {source['collision_energy']} NCE" in text  # the NCE as recorded, not labelled eV
            ((ce, spectrum),) = spectra.items()
            assert ce == f"{float(source['collision_energy']):.0f}"
            expected = np.column_stack([[float(v) for v in source["mzs"].split(",")],
                                        [float(v) for v in source["intensities"].split(",")]])
            np.testing.assert_array_equal(spectrum.spec, expected)
    finally:
        spec_files.close()


def test_split_uses_glacier_format_and_covers_every_label(build, labels, folds):
    split = pd.read_csv(build["dataset"] / "splits" / "mces10.tsv", sep="\t")
    assert list(split.columns) == ["spec", "Fold_0"]
    assert set(folds) == set(labels["spec"])
    assert set(folds.values()) == {"train", "val", "test"}


def test_all_spectra_of_a_molecule_are_in_one_fold(build, folds):
    fold_of = {}
    for spec, (mol, _, _) in build["kept"].items():
        fold_of.setdefault(mol, set()).add(folds[spec])
    assert all(len(f) == 1 for f in fold_of.values()), fold_of


def test_molecules_in_different_folds_are_at_least_10_apart_by_exact_mces(build, labels, folds):
    mces, solver = load_mces_solver()
    smiles = {}
    for spec, (mol, _, _) in build["kept"].items():
        smiles[mol] = (folds[spec], labels.set_index("spec").loc[spec, "smiles"])
    checked = 0
    for (_, (fold_a, smi_a)), (_, (fold_b, smi_b)) in itertools.combinations(smiles.items(), 2):
        if fold_a == fold_b:
            continue
        distance = mces(smi_a, smi_b, threshold=-1, solver=solver, solver_options=dict(msg=0))[1]
        assert distance >= 10, (smi_a, smi_b, distance)
        checked += 1
    assert checked > 0


@pytest.mark.parametrize("a,b", CLOSE_PAIRS)
def test_molecules_closer_than_10_share_a_fold(build, folds, a, b):
    fold_of = {}
    for spec, (mol, _, _) in build["kept"].items():
        fold_of[mol] = folds[spec]
    assert fold_of[a] == fold_of[b]


def test_split_is_deterministic_for_a_seed(build, folds):
    run_builder(build["table"], build["root"], "--dataset", "again", "--seed", "0")
    again = pd.read_csv(build["root"] / "again" / "splits" / "mces10.tsv", sep="\t")
    assert dict(zip(again["spec"], again["Fold_0"])) == folds


def test_split_name_is_configurable(build):
    run_builder(build["table"], build["root"], "--dataset", "named", "--split-name", "mces10_s1", "--seed", "1")
    assert (build["root"] / "named" / "splits" / "mces10_s1.tsv").exists()


def test_filter_counts_report_what_each_filter_removed(build, labels):
    counts = pd.read_csv(build["dataset"] / "filter_counts.tsv", sep="\t").set_index("step")
    rows = build["rows"]
    assert counts.loc["input", "spectra_kept"] == len(rows)
    assert counts.loc["input", "molecules_kept"] == 11  # 12 SMILES, the two alanines are one molecule
    # 2 ALL_ENERGIES, 1 SAME_ENERGY, 1 ALL_MSN_TO_PSEUDO_MS2, and 1 SINGLE_SCAN in a sub-library with SINGLE_BEST_SCAN
    assert counts.loc["spectrum_type", "spectra_removed"] == 5
    assert counts.loc["spectrum_type", "molecules_removed"] == 1  # phenol had only merged spectra
    assert counts.loc["chimeric_quality", "spectra_removed"] == 1
    assert counts.loc["adduct", "spectra_removed"] == 2
    assert counts.iloc[-1]["spectra_kept"] == len(labels)
    assert counts.iloc[-1]["molecules_kept"] == 10
