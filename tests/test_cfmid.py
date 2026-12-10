"""``ms-pred cfmid``: turning CFM-ID output into stored spectra, and the command end to end."""
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from click.testing import CliRunner

from ms_pred.cfmid.predict import MoleculeGroup, write_predictions
from ms_pred.cli import main
from ms_pred.common import PredSpecDB, inchikey_from_smiles

FIXTURES = Path(__file__).parent / "fixtures" / "cfmid"
ASPIRIN = "CC(=O)Oc1ccccc1C(=O)O"
ASPIRIN_IKEY = "ikey BSYNRYMUTXBXSQ-UHFFFAOYSA-N"
IMAGE = "wishartlab/cfmid:latest"


def test_cfmid_output_is_stored_once_per_energy_level_for_every_spec(tmp_path):
    # aspirin.log is real `cfm-predict ... 1` output (wishartlab/cfmid, CFM-ID 4.4.7, [M+H]+).
    group = MoleculeGroup(mol_id="aspirin", smiles=ASPIRIN, adduct="[M+H]+", specs=("spec_a", "spec_b"))
    write_predictions(tmp_path / "preds.hdf5", [group], FIXTURES)

    db = PredSpecDB(tmp_path / "preds.hdf5", mode="r")
    try:
        for spec in ("pred_spec_a", "pred_spec_b"):
            assert sorted(float(ce) for ce in db.get_entries(spec)[0]) == [10.0, 20.0, 40.0]
            low = db.read(spec, 10, ASPIRIN_IKEY)
            assert low.root_canonical_smiles == ASPIRIN
            assert low.adduct == "[M+H]+"
            np.testing.assert_allclose(low.masses, [121.02841, 139.03897], rtol=1e-6)
            np.testing.assert_allclose(low.intens, [1.0, 0.5165], rtol=1e-6)
            # The first of several annotations: fragments 16 and 13.
            assert list(low.meta["frag_smiles"]) == ["O=C=C1C=CC=CC1=[OH+]", "OC(O)=C1C=CC=CC1=[OH+]"]

            medium = db.read(spec, 20, ASPIRIN_IKEY)
            np.testing.assert_allclose(medium.intens, [1.0, 0.1469, 0.1052], rtol=1e-6)
            assert medium.meta["frag_smiles"][2] == "C=C(O)OC1=CC=CC=C1C#[O+]"  # fragment 53, not 6

            high = db.read(spec, 40, ASPIRIN_IKEY)
            assert len(high.masses) == len(high.meta["frag_smiles"]) == 11
            assert high.intens.max() == pytest.approx(1.0)
            assert high.meta["frag_smiles"][0] == "C#C[OH2+]"
    finally:
        db.close()


def cfmid_predict(labels, save_dir, *args, env=None):
    return CliRunner().invoke(main, ["cfmid", "predict", "--labels", str(labels), "--save-dir", str(save_dir), *args],
                              env=env)


def write_labels(path, rows):
    pd.DataFrame(rows, columns=["spec", "smiles", "ionization", "collision_energies"]).to_csv(path, sep="\t",
                                                                                            index=False)
    return path


def test_cfmid_predict_without_docker_is_a_clear_error(tmp_path):
    labels = write_labels(tmp_path / "labels.tsv", [("a", "CCO", "[M+H]+", "['20']")])
    result = cfmid_predict(labels, tmp_path / "out", env={"PATH": ""})
    assert result.exit_code != 0
    assert "Docker is not installed" in result.output
    assert not (tmp_path / "out" / "preds.hdf5").exists()


@pytest.mark.parametrize("given", [[], ["--dataset", "toy"], ["--split", "split_1"]])
def test_cfmid_predict_subset_needs_dataset_and_split(tmp_path, given):
    labels = write_labels(tmp_path / "labels.tsv", [("a", "CCO", "[M+H]+", "['20']")])
    result = cfmid_predict(labels, tmp_path / "out", "--subset", "test_only", *given)
    assert result.exit_code == 2
    assert "--subset needs --dataset and --split." in result.output
    assert not (tmp_path / "out").exists()


def _image_available():
    if shutil.which("docker") is None:
        return False
    return subprocess.run(["docker", "image", "inspect", IMAGE], capture_output=True).returncode == 0


needs_cfmid_image = pytest.mark.skipif(not _image_available(), reason=f"needs Docker and the {IMAGE} image")


@pytest.mark.integration
@needs_cfmid_image
def test_cfmid_predict_end_to_end(tmp_path):
    labels = write_labels(tmp_path / "labels.tsv", [
        ("aspirin_low", ASPIRIN, "[M+H]+", "['10']"),
        ("aspirin_high", "OC(=O)c1ccccc1OC(C)=O", "[M+H]+", "['40', '55']"),  # same molecule, other SMILES
        ("ethanol", "OCC", "[M+H]+", "['20']"),
        ("caffeine", "Cn1cnc2c1c(=O)n(C)c(=O)n2C", "[M+H]+", "['30']"),
    ])
    save_dir = tmp_path / "out"
    result = cfmid_predict(labels, save_dir, "--num-workers", "2")
    assert result.exit_code == 0, result.output

    parents = {"aspirin_low": ASPIRIN, "aspirin_high": ASPIRIN, "ethanol": "CCO",
               "caffeine": "Cn1c(=O)c2c(ncn2C)n(C)c1=O"}
    db = PredSpecDB(save_dir / "preds.hdf5", mode="r")
    try:
        spectra = {}
        for spec, parent in parents.items():
            name = f"pred_{spec}"
            assert sorted(float(ce) for ce in db.get_entries(name)[0]) == [10.0, 20.0, 40.0]
            for ce in (10, 20, 40):
                spectrum = db.read(name, ce, f"ikey {inchikey_from_smiles(parent)}")
                assert spectrum.root_canonical_smiles == parent
                assert spectrum.adduct == "[M+H]+"
                assert spectrum.intens.max() == pytest.approx(1.0)
                assert len(spectrum.meta["frag_smiles"]) == len(spectrum.masses) > 0
                spectra[spec, ce] = spectrum
    finally:
        db.close()
    for ce in (10, 20, 40):
        low, high = spectra["aspirin_low", ce], spectra["aspirin_high", ce]
        np.testing.assert_array_equal(low.masses, high.masses)
        np.testing.assert_array_equal(low.intens, high.intens)
        assert list(low.meta["frag_smiles"]) == list(high.meta["frag_smiles"])

    assert len(list((save_dir / "cfm_out").glob("*.log"))) == 3  # one CFM-ID run per unique molecule
    args = yaml.safe_load((save_dir / "args.yaml").read_text())
    assert args["image"] == IMAGE and args["num_workers"] == 2
    assert "finished in" in (save_dir / "cfmid_predict.log").read_text()

    again = cfmid_predict(labels, save_dir)
    assert again.exit_code != 0
    assert "--overwrite" in again.output
    beside = cfmid_predict(labels, save_dir, "--out-name", "other.hdf5")  # would replace cfm_out/
    assert beside.exit_code != 0
    assert "cfm_out already exists" in beside.output
    assert len(list((save_dir / "cfm_out").glob("*.log"))) == 3


@pytest.mark.integration
@needs_cfmid_image
def test_cfmid_predict_subset_test_only_predicts_only_the_test_fold(tmp_path, monkeypatch):
    labels = write_labels(tmp_path / "labels.tsv", [
        ("ethanol", "CCO", "[M+H]+", "['20']"),
        ("aspirin", ASPIRIN, "[M+H]+", "['20']"),
        ("methanol", "CO", "[M+H]+", "['20']"),
    ])
    splits = tmp_path / "data" / "spec_datasets" / "toy" / "splits"
    splits.mkdir(parents=True)
    pd.DataFrame({"spec": ["ethanol", "aspirin", "methanol"], "Fold_0": ["train", "test", "val"]}).to_csv(
        splits / "split_1.tsv", sep="\t", index=False)
    monkeypatch.chdir(tmp_path)
    save_dir = tmp_path / "out"
    result = cfmid_predict(labels, save_dir, "--subset", "test_only", "--dataset", "toy", "--split", "split_1")
    assert result.exit_code == 0, result.output

    db = PredSpecDB(save_dir / "preds.hdf5", mode="r")
    try:
        assert sorted(float(ce) for ce in db.get_entries("pred_aspirin")[0]) == [10.0, 20.0, 40.0]
        assert db.get_entries("pred_ethanol") == ([], [])
        assert db.get_entries("pred_methanol") == ([], [])
    finally:
        db.close()
    assert len(list((save_dir / "cfm_out").glob("*.log"))) == 1


@pytest.mark.integration
@needs_cfmid_image
def test_cfmid_predict_uses_the_negative_mode_model_for_m_minus_h(tmp_path):
    labels = write_labels(tmp_path / "labels.tsv", [
        ("aspirin_pos", ASPIRIN, "[M+H]+", "['20']"),
        ("aspirin_neg", ASPIRIN, "[M-H]-", "['20']"),
    ])
    save_dir = tmp_path / "out"
    result = cfmid_predict(labels, save_dir, "--num-workers", "2")
    assert result.exit_code == 0, result.output

    db = PredSpecDB(save_dir / "preds.hdf5", mode="r")
    try:
        pos = db.read("pred_aspirin_pos", 20, ASPIRIN_IKEY)
        neg = db.read("pred_aspirin_neg", 20, ASPIRIN_IKEY)
    finally:
        db.close()
    assert pos.adduct == "[M+H]+" and neg.adduct == "[M-H]-"
    # Aspirin [M-H]- is 179.0350: fragments lie below it, are anions, and include its CO2 loss (135.0452).
    assert neg.masses.max() < 179.04
    assert all("-]" in smiles for smiles in neg.meta["frag_smiles"])
    assert np.isclose(neg.masses, 135.0452, atol=1e-3).any()
    assert all("+]" in smiles for smiles in pos.meta["frag_smiles"])


@pytest.mark.integration
@needs_cfmid_image
def test_cfmid_predict_refuses_unsupported_adducts_unless_skipped(tmp_path):
    labels = write_labels(tmp_path / "labels.tsv", [
        ("ethanol_h", "CCO", "[M+H]+", "['20']"),
        ("ethanol_na", "CCO", "[M+Na]+", "['20']"),
        ("caffeine_na", "Cn1cnc2c1c(=O)n(C)c(=O)n2C", "[M+Na]+", "['20']"),
        ("ethanol_nh4", "CCO", "[M+NH4]+", "['20']"),
    ])
    refused = cfmid_predict(labels, tmp_path / "refused")
    assert refused.exit_code != 0
    assert "[M+Na]+ (2 rows)" in refused.output and "[M+NH4]+ (1 rows)" in refused.output
    assert "--skip-unsupported" in refused.output
    assert not (tmp_path / "refused" / "cfm_out").exists()
    assert not (tmp_path / "refused" / "preds.hdf5").exists()

    save_dir = tmp_path / "skipped"
    skipped = cfmid_predict(labels, save_dir, "--skip-unsupported")
    assert skipped.exit_code == 0, skipped.output
    log = (save_dir / "cfmid_predict.log").read_text()
    assert "WARNING" in log and "[M+Na]+ (2 rows)" in log and "[M+NH4]+ (1 rows)" in log
    db = PredSpecDB(save_dir / "preds.hdf5", mode="r")
    try:
        assert db.read("pred_ethanol_h", 20, f"ikey {inchikey_from_smiles('CCO')}").adduct == "[M+H]+"
        for spec in ("pred_ethanol_na", "pred_caffeine_na", "pred_ethanol_nh4"):
            assert len(db.get_entries(spec)[0]) == 0
    finally:
        db.close()


@pytest.mark.integration
@needs_cfmid_image
def test_cfmid_predict_with_a_missing_image_is_a_clear_error(tmp_path):
    labels = write_labels(tmp_path / "labels.tsv", [("a", "CCO", "[M+H]+", "['20']")])
    result = cfmid_predict(labels, tmp_path / "out", "--image", "ms-pred/no-such-cfmid:none")
    assert result.exit_code != 0
    assert "docker pull ms-pred/no-such-cfmid:none" in result.output
