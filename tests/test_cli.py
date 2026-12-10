"""The ``ms-pred`` command line, driven in-process through click's test runner."""
import subprocess
import sys
from importlib.metadata import version

import pandas as pd
import pytest
from click.testing import CliRunner

from ms_pred.cli import main


def test_version_prints_package_and_model_versions():
    result = CliRunner().invoke(main, ["version"])
    assert result.exit_code == 0, result.output
    lines = result.output.splitlines()
    assert f"ms_pred {version('ms_pred')}" in lines
    assert {"iceberg 2.1", "scarf 1.0", "marason 1.0", "glacier 1.0", "cfmid wishartlab/cfmid:latest"} <= set(lines)


def test_python_dash_m_runs_the_same_command_group():
    result = subprocess.run([sys.executable, "-m", "ms_pred", "version"], capture_output=True, text=True,
                            timeout=120)
    assert result.returncode == 0, result.stderr
    assert result.stdout == CliRunner().invoke(main, ["version"]).output


@pytest.fixture(scope="module")
def tiny_glacier_checkpoint(tmp_path_factory):
    torch = pytest.importorskip("torch")
    import pytorch_lightning as pl

    from ms_pred.common.adduct_validation import declared_training_metadata
    from ms_pred.glacier.model import GlacierModel

    model = GlacierModel(hidden_size=8, frag_decoder_layers=1, inten_decoder_layers=1, inten_encoder_layers=0,
                         graphormer_layers=1, max_breakpoints=2, encode_forms=True)
    path = tmp_path_factory.mktemp("ckpt") / "tiny.ckpt"
    torch.save({"training_metadata": declared_training_metadata(["[M+H]+"], ["Orbitrap"]),
                "state_dict": model.state_dict(), "hyper_parameters": dict(model.hparams),
                "pytorch-lightning_version": pl.__version__}, path)
    return path


UNTRAINED_CONDITIONS = pytest.mark.parametrize("adduct,instrument,message", [
    ("[M-H]-", "Orbitrap", "Adduct(s) [M-H]- are not declared as supported"),
    ("[M+H]+", "QTOF", "Instrument type(s) QTOF are not declared as supported"),
])


def write_labels(path, adduct, instrument):
    pd.DataFrame([{"spec": "ethanol", "smiles": "CCO", "inchikey": "LFQSCWFLJHTTHZ-UHFFFAOYSA-N",
                   "ionization": adduct, "instrument": instrument, "collision_energies": "['20']"}]).to_csv(
        path, sep="\t", index=False)
    return path


@UNTRAINED_CONDITIONS
def test_glacier_predict_refuses_conditions_the_checkpoint_was_not_trained_on(
        tmp_path, tiny_glacier_checkpoint, adduct, instrument, message):
    labels = write_labels(tmp_path / "labels.tsv", adduct, instrument)
    result = CliRunner().invoke(main, ["glacier", "predict", "--checkpoint", str(tiny_glacier_checkpoint),
                                       "--labels", str(labels), "--save-dir", str(tmp_path / "out"),
                                       "--num-cpu-workers", "0"])
    assert result.exit_code != 0
    assert message in result.output
    assert not (tmp_path / "out" / "preds.hdf5").exists()


@UNTRAINED_CONDITIONS
def test_glacier_retrieve_refuses_conditions_the_checkpoint_was_not_trained_on(
        tmp_path, tiny_glacier_checkpoint, adduct, instrument, message):
    dataset = tmp_path / "data" / "ethanol_set"
    dataset.mkdir(parents=True)
    write_labels(dataset / "labels.tsv", adduct, instrument)
    candidates = write_labels(tmp_path / "candidates.tsv", adduct, instrument)
    result = CliRunner().invoke(main, ["glacier", "retrieve", "--checkpoint", str(tiny_glacier_checkpoint),
                                       "--candidates", str(candidates), "--dataset", "ethanol_set",
                                       "--data-root", str(tmp_path / "data"), "--save-dir", str(tmp_path / "out"),
                                       "--num-cpu-workers", "1"])
    assert result.exit_code != 0
    assert message in result.output
    assert not list((tmp_path / "out").glob("preds*.hdf5"))
    assert not list((tmp_path / "out").glob("rerank_eval_*"))


def test_glacier_retrieve_help_loads_no_model_or_retrieval_stack():
    script = ("import sys; from click.testing import CliRunner; from ms_pred.cli import main; "
              "assert CliRunner().invoke(main, ['glacier', 'retrieve', '--help']).exit_code == 0; "
              "print(sorted(m for m in ('torch', 'torchmetrics', 'pytorch_lightning', 'ms_pred.glacier.model', "
              "'ms_pred.retrieval.retrieval_benchmark') if m in sys.modules))")
    result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "[]"


def test_glacier_predict_rejects_a_missing_checkpoint(tmp_path):
    result = CliRunner().invoke(main, ["glacier", "predict", "--checkpoint", str(tmp_path / "nope.ckpt"),
                                       "--labels", str(tmp_path / "labels.tsv")])
    assert result.exit_code == 2
    assert "nope.ckpt" in result.output


@pytest.mark.parametrize("given", [[], ["--dataset", "nist20"], ["--split", "split_1"]])
def test_glacier_predict_subset_needs_dataset_and_split(tmp_path, given):
    checkpoint = tmp_path / "model.ckpt"
    checkpoint.touch()
    labels = write_labels(tmp_path / "labels.tsv", "[M+H]+", "Orbitrap")
    result = CliRunner().invoke(main, ["glacier", "predict", "--checkpoint", str(checkpoint), "--labels", str(labels),
                                       "--save-dir", str(tmp_path / "out"), "--subset", "train_only", *given])
    assert result.exit_code == 2
    assert "--subset needs --dataset and --split." in result.output
    assert not (tmp_path / "out").exists()
