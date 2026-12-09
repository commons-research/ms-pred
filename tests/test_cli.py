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
    assert {"iceberg 2.1", "scarf 1.0", "marason 1.0", "glacier 1.0"} <= set(lines)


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


@pytest.mark.parametrize("adduct,instrument,message", [
    ("[M-H]-", "Orbitrap", "Adduct(s) [M-H]- are not declared as supported"),
    ("[M+H]+", "QTOF", "Instrument type(s) QTOF are not declared as supported"),
])
def test_glacier_predict_refuses_conditions_the_checkpoint_was_not_trained_on(
        tmp_path, tiny_glacier_checkpoint, adduct, instrument, message):
    labels = tmp_path / "labels.tsv"
    pd.DataFrame([{"spec": "ethanol", "smiles": "CCO", "ionization": adduct, "instrument": instrument,
                   "collision_energies": "['20']"}]).to_csv(labels, sep="\t", index=False)
    result = CliRunner().invoke(main, ["glacier", "predict", "--checkpoint", str(tiny_glacier_checkpoint),
                                       "--labels", str(labels), "--save-dir", str(tmp_path / "out"),
                                       "--num-cpu-workers", "0"])
    assert result.exit_code != 0
    assert message in result.output
    assert not (tmp_path / "out" / "preds.hdf5").exists()


def test_glacier_predict_rejects_a_missing_checkpoint(tmp_path):
    result = CliRunner().invoke(main, ["glacier", "predict", "--checkpoint", str(tmp_path / "nope.ckpt"),
                                       "--labels", str(tmp_path / "labels.tsv")])
    assert result.exit_code == 2
    assert "nope.ckpt" in result.output
