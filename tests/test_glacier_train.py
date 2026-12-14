"""``ms-pred glacier train`` on the committed ``glacier_tiny`` fixture dataset, on CPU."""
import subprocess
import sys
from pathlib import Path

import pytest
import yaml
from click.testing import CliRunner

from ms_pred.cli import main
from tests._devices import CPU

torch = pytest.importorskip("torch")

DATA_ROOT = Path(__file__).parent / "fixtures" / "spec_datasets"
ADDUCTS = ["--supported-adducts", "[M+H]+"]
INSTRUMENTS = ["--supported-instruments", "Orbitrap"]
UNIT = ["--collision-energy-unit", "ev"]
DECLARATIONS = [*ADDUCTS, *INSTRUMENTS, *UNIT]
TINY = ["--hidden-size", "8", "--graphormer-layers", "1", "--frag-decoder-layers", "1",
        "--inten-encoder-layers", "0", "--inten-decoder-layers", "1", "--max-breakpoints", "4",
        "--num-workers", "0", "--batch-size", "4"]


def train(tmp_path, *args, declarations=DECLARATIONS, device=CPU):
    command = ["glacier", "train", "--data-root", str(DATA_ROOT), "--dataset", "glacier_tiny",
               "--results-root", str(tmp_path / "results"), *TINY, *device.trainer_flags, *declarations, *args]
    return CliRunner().invoke(main, command)


def run_dir(tmp_path, seed=1):
    return tmp_path / "results" / "glacier" / "glacier_tiny" / f"split_1_seed{seed}"


def hparams(path):
    return torch.load(path / "best.ckpt", map_location="cpu", weights_only=False)["hyper_parameters"]


def test_fast_dev_run_writes_one_run_directory_with_config_and_checkpoint(tmp_path):
    result = train(tmp_path, "--fast-dev-run")
    assert result.exit_code == 0, result.output
    run = run_dir(tmp_path)
    assert {"config.yaml", "best.ckpt"} <= {p.name for p in run.iterdir()}
    config = yaml.safe_load((run / "config.yaml").read_text())
    assert config["pe_embed_k"] == 14
    assert config["supported_adducts"] == ["[M+H]+"]
    saved = torch.load(run / "best.ckpt", map_location="cpu", weights_only=False)
    assert saved["training_metadata"]["supported_instruments"] == ["Orbitrap"]
    assert saved["hyper_parameters"]["hidden_size"] == 8


def test_collision_energy_unit_is_recorded_in_the_checkpoint_and_the_resolved_config(tmp_path):
    result = train(tmp_path, "--fast-dev-run", declarations=[*ADDUCTS, *INSTRUMENTS,
                                                              "--collision-energy-unit", "nce"])
    assert result.exit_code == 0, result.output
    run = run_dir(tmp_path)
    assert yaml.safe_load((run / "config.yaml").read_text())["collision_energy_unit"] == "nce"
    saved = torch.load(run / "best.ckpt", map_location="cpu", weights_only=False)
    assert saved["training_metadata"]["collision_energy_unit"] == "nce"


def test_full_run_logs_tensorboard_into_the_run_directory_without_version_folders(tmp_path):
    result = train(tmp_path, "--max-epochs", "1", "--min-epochs", "0")
    assert result.exit_code == 0, result.output
    run = run_dir(tmp_path)
    assert (run / "best.ckpt").is_file()
    assert list(run.glob("events.out.tfevents.*"))
    assert not list(run.rglob("version_*"))


def test_flags_override_yaml_which_overrides_defaults(tmp_path):
    config = tmp_path / "run.yaml"
    config.write_text("pe_embed_k: 6\nlearning_rate: 0.001\nseed: 3\ndevices: 1\n")
    result = train(tmp_path, "--config", str(config), "--fast-dev-run", "--learning-rate", "0.002")
    assert result.exit_code == 0, result.output
    run = run_dir(tmp_path, seed=3)
    resolved = yaml.safe_load((run / "config.yaml").read_text())
    assert (resolved["pe_embed_k"], resolved["learning_rate"], resolved["seed"]) == (6, 0.002, 3)
    assert (resolved["devices"], resolved["multi_hop_max_dist"]) == (1, 10)
    assert (hparams(run)["pe_embed_k"], hparams(run)["lr"]) == (6, 0.002)


def test_data_root_comes_from_the_environment(tmp_path):
    command = ["glacier", "train", "--dataset", "glacier_tiny", "--results-root", str(tmp_path / "results"),
               *TINY, *CPU.trainer_flags, *DECLARATIONS, "--fast-dev-run"]
    result = CliRunner().invoke(main, command, env={"MS_PRED_DATA_ROOT": str(DATA_ROOT)})
    assert result.exit_code == 0, result.output
    assert yaml.safe_load((run_dir(tmp_path) / "config.yaml").read_text())["data_root"] == str(DATA_ROOT)


def test_no_add_hs_is_saved_in_the_checkpoint_hyperparameters(tmp_path):
    result = train(tmp_path, "--fast-dev-run", "--no-add-hs")
    assert result.exit_code == 0, result.output
    assert hparams(run_dir(tmp_path))["add_hs"] is False


def test_existing_run_directory_needs_overwrite(tmp_path):
    run = run_dir(tmp_path)
    run.mkdir(parents=True)
    (run / "previous.txt").write_text("keep me")
    result = train(tmp_path, "--fast-dev-run")
    assert result.exit_code != 0
    assert "--overwrite" in result.output
    assert (run / "previous.txt").read_text() == "keep me"

    result = train(tmp_path, "--fast-dev-run", "--overwrite")
    assert result.exit_code == 0, result.output
    assert not (run / "previous.txt").exists()
    assert (run / "best.ckpt").is_file()


@pytest.mark.slow
def test_two_process_run_keeps_rank_zero_run_directory(tmp_path):
    """Lightning re-runs the command for rank 1; that rank must not trip the Run-directory guard."""
    command = [sys.executable, "-m", "ms_pred", "glacier", "train", "--data-root", str(DATA_ROOT),
               "--dataset", "glacier_tiny", "--results-root", str(tmp_path / "results"), *TINY,
               *CPU.trainer_flags, *DECLARATIONS,
               "--devices", "2", "--fast-dev-run"]
    result = subprocess.run(command, capture_output=True, text=True, timeout=600, cwd=tmp_path)
    assert result.returncode == 0, result.stdout[-2000:] + result.stderr[-2000:]
    assert {"config.yaml", "best.ckpt"} <= {p.name for p in run_dir(tmp_path).iterdir()}


@pytest.mark.parametrize("declarations,missing", [
    ([*INSTRUMENTS, *UNIT], "supported-adducts"),
    ([*ADDUCTS, *UNIT], "supported-instruments"),
])
def test_training_without_support_declarations_fails_before_training(tmp_path, declarations, missing):
    result = train(tmp_path, "--fast-dev-run", declarations=declarations)
    assert result.exit_code == 2
    assert f"Declare a nonempty {missing} list" in result.output
    assert not run_dir(tmp_path).exists()


def test_training_without_a_collision_energy_unit_fails_before_training(tmp_path):
    result = train(tmp_path, "--fast-dev-run", declarations=[*ADDUCTS, *INSTRUMENTS])
    assert result.exit_code == 2
    assert "Declare the collision energy unit" in result.output
    assert not run_dir(tmp_path).exists()


def test_collision_energy_unit_can_be_declared_in_the_config_yaml(tmp_path):
    config = tmp_path / "unit.yaml"
    config.write_text("collision_energy_unit: nce\n")
    result = train(tmp_path, "--config", str(config), "--fast-dev-run", declarations=[*ADDUCTS, *INSTRUMENTS])
    assert result.exit_code == 0, result.output
    assert yaml.safe_load((run_dir(tmp_path) / "config.yaml").read_text())["collision_energy_unit"] == "nce"


def test_an_unknown_collision_energy_unit_is_rejected(tmp_path):
    result = train(tmp_path, "--fast-dev-run", declarations=[*ADDUCTS, *INSTRUMENTS,
                                                              "--collision-energy-unit", "kev"])
    assert result.exit_code == 2
    assert not run_dir(tmp_path).exists()


@pytest.mark.parametrize("yaml_text,message", [
    ("hidden-size: 16\n", "Unknown config key(s): 'hidden-size' (did you mean 'hidden_size'?)"),
    ("pe_embed_k: 1.5\n", "'pe_embed_k' must be an integer"),
    ("add_hs: 'no'\n", "'add_hs' must be true or false"),
    ("inten_loss_fn: mse\n", "'inten_loss_fn' must be one of ['cosine', 'entropy']"),
    ("supported_adducts: '[M+H]+'\n", "'supported_adducts' must be a list of strings"),
    ("devices: '2'\n", "'devices' must be an integer or one of ['auto']"),
])
def test_bad_yaml_is_rejected_before_training(tmp_path, yaml_text, message):
    config = tmp_path / "bad.yaml"
    config.write_text(yaml_text)
    result = train(tmp_path, "--config", str(config), "--fast-dev-run", declarations=[])
    assert result.exit_code == 2
    assert message in result.output
    assert not run_dir(tmp_path).exists()


def test_help_lists_every_setting_with_its_default():
    result = CliRunner().invoke(main, ["glacier", "train", "--help"], terminal_width=200)
    assert result.exit_code == 0
    assert "--add-hs / --no-add-hs" in result.output
    assert "--pe-embed-k INTEGER" in result.output
    assert "[default: 14]" in result.output
    assert "MS_PRED_DATA_ROOT" in result.output
