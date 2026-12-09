"""``ms-pred glacier finetune`` from a ``glacier train`` checkpoint on ``glacier_tiny``, on CPU."""
import pytest
import yaml
from click.testing import CliRunner

from ms_pred.cli import main
from tests.test_glacier_train import DATA_ROOT, train

torch = pytest.importorskip("torch")

PUBCHEM_MAP = DATA_ROOT / "glacier_tiny" / "pubchem_formulae_inchikey.hdf5"
SMALL = ["--num-decoys", "2", "--num-fixed-decoys", "2", "--decoy-pool-size", "4", "--pubchem-map-path",
         str(PUBCHEM_MAP), "--num-workers", "0", "--batch-size", "4", "--accelerator", "cpu"]


@pytest.fixture(scope="module")
def pretrained(tmp_path_factory):
    tmp_path = tmp_path_factory.mktemp("pretrain")
    result = train(tmp_path, "--fast-dev-run")
    assert result.exit_code == 0, result.output
    return tmp_path / "results" / "glacier" / "glacier_tiny" / "split_1_seed1" / "best.ckpt"


def finetune(tmp_path, *args):
    command = ["glacier", "finetune", "--data-root", str(DATA_ROOT), "--dataset", "glacier_tiny",
               "--results-root", str(tmp_path / "results"), *SMALL, *args]
    return CliRunner().invoke(main, command)


def run_dir(tmp_path):
    return tmp_path / "results" / "glacier_finetune" / "glacier_tiny" / "split_1_seed1"


def test_finetune_uses_checkpoint_architecture_and_configured_optimizer(tmp_path, pretrained):
    result = finetune(tmp_path, "--checkpoint", str(pretrained), "--fast-dev-run", "--learning-rate", "0.003",
                      "--weight-decay", "0.01", "--lr-decay-rate", "0.5", "--warmup", "7",
                      "--contrastive-loss-fn", "cosine", "--sinkhorn-tau", "0.2")
    assert result.exit_code == 0, result.output
    run = run_dir(tmp_path)
    config = yaml.safe_load((run / "config.yaml").read_text())
    assert config["checkpoint"] == str(pretrained)
    assert "hidden_size" not in config

    saved = torch.load(run / "best.ckpt", map_location="cpu", weights_only=False)
    decay_group = saved["optimizer_states"][0]["param_groups"][0]
    assert (decay_group["initial_lr"], decay_group["weight_decay"]) == (0.003, 0.01)
    hparams = saved["hyper_parameters"]
    assert (hparams["hidden_size"], hparams["pe_embed_k"]) == (8, 14)
    assert (hparams["lr_decay_rate"], hparams["warmup"], hparams["contr_loss_fn"]) == (0.5, 7, "cosine")
    assert hparams["sk_tau"] == 0.2
    assert saved["training_metadata"]["supported_adducts"] == ["[M+H]+"]

    from ms_pred.glacier.model import GlacierModel
    model = GlacierModel.load_from_checkpoint(run / "best.ckpt", map_location="cpu")
    assert model.contr_loss_fn == model.cos_loss_sparse


@pytest.mark.parametrize("args,yaml_text,named", [
    (["--hidden-size", "16"], None, "hidden_size"),
    (["--no-add-hs"], None, "add_hs"),
    ([], "pe_embed_k: 6\nmulti_hop_max_dist: 3\n", "pe_embed_k, multi_hop_max_dist"),
])
def test_architecture_settings_are_rejected(tmp_path, pretrained, args, yaml_text, named):
    if yaml_text is not None:
        config = tmp_path / "finetune.yaml"
        config.write_text(yaml_text)
        args = [*args, "--config", str(config)]
    result = finetune(tmp_path, "--checkpoint", str(pretrained), "--fast-dev-run", *args)
    assert result.exit_code == 2
    assert "Architecture and featurization settings come from the --checkpoint" in result.output
    assert f"Remove: {named}." in result.output
    assert not run_dir(tmp_path).exists()


def test_checkpoint_is_required(tmp_path):
    result = finetune(tmp_path, "--fast-dev-run")
    assert result.exit_code == 2
    assert "Pass --checkpoint" in result.output
    assert not run_dir(tmp_path).exists()


def test_help_hides_architecture_settings():
    result = CliRunner().invoke(main, ["glacier", "finetune", "--help"], terminal_width=200)
    assert result.exit_code == 0
    assert "--contrastive-threshold FLOAT" in result.output
    assert "--hidden-size" not in result.output
