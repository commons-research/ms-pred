"""``ms-pred glacier finetune`` from a ``glacier train`` checkpoint on ``glacier_tiny``, on CPU,
then ``ms-pred glacier retrieve`` with the fine-tuned checkpoint: train -> finetune -> retrieve."""
import pytest
import yaml
from click.testing import CliRunner

from ms_pred.cli import main
from tests._devices import CPU
from tests.test_glacier_train import ADDUCTS, DATA_ROOT, INSTRUMENTS, train

torch = pytest.importorskip("torch")

PUBCHEM_MAP = DATA_ROOT / "glacier_tiny" / "pubchem_formulae_inchikey.hdf5"
CANDIDATES = DATA_ROOT / "glacier_tiny" / "retrieval" / "cands_df_split_1_4.tsv"
LABELS = DATA_ROOT / "glacier_tiny" / "labels.tsv"
SMALL = ["--num-decoys", "2", "--num-fixed-decoys", "2", "--decoy-pool-size", "4", "--pubchem-map-path",
         str(PUBCHEM_MAP), "--num-workers", "0", "--batch-size", "4"]


@pytest.fixture(scope="module")
def pretrained(tmp_path_factory):
    tmp_path = tmp_path_factory.mktemp("pretrain")
    result = train(tmp_path, "--fast-dev-run")
    assert result.exit_code == 0, result.output
    return tmp_path / "results" / "glacier" / "glacier_tiny" / "split_1_seed1" / "best.ckpt"


def finetune(tmp_path, *args, device=CPU):
    command = ["glacier", "finetune", "--data-root", str(DATA_ROOT), "--dataset", "glacier_tiny",
               "--results-root", str(tmp_path / "results"), *SMALL, *device.trainer_flags, *args]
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


@pytest.fixture(scope="module")
def finetuned(tmp_path_factory, pretrained):
    tmp_path = tmp_path_factory.mktemp("finetune")
    result = finetune(tmp_path, "--checkpoint", str(pretrained), "--fast-dev-run")
    assert result.exit_code == 0, result.output
    return run_dir(tmp_path) / "best.ckpt"


def retrieve(save_dir, checkpoint, *args):
    command = ["glacier", "retrieve", "--checkpoint", str(checkpoint), "--data-root", str(DATA_ROOT),
               "--dataset", "glacier_tiny", "--candidates", str(CANDIDATES), "--save-dir", str(save_dir),
               "--num-cpu-workers", "1", "--batch-size", "4", *args]
    return CliRunner().invoke(main, command)


def test_retrieve_ranks_each_test_spectrum_among_its_candidates_with_both_distances(tmp_path, finetuned):
    save_dir = tmp_path / "retrieval"
    result = retrieve(save_dir, finetuned)
    assert result.exit_code == 0, result.output
    for dist_fn in ("entropy", "cos"):
        evaluation = yaml.safe_load((save_dir / f"rerank_eval_{dist_fn}.yaml").read_text())
        ranked = {entry["spec_name"]: entry for entry in evaluation["individuals"]}
        assert set(ranked) == {"tiny_07", "tiny_08"}
        for entry in ranked.values():
            assert entry["decoys_in_full"] == 4
            assert entry["ind_recovered"] in {1, 2, 3, 4}
        assert evaluation["metrics"]["hit_rate_at_4"] == 1.0
        assert str(save_dir / f"rerank_eval_{dist_fn}.yaml") in result.output


@pytest.fixture(scope="module")
def pretrained_nce(tmp_path_factory):
    tmp_path = tmp_path_factory.mktemp("pretrain_nce")
    result = train(tmp_path, "--fast-dev-run", declarations=[*ADDUCTS, *INSTRUMENTS, "--collision-energy-unit", "nce"])
    assert result.exit_code == 0, result.output
    return tmp_path / "results" / "glacier" / "glacier_tiny" / "split_1_seed1" / "best.ckpt"


@pytest.fixture(scope="module")
def finetuned_nce(tmp_path_factory, pretrained_nce):
    tmp_path = tmp_path_factory.mktemp("finetune_nce")
    result = finetune(tmp_path, "--checkpoint", str(pretrained_nce), "--fast-dev-run")
    assert result.exit_code == 0, result.output
    return run_dir(tmp_path) / "best.ckpt"


def test_finetuning_inherits_the_pretrained_collision_energy_unit(pretrained_nce, finetuned_nce):
    for path in (pretrained_nce, finetuned_nce):
        saved = torch.load(path, map_location="cpu", weights_only=False)
        assert saved["training_metadata"]["collision_energy_unit"] == "nce"


@pytest.fixture(scope="module")
def pretrained_without_unit(tmp_path_factory, pretrained):
    saved = torch.load(pretrained, map_location="cpu", weights_only=False)
    saved["training_metadata"].pop("collision_energy_unit")
    saved["hyper_parameters"].pop("collision_energy_unit")
    legacy = tmp_path_factory.mktemp("legacy") / "legacy.ckpt"
    torch.save(saved, legacy)
    return legacy


def test_a_checkpoint_without_a_declared_unit_predicts_and_finetunes_as_ev(tmp_path, pretrained_without_unit):
    assert predict(tmp_path / "predict", pretrained_without_unit).exit_code == 0
    result = predict(tmp_path / "refused", pretrained_without_unit, "--collision-energy-unit", "nce")
    assert result.exit_code != 0
    assert "'nce'" in result.output and "'ev'" in result.output
    result = finetune(tmp_path, "--checkpoint", str(pretrained_without_unit), "--fast-dev-run")
    assert result.exit_code == 0, result.output
    from ms_pred.glacier.model import GlacierModel
    model = GlacierModel.load_from_checkpoint(run_dir(tmp_path) / "best.ckpt", map_location="cpu")
    assert model.collision_energy_unit == "ev"


def test_retrieve_with_the_wrong_collision_energy_unit_is_refused_naming_both_units(tmp_path, finetuned_nce):
    save_dir = tmp_path / "retrieval"
    result = retrieve(save_dir, finetuned_nce)  # defaults to ev
    assert result.exit_code != 0
    assert "'ev'" in result.output and "'nce'" in result.output
    assert not list(save_dir.glob("preds*.hdf5"))
    assert not list(save_dir.glob("rerank_eval_*"))


def test_retrieve_with_the_checkpoints_collision_energy_unit_succeeds(tmp_path, finetuned_nce):
    result = retrieve(tmp_path / "retrieval", finetuned_nce, "--collision-energy-unit", "nce", "--dist-fn", "cos")
    assert result.exit_code == 0, result.output
    assert (tmp_path / "retrieval" / "rerank_eval_cos.yaml").is_file()


def predict(save_dir, checkpoint, *args):
    command = ["glacier", "predict", "--checkpoint", str(checkpoint), "--labels", str(LABELS),
               "--save-dir", str(save_dir), "--num-cpu-workers", "0", "--batch-size", "4", *args]
    return CliRunner().invoke(main, command)


def test_predict_with_the_wrong_collision_energy_unit_is_refused_naming_both_units(tmp_path, finetuned_nce):
    result = predict(tmp_path / "predict", finetuned_nce)  # defaults to ev
    assert result.exit_code != 0
    assert "'ev'" in result.output and "'nce'" in result.output
    assert not (tmp_path / "predict" / "preds.hdf5").exists()


def test_predict_with_the_checkpoints_collision_energy_unit_succeeds(tmp_path, finetuned_nce):
    result = predict(tmp_path / "predict", finetuned_nce, "--collision-energy-unit", "nce")
    assert result.exit_code == 0, result.output
    assert (tmp_path / "predict" / "preds.hdf5").is_file()


def test_predict_defaults_to_ev_and_refuses_nce_for_an_ev_checkpoint(tmp_path, pretrained):
    assert predict(tmp_path / "ev", pretrained).exit_code == 0
    result = predict(tmp_path / "nce", pretrained, "--collision-energy-unit", "nce")
    assert result.exit_code != 0
    assert "'nce'" in result.output and "'ev'" in result.output


def test_retrieve_scores_only_the_requested_distance(tmp_path, finetuned):
    save_dir = tmp_path / "retrieval"
    result = retrieve(save_dir, finetuned, "--dist-fn", "cos")
    assert result.exit_code == 0, result.output
    assert (save_dir / "rerank_eval_cos.yaml").is_file()
    assert not (save_dir / "rerank_eval_entropy.yaml").exists()


def test_finetune_run_config_declares_the_conditions_inherited_from_the_checkpoint(pretrained_nce, finetuned_nce):
    config = yaml.safe_load((finetuned_nce.parent / "config.yaml").read_text())
    saved = torch.load(pretrained_nce, map_location="cpu", weights_only=False)["training_metadata"]
    assert config["collision_energy_unit"] == "nce"
    assert config["supported_adducts"] == saved["supported_adducts"] == ["[M+H]+"]
    assert config["supported_instruments"] == saved["supported_instruments"]


def test_finetune_run_config_round_trips_through_config(tmp_path, pretrained_nce, finetuned_nce):
    result = finetune(tmp_path, "--config", str(finetuned_nce.parent / "config.yaml"), "--fast-dev-run")
    assert result.exit_code == 0, result.output
    config = yaml.safe_load((run_dir(tmp_path) / "config.yaml").read_text())
    assert config["collision_energy_unit"] == "nce"


@pytest.mark.parametrize("key,value", [("collision_energy_unit", "ev"), ("supported_adducts", ["[M+Na]+"]),
                                       ("supported_instruments", ["QTOF"])])
def test_finetune_config_conditions_that_differ_from_the_checkpoint_are_rejected(
        tmp_path, pretrained_nce, finetuned_nce, key, value):
    config = yaml.safe_load((finetuned_nce.parent / "config.yaml").read_text())
    config[key] = value
    path = tmp_path / "finetune.yaml"
    path.write_text(yaml.safe_dump(config))
    result = finetune(tmp_path, "--config", str(path), "--fast-dev-run")
    assert result.exit_code == 2
    assert key in result.output and "checkpoint" in result.output
    assert not run_dir(tmp_path).exists()


def test_finetune_config_conditions_equal_to_a_checkpoint_declaring_no_unit_are_accepted_as_ev(
        tmp_path, pretrained_without_unit):
    path = tmp_path / "finetune.yaml"
    path.write_text(yaml.safe_dump({"checkpoint": str(pretrained_without_unit), "collision_energy_unit": "ev"}))
    result = finetune(tmp_path, "--config", str(path), "--fast-dev-run")
    assert result.exit_code == 0, result.output
    config = yaml.safe_load((run_dir(tmp_path) / "config.yaml").read_text())
    assert config["collision_energy_unit"] == "ev"
