"""``ms-pred glacier retrieve`` with a ``glacier finetune`` checkpoint on ``glacier_tiny``, on CPU.

The last step of the command-line chain train -> finetune -> retrieve.
"""
import pytest
import yaml
from click.testing import CliRunner

from ms_pred.cli import main
from tests.test_glacier_finetune import finetune, pretrained  # noqa: F401  (pretrained is a fixture)
from tests.test_glacier_finetune import run_dir as finetune_run_dir
from tests.test_glacier_train import DATA_ROOT

pytest.importorskip("torch")

CANDIDATES = DATA_ROOT / "glacier_tiny" / "retrieval" / "cands_df_split_1_4.tsv"


@pytest.fixture(scope="module")
def finetuned(tmp_path_factory, pretrained):  # noqa: F811
    tmp_path = tmp_path_factory.mktemp("finetune")
    result = finetune(tmp_path, "--checkpoint", str(pretrained), "--fast-dev-run")
    assert result.exit_code == 0, result.output
    return finetune_run_dir(tmp_path) / "best.ckpt"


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


def test_retrieve_scores_only_the_requested_distance(tmp_path, finetuned):
    save_dir = tmp_path / "retrieval"
    result = retrieve(save_dir, finetuned, "--dist-fn", "cos")
    assert result.exit_code == 0, result.output
    assert (save_dir / "rerank_eval_cos.yaml").is_file()
    assert not (save_dir / "rerank_eval_entropy.yaml").exists()
