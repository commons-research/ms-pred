"""The whole GLACIER command line on ``glacier_tiny``: train -> finetune -> predict -> retrieve, on CPU and GPU."""
import numpy as np
import pandas as pd
import pytest
import yaml
from click.testing import CliRunner

from ms_pred.cli import main
from ms_pred.common import PredSpecDB
from tests.test_glacier_finetune import finetune, retrieve
from tests.test_glacier_finetune import run_dir as finetune_run_dir
from tests.test_glacier_train import DATA_ROOT, ON_CPU, ON_GPU, train
from tests.test_glacier_train import run_dir as train_run_dir

torch = pytest.importorskip("torch")

LABELS = DATA_ROOT / "glacier_tiny" / "labels.tsv"


def _on_gpu():
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available on this host")
    return ON_GPU, "--gpu"


def _on_cpu():
    return ON_CPU, "--no-gpu"


class _CudaUse:
    """Whether the model touched CUDA memory since the last ``reset``; always False on CPU."""

    def __init__(self, gpu: bool):
        self.gpu = gpu

    def reset(self):
        if self.gpu:
            torch.cuda.reset_peak_memory_stats()

    def used(self) -> bool:
        return self.gpu and torch.cuda.max_memory_allocated() > 0


@pytest.mark.integration
@pytest.mark.parametrize("device", [pytest.param(_on_cpu, id="cpu"),
                                    pytest.param(_on_gpu, id="gpu", marks=pytest.mark.gpu)])
def test_train_finetune_predict_retrieve(tmp_path, device):
    trainer_device, inference_device = device()
    cuda = _CudaUse(inference_device == "--gpu")

    result = train(tmp_path, "--fast-dev-run", device=trainer_device)
    assert result.exit_code == 0, result.output
    pretrained = train_run_dir(tmp_path)
    assert {"config.yaml", "best.ckpt"} <= {p.name for p in pretrained.iterdir()}

    result = finetune(tmp_path, "--checkpoint", str(pretrained / "best.ckpt"), "--fast-dev-run",
                      device=trainer_device)
    assert result.exit_code == 0, result.output
    finetuned = finetune_run_dir(tmp_path)
    assert {"config.yaml", "best.ckpt"} <= {p.name for p in finetuned.iterdir()}
    assert yaml.safe_load((finetuned / "config.yaml").read_text())["checkpoint"] == str(pretrained / "best.ckpt")

    cuda.reset()
    result = CliRunner().invoke(main, [
        "glacier", "predict", "--checkpoint", str(finetuned / "best.ckpt"), "--labels", str(LABELS),
        "--save-dir", str(tmp_path / "predict"), "--num-cpu-workers", "0", "--batch-size", "4", inference_device,
    ])
    assert result.exit_code == 0, result.output
    assert cuda.used() == cuda.gpu
    labels = pd.read_csv(LABELS, sep="\t")
    db = PredSpecDB(tmp_path / "predict" / "preds.hdf5", mode="r")
    try:
        for row in labels.itertuples(index=False):
            for collision_energy in (20, 40):
                spectrum = db.read(f"pred_{row.spec}", collision_energy, f"ikey {row.inchikey}")
                assert np.isfinite(spectrum.intens).all() and (spectrum.intens >= 0).all()
                assert spectrum.intens.max() > 0
    finally:
        db.close()

    cuda.reset()
    result = retrieve(tmp_path / "retrieval", finetuned / "best.ckpt", inference_device)
    assert result.exit_code == 0, result.output
    assert cuda.used() == cuda.gpu
    for dist_fn in ("entropy", "cos"):
        evaluation = yaml.safe_load((tmp_path / "retrieval" / f"rerank_eval_{dist_fn}.yaml").read_text())
        ranks = {entry["spec_name"]: entry["ind_recovered"] for entry in evaluation["individuals"]}
        assert set(ranks) == {"tiny_07", "tiny_08"}
        assert set(ranks.values()) <= {1, 2, 3, 4}
