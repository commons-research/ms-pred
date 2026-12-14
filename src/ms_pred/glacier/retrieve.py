"""GLACIER retrieval behind ``ms-pred glacier retrieve``.

Predicts a spectrum for every candidate structure with ``ms_pred.glacier.predict``, then ranks each
spectrum's candidates with ``ms_pred.retrieval.retrieval_benchmark``, once per distance function.
"""
from pathlib import Path
from types import SimpleNamespace

from ms_pred.glacier.predict import predict
from ms_pred.retrieval import retrieval_benchmark

PRED_NAME = "preds.hdf5"


def clear_prediction_outputs(save_dir: Path, pred_name: str) -> None:
    """Delete earlier prediction files; reading ``pred_name`` would also pick up stale shard and chunk files."""
    stem, suffix = Path(pred_name).stem, Path(pred_name).suffix
    for pattern in (f"{stem}{suffix}", f"{stem}_shard*{suffix}", f"{stem}_chunk_*{suffix}"):
        for path in save_dir.glob(pattern):
            if path.is_file():
                path.unlink()


def retrieve(options: dict) -> list[Path]:
    """Predict ``options["candidates"]`` into ``save_dir`` and rank them; returns one evaluation YAML per distance.

    ``options`` holds the ``ms-pred glacier retrieve`` options, with ``save_dir`` resolved.
    """
    options = {k: str(v) if isinstance(v, Path) else v for k, v in options.items()}
    save_dir = Path(options["save_dir"])
    save_dir.mkdir(parents=True, exist_ok=True)
    clear_prediction_outputs(save_dir, PRED_NAME)
    predict({
        "checkpoint": options["checkpoint"], "labels": options["candidates"], "save_dir": options["save_dir"],
        "out_name": PRED_NAME, "subset": "none", "dataset": options["dataset"], "split": None,
        "gpu": options["gpu"], "num_gpu_workers": options["num_gpu_workers"],
        "num_cpu_workers": options["num_cpu_workers"], "batch_size": options["batch_size"],
        "prefetch_factor": options["prefetch_factor"], "feat_cache_size": options["feat_cache_size"],
        "collision_energy_unit": options["collision_energy_unit"],
        "dedup": True, "sparse_k": options["sparse_k"], "num_h5_chunks": options["num_h5_chunks"],
        "local_write_dir": options["local_write_dir"], "write": True, "debug": False,
    })
    return [retrieval_benchmark.main(SimpleNamespace(
        dataset=options["dataset"], data_root=options["data_root"], formula_dir_name=options["formula_dir_name"],
        pred_file=str(save_dir / PRED_NAME), outfile=None, dist_fn=dist_fn,
        ignore_parent_peak=options["ignore_parent_peak"], num_bins=options["num_bins"],
        upper_limit=options["upper_limit"], pool_fn=options["pool_fn"], num_cpu_workers=options["num_cpu_workers"],
        true_labels=options["true_labels"], full_labels=options["candidates"], binned_pred=True,
        sqrt_inten=options["sqrt_inten"],
    )) for dist_fn in options["dist_fns"]]
