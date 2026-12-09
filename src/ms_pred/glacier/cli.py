"""``ms-pred glacier`` commands.

Heavy modules (torch, the GLACIER model) are imported inside each command so that
``ms-pred --help`` and ``ms-pred version`` stay fast.
"""
from datetime import datetime
from pathlib import Path

import click

_EXISTING_FILE = click.Path(exists=True, dir_okay=False, path_type=Path)


@click.group()
def glacier():
    """GLACIER: single-stage multi-breakpoint fragment and intensity prediction."""


@glacier.command()
@click.option("--checkpoint", type=_EXISTING_FILE, required=True, help="GLACIER checkpoint (.ckpt) to predict with.")
@click.option("--labels", type=_EXISTING_FILE, required=True,
              help="Labels TSV with spec, smiles, ionization, collision_energies and optional instrument columns.")
@click.option("--save-dir", type=click.Path(file_okay=False, path_type=Path),
              default=lambda: Path("results") / f"{datetime.now().astimezone():%Y_%m_%d}_glacier_predict",
              show_default="results/<date>_glacier_predict", help="Directory for predictions, args.yaml and logs.")
@click.option("--out-name", default="preds.hdf5", show_default=True, help="Prediction file name inside --save-dir.")
@click.option("--subset", type=click.Choice(["none", "train_only", "test_only"]), default="none", show_default=True,
              help="Keep only labels rows in this fold of --split.")
@click.option("--dataset", default=None, help="Dataset under data/spec_datasets holding the split; needed for --subset.")
@click.option("--split", default=None, help="Split name in <dataset>/splits, without .tsv; needed for --subset.")
@click.option("--gpu/--no-gpu", default=False, show_default=True, help="Run the model on CUDA when available.")
@click.option("--num-gpu-workers", type=click.IntRange(min=0), default=0, show_default=True,
              help="GPU shards (processes). 0/1: one GPU. >1: shard molecules across that many GPUs, "
                   "each writing its own shard file.")
@click.option("--num-cpu-workers", type=click.IntRange(min=0), default=32, show_default=True,
              help="DataLoader worker processes used for featurization (per GPU shard).")
@click.option("--batch-size", type=click.IntRange(min=1), default=64, show_default=True)
@click.option("--prefetch-factor", type=click.IntRange(min=1), default=4, show_default=True)
@click.option("--feat-cache-size", type=click.IntRange(min=0), default=8192, show_default=True,
              help="Approximate per-shard featurization cache budget, divided across DataLoader workers.")
@click.option("--dedup/--no-dedup", default=True, show_default=True,
              help="Featurize each molecule once across its collision energies. --no-dedup re-featurizes "
                   "every row, to stress-test featurization throughput.")
@click.option("--sparse-k", type=click.IntRange(min=1), default=100, show_default=True,
              help="Peaks kept per spectrum (highest intensity first).")
@click.option("--num-h5-chunks", type=click.IntRange(min=1), default=1, show_default=True)
@click.option("--local-write-dir", type=click.Path(file_okay=False, path_type=Path), default=None,
              help="Node-local scratch directory: shard files are written there first and moved to "
                   "--save-dir after they close cleanly.")
@click.option("--write/--no-write", default=True, show_default=True,
              help="--no-write runs the full pipeline but skips HDF5 writing (benchmarking only).")
@click.option("--debug/--no-debug", default=False, show_default=True,
              help="Predict only the first 1000 labels rows, without worker processes.")
def predict(**options):
    """Predict spectra for every molecule and collision energy in a labels file.

    Refuses adducts and instruments the checkpoint was not trained on.
    """
    if options["subset"] != "none" and (options["dataset"] is None or options["split"] is None):
        raise click.UsageError("--subset needs --dataset and --split.")

    from ms_pred.common.adduct_validation import UntrainedAdductError, UntrainedInstrumentError
    from ms_pred.glacier.predict import predict as run_predict

    try:
        run_predict({k: str(v) if isinstance(v, Path) else v for k, v in options.items()})
    except (UntrainedAdductError, UntrainedInstrumentError) as e:
        raise click.ClickException(str(e)) from e
