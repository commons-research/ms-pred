"""``ms-pred glacier`` commands.

Heavy modules (torch, the GLACIER model) are imported inside each command so that
``ms-pred --help`` and ``ms-pred version`` stay fast.
"""
from datetime import datetime
from pathlib import Path

import click

from ms_pred.config_cli import (config_options, fixed_options, read_config_yaml, reject_fixed, resolve_configs,
                                write_config_yaml)
from ms_pred.glacier.config import GlacierFinetuneConfig, GlacierModelConfig, GlacierTrainConfig

_EXISTING_FILE = click.Path(exists=True, dir_okay=False, path_type=Path)


@click.group()
def glacier():
    """GLACIER: single-stage multi-breakpoint fragment and intensity prediction."""


def _run_options(command):
    """Options shared by the commands that train one Run."""
    for option in reversed([
        click.option("--config", "config_path", type=_EXISTING_FILE, default=None,
                     help="YAML of config values that differ from the defaults; command-line flags override it."),
        click.option("--overwrite/--no-overwrite", default=False, show_default=True,
                     help="Replace an existing Run directory."),
        click.option("--fast-dev-run/--no-fast-dev-run", default=False, show_default=True,
                     help="Lightning fast_dev_run: one train, val and test batch; saves those weights as best.ckpt."),
        click.option("--overfit-batches", type=click.FloatRange(min=0), default=0.0, show_default=True,
                     help="Lightning overfit_batches: train on this many batches (or this fraction if < 1)."),
    ]):
        command = option(command)
    return command


def _create_run_dir(run_dir: Path, overwrite: bool, *configs) -> None:
    """Create ``run_dir`` holding ``config.yaml``, on rank 0 only.

    Multi-device Lightning re-runs the command for every other rank; only rank 0 owns the Run directory.
    """
    import shutil

    from pytorch_lightning.utilities import rank_zero_only

    if rank_zero_only.rank != 0:
        return
    if run_dir.exists():
        if not overwrite:
            raise click.ClickException(f"Run directory {run_dir} already exists; pass --overwrite to replace it.")
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True)
    write_config_yaml(run_dir / "config.yaml", *configs)


def _lightning_overfit(overfit_batches: float):
    return int(overfit_batches) if overfit_batches >= 1 else overfit_batches


@glacier.command()
@_run_options
@config_options(GlacierModelConfig, GlacierTrainConfig)
@click.pass_context
def train(ctx, config_path, overwrite, fast_dev_run, overfit_batches, **_):
    """Pretrain GLACIER: one Run, written to <results-root>/glacier/<dataset>/<split>_seed<seed>/.

    Settings resolve as defaults < --config YAML < command-line flags (and environment
    variables). The Run directory gets the resolved config.yaml, best.ckpt and TensorBoard logs.
    """
    try:
        model_config, train_config = resolve_configs(
            ctx, read_config_yaml(config_path) if config_path else {}, GlacierModelConfig, GlacierTrainConfig)
    except ValueError as e:
        raise click.UsageError(str(e)) from e

    from ms_pred.glacier.train import train as run_train

    _create_run_dir(train_config.run_dir, overwrite, model_config, train_config)
    run_train(model_config, train_config, fast_dev_run=fast_dev_run,
              overfit_batches=_lightning_overfit(overfit_batches))


@glacier.command()
@_run_options
@config_options(GlacierFinetuneConfig)
@fixed_options(GlacierModelConfig)
@click.pass_context
def finetune(ctx, config_path, overwrite, fast_dev_run, overfit_batches, **_):
    """Contrastive fine-tuning of a pretrained checkpoint: one Run, written to
    <results-root>/glacier_finetune/<dataset>/<split>_seed<seed>/.

    Architecture, featurization and support declarations come from --checkpoint; only data,
    optimizer, trainer, decoy and contrastive settings are configurable. Settings resolve as
    defaults < --config YAML < command-line flags. The Run directory gets the resolved
    config.yaml (including the source checkpoint), best.ckpt and TensorBoard logs.
    """
    yaml_values = read_config_yaml(config_path) if config_path else {}
    reject_fixed(ctx, yaml_values, GlacierModelConfig,
                 "Architecture and featurization settings come from the --checkpoint and cannot be changed.")
    try:
        (finetune_config,) = resolve_configs(ctx, yaml_values, GlacierFinetuneConfig)
    except ValueError as e:
        raise click.UsageError(str(e)) from e

    from ms_pred.glacier.train import finetune as run_finetune

    _create_run_dir(finetune_config.run_dir, overwrite, finetune_config)
    run_finetune(finetune_config, fast_dev_run=fast_dev_run, overfit_batches=_lightning_overfit(overfit_batches))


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
