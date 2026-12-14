"""``ms-pred glacier`` commands.

Heavy modules (torch, the GLACIER model) are imported inside each command so that
``ms-pred --help`` and ``ms-pred version`` stay fast.
"""
import dataclasses
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

import click

from ms_pred.collision_energy_units import COLLISION_ENERGY_UNITS, DEFAULT_COLLISION_ENERGY_UNIT
from ms_pred.config_cli import (config_options, fixed_options, read_config_yaml, reject_fixed, resolve_configs,
                                stack_options, write_config_yaml)
from ms_pred.glacier.config import (GlacierFinetuneConfig, GlacierInheritedConditions, GlacierModelConfig,
                                    GlacierTrainConfig)
from ms_pred.labels_subset import check_subset_options, subset_options

_EXISTING_FILE = click.Path(exists=True, dir_okay=False, path_type=Path)


@click.group()
def glacier():
    """GLACIER: single-stage multi-breakpoint fragment and intensity prediction."""


_run_options = stack_options([  # shared by the commands that train one Run
    click.option("--config", "config_path", type=_EXISTING_FILE, default=None,
                 help="YAML of config values that differ from the defaults; command-line flags override it."),
    click.option("--overwrite/--no-overwrite", default=False, show_default=True,
                 help="Replace an existing Run directory."),
    click.option("--fast-dev-run/--no-fast-dev-run", default=False, show_default=True,
                 help="Lightning fast_dev_run: one train, val and test batch; saves those weights as best.ckpt."),
    click.option("--overfit-batches", type=click.FloatRange(min=0), default=0.0, show_default=True,
                 help="Lightning overfit_batches: train on this many batches (or this fraction if < 1)."),
])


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
    config.yaml (including the source checkpoint and the supported adducts, supported instruments
    and collision energy unit inherited from it), best.ckpt and TensorBoard logs. A --config may
    repeat those inherited conditions, but only as the checkpoint declares them.
    """
    yaml_values = read_config_yaml(config_path) if config_path else {}
    reject_fixed(ctx, yaml_values, GlacierModelConfig,
                 "Architecture and featurization settings come from the --checkpoint and cannot be changed.")
    inherited_names = [f.name for f in dataclasses.fields(GlacierInheritedConditions)]
    declared = {name: yaml_values.pop(name) for name in inherited_names if name in yaml_values}
    from ms_pred.common.adduct_validation import read_checkpoint_conditions

    try:
        (finetune_config,) = resolve_configs(ctx, yaml_values, GlacierFinetuneConfig)
        conditions = read_checkpoint_conditions(finetune_config.checkpoint)
    except ValueError as e:
        raise click.UsageError(str(e)) from e
    for name, value in declared.items():
        if (sorted(value) if isinstance(value, list) else value) != conditions[name]:
            raise click.UsageError(
                f"Config key {name!r} is {value!r} but the checkpoint {finetune_config.checkpoint} declares "
                f"{conditions[name]!r}; a fine-tuned Run inherits it, so remove the key or fix the checkpoint.")

    from ms_pred.glacier.train import finetune as run_finetune

    _create_run_dir(finetune_config.run_dir, overwrite, finetune_config, GlacierInheritedConditions(
        **{name: tuple(value) if isinstance(value, list) else value for name, value in conditions.items()}))
    run_finetune(finetune_config, fast_dev_run=fast_dev_run, overfit_batches=_lightning_overfit(overfit_batches))


_checkpoint_option = click.option("--checkpoint", type=_EXISTING_FILE, required=True,
                                   help="GLACIER checkpoint (.ckpt) to predict with.")
_inference_options = stack_options([  # shared by the commands that predict spectra
    click.option("--gpu/--no-gpu", default=False, show_default=True, help="Run the model on CUDA when available."),
    click.option("--num-gpu-workers", type=click.IntRange(min=0), default=0, show_default=True,
                 help="GPU shards (processes). 0/1: one GPU. >1: shard molecules across that many GPUs, "
                      "each writing its own shard file."),
    click.option("--batch-size", type=click.IntRange(min=1), default=64, show_default=True),
    click.option("--prefetch-factor", type=click.IntRange(min=1), default=4, show_default=True),
    click.option("--feat-cache-size", type=click.IntRange(min=0), default=8192, show_default=True,
                 help="Approximate per-shard featurization cache budget, divided across DataLoader workers."),
    click.option("--collision-energy-unit", type=click.Choice(COLLISION_ENERGY_UNITS),
                 default=DEFAULT_COLLISION_ENERGY_UNIT, show_default=True,
                 help="Unit of the collision energies in the input. Refused unless it is the unit the "
                      "checkpoint was trained on; checkpoints that declare no unit take eV."),
    click.option("--sparse-k", type=click.IntRange(min=1), default=100, show_default=True,
                 help="Peaks kept per spectrum (highest intensity first)."),
    click.option("--num-h5-chunks", type=click.IntRange(min=1), default=1, show_default=True),
    click.option("--local-write-dir", type=click.Path(file_okay=False, path_type=Path), default=None,
                 help="Node-local scratch directory: shard files are written there first and moved to "
                      "--save-dir after they close cleanly."),
])


@contextmanager
def _refuse_untrained_conditions():
    """Turn the checkpoint's refusal of untrained adducts, instruments and collision energy units into a CLI error."""
    from ms_pred.common.adduct_validation import (UntrainedAdductError, UntrainedCollisionEnergyUnitError,
                                                  UntrainedInstrumentError)

    try:
        yield
    except (UntrainedAdductError, UntrainedInstrumentError, UntrainedCollisionEnergyUnitError) as e:
        raise click.ClickException(str(e)) from e


@glacier.command()
@_checkpoint_option
@click.option("--labels", type=_EXISTING_FILE, required=True,
              help="Labels TSV with spec, smiles, ionization, collision_energies and optional instrument columns.")
@click.option("--save-dir", type=click.Path(file_okay=False, path_type=Path),
              default=lambda: Path("results") / f"{datetime.now().astimezone():%Y_%m_%d}_glacier_predict",
              show_default="results/<date>_glacier_predict", help="Directory for predictions, args.yaml and logs.")
@click.option("--out-name", default="preds.hdf5", show_default=True, help="Prediction file name inside --save-dir.")
@subset_options
@click.option("--num-cpu-workers", type=click.IntRange(min=0), default=32, show_default=True,
              help="DataLoader worker processes used for featurization (per GPU shard).")
@_inference_options
@click.option("--dedup/--no-dedup", default=True, show_default=True,
              help="Featurize each molecule once across its collision energies. --no-dedup re-featurizes "
                   "every row, to stress-test featurization throughput.")
@click.option("--write/--no-write", default=True, show_default=True,
              help="--no-write runs the full pipeline but skips HDF5 writing (benchmarking only).")
@click.option("--debug/--no-debug", default=False, show_default=True,
              help="Predict only the first 1000 labels rows, without worker processes.")
def predict(**options):
    """Predict spectra for every molecule and collision energy in a labels file.

    Refuses adducts, instruments and a collision energy unit the checkpoint was not trained on.
    """
    check_subset_options(options["subset"], options["dataset"], options["split"])

    from ms_pred.glacier.predict import predict as run_predict

    with _refuse_untrained_conditions():
        run_predict({k: str(v) if isinstance(v, Path) else v for k, v in options.items()})


@glacier.command()
@_checkpoint_option
@click.option("--candidates", type=_EXISTING_FILE, required=True,
              help="Candidates TSV, one row per spectrum and candidate structure, with spec, smiles, inchikey, "
                   "ionization, collision_energies and optional instrument columns, such as "
                   "<dataset>/retrieval/cands_df_<split>_<k>.tsv.")
@click.option("--dataset", required=True,
              help="Dataset under --data-root holding the spectra's labels.tsv and subformulae/.")
@click.option("--data-root", type=click.Path(file_okay=False, path_type=Path), default=Path("data/spec_datasets"),
              envvar="MS_PRED_DATA_ROOT", show_envvar=True, show_default=True, help="Directory holding the datasets.")
@click.option("--true-labels", type=_EXISTING_FILE, default=None,
              help="Labels TSV of the spectra to rank for. [default: <data-root>/<dataset>/labels.tsv]")
@click.option("--formula-dir-name", default="no_subform.hdf5", show_default=True,
              help="True spectra in <data-root>/<dataset>/subformulae/.")
@click.option("--save-dir", type=click.Path(file_okay=False, path_type=Path), default=None,
              show_default="<checkpoint dir>/retrieval_<dataset>_<candidates file stem>",
              help="Directory for the candidates' predictions, the evaluations and logs.")
@click.option("--dist-fn", "dist_fns", type=click.Choice(["entropy", "cos", "random"]), multiple=True,
              default=("entropy", "cos"), show_default=True,
              help="Spectrum distance to rank candidates by; repeat for several. Each writes "
                   "rerank_eval_<dist-fn>.yaml.")
@click.option("--num-bins", type=click.IntRange(min=1), default=15000, show_default=True,
              help="m/z bins spectra are compared in.")
@click.option("--upper-limit", type=click.IntRange(min=1), default=1500, show_default=True,
              help="Largest binned m/z.")
@click.option("--pool-fn", type=click.Choice(["add", "max"]), default="add", show_default=True,
              help="How predicted peaks falling in one bin are combined.")
@click.option("--ignore-parent-peak/--no-ignore-parent-peak", default=False, show_default=True,
              help="Leave out the precursor peak when scoring.")
@click.option("--sqrt-inten/--no-sqrt-inten", default=True, show_default=True,
              help="Score the stored sqrt intensities; --no-sqrt-inten squares them first, recovering the "
                   "original intensities.")
@click.option("--num-cpu-workers", type=click.IntRange(min=1), default=32, show_default=True,
              help="Worker processes for featurization (per GPU shard) and for loading spectra.")
@_inference_options
def retrieve(**options):
    """Rank candidate structures for each spectrum with a GLACIER checkpoint.

    Predicts every candidate in --candidates into <save-dir>/preds.hdf5 (replacing earlier
    predictions there), then, for each --dist-fn, ranks each spectrum's candidates by the distance
    between their predicted spectra and its true spectrum. Writes rerank_eval_<dist-fn>.yaml with
    hit rates and each spectrum's rank of the true structure, plus grouped summary TSVs.

    Refuses adducts, instruments and a collision energy unit the checkpoint was not trained on.
    """
    if options["save_dir"] is None:
        options["save_dir"] = (options["checkpoint"].parent
                               / f"retrieval_{options['dataset']}_{options['candidates'].stem}")

    from ms_pred.glacier.retrieve import retrieve as run_retrieve

    with _refuse_untrained_conditions():
        evaluations = run_retrieve(options)
    for evaluation in evaluations:
        click.echo(evaluation)
