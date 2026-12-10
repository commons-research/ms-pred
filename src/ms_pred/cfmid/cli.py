"""``ms-pred cfmid`` commands.

CFM-ID is run, never trained, here: the only command is ``predict``. RDKit and the prediction
code are imported inside it so that ``ms-pred --help`` stays fast.
"""
import os
from datetime import datetime
from pathlib import Path

import click

from ms_pred.labels_subset import check_subset_options, subset_options
from ms_pred.model_registry import MODEL_REGISTRY


@click.group()
def cfmid():
    """CFM-ID 4.0: third-party fragmentation baseline, run in its Docker image."""


@cfmid.command()
@click.option("--labels", type=click.Path(exists=True, dir_okay=False, path_type=Path), required=True,
              help="Labels TSV with spec, smiles and ionization columns; collision energies are ignored. "
                   "Only [M+H]+ and [M-H]- rows can be predicted.")
@click.option("--save-dir", type=click.Path(file_okay=False, path_type=Path),
              default=lambda: Path("results") / f"{datetime.now().astimezone():%Y_%m_%d}_cfmid_predict",
              show_default="results/<date>_cfmid_predict",
              help="Directory for predictions, CFM-ID's raw output (cfm_out/), failed.tsv, args.yaml and logs.")
@click.option("--out-name", default="preds.hdf5", show_default=True, help="Prediction file name inside --save-dir.")
@subset_options
@click.option("--image", default=MODEL_REGISTRY["cfmid"]["version"], show_default=True,
              help="CFM-ID Docker image; pin a tag for reproducible results.")
@click.option("--num-workers", type=click.IntRange(min=1), default=lambda: os.cpu_count(),
              show_default="CPU count", help="cfm-predict processes run in parallel.")
@click.option("--prob-thresh", type=click.FloatRange(min=0, max=1), default=0.001, show_default=True,
              help="CFM-ID's probability below which unlikely fragmentations are pruned.")
@click.option("--skip-unsupported/--no-skip-unsupported", default=False, show_default=True,
              help="Drop rows whose adduct CFM-ID cannot predict, with a warning, instead of failing.")
@click.option("--overwrite/--no-overwrite", default=False, show_default=True,
              help="Replace an existing prediction file and CFM-ID raw output (cfm_out/).")
def predict(**options):
    """Predict [M+H]+ and [M-H]- spectra with CFM-ID for every spec in a labels file, or in one --subset fold.

    CFM-ID runs once per unique (canonical SMILES, adduct). Each spec is stored three times, once
    per Energy level (collision energy 10, 20 and 40 eV), whatever collision energies it lists.
    Each adduct uses CFM-ID's model for it; other adducts are an error unless --skip-unsupported.
    Molecules CFM-ID gives no usable output for are listed in <save-dir>/failed.tsv; the command
    fails only if every molecule fails.
    """
    check_subset_options(options["subset"], options["dataset"], options["split"])
    if not options["overwrite"]:
        for existing in (options["save_dir"] / options["out_name"], options["save_dir"] / "cfm_out"):
            if existing.exists():
                raise click.ClickException(f"{existing} already exists; pass --overwrite to replace it.")

    from ms_pred.cfmid.predict import CfmidError, check_docker
    from ms_pred.cfmid.predict import predict as run_predict

    try:
        check_docker(options["image"])
        run_predict({k: str(v) if isinstance(v, Path) else v for k, v in options.items()})
    except CfmidError as e:
        raise click.ClickException(str(e)) from e
