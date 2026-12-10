"""Restrict a labels table to one fold of a dataset split, independent of any model's predict command.

The split file ``data/spec_datasets/<dataset>/splits/<split>.tsv`` maps each ``spec`` to a fold
(``train``, ``val`` or ``test``) in its one other column.
"""
from pathlib import Path

import click

from ms_pred.config_cli import stack_options

_FOLDS = {"train_only": "train", "test_only": "test"}

subset_options = stack_options([
    click.option("--subset", type=click.Choice(["none", *_FOLDS]), default="none", show_default=True,
                 help="Keep only labels rows in this fold of --split."),
    click.option("--dataset", default=None,
                 help="Dataset under data/spec_datasets holding the split; needed for --subset."),
    click.option("--split", default=None, help="Split name in <dataset>/splits, without .tsv; needed for --subset."),
])


def check_subset_options(subset: str, dataset: str | None, split: str | None) -> None:
    """Raise :class:`click.UsageError` if ``--subset`` is given without ``--dataset`` and ``--split``."""
    if subset != "none" and (dataset is None or split is None):
        raise click.UsageError("--subset needs --dataset and --split.")


def select_subset(labels, subset: str, dataset: str | None, split: str | None,
                  data_root: Path = Path("data/spec_datasets")):
    """Return the rows of the ``labels`` DataFrame whose ``spec`` is in the ``subset`` fold of the split.

    ``data_root`` replaces ``data/spec_datasets``, for tests.
    """
    if subset == "none":
        return labels
    import pandas as pd

    splits = pd.read_csv(Path(data_root) / dataset / "splits" / f"{split}.tsv", sep="\t")
    (fold_column,) = set(splits.columns) - {"spec"}
    return labels[labels["spec"].isin(splits.loc[splits[fold_column] == _FOLDS[subset], "spec"])]
