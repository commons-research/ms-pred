"""MAGMA annotation coverage: the share of labels spectra that have no tree.

A spectrum has a tree when ``magma_tree_with_inten.hdf5`` holds ``<spec>_collision <NCE:.0f>`` for at least one
of its ``collision_energies``. MAGMA leaves a spectrum without a tree when it cannot explain any of its peaks, or
when its molecule cannot be fragmented. Prints the number and share of spectra without a tree for the chosen
split folds, overall and per polarity and adduct, and saves them to ``<dataset-dir>/<magma-folder>/
magma_coverage_<split>.tsv``.
"""
import argparse
from pathlib import Path

import pandas as pd

import ms_pred.common as common


def get_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset-dir", type=Path, required=True, help="Dataset directory, e.g. data/spec_datasets/msnlib.")
    parser.add_argument("--split", required=True, help="Split file in <dataset-dir>/splits, without .tsv.")
    parser.add_argument("--folds", nargs="+", default=["train", "val"], help="Split folds to report on.")
    parser.add_argument("--labels", default="labels.tsv", help="Labels file in the dataset directory.")
    parser.add_argument("--magma-folder", default="magma_outputs",
                        help="Folder in the dataset directory holding magma_tree_with_inten.hdf5.")
    return parser.parse_args()


def tree_keys(row) -> list[str]:
    """The tree names MAGMA writes for one labels row, one per collision energy."""
    return [f"{row['spec']}_collision {ce:.0f}" for ce in common.parse_label_collision_energies(row["collision_energies"])
            if ce == ce]


def coverage(labels: pd.DataFrame, trees: set) -> pd.DataFrame:
    """Spectra, annotated and unannotated counts and share, overall and per polarity and adduct of ``labels``."""
    annotated = labels.apply(lambda row: any(key in trees for key in tree_keys(row)), axis=1)
    polarity = labels["ionization"].map(lambda adduct: "positive" if common.is_positive_adduct(adduct) else "negative")
    rows = []
    for group, values in (("overall", pd.Series("all", index=labels.index)), ("polarity", polarity),
                          ("adduct", labels["ionization"])):
        for value in sorted(values.unique()):
            in_group = values == value
            spectra, with_tree = int(in_group.sum()), int(annotated[in_group].sum())
            rows.append(dict(group=group, value=value, spectra=spectra, annotated=with_tree,
                             unannotated=spectra - with_tree, unannotated_share=(spectra - with_tree) / spectra))
    return pd.DataFrame(rows)


def main():
    args = get_args()
    labels = pd.read_csv(args.dataset_dir / args.labels, sep="\t")
    split = pd.read_csv(args.dataset_dir / "splits" / f"{args.split}.tsv", sep="\t")
    fold_column = sorted(set(split.columns) - {"spec"})[0]  # the fold column glacier training reads
    unknown = set(args.folds) - set(split[fold_column])
    if unknown:
        raise SystemExit(f"Folds {sorted(unknown)} are not in {args.split}: {sorted(set(split[fold_column]))}.")
    in_folds = set(split.loc[split[fold_column].isin(args.folds), "spec"])
    labels = labels[labels["spec"].isin(in_folds)]
    if labels.empty:
        raise SystemExit(f"No labels spectra in folds {args.folds} of {args.split}.")

    trees = common.HDF5Dataset(args.dataset_dir / args.magma_folder / "magma_tree_with_inten.hdf5")
    try:
        names = set(trees.get_all_names())
    finally:
        trees.close()
    report = coverage(labels, names)
    out = args.dataset_dir / args.magma_folder / f"magma_coverage_{args.split}.tsv"
    report.to_csv(out, sep="\t", index=False)

    overall = report.iloc[0]
    print(report.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"{overall['unannotated']} of {overall['spectra']} spectra in folds {args.folds} of {args.split} "
          f"({overall['unannotated_share']:.1%}) have no MAGMA tree. Saved {out}")


if __name__ == "__main__":
    main()
