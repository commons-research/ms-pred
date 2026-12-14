#!/usr/bin/env python3
"""Build a GLACIER dataset (labels, MCES split, filter counts) from the MSnLib MS2 table.

Writes ``<data-root>/<dataset>/`` with

* ``labels.tsv``: one row per kept spectrum, keyed by the MSnLib identifier, in GLACIER's labels
  columns plus ``polarity`` and ``sub_library`` for evaluation breakdowns;
* ``splits/<split-name>.tsv``: the MCES split in GLACIER's ``spec`` / ``Fold_0`` format;
* ``filter_counts.tsv``: spectra and molecules each filter removed;
* ``<split-name>_fold_report.tsv``: molecules, spectra and clusters per fold, and the largest cluster's share.

Spectrum filters: ``SINGLE_BEST_SCAN`` spectra, plus ``SINGLE_SCAN`` ones in sub-libraries
(``description``) that have no ``SINGLE_BEST_SCAN``; chimeric-quality status ``PASSED`` only;
``[M+FA]-`` is stored as ``[M+CHO2]-`` and ``[M-H2O]+`` and ``[M]-`` are dropped.

A molecule is the first block of its InChIKey. Pairs of molecules closer than MCES distance 10 (myopic
MCES) are joined, single-linkage clusters are the connected components, and whole clusters are
assigned to train/val/test as in MassSpecGym (Bushuiev et al., NeurIPS 2024 D&B, SI 2.5): stratified on each
molecule's adducts, polarity and number of NCEs, rebalanced towards 80/10/10 by molecules, the largest cluster
always in train. MCES pairs (``mces_close_pairs``) and fold assignment (``assign_folds``)
are separate functions so either can be replaced.
"""
import argparse
import itertools
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

MCES_THRESHOLD = 10
FOLD_PROPORTIONS = {"train": 0.8, "val": 0.1, "test": 0.1}
KEPT_SPECTYPES = ("SINGLE_BEST_SCAN", "SINGLE_SCAN")
ADDUCT_MAP = {"[M+FA]-": "[M+CHO2]-"}
DROPPED_ADDUCTS = ("[M-H2O]+", "[M]-")
REQUIRED_COLUMNS = ("identifier", "smiles", "inchikey", "formula", "precursor_mz", "adduct", "collision_energy",
                    "ionmode", "spectype", "description", "quality_chimeric")


def get_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("ms2_table", type=Path, help="MSnLib MS2 table (.parquet, or tab-separated text).")
    parser.add_argument("--dataset", default="msnlib", help="Dataset directory name under --data-root.")
    parser.add_argument("--data-root", type=Path, default=Path("data/spec_datasets"))
    parser.add_argument("--split-name", default=f"mces{MCES_THRESHOLD}", help="Split file name, without .tsv.")
    parser.add_argument("--seed", type=int, default=0, help="Seed of the cluster-to-fold assignment.")
    parser.add_argument("--overwrite", action="store_true", help="Replace an existing dataset's labels and split.")
    return parser.parse_args(argv)


def read_table(path: Path) -> pd.DataFrame:
    if path.suffix == ".parquet":
        df = pd.read_parquet(path)
    else:
        df = pd.read_csv(path, sep="\t", dtype={"collision_energy": str})
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise SystemExit(f"{path} lacks the MSnLib columns {missing}")
    return df


def molecule_keys(df: pd.DataFrame) -> pd.Series:
    """2D molecule identity: the InChIKey first block, from RDKit when the table has none."""
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
    keys = df["inchikey"].astype("string").str.split("-").str[0]
    missing = keys.isna() | (keys == "")
    if missing.any():
        def derive(smiles):
            mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
            return Chem.MolToInchiKey(mol).split("-")[0] if mol is not None else pd.NA

        keys = keys.copy()
        keys[missing] = df.loc[missing, "smiles"].map(derive)
    return keys


def representative_smiles(df: pd.DataFrame) -> pd.Series:
    """One SMILES per molecule key: the smallest (sorted) SMILES RDKit parses; molecules with none are absent."""
    from rdkit import Chem

    reps = {}
    for key, smiles in df.groupby("molecule")["smiles"]:
        for smi in sorted(set(smiles.dropna())):
            if Chem.MolFromSmiles(smi) is not None:
                reps[key] = smi
                break
    return pd.Series(reps, dtype=object)


def filter_spectra(df: pd.DataFrame):
    """Apply the spectrum filters; return the kept rows and the filter-count table."""
    df = df.copy()
    df["molecule"] = molecule_keys(df)
    steps = [("input", len(df), df["molecule"].nunique())]

    # SINGLE_SCAN stands in only where the sub-library (in the whole table) has no SINGLE_BEST_SCAN.
    best_scan_libs = set(df.loc[df["spectype"] == "SINGLE_BEST_SCAN", "description"].dropna())
    keep = (df["spectype"] == "SINGLE_BEST_SCAN") | (
        (df["spectype"] == "SINGLE_SCAN") & ~df["description"].isin(best_scan_libs) & df["description"].notna())
    stages = [("spectrum_type", keep)]
    stages.append(("chimeric_quality", df["quality_chimeric"] == "PASSED"))
    stages.append(("adduct", ~df["adduct"].isin(DROPPED_ADDUCTS)))
    stages.append(("structure", df["molecule"].notna()))

    kept = df
    for name, mask in stages:
        kept = kept[mask.loc[kept.index]]
        if name == "structure":
            reps = representative_smiles(kept[kept["molecule"].notna()])
            kept = kept[kept["molecule"].isin(reps.index)].assign(smiles=lambda d: d["molecule"].map(reps))
        steps.append((name, len(kept), kept["molecule"].nunique()))

    rows = []
    for (_, prev_spectra, prev_molecules), (name, spectra, molecules) in zip(steps, steps[1:]):
        rows.append(dict(step=name, spectra_removed=prev_spectra - spectra, molecules_removed=prev_molecules - molecules,
                         spectra_kept=spectra, molecules_kept=molecules))
    counts = pd.DataFrame([dict(step="input", spectra_removed=0, molecules_removed=0,
                                spectra_kept=steps[0][1], molecules_kept=steps[0][2]), *rows])
    return kept.reset_index(drop=True), counts


def mces_close_pairs(smiles, threshold: int = MCES_THRESHOLD) -> np.ndarray:
    """Pairs ``(i, j)``, ``i < j``, of ``smiles`` whose myopic MCES distance is below ``threshold``.

    Serial over the upper triangle; ``always_stronger_bound`` is off, as in MassSpecGym.
    """
    from ms_pred.common.mces_utils import load_mces_solver

    mces, solver = load_mces_solver()
    close = []
    for i, j in itertools.combinations(range(len(smiles)), 2):
        distance = mces(smiles[i], smiles[j], threshold=threshold, solver=solver, solver_options=dict(msg=0),
                        always_stronger_bound=False)[1]
        if distance < threshold:
            close.append((i, j))
    return np.array(close, dtype=int).reshape(-1, 2)


def single_linkage_clusters(num_molecules: int, pairs: np.ndarray) -> np.ndarray:
    """Cluster id per molecule: connected components of the graph whose edges are ``pairs``.

    Ids are the lowest molecule index of the component.
    """
    parent = np.arange(num_molecules)

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i, j in pairs:
        root_i, root_j = find(i), find(j)
        if root_i != root_j:
            parent[max(root_i, root_j)] = min(root_i, root_j)
    return np.array([find(x) for x in range(num_molecules)])


def molecule_strata(labels: pd.DataFrame, molecules: pd.Series) -> np.ndarray:
    """Stratification label per molecule: its adducts, polarities and number of distinct NCEs, joined."""
    grouped = labels.groupby("inchikey")
    adducts = grouped["ionization"].agg(lambda v: "|".join(sorted(set(v))))
    polarities = grouped["polarity"].agg(lambda v: "|".join(sorted(set(v))))
    n_nces = grouped["collision_energies"].nunique()
    strata = adducts + "/" + polarities + "/" + n_nces.astype(str)
    return strata.loc[molecules].to_numpy()


def assign_folds(clusters: np.ndarray, strata: np.ndarray, seed: int) -> np.ndarray:
    """Fold name per molecule from its cluster id and stratum: whole clusters go to train/val/test.

    Follows MassSpecGym (Bushuiev et al., NeurIPS 2024 D&B, SI 2.5). The largest cluster is put in train.
    The other clusters are the groups of a seeded ``StratifiedGroupKFold`` over the molecules' strata;
    two of its folds become test and val and the rest train. Its fold count is chosen so each fold holds
    about the val/test share of all molecules (10 with no large cluster, fewer when the largest cluster
    takes a big share, at least 3). Random val/test clusters then move to train while that brings the
    fold's molecule share closer to its 80/10/10 target. With fewer than 3 other clusters, there is no
    stratified split to make: one other cluster is val, two are val and test.
    """
    from sklearn.model_selection import StratifiedGroupKFold

    ids, sizes = np.unique(clusters, return_counts=True)
    size_of = dict(zip(ids.tolist(), sizes.tolist()))
    largest = ids[np.argmax(sizes)]
    rng = np.random.default_rng(seed)

    other = np.flatnonzero(clusters != largest)
    fold_of = {largest.item(): "train"}
    if len(ids) == 2:
        fold_of[ids[ids != largest][0].item()] = "val"
    elif len(ids) > 2:
        share = len(other) / len(clusters)
        n_splits = min(max(round(share / FOLD_PROPORTIONS["val"]), 3), 10, len(ids) - 1)
        y = pd.factorize(strata[other])[0]
        if np.bincount(y).max() < n_splits:  # no stratum is large enough to stratify on
            y = np.zeros_like(y)
        splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)  # strata rarer than n_splits are expected
            sgkf_folds = np.empty(len(other), dtype=int)
            for k, (_, held_out) in enumerate(splitter.split(np.zeros(len(other)), y, clusters[other])):
                sgkf_folds[held_out] = k
        roles = {int(k): fold for k, fold in zip(rng.permutation(n_splits), ("test", "val"))}
        for cluster, k in zip(clusters[other], sgkf_folds):
            fold_of[cluster.item()] = roles.get(int(k), "train")

        # Move random val/test clusters to train while that brings the fold closer to its target share.
        for fold in ("val", "test"):
            target = FOLD_PROPORTIONS[fold] * len(clusters)
            members = [c for c, f in fold_of.items() if f == fold]
            taken = sum(size_of[c] for c in members)
            for c in rng.permutation(members):
                if abs(taken - size_of[c.item()] - target) < abs(taken - target):
                    fold_of[c.item()] = "train"
                    taken -= size_of[c.item()]
    return np.array([fold_of[c] for c in clusters.tolist()])


def fold_report(molecules: pd.DataFrame) -> pd.DataFrame:
    """Per-fold molecules, spectra and clusters; ``molecules`` has ``fold``, ``cluster`` and ``spectra`` columns."""
    n_molecules, n_spectra = len(molecules), molecules["spectra"].sum()
    largest_share = molecules["cluster"].value_counts().max() / n_molecules
    rows = []
    for fold in (*FOLD_PROPORTIONS, "all"):
        part = molecules if fold == "all" else molecules[molecules["fold"] == fold]
        rows.append(dict(fold=fold, molecules=len(part), molecule_share=len(part) / n_molecules,
                         spectra=int(part["spectra"].sum()), spectra_share=part["spectra"].sum() / n_spectra,
                         clusters=part["cluster"].nunique(), largest_cluster_share=largest_share))
    return pd.DataFrame(rows)


def build_labels(kept: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({
        "dataset": "MSnLib",
        "spec": kept["identifier"],
        "ionization": kept["adduct"].replace(ADDUCT_MAP),
        "formula": kept["formula"],
        "smiles": kept["smiles"],
        "inchikey": kept["molecule"],
        "instrument": "Orbitrap",
        "collision_energies": kept["collision_energy"].map(lambda ce: str([str(ce).strip()])),
        "precursor": kept["precursor_mz"],
        "polarity": kept["ionmode"],
        "sub_library": kept["description"],
    })


def main(argv=None):
    args = get_args(argv)
    out = args.data_root / args.dataset
    labels_path = out / "labels.tsv"
    split_path = out / "splits" / f"{args.split_name}.tsv"
    if not args.overwrite and (labels_path.exists() or split_path.exists()):
        raise SystemExit(f"{out} already has labels or this split; pass --overwrite to replace them.")

    kept, counts = filter_spectra(read_table(args.ms2_table))
    labels = build_labels(kept)

    molecules = labels.drop_duplicates("inchikey").sort_values("inchikey").reset_index(drop=True)
    pairs = mces_close_pairs(molecules["smiles"].tolist())
    molecules["cluster"] = single_linkage_clusters(len(molecules), pairs)
    molecules["fold"] = assign_folds(molecules["cluster"].to_numpy(), molecule_strata(labels, molecules["inchikey"]),
                                     args.seed)
    molecules["spectra"] = molecules["inchikey"].map(labels["inchikey"].value_counts())
    molecule_fold = dict(zip(molecules["inchikey"], molecules["fold"]))
    report = fold_report(molecules)
    split = pd.DataFrame({"spec": labels["spec"], "Fold_0": labels["inchikey"].map(molecule_fold)})

    (out / "splits").mkdir(parents=True, exist_ok=True)
    labels.to_csv(labels_path, sep="\t", index=False)
    split.to_csv(split_path, sep="\t", index=False)
    counts.to_csv(out / "filter_counts.tsv", sep="\t", index=False)
    report_path = out / f"{args.split_name}_fold_report.tsv"
    report.to_csv(report_path, sep="\t", index=False)

    print(counts.to_string(index=False))
    print(f"{len(molecules)} molecules in {report.loc[report['fold'] == 'all', 'clusters'].item()} MCES clusters "
          f"(distance < {MCES_THRESHOLD}); largest cluster {report['largest_cluster_share'].iloc[0]:.1%} of molecules")
    print(report.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print(f"Wrote {labels_path}, {split_path}, {out / 'filter_counts.tsv'} and {report_path}")


if __name__ == "__main__":
    sys.exit(main())
