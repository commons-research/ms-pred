"""Score a model's predictions against MSnLib spectra and plot entropy similarity and modified cosine.

Runs in the project env (for ms_pred.common.PredSpecDB) with NumPy 2 overlaid, which matchms 1.0.0
requires; torch warns "Failed to initialize NumPy" on import, harmless here since no tensors are used:
  uv run --extra cpu --with matchms==1.0.0 --with matplotlib --with seaborn \
      --with statsmodels python eval_msnlib/evaluate.py [options]

Two inputs, chosen by --dataset-dir or --subset-dir (not both; neither means --dataset-dir
data/spec_datasets/msnlib).

MSnLib dataset (the benchmark): the spectra of one fold of a dataset made by
data_scripts/create_msnlib_dataset.py, whose collision energies are NCE.
  --dataset-dir DIR  dataset directory holding labels.tsv and splits/; default data/spec_datasets/msnlib.
  --split NAME       split in <dataset-dir>/splits, without .tsv; default mces10.
  --fold FOLD        train, val or test; only that fold's spectra are scored; default test.
  --ms2-table FILE   the MSnLib MS2 table (.parquet, or tab-separated text) the dataset was built from;
                     default eval_msnlib/data/msnlib_ms2.parquet. The labels carry no peaks, so each
                     spectrum's experimental peaks (mzs, intensities) are read from this table by its
                     identifier (the labels' spec).
  --preds FILE       prediction HDF5 (PredSpecDB) with one entry pred_<spec> per labels spec; required.
  --out-dir DIR      where similarities.tsv, summary.txt, breakdowns/<group>.tsv and plots/ go; default
                     the directory of --preds.
  Breakdowns by polarity, adduct, NCE and sub-library (breakdowns/<group>.tsv, also in summary.txt)
  list every group of the fold with its spectra in the fold, spectra scored and mean and median metrics
  (empty for a group with no scored spectrum).

Subset (the earlier benchmark, kept to reproduce it):
  --subset-dir DIR   subset made by prepare_subset.py (spectra.parquet), whose collision energies are
                     converted to eV.
  --preds FILE       prediction HDF5; default <subset-dir>/preds/preds.hdf5.
  --out-dir DIR      where similarities.tsv, summary.txt and plots/ go; default <subset-dir>.

Both:
  --model {glacier,cfmid}
                     model that made the predictions, named in plot titles; default glacier.
  --ce-match {exact,nearest}
                     CE matching, pairing each MSnLib spectrum with a prediction of it; default exact.
                     For the dataset a spectrum's predictions are those named by its identifier, compared
                     with its NCE as it is (no conversion); for the subset those of its molecule, compared
                     with its eV.
                       exact    the prediction at the spectrum's own collision energy: equal NCE for the
                                dataset (GLACIER predicts at each spectrum's NCE; stored predictions have
                                whole-number collision energies, as MSnLib's NCE are), equal whole eV for
                                the subset. A spectrum without one is not scored.
                       nearest  the prediction numerically closest, ties going to the lower collision
                                energy; one prediction may serve several spectra. Used for CFM-ID, which
                                predicts only at its Energy levels (10, 20, 40 eV), as its authors did for
                                Orbitrap HCD spectra: the NCE is compared with the Energy level as it is.
                                Same convention as the nearest matcher of analysis/spec_pred_eval.py.
                                Adds the matched predicted collision energy (for CFM-ID, its Energy
                                level) as column matched_ce (matched_ev for the subset) of
                                similarities.tsv and a panel by it to 03_vs_collision_energy.png.

Metrics per MSnLib spectrum (prediction matched by collision energy, see --ce-match):
  entropy_sim         Li et al. 2021 spectral entropy similarity, matchms 1.0.0 Entropy with its
                      defaults (intensity weighting, 0.01 Da tolerance, peaks <1% of base peak and
                      within 1.6 Da of the precursor removed); precursors as for modified_cosine.
  entropy_sim_binned  unweighted entropy similarity on 0.1 Da bins up to m/z 1500, the
                      convention of analysis/spec_pred_eval.py in this repo.
  modified_cosine     matchms 1.0.0 ModifiedCosine with its defaults (0.01 Da tolerance, intensity
                      power 1, peaks <1% of base peak and within 1.6 Da of the precursor removed);
                      prediction precursor = theoretical m/z of the spectrum's adduct ([M+H]+ for
                      the subset).
  n_true_peaks, true_spectral_entropy
                      experimental peaks after removing those <1% of the base peak.
"""
import argparse
from collections import namedtuple
from dataclasses import dataclass
from typing import Callable
from pathlib import Path

from matchms import Spectrum
from matchms.similarity import Entropy, ModifiedCosine
import numpy as np
import pandas as pd
import seaborn as sns
from ms_pred.common import PredSpecDB, formula_mass, ion2mass, parse_label_collision_energies
from shared import (BREAKDOWN_GROUPS, GROUP_PANELS, METRICS, MODEL_NAMES, MZ_BINS, mz_nce_pivot, plt,
                    save_figure)

NUM_BINS, UPPER = 15000, 1500
MOD_COS = ModifiedCosine()
ENTROPY = Entropy()
SCATTER_LABELS = {  # figure 05: column -> x label, those a table has
    "max_tanimoto_msg": "max Tanimoto to MassSpecGym (Morgan r2)",
    "n_true_peaks": "experimental peaks (after 1% noise cleaning)",
    "true_spectral_entropy": "spectral entropy of experimental spectrum",
    "heavy_atoms": "heavy atoms",
}
SPEARMAN_COLUMNS = ["precursor_mz", "nce", "ev", "max_tanimoto_msg", "n_true_peaks", "true_spectral_entropy",
                    "heavy_atoms"]  # those a table has


def load_preds(h5_path):
    """{mol_id: {eV: (n, 2) [m/z, intensity]}} for every predicted spectrum."""
    preds = {}
    db = PredSpecDB(h5_path, mode="r")
    try:
        for name, _remark, cms in db.get_all_specs(ignore_keys=("frags",)):
            for spec in cms.values():
                preds.setdefault(name.removeprefix("pred_"), {})[float(spec.collision_energy)] = spec.spec.astype(np.float32)
    finally:
        db.close()
    return preds


def match_exact(ev, predicted_evs):
    """The predicted eV equal to ev once both are rounded to whole eV, or None."""
    return next((p for p in reversed(predicted_evs) if round(p) == round(ev)), None)


# Not shared with analysis/spec_pred_eval.py's _match_nearest: that one yields a single pair per distinct
# whole-eV labeled CE, dropping spectra whose CEs round to the same eV; here every spectrum is scored.
def match_nearest(ev, predicted_evs):
    """The predicted eV closest to ev, ties going to the lower one."""
    return min(predicted_evs, key=lambda p: (abs(p - ev), p))


def match_exact_nce(nce, predicted_nces):
    """nce if it is among the predicted collision energies (compared as numbers, no rounding), else None."""
    return nce if nce in predicted_nces else None


CeMatcher = namedtuple("CeMatcher", "match records_matched")
CE_MATCH_CHOICES = ("exact", "nearest")  # --ce-match; every mode has a matcher for each


def read_peaks(path, identifiers):
    """Experimental peaks (identifier, mzs, intensities) of the MSnLib spectra ``identifiers``, from the MS2 table."""
    columns = ["identifier", "mzs", "intensities"]
    path = Path(path)
    if path.suffix == ".parquet":
        return pd.read_parquet(path, columns=columns, filters=[("identifier", "in", list(identifiers))])
    table = pd.read_csv(path, sep="\t", usecols=columns)
    return table[table.identifier.isin(identifiers)]


def load_subset(subset_dir):
    """The subset's spectra (peaks included), predicted by molecule and compared in eV."""
    spectra = pd.read_parquet(Path(subset_dir) / "spectra.parquet")
    return spectra.assign(pred_key=spectra.mol_id, ce=spectra.ev)


def load_fold(dataset_dir, split, fold, ms2_table):
    """The spectra of one fold of an MSnLib dataset, predicted by identifier and compared in NCE.

    Labels give the metadata; the peaks come from the MSnLib MS2 table by identifier. The precursor of the
    prediction is the theoretical m/z of the spectrum's adduct.
    """
    dataset_dir = Path(dataset_dir)
    labels = pd.read_csv(dataset_dir / "labels.tsv", sep="\t")
    splits = pd.read_csv(dataset_dir / "splits" / f"{split}.tsv", sep="\t")
    (fold_column,) = set(splits.columns) - {"spec"}
    labels = labels[labels.spec.isin(splits.loc[splits[fold_column] == fold, "spec"])].reset_index(drop=True)
    if labels.empty:
        raise SystemExit(f"fold {fold!r} of split {split!r} holds no labels spectrum")
    nces = labels.collision_energies.map(parse_label_collision_energies)
    if (nces.map(len) != 1).any():
        raise SystemExit(f"{dataset_dir / 'labels.tsv'} has spectra with other than one collision energy")
    peaks = read_peaks(ms2_table, labels.spec)
    missing = set(labels.spec) - set(peaks.identifier)
    if missing:
        raise SystemExit(f"{len(missing)} of the fold's spectra are not in {ms2_table}, e.g. {sorted(missing)[0]}")
    spectra = pd.DataFrame({
        "identifier": labels.spec, "mol_id": labels.inchikey, "polarity": labels.polarity, "adduct": labels.ionization,
        "sub_library": labels.sub_library, "nce": nces.str[0], "precursor_mz": labels.precursor,
        "theo_mz": [formula_mass(f) + ion2mass[a] for f, a in zip(labels.formula, labels.ionization)],
    }).merge(peaks, on="identifier")
    return spectra.assign(pred_key=spectra.identifier, ce=spectra.nce)


def parse_peaks(mzs, intens):
    peaks = np.column_stack([np.fromstring(mzs, sep=","), np.fromstring(intens, sep=",")])
    return peaks[peaks[:, 1] > 0].astype(np.float32)


def binned_entropy_sim(a, b):
    def binned(p):
        v = np.zeros(NUM_BINS)
        idx = np.clip((p[:, 0] / UPPER * NUM_BINS).astype(int), 0, NUM_BINS - 1)
        np.add.at(v, idx, p[:, 1])
        return v / v.sum()

    def ent(p):
        p = p[p > 0]
        return -np.sum(p * np.log(p))

    pa, pb = binned(a), binned(b)
    return 1 - (2 * ent((pa + pb) / 2) - ent(pa) - ent(pb)) / np.log(4)


def spectral_entropy(p):
    q = p[:, 1] / p[:, 1].sum()
    return float(-np.sum(q * np.log(q)))


def score(spectra, preds, mode, ce_match):
    """Metrics of each spectrum paired with a prediction: ``spectra`` columns pred_key (name of its predictions in
    ``preds``) and ce (its collision energy, in the unit of ``mode``), see :func:`load_subset` and :func:`load_fold`."""
    matcher = mode.matchers[ce_match]
    rows = []
    for r in spectra.itertuples():
        by_ce = preds.get(r.pred_key)
        matched_ce = matcher.match(r.ce, list(by_ce)) if by_ce else None
        if matched_ce is None:
            continue
        pred = by_ce[matched_ce]
        pred = pred[pred[:, 1] > 0]
        pred = pred[np.argsort(pred[:, 0])]  # stored by intensity; matchms needs ascending m/z
        true = parse_peaks(r.mzs, r.intensities)
        true_clean = true[true[:, 1] >= 0.01 * true[:, 1].max()]
        pred_spec = Spectrum(mz=pred[:, 0].astype(float), intensities=pred[:, 1].astype(float), metadata={"precursor_mz": r.theo_mz})
        true_spec = Spectrum(mz=true[:, 0].astype(float), intensities=true[:, 1].astype(float), metadata={"precursor_mz": r.precursor_mz})
        rows.append({
            "identifier": r.identifier,
            **({mode.matched_column: matched_ce} if matcher.records_matched else {}),
            "entropy_sim": float(ENTROPY.pair(pred_spec, true_spec)),
            "entropy_sim_binned": binned_entropy_sim(pred, true),
            "modified_cosine": float(MOD_COS.pair(pred_spec, true_spec)["score"]),
            "n_true_peaks": len(true_clean),
            "true_spectral_entropy": spectral_entropy(true_clean),
        })
    if not rows:
        raise SystemExit("no spectrum was matched to a prediction")
    return spectra.drop(columns=["mzs", "intensities", "pred_key", "ce"]).merge(pd.DataFrame(rows), on="identifier")


def dist_plot(ax, groups, y, order, label, max_dots=300):
    """Violin (density) + jittered dots (random max_dots per group) + median tick, one column per group."""
    counts = groups.value_counts()
    order = [g for g in order if counts.get(g, 0) > 0]
    sns.violinplot(x=groups, y=y, order=order, ax=ax, color="tab:blue", alpha=0.35,
                   inner=None, cut=0, density_norm="width", linewidth=0.8)
    shown = (pd.DataFrame({"g": groups, "y": y}).sample(frac=1, random_state=0)
             .groupby("g").head(max_dots))
    sns.stripplot(x=shown.g, y=shown.y, order=order, ax=ax, color="tab:blue", size=2, alpha=0.5, jitter=0.25)
    medians = y.groupby(groups).median()
    ax.scatter(range(len(order)), [medians[g] for g in order], marker="_", s=600, color="r", zorder=5,
               label="median")
    ax.legend(loc="lower left", fontsize=8)
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels([f"{g}\n(n={counts[g]})" for g in order], rotation=30, ha="right", fontsize=8)
    ax.set_xlabel(label)
    ax.set_ylabel(y.name)


def binned_box(df, m, ax, col, bins, label):
    cats = pd.cut(df[col], bins=bins)
    dist_plot(ax, cats.astype(str), df[m], [str(c) for c in cats.cat.categories], label)


def cat_box(df, m, ax, col, label, order=None):
    groups = df[col].astype(str)
    order = [str(o) for o in (order or sorted(df[col].dropna().unique()))]
    dist_plot(ax, groups, df[m], order, label)


def plot(df, out, m, model, mode, subject):
    name, cmp, cmp_label = METRICS[m]
    out.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")
    title = f"{MODEL_NAMES[model]} vs MSnLib {subject} ({df.mol_id.nunique()} mols, {len(df)} spectra)"

    fig, axes = plt.subplots(1, 3, figsize=(17, 4.5))
    sns.histplot(df[m], bins=40, ax=axes[0])
    axes[0].axvline(df[m].mean(), color="k", ls="--", label=f"mean {df[m].mean():.3f}")
    axes[0].axvline(df[m].median(), color="r", ls=":", label=f"median {df[m].median():.3f}")
    axes[0].legend(); axes[0].set_title(f"Per-spectrum {name}")
    sns.ecdfplot(df[m], ax=axes[1], label="per spectrum")
    sns.ecdfplot(df.groupby("mol_id")[m].mean(), ax=axes[1], label="per molecule (mean)")
    axes[1].legend(); axes[1].set_title("Cumulative distribution")
    axes[2].scatter(df[cmp], df[m], s=6, alpha=0.4)
    axes[2].plot([0, 1], [0, 1], "k--", lw=1)
    axes[2].set_xlabel(cmp_label)
    axes[2].set_ylabel(name)
    axes[2].set_title(f"Metric agreement (Spearman rho = {df[[cmp, m]].corr(method='spearman').iloc[0, 1]:.2f})")
    save_figure(fig, out / "01_distribution.png", title)

    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    axes[0].scatter(df.precursor_mz, df[m], s=6, alpha=0.4)
    sns.regplot(data=df, x="precursor_mz", y=m, lowess=True, scatter=False, ax=axes[0], color="r")
    axes[0].set_xlabel(mode.precursor_label); axes[0].set_title(f"{name} vs ion mass")
    binned_box(df, m, axes[1], "precursor_mz", MZ_BINS, "precursor m/z")
    save_figure(fig, out / "02_vs_precursor_mz.png", title)

    matched = mode.matched_column
    by_level = matched in df
    fig, axes = plt.subplots(1, 3 if by_level else 2, figsize=(18 if by_level else 12, 5))
    cat_box(df, m, axes[0], "nce", "collision energy (MSnLib NCE)")
    sns.heatmap(mz_nce_pivot(df, df[m]), annot=True, fmt=".2f", cmap="viridis", ax=axes[1], vmin=0, vmax=1)
    axes[1].set_title(f"mean {name} by m/z bin x NCE")
    axes[1].set_ylabel("precursor m/z bin")
    axes[1].tick_params(axis="y", rotation=0)
    if by_level:
        cat_box(df, m, axes[2], matched, mode.matched_ce_labels[model])
    save_figure(fig, out / "03_vs_collision_energy.png", title)

    fig, axes = plt.subplots(1, len(mode.metadata_panels), figsize=(18, 5))
    for ax, (col, label) in zip(axes, mode.metadata_panels):
        cat_box(df, m, ax, col, label)
    save_figure(fig, out / mode.metadata_file, title)

    scatters = [(col, label) for col, label in SCATTER_LABELS.items() if col in df]
    rows = (len(scatters) + 1) // 2
    fig, axes = plt.subplots(rows, 2, figsize=(14, 5 * rows), squeeze=False)
    for ax in axes.flat[len(scatters):]:
        ax.set_axis_off()
    for ax, (col, label) in zip(axes.flat, scatters):
        ax.scatter(df[col], df[m], s=6, alpha=0.4)
        if col == "n_true_peaks" and (df[col] > 0).all():
            ax.set_xscale("log")
        sns.regplot(data=df, x=col, y=m, lowess=True, scatter=False, ax=ax, color="r")
        rho = df[[col, m]].corr(method="spearman").iloc[0, 1]
        ax.set_xlabel(label); ax.set_title(f"Spearman rho = {rho:.2f}")
    save_figure(fig, out / "05_vs_molecule_and_spectrum.png", title)


def breakdown(scored, fold, col):
    """One row per ``col`` group of the fold's spectra ``fold``: spectra in the fold, spectra scored, mean and
    median of each metric (NaN for a group without scored spectrum)."""
    in_fold = fold[col].value_counts().sort_index()
    table = pd.DataFrame({"n_fold_spectra": in_fold})
    table["n_scored"] = scored[col].value_counts().reindex(in_fold.index, fill_value=0)
    for m in METRICS:
        by_group = scored.groupby(col)[m]
        table[f"{m}_mean"], table[f"{m}_median"] = by_group.mean(), by_group.median()
    table.index.name = col
    return table


def summarize(df, tables):
    """Summary text: ``tables`` are the per-group tables (column name -> DataFrame) to print."""
    lines = [f"spectra={len(df)} molecules={df.mol_id.nunique()}",
             df[list(METRICS) + ["entropy_sim_binned"]].describe().round(3).to_string()]
    lines += [table.round(3).to_string() for table in tables.values()]
    for m in METRICS:
        lines.append(f"Spearman rho vs {m}:\n" + "\n".join(
            f"  {col}: {df[[col, m]].corr(method='spearman').iloc[0, 1]:.3f}"
            for col in SPEARMAN_COLUMNS if col in df))
    return "\n\n".join(lines)


def subset_tables(scored, spectra):
    return {col: scored.groupby(col)[list(METRICS)].agg(["count", "mean", "median"])
            for col in ["nce", "description", "quality_chimeric", "source_instrument"]}


def dataset_tables(scored, spectra):
    return {col: breakdown(scored, spectra, col) for col in BREAKDOWN_GROUPS}


@dataclass(frozen=True)
class InputMode:
    """What differs between the two inputs: the unit of their collision energies and how results are shown."""

    matchers: dict  # --ce-match -> CeMatcher
    matched_column: str  # column of similarities.tsv, and of the figure panel, holding the matched collision energy
    matched_ce_labels: dict  # model -> x label of that panel; only CFM-ID's predictions are at Energy levels (GLOSSARY.md)
    precursor_label: str
    metadata_file: str  # figure 04: file name and (column, x label) panels
    metadata_panels: list
    tables: Callable  # (scored, spectra) -> {name: table} printed in summary.txt
    writes_breakdowns: bool  # whether the tables are also written to breakdowns/<name>.tsv


SUBSET_MODE = InputMode(  # eV
    matchers={"exact": CeMatcher(match_exact, False), "nearest": CeMatcher(match_nearest, True)},
    matched_column="matched_ev",
    matched_ce_labels={"glacier": "matched predicted collision energy (eV)", "cfmid": "matched Energy level (eV)"},
    precursor_label="precursor m/z ([M+H]+)",
    metadata_file="04_vs_instrument_library_quality.png",
    metadata_panels=[("source_instrument", "instrument (MSnLib source_instrument)"),
                     ("description", "MSnLib sub-library"), ("quality_chimeric", "MSnLib chimeric flag")],
    tables=subset_tables, writes_breakdowns=False)
DATASET_MODE = InputMode(  # NCE
    matchers={"exact": CeMatcher(match_exact_nce, False), "nearest": CeMatcher(match_nearest, True)},
    matched_column="matched_ce",  # not matched_nce: CFM-ID's Energy levels are eV
    matched_ce_labels={"glacier": "matched predicted NCE", "cfmid": "matched Energy level (eV, compared with the NCE)"},
    precursor_label="precursor m/z",
    metadata_file="04_vs_polarity_adduct_sub_library.png",
    metadata_panels=GROUP_PANELS,
    tables=dataset_tables, writes_breakdowns=True)


def main(args):
    if args.subset_dir:
        sub, mode = Path(args.subset_dir), SUBSET_MODE
        spectra = load_subset(sub)
        preds_path = Path(args.preds) if args.preds else sub / "preds" / "preds.hdf5"
        out = Path(args.out_dir) if args.out_dir else sub
        subject = "[M+H]+ SINGLE_BEST_SCAN, not in MassSpecGym"
    else:
        dataset, mode = Path(args.dataset_dir), DATASET_MODE
        spectra = load_fold(dataset, args.split, args.fold, args.ms2_table)
        preds_path = Path(args.preds)
        out = Path(args.out_dir) if args.out_dir else preds_path.parent
        subject = f"{dataset.name} {args.split} {args.fold} fold"
    out.mkdir(parents=True, exist_ok=True)
    preds = load_preds(preds_path)
    df = score(spectra, preds, mode, args.ce_match)
    print(f"matched {len(df)}/{len(spectra)} spectra to predictions")
    df.to_csv(out / "similarities.tsv", sep="\t", index=False)
    tables = mode.tables(df, spectra)
    if mode.writes_breakdowns:
        (out / "breakdowns").mkdir(exist_ok=True)
        for col, table in tables.items():
            table.to_csv(out / "breakdowns" / f"{col}.tsv", sep="\t")
    for m in METRICS:
        plot(df, out / "plots" / m, m, args.model, mode, subject)
    summary = summarize(df, tables)
    (out / "summary.txt").write_text(summary + "\n")
    print(summary)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = p.add_mutually_exclusive_group()
    source.add_argument("--dataset-dir", default=None, help="default: data/spec_datasets/msnlib")
    source.add_argument("--subset-dir", help="evaluate a prepare_subset.py subset instead of a dataset")
    p.add_argument("--split", help="default: mces10")
    p.add_argument("--fold", choices=["train", "val", "test"], help="default: test")
    p.add_argument("--ms2-table", help="default: eval_msnlib/data/msnlib_ms2.parquet")
    p.add_argument("--model", choices=MODEL_NAMES, default="glacier")
    p.add_argument("--preds", help="required with a dataset; default with a subset: <subset-dir>/preds/preds.hdf5")
    p.add_argument("--out-dir", help="default: the directory of --preds with a dataset, <subset-dir> with a subset")
    p.add_argument("--ce-match", choices=CE_MATCH_CHOICES, default="exact")
    args = p.parse_args(argv)
    if args.subset_dir:
        if args.split or args.fold or args.ms2_table:
            p.error("--split, --fold and --ms2-table go with --dataset-dir, not --subset-dir")
    else:
        if not args.preds:
            p.error("--preds is required with a dataset")
        args.dataset_dir = args.dataset_dir or "data/spec_datasets/msnlib"
        args.split = args.split or "mces10"
        args.fold = args.fold or "test"
        args.ms2_table = args.ms2_table or "eval_msnlib/data/msnlib_ms2.parquet"
    return args


if __name__ == "__main__":
    main(parse_args())
