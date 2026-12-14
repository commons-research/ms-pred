"""Compare GLACIER and CFM-ID on the MSnLib spectra both scored, from evaluate.py's similarity tables.

No rescoring: reads the per-spectrum similarities.tsv tables of one or several GLACIER seeds and of CFM-ID,
joins them on identifier and compares entropy similarity and modified cosine. Run it as evaluate.py's
docstring shows for that script, with compare.py in place of evaluate.py (it needs only matplotlib,
seaborn and pandas).

Only spectra scored by CFM-ID and by every GLACIER seed are compared. The GLACIER score of a spectrum is its
mean over the seeds; results are the mean ± sd (n - 1) over seeds of each seed's mean score, and the same for
the difference GLACIER minus CFM-ID. With one seed there is no sd.

Options:
  --subset-dir DIR  subset dir (the earlier benchmark); sets the defaults below.
  --glacier FILE [FILE ...]
                    GLACIER tables, one per seed; default <subset-dir>/similarities.tsv.
  --cfmid FILE      CFM-ID table; default <subset-dir>/cfmid/similarities.tsv.
  --out-dir DIR     where summary.txt, breakdowns/ and <metric>/ plots go; default <subset-dir>/comparison.
  Without --subset-dir (an MSnLib dataset comparison), --glacier, --cfmid and --out-dir are required.

Per metric: 01 overlaid histogram + ECDF, 02 per-spectrum GLACIER vs CFM-ID scatter with win/tie/loss
(tie = exact equality), 03 violins of both models by NCE and precursor m/z bin, 04 heatmap of the
mean difference (GLACIER minus CFM-ID) by precursor m/z bin x NCE, and, when the tables have the polarity,
adduct and sub_library columns of a dataset evaluation, 05 violins by those.

breakdowns/<group>.tsv, also in summary.txt, hold per polarity, adduct, NCE and sub-library group present in
the shared spectra (or just NCE, for a subset) the number of spectra and, per metric, the GLACIER mean and sd
over seeds, the CFM-ID mean and the difference's mean and sd.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import seaborn as sns
from shared import METRICS, MODEL_NAMES, MZ_BINS, mz_nce_pivot, plt, save_figure

GLACIER, CFMID = MODEL_NAMES["glacier"], MODEL_NAMES["cfmid"]
KEYS = ["identifier", "mol_id", "precursor_mz", "nce"]
GROUPS = ["polarity", "adduct", "nce", "sub_library"]  # breakdowns, those a table has
GROUP_PANELS = [("polarity", "polarity"), ("adduct", "adduct"), ("sub_library", "MSnLib sub-library")]


def join(glacier_seeds, cfmid):
    """Spectra scored by every seed and by CFM-ID, one row each.

    Columns: the spectrum keys and groups, and per metric ``<metric>_<GLACIER>`` (mean over seeds) and
    ``<metric>_<CFMID>``. Also returns, per metric, a spectra x seeds DataFrame of the GLACIER scores.
    """
    shared = set(cfmid.identifier).intersection(*(set(t.identifier) for t in glacier_seeds))
    first = glacier_seeds[0]
    df = first[first.identifier.isin(shared)][KEYS + [c for c in GROUPS if c in first and c not in KEYS]]
    df = df.reset_index(drop=True)
    seed_scores = {m: pd.DataFrame({i: t.set_index("identifier").loc[df.identifier, m].to_numpy()
                                    for i, t in enumerate(glacier_seeds)}) for m in METRICS}
    cfmid = cfmid.set_index("identifier")
    for m in METRICS:
        df[f"{m}_{GLACIER}"] = seed_scores[m].mean(axis=1)
        df[f"{m}_{CFMID}"] = cfmid.loc[df.identifier, m].to_numpy()
    return df, seed_scores


def win_tie_loss(df, m):
    glacier_scores, cfmid_scores = df[f"{m}_{GLACIER}"], df[f"{m}_{CFMID}"]
    return (int((glacier_scores > cfmid_scores).sum()), int((glacier_scores == cfmid_scores).sum()),
            int((glacier_scores < cfmid_scores).sum()))


def long_form(df, m):
    keys = [c for c in df if c in KEYS + GROUPS]
    return pd.concat([df[keys].assign(model=name, score=df[f"{m}_{name}"]) for name in (GLACIER, CFMID)],
                     ignore_index=True)


def violins(ax, long, col, order, label):
    sns.violinplot(data=long, x=col, y="score", hue="model", order=order, hue_order=[GLACIER, CFMID], ax=ax,
                   split=False, inner="quartile", cut=0, density_norm="width", linewidth=0.8)
    counts = long[long.model == GLACIER][col].value_counts()
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels([f"{o}\n(n={counts.get(o, 0)})" for o in order], rotation=30, ha="right", fontsize=8)
    ax.set_xlabel(label)


def plot(df, out, m, n_seeds):
    name = METRICS[m][0]
    out.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")
    seeds = f", {GLACIER} mean of {n_seeds} seeds" if n_seeds > 1 else ""
    title = f"{GLACIER} vs {CFMID} on MSnLib, {name} ({df.mol_id.nunique()} mols, {len(df)} shared spectra{seeds})"
    long = long_form(df, m)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    sns.histplot(data=long, x="score", hue="model", hue_order=[GLACIER, CFMID], bins=np.linspace(0, 1, 41),
                 element="step", ax=axes[0])
    axes[0].set_title(f"Per-spectrum {name}")
    sns.ecdfplot(data=long, x="score", hue="model", hue_order=[GLACIER, CFMID], ax=axes[1])
    axes[1].set_title("Cumulative distribution")
    save_figure(fig, out / "01_distribution.png", title)

    win, tie, loss = win_tie_loss(df, m)
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(df[f"{m}_{CFMID}"], df[f"{m}_{GLACIER}"], s=6, alpha=0.4)
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_xlabel(f"{CFMID} {name}"); ax.set_ylabel(f"{GLACIER} {name}")
    ax.set_title(f"{GLACIER} wins {win}, ties {tie}, loses {loss}")
    save_figure(fig, out / "02_scatter.png", title, fontsize=9)

    fig, axes = plt.subplots(1, 2, figsize=(16, 5))
    nce = long.assign(nce=long.nce.astype(str))
    violins(axes[0], nce, "nce", [str(n) for n in sorted(df.nce.unique())], "collision energy (MSnLib NCE)")
    bins = pd.cut(long.precursor_mz, MZ_BINS)
    violins(axes[1], long.assign(mz_bin=bins.astype(str)), "mz_bin",
            [str(c) for c in bins.cat.categories if (bins == c).any()], "precursor m/z")
    save_figure(fig, out / "03_by_nce_and_precursor_mz.png", title)

    piv = mz_nce_pivot(df, df[f"{m}_{GLACIER}"] - df[f"{m}_{CFMID}"])
    fig, ax = plt.subplots(figsize=(7, 5))
    sns.heatmap(piv, annot=True, fmt=".2f", cmap="RdBu", center=0, vmin=-1, vmax=1, ax=ax)
    ax.set_title(f"mean {GLACIER} minus {CFMID} {name}"); ax.set_ylabel("precursor m/z bin"); ax.set_xlabel("NCE")
    ax.tick_params(axis="y", rotation=0)
    save_figure(fig, out / "04_mean_difference_heatmap.png", title, fontsize=9)

    panels = [(col, label) for col, label in GROUP_PANELS if col in df]
    if panels:
        fig, axes = plt.subplots(1, len(panels), figsize=(6 * len(panels), 5), squeeze=False)
        for ax, (col, label) in zip(axes[0], panels):
            violins(ax, long, col, sorted(df[col].unique()), label)
        save_figure(fig, out / "05_by_polarity_adduct_sub_library.png", title)


def pm(mean, sd):
    """``mean ± sd``, or the mean alone when there is no sd (one seed)."""
    return f"{mean:.3f}" if pd.isna(sd) else f"{mean:.3f} ± {sd:.3f}"


def breakdown(df, seed_scores, col):
    """Per ``col`` group of the shared spectra: spectra, and per metric the GLACIER mean and sd over seeds, the
    CFM-ID mean and the difference's mean and sd over seeds. Each seed contributes its mean over the group."""
    table = pd.DataFrame({"n_spectra": df[col].value_counts().sort_index()})
    for m in METRICS:
        per_seed = seed_scores[m].groupby(df[col]).mean()
        cfmid_mean = df.groupby(col)[f"{m}_{CFMID}"].mean()
        difference = per_seed.sub(cfmid_mean, axis=0)
        table[f"{m}_glacier_mean"], table[f"{m}_glacier_sd"] = per_seed.mean(axis=1), per_seed.std(axis=1, ddof=1)
        table[f"{m}_cfmid_mean"] = cfmid_mean
        table[f"{m}_difference_mean"], table[f"{m}_difference_sd"] = difference.mean(axis=1), difference.std(axis=1, ddof=1)
    table.index.name = col
    return table


def format_breakdown(table):
    shown = table[["n_spectra"]].copy()
    for m in METRICS:
        shown[f"{m} {GLACIER}"] = [pm(a, b) for a, b in zip(table[f"{m}_glacier_mean"], table[f"{m}_glacier_sd"])]
        shown[f"{m} {CFMID}"] = table[f"{m}_cfmid_mean"].map("{:.3f}".format)
        shown[f"{m} difference"] = [pm(a, b) for a, b in zip(table[f"{m}_difference_mean"], table[f"{m}_difference_sd"])]
    return shown.to_string()


def summarize(glacier_seeds, cfmid, df, seed_scores, tables):
    n_glacier = len(set(glacier_seeds[0].identifier).intersection(*(set(t.identifier) for t in glacier_seeds[1:])))
    n_cfmid = cfmid.identifier.nunique()
    cols = [f"{m}_{n}" for m in METRICS for n in (GLACIER, CFMID)]
    lines = [
        f"spectra scored: {GLACIER}={n_glacier} {CFMID}={n_cfmid}",
        f"dropped from shared set: {GLACIER}={n_glacier - len(df)} {CFMID}={n_cfmid - len(df)}",
        f"shared spectra={len(df)} molecules={df.mol_id.nunique()}",
    ]
    if len(glacier_seeds) > 1:
        lines.insert(1, f"{GLACIER} seeds: {len(glacier_seeds)}; spectra scored per seed: "
                        + " ".join(str(t.identifier.nunique()) for t in glacier_seeds))
    lines.append(f"mean ± sd over seeds (n - 1), on the shared spectra:\n" + "\n".join(
        f"  {m}: {GLACIER} {pm(*seed_stats(seed_scores[m].mean()))}, {CFMID} {df[f'{m}_{CFMID}'].mean():.3f}, "
        f"difference {pm(*seed_stats(seed_scores[m].mean() - df[f'{m}_{CFMID}'].mean()))}" for m in METRICS))
    lines += [
        f"win/tie/loss ({GLACIER} vs {CFMID}, tie = exact equality):\n" + "\n".join(
            "  {}: win={} tie={} loss={}".format(m, *win_tie_loss(df, m)) for m in METRICS),
        "overall:\n" + df[cols].agg(["mean", "median"]).round(3).to_string(),
    ]
    lines += [f"by {col}:\n" + format_breakdown(table) for col, table in tables.items()]
    return "\n\n".join(lines)


def seed_stats(per_seed):
    """Mean and sd (n - 1; NaN for one seed) of a Series with one value per seed."""
    return per_seed.mean(), per_seed.std(ddof=1)


def main(args):
    sub = Path(args.subset_dir) if args.subset_dir else None
    out = Path(args.out_dir) if args.out_dir else sub / "comparison"
    glacier_seeds = [pd.read_csv(path, sep="\t") for path in (args.glacier or [sub / "similarities.tsv"])]
    cfmid = pd.read_csv(args.cfmid or sub / "cfmid" / "similarities.tsv", sep="\t")
    df, seed_scores = join(glacier_seeds, cfmid)
    out.mkdir(parents=True, exist_ok=True)
    for m in METRICS:
        plot(df, out / m, m, len(glacier_seeds))
    tables = {col: breakdown(df, seed_scores, col) for col in GROUPS if col in df}
    (out / "breakdowns").mkdir(exist_ok=True)
    for col, table in tables.items():
        table.to_csv(out / "breakdowns" / f"{col}.tsv", sep="\t")
    summary = summarize(glacier_seeds, cfmid, df, seed_scores, tables)
    (out / "summary.txt").write_text(summary + "\n")
    print(summary)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--subset-dir", help="default for --glacier, --cfmid and --out-dir; without it all three are required")
    p.add_argument("--glacier", nargs="+", help="one table per seed; default: <subset-dir>/similarities.tsv")
    p.add_argument("--cfmid", help="default: <subset-dir>/cfmid/similarities.tsv")
    p.add_argument("--out-dir", help="default: <subset-dir>/comparison")
    args = p.parse_args(argv)
    if not args.subset_dir and not (args.glacier and args.cfmid and args.out_dir):
        p.error("without --subset-dir, --glacier, --cfmid and --out-dir are required")
    return args


if __name__ == "__main__":
    main(parse_args())
