"""Compare GLACIER and CFM-ID on the MSnLib spectra both scored, from evaluate.py's similarity tables.

No rescoring: reads the two per-spectrum similarities.tsv tables, joins them on identifier and
compares entropy similarity and modified cosine. Same env as evaluate.py (imports its bins):
  uv run --extra cpu --with matchms==1.0.0 --with matplotlib --with seaborn \
      --with statsmodels python eval_msnlib/compare.py [options]

Options:
  --subset-dir DIR  subset dir; default eval_msnlib/subset_500.
  --glacier FILE    GLACIER table; default <subset-dir>/similarities.tsv.
  --cfmid FILE      CFM-ID table; default <subset-dir>/cfmid/similarities.tsv.
  --out-dir DIR     where summary.txt and <metric>/ plots go; default <subset-dir>/comparison.

Per metric: 01 overlaid histogram + ECDF, 02 per-spectrum GLACIER vs CFM-ID scatter with win/tie/loss
(tie = exact equality), 03 violins of both models by NCE and precursor m/z bin, 04 heatmap of the
mean difference (GLACIER minus CFM-ID) by precursor m/z bin x NCE.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from evaluate import HEATMAP_MZ_BINS, METRICS, MODEL_NAMES, MZ_BINS  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402

G, C = MODEL_NAMES["glacier"], MODEL_NAMES["cfmid"]
KEYS = ["identifier", "mol_id", "precursor_mz", "nce"]


def join(glacier, cfmid):
    """Shared spectra, one row each, metric columns suffixed with the model display name."""
    return glacier[KEYS + list(METRICS)].merge(
        cfmid[["identifier"] + list(METRICS)], on="identifier", suffixes=(f"_{G}", f"_{C}"))


def win_tie_loss(df, m):
    g, c = df[f"{m}_{G}"], df[f"{m}_{C}"]
    return int((g > c).sum()), int((g == c).sum()), int((g < c).sum())


def long_form(df, m):
    return pd.concat([df[KEYS].assign(model=name, score=df[f"{m}_{name}"]) for name in (G, C)],
                     ignore_index=True)


def violins(ax, long, col, order, label):
    sns.violinplot(data=long, x=col, y="score", hue="model", order=order, hue_order=[G, C], ax=ax,
                   split=False, inner="quartile", cut=0, density_norm="width", linewidth=0.8)
    counts = long[long.model == G][col].value_counts()
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels([f"{o}\n(n={counts.get(o, 0)})" for o in order], rotation=30, ha="right", fontsize=8)
    ax.set_xlabel(label)


def plot(df, out, m):
    name = METRICS[m][0]
    out.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")
    title = f"{G} vs {C} on MSnLib, {name} ({df.mol_id.nunique()} mols, {len(df)} shared spectra)"
    long = long_form(df, m)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    sns.histplot(data=long, x="score", hue="model", hue_order=[G, C], bins=np.linspace(0, 1, 41),
                 element="step", ax=axes[0])
    axes[0].set_title(f"Per-spectrum {name}")
    sns.ecdfplot(data=long, x="score", hue="model", hue_order=[G, C], ax=axes[1])
    axes[1].set_title("Cumulative distribution")
    fig.suptitle(title); fig.tight_layout(); fig.savefig(out / "01_distribution.png", dpi=150); plt.close(fig)

    win, tie, loss = win_tie_loss(df, m)
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(df[f"{m}_{C}"], df[f"{m}_{G}"], s=6, alpha=0.4)
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_xlabel(f"{C} {name}"); ax.set_ylabel(f"{G} {name}")
    ax.set_title(f"{G} wins {win}, ties {tie}, loses {loss}")
    fig.suptitle(title, fontsize=9); fig.tight_layout(); fig.savefig(out / "02_scatter.png", dpi=150); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(16, 5))
    nce = long.assign(nce=long.nce.astype(str))
    violins(axes[0], nce, "nce", [str(n) for n in sorted(df.nce.unique())], "collision energy (MSnLib NCE)")
    bins = pd.cut(long.precursor_mz, MZ_BINS)
    violins(axes[1], long.assign(mz_bin=bins.astype(str)), "mz_bin",
            [str(c) for c in bins.cat.categories if (bins == c).any()], "precursor m/z")
    fig.suptitle(title); fig.tight_layout(); fig.savefig(out / "03_by_nce_and_precursor_mz.png", dpi=150); plt.close(fig)

    piv = df.assign(diff=df[f"{m}_{G}"] - df[f"{m}_{C}"], mz_bin=pd.cut(df.precursor_mz, HEATMAP_MZ_BINS)
                    ).pivot_table(index="mz_bin", columns="nce", values="diff", aggfunc="mean", observed=True)
    fig, ax = plt.subplots(figsize=(7, 5))
    sns.heatmap(piv, annot=True, fmt=".2f", cmap="RdBu", center=0, vmin=-1, vmax=1, ax=ax)
    ax.set_title(f"mean {G} minus {C} {name}"); ax.set_ylabel("precursor m/z bin"); ax.set_xlabel("NCE")
    ax.tick_params(axis="y", rotation=0)
    fig.suptitle(title, fontsize=9); fig.tight_layout(); fig.savefig(out / "04_mean_difference_heatmap.png", dpi=150); plt.close(fig)


def summarize(glacier, cfmid, df):
    n_g, n_c = glacier.identifier.nunique(), cfmid.identifier.nunique()
    cols = [f"{m}_{n}" for m in METRICS for n in (G, C)]
    lines = [
        f"spectra scored: {G}={n_g} {C}={n_c}",
        f"dropped from shared set: {G}={n_g - len(df)} {C}={n_c - len(df)}",
        f"shared spectra={len(df)} molecules={df.mol_id.nunique()}",
        f"win/tie/loss ({G} vs {C}, tie = exact equality):\n" + "\n".join(
            "  {}: win={} tie={} loss={}".format(m, *win_tie_loss(df, m)) for m in METRICS),
        "overall:\n" + df[cols].agg(["mean", "median"]).round(3).to_string(),
        "by NCE:\n" + df.groupby("nce")[cols].agg(["count", "mean", "median"]).round(3).to_string(),
    ]
    return "\n\n".join(lines)


def main(args):
    sub = Path(args.subset_dir)
    out = Path(args.out_dir) if args.out_dir else sub / "comparison"
    glacier = pd.read_csv(args.glacier or sub / "similarities.tsv", sep="\t")
    cfmid = pd.read_csv(args.cfmid or sub / "cfmid" / "similarities.tsv", sep="\t")
    df = join(glacier, cfmid)
    out.mkdir(parents=True, exist_ok=True)
    for m in METRICS:
        plot(df, out / m, m)
    summary = summarize(glacier, cfmid, df)
    (out / "summary.txt").write_text(summary + "\n")
    print(summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--subset-dir", default="eval_msnlib/subset_500")
    p.add_argument("--glacier", help="default: <subset-dir>/similarities.tsv")
    p.add_argument("--cfmid", help="default: <subset-dir>/cfmid/similarities.tsv")
    p.add_argument("--out-dir", help="default: <subset-dir>/comparison")
    main(p.parse_args())
