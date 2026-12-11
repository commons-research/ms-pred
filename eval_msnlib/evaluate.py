"""Score a model's predictions against MSnLib spectra and plot entropy similarity and modified cosine.

Runs in the project env (for ms_pred.common.PredSpecDB) with NumPy 2 overlaid, which matchms 1.0.0
requires; torch warns "Failed to initialize NumPy" on import, harmless here since no tensors are used:
  uv run --extra cpu --with matchms==1.0.0 --with matplotlib --with seaborn \
      --with statsmodels python eval_msnlib/evaluate.py [options]

Options:
  --subset-dir DIR   subset made by prepare_subset.py (spectra.parquet); default eval_msnlib/subset_500.
  --model {glacier,cfmid}
                     model that made the predictions, named in plot titles; default glacier.
  --preds FILE       prediction HDF5 (PredSpecDB); default <subset-dir>/preds/preds.hdf5.
  --out-dir DIR      where similarities.tsv, summary.txt and plots/ go; default <subset-dir>.
  --ce-match {exact,nearest}
                     CE matching, pairing each MSnLib spectrum with a prediction of its molecule;
                     default exact.
                       exact    the prediction at the spectrum's eV rounded to a whole number. Used
                                for GLACIER, which is asked to predict at each spectrum's rounded eV.
                       nearest  the prediction closest in eV, ties going to the lower collision
                                energy; one prediction may serve several spectra. Used for CFM-ID,
                                which predicts only at its Energy levels (10, 20, 40 eV), so exact
                                would leave most fractional-eV MSnLib spectra unmatched. Same
                                convention as the nearest matcher of analysis/spec_pred_eval.py.
                                Adds the matched Energy level as column matched_ev of
                                similarities.tsv and a panel by it to 03_vs_collision_energy.png.

Metrics per MSnLib spectrum (prediction matched by molecule and collision energy, see --ce-match):
  entropy_sim         Li et al. 2021 spectral entropy similarity, matchms 1.0.0 Entropy with its
                      defaults (intensity weighting, 0.01 Da tolerance, peaks <1% of base peak and
                      within 1.6 Da of the precursor removed); precursors as for modified_cosine.
  entropy_sim_binned  unweighted entropy similarity on 0.1 Da bins up to m/z 1500, the
                      convention of analysis/spec_pred_eval.py in this repo.
  modified_cosine     matchms 1.0.0 ModifiedCosine with its defaults (0.01 Da tolerance, intensity
                      power 1, peaks <1% of base peak and within 1.6 Da of the precursor removed);
                      prediction precursor = theoretical [M+H]+ m/z.
  n_true_peaks, true_spectral_entropy
                      experimental peaks after removing those <1% of the base peak.
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matchms import Spectrum
from matchms.similarity import Entropy, ModifiedCosine
import numpy as np
import pandas as pd
import seaborn as sns
from ms_pred.common import PredSpecDB

NUM_BINS, UPPER = 15000, 1500
MZ_BINS = [100, 200, 250, 300, 350, 400, 450, 500, 600, 2000]  # precursor m/z bins of the violins
HEATMAP_MZ_BINS = [100, 250, 350, 450, 2000]  # coarser bins of the m/z x NCE heatmap
MOD_COS = ModifiedCosine()
ENTROPY = Entropy()
METRICS = {
    "entropy_sim": ("entropy similarity", "entropy_sim_binned", "binned entropy (0.1 Da, unweighted, ms-pred convention)"),
    "modified_cosine": ("modified cosine (matchms 1.0.0)", "entropy_sim", "entropy similarity (matchms 1.0.0)"),
}
MODEL_NAMES = {"glacier": "GLACIER", "cfmid": "CFM-ID"}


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


def match_nearest(ev, predicted_evs):
    """The predicted eV closest to ev, ties going to the lower one (analysis/spec_pred_eval.py convention)."""
    return min(predicted_evs, key=lambda p: (abs(p - ev), p))


CE_MATCHERS = {"exact": match_exact, "nearest": match_nearest}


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


def score(spectra, preds, ce_match="exact"):
    rows = []
    for r in spectra.itertuples():
        by_ev = preds.get(r.mol_id)
        matched_ev = CE_MATCHERS[ce_match](r.ev, list(by_ev)) if by_ev else None
        if matched_ev is None:
            continue
        pred = by_ev[matched_ev]
        pred = pred[pred[:, 1] > 0]
        pred = pred[np.argsort(pred[:, 0])]  # stored by intensity; matchms needs ascending m/z
        true = parse_peaks(r.mzs, r.intensities)
        true_clean = true[true[:, 1] >= 0.01 * true[:, 1].max()]
        pred_spec = Spectrum(mz=pred[:, 0].astype(float), intensities=pred[:, 1].astype(float), metadata={"precursor_mz": r.theo_mz})
        true_spec = Spectrum(mz=true[:, 0].astype(float), intensities=true[:, 1].astype(float), metadata={"precursor_mz": r.precursor_mz})
        rows.append({
            "identifier": r.identifier,
            **({"matched_ev": matched_ev} if ce_match == "nearest" else {}),
            "entropy_sim": float(ENTROPY.pair(pred_spec, true_spec)),
            "entropy_sim_binned": binned_entropy_sim(pred, true),
            "modified_cosine": float(MOD_COS.pair(pred_spec, true_spec)["score"]),
            "n_true_peaks": len(true_clean),
            "true_spectral_entropy": spectral_entropy(true_clean),
        })
    return spectra.drop(columns=["mzs", "intensities"]).merge(pd.DataFrame(rows), on="identifier")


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


def plot(df, out, m, model):
    name, cmp, cmp_label = METRICS[m]
    out.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")
    title = f"{model} vs MSnLib [M+H]+ SINGLE_BEST_SCAN, not in MassSpecGym ({df.mol_id.nunique()} mols, {len(df)} spectra)"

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
    fig.suptitle(title); fig.tight_layout(); fig.savefig(out / "01_distribution.png", dpi=150); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    axes[0].scatter(df.precursor_mz, df[m], s=6, alpha=0.4)
    sns.regplot(data=df, x="precursor_mz", y=m, lowess=True, scatter=False, ax=axes[0], color="r")
    axes[0].set_xlabel("precursor m/z ([M+H]+)"); axes[0].set_title(f"{name} vs ion mass")
    binned_box(df, m, axes[1], "precursor_mz", MZ_BINS, "precursor m/z")
    fig.suptitle(title); fig.tight_layout(); fig.savefig(out / "02_vs_precursor_mz.png", dpi=150); plt.close(fig)

    by_level = "matched_ev" in df
    fig, axes = plt.subplots(1, 3 if by_level else 2, figsize=(18 if by_level else 12, 5))
    cat_box(df, m, axes[0], "nce", "collision energy (MSnLib NCE)")
    piv = df.assign(mz_bin=pd.cut(df.precursor_mz, HEATMAP_MZ_BINS)).pivot_table(
        index="mz_bin", columns="nce", values=m, aggfunc="mean", observed=True)
    sns.heatmap(piv, annot=True, fmt=".2f", cmap="viridis", ax=axes[1], vmin=0, vmax=1)
    axes[1].set_title(f"mean {name} by m/z bin x NCE")
    axes[1].set_ylabel("precursor m/z bin")
    axes[1].tick_params(axis="y", rotation=0)
    if by_level:
        cat_box(df, m, axes[2], "matched_ev", "matched Energy level (eV)")
    fig.suptitle(title); fig.tight_layout(); fig.savefig(out / "03_vs_collision_energy.png", dpi=150); plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    cat_box(df, m, axes[0], "source_instrument", "instrument (MSnLib source_instrument)")
    cat_box(df, m, axes[1], "description", "MSnLib sub-library")
    cat_box(df, m, axes[2], "quality_chimeric", "MSnLib chimeric flag")
    fig.suptitle(title); fig.tight_layout(); fig.savefig(out / "04_vs_instrument_library_quality.png", dpi=150); plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    for ax, col, label in [
        (axes[0, 0], "max_tanimoto_msg", "max Tanimoto to MassSpecGym (Morgan r2)"),
        (axes[0, 1], "n_true_peaks", "experimental peaks (after 1% noise cleaning)"),
        (axes[1, 0], "true_spectral_entropy", "spectral entropy of experimental spectrum"),
        (axes[1, 1], "heavy_atoms", "heavy atoms"),
    ]:
        ax.scatter(df[col], df[m], s=6, alpha=0.4)
        sns.regplot(data=df, x=col, y=m, lowess=True, scatter=False, ax=ax, color="r")
        rho = df[[col, m]].corr(method="spearman").iloc[0, 1]
        ax.set_xlabel(label); ax.set_title(f"Spearman rho = {rho:.2f}")
    if (df.n_true_peaks > 0).all():
        axes[0, 1].set_xscale("log")
    fig.suptitle(title); fig.tight_layout(); fig.savefig(out / "05_vs_molecule_and_spectrum.png", dpi=150); plt.close(fig)


def summarize(df):
    lines = [f"spectra={len(df)} molecules={df.mol_id.nunique()}",
             df[list(METRICS) + ["entropy_sim_binned"]].describe().round(3).to_string()]
    for col in ["nce", "description", "quality_chimeric", "source_instrument"]:
        lines.append(df.groupby(col)[list(METRICS)].agg(["count", "mean", "median"]).round(3).to_string())
    for m in METRICS:
        lines.append(f"Spearman rho vs {m}:\n" + "\n".join(
            f"  {col}: {df[[col, m]].corr(method='spearman').iloc[0, 1]:.3f}"
            for col in ["precursor_mz", "nce", "ev", "max_tanimoto_msg", "n_true_peaks",
                        "true_spectral_entropy", "heavy_atoms"]))
    return "\n\n".join(lines)


def main(args):
    sub = Path(args.subset_dir)
    out = Path(args.out_dir) if args.out_dir else sub
    out.mkdir(parents=True, exist_ok=True)
    spectra = pd.read_parquet(sub / "spectra.parquet")
    preds = load_preds(Path(args.preds) if args.preds else sub / "preds" / "preds.hdf5")
    df = score(spectra, preds, args.ce_match)
    print(f"matched {len(df)}/{len(spectra)} spectra to predictions")
    df.to_csv(out / "similarities.tsv", sep="\t", index=False)
    for m in METRICS:
        plot(df, out / "plots" / m, m, MODEL_NAMES[args.model])
    summary = summarize(df)
    (out / "summary.txt").write_text(summary + "\n")
    print(summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--subset-dir", default="eval_msnlib/subset_500")
    p.add_argument("--model", choices=MODEL_NAMES, default="glacier")
    p.add_argument("--preds", help="default: <subset-dir>/preds/preds.hdf5")
    p.add_argument("--out-dir", help="default: <subset-dir>")
    p.add_argument("--ce-match", choices=CE_MATCHERS, default="exact")
    main(p.parse_args())
