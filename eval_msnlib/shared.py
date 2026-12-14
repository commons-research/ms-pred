"""Constants and plot helpers shared by evaluate.py and compare.py (imports matplotlib and pandas only)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

MZ_BINS = [100, 200, 250, 300, 350, 400, 450, 500, 600, 2000]  # precursor m/z bins of the violins
HEATMAP_MZ_BINS = [100, 250, 350, 450, 2000]  # coarser bins of the m/z x NCE heatmap
METRICS = {
    "entropy_sim": ("entropy similarity", "entropy_sim_binned", "binned entropy (0.1 Da, unweighted, ms-pred convention)"),
    "modified_cosine": ("modified cosine (matchms 1.0.0)", "entropy_sim", "entropy similarity (matchms 1.0.0)"),
}
MODEL_NAMES = {"glacier": "GLACIER", "cfmid": "CFM-ID"}
BREAKDOWN_GROUPS = ["polarity", "adduct", "nce", "sub_library"]  # breakdown tables of a dataset evaluation
GROUP_PANELS = [("polarity", "polarity"), ("adduct", "adduct"), ("sub_library", "MSnLib sub-library")]  # (column, x label) figure panels


def mz_nce_pivot(df, values):
    """Mean of ``values`` (a Series aligned with ``df``) by precursor m/z bin (rows) x NCE (columns)."""
    return pd.DataFrame({"mz_bin": pd.cut(df.precursor_mz, HEATMAP_MZ_BINS), "nce": df.nce, "value": values}).pivot_table(
        index="mz_bin", columns="nce", values="value", aggfunc="mean", observed=True)


def save_figure(fig, path, title, **suptitle_kwargs):
    """Title ``fig``, lay it out, write it to ``path`` and close it."""
    fig.suptitle(title, **suptitle_kwargs)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
