"""``eval_msnlib/compare.py``: GLACIER vs CFM-ID on the spectra both models scored."""
import runpy
import sys
from pathlib import Path

import pandas as pd
import pytest

pytest.importorskip("matplotlib")
pytest.importorskip("seaborn")

EVAL_DIR = Path(__file__).parents[1] / "eval_msnlib"
COMPARE = EVAL_DIR / "compare.py"
PLOTS = ["01_distribution.png", "02_scatter.png", "03_by_nce_and_precursor_mz.png", "04_mean_difference_heatmap.png"]


def _table(ids, entropy, cosine):
    """Per-spectrum similarity rows as evaluate.py writes them (only the columns compare reads)."""
    return pd.DataFrame({
        "identifier": [f"MSnLibID{i}" for i in ids],
        "mol_id": [f"msnlib_{i // 2}" for i in ids],
        "precursor_mz": [120.0 + 60 * i for i in ids],
        "nce": [[30.0, 60.0][i % 2] for i in ids],
        "entropy_sim": entropy,
        "modified_cosine": cosine,
    })


def _write_tables(glacier_path: Path, cfmid_path: Path):
    """GLACIER scored spectra 0-6, CFM-ID 2-8: 5 shared, 2 dropped from each."""
    glacier_path.parent.mkdir(parents=True, exist_ok=True)
    cfmid_path.parent.mkdir(parents=True, exist_ok=True)
    # shared 2..6; entropy: G wins 2,3,4, ties 5, loses 6. cosine: G wins 2, ties 3,4, loses 5,6.
    _table(range(7), [0.9, 0.9, 0.8, 0.7, 0.6, 0.5, 0.1],
           [0.9, 0.9, 0.8, 0.4, 0.4, 0.2, 0.1]).to_csv(glacier_path, sep="\t", index=False)
    _table(range(2, 9), [0.1, 0.2, 0.3, 0.5, 0.9, 0.0, 0.0],
           [0.1, 0.4, 0.4, 0.3, 0.6, 0.0, 0.0]).to_csv(cfmid_path, sep="\t", index=False)


def _compare(monkeypatch, *args):
    monkeypatch.setattr(sys, "argv", [str(COMPARE), *args])
    monkeypatch.syspath_prepend(str(EVAL_DIR))  # run as a script, compare.py imports its sibling shared.py
    runpy.run_path(str(COMPARE), run_name="__main__")


def test_defaults_compare_the_subsets_tables_on_shared_spectra(tmp_path, monkeypatch):
    sub = tmp_path / "subset"
    _write_tables(sub / "similarities.tsv", sub / "cfmid" / "similarities.tsv")

    _compare(monkeypatch, "--subset-dir", str(sub))

    summary = (sub / "comparison" / "summary.txt").read_text()
    assert "spectra scored: GLACIER=7 CFM-ID=7" in summary
    assert "dropped from shared set: GLACIER=2 CFM-ID=2" in summary
    assert "shared spectra=5" in summary
    assert "entropy_sim: win=3 tie=1 loss=1" in summary
    assert "modified_cosine: win=1 tie=2 loss=2" in summary
    for m in ["entropy_sim", "modified_cosine"]:
        assert all((sub / "comparison" / m / p).exists() for p in PLOTS)


def test_inputs_and_output_are_overridable(tmp_path, monkeypatch):
    sub, out = tmp_path / "subset", tmp_path / "out"
    glacier, cfmid = tmp_path / "g" / "sims.tsv", tmp_path / "c" / "sims.tsv"
    _write_tables(glacier, cfmid)
    pd.read_csv(cfmid, sep="\t").iloc[:3].to_csv(cfmid, sep="\t", index=False)  # CFM-ID scored 2, 3, 4

    _compare(monkeypatch, "--subset-dir", str(sub), "--glacier", str(glacier), "--cfmid", str(cfmid),
             "--out-dir", str(out))

    summary = (out / "summary.txt").read_text()
    assert "dropped from shared set: GLACIER=4 CFM-ID=0" in summary
    assert "shared spectra=3" in summary
    assert "entropy_sim: win=3 tie=0 loss=0" in summary
    assert all((out / "modified_cosine" / p).exists() for p in PLOTS)
    assert not sub.exists()


# --- several GLACIER seeds, MSnLib dataset tables (with polarity, adduct and sub-library) ---------------------

# per spectrum 0-6: (polarity, adduct, NCE, sub-library)
METADATA = [
    ("positive", "[M+H]+", 30.0, "ENAMDISC"),  # 0: not scored by CFM-ID
    ("positive", "[M+H]+", 60.0, "ENAMDISC"),
    ("positive", "[M+H]+", 30.0, "ENAMDISC"),
    ("positive", "[M+Na]+", 45.0, "MCEBIO"),
    ("negative", "[M-H]-", 30.0, "MCEBIO"),
    ("negative", "[M+Cl]-", 45.0, "MCEBIO"),  # 5: missing from the third seed
    ("positive", "[M+K]+", 30.0, "ENAMDISC"),  # 6: only scored by CFM-ID
]


def _dataset_table(entropy_by_id):
    """Per-spectrum similarity rows of a dataset evaluation, as evaluate.py writes them (the columns compare reads)."""
    ids = list(entropy_by_id)
    return pd.DataFrame({
        "identifier": [f"MSnLibID{i}" for i in ids],
        "mol_id": [f"msnlib_{i}" for i in ids],
        "precursor_mz": [120.0 + 60 * i for i in ids],
        "nce": [METADATA[i][2] for i in ids],
        "polarity": [METADATA[i][0] for i in ids],
        "adduct": [METADATA[i][1] for i in ids],
        "sub_library": [METADATA[i][3] for i in ids],
        "entropy_sim": list(entropy_by_id.values()),
        "modified_cosine": [0.5 * e for e in entropy_by_id.values()],
    })


def _write_seed_tables(tmp_path: Path):
    """Three GLACIER seeds and CFM-ID; both models scored spectra 1-4 (every seed did) and CFM-ID is constant 0.5."""
    glacier = []
    for seed, scores in enumerate([
        {0: 0.9, 1: 0.5, 2: 0.6, 3: 0.4, 4: 0.5, 5: 0.9},
        {0: 0.9, 1: 0.6, 2: 0.7, 3: 0.4, 4: 0.5, 5: 0.9},
        {0: 0.9, 1: 0.7, 2: 0.8, 3: 0.7, 4: 0.8},
    ]):
        path = tmp_path / f"seed{seed}" / "similarities.tsv"
        path.parent.mkdir()
        _dataset_table(scores).to_csv(path, sep="\t", index=False)
        glacier.append(path)
    cfmid = tmp_path / "cfmid" / "similarities.tsv"
    cfmid.parent.mkdir()
    _dataset_table({i: 0.5 for i in range(1, 7)}).to_csv(cfmid, sep="\t", index=False)
    return glacier, cfmid


def test_seeds_are_aggregated_to_mean_and_sd_over_the_spectra_every_seed_and_cfmid_scored(tmp_path, monkeypatch):
    glacier, cfmid = _write_seed_tables(tmp_path)
    out = tmp_path / "out"

    _compare(monkeypatch, "--glacier", *map(str, glacier), "--cfmid", str(cfmid), "--out-dir", str(out))

    summary = (out / "summary.txt").read_text()
    assert "shared spectra=4" in summary  # spectra 0, 5 and 6 are missing for CFM-ID, the third seed and GLACIER
    assert "spectra scored: GLACIER=5 CFM-ID=6" in summary
    # Per-seed means over spectra 1-4 are 0.50, 0.55 and 0.75: mean 0.600, sd (n-1) 0.132; CFM-ID is 0.5.
    assert "entropy_sim: GLACIER 0.600 ± 0.132, CFM-ID 0.500, difference 0.100 ± 0.132" in summary
    assert all((out / "entropy_sim" / p).exists() for p in PLOTS)


def test_breakdowns_hold_the_groups_of_the_shared_spectra_with_mean_and_sd_over_seeds(tmp_path, monkeypatch):
    glacier, cfmid = _write_seed_tables(tmp_path)
    out = tmp_path / "out"

    _compare(monkeypatch, "--glacier", *map(str, glacier), "--cfmid", str(cfmid), "--out-dir", str(out))

    def table(name):
        return pd.read_csv(out / "breakdowns" / f"{name}.tsv", sep="\t").set_index(name)

    assert table("polarity").n_spectra.to_dict() == {"positive": 3, "negative": 1}
    assert table("adduct").n_spectra.to_dict() == {"[M+H]+": 2, "[M+Na]+": 1, "[M-H]-": 1}  # no [M+Cl]-, [M+K]+
    assert table("nce").n_spectra.to_dict() == {30.0: 2, 45.0: 1, 60.0: 1}
    assert table("sub_library").n_spectra.to_dict() == {"ENAMDISC": 2, "MCEBIO": 2}
    positive = table("polarity").loc["positive"]  # spectra 1-3: per-seed means 0.5, 0.5667, 0.7333
    assert positive.entropy_sim_glacier_mean == pytest.approx(0.6)
    assert positive.entropy_sim_glacier_sd == pytest.approx(0.1202, abs=1e-4)
    assert positive.entropy_sim_cfmid_mean == pytest.approx(0.5)
    assert positive.entropy_sim_difference_mean == pytest.approx(0.1)
    assert positive.entropy_sim_difference_sd == pytest.approx(0.1202, abs=1e-4)
    negative = table("polarity").loc["negative"]  # spectrum 4: 0.5, 0.5, 0.8
    assert (negative.entropy_sim_glacier_mean, negative.entropy_sim_glacier_sd) == pytest.approx((0.6, 0.1732), abs=1e-4)
    # NCE 30 holds spectra 2 and 4: per-seed entropy means 0.55, 0.6, 0.8, so modified cosine (half of it) 0.325.
    assert table("nce").loc[30.0, "modified_cosine_glacier_mean"] == pytest.approx(0.325)
