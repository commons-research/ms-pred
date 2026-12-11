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
