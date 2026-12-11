"""``eval_msnlib/evaluate.py``: scoring a model's predictions against MSnLib spectra."""
import runpy
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ms_pred import common

pytest.importorskip("matchms")
pytest.importorskip("seaborn")
pytest.importorskip("statsmodels")

EVALUATE = Path(__file__).parents[1] / "eval_msnlib" / "evaluate.py"
PLOTS = ["01_distribution.png", "02_vs_precursor_mz.png", "03_vs_collision_energy.png",
         "04_vs_instrument_library_quality.png", "05_vs_molecule_and_spectrum.png"]


def _write_subset(sub: Path, preds_path: Path):
    """Six MSnLib spectra of three molecules at 20 and 40 eV, each predicted at its eV."""
    rows, rng = [], np.random.default_rng(0)
    for i, mol in enumerate(["a", "b", "c"]):
        for j, (nce, ev) in enumerate([(30.0, 20.2), (60.0, 39.8)]):
            mz = 100.0 + 50 * i
            rows.append(dict(
                identifier=f"MSnLibID{i}{j}", mzs=f"{mz / 3:.4f},{mz / 2:.4f},{mz:.4f}",
                intensities="0.2,1.0,0.5", precursor_mz=mz, theo_mz=mz,
                source_instrument=["Orbitrap ID-X", "Q Exactive"][i % 2],
                description=["ENAMDISC", "MCEBIO"][j], quality_chimeric="PASSED",
                mol_id=f"msnlib_{mol}", nce=nce, ev=ev, heavy_atoms=10 + i + j,
                max_tanimoto_msg=float(rng.uniform()),
            ))
    sub.mkdir(parents=True)
    pd.DataFrame(rows).to_parquet(sub / "spectra.parquet")
    preds_path.parent.mkdir(parents=True, exist_ok=True)
    db = common.PredSpecDB(
        h5_path=preds_path, mode="w", has_probs=False, has_brokens=False, has_masses=True,
        has_masses_no_adduct=False, has_frag_form_vecs=False, has_frags=False, has_intens=True,
    )
    for r in rows:
        if r["identifier"].endswith("0") or r["mol_id"] != "msnlib_a":
            mz = r["precursor_mz"]
            db.write(f"pred_{r['mol_id']}", common.MassSpec(
                collision_energy=round(r["ev"]), root_canonical_smiles="CCO", adduct="[M+H]+", remark="ikey X",
                masses=np.array([mz / 2, mz / 3, mz - 18]), intens=np.array([1.0, 0.3, 0.1]),
            ))
    db.close()


def _evaluate(monkeypatch, *args) -> list:
    """Run the script as ``__main__``; return the figure titles it drew."""
    titles = []
    from matplotlib.figure import Figure
    suptitle = Figure.suptitle
    monkeypatch.setattr(Figure, "suptitle", lambda self, t, **kw: titles.append(t) or suptitle(self, t, **kw))
    monkeypatch.setattr(sys, "argv", [str(EVALUATE), *args])
    runpy.run_path(str(EVALUATE), run_name="__main__")
    return titles


def test_defaults_score_the_subsets_glacier_predictions_into_the_subset_dir(tmp_path, monkeypatch):
    sub = tmp_path / "subset"
    _write_subset(sub, sub / "preds" / "preds.hdf5")

    titles = _evaluate(monkeypatch, "--subset-dir", str(sub))

    sims = pd.read_csv(sub / "similarities.tsv", sep="\t")
    assert len(sims) == 5  # molecule a has no 40 eV prediction
    assert sims.entropy_sim.between(0, 1).all() and sims.modified_cosine.between(0, 1).all()
    assert (sub / "summary.txt").read_text().startswith("spectra=5 molecules=3")
    for m in ["entropy_sim", "modified_cosine"]:
        assert all((sub / "plots" / m / p).exists() for p in PLOTS)
    assert titles and all(t.startswith("GLACIER vs MSnLib") for t in titles)


def test_cfmid_predictions_are_scored_into_their_own_output_dir(tmp_path, monkeypatch):
    sub, out = tmp_path / "subset", tmp_path / "cfmid"
    preds = tmp_path / "cfmid_preds" / "preds.hdf5"
    _write_subset(sub, preds)

    titles = _evaluate(monkeypatch, "--subset-dir", str(sub), "--model", "cfmid",
                       "--preds", str(preds), "--out-dir", str(out))

    assert len(pd.read_csv(out / "similarities.tsv", sep="\t")) == 5
    assert (out / "summary.txt").exists()
    assert all((out / "plots" / "modified_cosine" / p).exists() for p in PLOTS)
    assert sorted(p.name for p in sub.iterdir()) == ["spectra.parquet"]
    assert titles and all(t.startswith("CFM-ID vs MSnLib") for t in titles)
