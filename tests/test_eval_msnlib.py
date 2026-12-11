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

EVAL_DIR = Path(__file__).parents[1] / "eval_msnlib"
EVALUATE = EVAL_DIR / "evaluate.py"
PLOTS = ["01_distribution.png", "02_vs_precursor_mz.png", "03_vs_collision_energy.png",
         "04_vs_instrument_library_quality.png", "05_vs_molecule_and_spectrum.png"]


def _preds_db(preds_path: Path):
    """An empty prediction DB at ``preds_path`` (parents created), open for writing."""
    preds_path.parent.mkdir(parents=True, exist_ok=True)
    return common.PredSpecDB(
        h5_path=preds_path, mode="w", has_probs=False, has_brokens=False, has_masses=True,
        has_masses_no_adduct=False, has_frag_form_vecs=False, has_frags=False, has_intens=True,
    )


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
    db = _preds_db(preds_path)
    for r in rows:
        if r["identifier"].endswith("0") or r["mol_id"] != "msnlib_a":
            mz = r["precursor_mz"]
            db.write(f"pred_{r['mol_id']}", common.MassSpec(
                collision_energy=round(r["ev"]), root_canonical_smiles="CCO", adduct="[M+H]+", remark="ikey X",
                masses=np.array([mz / 2, mz / 3, mz - 18]), intens=np.array([1.0, 0.3, 0.1]),
            ))
    db.close()


def _write_energy_level_subset(sub: Path, preds_path: Path):
    """One molecule's MSnLib spectra at fractional eV, predicted only at the Energy levels 10/20/40 eV."""
    rows = []
    for i, ev in enumerate([9.6, 14.4, 15.0, 28.8, 38.4]):
        rows.append(dict(
            identifier=f"MSnLibID{i}", mzs="100.0,150.0,300.0", intensities=f"{0.2 + i / 10:.1f},1.0,0.5",
            precursor_mz=300.0, theo_mz=300.0, source_instrument="Q Exactive", description="MCEBIO",
            quality_chimeric="PASSED", mol_id="msnlib_a", nce=30.0 + 10 * i, ev=ev, heavy_atoms=20,
            max_tanimoto_msg=0.1 * i,
        ))
    sub.mkdir(parents=True)
    pd.DataFrame(rows).to_parquet(sub / "spectra.parquet")
    db = _preds_db(preds_path)
    for level, mzs in [(10, [300.0, 150.0]), (20, [150.0, 100.0]), (40, [100.0, 80.0])]:
        db.write("pred_msnlib_a", common.MassSpec(
            collision_energy=level, root_canonical_smiles="CCO", adduct="[M+H]+", remark="ikey X",
            masses=np.array(mzs), intens=np.array([1.0, 0.4]),
        ))
    db.close()


def _evaluate(monkeypatch, *args) -> list:
    """Run the script as ``__main__``; return the figure titles it drew."""
    titles = []
    from matplotlib.figure import Figure
    suptitle = Figure.suptitle
    monkeypatch.setattr(Figure, "suptitle", lambda self, t, **kw: titles.append(t) or suptitle(self, t, **kw))
    monkeypatch.setattr(sys, "argv", [str(EVALUATE), *args])
    monkeypatch.syspath_prepend(str(EVAL_DIR))  # run as a script, evaluate.py imports its sibling shared.py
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


def _ce_figure_xlabels(monkeypatch) -> list:
    """Collect, per saved collision-energy figure, the x labels of its panels."""
    from matplotlib.figure import Figure
    savefig, labels = Figure.savefig, []

    def record(self, fname, *a, **kw):
        if Path(fname).name == "03_vs_collision_energy.png":
            labels.append([ax.get_xlabel() for ax in self.axes])
        return savefig(self, fname, *a, **kw)

    monkeypatch.setattr(Figure, "savefig", record)
    return labels


@pytest.mark.parametrize("model, panel_label", [
    ("cfmid", "matched Energy level (eV)"),  # CFM-ID predicts at its Energy levels
    ("glacier", "matched predicted collision energy (eV)"),  # any other model's predicted CEs aren't Energy levels
])
def test_nearest_ce_match_pairs_fractional_ev_spectra_with_the_closest_energy_level(
        tmp_path, monkeypatch, model, panel_label):
    sub, out = tmp_path / "subset", tmp_path / "cfmid"
    preds = tmp_path / "cfmid_preds" / "preds.hdf5"
    _write_energy_level_subset(sub, preds)
    ce_xlabels = _ce_figure_xlabels(monkeypatch)

    _evaluate(monkeypatch, "--subset-dir", str(sub), "--model", model, "--preds", str(preds),
              "--out-dir", str(out), "--ce-match", "nearest")

    sims = pd.read_csv(out / "similarities.tsv", sep="\t").set_index("ev")
    # 15.0 eV lies exactly between 10 and 20 eV: the tie goes to the lower Energy level.
    assert sims.matched_ev.to_dict() == {9.6: 10, 14.4: 10, 15.0: 10, 28.8: 20, 38.4: 40}
    # Matched to 10 eV, whose prediction shares both of 9.6 eV's peak m/z values: a positive score.
    assert sims.loc[9.6, "modified_cosine"] > 0 and sims.loc[28.8, "modified_cosine"] > 0
    assert len(ce_xlabels) == 2 and all(panel_label in fig for fig in ce_xlabels)


def test_exact_ce_match_is_the_default_and_leaves_ev_not_rounding_to_an_energy_level_unmatched(tmp_path, monkeypatch):
    sub, out = tmp_path / "subset", tmp_path / "cfmid"
    preds = tmp_path / "cfmid_preds" / "preds.hdf5"
    _write_energy_level_subset(sub, preds)
    ce_xlabels = _ce_figure_xlabels(monkeypatch)

    _evaluate(monkeypatch, "--subset-dir", str(sub), "--model", "cfmid", "--preds", str(preds),
              "--out-dir", str(out))

    sims = pd.read_csv(out / "similarities.tsv", sep="\t")
    assert sims.ev.tolist() == [9.6]  # rounds to 10 eV, the only labeled eV that rounds to an Energy level
    assert "matched_ev" not in sims.columns
    assert len(ce_xlabels) == 2 and not any("Energy level" in x for fig in ce_xlabels for x in fig)
