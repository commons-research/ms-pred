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


# --- MSnLib dataset mode: a fold of a dataset built by data_scripts/create_msnlib_dataset.py ---------------

# (identifier, adduct, polarity, sub-library, NCE, fold)
DATASET_SPECTRA = [
    ("MSnLibID0000001", "[M+H]+", "positive", "ENAMDISC", 30.0, "test"),
    ("MSnLibID0000002", "[M+H]+", "positive", "ENAMDISC", 60.0, "test"),
    ("MSnLibID0000003", "[M-H]-", "negative", "MCEBIO", 30.0, "test"),
    ("MSnLibID0000004", "[M+Na]+", "positive", "MCEBIO", 45.0, "test"),
    ("MSnLibID0000005", "[M+H]+", "positive", "TMHTSNP", 20.0, "train"),
    ("MSnLibID0000006", "[M-H]-", "negative", "ENAMDISC", 15.0, "val"),
]
MOLECULES = [0, 0, 1, 2, 3, 4]  # the first two spectra are of one molecule; a molecule stays in one fold
FORMULA = "C10H12O2"


def _true_peaks(index):
    """m/z and intensities of the MSnLib spectrum number ``index``; no two spectra share a peak."""
    return [40.0 + index, 70.0 + index, 100.0 + index], [0.2, 1.0, 0.5]


def _write_dataset(root: Path, ms2_table: Path):
    """Dataset directory (labels as the builder writes them, a split) and the MS2 table holding the peaks."""
    labels, split, table = [], [], []
    for i, (spec, adduct, polarity, library, nce, fold) in enumerate(DATASET_SPECTRA):
        labels.append({
            "dataset": "MSnLib", "spec": spec, "ionization": adduct, "formula": FORMULA, "smiles": "CCO",
            "inchikey": f"MOLECULE{MOLECULES[i]}", "instrument": "Orbitrap", "collision_energies": str([str(nce)]),
            "precursor": 300.0 + 10 * i, "polarity": polarity, "sub_library": library,
        })
        split.append({"spec": spec, "Fold_0": fold})
        mzs, intens = _true_peaks(i)
        table.append({"identifier": spec, "mzs": ",".join(map(str, mzs)), "intensities": ",".join(map(str, intens)),
                      "adduct": adduct, "collision_energy": str(nce)})
    (root / "splits").mkdir(parents=True)
    pd.DataFrame(labels).to_csv(root / "labels.tsv", sep="\t", index=False)
    pd.DataFrame(split).to_csv(root / "splits" / "mces10.tsv", sep="\t", index=False)
    ms2_table.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(table).to_parquet(ms2_table)


def _write_preds(path: Path, predictions: dict):
    """Prediction DB with, per ``pred_<spec>``, one spectrum at each collision energy of ``{spec: {ce: peaks_of}}``.

    ``peaks_of`` is the index of the MSnLib spectrum whose peaks the prediction repeats, or None for peaks
    that match no MSnLib spectrum.
    """
    db = _preds_db(path)
    for spec, by_ce in predictions.items():
        adduct = next(a for s, a, *_ in DATASET_SPECTRA if s == spec)
        for ce, peaks_of in by_ce.items():
            mzs, intens = _true_peaks(peaks_of) if peaks_of is not None else ([50.5, 80.5, 110.5], [0.2, 1.0, 0.5])
            db.write(f"pred_{spec}", common.MassSpec(
                collision_energy=ce, root_canonical_smiles="CCO", adduct=adduct, remark="ikey X",
                masses=np.array(mzs), intens=np.array(intens)))
    db.close()


def _glacier_preds(path: Path):
    """Each spectrum predicted at its own NCE (repeating its true peaks); the first also at 45 (matching nothing)."""
    predictions = {spec: {nce: i} for i, (spec, _, _, _, nce, _) in enumerate(DATASET_SPECTRA)}
    predictions["MSnLibID0000001"][45.0] = None
    _write_preds(path, predictions)


def _evaluate_dataset(monkeypatch, tmp_path, *args, preds=None, out=None):
    dataset, table = tmp_path / "data" / "msnlib", tmp_path / "ms2.parquet"
    if not dataset.exists():
        _write_dataset(dataset, table)
    preds = preds or tmp_path / "preds" / "preds.hdf5"
    out = out or tmp_path / "out"
    titles = _evaluate(monkeypatch, "--dataset-dir", str(dataset), "--ms2-table", str(table),
                       "--preds", str(preds), "--out-dir", str(out), *args)
    return out, titles


def test_only_spectra_of_the_requested_fold_are_scored_against_their_own_peaks(tmp_path, monkeypatch):
    _glacier_preds(tmp_path / "preds" / "preds.hdf5")

    out, titles = _evaluate_dataset(monkeypatch, tmp_path)

    sims = pd.read_csv(out / "similarities.tsv", sep="\t").set_index("identifier")
    assert sorted(sims.index) == ["MSnLibID0000001", "MSnLibID0000002", "MSnLibID0000003", "MSnLibID0000004"]  # test fold
    # Each prediction repeats the peaks of the MSnLib spectrum it is scored against (read by identifier from the
    # MS2 table), so a perfect score shows the peaks came from the right row.
    assert sims.entropy_sim.round(3).tolist() == [1.0] * 4
    assert (out / "summary.txt").read_text().startswith("spectra=4 molecules=3")
    dataset_plots = [p if not p.startswith("04") else "04_vs_polarity_adduct_sub_library.png" for p in PLOTS]
    for m in ["entropy_sim", "modified_cosine"]:
        assert all((out / "plots" / m / p).exists() for p in dataset_plots)
    assert titles and all(t.startswith("GLACIER vs MSnLib") for t in titles)


def test_the_fold_option_selects_another_fold(tmp_path, monkeypatch):
    _glacier_preds(tmp_path / "preds" / "preds.hdf5")

    out, _ = _evaluate_dataset(monkeypatch, tmp_path, "--fold", "val")

    assert pd.read_csv(out / "similarities.tsv", sep="\t").identifier.tolist() == ["MSnLibID0000006"]


def test_glacier_predictions_are_matched_by_exact_nce(tmp_path, monkeypatch):
    # Spectrum 2 (NCE 60) was predicted at 30 and 45 only, so exact matching leaves it unscored; spectrum 1
    # (NCE 30) is scored at its own NCE, not at its other prediction at 45 that matches no spectrum.
    predictions = {spec: {nce: i} for i, (spec, _, _, _, nce, _) in enumerate(DATASET_SPECTRA)}
    predictions["MSnLibID0000001"][45.0] = None
    predictions["MSnLibID0000002"] = {30.0: 1, 45.0: 1}
    _write_preds(tmp_path / "preds" / "preds.hdf5", predictions)

    out, _ = _evaluate_dataset(monkeypatch, tmp_path, "--ce-match", "exact")

    sims = pd.read_csv(out / "similarities.tsv", sep="\t").set_index("identifier")
    assert sorted(sims.index) == ["MSnLibID0000001", "MSnLibID0000003", "MSnLibID0000004"]
    assert sims.loc["MSnLibID0000001", "entropy_sim"].round(3) == 1.0  # the 30 prediction, not the 45 decoy
    assert "matched_ce" not in sims.columns


def test_cfmid_predictions_are_matched_to_the_energy_level_nearest_the_nce(tmp_path, monkeypatch):
    # CFM-ID predicts each spectrum at 10, 20 and 40. Per spectrum, only the nearest level to its NCE repeats
    # its true peaks, so a perfect score shows which level was matched.
    levels = {
        "MSnLibID0000001": 20.0,  # NCE 30 is 10 from 20 and 10 from 40: the tie goes to the lower level
        "MSnLibID0000002": 40.0,  # NCE 60
        "MSnLibID0000003": 20.0,  # NCE 30
        "MSnLibID0000004": 40.0,  # NCE 45
    }
    predictions = {}
    for i, (spec, *_) in enumerate(DATASET_SPECTRA):
        predictions[spec] = {level: (i if levels.get(spec) == level else None) for level in (10.0, 20.0, 40.0)}
    _write_preds(tmp_path / "preds" / "preds.hdf5", predictions)

    out, titles = _evaluate_dataset(monkeypatch, tmp_path, "--model", "cfmid", "--ce-match", "nearest")

    sims = pd.read_csv(out / "similarities.tsv", sep="\t").set_index("identifier")
    assert sims.matched_ce.to_dict() == {
        "MSnLibID0000001": 20.0, "MSnLibID0000002": 40.0, "MSnLibID0000003": 20.0, "MSnLibID0000004": 40.0}
    assert sims.entropy_sim.round(3).tolist() == [1.0] * 4
    assert all(t.startswith("CFM-ID vs MSnLib") for t in titles)


def test_breakdown_tables_hold_exactly_the_groups_of_the_fold(tmp_path, monkeypatch):
    # MSnLibID0000004 ([M+Na]+, MCEBIO, NCE 45) has no prediction; train and val spectra are not in the fold.
    predictions = {spec: {nce: i} for i, (spec, _, _, _, nce, _) in enumerate(DATASET_SPECTRA)}
    del predictions["MSnLibID0000004"]
    _write_preds(tmp_path / "preds" / "preds.hdf5", predictions)

    out, _ = _evaluate_dataset(monkeypatch, tmp_path, "--ce-match", "exact")

    def table(name):
        return pd.read_csv(out / "breakdowns" / f"{name}.tsv", sep="\t").set_index(name)

    assert table("polarity").n_scored.to_dict() == {"positive": 2, "negative": 1}
    assert table("adduct").n_scored.to_dict() == {"[M+H]+": 2, "[M-H]-": 1, "[M+Na]+": 0}
    assert table("nce").n_scored.to_dict() == {30.0: 2, 45.0: 0, 60.0: 1}
    assert table("sub_library").n_scored.to_dict() == {"ENAMDISC": 2, "MCEBIO": 1}
    by_adduct = table("adduct")
    assert by_adduct.n_fold_spectra.to_dict() == {"[M+H]+": 2, "[M-H]-": 1, "[M+Na]+": 1}
    assert by_adduct.loc["[M+Na]+", "entropy_sim_mean"] != by_adduct.loc["[M+Na]+", "entropy_sim_mean"]  # NaN
    assert by_adduct.loc["[M+H]+", "entropy_sim_mean"].round(3) == 1.0


def test_dataset_mode_needs_the_predictions_file(tmp_path, monkeypatch):
    dataset = tmp_path / "data" / "msnlib"
    _write_dataset(dataset, tmp_path / "ms2.parquet")
    monkeypatch.setattr(sys, "argv", [str(EVALUATE), "--dataset-dir", str(dataset)])
    monkeypatch.syspath_prepend(str(EVAL_DIR))

    with pytest.raises(SystemExit) as error:
        runpy.run_path(str(EVALUATE), run_name="__main__")

    assert error.value.code == 2
