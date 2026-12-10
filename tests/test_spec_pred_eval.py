"""``analysis/spec_pred_eval.py``: scoring binned predictions against labeled spectra."""
import importlib
import json
import logging
from argparse import Namespace
from pathlib import Path

import numpy as np
import pytest
import yaml

from ms_pred import common

ANALYSIS = Path(__file__).parents[1] / "analysis"


@pytest.fixture
def spec_pred_eval(monkeypatch):
    # Importable by name, so its functions pickle by reference for the worker pool.
    monkeypatch.syspath_prepend(str(ANALYSIS))
    return importlib.import_module("spec_pred_eval")


def _write_dataset(root: Path):
    dataset = root / "data" / "spec_datasets" / "tiny"
    (dataset / "subformulae").mkdir(parents=True)
    (dataset / "labels.tsv").write_text(
        "spec\tionization\nmatched\t[M+H]+\nunlabeled\t[M+H]+\n"
    )
    subform = common.HDF5Dataset(dataset / "subformulae" / "subform.hdf5", mode="w")
    # One true spectrum: a single peak at m/z 50, bin 500 of 15000 bins up to m/z 1500.
    subform.write_str(
        "matched_collision 20.json",
        json.dumps({"output_tbl": {"mono_mass": [50.0], "ms2_inten": [1.0]}}),
    )
    subform.close()


def _write_preds(path: Path, specs):
    db = common.PredSpecDB(
        path, mode="w", has_probs=False, has_brokens=False, has_masses=False,
        has_masses_no_adduct=False, has_frag_form_vecs=False, has_frags=False, has_intens=True,
    )
    binned = np.zeros(15000, dtype=np.float32)
    binned[500] = 1.0
    for spec in specs:
        db.write(
            f"{spec}_collision 20",
            common.MassSpec(collision_energy=20, root_canonical_smiles="CCO", intens=binned),
        )
    db.close()


def _evaluate(spec_pred_eval, root: Path, specs) -> dict:
    _write_dataset(root)
    _write_preds(root / "preds.hdf5", specs)
    outfile = root / "pred_eval.yaml"
    spec_pred_eval.main(Namespace(
        dataset="tiny", formula_dir_name="subform.hdf5",
        binned_pred_file=str(root / "preds.hdf5"), outfile=str(outfile),
        min_inten=1e-5, max_peaks=20,
    ))
    return yaml.safe_load(outfile.read_text())


def test_predictions_without_a_true_spectrum_are_counted_and_logged(
    spec_pred_eval, tmp_path, monkeypatch, caplog
):
    monkeypatch.chdir(tmp_path)
    with caplog.at_level(logging.WARNING):
        result = _evaluate(spec_pred_eval, tmp_path, ("matched", "unlabeled"))

    assert result["num_unmatched"] == 1
    assert "1 of 2 predictions have no true spectrum" in caplog.text
    # The matched prediction is the true spectrum itself.
    assert [entry["name"] for entry in result["individuals"]] == ["matched_collision 20"]
    assert result["avg_cos_sim"] == pytest.approx(1.0)
    assert result["avg_coverage"] == pytest.approx(1.0)


def test_evaluation_with_no_matched_prediction_still_reports_the_count(
    spec_pred_eval, tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    result = _evaluate(spec_pred_eval, tmp_path, ("unlabeled",))

    assert result["num_unmatched"] == 1
    assert result["individuals"] == []
