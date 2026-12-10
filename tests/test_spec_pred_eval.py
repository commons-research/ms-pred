"""``analysis/spec_pred_eval.py``: scoring binned predictions against labeled spectra."""
import importlib
import json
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


def _write_dataset(root: Path, labels: dict, true_specs):
    """``labels`` maps spec to its labeled collision energies; ``true_specs`` lists (spec, CE) on disk."""
    dataset = root / "data" / "spec_datasets" / "tiny"
    (dataset / "subformulae").mkdir(parents=True)
    rows = "".join(
        f"{spec}\t[M+H]+\t{[str(ce) for ce in ces]}\n" for spec, ces in labels.items()
    )
    (dataset / "labels.tsv").write_text("spec\tionization\tcollision_energies\n" + rows)
    subform = common.HDF5Dataset(dataset / "subformulae" / "subform.hdf5", mode="w")
    # Each true spectrum: a single peak at m/z 50, bin 500 of 15000 bins up to m/z 1500.
    for spec, ce in true_specs:
        subform.write_str(
            f"{spec}_collision {ce}.json",
            json.dumps({"output_tbl": {"mono_mass": [50.0], "ms2_inten": [1.0]}}),
        )
    subform.close()


def _write_preds(path: Path, preds):
    """``preds`` lists (spec, predicted CE); every prediction is the single peak of the true spectra."""
    db = common.PredSpecDB(
        path, mode="w", has_probs=False, has_brokens=False, has_masses=False,
        has_masses_no_adduct=False, has_frag_form_vecs=False, has_frags=False, has_intens=True,
    )
    binned = np.zeros(15000, dtype=np.float32)
    binned[500] = 1.0
    for spec, ce in preds:
        db.write(
            spec, common.MassSpec(collision_energy=ce, root_canonical_smiles="CCO", intens=binned),
        )
    db.close()


def _evaluate(spec_pred_eval, root: Path, labels: dict, true_specs, preds, **options) -> dict:
    _write_dataset(root, labels, true_specs)
    _write_preds(root / "preds.hdf5", preds)
    outfile = root / "pred_eval.yaml"
    spec_pred_eval.main(Namespace(**{
        "dataset": "tiny", "formula_dir_name": "subform.hdf5",
        "binned_pred_file": str(root / "preds.hdf5"), "outfile": str(outfile),
        "min_inten": 1e-5, "max_peaks": 20, "ce_match": "exact", **options,
    }))
    return yaml.safe_load(outfile.read_text())


@pytest.fixture
def in_tmp(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    return tmp_path


def test_exact_scores_each_labeled_collision_energy_against_the_prediction_at_it(
    spec_pred_eval, in_tmp
):
    result = _evaluate(
        spec_pred_eval, in_tmp,
        labels={"mol": [20, 40]},
        true_specs=[("mol", 20), ("mol", 40)],
        preds=[("mol", 20), ("mol", 40)],
    )

    assert result["ce_match"] == "exact"
    assert result["num_unmatched"] == 0
    assert result["num_unscored"] == 0
    rows = sorted(result["individuals"], key=lambda row: row["name"])
    assert [(row["name"], row["energy_level"], row["collision_bin"]) for row in rows] == [
        ("mol_collision 20", 20.0, "10 - 20"),
        ("mol_collision 40", 40.0, "30 - 40"),
    ]
    # Each prediction is its true spectrum itself.
    assert result["avg_cos_sim"] == pytest.approx(1.0)
    assert result["avg_coverage"] == pytest.approx(1.0)


def test_exact_is_the_default_mode(spec_pred_eval, in_tmp):
    _write_dataset(in_tmp, {"mol": [20]}, [("mol", 20)])
    _write_preds(in_tmp / "preds.hdf5", [("mol", 20)])
    outfile = in_tmp / "pred_eval.yaml"
    spec_pred_eval.main(spec_pred_eval.get_args([
        "--dataset", "tiny", "--formula-dir-name", "subform.hdf5",
        "--binned-pred-file", str(in_tmp / "preds.hdf5"), "--outfile", str(outfile),
    ]))

    result = yaml.safe_load(outfile.read_text())
    assert result["ce_match"] == "exact"
    assert [row["name"] for row in result["individuals"]] == ["mol_collision 20"]


def test_a_prediction_with_no_labeled_collision_energy_at_it_is_unmatched(spec_pred_eval, in_tmp):
    result = _evaluate(
        spec_pred_eval, in_tmp,
        labels={"mol": [20]},
        true_specs=[("mol", 20)],
        preds=[("mol", 20), ("mol", 40)],
    )

    assert result["num_unmatched"] == 1
    assert result["num_unscored"] == 0
    assert [row["name"] for row in result["individuals"]] == ["mol_collision 20"]


def test_a_labeled_collision_energy_with_no_prediction_at_it_is_unscored(spec_pred_eval, in_tmp):
    result = _evaluate(
        spec_pred_eval, in_tmp,
        labels={"mol": [20, 30]},
        true_specs=[("mol", 20), ("mol", 30)],
        preds=[("mol", 20)],
    )

    assert result["num_unscored"] == 1
    assert result["num_unmatched"] == 0
    assert [row["name"] for row in result["individuals"]] == ["mol_collision 20"]


def test_a_labeled_collision_energy_without_a_true_spectrum_is_unscored(spec_pred_eval, in_tmp):
    result = _evaluate(
        spec_pred_eval, in_tmp,
        labels={"mol": [20, 40]},
        true_specs=[("mol", 20)],
        preds=[("mol", 20), ("mol", 40)],
    )

    assert result["num_unscored"] == 1
    # The prediction at 40 eV served no scored pair.
    assert result["num_unmatched"] == 1
    assert [row["name"] for row in result["individuals"]] == ["mol_collision 20"]


def test_spectra_without_predictions_are_not_unscored(spec_pred_eval, in_tmp):
    result = _evaluate(
        spec_pred_eval, in_tmp,
        labels={"mol": [20], "unpredicted": [20, 40]},
        true_specs=[("mol", 20), ("unpredicted", 20), ("unpredicted", 40)],
        preds=[("mol", 20)],
    )

    assert result["num_unscored"] == 0
    assert [row["name"] for row in result["individuals"]] == ["mol_collision 20"]


def test_evaluation_with_no_scored_pair_still_reports_the_counts(spec_pred_eval, in_tmp):
    result = _evaluate(
        spec_pred_eval, in_tmp,
        labels={"mol": [20]},
        true_specs=[],
        preds=[("mol", 20)],
    )

    assert result["num_unmatched"] == 1
    assert result["num_unscored"] == 1
    assert result["individuals"] == []


def test_nearest_breaks_ties_toward_the_lower_predicted_collision_energy(spec_pred_eval, in_tmp):
    result = _evaluate(
        spec_pred_eval, in_tmp,
        labels={"mol": [15, 30]},
        true_specs=[("mol", 15), ("mol", 30)],
        preds=[("mol", 10), ("mol", 20), ("mol", 40)],
        ce_match="nearest",
    )

    assert result["ce_match"] == "nearest"
    rows = sorted(result["individuals"], key=lambda row: row["name"])
    assert [(row["name"], row["energy_level"], row["collision_bin"]) for row in rows] == [
        ("mol_collision 15", 10.0, "10 - 20"),
        ("mol_collision 30", 20.0, "20 - 30"),
    ]
    assert result["num_unmatched"] == 1
    assert result["num_unscored"] == 0


def test_nearest_reuses_one_prediction_for_several_labeled_collision_energies(
    spec_pred_eval, in_tmp
):
    result = _evaluate(
        spec_pred_eval, in_tmp,
        labels={"mol": [18, 22]},
        true_specs=[("mol", 18), ("mol", 22)],
        preds=[("mol", 20), ("mol", 60), ("mol", 80)],
        ce_match="nearest",
    )

    rows = sorted(result["individuals"], key=lambda row: row["name"])
    assert [(row["name"], row["energy_level"]) for row in rows] == [
        ("mol_collision 18", 20.0),
        ("mol_collision 22", 20.0),
    ]
    assert result["num_unmatched"] == 2
    assert result["num_unscored"] == 0


def test_nearest_leaves_a_nan_labeled_collision_energy_unscored(spec_pred_eval, in_tmp):
    result = _evaluate(
        spec_pred_eval, in_tmp,
        labels={"mol": [20, float("nan")]},
        true_specs=[("mol", 20)],
        preds=[("mol", 20)],
        ce_match="nearest",
    )

    assert result["num_unscored"] == 1
    assert [row["name"] for row in result["individuals"]] == ["mol_collision 20"]


def _evaluate_rank(spec_pred_eval, root: Path, labeled_ces) -> dict:
    """Rank-match predictions at CFM-ID's Energy levels against ``labeled_ces``, all on disk."""
    return _evaluate(
        spec_pred_eval, root,
        labels={"mol": labeled_ces},
        true_specs=[("mol", ce) for ce in dict.fromkeys(labeled_ces) if not np.isnan(ce)],
        preds=[("mol", 10), ("mol", 20), ("mol", 40)],
        ce_match="rank",
    )


def _rows(result) -> list:
    return sorted((row["name"], row["energy_level"]) for row in result["individuals"])


def test_rank_scores_one_labeled_collision_energy_against_the_lowest_prediction(
    spec_pred_eval, in_tmp
):
    result = _evaluate_rank(spec_pred_eval, in_tmp, [35])

    assert result["ce_match"] == "rank"
    assert _rows(result) == [("mol_collision 35", 10.0)]
    assert result["num_unmatched"] == 2
    assert result["num_unscored"] == 0


def test_rank_leaves_the_highest_prediction_unused_for_two_labeled_collision_energies(
    spec_pred_eval, in_tmp
):
    result = _evaluate_rank(spec_pred_eval, in_tmp, [35, 15])

    assert _rows(result) == [("mol_collision 15", 10.0), ("mol_collision 35", 20.0)]
    assert result["num_unmatched"] == 1
    assert result["num_unscored"] == 0


def test_rank_pairs_three_labeled_collision_energies_with_the_three_predictions_in_order(
    spec_pred_eval, in_tmp
):
    result = _evaluate_rank(spec_pred_eval, in_tmp, [50, 5, 30])

    assert _rows(result) == [
        ("mol_collision 30", 20.0),
        ("mol_collision 5", 10.0),
        ("mol_collision 50", 40.0),
    ]
    assert result["num_unmatched"] == 0
    assert result["num_unscored"] == 0


def test_rank_takes_the_upper_median_of_four_labeled_collision_energies(spec_pred_eval, in_tmp):
    result = _evaluate_rank(spec_pred_eval, in_tmp, [15, 25, 35, 45])

    assert _rows(result) == [
        ("mol_collision 15", 10.0),
        ("mol_collision 35", 20.0),
        ("mol_collision 45", 40.0),
    ]
    assert result["num_unmatched"] == 0
    assert result["num_unscored"] == 1


def test_rank_leaves_a_nan_labeled_collision_energy_unscored(spec_pred_eval, in_tmp):
    result = _evaluate_rank(spec_pred_eval, in_tmp, [float("nan"), 35])

    assert _rows(result) == [("mol_collision 35", 10.0)]
    assert result["num_unmatched"] == 2
    assert result["num_unscored"] == 1


def test_rank_picks_the_median_before_merging_repeated_labeled_collision_energies(
    spec_pred_eval, in_tmp
):
    result = _evaluate_rank(spec_pred_eval, in_tmp, [10, 10, 10, 20, 30])

    assert _rows(result) == [("mol_collision 10", 10.0), ("mol_collision 30", 20.0)]
    assert result["num_unmatched"] == 1
    assert result["num_unscored"] == 1
