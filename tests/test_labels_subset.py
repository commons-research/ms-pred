"""Restricting a labels table to one fold of a dataset split."""
import pandas as pd
import pytest

from ms_pred.labels_subset import select_subset

LABELS = pd.DataFrame({"spec": ["a", "b", "c", "d"], "smiles": ["C", "CC", "CCC", "CCCC"]})


@pytest.fixture
def data_root(tmp_path):
    splits = tmp_path / "toy" / "splits"
    splits.mkdir(parents=True)
    (splits / "split_1.tsv").write_text("spec\tFold_0\na\ttrain\nb\ttest\nc\ttrain\nd\tval\n")
    return tmp_path


@pytest.mark.parametrize("subset,specs", [("train_only", ["a", "c"]), ("test_only", ["b"])])
def test_select_subset_keeps_the_rows_in_the_fold(data_root, subset, specs):
    selected = select_subset(LABELS, subset, "toy", "split_1", data_root=data_root)
    assert selected["spec"].tolist() == specs


def test_select_subset_none_keeps_every_row(data_root):
    assert select_subset(LABELS, "none", None, None, data_root=data_root)["spec"].tolist() == ["a", "b", "c", "d"]
