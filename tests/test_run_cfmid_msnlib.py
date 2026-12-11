"""``eval_msnlib/run_cfmid.sh``: a failed CFM-ID prediction must not be mistaken for a finished one on the next launch."""
import os
import subprocess
from pathlib import Path

import pytest

RUN_CFMID = Path(__file__).parents[1] / "eval_msnlib" / "run_cfmid.sh"

# Stands in for `uv`: logs each call; `ms-pred cfmid predict` writes the file named by --out-name into
# --save-dir (as the real command does, even when it then fails) and exits with $FAKE_PREDICT_EXIT.
FAKE_UV = """#!/usr/bin/env bash
echo "$*" >> "$FAKE_UV_LOG"
if [[ "$*" == *"cfmid predict"* ]]; then
    while [[ $# -gt 0 ]]; do
        case "$1" in --save-dir) save_dir="$2";; --out-name) out_name="$2";; esac
        shift
    done
    echo predictions > "$save_dir/$out_name"
    exit "${FAKE_PREDICT_EXIT:-0}"
fi
"""


@pytest.fixture
def launch(tmp_path):
    """Run the launcher on a temp subset with the fake uv; returns (run, subset dir, calls so far)."""
    bin_dir, subset, log = tmp_path / "bin", tmp_path / "subset", tmp_path / "uv_calls.log"
    bin_dir.mkdir()
    (bin_dir / "uv").write_text(FAKE_UV)
    (bin_dir / "uv").chmod(0o755)
    subset.mkdir()

    def run(predict_exit=0):
        env = {**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}", "SUBSET_DIR": str(subset),
               "FAKE_UV_LOG": str(log), "FAKE_PREDICT_EXIT": str(predict_exit)}
        return subprocess.run(["bash", str(RUN_CFMID)], env=env, capture_output=True, text=True)

    def predict_calls():
        return sum("cfmid predict" in line for line in log.read_text().splitlines()) if log.exists() else 0

    return run, subset, predict_calls


def test_a_failed_prediction_is_redone_on_the_next_launch(launch):
    run, subset, predict_calls = launch

    failed = run(predict_exit=1)

    assert failed.returncode != 0
    assert not (subset / "cfmid" / "preds.hdf5").exists()  # what the next launch would skip on
    assert predict_calls() == 1

    resumed = run()

    assert resumed.returncode == 0
    assert (subset / "cfmid" / "preds.hdf5").read_text() == "predictions\n"
    assert predict_calls() == 2


def test_a_finished_prediction_is_not_redone(launch):
    run, subset, predict_calls = launch
    run()

    again = run()

    assert again.returncode == 0
    assert predict_calls() == 1
