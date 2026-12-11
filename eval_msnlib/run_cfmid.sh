#!/usr/bin/env bash
# Evaluate CFM-ID on an MSnLib subset and compare it with GLACIER, unattended.
#
# Steps (stops at the first failure):
#   1. ms-pred cfmid predict on <SUBSET_DIR>/labels.tsv into <SUBSET_DIR>/cfmid/
#      (written to preds.partial.hdf5 and renamed to preds.hdf5 once it succeeds; skipped when
#      <SUBSET_DIR>/cfmid/preds.hdf5 exists, delete it to predict afresh)
#   2. eval_msnlib/evaluate.py --model cfmid --ce-match nearest into <SUBSET_DIR>/cfmid/
#   3. eval_msnlib/compare.py: figures and summary in <SUBSET_DIR>/comparison/
# All output goes to the terminal and to <SUBSET_DIR>/cfmid/run_<timestamp>.log.
#
# Environment variables (no options):
#   SUBSET_DIR   subset directory; default eval_msnlib/subset_500 (relative paths: from the repo root)
#   NUM_WORKERS  parallel CFM-ID processes; default $(nproc)
#
# CFM-ID can take hours. This script starts no terminal session; run it in one, e.g.
#   tmux new -s cfmid 'eval_msnlib/run_cfmid.sh; read'     (or screen / zellij likewise)
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

SUBSET_DIR="${SUBSET_DIR:-eval_msnlib/subset_500}"
NUM_WORKERS="${NUM_WORKERS:-$(nproc)}"
CFMID_DIR="$SUBSET_DIR/cfmid"
PREDS="$CFMID_DIR/preds.hdf5"
PARTIAL="$CFMID_DIR/preds.partial.hdf5"  # predict can leave its file behind when it fails

mkdir -p "$CFMID_DIR"
LOG="$CFMID_DIR/run_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$LOG") 2>&1

STEP="setup"
trap 'code=$?; echo "[$(date +%T)] FAILED in step: $STEP (exit $code); log: $LOG" >&2' ERR
step() { STEP="$1"; echo "[$(date +%T)] == $STEP"; }

EVAL_ENV=(uv run --extra cpu --with matchms==1.0.0 --with matplotlib --with seaborn --with statsmodels)

step "ms-pred cfmid predict"
if [[ -e "$PREDS" ]]; then
    echo "Skipping: $PREDS exists (delete it to predict afresh)."
else
    uv run --extra cpu ms-pred cfmid predict --labels "$SUBSET_DIR/labels.tsv" --save-dir "$CFMID_DIR" \
        --num-workers "$NUM_WORKERS" --out-name "$(basename "$PARTIAL")" --overwrite
    mv "$PARTIAL" "$PREDS"
fi

step "evaluate CFM-ID (nearest CE matching)"
"${EVAL_ENV[@]}" python eval_msnlib/evaluate.py \
    --subset-dir "$SUBSET_DIR" --model cfmid --preds "$PREDS" --out-dir "$CFMID_DIR" --ce-match nearest

step "compare with GLACIER"
"${EVAL_ENV[@]}" python eval_msnlib/compare.py --subset-dir "$SUBSET_DIR"

step "done"
echo "[$(date +%T)] Finished. Failed molecules: $CFMID_DIR/failed.tsv; comparison: $SUBSET_DIR/comparison/"
