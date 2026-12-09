#!/usr/bin/env bash
# Install smoke test for the cpu and gpu extras.
#
# For each extra, runs `uv sync` into a fresh virtual environment and checks that it
# provides torch 2.15 for the expected backend (CUDA visible for gpu), NumPy 2, an importable
# GLACIER, no dgl, and a working `ms-pred glacier --help`. It then runs the GLACIER command-line
# tests, including the end-to-end test (train -> finetune -> predict -> retrieve), and the parity
# test against the MassSpecGym checkpoint, on CPU and, for gpu, also on the GPU.
# Also checks that uv refuses to combine either extra with legacy-dgl.
#
# Needs the MassSpecGym GLACIER checkpoint at weights/best.ckpt or $GLACIER_MASSSPECGYM_CHECKPOINT.
#
# Usage: scripts/check_install.sh [cpu|gpu]...   (default: cpu gpu)
set -euo pipefail

cd "$(dirname "$0")/.."

extras=("$@")
[[ ${#extras[@]} -gt 0 ]] || extras=(cpu gpu)

checkpoint=${GLACIER_MASSSPECGYM_CHECKPOINT:-weights/best.ckpt}
if [[ ! -f "$checkpoint" ]]; then
    echo "MassSpecGym GLACIER checkpoint not found at $checkpoint; the parity test needs it (see README)." >&2
    exit 2
fi

workdir=$(mktemp -d)
trap 'rm -rf "$workdir"' EXIT

for extra in "${extras[@]}"; do
    case "$extra" in
        cpu) expected_torch=2.15.0+cpu ;;
        gpu) expected_torch=2.15.0+cu132 ;;
        *) echo "unknown extra: $extra" >&2; exit 2 ;;
    esac

    echo "== $extra: uv sync --extra $extra into a fresh environment"
    env_dir="$workdir/$extra"
    UV_PROJECT_ENVIRONMENT="$env_dir" uv sync --extra "$extra" --extra test

    "$env_dir/bin/python" - "$expected_torch" <<'PY'
import sys

import numpy
import torch

import ms_pred.glacier.model  # noqa: F401  GLACIER must import without dgl

expected_torch = sys.argv[1]
assert torch.__version__ == expected_torch, f"torch {torch.__version__}, expected {expected_torch}"
assert numpy.__version__.split(".")[0] == "2", f"NumPy {numpy.__version__}, expected 2.x"
if "+cu" in expected_torch:
    assert torch.cuda.is_available(), "CUDA not available; the gpu checks need an NVIDIA GPU"
try:
    import dgl  # noqa: F401
except ModuleNotFoundError:
    pass
else:
    raise AssertionError("import dgl succeeded")
print(f"ok: torch {torch.__version__}, NumPy {numpy.__version__}, no dgl")
PY

    echo "== $extra: ms-pred glacier --help"
    "$env_dir/bin/ms-pred" glacier --help >/dev/null
    echo "ok"

    echo "== $extra: GLACIER command-line and parity tests"
    "$env_dir/bin/python" -m pytest -p no:cacheprovider tests/test_cli.py tests/test_glacier_train.py \
        tests/test_glacier_finetune.py tests/test_glacier_pipeline.py tests/test_glacier_references.py

    echo "== $extra: uv must refuse --extra $extra --extra legacy-dgl"
    refusal=$(UV_PROJECT_ENVIRONMENT="$env_dir" uv sync --dry-run --extra "$extra" --extra legacy-dgl 2>&1 || true)
    if ! grep -q "are incompatible with the declared conflicts" <<<"$refusal"; then
        printf 'uv did not refuse --extra %s --extra legacy-dgl as a declared conflict:\n%s\n' "$extra" "$refusal" >&2
        exit 1
    fi
    echo "ok: refused"
done

echo "== all install checks passed: ${extras[*]}"
