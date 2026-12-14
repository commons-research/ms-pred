#!/bin/bash
# MSnLib GLACIER: Pretraining then Contrastive fine-tuning for each seed, sequentially on the local GPU.
# Seeds are looped here, outside the CLI (ADR-0002). Run from the repository root once
# data/spec_datasets/msnlib/splits/mces10.tsv and magma_outputs/magma_tree_with_inten.hdf5 exist:
#   bash launcher_scripts/glacier_msnlib_seeds.sh
# Override the seeds with SEEDS="1 2", the results folder with RESULTS_ROOT, the data folder with
# MS_PRED_DATA_ROOT and the PubChem decoy map of fine-tuning with PUBCHEM_MAP. Extra flags valid for both
# stages are passed to both. A seed whose Pretraining checkpoint already exists is not retrained, so a
# rerun after an interruption resumes at that seed's fine-tuning (remove a partial Run directory first).
set -euo pipefail

SEEDS="${SEEDS:-1 2 3}"
RESULTS_ROOT="${RESULTS_ROOT:-results}"

finetune_only=()
if [ -n "${PUBCHEM_MAP:-}" ]; then
    finetune_only=(--pubchem-map-path "$PUBCHEM_MAP")
fi

mkdir -p logs
for seed in $SEEDS; do
    pretrained="$RESULTS_ROOT/glacier/msnlib/mces10_seed${seed}/best.ckpt"
    if [ ! -f "$pretrained" ]; then
        ms-pred glacier train --config configs/glacier/train_msnlib.yaml --seed "$seed" --results-root "$RESULTS_ROOT" "$@" \
            2>&1 | tee "logs/glacier_msnlib_train_seed${seed}.log"
    fi
    ms-pred glacier finetune --config configs/glacier/finetune_msnlib.yaml --seed "$seed" --results-root "$RESULTS_ROOT" \
        --checkpoint "$pretrained" "${finetune_only[@]}" "$@" \
        2>&1 | tee "logs/glacier_msnlib_finetune_seed${seed}.log"
done
