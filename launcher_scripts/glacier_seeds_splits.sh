#!/bin/bash
# Example sweep: one Slurm job per seed and split, each training one GLACIER Run into
# results/glacier/nist20/<split>_seed<N>/. Edit the lists, then run from the repository root:
#   bash launcher_scripts/glacier_seeds_splits.sh
set -euo pipefail

mkdir -p logs
for seed in 1 2 3; do
    for split in split_1 scaffold_1; do
        sbatch -J "glacier_${split}_${seed}" launcher_scripts/ms_pred_slurm.sh \
            glacier train --config configs/glacier/train_nist20.yaml --split "$split" --seed "$seed"
    done
done
