#!/bin/bash
#SBATCH -n 1
#SBATCH -t 1-00:00:00
#SBATCH -J ms-pred
#SBATCH --output=logs/ms_pred_%j.log
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G

# Runs one `ms-pred` call; the arguments after the script name are passed to it unchanged:
#   sbatch launcher_scripts/ms_pred_slurm.sh glacier train --config configs/glacier/train_nist20.yaml --seed 1
# Adjust the #SBATCH lines (partition, GPU type and count) for your cluster; flags given to sbatch
# override them. Submit from the repository root after `mkdir -p logs` (Slurm does not create the
# --output directory). Expects the project environment in .venv (`uv sync --extra gpu`); set
# MS_PRED_VENV to use another one. See launcher_scripts/glacier_seeds_splits.sh for a sweep.

set -euo pipefail

source "${MS_PRED_VENV:-.venv}/bin/activate"
export HDF5_USE_FILE_LOCKING=FALSE

srun ms-pred "$@"
