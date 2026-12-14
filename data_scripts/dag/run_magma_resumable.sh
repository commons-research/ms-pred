#!/usr/bin/env bash
# MAGMA trees with intensities for one dataset, resumable per stage and, in stage 1, per shard:
#   1. src/ms_pred/magma/run_magma.py   -> magma_outputs/magma_tree_shard<N>.hdf5 (finished shards are kept)
#   2. 01_assign_subformulae.py         -> subformulae/no_subform.hdf5
#   3. add_dag_intens.py --magma-output -> magma_outputs/magma_tree_with_inten.hdf5
# A stage whose output exists is skipped; stages 2 and 3 write a .partial file renamed when complete.
# Run from the repository root, e.g. for MSnLib (all spectra of labels.tsv):
#   workers=4 bash data_scripts/dag/run_magma_resumable.sh msnlib 2>&1 | tee -a data/spec_datasets/msnlib/magma_outputs/magma.log
set -euo pipefail

dataset=${1:-${dataset:-msnlib}}
data_root=${data_root:-data/spec_datasets}
max_peaks=${max_peaks:-50}
ppm_diff=${ppm_diff:-20}
workers=${workers:-4}
shard_size=${shard_size:-20000}

data_dir="$data_root/$dataset"
magma_dir="$data_dir/magma_outputs"
subform_file="$data_dir/subformulae/no_subform.hdf5"
with_inten="$magma_dir/magma_tree_with_inten.hdf5"
mkdir -p "$magma_dir" "$data_dir/subformulae"

if [ -f "$with_inten" ]; then
  echo "$(date -Is) $with_inten exists, nothing to do"
  exit 0
fi

echo "$(date -Is) stage 1: MAGMA, $workers workers, shards of $shard_size spectra"
python3 src/ms_pred/magma/run_magma.py \
  --spectra-dir "$data_dir/spec_files.hdf5" \
  --output-dir "$magma_dir" \
  --spec-labels "$data_dir/labels.tsv" \
  --max-peaks "$max_peaks" --ppm-diff "$ppm_diff" \
  --workers "$workers" --shard-size "$shard_size"

if [ -f "$subform_file" ]; then
  echo "$(date -Is) stage 2: $subform_file exists, skipping"
else
  echo "$(date -Is) stage 2: subformulae"
  python3 data_scripts/forms/01_assign_subformulae.py \
    --data-dir "$data_dir" --labels-file "$data_dir/labels.tsv" --use-all \
    --output-dir-name no_subform.hdf5.partial --num-workers "$workers"
  mv "$subform_file.partial" "$subform_file"
fi

echo "$(date -Is) stage 3: intensities"
python3 data_scripts/dag/add_dag_intens.py \
  --pred-dag-path "$magma_dir/magma_tree.hdf5" --true-dag-path "$subform_file" \
  --out-dag-path "$with_inten.partial" --num-workers "$workers" --magma-output
mv "$with_inten.partial" "$with_inten"
echo "$(date -Is) done"
