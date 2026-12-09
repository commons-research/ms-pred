# Changelog

## 1.1.0 (unreleased)

- Rename the distribution from `ms-gen` back to `ms_pred`.
- Read the package version from `ms_pred.__version__`.
- Add `ms_pred.model_registry` with the current model versions.
- Add the `ms-pred` command (also `python -m ms_pred`). `ms-pred version` prints the package and model versions.
- Add `ms-pred glacier predict`, which replaces `src/ms_pred/glacier/predict_smis_joint.py`. Renamed options: `--dataset-labels` → `--labels` (required), `--dataset-name` → `--dataset`, `--split-name split.tsv` → `--split split`, `--subset-datasets` → `--subset`, `--no-dedup` → `--dedup/--no-dedup`, `--no-write` → `--write/--no-write`. `--checkpoint` is required. The unused `--seed`, `--sparse-out` and `--binned-out` options and the `debug_special` subset are removed. Logs are written to `glacier_predict.log`.
- Rename GLACIER's `JointModel` to `GlacierModel`, now in `ms_pred.glacier.model` (was `ms_pred.glacier.joint_model`). Existing checkpoints load with `GlacierModel.load_from_checkpoint`.
- Add `ms-pred glacier train`, which replaces `src/ms_pred/glacier/train_joint.py` and the `configs/glacier/joint_train_*.yaml` launcher configs (now `configs/glacier/train_nist20.yaml` and `train_msg.yaml`, holding only the values that differ from the defaults). Each call trains one Run into `results/glacier/<dataset>/<split>_seed<N>/` with `config.yaml`, `best.ckpt` and TensorBoard logs, and refuses an existing Run directory unless `--overwrite` is given. Defaults are now the NIST20 Pretraining settings (e.g. hidden size 256, lr 0.0004, positional-encoding size 14). `--config` YAML values sit between the defaults and command-line flags; unknown keys and wrong types are errors. Boolean settings have `--x/--no-x` forms. Renamed options: `--dataset-name` → `--dataset`, `--split-name split_1.tsv` → `--split split_1`, `--dataset-labels` → `--labels`, `--gpu` → `--accelerator` and `--devices`; `--data-root` (or `MS_PRED_DATA_ROOT`) and `--results-root` replace `--save-dir`. `--debug` and `--debug-overfit` are replaced by Lightning's `--fast-dev-run` and `--overfit-batches`; `--test-checkpoint` and the unused `--ppm-tol` are removed. New option: `--accumulate-grad-batches`. `--seed` also names the Run directory.
- Require Python 3.12 or newer. The `cpu` and `gpu` extras install torch 2.15 (CPU and CUDA 13.2 builds) with NumPy 2 and without dgl. Models that still need dgl (ICEBERG, SCARF, MARASON, dgl-based baselines) install through the new `legacy-dgl` extra (torch 2.2.1, NumPy 1.x, Python 3.12), which cannot be combined with `cpu` or `gpu`. The `cu118` and `cu124` extras are removed.

Changes between v1.0.0 and this release, such as `ms_pred.dag_pred` becoming `ms_pred.iceberg`, were not recorded.
