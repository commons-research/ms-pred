# Changelog

## 1.1.0 (unreleased)

- Rename the distribution from `ms-gen` back to `ms_pred`.
- Read the package version from `ms_pred.__version__`.
- Add `ms_pred.model_registry` with the current model versions.
- Add `python -m ms_pred --version`.
- Require Python 3.12 or newer. The `cpu` and `gpu` extras install torch 2.15 (CPU and CUDA 13.2 builds) with NumPy 2 and without dgl. Models that still need dgl (ICEBERG, SCARF, MARASON, dgl-based baselines) install through the new `legacy-dgl` extra (torch 2.2.1, NumPy 1.x, Python 3.12), which cannot be combined with `cpu` or `gpu`. The `cu118` and `cu124` extras are removed.

Changes between v1.0.0 and this release, such as `ms_pred.dag_pred` becoming `ms_pred.iceberg`, were not recorded.
