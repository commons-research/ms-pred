# 1. Remove dgl, starting with GLACIER

## Status

Accepted

## Context

dgl wheels for current torch were only published on data.dgl.ai, which is unreachable. The last PyPI wheel (dgl 2.1.0) pins torch ≤ 2.2 and NumPy 1.x, so the CUDA installs ship without dgl and GLACIER cannot run on GPU at all.

GLACIER itself encodes molecules with Graphormer; its only real dgl use is building a graph to compute the random-walk positional encoding. Its other dgl imports are incidental (an unused `dgl.nn` import, a reused helper from ICEBERG's dataset module, an unguarded import in `nn_utils`).

## Decision

Port models off dgl one at a time, GLACIER first. Nothing in GLACIER's import chain may import dgl. The random-walk positional encoding is reimplemented in plain torch, and a test compares it against reference values captured once from dgl 2.1, so published GLACIER checkpoints keep producing the same predictions.

Models not yet ported keep dgl behind a lazy import, installable only through a separate `legacy-dgl` extra that keeps the old torch pins and cannot be combined with the main installs.

## Consequences

- The main install tracks current torch, NumPy and Python.
- Until ported, ICEBERG, SCARF, MARASON and the dgl-based baselines run only under the `legacy-dgl` extra.
- Each later port follows the same rule: existing checkpoints must still load and match within float tolerance.
- "Within float tolerance" holds per value for deterministic outputs such as the positional encoding. Predicted spectra are compared by cosine similarity (≥ 0.99) instead: on a different torch build, ~1e-7 kernel noise swaps which of two near-tied atoms the fragment selection picks, so per-peak intensities move even though nothing regressed (`tests/references/glacier/README.md`).
