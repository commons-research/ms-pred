# GLACIER reference outputs (dgl 2.1 stack)

These references were captured before dgl was removed (ADR 0001) and **cannot be regenerated once dgl is gone**. Do not recapture them on a later stack. If a later change breaks the tests, the change has to be fixed; the references stay as they are.

`tests/test_glacier_references.py` uses them.

| File | Contents |
| --- | --- |
| `rwpe.npz` | `smiles` plus `pe_000`… random-walk positional encodings (`[num_heavy_atoms, 14]`, float32), one per SMILES. |
| `molecules.tsv` | 20 prediction inputs: name, canonical SMILES, adduct, instrument, collision energy. |
| `spectra.tsv` | Predicted peaks per molecule: `name`, `mz`, `intensity`. |
| `capture.py` | The script that wrote the three files above. |

## Random-walk positional encoding

Values come straight from the dgl-based `ms_pred.nn_utils.random_walk_pe` with `k=14` (the checkpoint's `pe_embed_k`), called on a `dgl.graph` built the way `TreeProcessor.get_pe_for_tensor` builds it: hydrogens removed, edges from `GetAdjacencyMatrix(mol, useBO=True)`, and bond orders as `e_ind` edge weights (single 1, double 2, triple 3, aromatic 1.5).

The molecules cover:

- `C`: a single isolated atom (one node, no edges), which gives a row of zeros
- `CC(=O)[O-].[Na+]`: an isolated Na atom next to a connected fragment
- `C=CC#N`, `c1ccccc1`: single, double, triple and aromatic bond weights
- `CC`, caffeine, aspirin: further reference molecules

The test reads the last 14 columns of `TreeProcessor(pe_embed_k=14).create_graphormer_input(mol)["x"]` and compares them with `atol=1e-6`.

## Spectra

- **Checkpoint**: MassSpecGym GLACIER checkpoint, [Dropbox link in the top-level README](../../../README.md#glacier). The local file used was `weights/best.ckpt`:
  - SHA-256 `59c8d1d7f8838fda53282bed99af3988d070f1c9928a4d78d8a96b4d7265dd2a`
  - saved with Lightning 1.6.5, epoch 23, global step 74352
  - its `training_metadata` records source checkpoint SHA-256 `5a47cecca707d3abd5a49c7dbac99d100aa2a586d5d4f848f1e8e35140d7db11`, adducts `[M+H]+`, instruments Orbitrap/QTOF
- **Prediction**: `GlacierModel.load_from_checkpoint(ckpt, map_location="cpu").predict_mol(smiles, ce, "[M+H]+", "cpu", instrument=...)`, one molecule per call, with `torch.set_num_threads(1)`. SMILES are canonicalized with RDKit (hydrogens removed) before prediction. The canonical strings are stored, and the test passes them in unchanged.
- **Stored form**: output rows with the same m/z rounded to 4 decimals are summed. Only merged peaks with intensity ≥ 1e-3 are stored (3217 peaks), written with `%.17g`.
- **Comparison**: the test predicts all 20 molecules with `ms-pred glacier predict` (single-threaded, every peak kept with a large `--sparse-k`) and reads them back from the PredSpecDB. That file stores m/z as float32, so predicted peaks within 2e-4 of a stored m/z count as that peak; the rest are rounded to 4 decimals. It merges the prediction the same way and drops merged peaks below the 1e-3 floor. Over the union of m/z values it requires a cosine similarity of at least 0.99 between predicted and stored intensities.
- **Molecules**: see `molecules.tsv`. There are 20 drugs and metabolites covering N, O, S, P, F, Cl and Br, aromatic and triple bonds, and stereocenters, at CE 15–60, on Orbitrap and QTOF.

### Sensitivity to float noise

A float difference of about 1e-7 changes which fragments GLACIER selects. The CPU thread count alone causes that much noise. On the same stack, predicting with more than one thread moved merged intensities by up to 1.4 (citric acid, default 64 threads). With 64 threads, 10 of the 20 molecules differed by more than 1e-3; with 2 threads, 2 did. That is why both capture and test run single-threaded.

A different torch build produces the same flips. On torch 2.15 the inputs to the first Graphormer layer are bit-identical to the capture stack, but attention and GEMM kernels already differ by 3e-7. Atoms that are mirror images (e.g. paracetamol's two ortho carbons) should score equally; instead their breakpoint scores differ by about 3e-6, so topk picks a different one. 11 of the 20 molecules then differ by more than 1e-5 per peak (up to 0.54 for citric acid), but all keep a cosine similarity of at least 0.997 to the references. The test therefore checks cosine similarity rather than per-peak intensities. When it fails, first check whether the failure is a fragment-selection flip near a tie or a real regression.

## Environment

| | |
| --- | --- |
| Python | 3.11.14 (uv-managed CPython) |
| OS | Linux 7.0.0-44-generic x86_64, glibc 2.39 |
| CPU | AMD Ryzen Threadripper PRO 7975WX (torch CPU capability AVX512, MKL, oneDNN 3.3.2) |
| torch | 2.2.1+cpu |
| dgl | 2.1.0 |
| torch_scatter | 2.1.2+pt22cpu |
| pytorch_lightning | 2.6.6 |
| numpy | 1.26.4 |
| rdkit | 2025.03.6 |

Installed through what was then the `cpu` extra of `pyproject.toml`; the `legacy-dgl` extra now carries the same torch, dgl and NumPy pins (on Python 3.12, since `requires-python` is `>=3.12`). Capture commands, run from the repository root:

```sh
python tests/references/glacier/capture.py rwpe
python tests/references/glacier/capture.py spectra --checkpoint weights/best.ckpt
```

The parity test looks for the checkpoint at `weights/best.ckpt` (override with `GLACIER_MASSSPECGYM_CHECKPOINT`), is marked `slow`, and is skipped when the file is missing.
