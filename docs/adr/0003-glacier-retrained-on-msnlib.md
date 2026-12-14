# 3. Retrain GLACIER on MSnLib alone, with an MCES split and NCE input

## Status

Accepted

## Context

The published GLACIER checkpoints are trained on MassSpecGym, positive `[M+H]+`-dominated data with collision energies in eV of mixed provenance. MSnLib is larger per molecule, uniform (one Orbitrap ID-X), covers both polarities and several adducts, but ships no split, mixes several spectrum types, and records normalized collision energies. 14,502 of its 46,907 molecules are also in MassSpecGym, which took four MSnLib sub-libraries.

## Decision

- Train a new GLACIER (Pretraining, then Contrastive fine-tuning, same recipe as the MassSpecGym configs) from scratch on MSnLib only. It replaces the MassSpecGym checkpoint if good; it is not benchmarked against it.
- One joint model for positive and negative spectra, adduct as input. Adducts outside GLACIER's adduct vocabulary (`[M-H2O]+`, `[M]-`) are dropped rather than extending the vocabulary, so existing checkpoints keep loading (ADR-0001). `[M+FA]-` is `[M+CHO2]-`.
- Only single-scan, single-energy spectrum types: `SINGLE_BEST_SCAN`, and `SINGLE_SCAN` in the sub-libraries without it (`MCEDIV_50k_sub`, `TMHTSNP`). Only `quality_chimeric == PASSED`.
- Collision energies are NCE, not converted to eV. The collision energy unit is part of the resolved run config, and prediction refuses inputs in another unit.
- MCES split following MassSpecGym: pairwise MCES (myopic MCES, threshold 10) over all kept molecules, single-linkage clustering at 10, clusters assigned to train/validation/test with `StratifiedGroupKFold`, then rebalanced to about 80/10/10 by molecules. The test fold becomes the MSnLib benchmark; `eval_msnlib/subset_500` is kept frozen only to reproduce the earlier GLACIER vs CFM-ID result.
- CFM-ID 4.0 stays the baseline on the test fold. Its energy levels (10/20/40) are matched to MSnLib NCE numerically, without conversion, as the CFM-ID 4.0 authors did for Orbitrap HCD spectra on CASMI 2016 (Wang et al., NAR 2022).

## Considered Options

- **Fine-tune the MassSpecGym checkpoint, or train on MSnLib + MassSpecGym**: rejected; the test fold would also have to be MCES ≥ 10 from MassSpecGym's training molecules, shrinking it and tying it to MassSpecGym's folds.
- **Merged spectrum types** (`ALL_ENERGIES`, `SAME_ENERGY`): rejected; merging across energies drops the collision energy input, and `SAME_ENERGY` covers only part of the data and would double-count spectra. `ALL_MSN_TO_PSEUDO_MS2` contains MS³+ fragments and is not an MS2 spectrum.
- **NCE converted to eV** (eV = NCE × m/z / 500): rejected; the conversion is a convention, not the applied voltage, and MSnLib is a single-instrument library.

## Consequences

- The new model's collision energy inputs are NCE; feeding it eV from MassSpecGym or NIST is refused, not silently wrong.
- MassSpecGym-trained and MSnLib-trained GLACIER results are not comparable on the MSnLib test fold, since the former may have seen test molecules.
