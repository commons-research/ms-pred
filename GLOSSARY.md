# Glossary

**GLACIER**: Single-stage MS/MS simulator that predicts multi-breakpoint fragments and their intensities in one pass.

**Pretraining**: First GLACIER training stage; learns fragments and intensities from MAGMA fragmentation trees.

**Contrastive fine-tuning**: Second GLACIER training stage; starts from a pretrained model and trains it to score the true structure above decoys. Avoid: "contr".

**Decoy**: Candidate molecule that is not the true structure for a given spectrum.

**Run**: One training invocation with one fully resolved config, producing one checkpoint.

**CFM-ID**: Third-party fragmentation-based MS/MS predictor (CFM-ID 4.0) used as a baseline. It is run, never trained, here. It always predicts three spectra per molecule and adduct, one at each fixed Energy level, whatever collision energies the input lists.

**Energy level**: One of CFM-ID's three fixed collision energies (low, medium, high: 10, 20 and 40 eV).

**Labeled collision energy**: A collision energy recorded for a true spectrum in the labels file, kept at the source's precision, in the **Collision energy unit** of the dataset. MassSpecGym's values are taken as eV as published: MassSpecGym already converted the energies it identified as normalized, and assumed eV where unclear, so some may still be normalized energies left unconverted. MSnLib's are **NCE** as recorded. Avoid: "true CE", "label CE".

**Collision energy unit**: Whether a dataset's labeled collision energies, and so the inputs of a model trained on it, are absolute eV or **NCE**. A model only accepts collision energies in the unit it was trained on.

**Normalized collision energy (NCE)**: A collision energy scaled to the precursor m/z, as set on Orbitrap HCD instruments. Converted to eV by the convention eV = NCE × m/z / 500 for a singly charged precursor; the convention is not the voltage the instrument applies. Avoid: "%CE".

**CE matching**: Pairing each labeled collision energy of a spectrum with one predicted spectrum of the same molecule for scoring. Each true spectrum is scored at most once; one prediction may serve several labeled collision energies.

**MSnLib**: Open multistage MS/MS library (Brungs et al.) acquired on Orbitrap HCD instruments. Its recorded collision energies are normalized collision energies, even where its files label them "eV".

**Spectrum type**: MSnLib's label for how a spectrum was built from scans (its `spectype`). Only single-scan, single-energy spectra (`SINGLE_BEST_SCAN`, or `SINGLE_SCAN` in sub-libraries without it) are used to train or test; merged and pseudo-MS2 types are not. Avoid: "spectra kind".

**MCES split**: Assignment of molecules to train, validation and test **Folds** such that any two molecules in different folds have MCES distance ≥ 10, following MassSpecGym's procedure. Avoid: "scaffold split", "random split".

**Fold**: One of the train, validation and test parts of an **MCES split**; all spectra of a molecule, across adducts and polarities, belong to one fold.
