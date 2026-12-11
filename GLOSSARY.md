# Glossary

**GLACIER**: Single-stage MS/MS simulator that predicts multi-breakpoint fragments and their intensities in one pass.

**Pretraining**: First GLACIER training stage; learns fragments and intensities from MAGMA fragmentation trees.

**Contrastive fine-tuning**: Second GLACIER training stage; starts from a pretrained model and trains it to score the true structure above decoys. Avoid: "contr".

**Decoy**: Candidate molecule that is not the true structure for a given spectrum.

**Run**: One training invocation with one fully resolved config, producing one checkpoint.

**CFM-ID**: Third-party fragmentation-based MS/MS predictor (CFM-ID 4.0) used as a baseline. It is run, never trained, here. It always predicts three spectra per molecule and adduct, one at each fixed Energy level, whatever collision energies the input lists.

**Energy level**: One of CFM-ID's three fixed collision energies (low, medium, high: 10, 20 and 40 eV).

**Labeled collision energy**: A collision energy recorded for a true spectrum in the labels file, in absolute eV, kept at the source's precision, or at full precision when converted from a normalized collision energy. MassSpecGym's values are taken as eV as published: MassSpecGym already converted the energies it identified as normalized, and assumed eV where unclear, so some may still be normalized energies left unconverted. MSnLib's normalized collision energies are converted to eV by the NCE conversion convention (see Normalized collision energy). Avoid: "true CE", "label CE".

**Normalized collision energy (NCE)**: A collision energy scaled to the precursor m/z, as set on Orbitrap HCD instruments. Converted to eV by the convention eV = NCE × m/z / 500 for a singly charged precursor; the convention is not the voltage the instrument applies. Never used as a labeled collision energy. Avoid: "%CE".

**CE matching**: Pairing each labeled collision energy of a spectrum with one predicted spectrum of the same molecule for scoring. Each true spectrum is scored at most once; one prediction may serve several labeled collision energies.

**MSnLib**: Open multistage MS/MS library (Brungs et al.) acquired on Orbitrap HCD instruments. Its recorded collision energies are normalized collision energies, even where its files label them "eV".
