# Glossary

**GLACIER**: Single-stage MS/MS simulator that predicts multi-breakpoint fragments and their intensities in one pass.

**Pretraining**: First GLACIER training stage; learns fragments and intensities from MAGMA fragmentation trees.

**Contrastive fine-tuning**: Second GLACIER training stage; starts from a pretrained model and trains it to score the true structure above decoys. Avoid: "contr".

**Decoy**: Candidate molecule that is not the true structure for a given spectrum.

**Run**: One training invocation with one fully resolved config, producing one checkpoint.

**CFM-ID**: Third-party fragmentation-based MS/MS predictor (CFM-ID 4.0) used as a baseline. It is run, never trained, here. It always predicts three spectra per molecule and adduct, one at each fixed Energy level, whatever collision energies the input lists.

**Energy level**: One of CFM-ID's three fixed collision energies (low, medium, high: 10, 20 and 40 eV).

**Labeled collision energy**: A collision energy recorded for a true spectrum in the labels file. Avoid: "true CE", "label CE".

**CE matching**: Pairing each labeled collision energy of a spectrum with one predicted spectrum of the same molecule for scoring. Each true spectrum is scored at most once; one prediction may serve several labeled collision energies.
