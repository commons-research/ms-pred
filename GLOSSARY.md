# Glossary

**GLACIER**: Single-stage MS/MS simulator that predicts multi-breakpoint fragments and their intensities in one pass.

**Pretraining**: First GLACIER training stage; learns fragments and intensities from MAGMA fragmentation trees.

**Contrastive fine-tuning**: Second GLACIER training stage; starts from a pretrained model and trains it to score the true structure above decoys. Avoid: "contr".

**Decoy**: Candidate molecule that is not the true structure for a given spectrum.

**Run**: One training invocation with one fully resolved config, producing one checkpoint.
