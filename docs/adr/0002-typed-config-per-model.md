# 2. One typed config per model; one Run per CLI call

## Status

Accepted

## Context

Training settings lived in three places that disagreed: argparse defaults, YAML files expanded by `launcher_scripts/run_from_config.py` into grid searches, and the hyperparameters saved in checkpoints. Some boolean flags could not be turned off, and contrastive fine-tuning silently ignored its configured learning rate because the model was replaced by the checkpoint after being built from CLI arguments.

## Decision

- Each model has one dataclass config holding the real defaults. It is the only source of defaults.
- Click options are generated from the dataclass (one flag per field, `--x/--no-x` for booleans); `--config file.yaml` supplies values that differ from the defaults.
- Each CLI call trains exactly one Run and writes the fully resolved config next to its checkpoint.
- Contrastive fine-tuning takes architecture and featurization settings only from the pretrained checkpoint; only optimizer and contrastive settings are configurable.
- There is no grid-search launcher. Seeds and splits are looped in shell; a Slurm template wraps a single CLI call.

## Consequences

- Hyperparameter sweeps need an external loop or tool.
- `--help` is long, but every option is typed and validated.
- Old YAML launcher configs are removed per model as it migrates.
