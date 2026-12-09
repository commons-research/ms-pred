"""GLACIER config dataclasses: the only source of GLACIER training defaults (ADR-0002).

Defaults are the settings of the NIST20 Pretraining used for the published GLACIER results.
"""
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal


def _help(text: str, **metadata):
    return {"help": text, **metadata}


@dataclass(frozen=True)
class GlacierModelConfig:
    """Architecture and featurization. Fixed by the checkpoint after Pretraining."""

    hidden_size: int = field(default=256, metadata=_help("Hidden size of the encoders and decoders."))
    graphormer_layers: int = field(default=5, metadata=_help("Graphormer molecule-encoder layers."))
    graphormer_dropout: float = field(default=0.1, metadata=_help("Graphormer dropout."))
    frag_encoder_layers: int = field(default=0, metadata=_help("Fragment encoder layers."))
    frag_decoder_layers: int = field(default=4, metadata=_help("Fragment decoder layers."))
    frag_dropout: float = field(default=0.1, metadata=_help("Fragment encoder/decoder dropout."))
    inten_encoder_layers: int = field(default=3, metadata=_help("Intensity encoder layers."))
    inten_decoder_layers: int = field(default=4, metadata=_help("Intensity decoder layers."))
    inten_dropout: float = field(default=0.1, metadata=_help("Intensity encoder/decoder dropout."))
    pe_embed_k: int = field(default=14, metadata=_help("Random-walk positional-encoding size."))
    multi_hop_max_dist: int = field(default=10, metadata=_help("Graphormer multi-hop maximum distance."))
    num_edge_dis: int = field(default=10, metadata=_help("Number of Graphormer edge-distance embeddings."))
    max_broken_bonds: int = field(default=6, metadata=_help("Maximum broken bonds per fragment."))
    max_breakpoints: int = field(default=200, metadata=_help("Maximum breakpoints (fragments) per molecule."))
    num_bins: int = field(default=15000, metadata=_help("Number of m/z bins in the binned spectrum."))
    embed_adduct: bool = field(default=True, metadata=_help("Embed the adduct type."))
    embed_collision: bool = field(default=True, metadata=_help("Embed the collision energy."))
    embed_elem_group: bool = field(default=True, metadata=_help("Embed element groups in atom features."))
    embed_instrument: bool = field(default=True, metadata=_help("Embed the instrument type."))
    add_hs: bool = field(default=True, metadata=_help("Add hydrogens to fragment formulae."))
    encode_forms: bool = field(default=True, metadata=_help("Encode fragment formulae."))
    enable_aux_loss: bool = field(default=True, metadata=_help("Add the auxiliary fragment loss."))
    enable_decoder_norm: bool = field(default=False, metadata=_help("Normalize decoder outputs."))
    sk_tau: float = field(default=0.05, metadata=_help("Sinkhorn temperature."))
    linsat_tau: float = field(default=15.0, metadata=_help("LinSAT temperature."))


@dataclass(frozen=True)
class GlacierTrainConfig:
    """Pretraining: data, optimizer, schedule, loss weights and trainer settings."""

    supported_adducts: tuple[str, ...] = field(metadata=_help(
        "Adduct the checkpoint is declared to support; repeat for several. Saved in the checkpoint."))
    supported_instruments: tuple[str, ...] = field(metadata=_help(
        "Instrument type the checkpoint is declared to support; repeat for several. Saved in the checkpoint."))

    dataset: str = field(default="nist20", metadata=_help("Dataset directory under --data-root."))
    split: str = field(default="split_1", metadata=_help("Split file in <dataset>/splits, without .tsv."))
    labels: str = field(default="labels.tsv", metadata=_help("Labels file in the dataset directory."))
    magma_folder: str = field(default="magma_outputs", metadata=_help(
        "Folder in the dataset directory holding magma_tree_with_inten.hdf5."))
    data_root: Path = field(default=Path("data/spec_datasets"), metadata=_help(
        "Directory holding the datasets.", envvar="MS_PRED_DATA_ROOT"))
    results_root: Path = field(default=Path("results"), metadata=_help(
        "Runs are written to <results-root>/glacier/<dataset>/<split>_seed<seed>/."))

    learning_rate: float = field(default=0.0004, metadata=_help("Peak learning rate."))
    lr_decay_rate: float = field(default=0.9, metadata=_help("Learning-rate decay factor."))
    weight_decay: float = field(default=0.0, metadata=_help("Weight decay."))
    warmup: int = field(default=2000, metadata=_help("Learning-rate warmup steps."))
    magma_warmup_steps: int = field(default=2500, metadata=_help("Steps before the MAGMA fragment target decays."))
    magma_decay_rate: float = field(default=0.9, metadata=_help("MAGMA fragment-target decay factor."))
    magma_decay_steps: int = field(default=2500, metadata=_help("Steps per MAGMA fragment-target decay."))
    inten_weight: float = field(default=1.0, metadata=_help("Intensity loss weight."))
    frag_weight: float = field(default=0.1, metadata=_help("Fragment loss weight."))
    inten_loss_fn: Literal["cosine", "entropy"] = field(default="cosine", metadata=_help("Intensity loss."))

    seed: int = field(default=1, metadata=_help("Random seed; also part of the Run directory name."))
    batch_size: int = field(default=16, metadata=_help("Batch size per device."))
    num_workers: int = field(default=32, metadata=_help("DataLoader worker processes."))
    min_epochs: int = field(default=20, metadata=_help("Minimum epochs before early stopping."))
    max_epochs: int = field(default=200, metadata=_help("Maximum epochs."))
    accumulate_grad_batches: int = field(default=1, metadata=_help("Batches per optimizer step."))
    accelerator: Literal["auto", "cpu", "gpu"] = field(default="auto", metadata=_help(
        "Device type; auto uses GPUs when available."))
    devices: int | Literal["auto"] = field(default="auto", metadata=_help(
        "Number of devices, or auto (every GPU, or one CPU process)."))

    def __post_init__(self):
        from ms_pred.common.adduct_validation import declared_training_metadata

        declared_training_metadata(list(self.supported_adducts), list(self.supported_instruments))

    @property
    def run_dir(self) -> Path:
        return self.results_root / "glacier" / self.dataset / f"{self.split}_seed{self.seed}"
