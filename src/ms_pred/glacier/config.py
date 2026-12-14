"""GLACIER config dataclasses: the only source of GLACIER training defaults (ADR-0002).

Defaults are the NIST20 settings used for the published GLACIER results: Pretraining in
``GlacierModelConfig``/``GlacierTrainConfig``, Contrastive fine-tuning in ``GlacierFinetuneConfig``.
"""
from dataclasses import dataclass, field
from pathlib import Path
from typing import ClassVar, Literal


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
    linsat_tau: float = field(default=15.0, metadata=_help("LinSAT temperature."))


@dataclass(frozen=True, kw_only=True)
class _GlacierRunSettings:
    """Data and trainer settings shared by Pretraining and Contrastive fine-tuning."""

    dataset: str = field(default="nist20", metadata=_help("Dataset directory under --data-root."))
    split: str = field(default="split_1", metadata=_help("Split file in <dataset>/splits, without .tsv."))
    labels: str = field(default="labels.tsv", metadata=_help("Labels file in the dataset directory."))
    magma_folder: str = field(default="magma_outputs", metadata=_help(
        "Folder in the dataset directory holding magma_tree_with_inten.hdf5."))
    data_root: Path = field(default=Path("data/spec_datasets"), metadata=_help(
        "Directory holding the datasets.", envvar="MS_PRED_DATA_ROOT"))
    results_root: Path = field(default=Path("results"), metadata=_help(
        "Runs are written to <results-root>/<glacier or glacier_finetune>/<dataset>/<split>_seed<seed>/."))

    seed: int = field(default=1, metadata=_help("Random seed; also part of the Run directory name."))
    batch_size: int = field(default=16, metadata=_help("Batch size per device."))
    num_workers: int = field(default=32, metadata=_help("DataLoader worker processes."))
    min_epochs: int = field(default=20, metadata=_help("Minimum epochs before early stopping."))
    max_epochs: int = field(default=200, metadata=_help("Maximum epochs."))
    accelerator: Literal["auto", "cpu", "gpu"] = field(default="auto", metadata=_help(
        "Device type; auto uses GPUs when available."))
    devices: int | Literal["auto"] = field(default="auto", metadata=_help(
        "Number of devices, or auto (every GPU, or one CPU process)."))

    _run_folder: ClassVar[str]

    @property
    def run_dir(self) -> Path:
        return self.results_root / self._run_folder / self.dataset / f"{self.split}_seed{self.seed}"


@dataclass(frozen=True, kw_only=True)
class GlacierTrainConfig(_GlacierRunSettings):
    """Pretraining: data, optimizer, schedule, loss weights and trainer settings."""

    _run_folder = "glacier"

    supported_adducts: tuple[str, ...] = field(metadata=_help(
        "Adduct the checkpoint is declared to support; repeat for several. Saved in the checkpoint."))
    supported_instruments: tuple[str, ...] = field(metadata=_help(
        "Instrument type the checkpoint is declared to support; repeat for several. Saved in the checkpoint."))
    collision_energy_unit: Literal["ev", "nce"] = field(metadata=_help(
        "Unit of the collision energies in the labels, eV or normalized collision energy (NCE). Saved in the "
        "checkpoint; predict and retrieve refuse the other unit, and Contrastive fine-tuning inherits it."))

    learning_rate: float = field(default=0.0004, metadata=_help("Peak learning rate."))
    lr_decay_rate: float = field(default=0.9, metadata=_help("Learning-rate decay factor."))
    weight_decay: float = field(default=0.0, metadata=_help("Weight decay."))
    warmup: int = field(default=2000, metadata=_help("Learning-rate warmup steps."))
    accumulate_grad_batches: int = field(default=1, metadata=_help("Batches per optimizer step."))
    magma_warmup_steps: int = field(default=2500, metadata=_help("Steps before the MAGMA fragment target decays."))
    magma_decay_rate: float = field(default=0.9, metadata=_help("MAGMA fragment-target decay factor."))
    magma_decay_steps: int = field(default=2500, metadata=_help("Steps per MAGMA fragment-target decay."))
    inten_weight: float = field(default=1.0, metadata=_help("Intensity loss weight."))
    frag_weight: float = field(default=0.1, metadata=_help("Fragment loss weight."))
    inten_loss_fn: Literal["cosine", "entropy"] = field(default="cosine", metadata=_help("Intensity loss."))

    def __post_init__(self):
        from ms_pred.common.adduct_validation import declared_training_metadata

        if self.collision_energy_unit is None:
            raise ValueError("Declare the collision energy unit of the labels with --collision-energy-unit "
                             "ev or nce (or collision_energy_unit in the --config YAML).")
        declared_training_metadata(list(self.supported_adducts), list(self.supported_instruments),
                                   self.collision_energy_unit)


@dataclass(frozen=True, kw_only=True)
class GlacierFinetuneConfig(_GlacierRunSettings):
    """Contrastive fine-tuning: optimizer, decoy and contrastive settings.

    Architecture, featurization and support declarations come from the pretrained checkpoint.
    """

    checkpoint: Path = field(metadata=_help("Pretrained GLACIER checkpoint (.ckpt) to fine-tune."))

    learning_rate: float = field(default=0.00027, metadata=_help("Peak learning rate."))
    lr_decay_rate: float = field(default=0.9, metadata=_help("Learning-rate decay factor."))
    weight_decay: float = field(default=0.0, metadata=_help("Weight decay."))
    warmup: int = field(default=2000, metadata=_help("Learning-rate warmup steps."))
    accumulate_grad_batches: int = field(default=2, metadata=_help("Batches per optimizer step."))

    num_decoys: int = field(default=5, metadata=_help("Decoys per training spectrum, resampled every epoch."))
    num_fixed_decoys: int = field(default=5, metadata=_help(
        "Decoys per validation and test spectrum, fixed across epochs."))
    decoy_pool_size: int = field(default=20, metadata=_help(
        "Candidate decoys generated per molecule before sampling: half PubChem isomers when the "
        "formula is in the map, the rest mutations."))
    pubchem_map_path: Path = field(default=Path("data/retrieval/pubchem/pubchem_formulae_inchikey.hdf5"),
                                   metadata=_help("HDF5 map from formula to PubChem isomers, for decoys."))
    filter_decoys_by_retrieval_inchikey: bool = field(default=False, metadata=_help(
        "Drop decoys whose InChIKey is a candidate in --retrieval-inchikey-tsv."))
    retrieval_inchikey_tsv: Path = field(
        default=Path("data/spec_datasets/nist20/retrieval/cands_df_split_1_50.tsv"),
        metadata=_help("Retrieval candidates TSV with an inchikey column, for decoy filtering."))
    contrastive_loss_fn: Literal["cosine", "entropy"] = field(default="entropy", metadata=_help(
        "Spectrum loss used to rank the target against its decoys."))
    contrastive_weight: float = field(default=1.0, metadata=_help("Contrastive loss weight."))
    contrastive_threshold: float = field(default=0.4, metadata=_help(
        "Shift of the contrastive loss -log(p_top1 + threshold); it is zero once p_top1 >= 1 - threshold."))
    sinkhorn_tau: float = field(default=0.05, metadata=_help(
        "Sinkhorn temperature of the target-vs-decoys ranking."))
    upper_limit: int = field(default=1500, metadata=_help(
        "Upper m/z of the binned spectrum compared in the loss, split into the checkpoint's num_bins."))

    _run_folder = "glacier_finetune"

    def __post_init__(self):
        if self.checkpoint is None:
            raise ValueError("Pass --checkpoint, the pretrained GLACIER checkpoint to fine-tune.")
        if not self.checkpoint.is_file():
            raise ValueError(f"Checkpoint {self.checkpoint} does not exist.")


@dataclass(frozen=True, kw_only=True)
class GlacierInheritedConditions:
    """Conditions a fine-tuned Run inherits from its pretrained checkpoint.

    Recorded in the Run's ``config.yaml`` so that it declares what the Run supports; ``glacier finetune
    --config`` accepts them only when they equal the checkpoint's.
    """

    supported_adducts: tuple[str, ...]
    supported_instruments: tuple[str, ...]
    collision_energy_unit: Literal["ev", "nce"]
