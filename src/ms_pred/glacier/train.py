"""GLACIER Pretraining and Contrastive fine-tuning: one Run from resolved configs."""
import logging
from dataclasses import asdict
from pathlib import Path

import pandas as pd
import pytorch_lightning as pl
from pytorch_lightning import loggers as pl_loggers
from pytorch_lightning.callbacks.early_stopping import EarlyStopping
from pytorch_lightning.callbacks.model_checkpoint import ModelCheckpoint
from torch.utils.data import DataLoader

import ms_pred.common as common
from ms_pred.glacier.config import GlacierFinetuneConfig, GlacierModelConfig, GlacierTrainConfig
from ms_pred.glacier.dataset import IntenContrDataset, IntenDataset, TreeProcessor
from ms_pred.glacier.model import GlacierModel

_RunConfig = GlacierTrainConfig | GlacierFinetuneConfig


def _split_loaders(config: _RunConfig, tree_processor: TreeProcessor, embed_elem_group: bool,
                   dataset_cls=IntenDataset, fold_kwargs=({}, {}, {})):
    """Train, val and test loaders of ``dataset_cls`` over the config's split; ``fold_kwargs`` per fold.

    Returns the loaders and the train dataset.
    """
    data_dir = config.data_root / config.dataset
    df = pd.read_csv(data_dir / config.labels, sep="\t")
    split_inds = common.get_splits(df["spec"].values, data_dir / "splits" / f"{config.split}.tsv")

    magma_h5 = data_dir / config.magma_folder / "magma_tree_with_inten.hdf5"
    h5 = common.HDF5Dataset(magma_h5)
    try:
        name_to_json = {Path(name).stem: name for name in h5.get_all_names()}
    finally:
        h5.close()

    datasets = [dataset_cls(df.iloc[inds], magma_h5=magma_h5, magma_map=name_to_json,
                            num_workers=config.num_workers, embed_elem_group=embed_elem_group,
                            tree_processor=tree_processor, datatype="HDF5", **kwargs)
                for inds, kwargs in zip(split_inds, fold_kwargs)]
    workers = config.num_workers
    loaders = [DataLoader(dataset, num_workers=workers, collate_fn=dataset_cls.get_collate_fn(),
                          shuffle=shuffle, batch_size=config.batch_size, persistent_workers=workers > 0,
                          multiprocessing_context="spawn" if workers > 0 else None)
               for dataset, shuffle in zip(datasets, (True, False, False))]
    return loaders, datasets[0]


def _fit_and_test(model: GlacierModel, config: _RunConfig, loaders, *, patience: int, fast_dev_run: bool,
                  overfit_batches: float) -> Path:
    """Fit ``model`` into ``config.run_dir``, test the best checkpoint and return its path."""
    run_dir = config.run_dir
    train_loader, val_loader, test_loader = loaders
    checkpoint = ModelCheckpoint(monitor="val_loss", dirpath=run_dir, filename="best", save_weights_only=False)
    trainer = pl.Trainer(
        logger=[pl_loggers.TensorBoardLogger(run_dir, name="", version=""), common.ConsoleLogger()],
        accelerator=config.accelerator,
        devices=config.devices,
        callbacks=[EarlyStopping(monitor="val_loss", patience=patience), checkpoint],
        gradient_clip_val=5,
        gradient_clip_algorithm="value",
        accumulate_grad_batches=config.accumulate_grad_batches,
        min_epochs=config.min_epochs,
        max_epochs=config.max_epochs,
        num_sanity_val_steps=0,
        fast_dev_run=fast_dev_run,
        overfit_batches=overfit_batches,
    )
    trainer.fit(model, train_loader, val_loader)

    best = run_dir / "best.ckpt"
    if fast_dev_run:
        trainer.save_checkpoint(best)
    logging.info(f"Testing {best} (val loss {checkpoint.best_model_score})")
    trainer.test(GlacierModel.load_from_checkpoint(best), dataloaders=test_loader)
    return best


def train(model_config: GlacierModelConfig, config: GlacierTrainConfig, *, fast_dev_run: bool = False,
          overfit_batches: float = 0.0) -> Path:
    """Train one Run into ``config.run_dir``, which must exist and hold ``config.yaml``.

    Writes ``best.ckpt`` (lowest validation loss; the final weights under ``fast_dev_run``,
    which disables checkpointing) and TensorBoard logs, then reports test-split metrics.
    Returns the checkpoint path.
    """
    common.setup_logger(config.run_dir, log_name="glacier_train.log")
    pl.seed_everything(config.seed)

    tree_processor = TreeProcessor(pe_embed_k=model_config.pe_embed_k, embed_elem_group=model_config.embed_elem_group,
                                   multi_hop_max_dist=model_config.multi_hop_max_dist)
    loaders, train_dataset = _split_loaders(config, tree_processor, model_config.embed_elem_group)
    model = GlacierModel(
        **asdict(model_config), node_feats=train_dataset.get_node_feats(), edge_feats=tree_processor.get_edge_feats(),
        lr=config.learning_rate, lr_decay_rate=config.lr_decay_rate, weight_decay=config.weight_decay,
        warmup=config.warmup, magma_warmup_steps=config.magma_warmup_steps,
        magma_decay_rate=config.magma_decay_rate, magma_decay_steps=config.magma_decay_steps,
        inten_weight=config.inten_weight, frag_weight=config.frag_weight, inten_loss_fn=config.inten_loss_fn,
        supported_adducts=list(config.supported_adducts), supported_instruments=list(config.supported_instruments),
        collision_energy_unit=config.collision_energy_unit,
    )
    return _fit_and_test(model, config, loaders, patience=5, fast_dev_run=fast_dev_run,
                         overfit_batches=overfit_batches)


def finetune(config: GlacierFinetuneConfig, *, fast_dev_run: bool = False, overfit_batches: float = 0.0) -> Path:
    """Contrastive fine-tuning of ``config.checkpoint`` into ``config.run_dir``, which must hold ``config.yaml``.

    Architecture, featurization and support declarations come from the checkpoint; the config's
    optimizer and contrastive settings replace the checkpoint's. Writes ``best.ckpt`` and TensorBoard
    logs like :func:`train` and returns the checkpoint path.
    """
    common.setup_logger(config.run_dir, log_name="glacier_finetune.log")
    pl.seed_everything(config.seed)

    model = GlacierModel.load_from_checkpoint(
        config.checkpoint, map_location="cpu",
        lr=config.learning_rate, lr_decay_rate=config.lr_decay_rate, weight_decay=config.weight_decay,
        warmup=config.warmup, contr_loss_fn=config.contrastive_loss_fn, contr_weight=config.contrastive_weight,
        contr_threshold=config.contrastive_threshold, sk_tau=config.sinkhorn_tau, upper_limit=config.upper_limit,
    )
    logging.info(f"Fine-tuning {config.checkpoint}")
    hparams = model.hparams
    tree_processor = TreeProcessor(pe_embed_k=hparams.pe_embed_k, embed_elem_group=hparams.embed_elem_group,
                                   multi_hop_max_dist=hparams.multi_hop_max_dist)
    decoys = dict(pubchem_path=config.pubchem_map_path, all_decoy_nums=config.decoy_pool_size,
                  filter_decoys_by_retrieval_inchikey=config.filter_decoys_by_retrieval_inchikey,
                  retrieval_inchikey_tsv=config.retrieval_inchikey_tsv)
    fixed = dict(decoys, num_decoys=config.num_fixed_decoys, fix_decoys=True)
    loaders, _ = _split_loaders(config, tree_processor, hparams.embed_elem_group, IntenContrDataset,
                                (dict(decoys, num_decoys=config.num_decoys), fixed, fixed))
    return _fit_and_test(model, config, loaders, patience=3, fast_dev_run=fast_dev_run,
                         overfit_batches=overfit_batches)
