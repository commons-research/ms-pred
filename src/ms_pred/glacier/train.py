"""GLACIER Pretraining: one Run from resolved configs."""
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
from ms_pred.glacier.config import GlacierModelConfig, GlacierTrainConfig
from ms_pred.glacier.dataset import IntenDataset, TreeProcessor
from ms_pred.glacier.model import GlacierModel


def _loaders(model_config: GlacierModelConfig, config: GlacierTrainConfig):
    data_dir = config.data_root / config.dataset
    df = pd.read_csv(data_dir / config.labels, sep="\t")
    train_inds, val_inds, test_inds = common.get_splits(df["spec"].values, data_dir / "splits" / f"{config.split}.tsv")

    magma_h5 = data_dir / config.magma_folder / "magma_tree_with_inten.hdf5"
    h5 = common.HDF5Dataset(magma_h5)
    try:
        name_to_json = {Path(name).stem: name for name in h5.get_all_names()}
    finally:
        h5.close()

    tree_processor = TreeProcessor(pe_embed_k=model_config.pe_embed_k, embed_elem_group=model_config.embed_elem_group,
                                   multi_hop_max_dist=model_config.multi_hop_max_dist)
    datasets = [IntenDataset(df.iloc[inds], magma_h5=magma_h5, magma_map=name_to_json,
                             num_workers=config.num_workers, embed_elem_group=model_config.embed_elem_group,
                             tree_processor=tree_processor, datatype="HDF5")
                for inds in (train_inds, val_inds, test_inds)]
    workers = config.num_workers
    loaders = [DataLoader(dataset, num_workers=workers, collate_fn=IntenDataset.get_collate_fn(),
                          shuffle=shuffle, batch_size=config.batch_size, persistent_workers=workers > 0,
                          multiprocessing_context="spawn" if workers > 0 else None)
               for dataset, shuffle in zip(datasets, (True, False, False))]
    return loaders, datasets[0].get_node_feats(), tree_processor.get_edge_feats()


def train(model_config: GlacierModelConfig, config: GlacierTrainConfig, *, fast_dev_run: bool = False,
          overfit_batches: float = 0.0) -> Path:
    """Train one Run into ``config.run_dir``, which must exist and hold ``config.yaml``.

    Writes ``best.ckpt`` (lowest validation loss; the final weights under ``fast_dev_run``,
    which disables checkpointing) and TensorBoard logs, then reports test-split metrics.
    Returns the checkpoint path.
    """
    run_dir = config.run_dir
    common.setup_logger(run_dir, log_name="glacier_train.log")
    pl.seed_everything(config.seed)

    (train_loader, val_loader, test_loader), node_feats, edge_feats = _loaders(model_config, config)
    model = GlacierModel(
        **asdict(model_config), node_feats=node_feats, edge_feats=edge_feats,
        lr=config.learning_rate, lr_decay_rate=config.lr_decay_rate, weight_decay=config.weight_decay,
        warmup=config.warmup, magma_warmup_steps=config.magma_warmup_steps,
        magma_decay_rate=config.magma_decay_rate, magma_decay_steps=config.magma_decay_steps,
        inten_weight=config.inten_weight, frag_weight=config.frag_weight, inten_loss_fn=config.inten_loss_fn,
        supported_adducts=list(config.supported_adducts), supported_instruments=list(config.supported_instruments),
    )

    checkpoint = ModelCheckpoint(monitor="val_loss", dirpath=run_dir, filename="best", save_weights_only=False)
    trainer = pl.Trainer(
        logger=[pl_loggers.TensorBoardLogger(run_dir, name="", version=""), common.ConsoleLogger()],
        accelerator=config.accelerator,
        devices=config.devices,
        callbacks=[EarlyStopping(monitor="val_loss", patience=5), checkpoint],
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
