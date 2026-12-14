#  Mass Spectrum Predictors

**Update 7/7/2026:** 
- Introducing ICEBERG 2.1! It has a substantial GPU speedup, and we provide pretrained NIST'23 model. Checkout to the [ICEBERG 2.0 branch](https://github.com/coleygroup/ms-pred/tree/iceberg_2.0) if you want to run the earlier 2.0 model.
- Introducing GLACIER! GLACIER is our state-of-the-art single-stage MS/MS simulator that is even faster and more accurate. Check the [introduction video](https://lnkd.in/p/g6jCsT7Y) and [our preprint](https://arxiv.org/abs/2606.29161).

[![ICEBERG-WebUI](iceberg_teaser.png)](http://iceberg-ms.mit.edu/)

**Update 4/4/2026:** ICEBERG atlas is online at http://iceberg-ms.mit.edu/! You can browse predicted spectra for all PubChem structures, query your experimental spectra, and download predicted spectra.

------------

This repository contains implementations for the following spectrum simulator models predicting molecular tandem mass spectra from molecules: 
- 🏔️ GLACIER 🏔️: [Rethinking Mass Spectrum Prediction as an Object Detection Problem](https://arxiv.org/abs/2606.29161)
- 🧊 ICEBERG 2.1 🧊️: [Neural Spectral Prediction for Structure Elucidation with Tandem Mass Spectrometry](https://www.biorxiv.org/content/10.1101/2025.05.28.656653v1)
- 🏃‍ MARASON 🏃‍: [Neural Graph Matching Improves Retrieval Augmented Generation in Molecular Machine Learning](https://arxiv.org/html/2502.17874)
- 🧣 SCARF 🧣: [Subformula Classification for Autoregressively Reconstructing Fragmentations](https://arxiv.org/abs/2303.06470)

GLACIER, ICEBERG, and MARASON predict spectra at the level of molecular fragments, whereas SCARF predicts spectra at the level of chemical formula. In order to fairly compare various spectra models, we implement a number of baselines and alternative models using equivalent settings across models (i.e., same covariates, hyperparameter sweeps for each, etc.):
 
1. *NEIMS* using both FFN and GNN encoders from [Rapid prediction of electron–ionization mass spectrometry using neural networks](https://pubs.acs.org/doi/full/10.1021/acscentsci.9b00085)    
2. *MassFormer* from [MassFormer: Tandem Mass Spectrum Prediction for Small Molecules using Graph Transformers](https://arxiv.org/abs/2111.04824)  
3. *3DMolMS* from [3DMolMS: Prediction of Tandem Mass Spectra from Three Dimensional Molecular Conformations](https://www.biorxiv.org/content/10.1101/2023.03.15.532823v1)  
4. *GrAFF-MS* from [Efficiently predicting high resolution mass spectra with graph neural networks](https://arxiv.org/pdf/2301.11419.pdf)
5. *CFM-ID* from [CFM-ID 4.0: More Accurate ESI-MS/MS Spectral Prediction and Compound Identification](https://pubs.acs.org/doi/10.1021/acs.analchem.1c01465) (not retrained; instructions for running are provided)


Contributors: Sam Goldman, Runzhong Wang, Rui-Xi Wang, Mrunali Manjrekar, John Bradshaw, Janet Li, Jiayi Xin, Connor W. Coley


![Model graphic](github_teaser.png)

## Contents


1. [Install](#setup)  
2. [Demo](#demo)
3. [Data](#data)
4. [Experiments](#experiments)    
5. [Analysis](#analysis)    
6. [Structural elucidation](#elucidation)    
7. [Citation](#citation)    


## Install & setup <a name="setup"></a>

Install [uv](https://docs.astral.sh/uv/) if it is not on your system. On Linux or macOS, run:
```shell
curl -LsSf https://astral.sh/uv/install.sh | sh
```
Please refer to the [official uv installation guide](https://docs.astral.sh/uv/getting-started/installation/) for other platforms and installation methods.

Make sure you have ``gcc`` installed. Create the environment from ``pyproject.toml`` with one accelerator extra. The project needs Python 3.12 or newer; development uses Python 3.13. For a GPU install (torch 2.15 for CUDA 13.2), run:
```shell
uv sync --extra gpu
source .venv/bin/activate
```
Installation will take ~10 minutes.

For CPU-only installs, use:
```shell
uv sync --extra cpu
source .venv/bin/activate
```

The ``cpu`` and ``gpu`` extras do not install dgl, so they run GLACIER but not the models that still depend on dgl (ICEBERG, SCARF, MARASON and the dgl-based baselines). For those, use the ``legacy-dgl`` extra (CPU only, torch 2.2.1, NumPy 1.x), which needs Python 3.12:
```shell
uv sync --python 3.12 --extra legacy-dgl
source .venv/bin/activate
```

The ``cpu``, ``gpu``, and ``legacy-dgl`` extras are mutually exclusive; choose exactly one. Optional dependency groups can be added to the same command, for example:
```shell
uv sync --extra gpu --extra test --extra mces
```

For WebUI dependencies, add the ``webui`` extra:
```shell
uv sync --extra cpu --extra webui
```

``scripts/check_install.sh`` checks that fresh ``cpu`` and ``gpu`` installs resolve to the expected torch and NumPy and do not include dgl, then runs the GLACIER command-line tests (including train → finetune → predict → retrieve) and the MassSpecGym checkpoint parity test on that install, on the GPU too for ``gpu``. It needs the MassSpecGym GLACIER checkpoint at ``weights/best.ckpt`` (or ``GLACIER_MASSSPECGYM_CHECKPOINT``) and, for ``gpu``, an NVIDIA GPU.

## Demo <a name="demo"></a>
To easily get started, you can run ICEBERG structural elucidation at the WebUI: http://iceberg-ms.mit.edu/.
It supports retrieval from 91 million structures in PubChem, excluding those structures in NIST'23 to avoid license conflict.

If you want more flexibility by doing some coding, a demo of how to use mass spectrum predictors (ICEBERG as an example) for structural elucidation campaigns can be found at [``notebooks/iceberg_2025_biorxiv/iceberg_demo_pubchem_elucidation.ipynb``](notebooks/iceberg_2025_biorxiv/iceberg_demo_pubchem_elucidation.ipynb).

Please go through the following prerequisites to run the demo:
* Clone the repository ``git clone https://github.com/coleygroup/ms-pred.git``.
* Start a jupyter notebook server (by ``jupyter notebook``), and navigate to ``notebooks/iceberg_2025_biorxiv/iceberg_demo_pubchem_elucidation.ipynb`` in the web UI.
* Get pretrained ICEBERG and GLACIER model weights.
    * You can either train the model by yourself (following instructions below);
    * Or if you have a NIST'20/23/26 license, you can [email the maintainer with a proof of license](mailto:coleyms@mit.edu?subject=Request%20for%20pretrained%20ICEBERG%20and%20GLACIER%20weights%20on%20NIST%2720&body=My%20organization%20has%20a%20NIST%2720%20%28or%20newer%29%20license%20and%20I%20would%20like%20to%20receive%20pretrained%20weights%20for%20ICEBERG%20and%20GLACIER%20on%20NIST%2720.%20Please%20find%20the%20proof%20of%20purchase%20attached.) and we will process your request;
    * Or you can use the open-source MassSpecGym-trained weights for [ICERBERG](https://www.dropbox.com/scl/fo/kwm35ih8tlfnshfrcq8ot/AOeS4M0_v9MhqeEZys9sCRQ?rlkey=f1n6pbzx94g1k2el2wcbmee61&st=dcl9pbyp&dl=0) or [GLACIER](https://www.dropbox.com/scl/fo/r82eluc6qhm48h9b4xgze/AK_SVKXUOcJlGk8TnC6na9I?rlkey=c4upk39c21h6go4rbzxfmd9jo&st=ej5jyzdp&dl=0).
* Update [``the configuration file``](configs/iceberg/iceberg_elucidation.yaml) based your local setting. Change ``python_path`` to your Python excutiable, and update ``gen_ckpt`` and ``inten_ckpt`` to the path of your pretrained models.
    * When you have a GPU with smaller RAM, set smaller numbers for ``batch_size`` and ``num_workers`` to fit the model into GPU RAM (``batch_size: 8``, ``num_workers: 6`` tested on NVIDIA RTX 4070M 8GB; ``batch_size: 8``, ``num_workers: 12`` tested on NVIDIA RTX A5000 24GB).
    * CPU-only inference is also feasible if you set ``cuda_devices: None``.
 
Running the demo takes <2 minutes with a regular desktop GPU.

## Data <a name="data"></a>

> We are retiring the support of the NPLIB1 dataset (also referred as CANOPUS sometimes) in the main branch. 
> You can checkout to the [``iceberg_1.0`` branch](https://github.com/coleygroup/ms-pred/tree/iceberg_1.0)
> with the legacy code that supports NPLIB1.

``nist20/nist23`` is a commercial dataset available for purchase through [several vendors worldwide](https://chemdata.nist.gov/dokuwiki/doku.php?id=chemdata:distributors).
Given the scale of effort required to purchase samples, run experiments, and collect such a large amount of spectra,
and that NIST is the only database where all spectra have collision energy annotations, this dataset is a reasonable investment in mass spectrum-related research in the
absence of a thorough open-source replacement. 

After your purchase of NIST, export the raw data as ``.SDF``. A detailed instruction on NIST'20 could be found [here](https://github.com/Roestlab/massformer?tab=readme-ov-file#exporting-the-nist-data) 
(select ``.SDF`` in output format). The code to process raw data could be found at ``reformat_nist_lcmsms_sdf.py`` in [this repo](https://github.com/rogerwwww/ms-data-parser).
Once the dataset is processed, move the files to ``ms-pred/data/spec_datasets/nist20`` and make sure it looks like
```
└── nist20
    ├── labels.tsv
    ├── mgf_files
    ├── spec_files.hdf5
    └── splits
```
Rename ``nist20`` with ``nist23`` if you are working with the newer version.


### MassSpecGym Data Processing

The same builder supports three strategies using the public
[MassSpecGym 1.5 TSV](https://huggingface.co/datasets/roman-bushuiev/MassSpecGym/tree/main/data):

| Strategy | Spectra selected | Collision energy |
| --- | --- | --- |
| `msg_all` | All source entries | Keep observed values; missing values remain unknown |
| `msg_known_ce` | Entries with known collision energy | Observed values only |
| `msg_simulation` (default) | `simulation_challenge == True` and known collision energy | Observed values only |

Choose the strategy explicitly when reproducing an experiment. These strategies
select different evaluation cohorts, so their retrieval scores are not directly
comparable. The builder preserves the official `fold` assignments, source spectrum
IDs, peak values, and available collision energies. It does not normalize collision
energy units or impute missing values. Unknown energies in `msg_all` are represented
as `['nan']` in labels and `>collision nan eV` in stored spectra; prepare/impute these
before using a model that requires known collision energy. `msg_known_ce` is an
initial training subset for that imputation workflow, not the simulation challenge.

#### Build directly from Hugging Face

No existing processed dataset is required. Run the desired command:

```shell
python data_scripts/create_msg_simulation_dataset.py --strategy msg_all \
  --audit-out data/spec_datasets/msg_all/audit.json
python data_scripts/create_msg_simulation_dataset.py --strategy msg_known_ce \
  --audit-out data/spec_datasets/msg_known_ce/audit.json
python data_scripts/create_msg_simulation_dataset.py --strategy msg_simulation \
  --audit-out data/spec_datasets/msg_simulation/audit.json
```

Each command writes `labels.tsv`, `spec_files.hdf5` (containing `.ms` text),
`splits/split.tsv`, and small debug labels, spectra, and splits under
`data/spec_datasets/<strategy>`. Use `--source-table /path/to/MassSpecGym1.5.tsv`
to reuse a downloaded TSV or pin an exact source snapshot, and `--output-dataset`
to choose a separate output directory. Existing generated files require
`--overwrite` to replace. Check the audit's selected counts, split counts,
`unknown_ce_rows`, `imputed_check`, and `pending_resources`; these base datasets
still need MAGMA/subformula processing and retrieval candidate generation before
training/retrieval workflows that require those resources. Empty debug candidate
tables do not constitute a retrieval benchmark.

#### Reuse an existing processed dataset

Supply `--source-dataset` to reuse its spectral HDF5 instead of converting TSV
peaks. The selected labels and splits still come from `--source-table`. Available
subformula annotations and candidate tables are filtered to the selected cohort;
missing optional resources are listed in `pending_resources` instead of preventing
base dataset creation. The source HDF5 must cover every selected spectrum.

```shell
python data_scripts/create_msg_simulation_dataset.py \
  --strategy msg_simulation \
  --source-dataset data/spec_datasets/msg_all \
  --output-dataset data/spec_datasets/msg_simulation \
  --audit-out data/spec_datasets/msg_simulation/audit.json
```

The input and output directories must differ. The resulting spectral HDF5 is a
relative symlink to the source HDF5, which may contain additional spectra; use
`labels.tsv` and `splits/split.tsv` to define the selected cohort. Keep the source
dataset available when moving or sharing such outputs. Explicit `--candidate-file`
arguments require those files to exist. For the MassSpecGym 1.5 snapshot used in our
simulation experiments, the expected selection was 119,029 unique spectra and zero
imputed labels; verify counts for your pinned source version.

#### `msg_all`: Full MassSpecGym ICEBERG Workflow

The `msg_all` setting provides an ICEBERG processing framework for all
MassSpecGym entries. The configuration files live under
`configs/iceberg/msg_all`, with the staged pipeline scripts under
`run_scripts/iceberg/msg_all`.

This setting is needed because ICEBERG 2.0+ models use collision energy as an
input, while not every MassSpecGym entry has an annotated collision energy. The
workflow first trains ICEBERG on the subset with known collision energies, uses
that model to annotate missing collision energies and generate pseudo labels,
then trains again on the full dataset containing both real and imputed collision
energy labels. The resulting full-dataset model is then evaluated on the full
MassSpecGym retrieval benchmark, which enables a fair comparison of ICEBERG on
the main MassSpecGym task.

The end-to-end stage order is encoded in
`run_scripts/iceberg/msg_all/run_all.sh`:

```text
train on known collision energies
-> predict known-CE spectra
-> train the known-CE intensity model
-> impute missing collision energies with ICEBERG
-> build data/spec_datasets/msg_all_iceberg
-> assign subformulae
-> train on the full real+pseudo-labeled dataset
-> evaluate retrieval on the full benchmark
```

### MSnLib Data Processing

Build a GLACIER dataset from the MSnLib MS2 table (`msnlib_ms2.parquet`, or a tab-separated file with the same columns) with the `mces` extra installed (`uv sync --extra mces`):

```shell
python data_scripts/create_msnlib_dataset.py eval_msnlib/data/msnlib_ms2.parquet
```

It writes `data/spec_datasets/msnlib/` (`--dataset`, `--data-root`) with `labels.tsv`, `filter_counts.tsv`, `spec_files.hdf5`, `splits/mces10.tsv` (`--split-name`) and `mces10_fold_report.tsv`, and prints the filter counts and the fold report. `labels.tsv`, `filter_counts.tsv` and `spec_files.hdf5` are written before the MCES step, so MAGMA (`src/ms_pred/magma/run_magma.py`) can start on them while MCES runs; the split and the fold report are written last. An existing split requires `--overwrite`.

- Kept spectra: `SINGLE_BEST_SCAN`, plus `SINGLE_SCAN` in sub-libraries without `SINGLE_BEST_SCAN`; chimeric-quality status `PASSED` only. `[M+FA]-` is stored as `[M+CHO2]-`; `[M-H2O]+` and `[M]-` are dropped.
- `labels.tsv` has one row per spectrum keyed by the MSnLib identifier, with GLACIER's labels columns: `collision_energies` is the single NCE as recorded (not converted to eV) and `instrument` is `Orbitrap`. `polarity` and `sub_library` (MSnLib's `description`) are extra columns for evaluation breakdowns. `filter_counts.tsv` lists the spectra and molecules each filter removed.
- `spec_files.hdf5` holds one `<spec>.ms` text entry per `labels.tsv` row, in the format of the other datasets' `spec_files.hdf5` (the table's peaks; `>collision <NCE> eV` with the NCE as recorded), as `run_magma.py --spectra-dir` reads it.
- Molecules are identified by the first block of the InChIKey, with one representative SMILES each. The MCES split follows MassSpecGym: molecules with myopic MCES distance below 10 are single-linkage clustered, and clusters are assigned to train/val/test as in MassSpecGym (seeded `StratifiedGroupKFold` over clusters, stratified on each molecule's adducts, polarity and number of NCEs; random validation and test clusters then move to train until molecule proportions approach 80/10/10; the largest cluster is always in train), so molecules in different folds are at least 10 apart. All spectra of a molecule are in one fold. The split uses GLACIER's `spec` / `Fold_0` format.
- `mces10_fold_report.tsv` (also printed) lists molecules, spectra and clusters per fold with their shares, and the largest cluster's share of all molecules. When that cluster alone exceeds 80%, 80/10/10 is unreachable: train gets at least that share, and the report shows what was achieved.
- MCES is computed over the upper triangle of molecule pairs, cut into blocks (`--block-size`, default 256 molecules per chunk) that `--workers` processes compute (default: all cores available). Each finished block is written atomically to `<dataset>/mces_blocks/` with its pairs closer than 10 (only those are stored), so an interrupted run continues where it stopped: rerun the same command without `--overwrite` (the early outputs are written again identically; only a split that already exists is refused, and after a finished build `--overwrite` rebuilds it from the kept blocks). Blocks of the same molecules and settings are reused; blocks of anything else are refused, or discarded with `--overwrite`. Keep `mces_blocks/` with the dataset to resume or rebuild the split without recomputing.
- `--pair-time-limit SECONDS` (default 60, 0 disables) bounds the solver time of one pair so that a pathological pair cannot hang a block. A pair that hits it is kept as a close pair (it can only merge clusters, so the guarantee that molecules in different folds are at least 10 apart still holds); their number is printed. Only the `COIN_CMD` and `CPLEX_PY` pulp solvers support a time limit.
- `--sample-pairs N` times N random pairs on the requested workers and prints pairs per second, the cores used and the extrapolated wall time of the full pair count, then exits without writing anything. Run it before the full build: on the 46k MSnLib molecules (about 1.1×10⁹ pairs) it estimated about 31 hours on 64 cores. The `mces` extra installs myopic MCES's C++ lower bounds (`myopic-mces-cpp`, which pins RDKit 2025.3.4), which the builder uses; they cut that estimate to about 22 hours.

### MSnLib Evaluation

`eval_msnlib/evaluate.py` scores a model's predictions on one fold (default `test`) of an MSnLib dataset, and `eval_msnlib/compare.py` compares GLACIER seeds with CFM-ID. Both run in the project environment with matchms, matplotlib, seaborn and statsmodels added (`uv run --extra cpu --with matchms==1.0.0 --with matplotlib --with seaborn --with statsmodels python eval_msnlib/evaluate.py ...`):

```shell
# one table per GLACIER seed (preds = ms-pred glacier predict --collision-energy-unit nce on the test fold) and CFM-ID
python eval_msnlib/evaluate.py --dataset-dir data/spec_datasets/msnlib --split mces10 --fold test \
    --preds results/seed0/preds.hdf5 --out-dir results/seed0/eval                      # --ce-match exact
python eval_msnlib/evaluate.py --model cfmid --ce-match nearest --preds cfmid/preds.hdf5 --out-dir cfmid/eval
python eval_msnlib/compare.py --glacier results/seed*/eval/similarities.tsv --cfmid cfmid/eval/similarities.tsv --out-dir comparison
```

- Collision energies are matched in NCE, without conversion: GLACIER predictions by exact NCE, CFM-ID predictions by the Energy level (10, 20 or 40 eV) numerically nearest the NCE.
- The labels have no peaks, so the experimental peaks are read from the MSnLib MS2 table (`--ms2-table`, default `eval_msnlib/data/msnlib_ms2.parquet`) by spectrum identifier.
- Metrics are entropy similarity and modified cosine per spectrum, with breakdowns by polarity, adduct, NCE and sub-library (`breakdowns/*.tsv` and `summary.txt`). `compare.py` reports mean ± sd over seeds on the spectra scored by CFM-ID and every seed.
- The earlier `subset_500` benchmark still runs: pass `--subset-dir eval_msnlib/subset_500` to both scripts (or use `eval_msnlib/run_cfmid.sh`).

### SCARF Processing

Data should then be assigned to subformulae files using
`data_scripts/forms/assign_subformulae.py`, which will preprocess the data. We
produce two fragment versions of the molecule, `magma_subform_50` and
`no_subform`. The former strictly labels subformula based upon smiles structure
and the latter is permissive and allows all entries to pass.

```
. data_scripts/all_assign_subform.sh
```


### ICEBERG and GLACIER Processing

In addition to building processed subformulae, to train ICEBERG and GLACIER, we must
annotate substructures and create a labeled dataset over the breakage process, 
which we do with the MAGMa algorithm.

This can be done with the following script, specifying an appropriate dataset:

```

. data_scripts/dag/run_magma.sh

```

To get the PubChem-SMILES mapping that's required for contrastive finetuning, 
please download [pubchem_formulae_inchikey.hdf5](https://zenodo.org/records/15529765/files/pubchem_formulae_inchikey.hdf5)
and place it at ``data/pubchem/pubchem_formulae_inchikey.hdf5`` 
You don't need this if you decide to skip contrastive finetuning.


### Retrieval

To conduct retrieval experiments, libraries of smiles must be created. A PubChem
library is converted and each chemical formula is mapped to (smiles, inchikey)
pairs. Subsets are selected for evaluation.  Making formula subsets takes longer
(on the order of several hours, even parallelized) as it requires converting
each molecule in PubChem to a mol / InChI. 

```

source data_scripts/pubchem/01_download_smiles.sh
python data_scripts/pubchem/02_make_formula_subsets.py
python data_scripts/pubchem/03_dataset_subset.py --dataset-labels data/spec_datasets/nist20/labels.tsv # for nist20 dataset
python data_scripts/pubchem/04_make_retrieval_lists.py

# optional, if you want per chemical class analysis
python data_scripts/predict_chemical_class.py
```

 
## Experiments <a name="experiments"></a>

### ICEBERG 2.1

ICEBERG 2.1 is our recommended model with a ~3 times speedup and official support on NIST'23. 
ICEBERG is trained in two parts: a learned fragment generator and an intensity predictor. The pipeline for training and evaluating this model can be accessed in `run_scripts/iceberg/`. 
There is an all-in-one script ``run_scripts/iceberg/nist23/run_all.sh`` that trains ICEBERG 2.1 on NIST'23 dataset.

#### Pretrained ICEBERG 2.1 Model Weights on MassSpecGym

We provide pretrained ICEBERG 2.1 model weights for the MassSpecGym workflows:

1. [`msg_all`](https://www.dropbox.com/scl/fo/kwm35ih8tlfnshfrcq8ot/AOeS4M0_v9MhqeEZys9sCRQ?rlkey=f1n6pbzx94g1k2el2wcbmee61&st=dcl9pbyp&dl=0)
2. [`msg_simulation`](https://www.dropbox.com/scl/fo/mcj0ngdvuj2xkhr983frb/ABGLrS8ZCeyYUWhzRfxPtRg?rlkey=rccvo52cehh75ma1yy8jji46t&st=4e3b946v&dl=0)


Current version is an update to ICEBERG 2.0 which is described in [Wang et al. (2025)](https://doi.org/10.1101/2025.05.28.656653), available at the [``iceberg_2.0`` branch](https://github.com/coleygroup/ms-pred/tree/iceberg_2.0). 
The archived version released with [Goldman et al. (2024)](http://arxiv.org/abs/2304.13136) is at the [``iceberg_1.0`` branch](https://github.com/coleygroup/ms-pred/tree/iceberg_1.0).
The internal pipeline used to conduct experiments can be followed below:

1. *Train dag model*: `run_scripts/iceberg/nist23/01_run_dag_gen_train.sh`   
2. *Sweep over the number of fragments to generate*: `run_scripts/iceberg/nist23/02_sweep_gen_thresh.py`     
3. *Use model 1 to predict model 2 training set*: `run_scripts/iceberg/nist23/03_run_dag_gen_predict.sh`   
4. *Train intensity model, including contrastive training*: `run_scripts/iceberg/nist23/04_train_dag_inten.sh`   
5. *Make and evaluate intensity predictions*: `run_scripts/iceberg/nist23/05_predict_dag_inten.py`  
6. *Run retrieval*: `run_scripts/iceberg/nist23/06_run_retrieval.py`

> The above scripts will only run for split_1_rnd1 (random split, seed=1), which is suitable if you want to train your own ICEBERG for structural elucidation applications.
> 
> If you want to replicate our reported result with random + scaffold splits and 3 random seeds, please uncomment
> all entries in the following files
> * ``configs/iceberg/nist23/*.yaml``
> * ``run_scripts/iceberg/nist23/02_sweep_gen_thresh.py``
> * ``run_scripts/iceberg/nist23/05_predict_dag_inten.py``
> * ``run_scripts/iceberg/nist23/06_run_retrieval.py``

> You need two GPUs with at least 24GB RAM to train ICEBERG (we used NVIDIA A5000 for development). If you are trying to
> train the model on a smaller GPU, try cutting down the batch size and skipping the contrastive 
> finetuning step. Note that changing training parameters will affect the model's performance.

Instead of running in batched pipeline model, individual gen training, inten
training, and predict calls can be  made using the following scripts respectively:

1. `python src/ms_pred/iceberg/train_gen.py`
2. `python src/ms_pred/iceberg/train_inten.py`
3. `python src/ms_pred/iceberg/predict_smis.py`

An example of how to use ICEBERG for structural elucidation campaigns can be found at ``notebooks/iceberg_2025_biorxiv/iceberg_demo_pubchem_elucidation.ipynb``.

Replicating the retrieval metrics and CIs for the MassSpecGym spectrum challenge hit rate evaluation can be carried out by:
1. downloading the full and deduplicated candidate sets from [Dropbox](https://www.dropbox.com/scl/fo/d73o0o4u5ymr9ubtp3m7j/AL4r7e3p9ElV0ewBwDCScbM?rlkey=tr99zkzy208ol8aw0pfsdsf5v&st=2zg9n01y&dl=0) and placing them in `data/spec_datasets/msg`,
2. changing the retrieval script in `run_scripts/iceberg/06_run_retrieval.py` to use `src/ms_pred/retrieval/retrieval_benchmark_torchmetrics.py` and uncommenting the retrieval challenge config,
3. and upon completion of ranking, running `src/ms_pred/retrieval/bootstrap_metrics.py`.

### MARASON

MARASON is trained in two parts: a learned fragment generator (the same as the one in ICEBERG) and an RAG-based intensity predictor. The pipeline for training and evaluating this model can be accessed in `run_scripts/marason/`. 
There is an all-in-one script ``run_scripts/marason/run_all.sh`` that trains the up-to-date version of MARASON on NIST'20 and MassSpecGym dataset. 
The internal pipeline used to conduct experiments can be followed below:

1. *Train dag model*: `run_scripts/marason/01_run_marason_gen_train.sh`   
2. *Sweep over the number of fragments to generate*: `run_scripts/marason/02_sweep_gen_thresh.py`     
3. *Use model 1 to predict model 2 training set*: `run_scripts/marason/03_run_marason_gen_predict.sh`   
4. *Train intensity model*: `run_scripts/marason/04_train_marason_inten.sh`   
5. *Make and evaluate intensity predictions*: `run_scripts/marason/05_predict_marason_inten.py`  
6. *Run retrieval*: `run_scripts/marason/06_run_retrieval.sh`

> The above scripts will only run for split_1_rnd1 (random split, seed=1), which is suitable if you want to train your own MARASON for structural elucidation applications.
> 
> If you want to replicate our reported result with random + scaffold splits and 3 random seeds, please uncomment
> all entries in the following files
> * ``configs/marason/*.yaml``
> * ``run_scripts/marason/02_sweep_gen_thresh.py``
> * ``run_scripts/marason/05_predict_dag_inten.py``
> * ``run_scripts/marason/06_run_retrieval.py``

> Note that since the reference-target pairs can be pre-computed, you can save the computed pairs to a given directory by setting `save-reference` 
> to true and `reference-dir` to the desired directory in `configs/marason/marason_inten_train_nist.yaml` and 
> `configs/marason/marason_inten_train_msg_allev_entropy.yaml`. 
> Once the files are stored, you can load the precomputed pairs by setting `load-reference` to true in the corresponding config files 
> and skip the retrieval process.

> You need two GPUs with at least 24GB RAM to train MARASON (we used NVIDIA A5000 for development). If you are trying to
> train the model on a smaller GPU, try cutting down the hidden_size to 256. 
> Note that changing training parameters will affect the model performance.

Instead of running in batched pipeline model, individual gen training, inten
training, and predict calls can be made using the following scripts respectively:

1. `python src/ms_pred/marason/train_gen.py`
2. `python src/ms_pred/marason/train_inten.py`
3. `python src/ms_pred/marason/predict_smis.py`

You can use `python launcher_scripts/run_from_config.py configs/marason/marason_inten_test_nist.yaml` to generate relevant analysis and visualizations in the MARASON paper. You can draw the matching pattern and the spectra visualization by setting `draw` and `plot-spec` to be true respectively. If you want to do the similarity-grouped analysis described in the paper, set `draw` and `plot-spec` to be false. The bootstrap analysis for MassSpecGym retrieval task can be carried out by running `analysis/msg_bootstrap.py`.

### GLACIER
GLACIER is the first ms/ms machine learning model that predicts multi-breakpoint fragmentation process in single pass. It runs through the `ms-pred glacier` commands below.

*Install*: GLACIER needs no dgl, so install with the `gpu` extra (`uv sync --extra gpu`) or, for CPU only, the `cpu` extra (`uv sync --extra cpu`); see [Install & setup](#setup).

*Data*: after the [ICEBERG and GLACIER Processing](#iceberg-and-glacier-processing) steps, add spectral intensity to the MAGMa fragmentation trees with `run_scripts/glacier/add_inten.sh`.

We provide a [checkpoint](https://www.dropbox.com/scl/fo/r82eluc6qhm48h9b4xgze/AK_SVKXUOcJlGk8TnC6na9I?rlkey=c4upk39c21h6go4rbzxfmd9jo&st=ej5jyzdp&dl=0) of GLACIER trained on the MassSpecGym dataset.

To pretrain GLACIER (one Run per call, written to `results/glacier/<dataset>/<split>_seed<N>/` with the resolved `config.yaml`, `best.ckpt` and TensorBoard logs):

```sh
ms-pred glacier train --config configs/glacier/train_nist20.yaml --seed 1
```

The built-in defaults are the NIST20 settings used for the paper. A `--config` YAML holds only the values you change (keys are the option names with underscores, e.g. `hidden_size: 128`), and every setting is also a flag (`--hidden-size 128`, `--no-add-hs`); flags (and `MS_PRED_DATA_ROOT`) override the YAML. `--supported-adducts`, `--supported-instruments` and `--collision-energy-unit` (`ev` or `nce`, the unit of the collision energies in the labels) are required; they are saved in the checkpoint, and the shipped configs declare `ev` for MassSpecGym and NIST20. Data is read from `data/spec_datasets/<dataset>`; change the root with `--data-root` or `MS_PRED_DATA_ROOT`. An existing Run directory is an error unless you pass `--overwrite`. For debugging, use Lightning's `--fast-dev-run` or `--overfit-batches N`. Run `ms-pred glacier train --help` for all options.

To run Contrastive fine-tuning from a pretrained checkpoint (one Run per call, written to `results/glacier_finetune/<dataset>/<split>_seed<N>/`):

```sh
ms-pred glacier finetune --config configs/glacier/finetune_nist20.yaml --seed 1
```

`--checkpoint` (or `checkpoint:` in the YAML) is required and is recorded in the Run's `config.yaml`. Architecture, featurization and the supported adducts, instruments and collision energy unit come from the checkpoint; passing `--hidden-size` or similar is an error. Data, optimizer, trainer, decoy and contrastive settings are configured like for `glacier train`. Run `ms-pred glacier finetune --help` for all options.

To predict spectra with a GLACIER checkpoint for a labels TSV (`spec`, `smiles`, `ionization`, `collision_energies` and optional `instrument` columns):

```sh
ms-pred glacier predict --checkpoint best.ckpt --labels labels.tsv --save-dir results/my_glacier_preds
```

Run `ms-pred glacier predict --help` for all options. Prediction refuses adducts and instruments the checkpoint was not trained on, and a `--collision-energy-unit` (`ev` by default, or `nce`) other than the one it was trained with; checkpoints that declare no unit take `ev`. `ms-pred version` prints the package and model versions.

To rank candidate structures for spectra with a GLACIER checkpoint (the retrieval benchmark), pass a candidates TSV such as `data/spec_datasets/<dataset>/retrieval/cands_df_<split>_<k>.tsv` from the [Retrieval](#retrieval) data steps:

```sh
ms-pred glacier retrieve --checkpoint best.ckpt --dataset nist20 --candidates data/spec_datasets/nist20/retrieval/cands_df_split_1_50.tsv
```

This predicts every candidate into `<save-dir>/preds.hdf5`, then ranks each spectrum's candidates against its true spectrum (`<dataset>/subformulae/no_subform.hdf5`) with the entropy and cosine distances, writing `rerank_eval_entropy.yaml` and `rerank_eval_cos.yaml` (hit rates and each spectrum's rank of the true structure) plus grouped summary TSVs. `--save-dir` defaults to `retrieval_<dataset>_<candidates file stem>/` next to the checkpoint. Like prediction, retrieval refuses adducts and instruments the checkpoint was not trained on, and takes `--collision-energy-unit` (default `ev`) that must match the checkpoint's. Run `ms-pred glacier retrieve --help` for all options.

> You need two GPUs with at least 24GB RAM to train GLACIER (we used NVIDIA A5000 for development). 

On a Slurm cluster, `launcher_scripts/ms_pred_slurm.sh` wraps one `ms-pred` call; everything after the script name is passed to `ms-pred`:

```sh
mkdir -p logs
sbatch launcher_scripts/ms_pred_slurm.sh glacier train --config configs/glacier/train_nist20.yaml --seed 1
```

Edit its `#SBATCH` lines for your cluster. `launcher_scripts/glacier_seeds_splits.sh` is an example loop submitting one training job per seed and split.

### SCARF

SCARF models trained in two parts: a prefix tree generator and an intensity predictor. The pipeline for training and evaluating this model can be accessed in `run_scripts/scarf_model/`. The internal pipeline used to conduct experiments can be followed below:

1. *Train scarf model*: `run_scripts/scarf_model/01_run_scarf_gen_train.sh`
2. *Sweep number of prefixes to generate*: `run_scripts/scarf_model/02_sweep_scarf_gen_thresh.py`  
3. *Use model 1 to predict model 2 training set*: `run_scripts/scarf_model/03_scarf_gen_predict.sh`   
4. *Train intensity model*: `run_scripts/scarf_model/04_train_scarf_inten.sh`
5. *Make and evaluate intensity predictions*: `run_scripts/scarf_model/05_predict_form_inten.py`
6. *Run retrieval*: `run_scripts/scarf_model/06_run_retrieval.py`  
7. *Time scarf*: `run_scripts/scarf_model/07_time_scarf.py`  
8. *Export scarf forms* `run_scripts/scarf_model/08_export_forms.py`


Instead of running in batched pipeline model, individual gen training, inten
training, and predict calls can be  made using the following scripts respectively:

1. `python src/ms_pred/scarf_pred/train_gen.py`
2. `python src/ms_pred/scarf_pred/train_inten.py`
3. `python src/ms_pred/scarf_pred/predict_smis.py`

An additional notebook showcasing how to individually load models and make predictions can be found at `notebooks/scarf_2023_neurips/scarf_demo.ipynb`. 

We provide scripts showing how we conducted hyperparameter optimization as
well:

1. *Hyperopt scarf model*: `run_scripts/scarf_model/hyperopt_01_scarf.sh`  
2. *Hyperopt scarf inten model*: `run_scripts/scarf_model/02_sweep_scarf_gen_thresh.py`  


### FFN Spec 

Experiment pipeline utilized:  
1. *Train models*: `run_scripts/ffn_model/01_run_ffn_train.sh`
2. *Predict and eval*: `run_scripts/ffn_model/02_predict_ffn.py`
3. *Retrieval experiments*: `run_scripts/ffn_model/03_run_retrieval.py`
4. *Time ffn*: `run_scripts/ffn_model/04_time_ffn.py`

Hyperopt FFN: `run_scripts/ffn_model/hyperopt_01_ffn.sh`  


### Autoregressive baseline

Baseline used to show the effect of successively generating formula, rather
than decoding with SCARF. 

Experiment pipeline utilized:   
1. *Train models*: `run_scripts/autoregr_baseline/01_run_autoregr_train.sh`  
2. *Sweep model*: `run_scripts/autoregr_baseline/02_sweep_autoregr_thresh.py`  


Hyperparameter optimization: `run_scripts/autoregr_baseline/hyperopt_01_autoregr.sh`   

### GNN Spec 

Experiment pipeline:   

1. *Train models*: `run_scripts/gnn_model/01_run_gnn_train.sh`
2. *Predict and eval*: `run_scripts/gnn_model/02_predict_gnn.py`
3. *Retrieval experiments*: `run_scripts/gnn_model/03_run_retrieval.py`
4. *Time gnn*: `run_scripts/gnn_model/04_time_gnn.py`

Hyperopt GNN:  `run_scripts/gnn_model/hyperopt_01_gnn.sh`


### Massformer

Experiment pipeline:     
1. *Train models*: `run_scripts/massformer_model/01_run_massformer_train.sh`  
2. *Predict and eval*: `run_scripts/massformer_model/02_predict_massformer.py`  
3. *Retrieval experiments*: `run_scripts/massformer_model/03_run_retrieval.py`  
4. *Time massformer*: `run_scripts/massformer_model/04_time_massformer.py`   

Hyperopt Massformer: `run_scripts/massformer_model/hyperopt_01_massformer.sh`  


### 3DMolMS

We include a baseline implementation of 3DMolMS in which we utilize the same architecture as these authors. We note we do not include collision energy or machines as covariates for consistency with our other implemented models and data processing pipelines, which may affect performance. 

Experiment pipeline:   
1. *Train models*: `run_scripts/molnetms/01_run_ffn_train.sh`
2. *Predict and eval*: `run_scripts/molnetms/02_predict_ffn.py`
3. *Retrieval experiments*: `run_scripts/molnetms/03_run_retrieval.py`
4. *Time 3d mol ms*: `run_scripts/molnetms/04_time_molnetms.py`

Hyperopt 3DMolMS:  `run_scripts/molnetms/hyperopt_01_molnetms.sh`


### GrAFF-MS 

We include a baseline variation of GrAFF-MS in which we utilize a fixed formula vocabulary. We note we do not include collision energy or machines as covariates for consistency with our other implemented models and data processing pipelines, which may affect performance. In addition, because our data does not contain isotopic or varied adduct formula labels, we replace the marginal peak loss with a cosine similarity loss. Pleases see the [original paper](https://arxiv.org/abs/2301.11419) to better understand the release details.

Experiment pipeline:   
1. *Train models*: `run_scripts/graff_ms/01_run_ffn_train.sh`
2. *Predict and eval*: `run_scripts/graff_ms/02_predict_ffn.py`
3. *Retrieval experiments*: `run_scripts/graff_ms/03_run_retrieval.py`
4. *Time graff MS*: `run_scripts/graff_ms/04_time_graff_ms.py`

Hyperopt GrAFF-MS:  `run_scripts/graff_ms/hyperopt_01_graff_ms.sh`


### CFM-ID

CFM-ID 4.0 is a fragmentation-based MS/MS predictor, used here as a baseline. It is run, never trained, through its Docker image, so it needs no dgl or GPU: any install extra works (e.g. `uv sync --extra cpu`). Your user must be able to run `docker` without `sudo` (e.g. be in the `docker` group).

Pull the image:

```sh
docker pull wishartlab/cfmid:latest
```

Predict spectra for a labels TSV (`spec`, `smiles` and `ionization` columns, like GLACIER's):

```sh
ms-pred cfmid predict --labels data/spec_datasets/nist20/labels.tsv --save-dir results/cfmid_nist20 \
    --subset test_only --dataset nist20 --split split_1
```

- *Adducts*: `[M+H]+` and `[M-H]-` rows are predicted with CFM-ID's model for that adduct. Any other adduct fails the command, listing each with its row count; `--skip-unsupported` drops those rows with a warning instead.
- *Subset*: CFM-ID takes seconds to minutes per molecule, so predict only the fold you evaluate with `--subset test_only` (or `train_only`) plus `--dataset` and `--split`. The default `--subset none` predicts the whole labels file.
- *Outputs* in `--save-dir`: `preds.hdf5` (`--out-name`), a `PredSpecDB` like `ms-pred glacier predict`'s; `cfm_out/`, CFM-ID's raw output; `failed.tsv`, molecules CFM-ID gave no usable output for; `args.yaml`, the resolved options; and `cfmid_predict.log`, with progress and total wall time. CFM-ID runs once per unique (canonical SMILES, adduct). Every spec gets three entries, one per Energy level (10, 20 and 40 eV), whatever collision energies the labels file lists, with intensities normalized to max 1 and one fragment SMILES per peak.

Pin `--image` to a tag for reproducible results. Run `ms-pred cfmid predict --help` for all options.

To evaluate, bin the predictions into the file `analysis/spec_pred_eval.py` reads (dense 0.1 m/z bins up to m/z 1500, entries named after the labels `spec`):

```python
from ms_pred import common

src = common.PredSpecDB("results/cfmid_nist20/preds.hdf5", mode="r")
dst = common.PredSpecDB(
    "results/cfmid_nist20/binned_preds.hdf5", mode="w", has_probs=False, has_brokens=False,
    has_masses=False, has_masses_no_adduct=False, has_frag_form_vecs=False, has_frags=False, has_intens=True,
)
for name, _remark, spec in src.get_all_specs():
    for ms in spec.values():
        dst.write(name.removeprefix("pred_"), common.MassSpec(
            collision_energy=ms.collision_energy, root_canonical_smiles=ms.root_canonical_smiles,
            intens=ms.binned_spec,
        ))
dst.close()
```

then score them against the true spectra in `subformulae/no_subform.hdf5`:

```sh
python analysis/spec_pred_eval.py --dataset nist20 --formula-dir-name no_subform.hdf5 \
    --binned-pred-file results/cfmid_nist20/binned_preds.hdf5 --ce-match nearest
```

> CFM-ID's Energy levels (10, 20 and 40 eV) don't line up with the labeled collision energies of NIST20, CASMI or MassSpecGym spectra. The default `--ce-match exact` therefore scores almost nothing (see `num_unmatched` and `num_unscored` in the output YAML); CFM-ID can't be scored directly, only through CE matching ([#12](https://github.com/commons-research/ms-pred/issues/12)). `--ce-match nearest` pairs each labeled collision energy with the closest Energy level. Previously published CFM-ID numbers used a rank mapping instead (the low, middle and high labeled collision energies of each spectrum paired with the three Energy levels in order), which `--ce-match rank` applies ([#23](https://github.com/commons-research/ms-pred/issues/23)). The old pipeline also merged CFM-ID's peaks per formula and scored with `--max-peaks 100 --min-inten 0`, so its numbers can still differ.

### MetFrag

MetFrag is a learning-free fragmentation method that is used for ranking candidate molecules w.r.t. mass spectra. To run MetFrag in our retrieval benchmark setting:

Download [MetFrag command line tool](https://github.com/ipb-halle/MetFragRelaunched/releases). It should look like

```
MetFragCommandLine-X.X.X.jar  # We used 2.5.6 for benchmarking
```

Make prediction:
```

. run_scripts/metfrag/run_metfrag.py
. run_scripts/metfrag/process_metfrag.py

```

### Freq baselines

As an addiitonal baseline to compare to the generative portion of our scarf
(thread), we include frequency baselines for generating form subsets:

```

. run_scripts/freq_baseline/predict_freq.py
. run_scripts/freq_baseline/predict_rand.py

```


## Analysis <a name="analysis"></a>

Analysis scripts can be found in `analysis` for evaluating both formula
predictios `analysis/form_pred_eval.py` and spectra predictions
`analysis/spec_pred_eval.py`.

Additional analyses used for figure generation were conducted in `notebooks/`.

## Structural elucidation <a name="elucidation"></a>

Forward models could be applied for structural elucidation tasks with a set of candidate structures. An example workflow by taking all PubChem structures with the same chemical formula is shown in [``notebooks/iceberg_2025_biorxiv/iceberg_demo_pubchem_elucidation.ipynb``](notebooks/iceberg_2025_biorxiv/iceberg_demo_pubchem_elucidation.ipynb). In this example, ICEBERG predicts simulated spectra for all candidates, then all candidates are ranked based on their entropy similarities to the experimental spectrum.

## Citation <a name="citation"></a>

We ask any user of this repository to cite the following works based upon the portion of the repository used.

🏔️GLACIER: 
```
@article{wang2026glacier,
  title={GLACIER: Rethinking Mass Spectrum Prediction as an Object Detection Problem},
  author={Wang, Rui-Xi and Wang, Runzhong and Coley, Connor W},
  journal={Advances in neural information processing systems},
  year={2026}
}
```

🧊ICEBERG 2.0:

If you use ICEBERG from the `main` branch (including ICEBERG 2.1), cite the ICEBERG 2.0 paper below.

```
@article{wang2025neuralspec,
	author={Wang, Runzhong and Manjrekar, Mrunali and Mahjour, Babak and Avila-Pacheco, Julian and Provenzano, Joules and Reynolds, Erin and Lederbauer, Magdalena and Mashin, Eivgeni and Goldman, Samuel L. and Wang, Mingxun and Weng, Jing-Ke and Plata, Desir{\'e}e L. and Clish, Clary B. and Coley, Connor W.},
	title={Neural Spectral Prediction for Structure Elucidation with Tandem Mass Spectrometry},
	elocation-id = {2025.05.28.656653},
	year={2025},
	URL={https://www.biorxiv.org/content/early/2025/06/01/2025.05.28.656653},
	eprint={https://www.biorxiv.org/content/early/2025/06/01/2025.05.28.656653.full.pdf},
	journal={bioRxiv}
}
```

🏃‍MARASON:
```
@article{wang2025neuralgraph,
  title={Neural Graph Matching Improves Retrieval Augmented Generation in Molecular Machine Learning},
  author={Wang, Runzhong and Wang, Rui-Xi and Manjrekar, Mrunali and Coley, Connor W},
  journal={International Conference on Machine Learning},
  year={2025}
}
```

🧊ICEBERG 1.0:

If you use the legacy [`iceberg_1.0` branch](https://github.com/coleygroup/ms-pred/tree/iceberg_1.0), cite the ICEBERG 1.0 paper below.

```
@article{goldman2024generating,
  title={Generating molecular fragmentation graphs with autoregressive neural networks},
  author={Goldman, Samuel and Li, Janet and Coley, Connor W},
  journal={Analytical Chemistry},
  volume={96},
  number={8},
  pages={3419--3428},
  year={2024},
  publisher={ACS Publications}
}
```

🧣SCARF:
```
@article{goldman2023prefix,
  title={Prefix-tree decoding for predicting mass spectra from molecules},
  author={Goldman, Samuel and Bradshaw, John and Xin, Jiayi and Coley, Connor},
  journal={Advances in neural information processing systems},
  volume={36},
  pages={48548--48572},
  year={2023}
}
```

In addition, we utilize both the NEIMS approach for our binned FFN and GNN encoders, 3DMolMS, GRAFF-MS, Massformer, MAGMa for constructing formula labels, and CFM-ID as a baseline. We encourage considering the following additional citations:

1. Wei, Jennifer N., et al. "Rapid prediction of electron–ionization mass spectrometry using neural networks." ACS central science 5.4 (2019): 700-708.
2. Ridder, Lars, Justin JJ van der Hooft, and Stefan Verhoeven. "Automatic compound annotation from mass spectrometry data using MAGMa." Mass Spectrometry 3.Special_Issue_2 (2014): S0033-S0033.
3. Wang, Fei, et al. "CFM-ID 4.0: more accurate ESI-MS/MS spectral prediction and compound identification." Analytical chemistry 93.34 (2021): 11692-11700.
4. Hong, Yuhui, et al. "3DMolMS: Prediction of Tandem Mass Spectra from Three Dimensional Molecular Conformations." bioRxiv (2023): 2023-03.
5. Murphy, Michael, et al. "Efficiently predicting high resolution mass spectra with graph neural networks." arXiv preprint arXiv:2301.11419 (2023).
6. Young, Adamo, Bo Wang, and Hannes Röst. "MassFormer: Tandem mass spectrum prediction with graph transformers." arXiv preprint arXiv:2111.04824 (2021). 
