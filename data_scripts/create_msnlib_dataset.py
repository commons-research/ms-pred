#!/usr/bin/env python3
"""Build a GLACIER dataset (labels, MCES split, filter counts) from the MSnLib MS2 table.

Writes ``<data-root>/<dataset>/`` with

* ``labels.tsv``: one row per kept spectrum, keyed by the MSnLib identifier, in GLACIER's labels
  columns plus ``polarity`` and ``sub_library`` for evaluation breakdowns;
* ``spec_files.hdf5``: one ``<spec>.ms`` text entry per label row (peaks as in the table, ``>collision <NCE> eV``
  with the NCE as recorded), in the format MAGMA reads (``run_magma.py --spectra-dir``);
* ``splits/<split-name>.tsv``: the MCES split in GLACIER's ``spec`` / ``Fold_0`` format;
* ``filter_counts.tsv``: spectra and molecules each filter removed;
* ``<split-name>_fold_report.tsv``: molecules, spectra and clusters per fold, and the largest cluster's share.

``labels.tsv``, ``filter_counts.tsv`` and ``spec_files.hdf5`` are written before the MCES step, so MAGMA can
start while it runs; the split and the fold report are written last.

Spectrum filters: ``SINGLE_BEST_SCAN`` spectra, plus ``SINGLE_SCAN`` ones in sub-libraries
(``description``) that have no ``SINGLE_BEST_SCAN``; chimeric-quality status ``PASSED`` only;
``[M+FA]-`` is stored as ``[M+CHO2]-`` and ``[M-H2O]+`` and ``[M]-`` are dropped.

A molecule is the first block of its InChIKey. Pairs of molecules closer than MCES distance 10 (myopic
MCES) are joined, single-linkage clusters are the connected components, and whole clusters are
assigned to train/val/test as in MassSpecGym (Bushuiev et al., NeurIPS 2024 D&B, SI 2.5): stratified on each
molecule's adducts, polarity and number of NCEs, rebalanced towards 80/10/10 by molecules, the largest cluster
always in train. MCES pairs (``mces_close_pairs``) and fold assignment (``assign_folds``)
are separate functions so either can be replaced.

MCES scales to the full library by splitting the upper triangle of molecule pairs into blocks (pairs
between two chunks of ``--block-size`` molecules), computed by ``--workers`` processes. Every finished
block is written atomically to ``<dataset>/mces_blocks/`` with the sparse list of its pairs closer than
the threshold. An interrupted build resumes by rerunning the same command: the early outputs are written
again identically and the blocks already there are skipped (they are refused if the molecules, block size,
threshold or time limit changed, unless ``--overwrite`` discards them). A rerun is refused only once the
split exists; ``--overwrite`` then rebuilds it from the kept blocks. ``--sample-pairs N`` only times
N random pairs and prints the pairs per second and the extrapolated wall time of the full run; it writes
nothing.

``--pair-time-limit`` bounds the solver time of one pair. A pair that hits it is treated conservatively:
it is kept as a close pair (it may merge clusters, never split them), so the cross-fold guarantee holds.
"""
import argparse
import hashlib
import json
import math
import multiprocessing
import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

MCES_THRESHOLD = 10
DEFAULT_BLOCK_SIZE = 256
DEFAULT_PAIR_TIME_LIMIT = 60.0
BLOCKS_DIRNAME = "mces_blocks"
FOLD_PROPORTIONS = {"train": 0.8, "val": 0.1, "test": 0.1}
KEPT_SPECTYPES = ("SINGLE_BEST_SCAN", "SINGLE_SCAN")
ADDUCT_MAP = {"[M+FA]-": "[M+CHO2]-"}
DROPPED_ADDUCTS = ("[M-H2O]+", "[M]-")
REQUIRED_COLUMNS = ("identifier", "smiles", "inchikey", "formula", "precursor_mz", "adduct", "collision_energy",
                    "ionmode", "spectype", "description", "quality_chimeric")


def get_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("ms2_table", type=Path, help="MSnLib MS2 table (.parquet, or tab-separated text).")
    parser.add_argument("--dataset", default="msnlib", help="Dataset directory name under --data-root.")
    parser.add_argument("--data-root", type=Path, default=Path("data/spec_datasets"))
    parser.add_argument("--split-name", default=f"mces{MCES_THRESHOLD}", help="Split file name, without .tsv.")
    parser.add_argument("--seed", type=int, default=0, help="Seed of the cluster-to-fold assignment.")
    parser.add_argument("--overwrite", action="store_true",
                        help="Rebuild a dataset whose split already exists, and discard persisted MCES blocks "
                             "computed for other molecules or settings. Blocks of the same input are kept.")
    parser.add_argument("--workers", type=int, default=available_cores(),
                        help="MCES worker processes (default: all cores available to this process).")
    parser.add_argument("--block-size", type=int, default=DEFAULT_BLOCK_SIZE,
                        help="Molecules per chunk: a block holds the pairs between two chunks.")
    parser.add_argument("--pair-time-limit", type=float, default=DEFAULT_PAIR_TIME_LIMIT,
                        help="Solver seconds allowed per pair; 0 disables. A pair hitting it is kept as a close pair.")
    parser.add_argument("--sample-pairs", type=int, default=None, metavar="N",
                        help="Time N random pairs, print pairs/s and the extrapolated wall time of the full MCES "
                             "computation, and exit without writing anything.")
    return parser.parse_args(argv)


def read_table(path: Path) -> pd.DataFrame:
    if path.suffix == ".parquet":
        df = pd.read_parquet(path)
    else:
        df = pd.read_csv(path, sep="\t", dtype={"collision_energy": str})
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise SystemExit(f"{path} lacks the MSnLib columns {missing}")
    return df


def molecule_keys(df: pd.DataFrame) -> pd.Series:
    """2D molecule identity: the InChIKey first block, from RDKit when the table has none."""
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
    keys = df["inchikey"].astype("string").str.split("-").str[0]
    missing = keys.isna() | (keys == "")
    if missing.any():
        def derive(smiles):
            mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
            return Chem.MolToInchiKey(mol).split("-")[0] if mol is not None else pd.NA

        keys = keys.copy()
        keys[missing] = df.loc[missing, "smiles"].map(derive)
    return keys


def representative_smiles(df: pd.DataFrame) -> pd.Series:
    """One SMILES per molecule key: the smallest (sorted) SMILES RDKit parses; molecules with none are absent."""
    from rdkit import Chem

    reps = {}
    for key, smiles in df.groupby("molecule")["smiles"]:
        for smi in sorted(set(smiles.dropna())):
            if Chem.MolFromSmiles(smi) is not None:
                reps[key] = smi
                break
    return pd.Series(reps, dtype=object)


def filter_spectra(df: pd.DataFrame):
    """Apply the spectrum filters; return the kept rows and the filter-count table."""
    df = df.copy()
    df["molecule"] = molecule_keys(df)
    steps = [("input", len(df), df["molecule"].nunique())]

    # SINGLE_SCAN stands in only where the sub-library (in the whole table) has no SINGLE_BEST_SCAN.
    best_scan_libs = set(df.loc[df["spectype"] == "SINGLE_BEST_SCAN", "description"].dropna())
    keep = (df["spectype"] == "SINGLE_BEST_SCAN") | (
        (df["spectype"] == "SINGLE_SCAN") & ~df["description"].isin(best_scan_libs) & df["description"].notna())
    stages = [("spectrum_type", keep)]
    stages.append(("chimeric_quality", df["quality_chimeric"] == "PASSED"))
    stages.append(("adduct", ~df["adduct"].isin(DROPPED_ADDUCTS)))
    stages.append(("structure", df["molecule"].notna()))

    kept = df
    for name, mask in stages:
        kept = kept[mask.loc[kept.index]]
        if name == "structure":
            reps = representative_smiles(kept[kept["molecule"].notna()])
            kept = kept[kept["molecule"].isin(reps.index)].assign(smiles=lambda d: d["molecule"].map(reps))
        steps.append((name, len(kept), kept["molecule"].nunique()))

    rows = []
    for (_, prev_spectra, prev_molecules), (name, spectra, molecules) in zip(steps, steps[1:]):
        rows.append(dict(step=name, spectra_removed=prev_spectra - spectra, molecules_removed=prev_molecules - molecules,
                         spectra_kept=spectra, molecules_kept=molecules))
    counts = pd.DataFrame([dict(step="input", spectra_removed=0, molecules_removed=0,
                                spectra_kept=steps[0][1], molecules_kept=steps[0][2]), *rows])
    return kept.reset_index(drop=True), counts


def available_cores() -> int:
    return len(os.sched_getaffinity(0))


# ---- MCES -------------------------------------------------------------------------------------------------------
#
# Per pair the work is: a vectorised bound on the total bond weight (the distance is at least the difference of
# the two molecules' summed bond weights), then myopic MCES's own lower bounds (always_stronger_bound off, as in
# MassSpecGym) and, only for pairs those cannot discard, the ILP. Molecules are parsed and turned into graphs once
# per block, not once per pair, and the solver is loaded once per worker.

_WORKER = {}


def _init_worker(smiles, threshold, solver_options, block_size):
    from myopic_mces.filter_MCES import HAS_CPP

    from ms_pred.common.mces_utils import load_mces_solver

    _, solver = load_mces_solver()
    _WORKER.update(smiles=smiles, threshold=threshold, solver=solver, solver_options=solver_options,
                   block_size=block_size, use_cpp=HAS_CPP)


def mces_solver_options(time_limit: float):
    """Solver options and the solver; the time limit is dropped, with a note, for solvers that cannot honour it."""
    from myopic_mces.MCES_ILP import TIME_LIMIT_SOLVERS

    from ms_pred.common.mces_utils import load_mces_solver

    _, solver = load_mces_solver()
    options = dict(msg=0)
    if time_limit and time_limit > 0:
        if solver in TIME_LIMIT_SOLVERS:
            options["timeLimit"] = time_limit
        else:
            print(f"Solver {solver} has no time limit support: --pair-time-limit is ignored.")
    return solver, options


def _graphs(indices):
    """``{index: (graph, total bond weight)}``, each molecule parsed and converted once."""
    from myopic_mces.graph import construct_graph
    from rdkit import Chem

    graphs = {}
    for i in indices:
        graph = construct_graph(Chem.MolFromSmiles(_WORKER["smiles"][i]), save_mol=_WORKER["use_cpp"])
        graphs[i] = (graph, sum(w for _, _, w in graph.edges(data="weight")))
    return graphs


def _close_pair(graph_a, graph_b):
    """``(is_close, timed_out)`` for one pair of graphs: closer than the threshold, conservatively on a timeout."""
    from myopic_mces.filter_MCES import ComputationMode, apply_CPP_filter, apply_filter
    from myopic_mces.MCES_ILP import MCES_ILP

    threshold = _WORKER["threshold"]
    bound_fn = apply_CPP_filter if _WORKER["use_cpp"] else apply_filter
    bound, _ = bound_fn(graph_a, graph_b, threshold, always_stronger_bound=False)
    if bound > threshold:
        return False, False
    distance, mode = MCES_ILP(graph_a, graph_b, threshold, _WORKER["solver"],
                              solver_options=dict(_WORKER["solver_options"]))
    if mode in (ComputationMode.TIMEOUT_ILP_UNPROVEN.value, ComputationMode.TIMEOUT_BOUND.value):
        return True, True
    return distance < threshold, False


def _chunk_bounds(chunk, num_molecules, block_size):
    return chunk * block_size, min((chunk + 1) * block_size, num_molecules)


def _compute_block(block):
    """Close pairs of one block ``(a, b)``: the upper-triangle pairs between chunks ``a`` and ``b``."""
    from rdkit import Chem

    a, b = block
    smiles, threshold, block_size = _WORKER["smiles"], _WORKER["threshold"], _WORKER["block_size"]
    lo_a, hi_a = _chunk_bounds(a, len(smiles), block_size)
    lo_b, hi_b = _chunk_bounds(b, len(smiles), block_size)
    rows, cols = np.meshgrid(np.arange(lo_a, hi_a), np.arange(lo_b, hi_b), indexing="ij")
    rows, cols = rows.ravel(), cols.ravel()
    upper = rows < cols
    rows, cols = rows[upper], cols[upper]

    def bond_weights(lo, hi):
        mols = (Chem.MolFromSmiles(smiles[i]) for i in range(lo, hi))
        return np.array([sum(bond.GetBondTypeAsDouble() for bond in mol.GetBonds()) for mol in mols])

    # MCES distance >= |total bond weight difference|: pairs at or above the threshold can never be close.
    weights_a = bond_weights(lo_a, hi_a)
    weights_b = weights_a if b == a else bond_weights(lo_b, hi_b)
    candidate = np.abs(weights_a[rows - lo_a] - weights_b[cols - lo_b]) < threshold
    rows, cols = rows[candidate], cols[candidate]

    graphs = _graphs({*rows.tolist(), *cols.tolist()})
    close, timed_out = [], 0
    for i, j in zip(rows.tolist(), cols.tolist()):
        try:
            is_close, hit_limit = _close_pair(graphs[i][0], graphs[j][0])
        except Exception as exc:
            raise RuntimeError(f"MCES failed for {smiles[i]} and {smiles[j]}: {exc}") from exc
        if is_close:
            close.append((i, j))
        timed_out += hit_limit
    return block, np.array(close, dtype=np.int64).reshape(-1, 2), timed_out, os.getpid()


def _time_pairs(pairs):
    """Solve ``pairs`` and return ``(close, timed_out, seconds)``; graph construction is not timed."""
    graphs = _graphs({i for pair in pairs for i in pair})
    threshold = _WORKER["threshold"]
    close = timed_out = 0
    start = time.perf_counter()
    for i, j in pairs:
        (graph_i, weight_i), (graph_j, weight_j) = graphs[i], graphs[j]
        if abs(weight_i - weight_j) >= threshold:
            continue
        is_close, hit_limit = _close_pair(graph_i, graph_j)
        close += is_close
        timed_out += hit_limit
    return close, timed_out, time.perf_counter() - start


def _pool(workers, smiles, threshold, solver_options, block_size):
    return multiprocessing.Pool(workers, _init_worker, (smiles, threshold, solver_options, block_size))


def _blocks(num_molecules, block_size):
    chunks = math.ceil(num_molecules / block_size)
    return [(a, b) for a in range(chunks) for b in range(a, chunks)]


def _block_path(blocks_dir: Path, block) -> Path:
    return blocks_dir / f"{block[0]:05d}_{block[1]:05d}.npz"


def _save_block(blocks_dir: Path, block, pairs, timed_out, pid):
    """Write one finished block atomically: a reader sees the whole block or none of it."""
    final = _block_path(blocks_dir, block)
    partial = final.with_name(f".{final.name}.partial")
    with open(partial, "wb") as f:
        np.savez(f, pairs=pairs, timed_out=timed_out, worker_pid=pid)
        f.flush()
        os.fsync(f.fileno())
    os.replace(partial, final)


def _prepare_blocks_dir(blocks_dir: Path, fingerprint: dict, discard_stale: bool):
    """Create ``blocks_dir``; keep its blocks only when they were computed for this very input and settings."""
    manifest = blocks_dir / "manifest.json"
    if blocks_dir.exists() and (not manifest.exists() or json.loads(manifest.read_text()) != fingerprint):
        if not discard_stale:
            raise SystemExit(f"{blocks_dir} holds MCES blocks of other molecules or settings; "
                             "pass --overwrite to discard them.")
        for stale in blocks_dir.iterdir():
            stale.unlink()
    blocks_dir.mkdir(parents=True, exist_ok=True)
    for partial in blocks_dir.glob(".*.partial"):
        partial.unlink()
    if not manifest.exists():
        partial = blocks_dir / ".manifest.json.partial"
        partial.write_text(json.dumps(fingerprint))
        os.replace(partial, manifest)


def mces_close_pairs(smiles, blocks_dir: Path, workers: int = 1, block_size: int = DEFAULT_BLOCK_SIZE,
                     threshold: int = MCES_THRESHOLD, time_limit: float = DEFAULT_PAIR_TIME_LIMIT,
                     discard_stale: bool = False) -> np.ndarray:
    """Pairs ``(i, j)``, ``i < j``, of ``smiles`` whose myopic MCES distance is below ``threshold``.

    The upper triangle is cut into blocks (see ``_blocks``) computed by ``workers`` processes; each finished
    block is persisted in ``blocks_dir`` and skipped by later calls. A pair that exceeds ``time_limit`` seconds in
    the solver counts as close.
    """
    smiles = list(smiles)
    solver, solver_options = mces_solver_options(time_limit)
    fingerprint = dict(threshold=threshold, block_size=block_size, solver=solver, time_limit=solver_options.get("timeLimit"),
                       smiles=hashlib.sha256("\n".join(smiles).encode()).hexdigest(), molecules=len(smiles))
    _prepare_blocks_dir(blocks_dir, fingerprint, discard_stale)

    blocks = _blocks(len(smiles), block_size)
    pending = [block for block in blocks if not _block_path(blocks_dir, block).exists()]
    print(f"MCES: {len(blocks)} blocks of up to {block_size}x{block_size} molecules, {len(blocks) - len(pending)} "
          f"already computed, {len(pending)} to compute")
    if pending:
        workers = max(1, min(workers, len(pending)))
        start = time.perf_counter()
        report_every = max(1, len(pending) // 20)
        with _pool(workers, smiles, threshold, solver_options, block_size) as pool:
            for done, (block, pairs, timed_out, pid) in enumerate(pool.imap_unordered(_compute_block, pending), 1):
                _save_block(blocks_dir, block, pairs, timed_out, pid)
                if done % report_every == 0 or done == len(pending):
                    print(f"MCES: {done}/{len(pending)} blocks done on {workers} workers, "
                          f"{time.perf_counter() - start:.0f} s", flush=True)

    all_pairs, timed_out = [], 0
    for block in blocks:
        with np.load(_block_path(blocks_dir, block)) as data:
            all_pairs.append(data["pairs"])
            timed_out += int(data["timed_out"])
    if timed_out:
        print(f"MCES: {timed_out} pairs hit --pair-time-limit and were kept as close pairs")
    return np.concatenate(all_pairs).reshape(-1, 2) if all_pairs else np.zeros((0, 2), dtype=np.int64)


def format_duration(seconds: float) -> str:
    seconds = int(round(seconds))
    days, rest = divmod(seconds, 86400)
    hours, rest = divmod(rest, 3600)
    minutes, seconds = divmod(rest, 60)
    parts = [f"{value} {unit}" for value, unit in ((days, "d"), (hours, "h"), (minutes, "min")) if value]
    return " ".join(parts + [f"{seconds} s"]) if seconds or not parts else " ".join(parts)


def sample_mces(smiles, num_pairs: int, workers: int, seed: int, threshold: int = MCES_THRESHOLD,
                time_limit: float = DEFAULT_PAIR_TIME_LIMIT):
    """Time ``num_pairs`` random pairs on ``workers`` processes and print the extrapolated full runtime."""
    smiles = list(smiles)
    num_molecules = len(smiles)
    total_pairs = num_molecules * (num_molecules - 1) // 2
    if total_pairs == 0:
        raise SystemExit("Fewer than two molecules: nothing to sample.")
    _, solver_options = mces_solver_options(time_limit)
    rng = np.random.default_rng(seed)
    first = rng.integers(0, num_molecules, num_pairs)
    second = (first + rng.integers(1, num_molecules, num_pairs)) % num_molecules
    pairs = [(int(min(i, j)), int(max(i, j))) for i, j in zip(first, second)]

    workers = max(1, min(workers, num_pairs))
    chunks = [pairs[k::workers * 4] for k in range(workers * 4)]
    start = time.perf_counter()
    with _pool(workers, smiles, threshold, solver_options, DEFAULT_BLOCK_SIZE) as pool:
        results = pool.map(_time_pairs, [chunk for chunk in chunks if chunk], chunksize=1)
    wall = time.perf_counter() - start
    close = sum(r[0] for r in results)
    timed_out = sum(r[1] for r in results)
    busy = sum(r[2] for r in results)  # solver time summed over workers, excluding startup and graph building
    pairs_per_second = num_pairs * workers / busy if busy > 0 else float("inf")
    estimate = total_pairs / pairs_per_second
    print(f"MCES sample: {num_pairs} random pairs on {workers} cores: {pairs_per_second:.1f} pairs/s "
          f"({pairs_per_second / workers:.2f} per core, {wall:.1f} s wall including startup), "
          f"{close} closer than {threshold}, {timed_out} timed out")
    print(f"Full run: {total_pairs} pairs over {num_molecules} molecules, estimated wall time "
          f"{format_duration(estimate)} on {workers} cores")


def single_linkage_clusters(num_molecules: int, pairs: np.ndarray) -> np.ndarray:
    """Cluster id per molecule: connected components of the graph whose edges are ``pairs``.

    Ids are the lowest molecule index of the component.
    """
    parent = np.arange(num_molecules)

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i, j in pairs:
        root_i, root_j = find(i), find(j)
        if root_i != root_j:
            parent[max(root_i, root_j)] = min(root_i, root_j)
    return np.array([find(x) for x in range(num_molecules)])


def molecule_strata(labels: pd.DataFrame, molecules: pd.Series) -> np.ndarray:
    """Stratification label per molecule: its adducts, polarities and number of distinct NCEs, joined."""
    grouped = labels.groupby("inchikey")
    adducts = grouped["ionization"].agg(lambda v: "|".join(sorted(set(v))))
    polarities = grouped["polarity"].agg(lambda v: "|".join(sorted(set(v))))
    n_nces = grouped["collision_energies"].nunique()
    strata = adducts + "/" + polarities + "/" + n_nces.astype(str)
    return strata.loc[molecules].to_numpy()


def assign_folds(clusters: np.ndarray, strata: np.ndarray, seed: int) -> np.ndarray:
    """Fold name per molecule from its cluster id and stratum: whole clusters go to train/val/test.

    Follows MassSpecGym (Bushuiev et al., NeurIPS 2024 D&B, SI 2.5). The largest cluster is put in train.
    The other clusters are the groups of a seeded ``StratifiedGroupKFold`` over the molecules' strata;
    two of its folds become test and val and the rest train. Its fold count is chosen so each fold holds
    about the val/test share of all molecules (10 with no large cluster, fewer when the largest cluster
    takes a big share, at least 3). Random val/test clusters then move to train while that brings the
    fold's molecule share closer to its 80/10/10 target. With fewer than 3 other clusters, there is no
    stratified split to make: one other cluster is val, two are val and test.
    """
    from sklearn.model_selection import StratifiedGroupKFold

    ids, sizes = np.unique(clusters, return_counts=True)
    size_of = dict(zip(ids.tolist(), sizes.tolist()))
    largest = ids[np.argmax(sizes)]
    rng = np.random.default_rng(seed)

    other = np.flatnonzero(clusters != largest)
    fold_of = {largest.item(): "train"}
    if len(ids) == 2:
        fold_of[ids[ids != largest][0].item()] = "val"
    elif len(ids) > 2:
        share = len(other) / len(clusters)
        n_splits = min(max(round(share / FOLD_PROPORTIONS["val"]), 3), 10, len(ids) - 1)
        y = pd.factorize(strata[other])[0]
        if np.bincount(y).max() < n_splits:  # no stratum is large enough to stratify on
            y = np.zeros_like(y)
        splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)  # strata rarer than n_splits are expected
            sgkf_folds = np.empty(len(other), dtype=int)
            for k, (_, held_out) in enumerate(splitter.split(np.zeros(len(other)), y, clusters[other])):
                sgkf_folds[held_out] = k
        roles = {int(k): fold for k, fold in zip(rng.permutation(n_splits), ("test", "val"))}
        for cluster, k in zip(clusters[other], sgkf_folds):
            fold_of[cluster.item()] = roles.get(int(k), "train")

        # Move random val/test clusters to train while that brings the fold closer to its target share.
        for fold in ("val", "test"):
            target = FOLD_PROPORTIONS[fold] * len(clusters)
            members = [c for c, f in fold_of.items() if f == fold]
            taken = sum(size_of[c] for c in members)
            for c in rng.permutation(members):
                if abs(taken - size_of[c.item()] - target) < abs(taken - target):
                    fold_of[c.item()] = "train"
                    taken -= size_of[c.item()]
    return np.array([fold_of[c] for c in clusters.tolist()])


def fold_report(molecules: pd.DataFrame) -> pd.DataFrame:
    """Per-fold molecules, spectra and clusters; ``molecules`` has ``fold``, ``cluster`` and ``spectra`` columns."""
    n_molecules, n_spectra = len(molecules), molecules["spectra"].sum()
    largest_share = molecules["cluster"].value_counts().max() / n_molecules
    rows = []
    for fold in (*FOLD_PROPORTIONS, "all"):
        part = molecules if fold == "all" else molecules[molecules["fold"] == fold]
        rows.append(dict(fold=fold, molecules=len(part), molecule_share=len(part) / n_molecules,
                         spectra=int(part["spectra"].sum()), spectra_share=part["spectra"].sum() / n_spectra,
                         clusters=part["cluster"].nunique(), largest_cluster_share=largest_share))
    return pd.DataFrame(rows)


def build_labels(kept: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({
        "dataset": "MSnLib",
        "spec": kept["identifier"],
        "ionization": kept["adduct"].replace(ADDUCT_MAP),
        "formula": kept["formula"],
        "smiles": kept["smiles"],
        "inchikey": kept["molecule"],
        "instrument": "Orbitrap",
        "collision_energies": kept["collision_energy"].map(lambda ce: str([str(ce).strip()])),
        "precursor": kept["precursor_mz"],
        "polarity": kept["ionmode"],
        "sub_library": kept["description"],
    })


def spectrum_text(label, mzs, intensities, nce) -> str:
    """One spectrum in the repository's ``.ms`` text format (as ``create_msg_simulation_dataset.py`` writes it).

    ``mzs`` and ``intensities`` are the table's comma-separated strings; the collision energy is the NCE as
    recorded, in the ``>collision <nce> eV`` header MAGMA reads.
    """
    mzs = [float(v) for v in str(mzs).split(",")]
    intensities = [float(v) for v in str(intensities).split(",")]
    if len(mzs) != len(intensities) or not mzs:
        raise ValueError(f"Invalid peak array lengths for {label.spec}")
    if not all(math.isfinite(v) and v >= 0 for v in mzs + intensities):
        raise ValueError(f"Nonfinite or negative peaks for {label.spec}")
    metadata = {
        "compound": label.spec, "formula": label.formula, "parentmass": label.precursor,
        "ionization": label.ionization, "InChiKey": label.inchikey, "smiles": label.smiles,
        "instrumentation": label.instrument,
    }
    header = "\n".join(f"#{key} {value}" for key, value in metadata.items())
    peaks = "\n".join(f"{mz} {intensity}" for mz, intensity in zip(mzs, intensities))
    return f"{header}\n\n>collision {str(nce).strip()} eV\n{peaks}\n"


def write_spec_files(path: Path, labels: pd.DataFrame, kept: pd.DataFrame):
    """Write ``<spec>.ms`` text entries, one per label row, in the HDF5 layout MAGMA and the other builders read."""
    import h5py

    with h5py.File(path, "w") as h5:
        for label, mzs, intensities, nce in zip(labels.itertuples(index=False), kept["mzs"], kept["intensities"],
                                                kept["collision_energy"]):
            dataset = h5.create_dataset(f"{label.spec}.ms", (1,), dtype=h5py.string_dtype("utf-8"))
            dataset[0] = spectrum_text(label, mzs, intensities, nce)


def write_atomically(path: Path, write):
    """``write(partial_path)`` then move the result to ``path``: readers see the old or the new file, never half."""
    partial = path.with_name(f".{path.name}.partial")
    write(partial)
    os.replace(partial, path)


def main(argv=None):
    args = get_args(argv)
    out = args.data_root / args.dataset
    labels_path = out / "labels.tsv"
    split_path = out / "splits" / f"{args.split_name}.tsv"
    if not args.overwrite and split_path.exists():
        raise SystemExit(f"{split_path} already exists; pass --overwrite to rebuild it.")

    kept, counts = filter_spectra(read_table(args.ms2_table))
    labels = build_labels(kept)

    molecules = labels.drop_duplicates("inchikey").sort_values("inchikey").reset_index(drop=True)
    if args.sample_pairs is not None:
        print(counts.to_string(index=False))
        sample_mces(molecules["smiles"].tolist(), args.sample_pairs, args.workers, args.seed,
                    time_limit=args.pair_time_limit)
        return

    # Everything the MCES split does not need is written first, so MAGMA can start while MCES runs. A rerun of an
    # interrupted build writes these again, identically.
    out.mkdir(parents=True, exist_ok=True)
    write_atomically(labels_path, lambda path: labels.to_csv(path, sep="\t", index=False))
    write_atomically(out / "filter_counts.tsv", lambda path: counts.to_csv(path, sep="\t", index=False))
    write_atomically(out / "spec_files.hdf5", lambda path: write_spec_files(path, labels, kept))
    print(f"Wrote {labels_path}, {out / 'filter_counts.tsv'} and {out / 'spec_files.hdf5'}", flush=True)

    pairs = mces_close_pairs(molecules["smiles"].tolist(), out / BLOCKS_DIRNAME, workers=args.workers,
                             block_size=args.block_size, time_limit=args.pair_time_limit,
                             discard_stale=args.overwrite)
    molecules["cluster"] = single_linkage_clusters(len(molecules), pairs)
    molecules["fold"] = assign_folds(molecules["cluster"].to_numpy(), molecule_strata(labels, molecules["inchikey"]),
                                     args.seed)
    molecules["spectra"] = molecules["inchikey"].map(labels["inchikey"].value_counts())
    molecule_fold = dict(zip(molecules["inchikey"], molecules["fold"]))
    report = fold_report(molecules)
    split = pd.DataFrame({"spec": labels["spec"], "Fold_0": labels["inchikey"].map(molecule_fold)})

    (out / "splits").mkdir(parents=True, exist_ok=True)
    write_atomically(split_path, lambda path: split.to_csv(path, sep="\t", index=False))
    report_path = out / f"{args.split_name}_fold_report.tsv"
    write_atomically(report_path, lambda path: report.to_csv(path, sep="\t", index=False))

    print(counts.to_string(index=False))
    print(f"{len(molecules)} molecules in {report.loc[report['fold'] == 'all', 'clusters'].item()} MCES clusters "
          f"(distance < {MCES_THRESHOLD}); largest cluster {report['largest_cluster_share'].iloc[0]:.1%} of molecules")
    print(report.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print(f"Wrote {split_path} and {report_path}")


if __name__ == "__main__":
    sys.exit(main())
