"""CFM-ID prediction behind ``ms-pred cfmid predict``.

CFM-ID 4.0 runs in its official Docker image, once per unique (canonical SMILES, adduct). Its raw
output stays in ``<save-dir>/cfm_out/``; every labels ``spec`` is then written to a ``PredSpecDB``
three times, once per Energy level.
"""
import logging
import os
import shlex
import shutil
import subprocess
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import yaml
from rdkit import Chem

import ms_pred.common as common
from ms_pred.labels_subset import select_subset

ENERGY_LEVELS = {"energy0": 10.0, "energy1": 20.0, "energy2": 40.0}  # CFM-ID block -> collision energy (eV)
PARAM_DIRS = {  # adduct -> CFM-ID model inside the image
    "[M+H]+": "/trained_models_cfmid4.0/[M+H]+",
    "[M-H]-": "/trained_models_cfmid4.0/[M-H]-",
}
_CONTAINER_OUT = "/cfm_out"


class CfmidError(Exception):
    """CFM-ID cannot run: Docker or the image is unavailable, or the labels hold adducts CFM-ID can't predict."""


@dataclass(frozen=True)
class MoleculeGroup:
    """One CFM-ID run: a canonical SMILES and adduct, the labels specs that share it, and its output name."""

    mol_id: str
    smiles: str
    adduct: str
    specs: tuple[str, ...]


def check_docker(image: str) -> None:
    """Raise :class:`CfmidError` unless ``docker`` is installed, its daemon answers and ``image`` is pulled."""
    if shutil.which("docker") is None:
        raise CfmidError("Docker is not installed: no `docker` command on PATH.")
    info = subprocess.run(["docker", "info"], capture_output=True, text=True)
    if info.returncode != 0:
        raise CfmidError(f"Cannot reach the Docker daemon (is it running, and are you in the docker group?):\n"
                         f"{info.stderr.strip()}")
    inspect = subprocess.run(["docker", "image", "inspect", image], capture_output=True, text=True)
    if inspect.returncode != 0:
        raise CfmidError(f"Docker image {image} is not available locally; run `docker pull {image}`.")


def group_labels(labels: pd.DataFrame, skip_unsupported: bool) -> list[MoleculeGroup]:
    """Group labels rows by (canonical SMILES, adduct); rows rdkit can't parse are dropped with a warning.

    Rows whose adduct has no CFM-ID model raise :class:`CfmidError`, or are dropped with a warning
    if ``skip_unsupported``.
    """
    supported = labels["ionization"].isin(PARAM_DIRS)
    unsupported = labels.loc[~supported, "ionization"].value_counts(dropna=False)  # an empty cell is unsupported too
    if len(unsupported):
        counts = ", ".join(f"{adduct} ({n} rows)" for adduct, n in unsupported.items())
        if not skip_unsupported:
            raise CfmidError(f"CFM-ID cannot predict adducts: {counts}. Supported: {', '.join(PARAM_DIRS)}. "
                             f"Pass --skip-unsupported to drop these rows.")
        logging.warning("Skipping rows with adducts CFM-ID cannot predict: %s", counts)
        labels = labels[supported]
    specs_by_key: dict[tuple[str, str], list[str]] = {}
    for spec, smiles, adduct in labels[["spec", "smiles", "ionization"]].itertuples(index=False):
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            logging.warning("Skipping spec %s: rdkit cannot parse SMILES %s", spec, smiles)
            continue
        specs_by_key.setdefault((Chem.MolToSmiles(mol), adduct), []).append(spec)
    return [MoleculeGroup(f"mol{i}", smiles, adduct, tuple(specs))
            for i, ((smiles, adduct), specs) in enumerate(specs_by_key.items())]


def run_cfmid(groups: list[MoleculeGroup], cfm_out: Path, image: str, num_workers: int, prob_thresh: float) -> None:
    """Predict every group with ``num_workers`` parallel ``cfm-predict`` processes in one container.

    Writes ``<mol_id>.log`` per group to ``cfm_out``; the container exits when all processes finish.
    """
    input_dir = cfm_out / "inputs"
    input_dir.mkdir(parents=True)
    commands = []
    for adduct, params in PARAM_DIRS.items():
        lines = [f"{g.mol_id} {g.smiles}" for g in groups if g.adduct == adduct]
        num_batches = min(num_workers, len(lines))
        for batch_ind in range(num_batches):
            input_file = input_dir / f"batch_{len(commands)}.txt"
            input_file.write_text("\n".join(lines[batch_ind::num_batches]) + "\n")
            commands.append(shlex.join([
                "cfm-predict", f"{_CONTAINER_OUT}/inputs/{input_file.name}", str(prob_thresh),
                f"{params}/param_output.log", f"{params}/param_config.txt", "1", _CONTAINER_OUT,
            ]))
    script = "".join(f"{command} &\n" for command in commands) + "wait\n"

    container = f"ms-pred-cfmid-{uuid.uuid4().hex[:12]}"
    docker_cmd = ["docker", "run", "--rm", "--name", container, "--user", f"{os.getuid()}:{os.getgid()}",
                  "-v", f"{cfm_out.resolve()}:{_CONTAINER_OUT}", image, "sh", "-c", script]
    logging.info("Running %d cfm-predict processes over %d molecules in %s", len(commands), len(groups), image)
    log_every = max(1, len(groups) // 100)
    done = 0
    proc = subprocess.Popen(docker_cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        for line in proc.stdout:
            logging.debug("cfm-predict: %s", line.rstrip())
            if "Predicted Spectra for" in line:
                done += 1
                if done % log_every == 0 or done == len(groups):
                    logging.info("CFM-ID predicted %d/%d molecules", done, len(groups))
        proc.wait()
    finally:
        if proc.poll() is None:  # interrupted: stop the container instead of leaving it running
            subprocess.run(["docker", "kill", container], capture_output=True)
            proc.wait()
    if proc.returncode != 0:
        raise CfmidError(f"docker run exited with code {proc.returncode}; see the log for CFM-ID's output.")


def write_predictions(out_path: Path, groups: list[MoleculeGroup], cfm_out: Path) -> None:
    """Write each group's ``cfm_out/<mol_id>.log`` to ``out_path`` once per spec and Energy level.

    Entries are named ``pred_<spec>`` with remark ``ikey <InChIKey>``, like GLACIER's. Intensities
    are normalized to max 1, and the ``frag_smiles`` attribute holds one fragment SMILES per peak.
    Groups without output are skipped with a warning.
    """
    db = common.PredSpecDB(
        h5_path=out_path, mode="w", has_probs=False, has_brokens=False, has_masses=True,
        has_masses_no_adduct=False, has_frag_form_vecs=False, has_frags=False, has_intens=True,
    )
    try:
        for group in groups:
            cfm_file = cfm_out / f"{group.mol_id}.log"
            if not cfm_file.exists():
                logging.warning("No CFM-ID output for %s (%s); skipping specs %s",
                                group.smiles, group.adduct, ", ".join(group.specs))
                continue
            _, peaks = common.parse_cfm_out(cfm_file)
            remark = f"ikey {common.inchikey_from_smiles(group.smiles)}"
            for energy, collision_energy in ENERGY_LEVELS.items():
                level = peaks[peaks["energy"] == energy]
                intens = level["inten"].to_numpy(dtype=np.float64)
                spectrum = dict(
                    collision_energy=collision_energy, root_canonical_smiles=group.smiles, adduct=group.adduct,
                    remark=remark, masses=level["mass"].to_numpy(dtype=np.float64), intens=intens / intens.max(),
                    frag_smiles=np.array(level["frag_smiles"].tolist(), dtype=h5py.string_dtype()),
                )
                for spec in group.specs:
                    db.write(f"pred_{spec}", common.MassSpec(**spectrum))
    finally:
        db.close()


def predict(options: dict) -> None:
    """Run ``ms-pred cfmid predict``: ``options`` are its resolved options, saved to ``args.yaml``."""
    start = time.perf_counter()
    save_dir = Path(options["save_dir"])
    common.setup_logger(save_dir, log_name="cfmid_predict.log")
    args_yaml = yaml.dump(options)
    logging.info("\n%s", args_yaml)
    (save_dir / "args.yaml").write_text(args_yaml)

    labels = select_subset(pd.read_csv(options["labels"], sep="\t"), options["subset"], options["dataset"],
                           options["split"])
    groups = group_labels(labels, options["skip_unsupported"])
    logging.info("%d specs share %d (SMILES, adduct) groups", sum(len(g.specs) for g in groups), len(groups))
    cfm_out = save_dir / "cfm_out"
    shutil.rmtree(cfm_out, ignore_errors=True)  # stale outputs would be read as this run's
    cfm_out.mkdir()
    if groups:
        run_cfmid(groups, cfm_out, options["image"], options["num_workers"], options["prob_thresh"])
    write_predictions(save_dir / options["out_name"], groups, cfm_out)
    logging.info("CFM-ID predict finished in %.1f s", time.perf_counter() - start)
