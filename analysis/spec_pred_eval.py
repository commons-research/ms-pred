""" Spectrum prediction evaluation

Use to compare binned predictions to ground truth spec values

"""
import numpy as np
import pandas as pd
from pathlib import Path
import json
import logging
import argparse
import yaml
import pickle
from collections import defaultdict
from functools import partial
from numpy.linalg import norm
from scipy.stats import sem

import ms_pred.common as common

DEFAULT_NUM_BINS = 15000
DEFAULT_UPPER_LIMIT = 1500


def cos_sim_fn(pred_ar, true_spec):
    """cos_sim_fn.

    Args:
        pred_ar:
        true_spec:
    """
    norm_pred = max(norm(pred_ar), 1e-6)
    norm_true = max(norm(true_spec), 1e-6)
    cos_sim = np.dot(pred_ar, true_spec) / (norm_pred * norm_true)
    return cos_sim


def entropy_sim_fn(pred_ar, true_spec):
    def norm_peaks(prob):
        return prob / (prob.sum(axis=-1, keepdims=True) + 1e-22)

    def entropy(prob):
        # assert np.all(np.abs(prob.sum(axis=-1) - 1) < 5e-3), f"Diff to 1: {np.max(np.abs(prob.sum(axis=-1) - 1))}"
        return -np.sum(prob * np.log(prob + 1e-22), axis=-1)

    norm_pred = norm_peaks(pred_ar)
    norm_true = norm_peaks(true_spec)
    entropy_pred = entropy(norm_pred)
    entropy_targ = entropy(norm_true)
    entropy_mix = entropy((norm_pred + norm_true) / 2)
    entropy_sim = 1 - (2 * entropy_mix - entropy_pred - entropy_targ) / np.log(4)
    return entropy_sim


def get_args(argv=None):
    """get_args."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="nist20")
    parser.add_argument("--formula-dir-name", default="subform_20")
    parser.add_argument("--binned-pred-file")
    parser.add_argument("--outfile", default=None)
    parser.add_argument(
        "--min-inten",
        type=float,
        default=1e-5,
        help="Minimum intensity to call a peak in prediction",
    )
    parser.add_argument(
        "--max-peaks", type=int, default=20, help="Max num peaks to call"  # 20,
    )
    parser.add_argument(
        "--ce-match",
        choices=sorted(CE_MATCHERS),
        default="exact",
        help="CE matching: how each labeled collision energy of a spectrum (from the labels "
        "file's collision_energies column) is paired with a prediction of that spectrum. "
        "exact: the prediction at the same collision energy, in whole eV. "
        "rank: reproduces the previously published CFM-ID baseline (see #23), quirks kept on "
        "purpose so its numbers can be reproduced: the sorted labeled collision energies' lowest, "
        "element at index len // 2 (upper median when the count is even) and highest, merged "
        "when equal, are paired in order with the predictions sorted by collision energy, so 1 "
        "labeled CE gets only the lowest "
        "prediction, 2 get the lowest and middle, and other labeled CEs go unscored. "
        "nearest: the prediction at the closest collision energy (ties go to the lower one); "
        "assumes labeled and predicted collision energies are both in eV, no NCE conversion "
        "is done (see #20). rank and nearest leave a nan labeled CE unscored.",
    )
    return parser.parse_args(argv)


def _whole_ev(ce) -> str:
    """A collision energy in whole eV, as it appears in a true spectrum's name."""
    return f"{ce:.0f}"


def _distinct_labeled_ces(labeled_ces):
    """Labeled collision energies equal in whole eV name the same true spectrum; keep the first."""
    seen = set()
    for labeled_ce in labeled_ces:
        key = _whole_ev(labeled_ce)
        if key not in seen:
            seen.add(key)
            yield labeled_ce


def _match_exact(labeled_ces, predicted_ces):
    """Pair each labeled collision energy with the index of the prediction at it, in whole eV.

    Yields (labeled CE, prediction index or None when no prediction is at that collision energy),
    once per true spectrum.
    """
    by_ev = {}
    for i, ce in enumerate(predicted_ces):
        by_ev.setdefault(_whole_ev(ce), i)
    for labeled_ce in _distinct_labeled_ces(labeled_ces):
        yield labeled_ce, by_ev.get(_whole_ev(labeled_ce))


def _match_nearest(labeled_ces, predicted_ces):
    """Pair each labeled collision energy with the index of the prediction closest to it, in eV.

    Yields (labeled CE, prediction index or None for a ``nan`` labeled CE), once per true
    spectrum. Ties go to the lower predicted collision energy; one prediction may serve several
    labeled collision energies.
    """
    for labeled_ce in _distinct_labeled_ces(labeled_ces):
        if np.isnan(labeled_ce):
            yield labeled_ce, None
            continue
        yield labeled_ce, min(
            range(len(predicted_ces)),
            key=lambda i: (abs(predicted_ces[i] - labeled_ce), predicted_ces[i]),
        )


def _match_rank(labeled_ces, predicted_ces):
    """Pair labeled and predicted collision energies by rank, as the published CFM-ID baseline did.

    Yields (labeled CE, prediction index or None when unpaired), once per true spectrum. The
    sorted labeled CEs' lowest, element at ``len // 2`` and highest, deduplicated in order, are
    paired with the predictions sorted by collision energy, stopping at the shorter list. Its
    quirks are kept on purpose, to reproduce the published numbers: one labeled CE gets only the
    lowest prediction; two get the lowest and middle, leaving the highest unused; with an even
    count of three or more the upper median is taken; labeled CEs not picked go unscored, as does
    a ``nan`` one.
    """
    known = sorted(ce for ce in labeled_ces if not np.isnan(ce))
    picked = _distinct_labeled_ces([known[0], known[len(known) // 2], known[-1]]) if known else []
    by_rank = sorted(range(len(predicted_ces)), key=lambda i: predicted_ces[i])
    pred_for = {_whole_ev(ce): i for ce, i in zip(picked, by_rank)}
    for labeled_ce in _distinct_labeled_ces(labeled_ces):
        yield labeled_ce, pred_for.get(_whole_ev(labeled_ce))


CE_MATCHERS = {"exact": _match_exact, "rank": _match_rank, "nearest": _match_nearest}


def process_spec_file(spec_name, num_bins: int, upper_limit: int, spec_dir: Path):
    """process_spec_file.

    Returns None when ``spec_dir`` holds no annotated spectrum named ``spec_name``.
    """
    spec_h5 = common.HDF5Dataset(spec_dir)
    json_name = f"{spec_name}.json"
    if json_name not in spec_h5:
        return None
    loaded_json = json.loads(spec_h5.read_str(json_name))

    if loaded_json.get("output_tbl") is None:
        return None

    # Load without adduct involved
    mz = loaded_json["output_tbl"]["mono_mass"]
    inten = loaded_json["output_tbl"]["ms2_inten"]
    spec_ar = np.vstack([mz, inten]).transpose(1, 0)
    binned = common.bin_spectra([spec_ar], num_bins, upper_limit)
    avged = binned[0]

    # normed = common.norm_spectrum(binned)
    # avged = normed.mean(0)
    return avged


def _get_spec_meta_value(spec_data, key: str):
    """Read metadata from either MassSpec attrs or legacy nested dict metadata."""
    if hasattr(spec_data, key):
        value = getattr(spec_data, key)
        if value is not None:
            return value

    if key == "num_bins" and hasattr(spec_data, "_num_bins"):
        value = getattr(spec_data, "_num_bins")
        if value is not None:
            return value

    if key == "upper_limit" and hasattr(spec_data, "_mass_upper_limit"):
        value = getattr(spec_data, "_mass_upper_limit")
        if value is not None:
            return value

    meta = getattr(spec_data, "meta", None)
    if isinstance(meta, dict) and key in meta:
        return meta[key]

    if isinstance(spec_data, dict):
        if key in spec_data:
            return spec_data[key]
        nested_meta = spec_data.get("meta")
        if isinstance(nested_meta, dict) and key in nested_meta:
            return nested_meta[key]

    defaults = {
        "num_bins": DEFAULT_NUM_BINS,
        "upper_limit": DEFAULT_UPPER_LIMIT,
    }
    if key in defaults:
        return defaults[key]

    raise KeyError(f"Could not find metadata field '{key}' in prediction entry")


def main(args):
    """main."""
    dataset = args.dataset
    formula_dir_name = args.formula_dir_name
    ce_match = args.ce_match
    data_folder = Path(f"data/spec_datasets/{dataset}/subformulae/{formula_dir_name}")
    min_inten = args.min_inten
    max_peaks = args.max_peaks
    data_label = data_folder.parent.parent / 'labels.tsv'
    data_df = pd.read_csv(data_label, sep='\t')
    name_to_ion = dict(data_df[["spec", "ionization"]].values)
    name_to_labeled_ces = {
        spec: common.parse_label_collision_energies(raw)
        for spec, raw in data_df[["spec", "collision_energies"]].values
    }

    binned_pred_file = Path(args.binned_pred_file)
    outfile = args.outfile
    if outfile is None:
        outfile = binned_pred_file.parent / "pred_eval.yaml"
    outfile = Path(outfile)
    outfile_grouped_template = str(outfile.parent / "pred_eval_grouped_{}.tsv")

    pred_specs = common.PredSpecDB(h5_path=binned_pred_file, mode='r')

    # spec -> its predictions, as (predicted collision energy, binned intensities, smiles)
    spec_to_preds = defaultdict(list)
    num_preds = 0

    num_bins = None
    upper_limit = None
    for spec_id, spec_data2 in pred_specs.get_all_specs():
        spec = common.rm_collision_str(spec_id)
        for spec_id2, spec_data in spec_data2.items():
            cur_upper_limit = int(_get_spec_meta_value(spec_data, "upper_limit"))
            cur_num_bins = int(_get_spec_meta_value(spec_data, "num_bins"))
            if upper_limit is None:
                upper_limit = cur_upper_limit
                num_bins = cur_num_bins
            elif upper_limit != cur_upper_limit or num_bins != cur_num_bins:
                raise ValueError(
                    "Prediction file contains inconsistent binning metadata: "
                    f"expected num_bins={num_bins}, upper_limit={upper_limit}, "
                    f"got num_bins={cur_num_bins}, upper_limit={cur_upper_limit} "
                    f"for {spec_id}/{spec_id2}"
                )
            spec_to_preds[spec].append((
                float(common.get_collision_energy(spec_id2)),
                spec_data['intens'][:],
                spec_data['root_canonical_smiles'],
            ))
            num_preds += 1

    if num_bins is None or upper_limit is None:
        raise ValueError(f"No prediction spectra found in {binned_pred_file}")

    # CE matching: (spec, labeled CE, prediction index) per pair; labeled CEs left unpaired are unscored.
    pairs = []
    num_unscored = 0
    for spec, preds in spec_to_preds.items():
        matches = CE_MATCHERS[ce_match](
            name_to_labeled_ces.get(spec, []), [pred[0] for pred in preds]
        )
        for labeled_ce, pred_idx in matches:
            if pred_idx is None:
                num_unscored += 1
            else:
                pairs.append((spec, labeled_ce, pred_idx))

    read_spec = partial(
        process_spec_file,
        num_bins=num_bins,
        upper_limit=upper_limit,
        # Absolute: pooled workers may outlive a change of working directory.
        spec_dir=data_folder.resolve(),
    )
    true_spec_names = [f"{spec}_collision {_whole_ev(labeled_ce)}" for spec, labeled_ce, _ in pairs]
    true_specs = (
        common.chunked_parallel(true_spec_names, read_spec, chunks=100, max_cpu=16)
        if true_spec_names else []
    )
    running_lists = defaultdict(lambda: [])
    output_entries = []
    used_preds = set()
    for (spec, labeled_ce, pred_idx), true_spec_name, true_spec in zip(
        pairs, true_spec_names, true_specs
    ):
        if true_spec is None:
            num_unscored += 1
            continue
        used_preds.add((spec, pred_idx))
        predicted_ce, pred_ar, pred_smi = spec_to_preds[spec][pred_idx]
        ion_type = name_to_ion[spec]
        ## Norm pred spec by max
        # if np.max(pred_ar) > 0:
        #    pred_ar = np.array(pred_ar) / np.max(pred_ar)

        # Get all actual bins
        pred_greater = np.argwhere(pred_ar > min_inten).flatten()
        pos_bins_sorted = sorted(pred_greater, key=lambda x: -pred_ar[x])
        pos_bins = pos_bins_sorted[:max_peaks]

        new_pred = np.zeros_like(pred_ar)
        new_pred[pos_bins] = pred_ar[pos_bins]
        pred_ar = new_pred

        cos_sim = cos_sim_fn(pred_ar, true_spec)
        mse = np.mean((pred_ar - true_spec) ** 2)
        entropy_sim = entropy_sim_fn(pred_ar, true_spec)

        # Compute validity
        # Get all possible bins that would be valid
        if pred_smi is not None:
            true_form = common.form_from_smi(pred_smi)
            _cross_prod, masses = common.get_all_subsets(true_form)
            possible = common.digitize_ar(
                masses, num_bins=num_bins, upper_limit=upper_limit
            )
            smiles_mass = common.mass_from_smi(pred_smi)
            ikey = common.inchikey_from_smiles(pred_smi)

            max_possible_bin = np.max(possible)

        else:
            possible = []
            smiles_mass = 0
            max_possible_bin = 0
            ikey = ""

        copy_pred, copy_true = np.copy(pred_ar), np.copy(true_spec)
        copy_pred[max_possible_bin] = 0
        copy_true[max_possible_bin] = 0
        cos_sim_zero_pep = cos_sim_fn(copy_pred, copy_true)

        # TODO computing validity should use masses with adduct and consider adduct transfer
        # possible_set = set(possible)
        # pred_set = set(pos_bins)
        # overlap = pred_set.intersection(possible_set)
        #
        # # Check invalid smiles here
        # invalid = pred_set.difference(possible_set)
        #
        # if len(pred_set) == 0:
        #     frac_valid = 1.0
        # else:
        #     frac_valid = len(overlap) / len(pred_set)

        # Compute true overlap
        true_inds = np.argwhere(true_spec > min_inten).flatten()
        true_bins_sorted = sorted(true_inds, key=lambda x: -true_spec[x])
        true_bins = set(true_bins_sorted[:max_peaks])

        total_covered = true_bins.intersection(pos_bins)
        overlap_coeff = len(total_covered) / max(
            min(len(true_bins), len(pos_bins)), 1e-6
        )
        coverage = len(total_covered) / max(len(true_bins), 1e-6)

        # Load true spec
        output_entry = {
            "name": true_spec_name,
            "energy_level": predicted_ce,
            "inchi": ikey,
            "cos_sim": float(cos_sim),
            "cos_sim_zero_pep": float(cos_sim_zero_pep),
            "mse": float(mse),
            "entropy_sim": float(entropy_sim),
            # "frac_valid": float(frac_valid),
            "overlap_coeff": float(overlap_coeff),
            "coverage": float(coverage),
            "len_targ": len(true_bins),
            "len_pred": len(pos_bins),
            "compound_mass": smiles_mass,
            "mass_bin": common.bin_mass_results(smiles_mass),
            "collision_bin": common.bin_collision_results(labeled_ce),
            "ion_type": ion_type,
        }

        output_entries.append(output_entry)
        running_lists["cos_sim"].append(cos_sim)
        running_lists["cos_sim_zero_pep"].append(cos_sim_zero_pep)
        running_lists["mse"].append(mse)
        running_lists["entropy_sim"].append(entropy_sim)
        # running_lists["frac_valid"].append(frac_valid)
        running_lists["overlap_coeff"].append(overlap_coeff)
        running_lists["coverage"].append(coverage)
        running_lists["len_targ"].append(len(true_bins))
        running_lists["len_pred"].append(len(pos_bins))

    num_unmatched = num_preds - len(used_preds)
    if num_unmatched:
        logging.warning(
            "%d of %d predictions were not used in any scored pair (--ce-match %s)",
            num_unmatched, num_preds, ce_match,
        )
    if num_unscored:
        logging.warning(
            "%d labeled collision energies of predicted spectra were not scored: no prediction "
            "paired with them (--ce-match %s) or no true spectrum in %s",
            num_unscored, ce_match, data_folder,
        )

    final_output = {
        "dataset": dataset,
        "data_folder": str(data_folder),
        "ce_match": ce_match,
        "num_unmatched": num_unmatched,
        "num_unscored": num_unscored,
        "individuals": sorted(output_entries, key=lambda x: x["cos_sim"]),
    }

    for k, v in running_lists.items():
        final_output[f"avg_{k}"] = float(np.mean(v))
        # Add std and sem
        final_output[f"std_{k}"] = float(np.std(v))
        final_output[f"sem_{k}"] = float(sem(v))

    # With no scored pair there is nothing to group; the YAML still reports the counts.
    df = pd.DataFrame(output_entries)
    for grouped_key in ["mass_bin", "collision_bin", "ion_type"] if output_entries else []:
        df_grouped = pd.concat(
            [df.groupby(grouped_key).mean(numeric_only=True), df.groupby(grouped_key).size()], axis=1
        )
        df_grouped = df_grouped.rename({0: "num_examples"}, axis=1)

        all_mean = df.mean(numeric_only=True)
        all_mean["num_examples"] = len(df)
        all_mean.name = "avg"
        df_grouped = pd.concat([df_grouped, all_mean.to_frame().T], axis=0)
        df_grouped.to_csv(outfile_grouped_template.format(grouped_key), sep="\t")

    with open(outfile, "w") as fp:
        out_str = yaml.dump(final_output, indent=2)
        print(out_str)
        fp.write(out_str)


if __name__ == "__main__":
    """__main__"""
    args = get_args()
    main(args)
