"""``run_magma_augmentation`` on small real molecules: one fragmentation per molecule, resumable shards."""
import logging

import pandas as pd
import pytest

from ms_pred import common
from ms_pred.magma import fragmentation, run_magma
from ms_pred.magma.run_magma import run_magma_augmentation

CAFFEINE = "Cn1cnc2c1c(=O)n(C)c(=O)n2C"
THEOPHYLLINE = "Cn1c2nc[nH]c2c(=O)n(C)c1=O"
# [M+H]+ 195.0877 and its loss of methyl isocyanate, C6H8N3O+ 138.0662 (both within 20 ppm of MAGMa fragments).
ASSIGNED_PEAKS = [(138.0662, 1.0), (195.0877, 0.5)]
UNASSIGNED_PEAKS = [(150.0, 1.0), (180.0, 0.5)]


def ms_text(spec, smiles, nce, peaks):
    lines = [f"#compound {spec}", f"#parentmass 195.0877", "#ionization [M+H]+", f"#smiles {smiles}",
             "#instrumentation Orbitrap", "", f">collision {nce} eV"]
    return "\n".join(lines + [f"{mz} {inten}" for mz, inten in peaks]) + "\n"


def write_dataset(root, spectra):
    """spectra: (spec, smiles, nce, peaks); returns (spec_files.hdf5 path, labels.tsv path)."""
    h5 = common.HDF5Dataset(root / "spec_files.hdf5", mode="w")
    for spec, smiles, nce, peaks in spectra:
        h5.write_str(f"{spec}.ms", ms_text(spec, smiles, nce, peaks))
    h5.close()
    labels = pd.DataFrame([dict(spec=spec, smiles=smiles, ionization="[M+H]+", formula="C8H10N4O2", instrument="Orbitrap",
                                collision_energies=f"['{nce}']", precursor=195.0877)
                           for spec, smiles, nce, _ in spectra])
    labels.to_csv(root / "labels.tsv", sep="\t", index=False)
    return root / "spec_files.hdf5", root / "labels.tsv"


def run(root, out, spectra, **kwargs):
    spec_files, labels = write_dataset(root, spectra)
    run_magma_augmentation(str(spec_files), str(out), str(labels), max_peaks=50, workers=1, debug=True, **kwargs)


def tree_names(out):
    db = common.PredSpecDB(out / "magma_tree.hdf5")
    try:
        return sorted(db.get_all_names())
    finally:
        db.close()


@pytest.fixture
def fragmentations(monkeypatch):
    """The SMILES passed to every FragmentEngine.generate_fragments call."""
    calls = []
    monkeypatch.setattr(run_magma, "_last_engine", (None, None, None))  # a fresh worker process
    original = fragmentation.FragmentEngine.generate_fragments

    def counting(self, *args, **kwargs):
        calls.append(self.smiles)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(fragmentation.FragmentEngine, "generate_fragments", counting)
    return calls


def test_a_molecule_is_fragmented_once_however_many_spectra_it_has(tmp_path, fragmentations):
    spectra = [("S1", CAFFEINE, "20.0", ASSIGNED_PEAKS), ("S2", THEOPHYLLINE, "20.0", ASSIGNED_PEAKS),
               ("S3", CAFFEINE, "30.0", ASSIGNED_PEAKS), ("S4", CAFFEINE, "60.0", ASSIGNED_PEAKS)]
    run(tmp_path, tmp_path / "out", spectra)
    assert len(fragmentations) == 2
    assert tree_names(tmp_path / "out") == ["S1", "S2", "S3", "S4"]


def test_a_spectrum_without_a_peak_assigned_to_a_fragment_is_logged_and_has_no_tree(tmp_path, capsys):
    spectra = [("S1", CAFFEINE, "20.0", ASSIGNED_PEAKS), ("S2", CAFFEINE, "30.0", UNASSIGNED_PEAKS)]
    run(tmp_path, tmp_path / "out", spectra)
    assert "Skipping spec S2: no peak assigned to a fragment" in capsys.readouterr().out
    assert tree_names(tmp_path / "out") == ["S1"]


def test_finished_shards_are_kept_on_a_rerun_and_only_the_missing_ones_are_computed(tmp_path, fragmentations):
    spectra = [("S1", CAFFEINE, "20.0", ASSIGNED_PEAKS), ("S2", THEOPHYLLINE, "20.0", ASSIGNED_PEAKS)]
    out = tmp_path / "out"
    run(tmp_path, out, spectra, shard_size=1)
    assert sorted(p.name for p in out.glob("*.hdf5")) == ["magma_tree_shard0.hdf5", "magma_tree_shard1.hdf5"]
    assert tree_names(out) == ["S1", "S2"]

    (out / "magma_tree_shard0.hdf5").unlink()
    (out / "magma_tree_shard2.hdf5.partial").write_bytes(b"interrupted")  # a leftover must not break a rerun
    fragmentations.clear()
    run(tmp_path, out, spectra, shard_size=1)
    assert len(fragmentations) == 1
    assert tree_names(out) == ["S1", "S2"]
    assert not list(out.glob("*.partial"))


def test_sharded_magma_output_goes_through_subformulae_and_intensities_into_glacier_trees(tmp_path):
    import json
    import subprocess
    import sys
    from pathlib import Path

    spectra = [("S1", CAFFEINE, "20.0", ASSIGNED_PEAKS), ("S2", THEOPHYLLINE, "30.0", ASSIGNED_PEAKS)]
    out = tmp_path / "magma_outputs"
    run(tmp_path, out, spectra, shard_size=1)
    root = Path(__file__).resolve().parents[1]
    (tmp_path / "subformulae").mkdir()
    subprocess.run([sys.executable, str(root / "data_scripts/forms/01_assign_subformulae.py"), "--data-dir", str(tmp_path),
                    "--labels-file", str(tmp_path / "labels.tsv"), "--use-all", "--output-dir-name", "no_subform.hdf5",
                    "--debug"], check=True, capture_output=True)
    subprocess.run([sys.executable, str(root / "data_scripts/dag/add_dag_intens.py"), "--pred-dag-path",
                    str(out / "magma_tree.hdf5"), "--true-dag-path", str(tmp_path / "subformulae/no_subform.hdf5"),
                    "--out-dag-path", str(out / "magma_tree_with_inten.hdf5"), "--num-workers", "0", "--magma-output"],
                   check=True, capture_output=True)

    trees = common.HDF5Dataset(out / "magma_tree_with_inten.hdf5")
    try:
        assert sorted(trees.get_all_names()) == ["S1_collision 20", "S2_collision 30"]
        tree = json.loads(trees.read_str("S2_collision 30"))
    finally:
        trees.close()
    assert (tree["adduct"], tree["collision_energy"]) == ("[M+H]+", 30.0)
    assert len(tree["frags"]) > 0 and len(tree["raw_spec"]) == 2


def test_a_negative_shard_size_is_rejected(tmp_path):
    spec_files, labels = write_dataset(tmp_path, [("S1", CAFFEINE, "20.0", ASSIGNED_PEAKS)])
    with pytest.raises(ValueError, match="shard-size"):
        run_magma_augmentation(str(spec_files), str(tmp_path / "out"), str(labels), max_peaks=50, workers=1,
                               shard_size=-1)


def test_debug_runs_the_first_ten_spectra_in_file_order_not_in_smiles_order(tmp_path):
    # THEOPHYLLINE sorts before CAFFEINE by SMILES, but it is the last spectrum in the file.
    spectra = [(f"A{i:02d}", CAFFEINE, "20.0", ASSIGNED_PEAKS) for i in range(1, 11)]
    spectra.append(("B01", THEOPHYLLINE, "20.0", ASSIGNED_PEAKS))
    run(tmp_path, tmp_path / "out", spectra)
    assert tree_names(tmp_path / "out") == [f"A{i:02d}" for i in range(1, 11)]


def test_a_molecule_that_cannot_be_fragmented_is_reported_per_spectrum_and_skipped(tmp_path, capsys, fragmentations):
    spec_files, labels = write_dataset(tmp_path, [("S1", "not a smiles", "20.0", ASSIGNED_PEAKS),
                                                  ("S2", "not a smiles", "30.0", ASSIGNED_PEAKS)])
    labels_df = pd.read_csv(labels, sep="\t")
    for spec in ("S1", "S2"):
        result = run_magma.magma_augmentation(
            f"{spec}.ms", spec_files, dict(labels_df[["spec", "smiles"]].values),
            dict(labels_df[["spec", "ionization"]].values), max_peaks=50)
        assert result is None
    out = capsys.readouterr().out
    assert "Error with generating fragments for spec S1 (smiles=not a smiles)" in out
    assert "Error with generating fragments for spec S2" in out


def test_a_molecule_that_cannot_be_fragmented_raises_in_debug(tmp_path, fragmentations):
    spectra = [("S1", "not a smiles", "20.0", ASSIGNED_PEAKS)]
    with pytest.raises(Exception):
        run(tmp_path, tmp_path / "out", spectra)
