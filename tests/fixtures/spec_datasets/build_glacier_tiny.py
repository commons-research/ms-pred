"""Build the ``glacier_tiny`` fixture dataset used by the GLACIER command-line tests.

Run from the repository root:  uv run python tests/fixtures/spec_datasets/build_glacier_tiny.py

The output is committed. Each tree is a MAGMA fragmentation of the molecule (the same
``FragmentEngine`` that ``ms_pred.magma.run_magma`` uses) in the JSON layout that
``data_scripts/dag/add_dag_intens.py --magma-output`` writes. The spectrum (``raw_spec``)
is synthetic: the [M+H]+ m/z of the lowest-score fragments, with decreasing intensities.
``subformulae/no_subform.hdf5`` holds the same spectra in the layout that
``data_scripts/forms/01_assign_subformulae.py --use-all`` writes; retrieval scores against them.
``retrieval/cands_df_split_1_4.tsv`` lists each test-fold spectrum's true structure and Decoys (isomers),
in the layout ``data_scripts/pubchem/04_make_retrieval_lists.py`` writes.
``pubchem_formulae_inchikey.hdf5`` is a PubChem formula map for Contrastive fine-tuning decoys,
holding isomers for one formula so that both decoy sources (PubChem and mutation) are exercised.
"""
import json
from pathlib import Path

import pandas as pd
from rdkit import Chem

import ms_pred.common as common
import ms_pred.magma.fragmentation as fragmentation

ROOT = Path(__file__).parent / "glacier_tiny"
ADDUCT = "[M+H]+"
COLLISION_ENERGIES = ("20", "40")
FRAGS_PER_TREE = 8
MOLECULES = {  # spec: (smiles, fold)
    "tiny_01": ("CC(=O)OC1=CC=CC=C1C(=O)O", "train"),
    "tiny_02": ("CN1C=NC2=C1C(=O)N(C)C(=O)N2C", "train"),
    "tiny_03": ("CC(C)CC1=CC=C(C=C1)C(C)C(=O)O", "train"),
    "tiny_04": ("CC(=O)NC1=CC=C(O)C=C1", "train"),
    "tiny_05": ("OC(=O)CCC1=CC=CC=C1", "val"),
    "tiny_06": ("NCCC1=CC=C(O)C(O)=C1", "val"),
    "tiny_07": ("COC1=CC=C(C=C1)C=CC(=O)O", "test"),
    "tiny_08": ("CC1=CC(=O)OC2=CC(O)=CC=C12", "test"),
}
PUBCHEM_ISOMERS = ("CC(=O)NC1=CC=CC=C1O", "COC(=O)C1=CC=C(N)C=C1", "NC1=CC=C(C=C1)CC(=O)O")  # of tiny_04
RETRIEVAL_DECOYS = {  # test-fold spec: isomers ranked against its true structure
    "tiny_07": ("COC1=CC=CC=C1C=CC(=O)O", "CC(=O)OC1=CC=C(C=C1)C(C)=O", "COC(=O)C=CC1=CC=C(O)C=C1"),
    "tiny_08": ("CC1=C(O)C=CC2=C1OC(=O)C=C2", "CC1=C(O)C(=O)OC2=CC=CC=C12", "COC1=CC2=C(C=C1)C=CC(=O)O2"),
}


def tree(smiles: str, collision_energy: str) -> dict:
    engine = fragmentation.FragmentEngine(mol_str=smiles, **fragmentation.FRAGMENT_ENGINE_PARAMS)
    engine.generate_fragments()
    entries = sorted(engine.frag_to_entry.values(), key=lambda e: (e["score"], e["frag"]))[:FRAGS_PER_TREE]
    shift = common.ion2mass[ADDUCT]
    raw_spec = [[round(e["base_mass"] + shift, 5), round(1.0 / (rank + 1), 4)] for rank, e in enumerate(entries)]
    return {"root_canonical_smiles": engine.smiles, "adduct": ADDUCT,
            "collision_energy": float(collision_energy),
            "frags": {str(i): {"frag": int(e["frag"])} for i, e in enumerate(entries)},
            "raw_spec": raw_spec}


def subformula_entry(spec: str, smiles: str, raw_spec: list) -> dict:
    mz = [peak[0] for peak in raw_spec]
    inten = [peak[1] for peak in raw_spec]
    shift = common.ion2mass[ADDUCT]
    return {"cand_form": common.form_from_smi(smiles), "spec_name": spec, "cand_ion": ADDUCT,
            "output_tbl": {"mz": mz, "ms2_inten": inten, "rel_inten": inten, "mono_mass": mz,
                           "formula_mass_no_adduct": [m - shift for m in mz], "mass_diff": [0] * len(mz),
                           "formula": [""] * len(mz), "ions": [shift] * len(mz)}}


def label_row(spec: str, smiles: str) -> dict:
    return {"spec": spec, "ionization": ADDUCT, "smiles": smiles, "inchikey": common.inchikey_from_smiles(smiles),
            "collision_energies": str(list(COLLISION_ENERGIES)),
            "precursor": round(common.mass_from_smi(smiles) + common.ion2mass[ADDUCT], 4)}


def main():
    for folder in ("splits", "magma_outputs", "subformulae", "retrieval"):
        (ROOT / folder).mkdir(parents=True, exist_ok=True)
    labels = pd.DataFrame([{
        "dataset": "glacier_tiny", **label_row(spec, smiles), "formula": common.form_from_smi(smiles),
        "instrument": "Orbitrap",
    } for spec, (smiles, _) in MOLECULES.items()])
    labels = labels[["dataset", "spec", "ionization", "formula", "smiles", "inchikey", "instrument",
                     "collision_energies", "precursor"]]
    labels.to_csv(ROOT / "labels.tsv", sep="\t", index=False)
    pd.DataFrame([{"spec": spec, "Fold_0": fold} for spec, (_, fold) in MOLECULES.items()]).to_csv(
        ROOT / "splits" / "split_1.tsv", sep="\t", index=False)
    magma = common.HDF5Dataset(ROOT / "magma_outputs" / "magma_tree_with_inten.hdf5", mode="w")
    subformulae = common.HDF5Dataset(ROOT / "subformulae" / "no_subform.hdf5", mode="w")
    try:
        for spec, (smiles, _) in MOLECULES.items():
            for ce in COLLISION_ENERGIES:
                spec_tree = tree(smiles, ce)
                magma.write_str(f"{spec}_collision {ce}", json.dumps(spec_tree))
                subformulae.write_str(f"{spec}_collision {ce}.json",
                                      json.dumps(subformula_entry(spec, smiles, spec_tree["raw_spec"])))
    finally:
        magma.close()
        subformulae.close()

    candidates = []
    for spec, decoys in RETRIEVAL_DECOYS.items():
        true_smiles = MOLECULES[spec][0]
        for smiles in (true_smiles, *decoys):
            assert common.form_from_smi(smiles) == common.form_from_smi(true_smiles), smiles
            candidates.append(label_row(spec, smiles))
    pd.DataFrame(candidates)[["spec", "smiles", "ionization", "inchikey", "precursor", "collision_energies"]].to_csv(
        ROOT / "retrieval" / "cands_df_split_1_4.tsv", sep="\t", index=False)

    by_formula = {}
    for smiles in PUBCHEM_ISOMERS:
        mol = Chem.MolFromSmiles(smiles)
        by_formula.setdefault(common.uncharged_formula(mol, mol_type="mol"), []).append(
            [smiles, Chem.MolToInchiKey(mol)])
    pubchem = common.HDF5Dataset(ROOT / "pubchem_formulae_inchikey.hdf5", mode="w")
    try:
        for formula, isomers in by_formula.items():
            pubchem.write_str(formula, json.dumps(isomers))
    finally:
        pubchem.close()


if __name__ == "__main__":
    main()
