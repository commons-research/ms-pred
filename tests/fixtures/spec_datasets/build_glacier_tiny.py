"""Build the ``glacier_tiny`` fixture dataset used by the GLACIER command-line tests.

Run from the repository root:  uv run python tests/fixtures/spec_datasets/build_glacier_tiny.py

The output is committed. Each tree is a MAGMA fragmentation of the molecule (the same
``FragmentEngine`` that ``ms_pred.magma.run_magma`` uses) in the JSON layout that
``data_scripts/dag/add_dag_intens.py --magma-output`` writes. The spectrum (``raw_spec``)
is synthetic: the [M+H]+ m/z of the lowest-score fragments, with decreasing intensities.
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


def main():
    (ROOT / "splits").mkdir(parents=True, exist_ok=True)
    (ROOT / "magma_outputs").mkdir(exist_ok=True)
    labels = pd.DataFrame([{
        "dataset": "glacier_tiny", "spec": spec, "ionization": ADDUCT, "formula": common.form_from_smi(smiles),
        "smiles": smiles, "inchikey": common.inchikey_from_smiles(smiles), "instrument": "Orbitrap",
        "collision_energies": str(list(COLLISION_ENERGIES)),
        "precursor": round(common.mass_from_smi(smiles) + common.ion2mass[ADDUCT], 4),
    } for spec, (smiles, _) in MOLECULES.items()])
    labels.to_csv(ROOT / "labels.tsv", sep="\t", index=False)
    pd.DataFrame([{"spec": spec, "Fold_0": fold} for spec, (_, fold) in MOLECULES.items()]).to_csv(
        ROOT / "splits" / "split_1.tsv", sep="\t", index=False)
    h5 = common.HDF5Dataset(ROOT / "magma_outputs" / "magma_tree_with_inten.hdf5", mode="w")
    try:
        for spec, (smiles, _) in MOLECULES.items():
            for ce in COLLISION_ENERGIES:
                h5.write_str(f"{spec}_collision {ce}", json.dumps(tree(smiles, ce)))
    finally:
        h5.close()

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
