"""Filter MSnLib MS2 spectra and write a GLACIER labels file for a molecule subset.

Filtering order:
  1. positive ion mode only
  2. drop molecules present in MassSpecGym (InChIKey first block = 2D connectivity)
  3. [M+H]+ adduct, spectype SINGLE_BEST_SCAN
  4. random sample of N molecules (by InChIKey first block)

MSnLib collision energies are normalized collision energies (Orbitrap HCD; audit:
https://github.com/mvisani/msnlib-collision-energy-audit), even where its files say eV. They are
converted to labeled collision energies in eV with eV = NCE x m/z / 500 (common.nce_to_ev), the
convention MassSpecGym used for the energies it converted, at the molecule's theoretical [M+H]+
m/z so each (molecule, NCE) gets one eV, kept at full precision.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import Descriptors, rdFingerprintGenerator

from ms_pred.common import nce_to_ev

RDLogger.DisableLog("rdApp.*")
PROTON = 1.007276
SPEC_COLS = [
    "identifier", "mzs", "intensities", "smiles", "inchikey", "formula", "precursor_mz",
    "adduct", "instrument_type", "source_instrument", "collision_energy", "ionmode",
    "spectype", "description", "quality_chimeric", "precursor_purity",
    "quality_explained_intensity",
]


def ikey14(smi):
    mol = Chem.MolFromSmiles(smi) if isinstance(smi, str) else None
    return Chem.MolToInchiKey(mol)[:14] if mol is not None else None


def main(args):
    data = Path(args.data_dir)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(data / "msnlib_ms2.parquet", columns=SPEC_COLS)
    counts = {"all": len(df)}
    df = df[df.ionmode == "positive"]
    counts["positive"] = len(df)

    missing = df.inchikey.isna()
    df.loc[missing, "inchikey"] = df.loc[missing, "smiles"].map(ikey14)
    df = df.dropna(subset=["inchikey", "smiles"])
    df["ikey14"] = df.inchikey.str[:14]

    msg = pd.read_csv(data / "MassSpecGym.tsv", sep="\t", usecols=["inchikey", "smiles"])
    msg_keys = set(msg.inchikey.str[:14])
    df = df[~df.ikey14.isin(msg_keys)]
    counts["positive_not_in_msg"] = len(df)

    df = df[(df.adduct == "[M+H]+") & (df.spectype == "SINGLE_BEST_SCAN")]
    counts["MH_single_best_scan"] = len(df)
    counts["molecules_available"] = df.ikey14.nunique()

    rng = np.random.default_rng(args.seed)
    keys = np.sort(df.ikey14.unique())
    chosen = set(rng.choice(keys, size=min(args.n_mols, len(keys)), replace=False))
    sub = df[df.ikey14.isin(chosen)].copy()

    # One representative SMILES per molecule; theoretical [M+H]+ as the prediction precursor.
    mol_smiles = sub.groupby("ikey14").smiles.first()
    mols = {k: Chem.MolFromSmiles(s) for k, s in mol_smiles.items()}
    mh_mz = {k: Descriptors.ExactMolWt(m) + PROTON for k, m in mols.items()}
    sub["mol_id"] = "msnlib_" + sub.ikey14
    sub["smiles_rep"] = sub.ikey14.map(mol_smiles)
    sub["theo_mz"] = sub.ikey14.map(mh_mz)
    sub["nce"] = sub.collision_energy.astype(float)
    sub["ev"] = [nce_to_ev(nce, mz) for nce, mz in zip(sub.nce, sub.theo_mz)]
    sub["heavy_atoms"] = sub.ikey14.map({k: m.GetNumHeavyAtoms() for k, m in mols.items()})
    sub["num_rings"] = sub.ikey14.map({k: m.GetRingInfo().NumRings() for k, m in mols.items()})

    # Novelty vs MassSpecGym: max Tanimoto (Morgan r=2, 2048 bits) to any MSG molecule.
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    msg_fps = [gen.GetFingerprint(m) for m in
               (Chem.MolFromSmiles(s) for s in msg.smiles.drop_duplicates()) if m is not None]
    max_tani = {k: max(DataStructs.BulkTanimotoSimilarity(gen.GetFingerprint(m), msg_fps))
                for k, m in mols.items()}
    sub["max_tanimoto_msg"] = sub.ikey14.map(max_tani)

    labels = (
        sub.groupby("mol_id")
        .agg(smiles=("smiles_rep", "first"), evs=("ev", lambda x: sorted(set(x))))
        .reset_index()
    )
    labels = pd.DataFrame({
        "spec": labels.mol_id,
        "smiles": labels.smiles,
        "ionization": "[M+H]+",
        "collision_energies": labels.evs.map(lambda evs: str([str(e) for e in evs])),
        "instrument": "Orbitrap",
    })
    labels.to_csv(out / "labels.tsv", sep="\t", index=False)
    sub.drop(columns=["ionmode", "spectype", "adduct"]).to_parquet(out / "spectra.parquet")

    counts["molecules_selected"] = len(labels)
    counts["spectra_selected"] = len(sub)
    pd.Series(counts).to_csv(out / "filter_counts.tsv", sep="\t", header=False)
    print(pd.Series(counts).to_string())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default="eval_msnlib/data")
    p.add_argument("--out-dir", default="eval_msnlib/subset_500")
    p.add_argument("--n-mols", type=int, default=500)
    p.add_argument("--seed", type=int, default=0)
    main(p.parse_args())
