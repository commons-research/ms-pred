"""Spectrum-label bookkeeping shared by the fragment-tree datasets; no dgl dependency."""
import copy
from abc import ABC, abstractmethod
import logging
from pathlib import Path

import pandas as pd
from torch.utils.data.dataset import Dataset

import ms_pred.common as common


class DAGDataset(Dataset, ABC):
    """DAGDataset."""

    def __init__(
        self,
        df: pd.DataFrame,
        magma_h5: Path,
        magma_map: dict,
        num_workers=0,
        use_ray: bool = False,
        **kwargs,
    ):
        """__init__.

        Args:
            df (pd.DataFrame): df
            magma_map (dict): magma_map
            num_workers:
            use_ray (bool): use_ray
            kwargs:
        """
        self.df = df.copy()
        if "instrument" not in self.df.columns:
            self.df["instrument"] = "Orbitrap"  # assumes Orbitrap instrument if missing
        self.num_workers = num_workers
        self.magma_h5 = magma_h5
        self.magma_map = magma_map
        if 'collision' in list(self.magma_map.keys())[0]:  # spec_id_collision 11.magma
            valid_spec_ids = set([common.rm_collision_str(i) for i in self.magma_map])
        else:  # spec_id.magma
            valid_spec_ids = set(self.magma_map.keys())
        if 'instrument' not in self.df.columns:
            self.df['instrument'] = 'Unknown'

        valid_specs = [(i in valid_spec_ids and inst in common.instrument2onehot_pos) for i, inst in self.df[["spec", "instrument"]].values]
        self.df_sub = self.df[valid_specs]
        
        if len(self.df_sub) == 0:
            self.spec_names = []
            self.name_to_dict = {}
        else:
            ori_label_map = self.df_sub.set_index("spec").drop("collision_energies", axis=1).to_dict(orient="index") # labels without collision energy
            self.spec_names = []
            self.name_to_dict = {}
            for i in self.magma_map:
                ori_id = common.rm_collision_str(i)
                if ori_id in ori_label_map:
                    self.spec_names.append(i)
                    self.name_to_dict[i] = copy.deepcopy(ori_label_map[ori_id])

        for i in self.name_to_dict:
            self.name_to_dict[i]["magma_file"] = self.magma_map[i]

        logging.info("%s of %s entries have %s trees.", len(self.df_sub), len(self.df), len(self.spec_names))

        adduct_map = dict(self.df[["spec", "ionization"]].values)
        self.name_to_adduct = {
            i: adduct_map[common.rm_collision_str(i)] for i in self.spec_names
        }
        self.name_to_adducts = {
            i: common.ion2onehot_pos[self.name_to_adduct[i]] for i in self.spec_names
        }
        instrument_map = dict(self.df[["spec", "instrument"]].values)
        self.name_to_instrument = {
            i: instrument_map[common.rm_collision_str(i)] for i in self.spec_names
        }

        self.name_to_instruments = {
            i: common.instrument2onehot_pos[self.name_to_instrument[i]] for i in self.spec_names
        }

        self.name_to_smiles = {k: v['smiles'] for k, v in self.name_to_dict.items()}
        self.name_to_precursors = {k: v['precursor'] for k, v in self.name_to_dict.items()}
        

    @abstractmethod
    def load_tree(self, x):
        ...

    def read_fn(self, x):
        return self.read_tree(self.load_tree(x))

    def __len__(self):
        return len(self.spec_names)

    def __getitem__(self, idx: int):
        """__getitem__."""

        # name = copy.deepcopy(self.spec_names[idx])
        # adduct = copy.deepcopy(self.name_to_adducts[name])
        # dgl_entry = copy.deepcopy(self.dgl_trees[idx])

        name = self.spec_names[idx]
        adduct = self.name_to_adducts[name]
        precursor = self.name_to_precursors[name]
        instrument = self.name_to_instruments[name]

        dgl_entry = self.read_fn(name)["dgl_tree"]
        # dgl_entry = self.dgl_trees[idx]

        outdict = {"name": name, "adduct": adduct, "precursor": precursor, 
                   "instrument": instrument}

        # Convert this into a list of graphs with a list of targets
        outdict.update(dgl_entry)
        return outdict

    def get_node_feats(self) -> int:
        """get_node_feats."""
        return self.tree_processor.get_node_feats()
