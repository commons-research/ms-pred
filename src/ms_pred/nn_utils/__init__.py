import importlib

from .nn_utils import *
try:
    from .tune_utils import *
except ModuleNotFoundError as err:
    if err.name != "ray":
        raise
try:
    from .base_hyperopt import *
except ModuleNotFoundError as err:
    if err.name != "ray":
        raise
from .transformer_layer import *
from .form_embedder import *
from .tensor_ops import *

# dgl-based helpers load on first access, so importing nn_utils does not need dgl
# (docs/adr/0001-remove-dgl-glacier-first.md). Without dgl, access raises an error
# naming the legacy-dgl extra.
_LEGACY_DGL_ATTRS = {
    "MolDGLGraph": "mol_graph",
    "connected_components": "dgl_graph_ops",
    "batch_remove_single_atoms": "dgl_graph_ops",
    "slice_batched_graph": "dgl_graph_ops",
    "batched_mask_subgraph": "dgl_graph_ops",
    "frag_to_form_vec": "dgl_graph_ops",
    "msg_passing_frag_graph_hash": "dgl_graph_ops",
}


def __getattr__(name):
    if name not in _LEGACY_DGL_ATTRS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = importlib.import_module(f"{__name__}.{_LEGACY_DGL_ATTRS[name]}")
    return getattr(module, name)
