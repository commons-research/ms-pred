"""dgl access for models not yet ported off it (docs/adr/0001-remove-dgl-glacier-first.md)."""


def require_dgl():
    """Import dgl, or explain that it comes only with the ``legacy-dgl`` extra."""
    try:
        import dgl
    except ModuleNotFoundError as err:
        if err.name != "dgl":
            raise
        raise ModuleNotFoundError(
            "This model needs dgl, which is only installed with the legacy-dgl extra: "
            "pip install 'ms_pred[legacy-dgl]'",
            name="dgl",
        ) from err
    return dgl
