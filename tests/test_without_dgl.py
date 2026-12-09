"""GLACIER and the shared nn utilities in an environment without dgl (ADR 0001).

Each case runs in a fresh interpreter in which ``import dgl`` fails the way it does
when dgl is not installed, so the checks hold whether or not dgl is installed here.
"""
import subprocess
import sys
import textwrap

import pytest

pytest.importorskip("torch")

_HIDE_DGL = """
import sys

class _DglNotInstalled:
    def find_spec(self, name, path=None, target=None):
        if name == "dgl" or name.startswith("dgl."):
            raise ModuleNotFoundError(f"No module named {name!r}", name=name)
        return None

sys.meta_path.insert(0, _DglNotInstalled())
"""


def _run_without_dgl(code: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-c", _HIDE_DGL + textwrap.dedent(code)],
        capture_output=True,
        text=True,
        timeout=300,
    )


def test_glacier_imports_without_dgl():
    result = _run_without_dgl(
        """
        import ms_pred.glacier.dataset
        import ms_pred.glacier.joint_model
        assert "dgl" not in sys.modules
        """
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize(
    "dgl_use",
    [
        "nn_utils.MolDGLGraph",
        "nn_utils.batch_remove_single_atoms",
        "nn_utils.MoleculeGNN(hidden_size=8)",
        "importlib.import_module('ms_pred.nn_utils.dgl_modules')",
    ],
)
def test_dgl_based_nn_utils_name_the_legacy_dgl_extra(dgl_use):
    result = _run_without_dgl(
        f"""
        import importlib
        from ms_pred import nn_utils
        try:
            {dgl_use}
        except ModuleNotFoundError as err:
            print(err)
        """
    )
    assert result.returncode == 0, result.stderr
    assert "legacy-dgl" in result.stdout
