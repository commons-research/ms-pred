"""The devices the ``ms-pred glacier`` tests run on, as the command-line flags that select them.

The ``device`` fixture in ``conftest.py`` runs a test once per device: CPU always, GPU under the
``gpu`` marker (skipped without CUDA).
"""
from typing import NamedTuple


class Device(NamedTuple):
    trainer_flags: list[str]  # for glacier train and finetune
    inference_flag: str  # for glacier predict and retrieve


CPU = Device(["--accelerator", "cpu"], "--no-gpu")
GPU = Device(["--accelerator", "gpu", "--devices", "1"], "--gpu")
