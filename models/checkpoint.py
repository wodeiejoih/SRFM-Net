"""Portable model weights and resumable training state."""

import os
import random
from contextlib import nullcontext
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch

from .networks import unwrap


def load_checkpoint(path, model):
    """Load plain weights or a STADE-CDNet training checkpoint, on CPU."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)

    context = nullcontext()
    if hasattr(torch.serialization, "safe_globals"):
        core = np._core if hasattr(np, "_core") else np.core
        scalar = core.multiarray.scalar
        allowed = [scalar, np.dtype, type(np.dtype("float32")), type(np.dtype("float64"))]
        if scalar.__module__.startswith("numpy._core") and hasattr(
            torch.serialization, "get_unsafe_globals_in_checkpoint"
        ):
            allowed.append((scalar, "numpy.core.multiarray.scalar"))
        context = torch.serialization.safe_globals(allowed)

    with context:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    state = checkpoint.get("model_G_state_dict", checkpoint.get("state_dict", checkpoint))
    if state and all(key.startswith("module.") for key in state):
        state = {key[7:]: value for key, value in state.items()}
    unwrap(model).load_state_dict(state, strict=True)
    return checkpoint


def save_checkpoint(path, state):
    """Publish a checkpoint only after torch.save has completed."""
    with NamedTemporaryFile(dir=path.parent, delete=False, suffix=".tmp") as file:
        tmp = Path(file.name)
    try:
        torch.save(state, tmp)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def random_state(device):
    algorithm, keys, pos, has_normal, cached = np.random.get_state()
    return {
        "python": random.getstate(),
        "numpy": (algorithm, keys.tolist(), pos, has_normal, cached),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if device.type == "cuda" else [],
    }


def restore_random_state(state, device):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if device.type == "cuda":
        for index, value in enumerate(state["cuda"][: torch.cuda.device_count()]):
            torch.cuda.set_rng_state(value, index)
