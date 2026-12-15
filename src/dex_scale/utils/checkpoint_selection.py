"""Persist a pinned run's best-score history independently of its resumed weights."""

import os
import sys
from collections.abc import Hashable
from enum import Enum
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import torch

SELECTION_FILE = "checkpoint_selection.pth"


def load_selection(entity: str | None, project: str, run_id: str) -> dict[str, Any] | None:
    """Read current run history; transport errors must not reset the best score."""
    import wandb
    from dex_rl.utils.checkpoint import download_run_file, retry_wandb_api_call
    from dex_rl.utils.logger import WandbConfig, effective_run_identity

    identity = effective_run_identity(WandbConfig(enabled=True, entity=entity, project=project, run_id=run_id))
    api = wandb.Api(timeout=120)
    runs = retry_wandb_api_call(
        lambda: list(api.runs(f"{identity.entity}/{identity.project}", filters={"name": identity.run_id})),
        what="checkpoint selection run lookup",
    )
    if not runs:
        return None
    if len(runs) != 1 or runs[0].id != run_id:
        raise RuntimeError("checkpoint selection lookup returned a different run")
    run = runs[0]
    files = retry_wandb_api_call(lambda: list(run.files()), what="checkpoint selection listing")
    selected = next((file for file in files if file.name == SELECTION_FILE), None)
    if selected is None:
        if any(file.name.startswith("nn/best_") and file.name.endswith(".pth") for file in files):
            raise RuntimeError("pinned run has best checkpoints but no selection history; use a new run ID")
        return None
    with TemporaryDirectory(prefix="dex-scale-selection-") as directory:
        download_run_file(selected, directory, run=run)
        state = torch.load(Path(directory) / SELECTION_FILE, map_location="cpu", weights_only=True)
        encoding = state.pop("group_encoding")
        if encoding != 1:
            raise ValueError(f"unsupported checkpoint selection group encoding: {encoding}")
        for field in ("best_score", "best_ema"):
            state[field] = {_decode_group(key): value for key, value in state[field].items()}
        return state


def persist_selection(run_dir: Path, state: dict[str, Any]) -> None:
    """Save and queue history after every checkpoint selection change, including best-only saves."""
    import wandb

    run_dir.mkdir(parents=True, exist_ok=True)
    path = run_dir / SELECTION_FILE
    staging = path.with_suffix(".tmp")
    encoded = dict(state, group_encoding=1)
    for field in ("best_score", "best_ema"):
        encoded[field] = {_encode_group(key): value for key, value in state[field].items()}
    torch.save(encoded, staging)
    os.replace(staging, path)
    if wandb.run is not None:
        wandb.save(str(path), base_path=str(run_dir), policy="now")


def _encode_group(group: Hashable) -> tuple:
    """Encode task-defined enum keys without putting executable globals in the pickle."""
    if isinstance(group, Enum):
        cls = type(group)
        return ("enum", cls.__module__, cls.__qualname__, group.name)
    if group is None or type(group) in (str, int, float, bool, bytes):
        return ("scalar", group)
    if isinstance(group, tuple):
        return ("tuple", tuple(_encode_group(item) for item in group))
    if isinstance(group, frozenset):
        return ("frozenset", tuple(_encode_group(item) for item in group))
    raise TypeError(f"unsupported pinned-run checkpoint group: {type(group).__name__}")


def _decode_group(encoded: tuple) -> Hashable:
    kind, *values = encoded
    if kind == "scalar":
        return values[0]
    if kind == "tuple":
        return tuple(_decode_group(item) for item in values[0])
    if kind == "frozenset":
        return frozenset(_decode_group(item) for item in values[0])
    if kind == "enum":
        module, qualified_name, member = values
        # Only classes already loaded by the task are eligible. Never import downloaded names.
        namespace = vars(sys.modules[module]) if module in sys.modules else {}
        cls = None
        for name in qualified_name.split("."):
            cls = namespace.get(name)
            if not isinstance(cls, type):
                raise ValueError(f"checkpoint group enum is not loaded: {module}.{qualified_name}")
            namespace = vars(cls)
        if not issubclass(cls, Enum):
            raise ValueError(f"checkpoint group is not an enum: {module}.{qualified_name}")
        return cls.__members__[member]
    raise ValueError(f"unknown checkpoint selection group encoding: {kind}")
