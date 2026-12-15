"""Registration and lazy discovery of rollout implementations."""

from __future__ import annotations

from typing import TYPE_CHECKING

from dex_scale._registry import _Registry

if TYPE_CHECKING:
    from .base import Rollout

# Keep extensions registered when this module is explicitly reloaded.
if "_registry" not in globals():
    _registry: _Registry[Rollout] = _Registry("rollout", {
        "dex_rl": ("dex_scale.rollouts.dex_rl", "DexRLRollout"),
    })

register_rollout = _registry.register
def get_rollout(name: str) -> type[Rollout]:
    # The recorder is a worker role, not an experiment rollout catalog entry.
    if name == "dex_rl_recorder" and name not in _registry.classes:
        from importlib import import_module
        _registry.load_builtins("dex_rl")
        cls = import_module("dex_scale.rollouts.recorder").DexRLRecorder
        _registry.classes.setdefault(name, cls)
    return _registry.get(name)

list_rollouts = _registry.list
load_builtins = _registry.load_builtins
clear = _registry.clear
