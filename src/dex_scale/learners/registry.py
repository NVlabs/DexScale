"""Registration and lazy discovery of learner implementations."""

from __future__ import annotations

from typing import TYPE_CHECKING

from dex_scale._registry import _Registry

if TYPE_CHECKING:
    from .base import Learner

# Keep extensions registered when this module is explicitly reloaded.
if "_registry" not in globals():
    _registry: _Registry[Learner] = _Registry("learner", {
        "dex_rl": ("dex_scale.learners.dex_rl", "DexRLLearner"),
    })

register_learner = _registry.register
get_learner = _registry.get
list_learners = _registry.list
load_builtins = _registry.load_builtins
clear = _registry.clear
