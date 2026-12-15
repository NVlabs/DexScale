"""Learner and rollout lifecycle hooks.

Public extension surface for hooking into learner and rollout lifecycle events
(rollout / learner setup-complete, training-iteration end, checkpoint
save, shutdown) without modifying dex_scale. Subclass :class:`Hook`,
implement the ``on_<process>_<lifecycle>`` methods you care about, and
reference your class in :class:`ExperimentConfig.hooks` via
:class:`HookSpec`. No registries, no string-to-function indirection —
the experiment config carries the class object directly.

See :class:`Hook` for the full method surface and
:class:`HookContext` for what handlers receive.
"""
from dex_scale.lifecycle.hook import (
    Hook,
    HookContext,
    HookSpec,
    Phase,
)

__all__ = ["Hook", "HookContext", "HookSpec", "Phase"]
