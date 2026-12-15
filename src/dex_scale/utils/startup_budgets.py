"""The four startup budgets, spelled once.

``ExperimentConfig`` field defaults, the orchestrator / manager constructor
defaults and the runners' argparse ``default=`` / ``help=`` all read these,
so ``dex_scale launch`` of a config and a hand-run runner agree on what a
budget is when nobody sets it. ``budget()`` is the one parser: a budget is a
finite, non-negative number of seconds, and a bad value fails loud instead
of turning a wait (or the fleet barrier) off behind a healthy-looking log.
"""
from __future__ import annotations

import math

STARTUP_TIMEOUT_S = 900.0
"""Node-local: env_info exchange, learner buffer ready, policy metadata sync."""

LEARNER_READY_TIMEOUT_S = 3600.0
"""Fleet startup barrier: env-build skew between nodes. 0 = off."""

RDZV_TIMEOUT_S = 1800.0
"""torchrun c10d rendezvous join window: pod-boot / launch-loop skew."""

PG_TIMEOUT_S = 600.0
"""torch process-group timeout: init_process_group and the NCCL watchdog."""


def budget(name: str, value, *, zero_ok: bool = False) -> float:
    """``value`` as seconds, or ValueError naming the budget and the value."""
    try:
        seconds = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be seconds as a number, got {value!r}") from None
    if not math.isfinite(seconds) or seconds < 0.0 or (seconds == 0.0 and not zero_ok):
        rule = ">= 0 (0 = off)" if zero_ok else "> 0"
        raise ValueError(f"{name} must be {rule}, got {value!r}")
    return seconds
