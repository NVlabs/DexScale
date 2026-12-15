"""Project-wide debug flag for dex_scale.

Single env var, single function. Set ``DEX_SCALE_DEBUG=1`` to enable
diagnostic / safety paths that are pure overhead in production:

  * Per-iter alignment checks in ``SharedPolicy``
  * IPC fingerprint prints
  * Slot-manager stats, P2P queue depths, buffer trace logs
  * Per-script tensor inventory dumps in the worker

Strict ``"1"`` semantics so ``DEX_SCALE_DEBUG=0`` reliably disables.

Usage::

    from dex_scale.utils.debug import is_debug_enabled
    if is_debug_enabled():
        _emit_diagnostic(...)
"""
from __future__ import annotations

import os


_ENABLED = os.environ.get("DEX_SCALE_DEBUG") == "1"


def is_debug_enabled() -> bool:
    """Return True iff ``DEX_SCALE_DEBUG=1`` at process start."""
    return _ENABLED


__all__ = ["is_debug_enabled"]
