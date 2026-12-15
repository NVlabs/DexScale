"""NVTX range helper for nsys traces.

Two tiers:
- Always-on coarse zones (phase markers): ~10-50 ns per push/pop, negligible.
- DEX_SCALE_DEBUG-gated fine zones (per-kernel, per-minibatch): skipped in prod.

Usage:
    from dex_scale.utils.nvtx import nvtx_range

    with nvtx_range("learner.iter"):
        with nvtx_range("algo_update"):
            ...
        with nvtx_range("mb_0", debug_only=True):  # only when DEX_SCALE_DEBUG=1
            ...
"""

from contextlib import contextmanager

import torch

from dex_scale.utils.debug import is_debug_enabled


@contextmanager
def nvtx_range(name: str, debug_only: bool = False):
    """Emit an NVTX range visible to nsys.

    Args:
        name: Range label shown in the nsys timeline.
        debug_only: If True, only emit when ``DEX_SCALE_DEBUG=1``. Use for
            inner-loop annotations that would bloat the trace at production
            cadence (per-kernel, per-minibatch, per-env-step).
    """
    if debug_only and not is_debug_enabled():
        yield
        return
    torch.cuda.nvtx.range_push(name)
    try:
        yield
    finally:
        torch.cuda.nvtx.range_pop()
