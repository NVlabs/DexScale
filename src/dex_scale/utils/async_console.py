"""Console rendering for the async learner's orchestration metrics.

These fields — learner throughput, producer/consumer overlap (idle), buffer
backlog, policy staleness, and the per-phase timing breakdown — are produced by
the dex_scale async learner loop, not by the dex_rl algorithm. They're rendered
here and injected into dex_rl's ``PrintLogger`` via its ``extra_segments`` hook,
so the algorithm-side logger stays agnostic of orchestration concepts.
"""
from __future__ import annotations

import os
from types import SimpleNamespace
from typing import Dict

# Self-contained ANSI palette so this segment owns its styling and never reaches
# into dex_rl's logger internals. Honored NO_COLOR aside, codes are always on to
# match the force-colored learner console line this is appended to.
_ENABLED = os.environ.get("NO_COLOR") is None
_c = SimpleNamespace(**{
    name: (code if _ENABLED else "")
    for name, code in {
        "RESET": "\033[0m", "DIM": "\033[2m", "GREEN": "\033[32m",
        "BGREEN": "\033[92m", "YELLOW": "\033[33m", "CYAN": "\033[36m",
        "MAGENTA": "\033[35m", "BLUE": "\033[34m",
    }.items()
})


def _fps(v: float) -> str:
    return (f"{v/1e6:.2f}M" if v >= 1e6
            else f"{v/1e3:.0f}k" if v >= 1000
            else f"{v:.0f}")


def async_perf_segment(metrics: Dict[str, float]) -> str:
    """Render the async learner's perf fields (+ optional phase line).

    A ``PrintLogger`` extra-segment: takes the metrics dict and returns the
    string to append, styling it with this module's own palette. Returns ``""``
    when the async keys are absent (e.g. sync runs), so it's a safe no-op to
    always register.
    """
    c = _c
    tput = metrics.get("Perf/learner_fps")
    s = ""
    if tput is not None:
        s += f"  {c.DIM}learner_fps:{c.RESET} {c.BGREEN}{_fps(tput)}{c.RESET}"
        # learner_fps is replay-inclusive; the two columns after it say how much
        # of it is new data and how many times the acquired round had been read.
        fresh = metrics.get("Perf/fresh_transitions_per_s")
        if fresh is not None:
            s += f"  {c.DIM}fresh:{c.RESET} {c.BGREEN}{_fps(fresh)}{c.RESET}"
        reads = metrics.get("Perf/batch_times_trained_mean")
        if reads is not None:
            s += f"  {c.DIM}reads:{c.RESET} {c.YELLOW}{reads:.1f}{c.RESET}"
        idle = metrics.get("Perf/learner_idle_ratio")
        if idle is not None:
            s += f"  {c.DIM}idle:{c.RESET} {c.YELLOW}{idle*100:.0f}%{c.RESET}"
        backlog = metrics.get("Perf/backlog_batches")
        if backlog is not None:
            s += f"  {c.DIM}backlog:{c.RESET} {c.CYAN}{backlog:.1f}{c.RESET}"
        vgap = metrics.get("Perf/version_gap_max")
        if vgap is not None:
            s += f"  {c.DIM}stale:{c.RESET} {c.MAGENTA}{vgap}{c.RESET}"

    # Per-phase timing breakdown (ms), only when the learner emits it
    # (DEX_SCALE_DEBUG=1). Second indented line keeps the main line readable —
    # tells whether a slow iter is in the rollout wait, algo update, policy
    # save (IPC publish), or consume+barrier (cross-rank sync).
    t_iter = metrics.get("Perf/t_iteration_ms")
    if t_iter is not None:
        def _ms(v):
            if v is None:
                return "—"
            return f"{v:.0f}" if v >= 1 else f"{v:.1f}"
        g = metrics.get
        s += (
            f"\n      {c.DIM}phases (ms):{c.RESET}"
            f" wait={_ms(g('Perf/t_rollout_wait_ms'))}"
            f" bufupd={_ms(g('Perf/t_buffer_update_ms'))}"
            f" algo={_ms(g('Perf/t_algo_update_ms'))}"
            f" save={_ms(g('Perf/t_policy_save_ms'))}"
            f" cons={_ms(g('Perf/t_consume_ms'))}"
            f" post={_ms(g('Perf/t_post_ms'))}"
            f" {c.DIM}|{c.RESET} iter={_ms(t_iter)}"
        )
    return s
