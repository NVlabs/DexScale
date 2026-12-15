"""Async-orchestration console fields live in dex_scale, not dex_rl.

``async_perf_segment`` renders the learner's throughput / idle / backlog /
staleness (+ phase timings) with its OWN styling and is injected into dex_rl's
``PrintLogger`` via its ``extra_segments`` hook — so dex_scale neither pollutes
the algorithm-side logger with orchestration concepts nor reaches into its
internals (the segment takes only the metrics dict).
"""
from __future__ import annotations

import contextlib
import io

from dex_scale.utils.async_console import async_perf_segment


def test_renders_async_perf_fields():
    s = async_perf_segment(
        {"Perf/learner_fps": 12345.0, "Perf/learner_idle_ratio": 0.25,
         "Perf/backlog_batches": 1.5, "Perf/version_gap_max": 3})
    assert "learner_fps:" in s and "12k" in s
    assert "idle:" in s and "25%" in s
    assert "backlog:" in s and "1.5" in s
    assert "stale:" in s and "3" in s


def test_empty_without_async_keys():
    # Sync run: no Perf/learner_fps → no-op segment (safe to always register).
    assert async_perf_segment({"Perf/fps_rollout": 1000.0}) == ""


def test_phase_line_only_when_present():
    base = {"Perf/learner_fps": 1000.0}
    assert "phases" not in async_perf_segment(base)
    s = async_perf_segment(
        {**base, "Perf/t_iteration_ms": 42.0, "Perf/t_algo_update_ms": 10.0})
    assert "phases (ms):" in s and "iter=42" in s and "algo=10" in s
    assert s.count("\n") == 1  # phase breakdown on its own second line


def test_integrates_with_printlogger():
    from dex_rl.utils.logger import PrintLogger

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        PrintLogger(num_updates=10, extra_segments=[async_perf_segment]).log(
            {"Env/ep_rew_mean": 1.0, "Perf/learner_fps": 5000.0,
             "Perf/backlog_batches": 0.0}, step=1)
    out = buf.getvalue()
    assert "learner_fps:" in out and "5k" in out
