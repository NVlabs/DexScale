"""The reuse probes' HotReuseMonitor classifies Isaac Lab Newton graph captures by their callers."""

import importlib.util
import sys
from collections import Counter
from collections.abc import Callable
from pathlib import Path

import pytest

_PROBE = Path(__file__).parents[1] / "scripts/utils/probe_hot_sim_identity.py"
_spec = importlib.util.spec_from_file_location("probe_hot_sim_identity", _PROBE)
assert _spec is not None and _spec.loader is not None
probe_hot_sim_identity = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(probe_hot_sim_identity)

# Stand-ins carrying the module names and frame locals of Warp's capture entry and Isaac Lab v3's
# NewtonQueries.run_query / NewtonManager._capture_graph, which the monitor's profiler inspects.
_WARP_SOURCE = """
def capture_begin():
    pass

def scoped_capture():
    capture_begin()
"""
_NEWTON_SOURCE = """
def capture_graph(capture_target):
    scoped_capture()

def run_query(query, refit, refit_cached):
    if not refit_cached:
        capture_graph(refit)
    capture_graph(query)

def _capture_graph(capture_target):
    capture_graph(capture_target)
"""


def _module(name: str, source: str, namespace: dict[str, object]) -> dict[str, object]:
    namespace["__name__"] = name
    exec(compile(source, f"<{name}>", "exec"), namespace)
    return namespace


_warp = _module("warp._src.context", _WARP_SOURCE, {})
_newton = _module("isaaclab_newton.physics.newton_manager", _NEWTON_SOURCE, {"scoped_capture": _warp["scoped_capture"]})


def _query() -> None:
    pass


def _refit() -> None:
    pass


_BEGIN = "graph_capture:warp._src.context.capture_begin"


@pytest.mark.parametrize(
    ("action", "expected"),
    [
        # A fresh camera on retained physics captures only its own query graph.
        (lambda: _newton["run_query"](_query, _refit, True), {}),
        # The BVH refit graph is keyed by the shared physics state, so its recapture is a rebuild.
        (lambda: _newton["run_query"](_query, _refit, False), {_BEGIN: 1}),
        (lambda: _newton["capture_graph"](_query), {_BEGIN: 1}),
        (
            lambda: _newton["_capture_graph"](_refit),
            {_BEGIN: 1, "graph_capture:isaaclab_newton.physics.newton_manager._capture_graph": 1},
        ),
    ],
    ids=["query_graph", "bvh_refit_recapture", "capture_outside_query", "physics_graph"],
)
def test_monitor_counts_only_shared_graph_captures(action: Callable[[], None], expected: dict[str, int]) -> None:
    # The constructor registers a USD notice; the profiler under test needs only the counters.
    monitor = probe_hot_sim_identity.HotReuseMonitor.__new__(probe_hot_sim_identity.HotReuseMonitor)
    monitor.calls = Counter()
    monitor.reuse_requests = Counter()
    monitor.constructors = Counter()
    sys.setprofile(monitor._profile)
    try:
        action()
    finally:
        sys.setprofile(None)
    assert dict(monitor.calls) == expected
