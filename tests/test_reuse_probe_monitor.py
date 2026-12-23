"""The reuse probes' HotReuseMonitor classifies Isaac Lab Newton graph captures by their callers."""

import importlib.util
import json
import sys
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace

import pytest

_PROBE = Path(__file__).parents[1] / "scripts/utils/probe_hot_sim_identity.py"
_spec = importlib.util.spec_from_file_location("probe_hot_sim_identity", _PROBE)
assert _spec is not None and _spec.loader is not None
probe_hot_sim_identity = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(probe_hot_sim_identity)

# Stand-ins carry the native capture helper's frame locals and its immediate caller.
_WARP_SOURCE = """
def capture_begin():
    pass

def scoped_capture():
    capture_begin()
"""
_NEWTON_SOURCE = """
def capture_graph(device, fn, *, relaxed=False):
    scoped_capture()

def refit_bvh():
    capture_graph(None, lambda: None)
"""
_QUERY_SOURCE = """
def render(refit):
    if refit:
        refit_bvh()
    capture_graph(None, lambda: None)
"""


def _module(name: str, source: str, namespace: dict[str, object]) -> dict[str, object]:
    namespace["__name__"] = name
    exec(compile(source, f"<{name}>", "exec"), namespace)
    return namespace


_warp = _module("warp._src.context", _WARP_SOURCE, {})
_newton = _module("isaaclab_newton.physics.newton_backend", _NEWTON_SOURCE, {"scoped_capture": _warp["scoped_capture"]})
_queries = [
    _module(name, _QUERY_SOURCE, {"capture_graph": _newton["capture_graph"], "refit_bvh": _newton["refit_bvh"]})
    for name in (
        "isaaclab_newton.renderers.newton_warp_renderer",
        "isaaclab_newton.sensors.ray_caster.newton_raycast_sensor",
        "isaaclab_newton.sensors.frame_transformer.frame_transformer",
    )
]


def _query() -> None:
    pass


def _refit() -> None:
    pass


_BEGIN = "graph_capture:warp._src.context.capture_begin"


@pytest.mark.parametrize(
    ("action", "expected"),
    [
        # A fresh camera on retained physics captures only its own query graph.
        (lambda: _queries[0]["render"](False), {}),
        # The BVH refit graph is keyed by the shared physics state, so its recapture is a rebuild.
        (lambda: _queries[0]["render"](True), {_BEGIN: 1}),
        (lambda: _newton["capture_graph"](None, _query), {_BEGIN: 1}),
        (lambda: _newton["capture_graph"](None, _refit), {_BEGIN: 1}),
        (lambda: _newton["refit_bvh"](), {_BEGIN: 1}),
        (lambda: _queries[1]["render"](False), {}),
        (lambda: _queries[2]["render"](False), {}),
    ],
    ids=["query_graph", "bvh_refit_recapture", "capture_outside_query", "capture_refit", "physics_graph", "raycast", "frames"],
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


def test_identity_tracks_native_instance_graphs_and_ignores_state_swap() -> None:
    backend = SimpleNamespace(**{
        name: object() for name in (
            "solver", "actuators", "contacts", "collision_pipeline", "model", "control", "state_0", "state_1"
        )
    })
    backend.graphs = {("simulate", 1): object()}
    manager = SimpleNamespace(__module__="isaaclab_newton.physics.newton_manager", backend=backend)
    context = SimpleNamespace(backend_manager=manager)
    before = probe_hot_sim_identity.sim_identity(context, include_graph_buffers=False)
    assert json.loads(json.dumps(before)) == before
    backend.state_0, backend.state_1 = backend.state_1, backend.state_0
    swapped = probe_hot_sim_identity.sim_identity(context, include_graph_buffers=False)
    assert probe_hot_sim_identity.identity_changes(before, swapped) == []
    backend.graphs[("simulate", 1)] = object()
    replaced = probe_hot_sim_identity.sim_identity(context, include_graph_buffers=False)
    assert probe_hot_sim_identity.identity_changes(before, replaced) == ["physics"]
