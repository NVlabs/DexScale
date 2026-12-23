"""Run shipped native lifecycle methods without importing Kit in CPU CI."""

import ast
import importlib.util
import json
import subprocess
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest

PATCH = Path(__file__).parents[1] / "patches/isaaclab-stage-reuse.patch"


def method(path, name, namespace):
    # Reconstruct full methods: a valid patch can reuse trailing context or split
    # one method across several hunks. Executing only '+' lines truncates them.
    header = f"diff --git a/{path} b/{path}\n"
    section = header + PATCH.read_text().split(header, 1)[1].split("\ndiff --git ", 1)[0]
    parts = Path(path).parts
    spec = importlib.util.find_spec(parts[2])
    assert spec is not None and spec.submodule_search_locations
    source_root = Path(spec.submodule_search_locations[0]).parents[2]
    base = json.loads(PATCH.with_suffix(".json").read_text())["base_commit"]
    # Read the recorded base even when this environment already has the patch.
    source = subprocess.run(
        ["git", "-C", str(source_root), "-c", f"safe.directory={source_root}", "show", f"{base}:{path}"],
        check=True,
        stdout=subprocess.PIPE,
    ).stdout
    with tempfile.TemporaryDirectory() as directory:
        target = Path(directory) / path
        target.parent.mkdir(parents=True)
        target.write_bytes(source)
        subprocess.run(
            ["git", "apply"], input=section + "\n", text=True, cwd=directory, check=True, capture_output=True
        )
        tree = ast.parse(target.read_text())
    function = next(node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef) and node.name == name)
    function.decorator_list = []
    exec("from __future__ import annotations\n" + ast.unparse(function), namespace)
    return namespace[name]


def context(events, *, rendering=False):
    return SimpleNamespace(
        cfg=SimpleNamespace(enable_stage_reuse=True),
        _reuse_failed=False,
        _is_reusing_stage=False,
        _interactive_scene=None,
        _environment_views={},
        is_playing=lambda: True,
        is_rendering=rendering,
        _visualizers=[],
        _clear_articulation_ordering_names=lambda: events.append("clear_names"),
        initialize_pending_views=lambda: events.append("bind"),
        backend_manager=SimpleNamespace(
            begin_environment_reuse=lambda: events.append("restore"),
            end_environment_reuse=lambda: events.append("end"),
            edit_stage=lambda edit: (events.append("edit_boundary"), edit()),
        ),
    )


def reuse_method():
    return contextmanager(method("source/isaaclab/isaaclab/sim/simulation_context.py", "reuse_stage", {}))


def test_scene_edit_precedes_constructor_and_binding():
    events = []
    sim = context(events)

    def edit():
        assert not sim._is_reusing_stage
        events.append("usd")

    with reuse_method()(sim, scene_edit=edit):
        assert sim._is_reusing_stage
        events.append("construct")
    assert events == ["restore", "edit_boundary", "usd", "clear_names", "construct", "bind", "end"]
    assert not sim._is_reusing_stage


def test_unchanged_reuse_has_no_edit_boundary():
    events = []
    with reuse_method()(context(events)):
        events.append("construct")
    assert events == ["restore", "construct", "bind", "end"]


def test_rendered_scene_refuses_before_any_mutation():
    events = []
    with pytest.raises(RuntimeError, match="headless"):
        with reuse_method()(context(events, rendering=True), scene_edit=lambda: events.append("usd")):
            pytest.fail("must reject")
    assert events == []


def test_failed_edit_taints_context_and_does_not_bind():
    events = []
    sim = context(events)

    def edit():
        raise ValueError("failed USD edit")

    with pytest.raises(ValueError, match="failed USD"):
        with reuse_method()(sim, scene_edit=edit):
            pytest.fail("must not construct")
    assert sim._reuse_failed and not sim._is_reusing_stage
    assert "bind" not in events
    assert events[-1] == "end"


def test_backend_without_implementation_refuses():
    edit = method("source/isaaclab/isaaclab/physics/physics_manager.py", "edit_stage", {})
    with pytest.raises(NotImplementedError, match="scene"):
        edit(type("NewtonManager", (), {}), lambda: pytest.fail("must not edit"))


def test_physx_drains_property_updates_before_deletion_and_initializes_new_bodies():
    # Model the reproduced native hazard: restored COM writes are pending until
    # a positive step; new tensor transforms are invalid until the next step.
    state = {"pending": True, "new": False, "valid": True}
    events = []

    def step():
        state["pending"] = False
        if state["new"]:
            state["valid"] = True
        events.append("step")

    def edit():
        assert not state["pending"], "must finish restored COM writes before deleting bodies"
        state.update(new=True, valid=False)
        events.append("edit")

    cls = SimpleNamespace(
        _sim=object(),
        step=step,
        _invalidate_views=lambda: events.append("invalidate"),
        _bind_simulation_view=lambda sim, stage_id: events.append(("bind", sim, stage_id)),
        _stage_id=123,
        _view_created=False,
    )
    omni = SimpleNamespace(
        physics=SimpleNamespace(tensors=SimpleNamespace(reset=lambda: events.append("reset"))),
        physx=SimpleNamespace(
            get_physx_simulation_interface=lambda: SimpleNamespace(
                flush_changes=lambda: events.append("flush"),
            )
        ),
    )
    boundary = method(
        "source/isaaclab_isaacsim/isaaclab_isaacsim/physics/physx_manager.py",
        "edit_stage",
        {
            "omni": omni,
        },
    )
    boundary(cls, edit)
    assert state["valid"], "replacement wrappers must never observe uninitialized transforms"
    assert cls._view_created
    assert events == ["step", "invalidate", "reset", "edit", "flush", "reset", ("bind", cls._sim, 123), "step"]


def test_physx_bind_publishes_backend_to_scene_data():
    backend = object()
    sim = SimpleNamespace(
        stage=object(), get_or_create_backend=lambda cfg: backend if cfg == {"stage_id": 123} else None
    )
    cls = SimpleNamespace(_scene_data_backend=SimpleNamespace(backend=None))
    usd = SimpleNamespace(
        PrimRange=SimpleNamespace(Stage=lambda stage, predicate: []), TraverseInstanceProxies=lambda: None
    )
    bind = method(
        "source/isaaclab_isaacsim/isaaclab_isaacsim/physics/physx_manager.py",
        "_bind_simulation_view",
        {"PhysxBackendCfg": lambda **kw: kw, "Usd": usd, "UsdPhysics": SimpleNamespace(RigidBodyAPI=None)},
    )
    bind(cls, sim, 123)
    assert cls.backend is cls._scene_data_backend.backend is backend


def test_reused_expression_resolves_on_the_explicit_stage(monkeypatch):
    current = {}

    @contextmanager
    def use_stage(stage):
        previous, current["stage"] = current["stage"], stage
        try:
            yield
        finally:
            current["stage"] = previous

    explicit = SimpleNamespace(prim=SimpleNamespace(IsValid=lambda: True))
    current["stage"] = SimpleNamespace(prim=SimpleNamespace(IsValid=lambda: True))
    sim = SimpleNamespace(is_reusing_stage=True, stage=explicit)
    # v3's resolver takes no stage argument; it reads the current one.
    queries = SimpleNamespace(
        resolve_matching_prims_from_source=lambda path, raise_if_no_matches: [(current["stage"].prim, path)]
    )
    reused = method(
        "source/isaaclab/isaaclab/sim/utils/prims.py",
        "_get_reused_prim",
        {"use_stage": use_stage, "__package__": "isaaclab.sim.utils"},
    )
    monkeypatch.setitem(sys.modules, "isaaclab", SimpleNamespace(cloner=SimpleNamespace(expand_env_regex_ns=str)))
    monkeypatch.setitem(
        sys.modules, "isaaclab.sim", SimpleNamespace(SimulationContext=SimpleNamespace(instance=lambda: sim))
    )
    monkeypatch.setitem(sys.modules, "isaaclab.sim.utils.queries", queries)
    assert reused("/World/envs/env_.*/Object", explicit) is explicit.prim


def test_edit_callback_cannot_construct_wrappers():
    events = []
    sim = context(events)
    with pytest.raises(RuntimeError, match="USD only"):
        with reuse_method()(sim, scene_edit=lambda: sim._environment_views.update(asset=1)):
            pytest.fail("must not construct")
    assert sim._reuse_failed
    assert "bind" not in events
