"""Exercise the real worker/executor loop with CPU stand-ins for Isaac's state."""

import sys
from importlib import import_module
from types import ModuleType, SimpleNamespace

import pytest
import torch

from dex_scale.sim_worker.script_executor import ScriptExecutor, ScriptRequest
from dex_scale.utils import sim_lifecycle


@pytest.fixture
def worker(tmp_path, monkeypatch):
    module = import_module("dex_scale.sim_worker.worker")
    state = ModuleType("worker_sim_lifecycle_state")
    state.stage = 1
    state.stage_up_axis = "Z"
    state.attached_stage = None
    state.transitions = []
    state.seen = None
    state.playing = True
    state.prims = {"ant"}
    state.idle_snapshots = []

    class Context:
        _instance = None

        def __init__(self):
            self.stage = state.stage
            type(self)._instance = self
            state.playing = True
            state.prims = {"ant"}

        @classmethod
        def instance(cls):
            return cls._instance

        @classmethod
        def clear_instance(cls):
            state.transitions.append("clear_context")
            cls._instance = None

        def stop(self):
            stop_timeline()

    Context()
    state.Context = Context
    def stop_timeline():
        state.transitions.append("stop_timeline")
        state.playing = False

    monkeypatch.setattr(module, "_ISAAC_IMPORT_ERROR", None)
    monkeypatch.setattr(sim_lifecycle, "_simulation_context", lambda: Context, raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setitem(sys.modules, state.__name__, state)

    def create_stage():
        state.transitions.append("new_stage")
        state.stage += 1
        state.stage_up_axis = "Y"  # USD's default before Isaac Lab configures the stage.
        return state

    isaac_utils = ModuleType("isaaclab.sim.utils")
    isaac_utils.create_new_stage = create_stage
    monkeypatch.setitem(sys.modules, "isaaclab.sim.utils", isaac_utils)
    pxr = ModuleType("pxr")
    pxr.UsdGeom = SimpleNamespace(
        Tokens=SimpleNamespace(z="Z"),
        SetStageUpAxis=lambda stage, axis: setattr(stage, "stage_up_axis", axis),
    )
    cache = SimpleNamespace(GetId=lambda stage: SimpleNamespace(ToLongInt=lambda: stage.stage))
    pxr.UsdUtils = SimpleNamespace(StageCache=SimpleNamespace(Get=lambda: cache))
    def attach(stage_id):
        assert state.stage_up_axis == "Z"
        state.attached_stage = stage_id
    usd = ModuleType("omni.usd")
    usd.get_context = lambda: SimpleNamespace(attach_stage_with_callback=attach)
    omni = ModuleType("omni")
    omni.usd = usd
    monkeypatch.setitem(sys.modules, "omni", omni)
    monkeypatch.setitem(sys.modules, "omni.usd", usd)
    monkeypatch.setitem(sys.modules, "pxr", pxr)
    from dex_scale.utils import isaaclab_cleanup

    monkeypatch.setattr(isaaclab_cleanup, "purge_omni_stat_cache", lambda: None)

    class Environment:
        def __init__(self):
            self.context = Context.instance() or Context()
            self.closed = False

    state.Environment = Environment

    def release_environment(env):
        state.transitions.append("release_environment")
        env.closed = True
        state.env_released = True

    monkeypatch.setattr(sim_lifecycle, "release_environment", release_environment, raising=False)
    monkeypatch.setattr(sim_lifecycle, "clear_process_caches", lambda: None)

    instance = object.__new__(module.DexScaleSimWorker)
    instance.running = True
    instance.shutdown_requested = False
    instance.enable_http = True
    instance.polling_interval = 1

    def update():
        if instance.executor.script_queue.empty() and instance.executor.currently_executing is None:
            state.idle_snapshots.append((Context.instance(), state.playing, set(state.prims)))
            instance.running = False

    instance.simulation_app = SimpleNamespace(update=update)
    paths = [tmp_path / name for name in ("scripts", "completed", "failed")]
    for path in paths:
        path.mkdir()
    instance.executor = ScriptExecutor(*paths, instance.simulation_app, None, enable_interrupt_trace=False)
    instance.executor.reload_prefixes.clear()
    monkeypatch.setattr(instance.executor, "scan_for_scripts", lambda: None)
    return instance, state


@pytest.mark.parametrize("failure", ["RuntimeError('failed job')", "KeyboardInterrupt('interrupted job')"])
def test_failed_reuse_clears_context_before_replacing_stage(worker, failure):
    instance, state = worker
    first = instance.executor.script_dir / "first.py"
    first.write_text(f"raise {failure}\n")
    second = instance.executor.script_dir / "second.py"
    second.write_text("import worker_sim_lifecycle_state as s\ns.seen = s.Context.instance()\ns.Context()\n")
    instance.executor.script_queue.put(ScriptRequest(first, create_new_stage=False, reuse_sim=True))
    instance.executor.script_queue.put(ScriptRequest(second, create_new_stage=False, reuse_sim=True))
    instance.run()
    assert state.seen is None
    assert state.transitions.index("clear_context") < state.transitions.index("new_stage")
    assert state.Context.instance() is None  # worker exit clears the second context


@pytest.mark.parametrize("reuse_next", [True, False])
def test_successful_reuse_preserves_context_only_for_another_reuse_job(worker, reuse_next):
    instance, state = worker
    live = state.Context.instance()
    first = instance.executor.script_dir / "first.py"
    first.write_text("pass\n")
    second = instance.executor.script_dir / "second.py"
    second.write_text("import worker_sim_lifecycle_state as s\ns.seen = s.Context.instance()\n")
    instance.executor.script_queue.put(ScriptRequest(first, create_new_stage=False, reuse_sim=True))
    instance.executor.script_queue.put(ScriptRequest(second, create_new_stage=False, reuse_sim=reuse_next))
    instance.run()
    assert state.seen is (live if reuse_next else None)
    assert state.Context.instance() is None


def _completed_request(instance, name, *, reuse_sim=False, create_new_stage=True):
    path = instance.executor.script_dir / name
    path.write_text(
        "import worker_sim_lifecycle_state as s\n"
        "import weakref\n"
        "from dex_scale.utils import sim_lifecycle\n"
        "s.transitions.append('script_start')\n"
        "env = s.Environment()\n"
        "s.context = env.context\n"
        "s.env_ref = weakref.ref(env)\n"
        "sim_lifecycle.release_environment(env)\n"
        "del env\n"
        "s.transitions.append('script_finished')\n"
    )
    return ScriptRequest(path, reuse_sim=reuse_sim, create_new_stage=create_new_stage)


def test_first_fresh_job_releases_env_but_preserves_stage_and_timeline_while_idle(worker):
    instance, state = worker
    request = _completed_request(instance, "fresh.py")
    instance.executor.script_queue.put(request)
    instance.run()

    context, playing, prims = state.idle_snapshots[0]
    assert context is state.context
    assert playing is True
    assert prims == {"ant"}
    finished = state.transitions.index("script_finished")
    assert "new_stage" not in state.transitions[finished:]
    assert state.env_released
    assert state.env_ref() is None
    # Final worker shutdown still releases the context.
    assert state.Context.instance() is None


def test_fresh_stage_is_z_up_and_attached_before_script_entry(worker):
    instance, state = worker
    path = instance.executor.script_dir / "camera.py"
    path.write_text(
        "import worker_sim_lifecycle_state as s\n"
        "s.axis_at_script_start = s.stage_up_axis\n"
        "s.attached_at_script_start = s.attached_stage\n"
    )
    assert instance.executor.execute_script(ScriptRequest(path, create_new_stage=True))
    # Kit otherwise schedules a Y→Z camera conversion after the environment
    # has already set its Z-up camera pose, putting the viewer below ground.
    assert state.axis_at_script_start == "Z"
    assert state.attached_at_script_start == state.stage


@pytest.mark.parametrize("reuse_next", [False, True])
def test_incoming_job_alone_decides_when_to_clear_the_preserved_scene(worker, reuse_next):
    instance, state = worker
    executor = instance.executor
    assert executor.execute_script(_completed_request(instance, "fresh.py"))
    parked_context = state.context
    parked_stage = parked_context.stage
    assert state.env_ref() is None
    assert state.playing and state.prims == {"ant"}
    assert state.transitions[-1] == "script_finished"

    next_path = executor.script_dir / "next.py"
    next_path.write_text(
        "import worker_sim_lifecycle_state as s\n"
        "s.transitions.append('next_started')\n"
        "s.seen = s.Context.instance()\n"
    )
    boundary = len(state.transitions)
    assert executor.execute_script(ScriptRequest(
        next_path, reuse_sim=reuse_next, create_new_stage=not reuse_next))
    changes = state.transitions[boundary:]
    if reuse_next:
        assert state.seen is parked_context
        assert state.stage == parked_stage
        assert "new_stage" not in changes
        assert "stop_timeline" not in changes
        assert "clear_context" not in changes
        assert state.prims == {"ant"} and state.playing
    else:
        assert state.seen is None
        assert changes.index("clear_context") < changes.index("new_stage") < changes.index("next_started")


def test_reuse_entry_does_not_replace_or_reattach_stage(worker):
    instance, state = worker
    context = state.Context.instance()
    instance.executor.prepare_simulation(reuse_sim=True, create_new_stage=False)
    assert state.Context.instance() is context
    assert state.attached_stage is None
    assert state.transitions == []


def test_canonical_script_binding_exposes_the_active_request(worker):
    instance, state = worker
    script = instance.executor.script_dir / "bindings.py"
    script.write_text(
        "import worker_sim_lifecycle_state as s\n"
        "assert 'dex_worker' not in globals()\n"
        "s.seen = dex_scale_sim_worker.current_request\n"
    )
    request = ScriptRequest(script, create_new_stage=False, reuse_sim=True)
    instance.executor.script_queue.put(request)
    instance.run()
    assert state.seen is request
