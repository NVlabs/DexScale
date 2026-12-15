"""CPU tests for dex-scale decisions and delegation to Isaac Lab's lifecycle API."""

import contextlib
import gc
import logging
import sys
import types
import weakref
from unittest.mock import Mock

import pytest

from dex_scale.utils import sim_lifecycle
from dex_scale.utils.env_reuse import SimBuild

BUILD = SimBuild("Ant", {}, {})


class _FakeTimeline:
    def __init__(self):
        self.playing = True
        self.stops = 0

    def stop(self):
        self.stops += 1
        self.playing = False


class _FakeSimContext:
    """Only the public native API used by dex-scale's lifecycle adapter."""

    _instance = None
    cleared_instance = 0

    def __init__(self):
        self.timeline = _FakeTimeline()
        self.is_reusing_stage = False
        self.reuse_events = []

    @contextlib.contextmanager
    def reuse_stage(self):
        self.reuse_events.append("enter")
        self.is_reusing_stage = True
        try:
            yield
        finally:
            self.is_reusing_stage = False
            self.reuse_events.append("exit")

    def stop(self):
        self.timeline.stop()

    @classmethod
    def instance(cls):
        return cls._instance

    @classmethod
    def clear_instance(cls):
        cls.cleared_instance += 1
        cls._instance = None


@pytest.fixture
def patched(monkeypatch):
    _FakeSimContext.cleared_instance = 0
    _FakeSimContext._instance = _FakeSimContext()
    monkeypatch.setattr(sim_lifecycle, "_simulation_context", lambda: _FakeSimContext)
    return _FakeSimContext, _FakeSimContext.instance().timeline


def test_release_delegates_to_unwrapped_native_detach(patched):
    SC, timeline = patched
    native_env = types.SimpleNamespace(detach=Mock(), close=Mock())
    wrapper = types.SimpleNamespace(unwrapped=native_env, close=Mock())

    sim_lifecycle.release_environment(wrapper)

    native_env.detach.assert_called_once_with()
    native_env.close.assert_not_called()
    wrapper.close.assert_not_called()
    assert timeline.stops == 0 and timeline.playing
    assert SC.cleared_instance == 0


def test_release_propagates_native_detach_failure(patched):
    native_env = types.SimpleNamespace(detach=Mock(side_effect=RuntimeError("native detach failed")))
    with pytest.raises(RuntimeError, match="native detach failed"):
        sim_lifecycle.release_environment(types.SimpleNamespace(unwrapped=native_env))
    native_env.detach.assert_called_once_with()


def test_adopt_keeps_singleton_visible_and_uses_native_scope(patched):
    SC, timeline = patched
    sim = SC.instance()
    original_instance = SC.instance.__func__
    with sim_lifecycle.adopt_live_sim_context():
        assert SC.instance() is sim
        assert SC.instance() is sim
        assert sim.is_reusing_stage
        assert sim.reuse_events == ["enter"]
    assert sim.reuse_events == ["enter", "exit"]
    assert not sim.is_reusing_stage
    assert SC.instance.__func__ is original_instance
    assert timeline.stops == 0 and SC.cleared_instance == 0


def test_adopt_unwinds_native_scope_when_constructor_fails(patched):
    SC, timeline = patched
    sim = SC.instance()
    with pytest.raises(ValueError, match="environment constructor failed"):
        with sim_lifecycle.adopt_live_sim_context():
            assert sim.is_reusing_stage
            raise ValueError("environment constructor failed")
    assert not sim.is_reusing_stage
    assert sim.reuse_events == ["enter", "exit"]
    assert SC.instance() is sim and timeline.stops == 0


def test_adopt_noop_when_no_live_context(patched):
    SC, timeline = patched
    stale = SC.instance()
    SC._instance = None
    with sim_lifecycle.adopt_live_sim_context():
        assert SC.instance() is None
    assert timeline.stops == 0
    assert stale.reuse_events == []


def test_full_teardown_stops_clears_then_pumps_native_callbacks(patched):
    SC, timeline = patched
    app = Mock()
    sim_lifecycle.full_teardown(app=app)
    assert timeline.stops == 1
    assert SC.cleared_instance == 1
    assert SC.instance() is None
    assert app.update.call_count == 2


@pytest.fixture
def cyclic_context(patched, monkeypatch):
    SC, timeline = patched

    class Owner:
        pass

    SC.instance().backend = Owner()
    SC.instance().physics_view = Owner()

    def register_render_callback(sim: _FakeSimContext) -> None:
        sim.render_callbacks = {"video_pump": lambda _event: sim.timeline.playing}

    register_render_callback(SC.instance())
    refs = {
        "context": weakref.ref(SC.instance()),
        "backend": weakref.ref(SC.instance().backend),
        "physics_view": weakref.ref(SC.instance().physics_view),
    }
    observed = []
    native_collect = Mock(wraps=gc.collect)

    @classmethod
    def clear_instance(cls) -> None:
        instance = cls._instance
        instance.physics_view = None
        cls._instance = None
        del instance
        native_collect()
        observed.append({name: ref() is None for name, ref in refs.items()})

    monkeypatch.setattr(SC, "clear_instance", clear_instance)
    return SC, timeline, refs, observed, native_collect


def test_full_teardown_releases_context_before_native_collection(cyclic_context):
    _, timeline, _, observed, native_collect = cyclic_context
    app = Mock()

    sim_lifecycle.full_teardown(app=app)

    assert observed == [{"context": True, "backend": True, "physics_view": True}]
    native_collect.assert_called_once_with()
    assert timeline.stops == 1
    assert app.update.call_count == 2


@pytest.mark.parametrize("mode", ["fresh", "missing_build", "incompatible"])
def test_replacement_factory_starts_after_old_context_collection(cyclic_context, mode):
    SC, _, refs, observed, native_collect = cyclic_context
    if mode == "incompatible":
        sim_lifecycle.record_reuse_build(SimBuild("DifferentTask", {}, {}))
    built = object()

    def build_env():
        assert SC.instance() is None
        assert all(ref() is None for ref in refs.values())
        return built

    assert sim_lifecycle.create_or_adopt_env(
        reuse_sim=mode != "fresh", reuse_build=BUILD, build_env=build_env, log=lambda _message: None
    ) is built
    assert observed == [{"context": True, "backend": True, "physics_view": True}]
    native_collect.assert_called_once_with()


def test_full_teardown_noop_without_context(patched):
    SC, timeline = patched
    SC._instance = None
    app = Mock()
    sim_lifecycle.full_teardown(app=app)
    assert timeline.stops == 0
    assert SC.cleared_instance == 0
    app.update.assert_not_called()


def test_full_teardown_clears_context_after_stop_callback_failure(patched, monkeypatch):
    SC, _ = patched
    app = Mock()
    monkeypatch.setattr(SC.instance(), "stop", Mock(side_effect=ValueError("visualizer stop failed")))

    with pytest.raises(ValueError, match="visualizer stop failed"):
        sim_lifecycle.full_teardown(app=app)

    assert SC.cleared_instance == 1
    assert SC.instance() is None
    assert app.update.call_count == 2


def test_full_teardown_propagates_failure_while_context_is_still_live(patched, monkeypatch):
    SC, _ = patched

    def fail_close():
        raise RuntimeError("physics shutdown failed")

    monkeypatch.setattr(SC, "clear_instance", fail_close)
    with pytest.raises(RuntimeError, match="physics shutdown failed"):
        sim_lifecycle.full_teardown()


def test_full_teardown_accepts_service_error_after_context_is_cleared(patched, monkeypatch):
    SC, _ = patched

    def cleared_with_error():
        SC._instance = None
        raise RuntimeError("service shutdown failed")

    monkeypatch.setattr(SC, "clear_instance", cleared_with_error)
    sim_lifecycle.full_teardown()
    assert SC.instance() is None


def test_reuse_build_stash_does_not_retain_context(patched):
    SC, _ = patched
    assert sim_lifecycle.get_reuse_build() is None
    sim_lifecycle.record_reuse_build(BUILD)
    assert sim_lifecycle.get_reuse_build() == BUILD
    ref = weakref.ref(SC.instance())
    SC._instance = None
    gc.collect()
    assert ref() is None
    assert sim_lifecycle.get_reuse_build() is None


def test_reuse_runs_complete_factory_inside_native_scope(patched):
    SC, _ = patched
    sim = SC.instance()
    sim_lifecycle.record_reuse_build(BUILD)
    calls = []

    def factory():
        assert SC.instance() is sim and sim.is_reusing_stage
        calls.append("full constructor")
        return object()

    first = sim_lifecycle.create_or_adopt_env(reuse_sim=True, reuse_build=BUILD, build_env=factory)
    second = sim_lifecycle.create_or_adopt_env(reuse_sim=True, reuse_build=BUILD, build_env=factory)
    assert first is not second
    assert calls == ["full constructor", "full constructor"]
    assert sim.reuse_events == ["enter", "exit", "enter", "exit"]


def test_failed_reuse_does_not_record_new_build(patched, monkeypatch):
    sim_lifecycle.record_reuse_build(BUILD)
    recorded = []
    monkeypatch.setattr(sim_lifecycle, "record_reuse_build", recorded.append)

    def factory():
        raise ValueError("bad constructor")

    with pytest.raises(ValueError, match="bad constructor"):
        sim_lifecycle.create_or_adopt_env(reuse_sim=True, reuse_build=BUILD, build_env=factory)
    assert recorded == []


def _wire_decision(monkeypatch, *, live, prev, reusable):
    """Mock create_or_adopt_env's collaborators; return a call tally."""
    import contextlib

    from dex_scale.utils import env_reuse

    calls = {"adopt": 0, "full_teardown": 0, "built": 0, "recorded": None}

    monkeypatch.setattr(sim_lifecycle, "live_sim_context", lambda: live)
    monkeypatch.setattr(sim_lifecycle, "get_reuse_build", lambda: prev)
    monkeypatch.setattr(sim_lifecycle, "record_reuse_build", lambda b: calls.__setitem__("recorded", b))
    monkeypatch.setattr(
        sim_lifecycle, "full_teardown", lambda *a, **k: calls.__setitem__("full_teardown", calls["full_teardown"] + 1)
    )

    @contextlib.contextmanager
    def _fake_adopt():
        calls["adopt"] += 1
        yield

    monkeypatch.setattr(sim_lifecycle, "adopt_live_sim_context", _fake_adopt)

    def _assert(a, b):
        if not reusable:
            raise env_reuse.EnvReuseRefused("cfg changed: env.reward_scale live=1 new=2")

    monkeypatch.setattr(sim_lifecycle, "assert_env_reusable", _assert)
    return calls


def _build_env(calls):
    def _mk():
        calls["built"] += 1
        return "ENV"

    return _mk


def test_decision_fresh_without_reuse_sim(monkeypatch):
    calls = _wire_decision(monkeypatch, live=object(), prev=object(), reusable=True)
    env = sim_lifecycle.create_or_adopt_env(reuse_sim=False, reuse_build=BUILD, build_env=_build_env(calls))
    assert env == "ENV"
    assert calls["adopt"] == 0 and calls["full_teardown"] == 1 and calls["built"] == 1
    assert calls["recorded"] == BUILD


def test_decision_reuse_when_guard_passes(monkeypatch):
    calls = _wire_decision(monkeypatch, live=types.SimpleNamespace(visualizers=[]), prev=object(), reusable=True)
    sim_lifecycle.create_or_adopt_env(reuse_sim=True, reuse_build=BUILD, build_env=_build_env(calls))
    assert calls["adopt"] == 1 and calls["full_teardown"] == 0 and calls["built"] == 1


def test_reward_config_edit_reconstructs_computation_on_retained_stage(patched, monkeypatch):
    SC, timeline = patched
    sim = SC.instance()
    before = SimBuild("Task", {"reward_cfg": {"yaw_weight": 1.5}}, {})
    after = SimBuild("Task", {"reward_cfg": {"yaw_weight": 3.0}}, {})
    monkeypatch.setattr(sim_lifecycle, "get_reuse_build", lambda: before)
    recorded = []
    monkeypatch.setattr(sim_lifecycle, "record_reuse_build", recorded.append)

    def factory():
        assert SC.instance() is sim and sim.is_reusing_stage
        weight = after.env_cfg["reward_cfg"]["yaw_weight"]
        return lambda yaw_error: weight * yaw_error

    reward = sim_lifecycle.create_or_adopt_env(reuse_sim=True, reuse_build=after, build_env=factory)
    assert reward(2.0) == 6.0
    assert sim.reuse_events == ["enter", "exit"]
    assert SC.cleared_instance == 0 and timeline.stops == 0
    assert recorded == [after]


def test_decision_fresh_when_guard_refuses(monkeypatch):
    calls = _wire_decision(monkeypatch, live=object(), prev=object(), reusable=False)
    logged = []
    sim_lifecycle.create_or_adopt_env(reuse_sim=True, reuse_build=BUILD, build_env=_build_env(calls), log=logged.append)
    assert calls["adopt"] == 0 and calls["full_teardown"] == 1 and calls["built"] == 1
    assert any("refused" in m for m in logged)


def test_decision_fresh_when_no_live_context(monkeypatch):
    calls = _wire_decision(monkeypatch, live=None, prev=None, reusable=True)
    sim_lifecycle.create_or_adopt_env(reuse_sim=True, reuse_build=BUILD, build_env=_build_env(calls))
    # nothing hot to tear down or adopt
    assert calls["adopt"] == 0 and calls["full_teardown"] == 0 and calls["built"] == 1


def test_decision_fresh_when_live_context_has_no_build_fingerprint(monkeypatch):
    calls = _wire_decision(monkeypatch, live=object(), prev=None, reusable=True)
    sim_lifecycle.create_or_adopt_env(reuse_sim=True, reuse_build=BUILD, build_env=_build_env(calls))
    assert calls["adopt"] == 0 and calls["full_teardown"] == 1 and calls["built"] == 1


def test_live_sim_context_helper(patched):
    SC, _ = patched
    assert sim_lifecycle.live_sim_context() is SC.instance()
    SC._instance = None
    assert sim_lifecycle.live_sim_context() is None


def test_build_fingerprint_does_not_follow_constructor_mutation(monkeypatch):
    from dex_scale.utils.env_reuse import SimBuild

    env_cfg = {"sim": {"physics": "newton"}}
    build = SimBuild(task_id="Ant", env_cfg=env_cfg, sim_cfg=env_cfg["sim"])
    recorded = []
    monkeypatch.setattr(sim_lifecycle, "live_sim_context", lambda: None)
    monkeypatch.setattr(sim_lifecycle, "record_reuse_build", recorded.append)

    def create():
        env_cfg["sim"]["physics"] = "resolved-manager-object"
        return object()

    sim_lifecycle.create_or_adopt_env(reuse_sim=False, reuse_build=build, build_env=create)
    assert recorded[0].env_cfg == {"sim": {"physics": "newton"}}
    assert recorded[0].sim_cfg == {"physics": "newton"}


def test_reuse_reports_only_completed_construction(monkeypatch):
    calls = _wire_decision(monkeypatch, live=object(), prev=object(), reusable=True)
    decisions = []
    sim_lifecycle.create_or_adopt_env(
        reuse_sim=True, reuse_build=BUILD, build_env=_build_env(calls),
        on_decision=decisions.append,
    )
    assert decisions == ['adopted retained simulation']

    decisions.clear()
    def fail():
        raise RuntimeError('construction failed')
    with pytest.raises(RuntimeError, match='construction failed'):
        sim_lifecycle.create_or_adopt_env(
            reuse_sim=True, reuse_build=BUILD, build_env=fail, on_decision=decisions.append,
        )
    assert not decisions


def test_scene_edit_requires_retained_context(monkeypatch):
    monkeypatch.setattr(sim_lifecycle, 'live_sim_context', lambda: None)
    edit = Mock()
    with pytest.raises(RuntimeError, match='retained simulation'):
        with sim_lifecycle.adopt_live_sim_context(scene_edit=edit):
            pytest.fail('must not construct')
    edit.assert_not_called()


def test_scene_edit_delegates_to_native_boundary(monkeypatch):
    events = []
    edit = Mock()

    @contextlib.contextmanager
    def reuse_stage(*, scene_edit):
        assert scene_edit is edit
        events.append('native')
        scene_edit()
        yield

    monkeypatch.setattr(sim_lifecycle, 'live_sim_context', lambda: types.SimpleNamespace(reuse_stage=reuse_stage))
    with sim_lifecycle.adopt_live_sim_context(scene_edit=edit):
        events.append('construct')
    edit.assert_called_once_with()
    assert events == ['native', 'construct']


# ==================== Replicator seeding around the build ====================
# The carb globalSeed pre-set silences only the no-graph error in rep.set_global_seed; after
# construction an EXISTING replicator graph is seeded explicitly (the pre-set made set_global_seed
# return before its graph write). The fake mirrors the real API:
# omni.replicator.core.utils.get_graph is get-or-create and returns None without a stage, so the
# probe is og.Controller().graph(path), never get_graph; set_global_seed raises ValueError without a graph.
class _Settings:
    def __init__(self):
        self.values = {}
        self.history = []

    def set_int(self, key, value):
        self.values[key] = value
        self.history.append(value)


@pytest.fixture
def fake_kit(monkeypatch, caplog):
    caplog.set_level(logging.INFO, logger=sim_lifecycle.__name__)
    settings = _Settings()
    state = {"stage": object(), "graph": None, "seeded": [], "created": 0}
    carb = types.ModuleType("carb")
    carb.settings = types.SimpleNamespace(get_settings=lambda: settings)
    omni = types.ModuleType("omni")
    usd = types.ModuleType("omni.usd")
    usd.get_context = lambda: types.SimpleNamespace(get_stage=lambda: state["stage"])
    graph_core = types.ModuleType("omni.graph.core")

    class _Controller:
        def graph(self, path):
            return state["graph"]
    graph_core.Controller = _Controller
    graph_pkg = types.ModuleType("omni.graph")
    replicator = types.ModuleType("omni.replicator")
    core = types.ModuleType("omni.replicator.core")
    utils = types.ModuleType("omni.replicator.core.utils")

    def get_graph(graph_path=None, is_hidden=False):        # the real contract: get-or-create, None without a stage
        if state["stage"] is None:
            return None
        if state["graph"] is None:
            state["graph"] = object()
            state["created"] += 1
        return state["graph"]

    def set_global_seed(seed):
        if settings.values.get(sim_lifecycle.REPLICATOR_SEED_SETTING) == seed:     # the real early return
            return
        settings.set_int(sim_lifecycle.REPLICATOR_SEED_SETTING, seed)
        if get_graph() is None:
            raise ValueError("Unable to retrieve replicator graph")
        state["seeded"].append(seed)

    utils.get_graph = get_graph
    core.utils = utils
    core.set_global_seed = set_global_seed
    omni.replicator = replicator
    omni.usd = usd
    omni.graph = graph_pkg
    replicator.core = core
    graph_pkg.core = graph_core
    for name, mod in (("carb", carb), ("omni", omni), ("omni.usd", usd), ("omni.graph", graph_pkg),
                      ("omni.graph.core", graph_core), ("omni.replicator", replicator),
                      ("omni.replicator.core", core), ("omni.replicator.core.utils", utils)):
        monkeypatch.setitem(sys.modules, name, mod)
    return settings, state


def test_preset_writes_the_setting(fake_kit):
    settings, _ = fake_kit
    assert sim_lifecycle.preset_replicator_seed(7) is True
    assert settings.values[sim_lifecycle.REPLICATOR_SEED_SETTING] == 7


def test_no_graph_means_no_reseed_and_no_graph_is_created(fake_kit, caplog):
    settings, state = fake_kit
    sim_lifecycle.preset_replicator_seed(7)
    assert sim_lifecycle.reseed_replicator_graph(7) is False
    assert state["seeded"] == [] and state["created"] == 0 and settings.history == [7]
    assert "skipped" in caplog.text


def test_a_present_graph_is_seeded_through_set_global_seed(fake_kit, caplog):
    settings, state = fake_kit
    sim_lifecycle.preset_replicator_seed(7)
    state["graph"] = object()
    assert sim_lifecycle.reseed_replicator_graph(7) is True
    assert settings.history == [7, 6, 7] and state["seeded"] == [7] and state["created"] == 0
    assert "seeded with 7" in caplog.text


def test_no_stage_means_skipped_not_raised(fake_kit, caplog):
    settings, state = fake_kit
    state["stage"] = None
    sim_lifecycle.preset_replicator_seed(3)
    assert sim_lifecycle.reseed_replicator_graph(3) is False
    assert state["seeded"] == [] and settings.values[sim_lifecycle.REPLICATOR_SEED_SETTING] == 3
    assert "skipped" in caplog.text


def test_set_global_seed_value_error_is_caught_and_the_preset_restored(fake_kit, monkeypatch, caplog):
    settings, state = fake_kit
    state["graph"] = object()

    def failing(seed):
        settings.set_int(sim_lifecycle.REPLICATOR_SEED_SETTING, seed)
        raise ValueError("Unable to retrieve replicator graph")
    monkeypatch.setattr(sys.modules["omni.replicator.core"], "set_global_seed", failing)
    sim_lifecycle.preset_replicator_seed(5)
    assert sim_lifecycle.reseed_replicator_graph(5) is False
    assert settings.values[sim_lifecycle.REPLICATOR_SEED_SETTING] == 5
    assert "skipped" in caplog.text


def test_without_kit_nothing_is_seeded(monkeypatch):
    monkeypatch.setitem(sys.modules, "carb", None)      # import raises ModuleNotFoundError
    monkeypatch.setitem(sys.modules, "omni", None)
    assert sim_lifecycle.preset_replicator_seed(3) is False
    assert sim_lifecycle.reseed_replicator_graph(3) is False


def test_the_move_off_step_lets_set_global_seed_past_its_early_return(fake_kit):
    settings, state = fake_kit
    sim_lifecycle.preset_replicator_seed(7)
    state["graph"] = object()
    sys.modules["omni.replicator.core"].set_global_seed(7)
    assert state["seeded"] == []
    assert sim_lifecycle.reseed_replicator_graph(7) is True
    assert state["seeded"] == [7] and settings.values[sim_lifecycle.REPLICATOR_SEED_SETTING] == 7


def _seeding_build(settings, state, seed, *, author_graph=True):
    """A build that runs Isaac Lab's own set_global_seed (DirectRLEnv.__init__) and may author a graph."""
    def build():
        assert settings.values[sim_lifecycle.REPLICATOR_SEED_SETTING] == seed     # pre-set happened first
        sys.modules["omni.replicator.core"].set_global_seed(seed)                # early return, no raise
        if author_graph:
            state["graph"] = object()                                            # e.g. camera annotators
        return "ENV"
    return build


@pytest.mark.parametrize("live,reuse_sim", [(None, False), (object(), True)], ids=["fresh", "adopted"])
def test_every_build_path_runs_between_preset_and_reseed(fake_kit, monkeypatch, live, reuse_sim):
    settings, state = fake_kit
    calls = _wire_decision(monkeypatch, live=live, prev=BUILD, reusable=True)
    env = sim_lifecycle.create_or_adopt_env(reuse_sim=reuse_sim, reuse_build=BUILD,
                                            build_env=_seeding_build(settings, state, 4), seed=4)
    assert env == "ENV" and state["seeded"] == [4] and state["created"] == 0
    assert calls["adopt"] == (1 if reuse_sim else 0)


def test_an_adopted_stage_carrying_the_previous_graph_gets_this_jobs_seed(fake_kit, monkeypatch):
    settings, state = fake_kit
    state["graph"] = object()                                                    # previous job's graph
    _wire_decision(monkeypatch, live=object(), prev=BUILD, reusable=True)
    sim_lifecycle.create_or_adopt_env(reuse_sim=True, reuse_build=BUILD,
                                      build_env=_seeding_build(settings, state, 9, author_graph=False), seed=9)
    assert state["seeded"] == [9] and settings.values[sim_lifecycle.REPLICATOR_SEED_SETTING] == 9


def test_a_build_without_a_graph_leaves_none(fake_kit, monkeypatch):
    settings, state = fake_kit
    _wire_decision(monkeypatch, live=None, prev=None, reusable=True)
    sim_lifecycle.create_or_adopt_env(reuse_sim=False, reuse_build=BUILD,
                                      build_env=_seeding_build(settings, state, 4, author_graph=False), seed=4)
    assert state["graph"] is None and state["created"] == 0 and state["seeded"] == []


@pytest.mark.parametrize("seed", [None, -1])
def test_without_a_usable_seed_replicator_is_left_alone(fake_kit, monkeypatch, seed):
    settings, state = fake_kit
    calls = _wire_decision(monkeypatch, live=None, prev=None, reusable=True)
    sim_lifecycle.create_or_adopt_env(reuse_sim=False, reuse_build=BUILD, build_env=_build_env(calls), seed=seed)
    assert settings.history == [] and state["seeded"] == [] and calls["built"] == 1


def test_without_kit_the_seeded_build_just_builds(monkeypatch):
    monkeypatch.setitem(sys.modules, "carb", None)
    monkeypatch.setitem(sys.modules, "omni", None)
    calls = _wire_decision(monkeypatch, live=None, prev=None, reusable=True)
    assert sim_lifecycle.create_or_adopt_env(reuse_sim=False, reuse_build=BUILD,
                                             build_env=_build_env(calls), seed=2) == "ENV"


@pytest.mark.parametrize("host", ["rollout", "evaluation", "standalone_evaluation"])
@pytest.mark.parametrize("retained_stage", [False, True])
@pytest.mark.parametrize("finalized_seed", [0, 11])
def test_factory_final_seed_drives_replicator(
    fake_kit, monkeypatch, host, retained_stage, finalized_seed
):
    """YAML/CLI/finalize seed precedence must reach both sides of gym.make."""
    import gymnasium
    from dex_rl.utils import env as env_module
    from dex_rl.utils import seed as seed_module

    from dex_scale.rollouts.dex_rl import DexRLRollout
    from dex_scale.runners.eval_policy import _build_env

    settings, state = fake_kit
    state["stage"] = object() if retained_stage else None
    state["graph"] = object() if retained_stage else None
    _wire_decision(
        monkeypatch, live=object() if retained_stage else None, prev=BUILD, reusable=True
    )
    env_cfg = types.SimpleNamespace(
        seed=None, sim=types.SimpleNamespace(enable_stage_reuse=False)
    )
    seeds_at_construction = []

    def finalize(_obs_groups):
        assert env_cfg.seed == 9
        env_cfg.seed = finalized_seed

    env_cfg.finalize = finalize

    def make_env(_task, *, cfg):
        # DirectRLEnv seeds Replicator before it creates a SimulationContext/stage.
        sys.modules["omni.replicator.core"].set_global_seed(cfg.seed)
        seeds_at_construction.append(cfg.seed)
        state["stage"] = object()
        state["graph"] = object()
        return types.SimpleNamespace(unwrapped=types.SimpleNamespace(cfg=cfg))

    monkeypatch.setitem(sys.modules, "isaaclab_tasks", types.ModuleType("isaaclab_tasks"))
    monkeypatch.setattr(gymnasium, "make", make_env)
    monkeypatch.setattr(env_module, "parse_isaac_env_cfg", lambda *args, **kwargs: env_cfg)
    monkeypatch.setattr(env_module, "TrainingEnv", lambda env, **kwargs: env)
    monkeypatch.setattr(env_module, "_print_engine", lambda env: None)
    monkeypatch.setattr(seed_module, "set_seed", lambda value, **kwargs: value)
    config = {"env": {"seed": 7}, "obs_groups": {"obs": ["policy"]}}
    overrides = ["env.seed=9"]

    if host == "rollout":
        rollout = DexRLRollout.__new__(DexRLRollout)
        rollout.task = "Example-Task"
        rollout.device = "cpu"
        rollout.worker_id = 0
        rollout.simulation_app = None
        rollout.preserve_simulation = False
        rollout.config = {
            "seed": 42, "envs_per_rollout": 4, "config_overrides": overrides, "reuse_sim": retained_stage
        }
        monkeypatch.setattr(rollout, "_load_task_config", lambda: config)
        monkeypatch.setattr(rollout, "_reuse_build", lambda: BUILD)
        monkeypatch.setattr(rollout, "_resolve_task_overrides", lambda cfg: [])
        rollout._create_environment()
    else:
        args = types.SimpleNamespace(task="Example-Task", device="cpu", num_envs=4, seed=42)
        worker = types.SimpleNamespace(
            current_request=types.SimpleNamespace(reuse_sim=retained_stage),
            simulation_app=None,
        )
        _build_env(args, overrides, config, worker=None if host == "standalone_evaluation" else worker)

    assert seeds_at_construction == [finalized_seed]
    assert settings.values[sim_lifecycle.REPLICATOR_SEED_SETTING] == finalized_seed
    assert state["seeded"] == [finalized_seed]


@pytest.mark.parametrize("seed", [None, -1])
def test_finalized_unresolved_seed_is_not_changed(fake_kit, seed):
    """Final env.seed=-1 is not the launcher's already-resolved -1 sentinel."""
    settings, state = fake_kit
    env_cfg = types.SimpleNamespace(seed=seed)
    with sim_lifecycle.seed_replicator_from_env() as finalized:
        finalized(env_cfg)
    assert env_cfg.seed == seed
    assert settings.history == []
    assert state["seeded"] == []


def test_finalized_seed_does_not_create_a_graph(fake_kit):
    settings, state = fake_kit
    with sim_lifecycle.seed_replicator_from_env() as finalized:
        finalized(types.SimpleNamespace(seed=0))
    assert settings.history == [0]
    assert state["graph"] is None and state["created"] == 0
    assert state["seeded"] == []


def test_failed_build_does_not_reseed_existing_graph(fake_kit):
    settings, state = fake_kit
    state["graph"] = object()
    with pytest.raises(RuntimeError, match="construction failed"):
        with sim_lifecycle.seed_replicator_from_env() as finalized:
            finalized(types.SimpleNamespace(seed=11))
            raise RuntimeError("construction failed")
    assert settings.history == [11]
    assert state["seeded"] == []


def test_finalized_seed_without_kit_leaves_build_untouched(monkeypatch):
    monkeypatch.setitem(sys.modules, "carb", None)
    reseed = Mock()
    monkeypatch.setattr(sim_lifecycle, "reseed_replicator_graph", reseed)
    with sim_lifecycle.seed_replicator_from_env() as finalized:
        finalized(types.SimpleNamespace(seed=0))
    reseed.assert_not_called()
