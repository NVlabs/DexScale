"""Tests for the learner and rollout lifecycle hook framework.

Covers the user-facing contract (Hook subclass + HookSpec at the call
site, no strings) and the framework's internal serialization /
dispatch.

Each test exercises one concrete property — see the docstring on each
class. Failures of any of these properties would silently break the
extension point, so this file is the canonical spec.
"""
from __future__ import annotations

import pytest


# ─── Test fixtures: a couple of hooks for the framework to exercise ──


def _make_fixtures():
    """Create fresh Hook subclasses for each test so state doesn't
    leak across tests via module-level class attributes."""
    from dex_scale.lifecycle import Hook, HookContext

    class RecordingHook(Hook):
        """Logs every phase it receives. Used to verify dispatch."""
        def __init__(self, tag: str = "default"):
            self.tag = tag
            self.calls: list[tuple[str, dict]] = []

        def on_rollout_setup_complete(self, ctx: HookContext) -> None:
            self.calls.append(("rollout.setup_complete", dict(ctx.data)))

        def on_learner_setup_complete(self, ctx: HookContext) -> None:
            self.calls.append(("learner.setup_complete", dict(ctx.data)))

    class CrashingHook(Hook):
        """Always raises — used to verify isolation."""
        def on_learner_setup_complete(self, ctx):
            raise RuntimeError("intentional test crash")

    class UnrelatedHook(Hook):
        """No overrides — used to verify the dispatcher skips it."""

    return RecordingHook, CrashingHook, UnrelatedHook


# ──────────────────────────────────────────────────────────────────────


class TestHookSpec:
    """``HookSpec`` carries class objects, validates them eagerly."""

    def test_accepts_hook_subclass(self):
        from dex_scale.lifecycle import HookSpec
        RecordingHook, _, _ = _make_fixtures()
        spec = HookSpec(RecordingHook, args={"tag": "x"})
        assert spec.cls is RecordingHook
        assert spec.args == {"tag": "x"}

    def test_rejects_non_hook_class(self):
        from dex_scale.lifecycle import HookSpec
        with pytest.raises(TypeError, match="must be a subclass"):
            HookSpec(int)

    def test_rejects_instance_not_class(self):
        """A passed-in *instance* is not a class — must reject."""
        from dex_scale.lifecycle import HookSpec
        RecordingHook, _, _ = _make_fixtures()
        with pytest.raises(TypeError, match="must be a subclass"):
            HookSpec(RecordingHook())  # type: ignore[arg-type]

    def test_rejects_non_class_object(self):
        from dex_scale.lifecycle import HookSpec
        with pytest.raises(TypeError, match="must be a subclass"):
            HookSpec("just a string")  # type: ignore[arg-type]


class _WireRoundTripHook:
    """Top-level dummy referenced by wire round-trip tests. Defined
    here (module-level) so importlib + getattr can resolve it — closure-
    scoped fixtures have a qualname like ``func.<locals>.X`` that the
    wire decoder can't walk to."""
    pass


# Actually a Hook subclass — set up after Hook is importable.
def _ensure_wire_hook_subclass():
    from dex_scale.lifecycle import Hook
    global _WireRoundTripHook
    if not (isinstance(_WireRoundTripHook, type) and issubclass(_WireRoundTripHook, Hook)):
        class _WireHook(Hook):
            def __init__(self, tag: str = "default"):
                self.tag = tag

        _WireHook.__module__ = __name__
        _WireHook.__qualname__ = "_WireRoundTripHook"
        globals()["_WireRoundTripHook"] = _WireHook
    return _WireRoundTripHook


class TestWireRoundTrip:
    """``HookSpec`` ↔ wire (JSON-style dict) round-trip preserves identity."""

    def test_round_trip_preserves_class(self):
        from dex_scale.lifecycle import HookSpec
        cls = _ensure_wire_hook_subclass()

        original = HookSpec(cls, args={"tag": "x"})
        wire = original.to_wire()
        # Wire format is purely strings + json-safe types.
        assert isinstance(wire["module"], str)
        assert isinstance(wire["qualname"], str)
        assert wire["args"] == {"tag": "x"}

        rebuilt = HookSpec.from_wire(wire)
        assert rebuilt.cls is cls
        assert rebuilt.args == {"tag": "x"}


class TestDispatch:
    """The dispatcher fires only overridden methods, swallows errors,
    respects phase filters."""

    def test_dispatch_only_fires_overridden_methods(self):
        """``UnrelatedHook`` overrides nothing — must not be called."""
        from dex_scale.lifecycle import Phase
        from dex_scale.lifecycle.hook import dispatch, instantiate_hooks, HookSpec
        RecordingHook, _, UnrelatedHook = _make_fixtures()
        hooks = instantiate_hooks([
            HookSpec(RecordingHook),
            HookSpec(UnrelatedHook),
        ])
        dispatch(hooks, Phase.LEARNER_SETUP_COMPLETE,
                 source=None, run_dir="/tmp/run", iteration=42)
        # Recording fired, unrelated didn't (just verifying it didn't crash).
        recording = next(h for h in hooks if isinstance(h, RecordingHook))
        assert recording.calls == [
            ("learner.setup_complete", {"iteration": 42}),
        ]

    def test_crashing_hook_is_isolated(self):
        """A crash in one hook must not prevent later hooks from firing."""
        from dex_scale.lifecycle import Phase
        from dex_scale.lifecycle.hook import dispatch, instantiate_hooks, HookSpec
        RecordingHook, CrashingHook, _ = _make_fixtures()
        hooks = instantiate_hooks([
            HookSpec(CrashingHook),    # crashes first
            HookSpec(RecordingHook),   # must still fire
        ])
        # No raise.
        dispatch(hooks, Phase.LEARNER_SETUP_COMPLETE,
                 source=None, run_dir="/tmp/run")
        recording = hooks[1]
        assert len(recording.calls) == 1

    def test_dispatch_order_preserved(self):
        from dex_scale.lifecycle import Phase
        from dex_scale.lifecycle.hook import dispatch, instantiate_hooks, HookSpec
        RecordingHook, _, _ = _make_fixtures()
        seen: list[str] = []

        class _Probe(RecordingHook):
            def on_learner_setup_complete(self, ctx):
                seen.append(self.tag)

        hooks = instantiate_hooks([
            HookSpec(_Probe, args={"tag": "a"}),
            HookSpec(_Probe, args={"tag": "b"}),
            HookSpec(_Probe, args={"tag": "c"}),
        ])
        dispatch(hooks, Phase.LEARNER_SETUP_COMPLETE,
                 source=None, run_dir="/tmp/run")
        assert seen == ["a", "b", "c"]


class TestInstantiation:
    """``instantiate_hooks`` constructs one Hook per spec; bad
    constructors log + skip."""

    def test_args_forwarded_to_init(self):
        from dex_scale.lifecycle.hook import instantiate_hooks, HookSpec
        RecordingHook, _, _ = _make_fixtures()
        [hook] = instantiate_hooks([HookSpec(RecordingHook, args={"tag": "x"})])
        assert hook.tag == "x"

    def test_failing_constructor_logged_and_skipped(self):
        from dex_scale.lifecycle import Hook
        from dex_scale.lifecycle.hook import instantiate_hooks, HookSpec
        RecordingHook, _, _ = _make_fixtures()

        class _Bad(Hook):
            def __init__(self):
                raise RuntimeError("boom")

        # One bad spec + one good — only the good one survives.
        hooks = instantiate_hooks([
            HookSpec(_Bad),
            HookSpec(RecordingHook),
        ])
        assert len(hooks) == 1
        assert isinstance(hooks[0], RecordingHook)


class TestPhaseEnum:
    """``Phase`` is a string enum — value form is the dotted name."""

    def test_method_name_derived_from_value(self):
        from dex_scale.lifecycle import Phase
        assert Phase.ROLLOUT_SETUP_COMPLETE.method_name == "on_rollout_setup_complete"
        assert Phase.LEARNER_SETUP_COMPLETE.method_name == "on_learner_setup_complete"

    def test_value_is_dotted_string(self):
        from dex_scale.lifecycle import Phase
        assert Phase.LEARNER_SETUP_COMPLETE.value == "learner.setup_complete"


class TestDeploymentArtifacts:
    """The dextrah hook exports the rollout program's deployment plan into
    the artifacts dir that ``UploadArtifactsDir`` ships."""

    def test_exports_rollout_program_plan_into_artifacts_dir(self, tmp_path, monkeypatch):
        import json
        import sys
        import types

        from dex_scale.integrations.dex import DeploymentArtifacts
        from dex_scale.lifecycle import Phase
        from dex_scale.lifecycle.hook import dispatch

        def export_program_deployment_plan(program, task, run_dir):
            path = f"{run_dir}/deployment_plan.json"
            with open(path, "w") as f:
                json.dump({"program": program, "task": task}, f)
            return path

        artifacts = types.ModuleType("dextrah.training.dex_rl_artifacts")
        artifacts.export_program_deployment_plan = export_program_deployment_plan
        monkeypatch.setitem(sys.modules, "dextrah.training.dex_rl_artifacts", artifacts)
        workflow = tmp_path / "run.yaml"
        workflow.write_text("workflow")
        rollout = types.SimpleNamespace(
            task="Dextrah-KukaAllegro-Pose-Lift-Program",
            env=types.SimpleNamespace(unwrapped=types.SimpleNamespace(program="lift-program")),
        )

        hook = DeploymentArtifacts(include_workflow_yaml=True, workflow_yaml_path=str(workflow))
        dispatch([hook], Phase.ROLLOUT_SETUP_COMPLETE, source=rollout, run_dir=str(tmp_path))

        out_dir = tmp_path / "artifacts"
        assert json.loads((out_dir / "deployment_plan.json").read_text()) == {
            "program": "lift-program", "task": "Dextrah-KukaAllegro-Pose-Lift-Program"}
        assert (out_dir / "workflow.yaml").read_text() == "workflow"
