"""A relaunch under a stable W&B run id rejoins its run and, with ``resume_own_run``, resumes
from the run's newest uploaded checkpoint; a run with none yet starts fresh."""

import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from dex_rl.utils.recovery import RecoveredBundle

from dex_scale.cluster.commands.launch import _build_orchestrator_args
from dex_scale.cluster.config import ExperimentConfig, NodeConfig, WandbConfig
from dex_scale.learners.dex_rl import DexRLLearner
from dex_scale.utils import wandb_utils
from dex_scale.utils.checkpoint_spec import (
    is_remote_checkpoint_spec,
    own_run_checkpoint,
    resolve_checkpoint_spec,
)


def test_run_refs_are_remote_specs_and_resolve_through_dex_rl(monkeypatch):
    assert is_remote_checkpoint_spec("wandb:nv/proj/run")
    assert is_remote_checkpoint_spec("wandb-artifact://nv/proj/a:v1/nn/x.pth")
    assert not is_remote_checkpoint_spec("/tmp/x.pth")
    resolver = Mock(return_value="/node/cache/nn/latest_run.pth")
    monkeypatch.setitem(sys.modules, "dex_rl.utils.checkpoint", SimpleNamespace(resolve_checkpoint=resolver))
    assert resolve_checkpoint_spec("wandb:nv/proj/run", "/ignored") == "/node/cache/nn/latest_run.pth"
    resolver.assert_called_once_with("wandb:nv/proj/run")
    assert resolve_checkpoint_spec("/local/x.pth", "/ignored") == "/local/x.pth"


def test_own_run_checkpoint_uses_verified_recovery_and_propagates_failure(monkeypatch):
    from dex_rl.utils.logger import RunIdentity

    bundle = RecoveredBundle("/verified/nn/latest.pth", 10, "a" * 64)
    recover = Mock(return_value=bundle)
    monkeypatch.setattr("dex_rl.utils.recovery.own_run_checkpoint", recover)
    assert own_run_checkpoint("nv", "proj", "wf-1", seed=7) == bundle
    recover.assert_called_once_with(RunIdentity("nv", "proj", "wf-1"), seed=7)
    recover.return_value = None
    assert own_run_checkpoint("nv", "proj", "wf-1") is None
    recover.side_effect = RuntimeError("torn recovery bundle")
    with pytest.raises(RuntimeError, match="torn recovery bundle"):
        own_run_checkpoint("nv", "proj", "wf-1")


def test_setup_wandb_rejoins_a_pinned_run_id(monkeypatch):
    calls = {}
    fake = SimpleNamespace(
        init=lambda **kw: calls.update(kw),
        define_metric=lambda *a, **k: None,
        log=lambda *a, **k: None,
        Settings=lambda **kw: kw,
    )
    monkeypatch.setattr(wandb_utils, "wandb", fake)
    wandb_utils.setup_wandb(project="p", entity="e", run_name="r", algorithm_config={}, run_id="wf-1")
    assert calls["id"] == "wf-1" and calls["resume"] == "allow" and calls["name"] == "r"
    calls.clear()
    wandb_utils.setup_wandb(project="p", entity="e", run_name="r", algorithm_config={})
    assert "id" not in calls and "resume" not in calls


def _config(**wandb):
    node = NodeConfig(
        rollout_gpus=["cuda:0"],
        learner_gpus=["cuda:1"],
        envs_per_rollout=64,
        replay_buffer={"capacity_slots": 128},
        learner_batch_slots=64,
    )
    return ExperimentConfig(
        name="exp", tasks=["Isaac-Ant"], per_node=[node], wandb=WandbConfig(project="p", entity="e", **wandb)
    )


def _launch_args(config):
    return _build_orchestrator_args(
        config, rank=0, world_size=1, master_addr="10.0.0.1", profile_learner=False, profile_delay=0, profile_duration=0
    )


def test_launch_pins_the_run_id_from_config_or_osmo_and_emits_the_resume_flag(monkeypatch):
    monkeypatch.delenv("OSMO_WORKFLOW_ID", raising=False)
    args = _launch_args(_config())
    assert "--wandb_run_id" not in args and "--resume_own_run" not in args
    monkeypatch.setenv("OSMO_WORKFLOW_ID", "wf-9")
    assert "--wandb_run_id" not in _launch_args(_config())
    other = _config(resume_own_run=True)
    other.name = "other"
    assert "wf-9-other" in _launch_args(other)
    args = _launch_args(_config(resume_own_run=True))
    assert args[args.index("--wandb_run_id") + 1] == "wf-9-exp" and "--resume_own_run" in args
    args = _launch_args(_config(run_id="pinned"))
    assert args[args.index("--wandb_run_id") + 1] == "pinned"
    monkeypatch.delenv("OSMO_WORKFLOW_ID")
    with pytest.raises(ValueError, match="stable run id"):
        _launch_args(_config(resume_own_run=True))


def test_learner_resume_spec_prefers_own_run_then_parent_on_proven_absence(monkeypatch, tmp_path, capsys):
    parent = tmp_path / "parent.pth"
    parent.write_bytes(b"parent")
    learner = DexRLLearner.__new__(DexRLLearner)
    learner.distributed = False
    learner.collective_context = None
    learner.config = {
        "checkpoint": str(parent),
        "resume_own_run": True,
        "wandb_entity": "e",
        "wandb_project": "p",
        "wandb_run_id": "wf-1",
    }
    bundle = RecoveredBundle("/verified/nn/latest.pth", 10, "a" * 64)
    lookup = Mock(return_value=bundle)
    monkeypatch.setattr("dex_scale.learners.base.own_run_checkpoint", lookup)
    assert learner._resume_spec() == bundle.path
    lookup.assert_called_once_with("e", "p", "wf-1", seed=None)
    capsys.readouterr()
    lookup.return_value = None
    assert learner._resume_spec() == str(parent)
    assert "using parent fallback" in capsys.readouterr().out
    learner.config["checkpoint"] = None
    assert learner._resume_spec() is None
    learner.config["resume_own_run"] = False
    lookup.reset_mock()
    assert learner._resume_spec() is None
    lookup.assert_not_called()


def test_own_run_selection_returns_a_verified_local_bundle(monkeypatch):
    learner = DexRLLearner(
        {
            "task": "Ant",
            "resume_own_run": True,
            "wandb_entity": "e",
            "wandb_project": "p",
            "wandb_run_id": "wf-1",
            "seed": 7,
        }
    )
    bundle = RecoveredBundle("/cache/manifest-a/nn/latest.pth", 12, "a" * 64)
    lookup = Mock(return_value=bundle)
    monkeypatch.setattr("dex_scale.learners.base.own_run_checkpoint", lookup)
    assert learner._resume_spec() == bundle.path
    assert learner._restored_checkpoint == f"12:{bundle.digest}"
    lookup.assert_called_once_with("e", "p", "wf-1", seed=7)


@pytest.mark.parametrize("checkpoint", [None, "/old/checkpoint.pth"])
def test_elastic_joiner_never_looks_up_or_loads_launch_checkpoint(monkeypatch, checkpoint):
    learner = DexRLLearner(
        {
            "task": "Ant",
            "checkpoint": checkpoint,
            "resume_own_run": True,
            "wandb_entity": "e",
            "wandb_project": "p",
            "wandb_run_id": "wf-1",
            "elastic_connection": {"generation": 2},
        }
    )
    lookup = Mock(side_effect=AssertionError("joiner must receive current cohort state"))
    monkeypatch.setattr("dex_scale.learners.base.own_run_checkpoint", lookup)
    assert learner._resume_spec() is None
    lookup.assert_not_called()


def test_elastic_initial_recovery_votes_on_lookup_failure(monkeypatch):
    learner = DexRLLearner(
        {
            "task": "Ant",
            "resume_own_run": True,
            "wandb_entity": "e",
            "wandb_project": "p",
            "wandb_run_id": "r",
            "elastic_connection": {"generation": 1},
        }
    )
    context = Mock()
    context.all_gather_object.return_value = [("lookup failed", None), (None, "digest")]
    learner.collective_context = context
    monkeypatch.setattr("dex_scale.learners.base.own_run_checkpoint", Mock(side_effect=ValueError("lookup failed")))
    with pytest.raises(RuntimeError, match="learner ranks"):
        learner._resume_spec()
    context.all_gather_object.assert_called_once_with(("lookup failed", None))


def test_explicit_remote_reference_votes_on_downloaded_bytes(monkeypatch, tmp_path):
    import hashlib

    path = tmp_path / "latest.pth"
    path.write_bytes(b"checkpoint")
    learner = DexRLLearner({"task": "Ant", "checkpoint": "wandb:e/p/latest"})
    localize = Mock(return_value=str(path))
    monkeypatch.setattr("dex_scale.learners.base.localize_checkpoint", localize)
    context = Mock()
    context.all_gather_object.side_effect = lambda value: [value, (None, "other-digest")]
    learner.collective_context = context
    with pytest.raises(RuntimeError, match="different resume"):
        learner._resume_spec()
    assert context.all_gather_object.call_args.args[0] == (None, hashlib.sha256(b"checkpoint").hexdigest())
    localize.assert_called_once_with("wandb:e/p/latest")


def test_missing_identity_is_rejected_before_launch_claims(monkeypatch):
    from dex_scale.cluster.commands import launch

    monkeypatch.delenv("OSMO_WORKFLOW_ID", raising=False)
    validate = Mock(side_effect=AssertionError("must not contact workers"))
    monkeypatch.setattr(launch, "_validate_gpus", validate)
    with pytest.raises(ValueError, match="stable run id"):
        launch.run_launch(_config(resume_own_run=True), ["localhost:9000"])
    validate.assert_not_called()


def test_direct_learner_requires_the_same_identity_for_lookup_and_logging(monkeypatch):
    monkeypatch.setenv("OSMO_WORKFLOW_ID", "unrelated-workflow")
    with pytest.raises(ValueError, match="wandb_run_id"):
        DexRLLearner({"task": "Ant", "resume_own_run": True, "wandb_project": "p", "wandb_entity": "e"})


def test_setup_establishes_membership_before_recovery(make_setup_stub, monkeypatch):
    from dex_scale.learners.base import Learner

    events = []
    learner = make_setup_stub(config={"run_name": "recovery", "use_buffer": False}, _after_ready=lambda: None)
    learner._before_ready = lambda: events.append("membership")

    def resolve():
        assert events == ["membership"]
        events.append("resolve")
        return None

    learner._resume_spec = resolve
    monkeypatch.setattr("dex_scale.learners.base.ipc.signal_ready", lambda name: name)
    Learner.setup(learner)
    assert events == ["membership", "resolve"]


@pytest.mark.parametrize("run_name", ["exp_100000", "exp_140000"])
def test_pinned_run_checkpoint_filename_is_stable_across_launches(tmp_path, monkeypatch, run_name):
    learner = DexRLLearner({"task": "Ant", "wandb_run_id": "stable-id", "logdir": str(tmp_path)})
    learner._asset_pins = {}
    learner.run_name = run_name
    learner.algo = SimpleNamespace(writes_rank_shards=False)
    learner._exp = SimpleNamespace(save_interval=100)
    learner._dist_ctx = Mock()
    monkeypatch.setattr("dex_scale.learners.dex_rl.make_transition_counter", lambda *args: (None, None))
    monkeypatch.setattr("dex_scale.learners.dex_rl.CheckpointCoordinator", Mock())
    learner._setup_checkpointing()
    assert learner._checkpoint_manager.name == "stable-id"


def test_sweep_refuses_shared_explicit_run_id_before_dispatch():
    from dex_scale.cluster.commands.sweep import run_sweep

    with pytest.raises(ValueError, match="run_id"):
        run_sweep(_config(run_id="shared"), [], {}, count=0)


def test_pinned_launch_record_waits_until_a_checkpoint_is_saved(monkeypatch, tmp_path):
    learner = DexRLLearner({"task": "Ant", "wandb_project": "p", "wandb_run_id": "stable", "logdir": str(tmp_path)})
    monkeypatch.setattr(wandb_utils, "setup_wandb", Mock())
    monkeypatch.setattr(wandb_utils, "get_wandb_url", Mock(return_value=None))
    upload = Mock()
    monkeypatch.setattr(wandb_utils, "upload_run_config", upload)
    learner.run_name = "launch"
    learner._setup_wandb()
    upload.assert_not_called()
    learner._checkpoint_saved("/checkpoint.pth", False)
    upload.assert_called_once_with(str(tmp_path), learner.run_name, rank=0)


def test_own_run_recovery_refuses_rank_shard_algorithms():
    learner = DexRLLearner({"task": "Ant", "resume_own_run": True, "wandb_run_id": "stable"})
    learner.algo = SimpleNamespace(writes_rank_shards=True)
    with pytest.raises(ValueError, match="own-run recovery"):
        learner._setup_checkpointing()


def test_dex_rl_does_not_upload_an_extra_base_checkpoint(monkeypatch):
    learner = DexRLLearner({"task": "Ant", "wandb_project": "p"})
    upload = Mock()
    monkeypatch.setattr(wandb_utils, "upload_checkpoint", upload)
    learner._upload_checkpoint_to_wandb()
    upload.assert_not_called()


def test_pinned_launch_record_uploads_once_after_best_only_save(monkeypatch, tmp_path):
    learner = DexRLLearner({"task": "Ant", "wandb_project": "p", "wandb_run_id": "stable", "logdir": str(tmp_path)})
    upload = Mock()
    monkeypatch.setattr(wandb_utils, "upload_run_config", upload)
    learner.run_name = "launch"
    learner._checkpoint_saved(None, True)
    learner._checkpoint_saved("/later.pth", True)
    assert upload.call_count == 1


def test_pinned_resume_restores_selection_before_a_lower_score_save(tmp_path, monkeypatch):
    import torch
    from dex_rl.utils.distributed import DistributedContext

    def learner(name):
        result = DexRLLearner(
            {
                "task": "Ant",
                "wandb_run_id": "stable",
                "wandb_project": "p",
                "wandb_entity": "e",
                "logdir": str(tmp_path),
            }
        )
        result._asset_pins = {}
        result.run_name = name
        result._exp = SimpleNamespace(save_interval=100, save_best=True, save_best_after=0)
        result._dist_ctx = DistributedContext(device="cpu", global_rank=0, world_size=1)
        result.algo = SimpleNamespace(
            writes_rank_shards=False,
            global_transitions=lambda: None,
            checkpoint_state=lambda: {"weight": torch.ones(1)},
            restore_checkpoint=Mock(),
            apply_startup_modifications=Mock(),
        )
        result._setup_checkpointing()
        return result

    monkeypatch.setattr("dex_scale.utils.checkpoint_selection.load_selection", Mock(return_value=None))
    first = learner("first")
    first._checkpoint_manager.step(0, 10.0, first.algo)
    path = first._checkpoint_manager.save_final(1, first.algo)
    monkeypatch.setattr(
        "dex_scale.utils.checkpoint_selection.load_selection",
        Mock(return_value=first._checkpoint_manager.selection_state()),
    )
    second = learner("second")
    second.load_checkpoint(path)
    second.algo.restore_checkpoint.assert_called_once()
    assert second.current_iteration == 1
    second._checkpoint_manager.step(2, 1.0, second.algo)
    assert second._checkpoint_manager.best_scores == first._checkpoint_manager.best_scores
    assert not (tmp_path / "second" / "nn" / "best_stable.pth").exists()


def test_checkpoint_launch_attachment_keeps_old_best_provenance(tmp_path):
    import yaml

    from dex_scale.utils.revision_pins import LAUNCH_CONFIG, recorded_dependencies

    learner = DexRLLearner({"task": "Ant", "logdir": str(tmp_path)})
    learner.run_name = "run"
    directory = tmp_path / "run"
    (directory / "nn").mkdir(parents=True)
    source = directory / LAUNCH_CONFIG
    source.write_text(yaml.safe_dump({"resolved_dependencies": [{"commit": "old"}]}))
    best = str(directory / "nn" / "best.pth")
    learner._checkpoint_attachments(best)
    source.write_text(yaml.safe_dump({"resolved_dependencies": [{"commit": "new"}]}))
    latest = str(directory / "nn" / "latest.pth")
    learner._checkpoint_attachments(latest)
    assert recorded_dependencies(best) == [{"commit": "old"}]
    assert recorded_dependencies(latest) == [{"commit": "new"}]
