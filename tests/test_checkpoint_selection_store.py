"""Pinned-run selection survives weight rollback and best-only saves."""

from enum import Enum
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from dex_scale.utils import checkpoint_selection as selection


class SelectionGroup(Enum):
    WARMUP = "warmup"


@pytest.mark.parametrize("entity", ["e", None])
def test_selection_round_trip_preserves_non_string_groups(tmp_path, monkeypatch, entity):
    import wandb
    from dex_rl.utils import checkpoint

    monkeypatch.setenv("WANDB_ENTITY", "e")
    monkeypatch.setattr(wandb, "run", None)
    state = {
        "version": 1,
        "best_score": {None: 12.0, (1, 2): 9.0, SelectionGroup.WARMUP: 7.0},
        "best_ema": {},
        "last_reward": 4.0,
        "last_periodic_update": 7,
    }
    selection.persist_selection(tmp_path, state)
    saved = tmp_path / selection.SELECTION_FILE
    torch.load(saved, map_location="cpu", weights_only=True)
    file = SimpleNamespace(name=selection.SELECTION_FILE)
    run = SimpleNamespace(id="stable", files=lambda: [file])
    monkeypatch.setattr(wandb, "Api", lambda **_: SimpleNamespace(runs=lambda *a, **k: [run]))

    def download(_file, directory, **kwargs):
        from pathlib import Path

        (Path(directory) / selection.SELECTION_FILE).write_bytes(saved.read_bytes())

    monkeypatch.setattr(checkpoint, "download_run_file", download)
    assert selection.load_selection(entity, "p", "stable") == state


def test_legacy_best_cannot_silently_reset_selection(monkeypatch):
    import wandb

    run = SimpleNamespace(id="stable", files=lambda: [SimpleNamespace(name="nn/best_stable.pth")])
    monkeypatch.setattr(wandb, "Api", lambda **_: SimpleNamespace(runs=lambda *a, **k: [run]))
    with pytest.raises(RuntimeError, match="no selection history"):
        selection.load_selection("e", "p", "stable")


@pytest.mark.parametrize("rank", [0, 1])
def test_pinned_fresh_start_restores_history_at_manager_setup(tmp_path, monkeypatch, rank):
    from tests.test_learner_checkpoint_coordinator import _learner

    learner = _learner(tmp_path, rank=rank)
    learner.config.update(wandb_run_id="stable", wandb_project="p", wandb_entity="e")
    learner._exp.save_best = True
    learner._exp.save_best_after = 0
    state = {"version": 1, "best_score": {None: 20.0}, "best_ema": {}, "last_reward": 20.0, "last_periodic_update": 7}
    load = Mock(return_value=state)
    monkeypatch.setattr(selection, "load_selection", load)
    learner._setup_checkpointing()
    learner._setup_checkpointing()
    if rank == 0:
        assert learner._checkpoint_manager.best_scores == {"": 20.0}
        load.assert_called_once_with("e", "p", "stable")
        learner._checkpoint_manager.step(0, 1.0, learner.algo)
        assert learner._checkpoint_manager.best_scores == {"": 20.0}
        assert not (tmp_path / "run" / "nn" / "best_stable.pth").exists()
    else:
        load.assert_not_called()


def test_pinned_startup_history_failure_is_not_silenced(tmp_path, monkeypatch):
    from tests.test_learner_checkpoint_coordinator import _learner

    learner = _learner(tmp_path, rank=0)
    learner.config.update(wandb_run_id="stable", wandb_project="p")
    monkeypatch.setattr(selection, "load_selection", Mock(side_effect=RuntimeError("lookup failed")))
    with pytest.raises(RuntimeError, match="lookup failed"):
        learner._setup_checkpointing()


def test_best_only_callback_persists_current_selection(tmp_path, monkeypatch):
    from dex_rl.utils.checkpoint import CheckpointManager

    from dex_scale.learners.dex_rl import DexRLLearner
    from dex_scale.utils import wandb_utils

    learner = DexRLLearner({"task": "T", "wandb_run_id": "stable", "wandb_project": "p", "logdir": str(tmp_path)})
    learner.run_name = "launch"
    learner._checkpoint_manager = CheckpointManager(
        str(tmp_path / "nn"), "stable", save_interval=100, save_best=True, save_best_after=0
    )
    monkeypatch.setattr(wandb_utils, "upload_run_config", Mock())
    persist = Mock()
    monkeypatch.setattr(selection, "persist_selection", persist)
    algo = SimpleNamespace(checkpoint_state=lambda: {"weight": torch.ones(1)})
    assert learner._checkpoint_manager.step(0, 10.0, algo) is None
    learner._checkpoint_saved(None, True)
    assert persist.call_args.args[1]["best_score"] == {None: 10.0}


def test_selection_does_not_import_downloaded_enum_names():
    with pytest.raises(ValueError, match="enum is not loaded"):
        selection._decode_group(("enum", "not_installed_task", "ArbitraryClass", "member"))


def test_selection_refuses_custom_group_objects(tmp_path, monkeypatch):
    import wandb

    monkeypatch.setattr(wandb, "run", None)
    with pytest.raises(TypeError, match="unsupported pinned-run checkpoint group"):
        selection.persist_selection(tmp_path, {"best_score": {object(): 1.0}, "best_ema": {}})


@pytest.mark.parametrize("rank", [0, 1])
def test_selection_lookup_failure_reaches_all_startup_ranks(tmp_path, monkeypatch, rank):
    from tests.test_learner_checkpoint_coordinator import _learner

    learner = _learner(tmp_path, rank=rank)
    learner.config.update(wandb_run_id="stable", wandb_project="p")
    learner._dist_ctx.world_size = 2
    vote = Mock(return_value=True)
    learner._dist_ctx.any_bool = vote
    monkeypatch.setattr(selection, "load_selection", Mock(side_effect=RuntimeError("lookup failed")))
    with pytest.raises(RuntimeError, match="lookup failed" if rank == 0 else "failed on another rank"):
        learner._setup_checkpointing()
    vote.assert_called_once_with(rank == 0)
    assert learner._checkpoint_manager is None


@pytest.mark.parametrize("generation", [1, 2])
@pytest.mark.parametrize("rank", [0, 1])
def test_elastic_selection_history_votes_only_at_initial_membership(tmp_path, monkeypatch, generation, rank):
    from tests.test_learner_checkpoint_coordinator import _learner

    learner = _learner(tmp_path, rank=rank)
    learner.config.update(wandb_run_id="stable", wandb_project="p")
    learner._elastic = SimpleNamespace(connection=SimpleNamespace(generation=generation))
    learner._dist_ctx.world_size = 2
    vote = Mock(return_value=False)
    learner._dist_ctx.any_bool = vote
    load = Mock(return_value=None)
    monkeypatch.setattr(selection, "load_selection", load)
    learner._setup_checkpointing()
    if generation == 1:
        vote.assert_called_once_with(False)
    else:
        vote.assert_not_called()
    assert load.call_count == int(generation == 1 and rank == 0)
