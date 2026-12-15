"""Startup telemetry must be visible without inventing a training update."""

from unittest.mock import Mock

from dex_scale.utils import wandb_utils


def test_init_emits_a_committed_startup_row_only_on_rank_zero(monkeypatch):
    wandb = Mock()
    monkeypatch.setattr(wandb_utils, "wandb", wandb)
    wandb_utils.setup_wandb("project", None, "run", {}, rank=0)
    wandb.init.assert_called_once()
    row = wandb.log.call_args.args[0]
    assert row["Startup/state"] == "initialized"
    assert row["Startup/elapsed_s"] >= 0
    assert not {"reward", "fps", "update", "Training/iteration"}.intersection(row)
    assert wandb.log.call_args.kwargs == {"commit": True}
    wandb.reset_mock()
    wandb_utils.setup_wandb("project", None, "run", {}, rank=1)
    wandb.init.assert_not_called()
    wandb.log.assert_not_called()


def test_training_iteration_zero_is_not_lost_after_startup_row(monkeypatch):
    wandb = Mock()
    monkeypatch.setattr(wandb_utils, "wandb", wandb)
    wandb_utils.setup_wandb("project", None, "run", {}, rank=0)
    wandb_utils.log_to_wandb({"reward": 1.0}, step=0)
    wandb.log.assert_called_with({"Training/iteration": 0, "reward": 1.0})
