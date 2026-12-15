"""Control-plane failures must preserve their uncertainty and completed work."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from dex_scale.cluster.client import DexScaleClientError
from dex_scale.cluster.commands import launch, status, sync
from dex_scale.cluster.config import ExperimentConfig, NodeConfig


def test_lost_claim_response_is_reconciled_without_repeating_mutation(monkeypatch):
    cfg = ExperimentConfig(
        name="claim",
        tasks=["Test-v0"],
        learner="dex_rl", rollout="dex_rl",
        per_node=NodeConfig(
            rollout_gpus=["cuda:0"],
            learner_gpus=["cuda:0"],
            envs_per_rollout=1,
            learner_batch_slots=1,
            replay_buffer={"capacity_slots": 1},
        ),
    )
    client = Mock()

    def claim(gpus, name):
        client.get_claims.return_value = {"claims": {"0": name}}
        raise DexScaleClientError("Request timed out", "node")

    client.claim_workers.side_effect = claim
    client.run_script.return_value = {"process": {"name": "accepted"}}
    client.startup_status.return_value = {"state": "training"}
    monkeypatch.setattr(launch, "DexScaleClient", lambda *a, **k: client)
    monkeypatch.setattr(launch, "_validate_gpus", lambda *a: True)
    monkeypatch.setattr(launch, "_validate_local_learner_gpu_uniqueness", lambda *a: True)
    assert launch.run_launch(cfg, ["node"], skip_setup=True) == 0
    client.claim_workers.assert_called_once()
    client.get_claims.assert_called_once()
    client.release_workers.assert_not_called()


def test_status_failure_does_not_assert_server_is_dead(monkeypatch, capsys):
    client = Mock()
    client.server_state.side_effect = DexScaleClientError("Request timed out", "node")
    monkeypatch.setattr(status, "DexScaleClient", lambda *a, **k: client)
    status.run_status(["node"])
    out = capsys.readouterr().out
    assert "unknown" in out
    assert "unreachable" not in out


def test_sync_failure_reports_completed_checkout(monkeypatch):
    dep = SimpleNamespace(path="repo", branch="main")
    cfg = SimpleNamespace(deps=[dep], name="test", resolve_dep_path=lambda dep: "/workspace/repo")
    client = Mock()
    client.server_state.return_value = {"running_scripts": [], "workers_busy": 0}
    client.add_path.side_effect = DexScaleClientError("Request timed out", "node")
    monkeypatch.setattr(sync, "DexScaleClient", lambda *a, **k: client)
    monkeypatch.setattr(sync, "_build_git_setup_script", lambda *a, **k: "true")
    monkeypatch.setattr(sync, "wait_for_script", lambda *a, **k: {"return_code": 0})
    with pytest.raises(DexScaleClientError, match="Completed.*git checkout"):
        sync.run_sync(cfg, ["node"])


@pytest.mark.parametrize("read_fails", [False, True])
def test_unknown_claim_is_not_repeated_or_reported_as_rejected(monkeypatch, capsys, read_fails):
    cfg = ExperimentConfig(
        name="claim",
        tasks=["Test-v0"],
        learner="dex_rl", rollout="dex_rl",
        per_node=NodeConfig(
            rollout_gpus=["cuda:0"],
            learner_gpus=["cuda:0"],
            envs_per_rollout=1,
            learner_batch_slots=1,
            replay_buffer={"capacity_slots": 1},
        ),
    )
    clients = {"node0": Mock(), "node1": Mock()}
    clients["node1"].claim_workers.side_effect = DexScaleClientError("Request timed out", "node1")
    clients["node1"].get_claims.return_value = {"claims": {}}
    if read_fails:
        clients["node1"].get_claims.side_effect = DexScaleClientError("Request timed out", "node1")
    monkeypatch.setattr(launch, "DexScaleClient", lambda server, **kw: clients[server])
    monkeypatch.setattr(launch, "_validate_gpus", lambda *a: True)
    monkeypatch.setattr(launch, "_validate_local_learner_gpu_uniqueness", lambda *a: True)
    assert launch.run_launch(cfg, list(clients), skip_setup=True) == 1
    assert "acceptance remains unknown" in capsys.readouterr().out
    clients["node0"].cancel_pending_launch.assert_called_once()
    clients["node1"].cancel_pending_launch.assert_called_once()
    for client in clients.values():
        client.claim_workers.assert_called_once()
        client.run_script.assert_not_called()
