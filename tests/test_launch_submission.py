"""A failed node submission cannot certify a successful fixed-cohort launch."""

from unittest.mock import Mock

import pytest

from dex_scale.cluster.client import DexScaleClientError
from dex_scale.cluster.commands import launch
from dex_scale.cluster.config import ExperimentConfig, NodeConfig


@pytest.mark.parametrize("wait", [False, True])
@pytest.mark.parametrize("failed_rank", [0, 1])
@pytest.mark.parametrize("failure", ["transport", "error_envelope", "missing_process"])
def test_failed_submission_reports_incomplete_launch_without_stopping_jobs(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    wait: bool,
    failed_rank: int,
    failure: str,
) -> None:
    config = ExperimentConfig(
        name="submit-probe",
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
    servers = [f"node{rank}:9000" for rank in range(3)]
    clients = {server: Mock() for server in servers}
    for rank, server in enumerate(servers):
        clients[server].run_script.return_value = {
            "status": "success",
            "process": {"name": f"accepted_rank{rank}", "running": True, "return_code": None},
        }
    clients[servers[0]].discover_ip.return_value = "10.0.0.1"
    clients[servers[0]].network_preflight.return_value = {"token": "preflight", "port": 38910}
    if failure == "transport":
        clients[servers[failed_rank]].run_script.side_effect = DexScaleClientError(
            "submission response was lost",
            servers[failed_rank],
        )
    elif failure == "error_envelope":
        clients[servers[failed_rank]].run_script.return_value = {"status": "error", "message": "Failed to start script"}
    else:
        clients[servers[failed_rank]].run_script.return_value = {"status": "success", "process": None}
    monkeypatch.setattr(launch, "DexScaleClient", lambda server, **kwargs: clients[server])
    monkeypatch.setattr(launch, "_validate_gpus", lambda *args: True)
    monkeypatch.setattr(launch, "_validate_local_learner_gpu_uniqueness", lambda *args: True)
    monkeypatch.setattr(launch.time, "sleep", lambda _: None)
    wait_for_scripts = Mock(return_value=0)
    monkeypatch.setattr(launch, "_wait_for_scripts", wait_for_scripts)

    assert (
        launch.run_launch(
            config,
            servers,
            skip_setup=True,
            wait=wait,
            shutdown_on_exit=True,
        )
        == 1
    )

    output = capsys.readouterr().out
    assert "Launch incomplete" in output
    assert f"[Rank {failed_rank}]" in output
    assert servers[failed_rank] in output
    assert "Launch complete" not in output
    wait_for_scripts.assert_not_called()
    for rank, server in enumerate(servers):
        assert clients[server].run_script.call_count == int(rank <= failed_rank)
        if rank <= failed_rank:
            clients[server].cancel_pending_launch.assert_not_called()
        else:
            clients[server].cancel_pending_launch.assert_called_once()
        clients[server].kill_script.assert_not_called()
        clients[server].pool_stop.assert_not_called()
        if rank < failed_rank:
            assert f"accepted_rank{rank}" in output


def test_failed_setup_releases_claims_without_launching_training(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    config = ExperimentConfig(
        name="failed-setup",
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
    servers = ["node0:9000", "node1:9000"]
    clients = {server: Mock() for server in servers}
    monkeypatch.setattr(launch, "DexScaleClient", lambda server, **kwargs: clients[server])
    monkeypatch.setattr(launch, "_validate_gpus", lambda *args: True)
    monkeypatch.setattr(launch, "_validate_local_learner_gpu_uniqueness", lambda *args: True)
    monkeypatch.setattr(
        launch, "run_setup", Mock(side_effect=DexScaleClientError("Git setup exited 1", servers[0]))
    )

    assert launch.run_launch(config, servers, skip_setup=False) == 1

    assert "Setup failed" in capsys.readouterr().out
    for client in clients.values():
        client.claim_workers.assert_called_once()
        client.cancel_pending_launch.assert_called_once_with(client.claim_workers.call_args.args[1])
        client.discover_ip.assert_not_called()
        client.run_script.assert_not_called()



def test_skip_setup_still_fetches_asset_trees_and_a_failed_fetch_releases_claims(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """ci_run.sh launches with --skip_setup; a recipe-backed config's trees must still reach every server."""
    config = ExperimentConfig(
        name="fetch-probe",
        tasks=["Test-v0"],
        learner="dex_rl", rollout="dex_rl",
        asset_trees={"robot": "hf://datasets/o/assets@" + "a" * 40 + "/robots/robot/v1"},
        per_node=NodeConfig(
            rollout_gpus=["cuda:0"],
            learner_gpus=["cuda:0"],
            envs_per_rollout=1,
            learner_batch_slots=1,
            replay_buffer={"capacity_slots": 1},
        ),
    )
    servers = ["node0:9000"]
    client = Mock()
    monkeypatch.setattr(launch, "DexScaleClient", lambda server, **kwargs: client)
    monkeypatch.setattr(launch, "_validate_gpus", lambda *args: True)
    monkeypatch.setattr(launch, "_validate_local_learner_gpu_uniqueness", lambda *args: True)
    monkeypatch.setattr(launch, "run_setup", Mock())
    fetch = Mock(side_effect=DexScaleClientError("asset tree fetch failed (exit code 1)", servers[0]))
    monkeypatch.setattr(launch, "fetch_asset_trees", fetch)

    assert launch.run_launch(config, servers, skip_setup=True) == 1

    launch.run_setup.assert_not_called()
    fetch.assert_called_once_with(config, servers, fetch.call_args.args[2])
    assert fetch.call_args.args[2].startswith("fetch-probe")
    assert "asset tree fetch failed" in capsys.readouterr().out
    client.cancel_pending_launch.assert_called_once_with(client.claim_workers.call_args.args[1])
    client.run_script.assert_not_called()

def test_unknown_claim_cancels_the_affected_server_before_any_submit(monkeypatch):
    config = ExperimentConfig(
        name='unknown-claim', tasks=['Test-v0'], learner='dex_rl', rollout='dex_rl',
        per_node=NodeConfig(rollout_gpus=['cuda:0'], learner_gpus=['cuda:0'],
                         envs_per_rollout=1, learner_batch_slots=1,
                         replay_buffer={'capacity_slots': 1}),
    )
    client = Mock()
    client.claim_workers.side_effect = DexScaleClientError('response lost', 'node:9000')
    client.get_claims.side_effect = DexScaleClientError('read timed out', 'node:9000')
    monkeypatch.setattr(launch, 'DexScaleClient', lambda *args, **kwargs: client)
    monkeypatch.setattr(launch, '_validate_gpus', lambda *args: True)
    monkeypatch.setattr(launch, '_validate_local_learner_gpu_uniqueness', lambda *args: True)
    assert launch.run_launch(config, ['node:9000'], skip_setup=True) == 1
    client.cancel_pending_launch.assert_called_once_with(client.claim_workers.call_args.args[1])
    client.run_script.assert_not_called()
    client.release_workers.assert_not_called()


def test_interrupted_asset_fetch_releases_claims_before_propagating(monkeypatch):
    config = ExperimentConfig(
        name="interrupted-fetch", tasks=["Test-v0"], learner="dex_rl", rollout="dex_rl",
        per_node=NodeConfig(
            rollout_gpus=["cuda:0"], learner_gpus=["cuda:0"], envs_per_rollout=1,
            learner_batch_slots=1, replay_buffer={"capacity_slots": 1},
        ),
    )
    clients = {server: Mock() for server in ["node0:9000", "node1:9000"]}
    monkeypatch.setattr(launch, "DexScaleClient", lambda server, **kwargs: clients[server])
    monkeypatch.setattr(launch, "_validate_gpus", lambda *args: True)
    monkeypatch.setattr(launch, "_validate_local_learner_gpu_uniqueness", lambda *args: True)
    monkeypatch.setattr(launch, "fetch_asset_trees", Mock(side_effect=KeyboardInterrupt()))
    with pytest.raises(KeyboardInterrupt):
        launch.run_launch(config, list(clients), skip_setup=True)
    for client in clients.values():
        client.cancel_pending_launch.assert_called_once_with(client.claim_workers.call_args.args[1])
        client.run_script.assert_not_called()


@pytest.mark.parametrize("error", [RuntimeError("provenance failed"), KeyboardInterrupt()])
def test_launch_provenance_failure_releases_claims(monkeypatch: pytest.MonkeyPatch, error: BaseException) -> None:
    """Provenance is prepared after the claims; an error or interrupt there must not strand them."""
    config = ExperimentConfig(
        name="provenance-probe", tasks=["Test-v0"], learner="dex_rl", rollout="dex_rl",
        per_node=NodeConfig(
            rollout_gpus=["cuda:0"], learner_gpus=["cuda:0"],
            envs_per_rollout=1, learner_batch_slots=1, replay_buffer={"capacity_slots": 1},
        ),
    )
    servers = ["node0:9000", "node1:9000"]
    claims: set[str] = set()
    clients = {server: Mock() for server in servers}
    for server, client in clients.items():
        client.claim_workers.side_effect = lambda *args, server=server: claims.add(server)
        client.cancel_pending_launch.side_effect = lambda *args, server=server: claims.discard(server)
    clients[servers[0]].discover_ip.return_value = "10.0.0.1"
    monkeypatch.setattr(launch, "DexScaleClient", lambda server, **kwargs: clients[server])
    monkeypatch.setattr(launch, "_validate_gpus", lambda *args: True)
    monkeypatch.setattr(launch, "_validate_local_learner_gpu_uniqueness", lambda *args: True)
    monkeypatch.setattr(launch, "validate_rendezvous", lambda *args: 38910)
    monkeypatch.setattr(launch, "launch_metadata_env", Mock(side_effect=error))

    with pytest.raises(type(error)):
        launch.run_launch(config, servers, skip_setup=True, submit_only=True)
    assert claims == set()
    for client in clients.values():
        client.run_script.assert_not_called()
