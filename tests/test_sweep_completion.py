"""Sweeps must observe each accepted launch's terminal outcome before reusing its server."""

from unittest.mock import Mock, call

import pytest

from dex_scale.cluster.client import DexScaleClientError
from dex_scale.cluster.commands import launch, sweep
from dex_scale.cluster.config import ExperimentConfig, NodeConfig

SERVER = "node:9000"


@pytest.fixture
def config() -> ExperimentConfig:
    return ExperimentConfig(
        name="completion",
        tasks=["Test-v0"],
        learner="dex_rl",
        rollout="dex_rl",
        per_node=NodeConfig(
            rollout_gpus=["cuda:0"],
            learner_gpus=["cuda:0"],
            envs_per_rollout=1,
            learner_batch_slots=1,
            replay_buffer={"capacity_slots": 1},
        ),
    )


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> Mock:
    client = Mock()
    client.startup_status.return_value = {"state": "training"}
    client.script_status.return_value = {"script": {"running": False, "return_code": 0}}
    client.get_claims.return_value = {"claims": {}}

    def submit(
        *, script_path: str, args: list[str], name: str, env: dict[str, str] | None
    ) -> dict[str, dict[str, str]]:
        # The server can choose a different accepted identity, e.g. on a name collision.
        accepted = f"{name}_accepted"
        client.server_state.return_value = {
            "worker_claims": {"0": name},
            "running_scripts": [accepted],
        }
        return {"process": {"name": accepted}}

    client.run_script.side_effect = submit
    client.server_state.return_value = {"worker_claims": {}, "running_scripts": []}
    factory = Mock(return_value=client)
    monkeypatch.setattr(launch, "DexScaleClient", factory)
    monkeypatch.setattr("dex_scale.cluster.client.DexScaleClient", factory)
    monkeypatch.setattr(launch, "_validate_gpus", Mock(return_value=True))
    monkeypatch.setattr(launch, "_validate_local_learner_gpu_uniqueness", Mock(return_value=True))
    monkeypatch.setattr(launch, "fetch_asset_trees", Mock())
    monkeypatch.setattr(launch.time, "sleep", lambda _: None)
    monkeypatch.delenv("DEX_RUN_BRANCH", raising=False)
    monkeypatch.delenv("DEX_RUN_COMMIT", raising=False)
    return client


def test_running_timestamped_trial_waits_for_exit(config: ExperimentConfig, client: Mock) -> None:
    client.script_status.side_effect = [
        {"script": {"running": True, "return_code": None}},
        {"script": {"running": True, "return_code": None}},
        {"script": {"running": False, "return_code": 0}},
    ]

    result = sweep.run_sweep(config, [SERVER], {}, count=1)

    submitted = client.run_script.call_args.kwargs["name"]
    assert submitted.startswith("completion_sweep_0_")
    assert submitted != "completion_sweep_0"
    accepted = f"{submitted}_accepted"
    assert client.script_status.call_args_list == [call(accepted)] * 3
    assert client.startup_status.call_args_list == [call(accepted)]
    assert result == 0


@pytest.mark.parametrize("failure", ["placement", "claim", "asset_fetch"])
def test_failed_launch_is_reported(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    config: ExperimentConfig,
    client: Mock,
    failure: str,
) -> None:
    if failure == "placement":
        monkeypatch.setattr(launch, "_validate_gpus", Mock(return_value=False))
    elif failure == "claim":
        client.claim_workers.side_effect = DexScaleClientError("claim refused", SERVER, status_code=400)
    elif failure == "asset_fetch":
        monkeypatch.setattr(launch, "fetch_asset_trees", Mock(side_effect=DexScaleClientError("fetch failed", SERVER)))
    else:
        raise AssertionError(f"Unexpected failure: {failure}")

    result = sweep.run_sweep(config, [SERVER], {}, count=1)

    output = capsys.readouterr().out
    assert "Completed : 0/1" in output
    assert "completion_sweep_0: exit code 1" in output
    assert result == 1
    client.run_script.assert_not_called()
    if failure == "asset_fetch":
        client.cancel_pending_launch.assert_called_once_with(client.claim_workers.call_args.args[1])


def test_unreachable_server_is_reported(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    config: ExperimentConfig,
    client: Mock,
) -> None:
    error = DexScaleClientError("server unreachable", SERVER)
    monkeypatch.setattr(launch, "_validate_gpus", Mock(side_effect=error))
    client.server_state.side_effect = error

    result = sweep.run_sweep(config, [SERVER], {}, count=1)

    output = capsys.readouterr().out
    assert "Completed : 0/1" in output
    assert "completion_sweep_0: exit code 1" in output
    assert result == 1
    client.claim_workers.assert_not_called()
    client.run_script.assert_not_called()


def test_server_lost_after_submission_is_reported(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    config: ExperimentConfig,
    client: Mock,
) -> None:
    client.script_status.side_effect = DexScaleClientError("connection refused", SERVER)
    clock = iter(range(0, 3600, 30))
    monkeypatch.setattr(launch.time, "monotonic", lambda: next(clock))

    result = sweep.run_sweep(config, [SERVER], {}, count=1)

    output = capsys.readouterr().out
    client.run_script.assert_called_once()
    assert "unreachable for 60s; completion could not be verified" in output
    assert "Completed : 0/1" in output
    assert "completion_sweep_0: exit code 1" in output
    assert result == 1


def test_successful_completion_control(
    capsys: pytest.CaptureFixture[str], config: ExperimentConfig, client: Mock
) -> None:
    sweep.run_sweep(config, [SERVER], {}, count=1)

    output = capsys.readouterr().out
    assert "Completed : 1/1" in output
    assert "Trial 0 completed: completion_sweep_0" in output
    assert "Failed    :" not in output
    assert client.run_script.call_count == 1


def test_successful_sweep_returns_zero(config: ExperimentConfig, client: Mock) -> None:
    assert sweep.run_sweep(config, [SERVER], {}, count=1) == 0


def test_preparation_failure_is_reported_and_server_reused(
    capsys: pytest.CaptureFixture[str], config: ExperimentConfig, client: Mock
) -> None:
    sweep_config = {"method": "grid", "parameters": {"seed": {"values": ["invalid-seed", 42]}}}

    result = sweep.run_sweep(config, [SERVER], sweep_config, count=2)

    output = capsys.readouterr().out
    summary = output.split("=== Sweep Complete ===", 1)[1]
    assert "Completed : 1/2" in summary
    assert "Failed    : 1" in summary
    assert "completion_sweep_0: 1 validation error for ExperimentConfig" in summary
    assert "invalid-seed" in summary
    assert result == 1
    client.run_script.assert_called_once()
    assert client.run_script.call_args.kwargs["name"].startswith("completion_sweep_1_")


@pytest.mark.parametrize("return_code, reported_code", [(7, 7), (-9, 137)])
def test_failed_script_is_reported(
    capsys: pytest.CaptureFixture[str],
    config: ExperimentConfig,
    client: Mock,
    return_code: int,
    reported_code: int,
) -> None:
    client.script_status.return_value = {"script": {"running": False, "return_code": return_code}}

    result = sweep.run_sweep(config, [SERVER], {}, count=1)

    output = capsys.readouterr().out
    assert "Completed : 0/1" in output
    assert f"completion_sweep_0: exit code {reported_code}" in output
    assert result == 1


def test_two_trials_share_server_only_after_exit(config: ExperimentConfig, client: Mock) -> None:
    client.script_status.side_effect = [
        {"script": {"running": True, "return_code": None}},
        {"script": {"running": False, "return_code": 0}},
        {"script": {"running": True, "return_code": None}},
        {"script": {"running": False, "return_code": 0}},
    ]

    result = sweep.run_sweep(config, [SERVER], {}, count=2)

    lifecycle = [
        (name, args, kwargs) for name, args, kwargs in client.mock_calls if name in {"run_script", "script_status"}
    ]
    assert [name for name, _, _ in lifecycle] == [
        "run_script",
        "script_status",
        "script_status",
        "run_script",
        "script_status",
        "script_status",
    ]
    first_name = lifecycle[0][2]["name"]
    second_name = lifecycle[3][2]["name"]
    assert first_name != second_name
    assert lifecycle[1][1] == lifecycle[2][1] == (f"{first_name}_accepted",)
    assert lifecycle[4][1] == lifecycle[5][1] == (f"{second_name}_accepted",)
    assert result == 0


@pytest.mark.parametrize("first_state", ["failed", "training"])
@pytest.mark.parametrize("gpu", ["cuda:0", "cuda:00"])
def test_four_queued_trials_wait_for_first_trial_to_drain(
    capsys: pytest.CaptureFixture[str], config: ExperimentConfig, client: Mock, first_state: str, gpu: str
) -> None:
    config.get_per_node(0).rollout_gpus = [gpu]
    claims: dict[str, str] = {}
    cleanup_reads = 0
    premature_claims = []

    def claim(gpu_ids: list[int], run_name: str) -> dict[str, str]:
        if claims:
            premature_claims.append(run_name)
            raise DexScaleClientError(
                "GPUs already claimed",
                SERVER,
                status_code=409,
                payload={"unavailable": dict(claims)},
            )
        claims.update({str(gpu): run_name for gpu in gpu_ids})
        return {"status": "success"}

    def startup(name: str) -> dict[str, str]:
        if client.run_script.call_count == 1:
            return {"state": first_state, "reason": "learner failed during startup"}
        return {"state": "training"}

    def read_claims() -> dict[str, dict[str, str]]:
        nonlocal cleanup_reads
        cleanup_reads += 1
        # The failed orchestrator has exited, but its worker is still draining.
        # Only the server's subsequent idle-worker check releases ownership.
        if client.run_script.call_count > 1 or cleanup_reads >= 3:
            claims.clear()
        return {"claims": dict(claims)}

    client.claim_workers.side_effect = claim
    client.startup_status.side_effect = startup
    client.get_claims.side_effect = read_claims

    result = sweep.run_sweep(config, [SERVER], {}, count=4)

    output = capsys.readouterr().out
    assert premature_claims == []
    assert cleanup_reads >= 6
    assert client.run_script.call_count == 4
    assert client.claim_workers.call_count == 4
    if first_state == "failed":
        assert "Completed : 3/4" in output
        assert "Failed    : 1" in output
        assert result == 1
    else:
        assert "Completed : 4/4" in output
        assert result == 0


@pytest.mark.parametrize("cleanup", ["still_claimed", "unreachable", "error_response", "missing_claims"])
def test_unconfirmed_cleanup_retires_server_without_launching_queued_trials(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    config: ExperimentConfig,
    client: Mock,
    cleanup: str,
) -> None:
    client.startup_status.return_value = {"state": "failed", "reason": "startup failed"}
    if cleanup == "still_claimed":
        client.get_claims.return_value = {"claims": {"0": "draining_run"}}
    elif cleanup == "unreachable":
        client.get_claims.side_effect = DexScaleClientError("connection refused", SERVER)
    elif cleanup == "error_response":
        client.get_claims.return_value = {"status": "error", "claims": {}, "message": "cannot inspect workers"}
    elif cleanup == "missing_claims":
        client.get_claims.return_value = {}
    else:
        raise AssertionError(cleanup)
    clock = iter(range(0, 3600, 30))
    monkeypatch.setattr(sweep.time, "monotonic", lambda: next(clock))

    result = sweep.run_sweep(config, [SERVER], {}, count=4)

    output = capsys.readouterr().out
    assert "cleanup could not be confirmed" in output
    assert "Retiring node:9000 from this sweep" in output
    assert output.count("not launched: no servers with confirmed cleanup remain") == 3
    assert "Completed : 0/4" in output
    client.run_script.assert_called_once()
    client.claim_workers.assert_called_once()
    client.release_workers.assert_not_called()
    assert result == 1


@pytest.mark.parametrize("servers", [[], [SERVER, SERVER]])
def test_invalid_server_pool_is_rejected_before_dispatch(
    config: ExperimentConfig, client: Mock, servers: list[str]
) -> None:
    with pytest.raises(ValueError, match="at least one unique server|duplicate servers"):
        sweep.run_sweep(config, servers, {}, count=1)

    client.claim_workers.assert_not_called()
    client.run_script.assert_not_called()


def test_queued_trials_continue_on_healthy_server_after_peer_retires(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    config: ExperimentConfig,
    client: Mock,
) -> None:
    client.startup_status.return_value = {"state": "failed", "reason": "startup failed"}
    client.get_claims.return_value = {"status": "error", "message": "cleanup unavailable"}
    healthy = Mock()
    healthy.server_state.return_value = {"worker_claims": {}, "running_scripts": []}
    healthy.startup_status.return_value = {"state": "training"}
    healthy.script_status.return_value = {"script": {"running": False, "return_code": 0}}
    healthy.get_claims.return_value = {"claims": {}}
    healthy.run_script.side_effect = lambda **kwargs: {"process": {"name": kwargs["name"]}}
    factory = Mock(side_effect=lambda server, **kwargs: client if server == SERVER else healthy)
    monkeypatch.setattr(launch, "DexScaleClient", factory)
    monkeypatch.setattr("dex_scale.cluster.client.DexScaleClient", factory)

    result = sweep.run_sweep(config, [SERVER, "healthy:9000"], {}, count=4)

    output = capsys.readouterr().out
    client.run_script.assert_called_once()
    assert healthy.run_script.call_count == 3
    assert "Completed : 3/4" in output
    assert "not launched" not in output
    assert result == 1
