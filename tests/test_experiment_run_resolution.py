"""Experiment aliases resolve a whole run without matching neighboring experiments."""

from unittest.mock import Mock

import pytest

from dex_scale.cluster.client import DexScaleClientError
from dex_scale.cluster.commands import logs, stop


def _client(*scripts: tuple[str, bool]) -> Mock:
    client = Mock()
    client.list_scripts.return_value = {
        "scripts": [{"name": name, "running": running, "job_id": name + "-id"} for name, running in scripts]
    }
    client.learner_status.side_effect = DexScaleClientError("No live controls", "node", 404)
    client.stop_script.return_value = {"status": "success"}
    client.script_logs.return_value = {"lines": []}
    client.server_state.return_value = {"active_jobs": []}
    return client


def test_stop_experiment_selects_active_run_and_all_ranks(monkeypatch: pytest.MonkeyPatch) -> None:
    run = "ant_quickstart_20261208_120000"
    client = _client(
        ("ant_quickstart_20261207_120000", False),
        (run + "_rank0", True),
        (run + "_rank1", True),
        ("ant_quickstart_sac_20261208_120000", True),
    )
    monkeypatch.setattr(stop, "DexScaleClient", lambda *a, **k: client)
    assert stop.run_stop("ant_quickstart", ["node"]) == 0
    assert [call.args[0] for call in client.stop_script.call_args_list] == [run + "_rank0", run + "_rank1"]
    client.release_workers.assert_not_called()


def test_stop_refuses_ambiguity_across_servers_before_stopping_any(monkeypatch: pytest.MonkeyPatch) -> None:
    clients = {"a": _client(("ant_20261208_120000", True)), "b": _client(("ant_20261208_120100", True))}
    monkeypatch.setattr(stop, "DexScaleClient", lambda server, **k: clients[server])
    assert stop.run_stop("ant", list(clients)) == 1
    for client in clients.values():
        client.stop_script.assert_not_called()


@pytest.mark.parametrize("running", [True, False])
def test_logs_select_newest_exact_experiment(monkeypatch: pytest.MonkeyPatch, running: bool) -> None:
    latest = "ant_quickstart_20261208_120000"
    client = _client(
        ("ant_quickstart_sac_20261209_120000", True), ("ant_quickstart_20261207_120000", running), (latest, running)
    )
    monkeypatch.setattr(logs, "DexScaleClient", lambda *a, **k: client)
    logs.run_logs("ant_quickstart", ["node"])
    assert client.script_logs.call_args_list[0].args[0] == latest


def test_logs_prefers_active_over_newer_completed_and_uses_one_fleet_run(monkeypatch: pytest.MonkeyPatch) -> None:
    run = "ant_20261208_120000"
    clients = {
        "a": _client((run + "_rank0", True), ("ant_20261208_120100_rank0", False)),
        "b": _client(("ant_20261207_120000_rank1", True), (run + "_rank1", True)),
    }
    monkeypatch.setattr(logs, "DexScaleClient", lambda server, **k: clients[server])
    logs.run_logs("ant", list(clients))
    for rank, client in enumerate(clients.values()):
        assert client.script_logs.call_args_list[0].args[0] == run + f"_rank{rank}"


@pytest.mark.parametrize("command", ["stop", "logs"])
def test_cli_accepts_experiment_config(monkeypatch: pytest.MonkeyPatch, command: str) -> None:
    from dex_scale import cli

    client = _client(("ant_quickstart_20261208_120000", True))
    monkeypatch.setattr(stop if command == "stop" else logs, "DexScaleClient", lambda *a, **k: client)
    config = Mock(name="config")
    config.name = "ant_quickstart"
    monkeypatch.setattr(cli, "load_config", lambda path: config)
    monkeypatch.setattr(cli, "resolve_servers", lambda cfg, servers: ["node"])
    with pytest.raises(SystemExit) as exc:
        cli.main([command, "experiments/configs/ant_quickstart.py"])
    assert exc.value.code == 0
    if command == "stop":
        client.stop_script.assert_called_once_with(
            "ant_quickstart_20261208_120000", job_id="ant_quickstart_20261208_120000-id"
        )
    else:
        assert client.script_logs.call_args_list[0].args[0] == "ant_quickstart_20261208_120000"


def test_stop_resolves_custom_ci_name_through_learner_status(monkeypatch: pytest.MonkeyPatch) -> None:
    run = "release-0.3_ant_20261208_120000_aabbccdd"
    client = _client((run, True))
    client.learner_status.side_effect = None
    client.learner_status.return_value = {"learner": {"experiment_name": "ant", "run_name": run}}
    monkeypatch.setattr(stop, "DexScaleClient", lambda *a, **k: client)
    assert stop.run_stop("ant", ["node"]) == 0
    client.stop_script.assert_called_once_with(run, job_id=run + "-id")


def test_stop_keeps_rank_cohort_together_on_ambiguous_learner_alias(monkeypatch: pytest.MonkeyPatch) -> None:
    run = "ant_20261208_120000"
    client = _client((run + "_rank0", True), (run + "_rank1", True))
    client.learner_status.side_effect = lambda name: (
        {"learner": {"experiment_name": "ant", "run_name": run}} if name != "ant" else _raise_client_error(409)
    )
    monkeypatch.setattr(stop, "DexScaleClient", lambda *a, **k: client)
    assert stop.run_stop("ant", ["node"]) == 0
    assert client.stop_script.call_count == 2


def _raise_client_error(code: int | None) -> None:
    raise DexScaleClientError("lookup refused", "node", code)


@pytest.mark.parametrize("code", [None, 409, 500])
def test_stop_does_not_hide_failed_or_unresolved_ambiguous_lookup(
    monkeypatch: pytest.MonkeyPatch,
    code: int | None,
) -> None:
    client = _client(("ant_20261208_120000", True))
    client.learner_status.side_effect = lambda name: _raise_client_error(code if name == "ant" else 404)
    monkeypatch.setattr(stop, "DexScaleClient", lambda *a, **k: client)
    assert stop.run_stop("ant", ["node"]) == 1
    client.stop_script.assert_not_called()


def test_logs_never_shows_unrelated_rollout_errors(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    run = "ant_20261208_120000"
    client = _client((run, True))
    client.server_state.return_value = {
        "active_jobs": [
            {"run_name": run, "rollouts": [{"error": "selected error"}]},
            {"run_name": "other", "rollouts": [{"error": "unrelated error"}]},
        ]
    }
    monkeypatch.setattr(logs, "DexScaleClient", lambda *a, **k: client)
    logs.run_logs("ant", ["node"])
    output = capsys.readouterr().out
    assert "selected error" in output and "unrelated error" not in output


def test_stop_reachable_run_when_another_server_is_unreachable(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    run = "ant_20261208_120000"
    healthy, dead = _client((run, True)), _client()
    dead.list_scripts.side_effect = DexScaleClientError("connection refused", "dead")
    clients = {"healthy": healthy, "dead": dead}
    monkeypatch.setattr(stop, "DexScaleClient", lambda server, **kwargs: clients[server])
    assert stop.run_stop(run, list(clients)) == 1
    healthy.stop_script.assert_called_once_with(run, job_id=run + "-id")
    dead.stop_script.assert_not_called()
    assert "connection refused" in capsys.readouterr().out


@pytest.mark.parametrize("from_config", [False, True])
def test_stop_alias_requires_every_requested_server_inventory(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    from_config: bool,
) -> None:
    from dex_scale import cli

    run = "ant_20261208_120000"
    healthy, dead = _client((run, True)), _client()
    dead.list_scripts.side_effect = DexScaleClientError("connection refused", "dead")
    clients = {"healthy": healthy, "dead": dead}
    monkeypatch.setattr(stop, "DexScaleClient", lambda server, **kwargs: clients[server])
    config = Mock()
    config.name = "ant"
    monkeypatch.setattr(cli, "load_config", lambda path: config)
    monkeypatch.setattr(cli, "resolve_servers", lambda cfg, servers: list(clients))

    with pytest.raises(SystemExit) as exc:
        cli.main(["stop", "experiments/configs/ant.py" if from_config else "ant"])

    assert exc.value.code == 1
    for client in clients.values():
        client.stop_script.assert_not_called()
        client.script_logs.assert_not_called()
    output = capsys.readouterr().out
    assert "dead" in output and "connection refused" in output
    assert "exact run name" in output


def test_logs_reads_reachable_run_when_another_server_is_unreachable(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    run = "ant_20261208_120000"
    healthy, dead = _client((run, True)), _client()
    dead.list_scripts.side_effect = DexScaleClientError("connection refused", "dead")
    clients = {"healthy": healthy, "dead": dead}
    monkeypatch.setattr(logs, "DexScaleClient", lambda server, **kwargs: clients[server])

    assert logs.run_logs("ant", list(clients)) == 1
    assert healthy.script_logs.call_args_list[0].args[0] == run
    dead.script_logs.assert_not_called()
    assert "connection refused" in capsys.readouterr().out


@pytest.mark.parametrize("command", ["stop", "logs"])
def test_alias_identity_lookup_failure_preserves_stop_safety_and_partial_logs(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], command: str
) -> None:
    run = "ant_20261208_120000"
    healthy = _client((run, True))
    failed = _client(("release_ant_20261208_130000_aabbccdd", True))
    failed.learner_status.side_effect = DexScaleClientError("identity lookup failed", "failed", 500)
    clients = {"healthy": healthy, "failed": failed}
    module = stop if command == "stop" else logs
    monkeypatch.setattr(module, "DexScaleClient", lambda server, **kwargs: clients[server])

    result = stop.run_stop("ant", list(clients)) if command == "stop" else logs.run_logs("ant", list(clients))

    assert result == 1
    for client in clients.values():
        client.list_scripts.assert_called_once()
        client.stop_script.assert_not_called()
    failed.learner_status.assert_called_once_with("ant")
    failed.script_logs.assert_not_called()
    if command == "stop":
        healthy.script_logs.assert_not_called()
    else:
        assert healthy.script_logs.call_args_list[0].args[0] == run
    assert "identity lookup failed" in capsys.readouterr().out


@pytest.mark.parametrize("status_code", [500, 503])
def test_stop_exact_run_does_not_require_alias_identity_lookups(
    monkeypatch: pytest.MonkeyPatch, status_code: int
) -> None:
    run = "ant_20261208_120000"
    clients = {"a": _client((run + "_rank0", True)), "b": _client((run + "_rank1", True))}
    for server, client in clients.items():
        client.learner_status.side_effect = DexScaleClientError("identity lookup failed", server, status_code)
    monkeypatch.setattr(stop, "DexScaleClient", lambda server, **kwargs: clients[server])

    assert stop.run_stop(run, list(clients)) == 0
    for rank, client in enumerate(clients.values()):
        script = run + f"_rank{rank}"
        client.stop_script.assert_called_once_with(script, job_id=script + "-id")
        client.learner_status.assert_not_called()


@pytest.mark.parametrize("per_script", [False, True])
def test_stop_refuses_unavailable_control_during_alias_resolution(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], per_script: bool
) -> None:
    run = "ant_20261208_120000"
    unidentified = "release_ant_20261208_130000_aabbccdd"
    client = _client((run + "_rank0", True), (run + "_rank1", True), (unidentified, True))

    def lookup(name: str) -> dict[str, dict[str, str]]:
        if per_script:
            if name == "ant":
                _raise_client_error(409)
            if name != unidentified:
                return {"learner": {"experiment_name": "ant", "run_name": run}}
        raise DexScaleClientError("control socket unavailable", "node", 503)

    client.learner_status.side_effect = lookup
    monkeypatch.setattr(stop, "DexScaleClient", lambda *args, **kwargs: client)

    assert stop.run_stop("ant", ["node"]) == 1
    client.stop_script.assert_not_called()
    client.release_workers.assert_not_called()
    assert "control socket unavailable" in capsys.readouterr().out


def test_logs_can_use_timestamped_names_when_learner_controls_are_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    run = "ant_20261208_120000"
    client = _client((run, True))
    client.learner_status.side_effect = DexScaleClientError("control socket unavailable", "node", 503)
    monkeypatch.setattr(logs, "DexScaleClient", lambda *args, **kwargs: client)

    assert logs.run_logs("ant", ["node"]) == 0
    assert client.script_logs.call_args_list[0].args[0] == run


def test_unreachable_server_does_not_hide_ambiguity_on_reachable_nodes(monkeypatch: pytest.MonkeyPatch) -> None:
    clients = {
        "a": _client(("ant_20261208_120000", True)),
        "b": _client(("ant_20261208_130000", True)),
        "dead": _client(),
    }
    clients["dead"].list_scripts.side_effect = DexScaleClientError("connection refused", "dead")
    monkeypatch.setattr(stop, "DexScaleClient", lambda server, **kwargs: clients[server])
    assert stop.run_stop("ant", list(clients)) == 1
    for client in clients.values():
        client.stop_script.assert_not_called()


def test_logs_ignore_unrelated_setup_and_sync_scripts_during_alias_resolution(monkeypatch: pytest.MonkeyPatch) -> None:
    old, new = "ant_20261208_120000", "ant_20261208_130000"
    client = _client((old, True), (new, True), ("setup", True), ("sync", True))

    def lookup(name: str) -> dict[str, dict[str, str]]:
        if name == "ant":
            _raise_client_error(409)
        if name in {old, new}:
            return {"learner": {"experiment_name": "ant", "run_name": name}}
        _raise_client_error(404)

    client.learner_status.side_effect = lookup
    monkeypatch.setattr(logs, "DexScaleClient", lambda *args, **kwargs: client)
    assert logs.run_logs("ant", ["node"]) == 0
    assert client.script_logs.call_args_list[0].args[0] == new


def test_logs_missing_script_returns_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    client = _client()
    client.script_logs.side_effect = DexScaleClientError("No such script", "node", 404)
    monkeypatch.setattr(logs, "DexScaleClient", lambda *args, **kwargs: client)
    assert logs.run_logs("missing", ["node"]) == 1


def test_alias_does_not_infer_identity_from_an_arbitrary_hex_suffix(monkeypatch: pytest.MonkeyPatch) -> None:
    client = _client(("ant_20261208_120000_deadbeef", True))
    monkeypatch.setattr(stop, "DexScaleClient", lambda *args, **kwargs: client)
    assert stop.run_stop("ant", ["node"]) == 1
    client.stop_script.assert_not_called()


def test_logs_orders_authoritative_ci_runs_by_time_not_branch_prefix(monkeypatch: pytest.MonkeyPatch) -> None:
    old, new = "z-branch_ant_20261208_120000_aabbccdd", "a-branch_ant_20261208_130000_abcdef12"
    client = _client((old, True), (new, True))

    def lookup(name: str) -> dict[str, dict[str, str]]:
        if name == "ant":
            _raise_client_error(409)
        return {"learner": {"experiment_name": "ant", "run_name": name}}

    client.learner_status.side_effect = lookup
    monkeypatch.setattr(logs, "DexScaleClient", lambda *args, **kwargs: client)
    assert logs.run_logs("ant", ["node"]) == 0
    assert client.script_logs.call_args_list[0].args[0] == new
