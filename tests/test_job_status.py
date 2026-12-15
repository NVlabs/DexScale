"""Job status reports live placement without consulting launch-time GPU lists."""

import json
from typing import Any
from unittest.mock import Mock

import pytest

from dex_scale import cli
from dex_scale.cluster.client import DexScaleClientError
from dex_scale.cluster.commands import learner, status


def _status(**changes: Any) -> dict[str, Any]:
    return {
        "status": "success",
        "learner": {
            "experiment_name": "ant",
            "run_name": "ant_123",
            "orchestrator_pid": 42,
            "learner_pid": 43,
            "learner_alive": True,
            "monitor_paused": False,
            "state": "ready",
            "generation": "3",
            "restart_supported": True,
            "rollout_stage": "fresh",
            "operation": None,
            "node_rank": 0,
            "node_world_size": 1,
            "learner_gpus": ["cuda:0"],
            "rollout_gpus": ["cuda:1", "cuda:2"],
            **changes,
        },
    }


@pytest.fixture
def clients(monkeypatch: pytest.MonkeyPatch) -> dict[str, Mock]:
    clients = {}

    def client(server: str) -> Mock:
        clients[server].server = server
        return clients[server]

    monkeypatch.setattr(learner, "DexScaleClient", client)
    return clients


@pytest.mark.parametrize("json_output", [False, True])
def test_status_name_dispatches_to_live_job_status(monkeypatch: pytest.MonkeyPatch, json_output: bool) -> None:
    run = Mock(return_value=0)
    load = Mock(side_effect=AssertionError("A job name is not a configuration file"))
    monkeypatch.setattr(learner, "run_learner", run)
    monkeypatch.setattr(cli, "load_config", load)
    flags = ["--json"] if json_output else []
    with pytest.raises(SystemExit) as exit:
        cli.main(["status", "ant_123", "--servers", "localhost:8000", *flags])
    assert exit.value.code == 0
    run.assert_called_once_with("status", "ant_123", ["localhost:8000"], json_output=json_output, job_status=True)


@pytest.mark.parametrize("config_path", [None, "experiments/ant.py"])
def test_cluster_and_config_status_keep_existing_behavior(
    monkeypatch: pytest.MonkeyPatch, config_path: str | None
) -> None:
    run, config = Mock(), Mock()
    monkeypatch.setattr(status, "run_status", run)
    monkeypatch.setattr(cli, "load_config", Mock(return_value=config))
    cli.main(["status", *([config_path] if config_path else []), "--servers", "localhost:8000"])
    run.assert_called_once_with(["localhost:8000"], config if config_path else None)


@pytest.mark.parametrize("target", [[], ["ant.py"]])
def test_json_requires_a_job_name(target: list[str]) -> None:
    with pytest.raises(SystemExit) as exit:
        cli.main(["status", *target, "--json", "--servers", "localhost:8000"])
    assert exit.value.code == 2


@pytest.mark.parametrize("json_output", [False, True])
@pytest.mark.parametrize("local_gpus", [["cuda:5"], []])
def test_elastic_status_resolves_coordinator_and_remote_placement(
    clients: dict[str, Mock],
    capsys: pytest.CaptureFixture[str],
    json_output: bool,
    local_gpus: list[str],
) -> None:
    servers = {"gpu-b:8000": ["cuda:3", "cuda:4"]}
    if local_gpus:
        servers["local"] = local_gpus
    clients["localhost:8000"] = Mock(
        learner_status=Mock(
            return_value=_status(
                elastic={"servers": servers, "generation": 3},
                restart_supported=False,
            )
        )
    )
    assert learner.run_learner("status", "ant_123", list(clients), job_status=True, json_output=json_output) == 0
    captured = capsys.readouterr()
    assert captured.err == ""
    expected = [
        {"server": "localhost:8000", "learner_gpus": local_gpus, "rollout_gpus": ["cuda:1", "cuda:2"]},
        {"server": "gpu-b:8000", "learner_gpus": ["cuda:3", "cuda:4"], "rollout_gpus": []},
    ]
    if json_output:
        result = json.loads(captured.out)
        assert result["status"] == "success"
        assert result["run_name"] == "ant_123"
        assert result["servers"] == expected
    else:
        assert "SERVER" in captured.out and "LEARNER GPUS" in captured.out and "ROLLOUT GPUS" in captured.out
        assert "cuda:0" not in captured.out
        for row in expected:
            line = next(line for line in captured.out.splitlines() if line.startswith(row["server"]))
            assert (", ".join(row["learner_gpus"]) or "-") in line
            assert (", ".join(row["rollout_gpus"]) or "-") in line
    clients["localhost:8000"].learner_control.assert_not_called()
    clients["localhost:8000"].server_state.assert_not_called()


def test_fixed_cohort_combines_each_servers_live_placement(
    clients: dict[str, Mock], capsys: pytest.CaptureFixture[str]
) -> None:
    clients.update(
        {
            "a:8000": Mock(learner_status=Mock(return_value=_status(node_world_size=2))),
            "b:8000": Mock(
                learner_status=Mock(
                    return_value=_status(
                        node_rank=1,
                        node_world_size=2,
                        learner_gpus=["cuda:2"],
                        rollout_gpus=[],
                        restart_supported=False,
                    )
                )
            ),
            "unrelated:8000": Mock(learner_status=Mock(side_effect=DexScaleClientError("not found", "unrelated:8000", 404))),
        }
    )
    assert learner.run_learner("status", "ant", list(clients), job_status=True, json_output=True) == 0
    rows = json.loads(capsys.readouterr().out)["servers"]
    assert rows == [
        {"server": "a:8000", "learner_gpus": ["cuda:0"], "rollout_gpus": ["cuda:1", "cuda:2"]},
        {"server": "b:8000", "learner_gpus": ["cuda:2"], "rollout_gpus": []},
    ]


@pytest.mark.parametrize(
    "problem",
    ["different_runs", "missing_peer", "missing_rollouts", "missing_learners", "invalid_rollouts", "invalid_rank"],
)
def test_job_status_does_not_invent_a_complete_placement(
    clients: dict[str, Mock],
    capsys: pytest.CaptureFixture[str],
    problem: str,
) -> None:
    first = _status()
    if problem == "different_runs":
        clients["b:8000"] = Mock(learner_status=Mock(return_value=_status(run_name="ant_other")))
    elif problem == "missing_peer":
        first["learner"]["node_world_size"] = 2
    elif problem == "missing_rollouts":
        del first["learner"]["rollout_gpus"]
    elif problem == "missing_learners":
        del first["learner"]["learner_gpus"]
    elif problem == "invalid_rollouts":
        first["learner"]["rollout_gpus"] = None
    elif problem == "invalid_rank":
        first["learner"]["node_rank"] = None
    clients["a:8000"] = Mock(learner_status=Mock(return_value=first))
    assert learner.run_learner("status", "ant", list(clients), job_status=True, json_output=True) == 1
    result = json.loads(capsys.readouterr().out)
    assert result["status"] == "error"
    assert "servers" not in result


@pytest.mark.parametrize(
    "changes",
    [
        {"elastic": None},
        {"elastic": []},
        {"elastic": {}},
        {"elastic": {"servers": []}},
        {"elastic": {"servers": {"": ["cuda:0"]}}},
        {"run_name": None},
        {"run_name": []},
        {"run_name": ""},
        {"node_rank": []},
        {"node_world_size": []},
    ],
)
def test_invalid_job_response_returns_one_json_error(
    clients: dict[str, Mock], capsys: pytest.CaptureFixture[str], changes: dict[str, Any]
) -> None:
    clients["localhost:8000"] = Mock(learner_status=Mock(return_value=_status(**changes)))
    assert learner.run_learner("status", "ant", list(clients), job_status=True, json_output=True) == 1
    captured = capsys.readouterr()
    assert captured.err == ""
    assert json.loads(captured.out)["status"] == "error"
    clients["localhost:8000"].learner_control.assert_not_called()


def test_coordinator_address_combines_all_its_learner_placements(
    clients: dict[str, Mock],
    capsys: pytest.CaptureFixture[str],
) -> None:
    clients["localhost:8000"] = Mock(
        learner_status=Mock(
            return_value=_status(
                server="stale:8000",
                elastic={"servers": {"local": ["cuda:0"], "localhost:8000": ["cuda:5"]}},
            )
        )
    )
    assert learner.run_learner("status", "ant", list(clients), job_status=True, json_output=True) == 0
    assert json.loads(capsys.readouterr().out)["servers"] == [
        {"server": "localhost:8000", "learner_gpus": ["cuda:0", "cuda:5"], "rollout_gpus": ["cuda:1", "cuda:2"]},
    ]
