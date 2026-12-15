from unittest.mock import Mock

from dex_scale.cluster.client import DexScaleClientError
from dex_scale.cluster.commands import stop


def test_stop_timeout_does_not_release_claims(monkeypatch, capsys):
    client = Mock()
    client.list_scripts.side_effect = DexScaleClientError("timed out", "node:9000")
    monkeypatch.setattr(stop, "DexScaleClient", lambda *a, **kw: client)
    assert stop.run_stop("run", ["node:9000"]) == 1
    client.release_workers.assert_not_called()
    assert "Stop complete" not in capsys.readouterr().out


def test_stop_error_envelope_is_failure(monkeypatch):
    client = Mock()
    client.list_scripts.return_value = {"scripts": [{"name": "run", "running": True}]}
    client.stop_script.return_value = {"status": "error", "message": "still running"}
    monkeypatch.setattr(stop, "DexScaleClient", lambda *a, **kw: client)
    assert stop.run_stop("run", ["node:9000"]) == 1
    client.release_workers.assert_not_called()


def test_stop_confirms_crashed_script_cleanup(monkeypatch):
    client = Mock()
    client.list_scripts.return_value = {"scripts": [{"name": "run", "running": False}]}
    client.stop_script.return_value = {"status": "success"}
    client.release_workers.return_value = {"released": [0]}
    monkeypatch.setattr(stop, "DexScaleClient", lambda *a, **kw: client)
    assert stop.run_stop("run", ["node:9000"]) == 0
    client.stop_script.assert_called_once_with("run")


def test_stop_no_match_is_not_success(monkeypatch):
    client = Mock()
    client.list_scripts.return_value = {"scripts": []}
    monkeypatch.setattr(stop, "DexScaleClient", lambda *a, **kw: client)
    assert stop.run_stop("run", ["node:9000"]) == 1
    client.release_workers.assert_not_called()


def test_gpu_transport_failure_is_not_invalid_placement(monkeypatch, capsys):
    from dex_scale.cluster.commands import launch
    from dex_scale.cluster.config import ExperimentConfig, NodeConfig

    config = ExperimentConfig(
        name="run",
        tasks=["Isaac-Ant-Direct"],
        per_node=NodeConfig(
            learner_gpus=["cuda:0"],
            rollout_gpus=["cuda:1"],
            envs_per_rollout=1,
            learner_batch_slots=1,
            replay_buffer={"capacity_slots": 1},
        ),
    )
    client = Mock()
    client.pool_status.side_effect = DexScaleClientError("timed out", "node:9000")
    constructor = Mock(return_value=client)
    monkeypatch.setattr(launch, "DexScaleClient", constructor)
    assert launch.run_launch(config, ["node:9000"], skip_setup=True) == 1
    output = capsys.readouterr().out
    assert "Control-plane preflight failed" in output
    assert "GPU validation failed" not in output
    client.claim_workers.assert_not_called()
    assert constructor.call_args.kwargs["timeout"] == 30


def test_partial_cohort_stop_is_failure_and_keeps_unconfirmed_node_claim(monkeypatch):
    good, bad = Mock(), Mock()
    for client in (good, bad):
        client.list_scripts.return_value = {"scripts": [{"name": "run", "running": True}]}
    good.stop_script.return_value = {"status": "success"}
    good.release_workers.return_value = {"status": "success"}
    bad.stop_script.side_effect = DexScaleClientError("timed out", "bad:9000")
    monkeypatch.setattr(stop, "DexScaleClient", lambda server, **kw: {"good:9000": good, "bad:9000": bad}[server])
    assert stop.run_stop("run", ["good:9000", "bad:9000"]) == 1
    good.release_workers.assert_called_once_with("run")
    bad.release_workers.assert_not_called()


def test_stop_matches_only_named_run_and_its_numeric_ranks(monkeypatch):
    run = "task_20261008_120000"
    client = Mock()
    client.list_scripts.return_value = {"scripts": [{"name": name} for name in (
        run, run + "_rank0", run + "_rank12", run + "_rank12_extra",
        run + "_other", "task_20261008_120001", "task_rank0",
    )]}
    client.stop_script.return_value = {"status": "success"}
    client.release_workers.return_value = {"status": "success"}
    monkeypatch.setattr(stop, "DexScaleClient", lambda *a, **kw: client)
    assert stop.run_stop(run, ["node:9000"]) == 0
    assert [call.args[0] for call in client.stop_script.call_args_list] == [run, run + "_rank0", run + "_rank12"]
