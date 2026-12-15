"""Terminal views distinguish run identity from experiment labels and pool placement."""

import io
from unittest.mock import Mock

import pytest
from rich.console import Console

from dex_scale.cluster.client import DexScaleClientError
from dex_scale.cluster.commands import dashboard, launch
from dex_scale.cluster.config import ExperimentConfig, NodeConfig


def _dashboard_text(monkeypatch: pytest.MonkeyPatch, state: dict) -> str:
    output = io.StringIO()
    console = Console(file=output, width=220, color_system=None)
    monkeypatch.setattr(dashboard, "_query_server", lambda server: (server, state))
    monkeypatch.setattr("rich.console.Console", lambda: console)

    def interrupted(_: float) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(dashboard.time, "sleep", interrupted)
    dashboard.run_dashboard(["node"])
    return output.getvalue()


def test_dashboard_joins_run_claims_to_experiment_row(monkeypatch: pytest.MonkeyPatch) -> None:
    run = "ant_20261208_120000"
    text = _dashboard_text(
        monkeypatch,
        {
            "worker_claims": {"0": run},
            "active_jobs": [
                {"experiment_name": "ant", "run_name": run, "name": run + "_rank0", "metrics": {"reward": 5.0}},
            ],
        },
    )
    assert "starting..." not in text
    assert "5.0" in text


def test_dashboard_preserves_concurrent_runs_of_same_experiment(monkeypatch: pytest.MonkeyPatch) -> None:
    text = _dashboard_text(
        monkeypatch,
        {
            "worker_claims": {},
            "active_jobs": [
                {"experiment_name": "ant", "run_name": "ant_20261208_120000", "metrics": {"reward": 5.0}},
                {"experiment_name": "ant", "run_name": "ant_20261208_120100", "metrics": {"reward": 8.0}},
            ],
        },
    )
    assert "5.0" in text and "8.0" in text


def test_gpu_validation_does_not_infer_learner_devices_from_rollout_pool(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture,
) -> None:
    config = ExperimentConfig(
        name="ant",
        tasks=["Isaac-Ant-Direct-v0"],
        learner="dex_rl",
        rollout="dex_rl",
        per_node=NodeConfig(
            rollout_gpus=["cuda:0"],
            learner_gpus=["cuda:1"],
            envs_per_rollout=4096,
            replay_buffer={"capacity_slots": 8192},
        ),
    )
    client = Mock()
    client.pool_status.return_value = {"pool": {"gpu_pools": {"0": {"workers": []}}}}
    client.server_state.return_value = {
        "gpu_layout": {
            "gpus": [{"smi_index": "0", "uuid": "GPU-first"}, {"smi_index": "1", "uuid": "GPU-second"}],
            "visibility": {"CUDA_VISIBLE_DEVICES": None},
        }
    }
    monkeypatch.setattr(launch, "DexScaleClient", lambda *a, **k: client)
    assert launch._validate_gpus(config, ["node"])
    assert "may not exist" not in capsys.readouterr().out


@pytest.mark.parametrize(
    "mask,learner,valid",
    [
        (None, "cuda:2", False),
        ("1,0", "cuda:1", True),
        ("1", "cuda:1", False),
        ("GPU-second", "cuda:0", True),
        ("", "cuda:0", False),
    ],
)
def test_learner_gpu_validation_uses_server_visibility(
    monkeypatch: pytest.MonkeyPatch,
    mask: str | None,
    learner: str,
    valid: bool,
) -> None:
    config = ExperimentConfig(
        name="ant",
        tasks=["Isaac-Ant-Direct"],
        per_node=NodeConfig(
            rollout_gpus=["cuda:0"], learner_gpus=[learner], envs_per_rollout=1, replay_buffer={"capacity_slots": 1}
        ),
    )
    client = Mock()
    client.pool_status.return_value = {"pool": {"gpu_pools": {"0": {}}}}
    client.server_state.return_value = {
        "gpu_layout": {
            "gpus": [{"smi_index": "0", "uuid": "GPU-first"}, {"smi_index": "1", "uuid": "GPU-second"}],
            "visibility": {"CUDA_VISIBLE_DEVICES": mask},
        }
    }
    monkeypatch.setattr(launch, "DexScaleClient", lambda *args, **kwargs: client)
    assert launch._validate_gpus(config, ["node"]) is valid


@pytest.mark.parametrize("mask", ["2", "0,0", "GPU-", "unrecognized", "0,GPU-second"])
def test_invalid_server_visibility_refuses_launch(monkeypatch: pytest.MonkeyPatch, mask: str) -> None:
    config = ExperimentConfig(
        name="ant",
        tasks=["Isaac-Ant-Direct"],
        per_node=NodeConfig(
            rollout_gpus=["cuda:0"], learner_gpus=["cuda:0"], envs_per_rollout=1, replay_buffer={"capacity_slots": 1}
        ),
    )
    client = Mock()
    client.pool_status.return_value = {"pool": {"gpu_pools": {"0": {}}}}
    client.server_state.return_value = {
        "gpu_layout": {
            "gpus": [{"uuid": "GPU-first"}, {"uuid": "GPU-second"}],
            "visibility": {"CUDA_VISIBLE_DEVICES": mask},
        }
    }
    monkeypatch.setattr(launch, "DexScaleClient", lambda *args, **kwargs: client)
    with pytest.raises(DexScaleClientError, match="Learner GPU placement was not validated"):
        launch._validate_gpus(config, ["node"])


def test_unavailable_gpu_inventory_reports_query_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    config = ExperimentConfig(
        name="ant",
        tasks=["Isaac-Ant-Direct"],
        per_node=NodeConfig(
            rollout_gpus=["cuda:0"], learner_gpus=["cuda:0"], envs_per_rollout=1, replay_buffer={"capacity_slots": 1}
        ),
    )
    client = Mock()
    client.pool_status.return_value = {"pool": {"gpu_pools": {"0": {}}}}
    client.server_state.return_value = {
        "gpu_layout": {
            "gpus": [],
            "visibility": {"CUDA_VISIBLE_DEVICES": None},
            "errors": ["GPU layout query unavailable: temporary driver error"],
        }
    }
    monkeypatch.setattr(launch, "DexScaleClient", lambda *args, **kwargs: client)
    with pytest.raises(DexScaleClientError, match="inventory is unavailable.*temporary driver error"):
        launch._validate_gpus(config, ["node"])
