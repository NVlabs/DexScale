"""Single-action diagnostics keep vector storage and scalar presence counts."""

from types import SimpleNamespace

import pytest
import torch

from dex_scale.rollouts.dex_rl import DexRLRollout
from dex_scale.rollouts.episode import control_info_tensor_specs, counted_info_tensor_specs
from dex_scale.utils.env_info_sharing import EnvInfoSharing


@pytest.mark.parametrize("chunk_size", [1, 4])
def test_prepared_diagnostics_preserve_control_means(chunk_size: int, monkeypatch: pytest.MonkeyPatch) -> None:
    rollout = DexRLRollout({
        "task": "test", "worker_id": 0, "device": "cpu",
        "envs_per_rollout": 3, "buffer_name": "unused", "config": "/unused.yaml",
    })
    rollout.device = "cpu"
    rollout._task_metric_sources = ()
    rollout.rollout_policy = None
    rollout.info_tensor_specs = {}
    rollout.env = SimpleNamespace(get_env_info=lambda: {"action_space": None})
    rollout._discover_info_tensor_specs = lambda *args: {
        "per_env": {"shape": (), "dtype": "float32", "is_scalar_aggregate": False},
        "global": {"shape": (), "dtype": "float32", "is_scalar_aggregate": True},
    }

    def create_policy() -> None:
        rollout.rollout_policy = SimpleNamespace(action_chunk_size=chunk_size, decision_horizon=2)

    rollout.create_policy_wrapper = create_policy
    rollout.get_env_info = lambda: {
        "obs_shape": (3,),
        "action_shape": (2,),
        "info_tensor_specs": rollout.info_tensor_specs,
    }
    monkeypatch.setattr(EnvInfoSharing, "save_env_info", lambda **kwargs: None)
    rollout._share_env_info()
    values = torch.tensor([2.0, 4.0, 12.0])
    infos = {"per_env": values, "global": torch.tensor(7.0)}
    valid = None if chunk_size == 1 else torch.tensor([True, True, False])
    extra = rollout.process_info_tensors_for_buffer(infos, 0, {}, valid=valid)
    if chunk_size == 1:
        # No per-control reduction or GPU counter is needed for one control per row.
        assert extra["info_per_env"].data_ptr() == values.data_ptr()
        assert extra["info_per_env"].mean() == 6.0
        assert rollout.local_scalar_aggregates["global"][0] == 7.0
        rollout.stage_scalar_counts()
        assert rollout.local_scalar_aggregates["global/contributed_rows"][0] == 1.0
        assert not any("contributed_controls" in key for key in rollout.info_tensor_specs)
    else:
        assert extra == {}
        metrics = rollout.local_scalar_aggregates
        assert metrics["per_env"][0] / metrics["per_env/contributed_controls"][0] == 3.0
        assert metrics["global"][0] / metrics["global/contributed_controls"][0] == 7.0


@pytest.mark.parametrize("chunk_size", [1, 4])
@pytest.mark.parametrize("padding", ["partial", "all"])
@pytest.mark.parametrize("kind", ["python", "scalar", "singleton"])
def test_global_reports_count_controls_across_different_worker_sizes(
    chunk_size: int,
    padding: str,
    kind: str,
) -> None:
    numerator = denominator = 0.0
    for num_envs, scalar in ((2, 1.0), (6, 3.0)):
        rollout = DexRLRollout.__new__(DexRLRollout)
        rollout.config = {"envs_per_rollout": num_envs}
        rollout.device = "cpu"
        rollout._task_metric_sources = ()
        declared = {"global": {"shape": (), "dtype": "float32", "is_scalar_aggregate": True}}
        schema = counted_info_tensor_specs(declared) if chunk_size == 1 else control_info_tensor_specs(declared)
        rollout.info_tensor_specs = schema
        rollout.init_scalar_aggregates(schema, 4 if chunk_size == 1 else 1)
        if kind == "python":
            value = scalar
        elif kind == "scalar":
            value = torch.tensor(scalar)
        else:
            value = torch.tensor([scalar])
        valid = torch.zeros(num_envs, dtype=torch.bool)
        if padding == "partial":
            valid[0] = True
        for control in range(4):
            rollout.process_info_tensors_for_buffer(
                {"global": value},
                control if chunk_size == 1 else 0,
                {},
                accumulate_scalars=chunk_size > 1,
                valid=None if chunk_size == 1 else valid,
            )
        rollout.stage_scalar_counts()
        count_key = schema["global"]["report_as"]["divide_by"]
        numerator += float(rollout.local_scalar_aggregates["global"].sum())
        denominator += float(rollout.local_scalar_aggregates[count_key].sum())
    assert denominator == 8.0
    assert numerator / denominator == 2.0


def _discovered_global_rollout(num_envs: int) -> DexRLRollout:
    rollout = DexRLRollout.__new__(DexRLRollout)
    rollout.config = {"envs_per_rollout": num_envs}
    rollout.device = "cpu"
    rollout.worker_id = 0
    rollout._task_metric_sources = ()
    env = SimpleNamespace(reset=lambda: None, step=lambda actions: (None, None, None, {"global": torch.tensor(1.0)}))
    discovered = rollout._discover_info_tensor_specs(env, SimpleNamespace(shape=(2,)))
    rollout.info_tensor_specs = control_info_tensor_specs(discovered)
    rollout.init_scalar_aggregates(rollout.info_tensor_specs, 1)
    return rollout


@pytest.mark.parametrize("value", [
    torch.tensor([2.0, 4.0, 6.0]),
    torch.tensor([2.0, 4.0]),
    torch.tensor([[2.0, 4.0, 6.0]]),
    torch.tensor([[2.0], [4.0], [6.0]]),
    torch.empty(0),
])
def test_discovered_global_scalar_refuses_runtime_vector_or_shape_drift(value: torch.Tensor) -> None:
    rollout = _discovered_global_rollout(3)
    with pytest.raises(ValueError, match="Global info metric 'global'.*scalar"):
        rollout.process_info_tensors_for_buffer(
            {"global": value}, 0, {}, accumulate_scalars=True, valid=torch.ones(3, dtype=torch.bool),
        )
    assert rollout.local_scalar_aggregates["global"][0] == 0
    assert rollout.local_scalar_aggregates["global/contributed_controls"][0] == 0


@pytest.mark.parametrize("num_envs", [1, 3])
@pytest.mark.parametrize("value", [5, 5.0, torch.tensor(5.0), torch.tensor([5.0])])
def test_discovered_global_scalar_retains_supported_forms(num_envs: int, value: int | float | torch.Tensor) -> None:
    rollout = _discovered_global_rollout(num_envs)
    output = rollout.process_info_tensors_for_buffer(
        {"global": value}, 0, {}, accumulate_scalars=True, valid=torch.zeros(num_envs, dtype=torch.bool),
    )
    assert output == {}
    assert rollout.local_scalar_aggregates["global"][0] == 5
    assert rollout.local_scalar_aggregates["global/contributed_controls"][0] == 1
