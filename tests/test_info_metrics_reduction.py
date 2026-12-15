"""Production-path regressions for sampled info and fresh scalar aggregates."""
from types import SimpleNamespace

import pytest
import torch

import dex_scale.learners.dex_rl as learner_module
from dex_scale.learners.dex_rl import DexRLLearner
from dex_scale.utils.aggregates import reduce_info_metrics


@pytest.mark.parametrize("value", [torch.tensor([20000003]), torch.tensor([1.0000000000000002], dtype=torch.float64)])
@pytest.mark.parametrize("chunked", [False, True])
def test_one_element_vector_global_metric_preserves_precision(value: torch.Tensor, chunked: bool) -> None:
    from dex_scale.rollouts.dex_rl import DexRLRollout
    from dex_scale.rollouts.episode import control_info_tensor_specs, counted_info_tensor_specs

    rollout = DexRLRollout({"task": "stub", "device": "cpu", "envs_per_rollout": 4})
    declarations = {"metric": {"shape": (), "dtype": str(value.dtype).removeprefix("torch."), "is_scalar_aggregate": True}}
    specs = control_info_tensor_specs(declarations) if chunked else counted_info_tensor_specs(declarations)
    rollout.info_tensor_specs = specs
    rollout.init_scalar_aggregates(specs, 1)
    rollout.process_info_tensors_for_buffer({"metric": value}, 0, {}, accumulate_scalars=chunked)
    assert rollout.local_scalar_aggregates["metric"][0].item() == value.item()


def test_episode_aggregates_reduce_in_accumulator_precision() -> None:
    from dex_scale.rollouts.episode import compute_step_aggregates

    values = torch.tensor([2**24, 1, -(2**24)], dtype=torch.float32)
    finished = torch.ones(3, dtype=torch.bool)
    aggregates = compute_step_aggregates(values, torch.ones(3), finished, dtype=torch.float64)
    assert set(aggregates) == {"ep_return_sum", "ep_length_sum", "ep_count"}
    assert all(value.dtype == torch.float64 for value in aggregates.values())
    assert aggregates["ep_return_sum"] == 1
    assert aggregates["ep_length_sum"] == 3
    assert aggregates["ep_count"] == 3


def test_single_control_episode_reduction_retains_develop_precision() -> None:
    from dex_rl.collectors.action_chunks import ControlStep

    from dex_scale.rollouts.dex_rl import DexRLRollout

    rollout = DexRLRollout.__new__(DexRLRollout)
    rollout.rollout_policy = SimpleNamespace(reward_statistics=None)
    rollout._ep_return = torch.tensor([2**24, 1, -(2**24)], dtype=torch.float32)
    rollout._ep_steps = torch.ones(3)
    rollout.local_scalar_aggregates = {
        name: torch.zeros(1, dtype=torch.float64) for name in ("ep_return_sum", "ep_length_sum", "ep_count")
    }
    rollout._collection_step = 0
    rollout._collection_info = {}
    rollout.process_info_tensors_for_buffer = lambda *args, **kw: {}
    done = torch.ones(3, dtype=torch.bool)
    rollout._observe_control_step(ControlStep(0, {}, None, torch.zeros(3), done, ~done, done, None, {}))
    assert rollout.local_scalar_aggregates["ep_return_sum"][0] == 0
    assert rollout.local_scalar_aggregates["ep_length_sum"][0] == 6
    assert rollout.local_scalar_aggregates["ep_count"][0] == 3


def _learner():
    learner = DexRLLearner.__new__(DexRLLearner)
    learner.device = "cpu"
    learner.distributed = False
    learner.local_rank = 0
    return learner


@pytest.mark.parametrize("contributions", [0, 1, 8])
def test_sampled_objective_does_not_depend_on_fresh_horizons(contributions):
    learner = _learner()
    specs = {"true_objective": {"is_scalar_aggregate": False},
             "adr": {"is_scalar_aggregate": True}}
    metrics, _ = learner._reduce_episode_metrics(specs, {
        "info_true_objective": torch.full((24, 1024), 48.0),
        "info_adr": torch.full((24,), 12.0 * contributions),
    }, contributions, (0, 0))
    assert metrics["Info/true_objective"] == pytest.approx(48.0)
    if contributions:
        assert metrics["Info/adr"] == pytest.approx(12.0)
    else:
        assert "Info/adr" not in metrics


def test_sampled_metric_weights_elements_across_ranks(monkeypatch):
    vectors = []
    collective = SimpleNamespace(
        is_initialized=lambda: True, get_rank=lambda: 0, get_world_size=lambda: 2,
        ReduceOp=SimpleNamespace(SUM="sum"),
        all_reduce=lambda tensor, op: vectors.append(tensor.clone()),
    )
    monkeypatch.setattr(learner_module, "dist", collective)
    specs = {"objective": {"is_scalar_aggregate": False}}
    learner = _learner()
    learner.distributed = True
    learner._reduce_episode_metrics(specs, {"info_objective": torch.tensor([[2., 4.]])}, 8, (0, 0))
    collective.all_reduce = lambda tensor, op: tensor.add_(vectors[0])
    metrics, _ = learner._reduce_episode_metrics(specs, {"info_objective": torch.tensor([[12.]])}, 3, (0, 0))
    assert metrics["Info/objective"] == pytest.approx(6.0)


def test_sampled_metric_updates_without_fresh_reports_and_omits_when_absent():
    learner = _learner()
    specs = {"objective": {"is_scalar_aggregate": False}}
    for value in (7., 0.):
        metrics, _ = learner._reduce_episode_metrics(specs, {"info_objective": torch.full((2, 3), value)}, 0, (0, 0))
        assert metrics["Info/objective"] == value
    for info in ({}, {"info_objective": torch.empty((0, 3))}):
        metrics, _ = learner._reduce_episode_metrics(specs, info, 8, (0, 0))
        assert "Info/objective" not in metrics


def test_zero_contribution_iter_omits_info():
    plan = [("Info/in_success_region", 0), ("Info/adr_num_increments", 1)]
    assert reduce_info_metrics(plan, [0.84, 25.0], 1, 1) == {
        "Info/in_success_region": 0.84, "Info/adr_num_increments": 25.0,
    }
    assert reduce_info_metrics(plan, [0., 0.], 1, 0) == {}


def test_genuine_zero_recorded_when_contributing():
    assert reduce_info_metrics([("Info/in_success_region", 0)], [0.], 1, 1) == {
        "Info/in_success_region": 0.,
    }


def test_non_finite_contribution_count_fails_with_rank_context():
    """A NaN contribution count after the all_reduce names the rank and what
    it staged; ``int(nan)`` alone gave no way to trace the misaligned collective."""
    from dex_scale.utils.aggregates import check_reduced_contributions

    local = [0.5, 2.0, 3.0]
    with pytest.raises(RuntimeError, match=r"rank 1/3.*3 slots staged.*contributions=3.0"):
        check_reduced_contributions([1.0, 4.0, float("nan")], 2, rank=1, world_size=3, local=local)


def test_finite_contribution_count_rounds_to_int():
    from dex_scale.utils.aggregates import check_reduced_contributions

    assert check_reduced_contributions([0.0, 6.9999], 1, rank=0, world_size=2, local=[0.0, 3.0]) == 7


@pytest.mark.parametrize("derived", [False, True])
def test_removed_producer_is_omitted_and_new_contributions_resume(derived):
    learner = _learner()
    specs = {"reward": {"is_scalar_aggregate": True}}
    if derived:
        specs["reward"]["report_as"] = {"name": "Info/reward", "divide_by": "reward_count"}
        specs["reward_count"] = {"is_scalar_aggregate": True}
    for value, count, expected in [(12., 2., 6.), (0., 0., None), (0., 0., None), (0., 1., 0.), (9., 1., 9.)]:
        info = {"info_reward": torch.tensor([value])}
        if derived:
            info["info_reward_count"] = torch.tensor([count])
        metrics, _ = learner._reduce_episode_metrics(specs, info, int(count), (0, 0))
        if expected is None:
            assert "Info/reward" not in metrics
        else:
            assert metrics["Info/reward"] == expected
