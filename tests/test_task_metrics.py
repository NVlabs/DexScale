"""Task metrics retain their own denominators across mixed-simulator shards."""

import json
from types import SimpleNamespace

import pytest
import torch

import dex_scale.learners.dex_rl as learner_module
from dex_scale.learners.dex_rl import DexRLLearner
from dex_scale.rollouts.dex_rl import DexRLRollout
from dex_scale.rollouts.episode import (
    control_info_tensor_specs,
    copy_task_aggregates,
    episode_info_tensor_specs,
    task_info_tensor_specs,
)


def _specs():
    scalar = {"shape": (), "dtype": "float32", "is_scalar_aggregate": True}
    specs = {
        "in_success_region": dict(scalar),
        "adr_num_increments": dict(scalar),
        "per_env_info": {**scalar, "is_scalar_aggregate": False},
        **episode_info_tensor_specs(),
    }
    return specs, {**specs, **task_info_tensor_specs(specs, 2)}


def _horizon(task, success, adr, episode_count, reward_sum):
    source_specs, specs = _specs()
    values = {
        name: torch.zeros(2, dtype=torch.float64)
        for name, spec in specs.items()
        if spec["is_scalar_aggregate"]
    }
    values["in_success_region"].fill_(success)
    values["adr_num_increments"].fill_(adr)
    values["ep_count"].fill_(episode_count)
    values["ep_return_sum"].fill_(reward_sum)
    sources = tuple(name for name, spec in source_specs.items() if spec["is_scalar_aggregate"])
    copy_task_aggregates(values, task, sources)
    return {f"info_{name}": value for name, value in values.items()}


def _learner():
    learner = DexRLLearner.__new__(DexRLLearner)
    learner.device = "cpu"
    learner.distributed = False
    learner.local_rank = 0
    return learner


@pytest.mark.parametrize("controls_per_decision", [1, 4])
def test_control_reports_preserve_global_and_task_info_names(controls_per_decision: int) -> None:
    sources = control_info_tensor_specs(
        {
            "success": {"shape": (), "dtype": "float32", "is_scalar_aggregate": True},
            "log/Episode_Reward/x": {"shape": (), "dtype": "float32", "is_scalar_aggregate": True},
            **episode_info_tensor_specs(),
        }
    )
    specs = {**sources, **task_info_tensor_specs(sources, 1)}
    values = {name: torch.zeros(2, dtype=torch.float64) for name in specs}
    for name in ("success", "log/Episode_Reward/x"):
        values[name].fill_(6 * controls_per_decision)
        values[f"{name}/contributed_controls"].fill_(2 * controls_per_decision)
    values["ep_return_sum"].fill_(20)
    values["ep_count"].fill_(2)
    copy_task_aggregates(values, 0, tuple(sources))
    result, _ = _learner()._reduce_episode_metrics(
        specs,
        {f"info_{name}": value for name, value in values.items()},
        1,
        (0, 0),
    )
    assert result["Info/success"] == 3.0
    assert result["Info/log/Episode_Reward/x"] == 3.0
    assert result["Info/task_0/success"] == 3.0
    assert result["Info/task_0/log/Episode_Reward/x"] == 3.0
    assert result["episode_reward"] == 10.0
    assert result["Info/task_0/episode_reward"] == 10.0
    assert "log/Episode_Reward/x" not in result


def test_task_success_and_curriculum_do_not_divide_by_other_task_contributions(monkeypatch):
    """Exercise the actual learner collective and report_as reduction."""
    _, specs = _specs()
    newton = _horizon(0, 0.8, 4, 2, 10)
    physx = _horizon(1, 0.2, 8, 1, 20)
    vectors = []
    collective = SimpleNamespace(
        is_initialized=lambda: True,
        get_rank=lambda: 0, get_world_size=lambda: 2,
        ReduceOp=SimpleNamespace(SUM="sum"),
        all_reduce=lambda tensor, op: vectors.append(tensor.clone()),
    )
    monkeypatch.setattr(learner_module, "dist", collective)
    peer = _learner()
    peer.distributed = True
    peer._reduce_episode_metrics(specs, physx, 1, (0, 0))
    collective.all_reduce = lambda tensor, op: tensor.add_(vectors[0])
    learner = _learner()
    learner.distributed = True
    result, _ = learner._reduce_episode_metrics(specs, newton, 1, (0, 0))

    assert result["Info/in_success_region"] == pytest.approx(0.5)
    assert result["Info/task_0/in_success_region"] == pytest.approx(0.8)
    assert result["Info/task_1/in_success_region"] == pytest.approx(0.2)
    assert result["Info/task_0/adr_num_increments"] == pytest.approx(4)
    assert result["Info/task_1/adr_num_increments"] == pytest.approx(8)
    assert result["Info/task_0/episode_reward"] == pytest.approx(5)
    assert result["Info/task_1/episode_reward"] == pytest.approx(20)
    assert result["episode_reward"] == pytest.approx(10)


def test_absent_task_is_omitted_without_masking_a_real_zero():
    _, specs = _specs()
    learner = _learner()
    result, _ = learner._reduce_episode_metrics(specs, _horizon(0, 0.8, 4, 2, 10), 1, (0, 0))
    assert "Info/task_1/in_success_region" not in result
    result, _ = learner._reduce_episode_metrics(specs, _horizon(1, 0.2, 8, 1, 20), 1, (0, 0))
    assert "Info/task_0/in_success_region" not in result
    assert result["Info/task_1/in_success_region"] == pytest.approx(0.2)
    result, _ = learner._reduce_episode_metrics(specs, _horizon(0, 0.0, 4, 1, 0), 1, (0, 0))
    assert result["Info/task_0/in_success_region"] == 0.0
    assert "Info/task_1/in_success_region" not in result


def test_task_declaration_keeps_source_specs_and_skips_per_environment_payloads():
    sources, specs = _specs()
    assert specs["ep_return_sum"] == sources["ep_return_sum"]
    assert "task_0/per_env_info" not in specs
    assert specs["task_0/ep_return_sum"]["report_as"]["divide_by"] == "task_0/ep_count"
    assert task_info_tensor_specs(sources, 0) == {}


def test_named_task_reports_keep_indexed_storage_and_task_denominators():
    sources, indexed = _specs()
    named = {**sources, **task_info_tensor_specs(
        sources, 2, {"newton_task": 0, "physx_task": 1},
    )}
    assert named.keys() == indexed.keys()
    assert named["task_0/ep_return_sum"]["report_as"]["divide_by"] == "task_0/ep_count"
    result, _ = _learner()._reduce_episode_metrics(named, _horizon(0, 0.8, 4, 2, 10), 1, (0, 0))
    assert result["Info/newton_task/in_success_region"] == pytest.approx(0.8)
    assert result["Info/newton_task/episode_reward"] == pytest.approx(5)
    assert "Info/task_0/in_success_region" not in result
    assert "Info/physx_task/in_success_region" not in result


@pytest.mark.parametrize("mapping", [
    {"a": 0, "b": 0}, {"a": 2}, {"": 0}, {"a/b": 0}, {"task_1": 0},
])
def test_invalid_task_metric_labels_fail_at_declaration(mapping):
    sources, _ = _specs()
    with pytest.raises(ValueError):
        task_info_tensor_specs(sources, 2, mapping)


def test_rollout_submission_preserves_initial_metric_names_when_tasks_are_added(monkeypatch):
    from dex_scale.orchestration.rollout_manager import RolloutManager
    from dex_scale.orchestration.types import RolloutAssignment

    manager = RolloutManager(
        tasks=["newton_task"], envs_per_rollout=8, buffer_name="buf", enable_http=False,
    )
    manager.task_index_map = {"newton_task": 0}
    manager.max_num_tasks = 2
    submitted = []
    monkeypatch.setattr(
        manager, "_submit_via_filesystem",
        lambda request, template, name, args: submitted.append(list(args)) or True,
    )
    for index, task in enumerate(("newton_task", "physx_task")):
        manager.task_index_map[task] = index
        request = RolloutAssignment(
            worker_id=index + 1, task=task, assigned_gpu="cuda:0",
            dex_worker={"pid": index + 1, "port": None, "gpu_pool": "0"},
        )
        assert manager.submit_rollout_assignment(request, "/nonexistent/rollout.py")
        args = submitted[-1]
        assert json.loads(args[args.index("--task_index_map") + 1]) == {"newton_task": 0}
        assert args[args.index("--task_index") + 1] == str(index)


def test_metric_present_on_only_one_task_does_not_report_zero_for_other_task():
    sources, specs = _specs()
    sources["newton_only"] = dict(sources["in_success_region"])
    specs = {**sources, **task_info_tensor_specs(sources, 2)}
    aggregate = {
        name: torch.zeros(2, dtype=torch.float64)
        for name, spec in specs.items()
        if spec["is_scalar_aggregate"]
    }
    aggregate["newton_only"].fill_(3)
    all_sources = tuple(name for name, spec in sources.items() if spec["is_scalar_aggregate"])
    copy_task_aggregates(aggregate, 0, all_sources)
    copy_task_aggregates(aggregate, 1, tuple(name for name in all_sources if name != "newton_only"))
    info = {f"info_{name}": value for name, value in aggregate.items()}
    result, _ = _learner()._reduce_episode_metrics(specs, info, 2, (0, 0))
    assert result["Info/task_0/newton_only"] == pytest.approx(3)
    assert "Info/task_1/newton_only" not in result


def test_rollout_commits_task_reports_with_the_horizon_and_resets_them():
    source_specs, _ = _specs()
    rollout = DexRLRollout.__new__(DexRLRollout)
    rollout._reward_statistics_store = None
    rollout.config = {"task_index": 1}
    rollout._task_metric_sources = tuple(
        name for name, spec in source_specs.items() if spec["is_scalar_aggregate"]
    )
    rollout.local_scalar_aggregates = {
        name.removeprefix("info_"): value for name, value in _horizon(1, 0.7, 9, 1, 20).items()
    }
    # Task copies occur at commit, so callers only need to populate source values.
    for name, value in rollout.local_scalar_aggregates.items():
        if name.startswith("task_"):
            value.zero_()
    committed = {}
    rollout.storage = SimpleNamespace(
        extra_tensor_names=lambda: [f"info_{name}" for name in rollout.local_scalar_aggregates],
        commit_scalar_aggregates=lambda values: committed.update({name: value.clone() for name, value in values.items()}),
    )
    rollout.flush_scalar_aggregates_to_buffer()
    assert committed["info_task_1/in_success_region"].tolist() == pytest.approx([0.7, 0.7])
    assert committed["info_task_1/in_success_region/contributed_rows"].tolist() == [1, 1]
    assert committed["info_task_0/in_success_region/contributed_rows"].tolist() == [0, 0]
    assert all(torch.count_nonzero(value) == 0 for value in rollout.local_scalar_aggregates.values())


def test_conflicting_metric_reports_fail_before_training():
    from dex_scale.utils.aggregates import merge_metric_specs
    with pytest.raises(ValueError, match="Conflicting distributed metric declaration: adr"):
        merge_metric_specs([{"adr": {"dtype": "float32"}}, {"adr": {"dtype": "float64"}}])


@pytest.mark.parametrize("specs", [
    {"a": {"report_as": {"name": "Info/shared", "divide_by": "count"}},
     "b": {"report_as": {"name": "Info/shared", "divide_by": "count"}}, "count": {}},
    {"a": {"report_as": {"name": "Info/a", "divide_by": "missing"}}},
])
def test_invalid_report_schema_fails_before_reduction(specs):
    from dex_scale.utils.aggregates import merge_metric_specs
    with pytest.raises(ValueError):
        merge_metric_specs([specs])


def test_metric_collective_dtype_is_independent_of_default_dtype(monkeypatch):
    seen = []
    collective = SimpleNamespace(
        is_initialized=lambda: True, get_rank=lambda: 0, get_world_size=lambda: 2,
        ReduceOp=SimpleNamespace(SUM="sum"),
        all_reduce=lambda tensor, op: seen.append(tensor.dtype),
    )
    monkeypatch.setattr(learner_module, "dist", collective)
    learner = _learner()
    learner.distributed = True
    _, specs = _specs()
    original = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float64)
        learner._reduce_episode_metrics(specs, _horizon(0, 0.8, 4, 2, 10), 1, (0, 0))
    finally:
        torch.set_default_dtype(original)
    assert seen == [torch.float32]


def test_derived_metric_cannot_overwrite_generic_metric_from_another_node():
    from dex_scale.utils.aggregates import merge_metric_specs
    derived = {
        "sum": {"report_as": {"name": "Info/score", "divide_by": "count"}},
        "count": {},
    }
    with pytest.raises(ValueError, match="Duplicate metric report name: Info/score"):
        merge_metric_specs([derived, {"score": {}}])


def test_derived_metric_can_reuse_its_suppressed_source_name():
    from dex_scale.utils.aggregates import merge_metric_specs
    specs = {
        "score": {"report_as": {"name": "Info/score", "divide_by": "count"}},
        "count": {},
    }
    assert merge_metric_specs([specs]) == specs


def test_admitted_collector_reconciles_task_sources_with_adopted_schema():
    rollout = DexRLRollout.__new__(DexRLRollout)
    rollout.device = 'cpu'
    rollout.config = {'task_index': 1}
    rollout._task_metric_sources = ('ep_count', 'adr_num_increments')
    specs = episode_info_tensor_specs()
    specs.update(task_info_tensor_specs(specs, 2))
    rollout.init_scalar_aggregates(specs, 2)
    rollout.local_scalar_aggregates['ep_count'].fill_(3)
    copy_task_aggregates(rollout.local_scalar_aggregates, 1, rollout._task_metric_sources)
    assert rollout._task_metric_sources == ('ep_count',)
    assert torch.equal(rollout.local_scalar_aggregates['task_1/ep_count'], torch.full((2,), 3., dtype=torch.float64))
    assert torch.count_nonzero(rollout.local_scalar_aggregates['task_0/ep_count']) == 0


@pytest.mark.parametrize('num_tasks', [0, 2])
@pytest.mark.parametrize('reverse_sources', [False, True])
def test_sparse_info_counts_only_present_steps_and_collectors(num_tasks, reverse_sources):
    from dex_scale.rollouts.episode import counted_info_tensor_specs

    specs = counted_info_tensor_specs({'score': {'shape': (), 'dtype': 'float32', 'is_scalar_aggregate': True},
                                      **episode_info_tensor_specs()})
    sources = tuple(reversed(specs)) if reverse_sources else tuple(specs)
    if num_tasks:
        specs.update(task_info_tensor_specs(specs, num_tasks))
    payloads = []
    for reports in ({0: 8., 2: 4.}, {}):
        rollout = DexRLRollout.__new__(DexRLRollout)
        rollout.device = 'cpu'
        rollout.config = {'task_index': 0, 'envs_per_rollout': 4}
        rollout._reward_statistics_store = None
        rollout._task_metric_sources = sources if num_tasks else ()
        rollout.info_tensor_specs = specs
        rollout.init_scalar_aggregates(specs, 4)
        rollout.storage = SimpleNamespace(
            extra_tensor_names=lambda: [f'info_{key}' for key in specs],
            commit_scalar_aggregates=lambda values: payloads.append({k: v.clone() for k, v in values.items()}))
        for step in range(4):
            infos = {'score': torch.tensor(reports[step])} if step in reports else {}
            rollout.process_info_tensors_for_buffer(infos, step, {})
        rollout.flush_scalar_aggregates_to_buffer()
        # An entirely empty subsequent horizon must not reuse presence bits.
        rollout.flush_scalar_aggregates_to_buffer()
    info = {key: sum(p[key] for p in payloads) for key in payloads[0]}
    learner = _learner()
    result, _ = learner._reduce_episode_metrics(specs, info, 4, (0, 0))
    assert result['Info/score'] == pytest.approx(6.)
    if num_tasks:
        assert result['Info/task_0/score'] == pytest.approx(6.)
        assert 'Info/task_1/score' not in result
