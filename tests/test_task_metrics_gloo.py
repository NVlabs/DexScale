"""Real collectives preserve task ratios with unequal rollout contributions."""
from datetime import timedelta
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from tests.test_task_metrics import _horizon, _learner, _specs


def _reduce_rank(rank: int, counts: tuple[int, ...], rendezvous: str) -> None:
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank,
                            world_size=len(counts), timeout=timedelta(seconds=30))
    try:
        learner = _learner()
        learner.distributed = True
        _, specs = _specs()
        if rank % 2:
            specs = dict(reversed(list(specs.items())))
        task = rank % 2
        values = _horizon(task, 0.8 if task == 0 else 0.2, 4 if task == 0 else 80, 1, 10)
        # Different nodes can discover different reporting schemas.
        if rank % 2:
            specs["physx_only"] = {"shape": (), "dtype": "float32", "is_scalar_aggregate": True}
            values["info_physx_only"] = torch.tensor([7.0])
        learner.env_info = {"info_tensor_specs": specs}
        specs = learner._reporting_specs()
        for value in values.values():
            value.mul_(counts[rank])
        # Undeclared rank-local diagnostics must not change collective geometry.
        values[f"info_local_debug_rank_{rank}"] = torch.tensor([123.0])
        result, _ = learner._reduce_episode_metrics(specs, values, counts[rank], (0, 0))
        if sum(counts[1::2]):
            assert result["Info/physx_only"] == pytest.approx(7.0)
        else:
            assert "Info/physx_only" not in result
        for task, success, adr in ((0, 0.8, 4), (1, 0.2, 80)):
            if sum(counts[task::2]) == 0:
                assert f"Info/task_{task}/in_success_region" not in result
                assert f"Info/task_{task}/adr_num_increments" not in result
                continue
            assert result[f"Info/task_{task}/in_success_region"] == pytest.approx(success)
            assert result[f"Info/task_{task}/adr_num_increments"] == pytest.approx(adr)
        expected = sum(count * (0.8 if i % 2 == 0 else 0.2) for i, count in enumerate(counts)) / sum(counts)
        assert result["Info/in_success_region"] == pytest.approx(expected)
        # A zero-contribution rank must still enter the same collective, and an
        # entirely empty reporting round must omit stale metrics.
        for value in values.values():
            value.zero_()
        empty, _ = learner._reduce_episode_metrics(specs, values, 0, (0, 0))
        assert empty == {}
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("counts", [(1, 3), (2, 0, 5), (0, 1, 5, 2), (3, 1, 0, 4, 2, 0)])
def test_real_gloo_task_reduction(tmp_path: Path, counts: tuple[int, ...]) -> None:
    mp.spawn(_reduce_rank, args=(counts, f"file://{tmp_path / 'rendezvous'}"),
             nprocs=len(counts), join=True)


def _conflicting_schema_rank(rank: int, rendezvous: str) -> None:
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank,
                            world_size=2, timeout=timedelta(seconds=30))
    try:
        learner = _learner()
        learner.distributed = True
        learner.env_info = {"info_tensor_specs": {
            "score": {"shape": (), "dtype": "float32" if rank == 0 else "float64"},
        }}
        with pytest.raises(ValueError, match="Conflicting distributed metric declaration: score"):
            learner._reporting_specs()
        # Both ranks must reject the schema, rather than one entering training
        # while its peer exits. Reaching this collective proves agreement.
        dist.barrier()
    finally:
        dist.destroy_process_group()


def test_conflicting_schema_is_rejected_on_every_rank(tmp_path: Path) -> None:
    mp.spawn(_conflicting_schema_rank, args=(f"file://{tmp_path / 'conflict'}",),
             nprocs=2, join=True)


def _sparse_rank(rank: int, world_size: int, rendezvous: str) -> None:
    from dex_scale.rollouts.episode import counted_info_tensor_specs, task_info_tensor_specs

    torch.set_num_threads(1)
    dist.init_process_group('gloo', init_method=rendezvous, rank=rank,
                            world_size=world_size, timeout=timedelta(seconds=30))
    try:
        learner = _learner()
        learner.distributed = True
        specs = counted_info_tensor_specs({
            'score': {'shape': (), 'dtype': 'float32', 'is_scalar_aggregate': True},
        })
        specs.update(task_info_tensor_specs(specs, 2))
        if rank % 2:
            specs = dict(reversed(list(specs.items())))
        learner.env_info = {'info_tensor_specs': specs}
        specs = learner._reporting_specs()
        values = {f'info_{key}': torch.zeros(4) for key in specs}
        # Only one collector reports this field. A reported zero is still a
        # contribution; absent fields on every other rank are not zero samples.
        if rank == world_size - 1:
            for prefix in ('', 'task_1/'):
                values[f'info_{prefix}score'][0] = 12
                values[f'info_{prefix}score/contributed_rows'][:2] = 1
        result, _ = learner._reduce_episode_metrics(specs, values, rank + 1, (0, 0))
        assert result['Info/score'] == pytest.approx(6)
        assert result['Info/task_1/score'] == pytest.approx(6)
        assert 'Info/task_0/score' not in result
        for value in values.values():
            value.zero_()
        empty, _ = learner._reduce_episode_metrics(specs, values, 1, (0, 0))
        assert empty == {}
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize('world_size', [2, 3])
def test_sparse_fields_real_gloo(tmp_path: Path, world_size: int) -> None:
    mp.spawn(_sparse_rank, args=(world_size, f'file://{tmp_path / "sparse"}'),
             nprocs=world_size, join=True)
