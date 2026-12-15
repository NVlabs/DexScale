"""Job counters share the metric reduction without extra collectives or host reads."""

import os
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from dex_scale.learners.dex_rl import DexRLLearner

pytestmark = pytest.mark.replay_buffer


def _reporting_rank(rank: int, local_sizes: tuple[int, ...], rendezvous: str, backend: str) -> None:
    torch.set_num_threads(1)
    world_size = sum(local_sizes)
    device = torch.device("cuda", rank) if backend == "nccl" else torch.device("cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    dist.init_process_group(
        backend, init_method=rendezvous, rank=rank, world_size=world_size, timeout=timedelta(seconds=30)
    )
    offset = 0
    for index, local_size in enumerate(local_sizes):
        if rank < offset + local_size:
            node = index
            local_rank = rank - offset
            break
        offset += local_size
    # Unequal node totals expose duplicate counting, and the low bits must
    # survive even beyond float64's exact integer range.
    inserted_by_node = [2**53 + 13 * (i + 1) for i in range(len(local_sizes))]
    trained_by_node = [value * (i + 2) for i, value in enumerate(inserted_by_node)]
    real_reduce, real_barrier = dist.all_reduce, dist.barrier
    real_tolist = torch.Tensor.tolist
    try:

        def run_loop(granularity: str, inserted_by_node: list[int], trained_by_node: list[int]) -> None:
            learner = DexRLLearner(
                {
                    "task": "reporting",
                    "policy_device": str(device),
                    "rank": rank,
                    "world_size": world_size,
                    "distributed": world_size > 1,
                }
            )
            learner.local_rank, learner.local_world_size = local_rank, local_size
            learner._iteration_stop = None
            learner.max_iterations = 2
            learner._exp = SimpleNamespace(algorithm="test", num_envs=2)
            learner.env_info = {}
            learner._post_step_memory_logged = True
            learner._setup_loggers = lambda: None
            learner._setup_checkpointing = lambda: None
            learner._reporting_specs = lambda: {"score": {"shape": (), "dtype": "float32", "is_scalar_aggregate": True}}
            learner.on_shutdown = lambda: None
            learner._begin_iteration = lambda: learner.current_iteration < 2
            learner.should_stop = lambda: False
            report = SimpleNamespace(
                horizon=3,
                num_slots=2,
                round_slots=2,
                wait_seconds=0.0,
                contributions=1,
                inserted_transitions=inserted_by_node[node],
                trained_transitions=trained_by_node[node],
                complete_slots=2,
                complete_by_shard=[2] * local_size,
                filling_slots=0,
                slot_times_trained=np.zeros(2),
                slot_versions=np.zeros(2, dtype=np.int64),
                oldest_resident_version=None,
                drawn_versions=None,
                info={"info_score": torch.tensor([rank + 1.0], device=device)},
            )
            released = granularity == "window"
            events: list[str] = []

            def prepare_report() -> None:
                report.inserted_transitions = inserted_by_node[node] + learner.current_iteration
                report.trained_transitions = trained_by_node[node] + learner.current_iteration

            @contextmanager
            def acquire() -> Iterator[SimpleNamespace]:
                nonlocal released
                prepare_report()
                released = False
                try:
                    yield SimpleNamespace(report=report)
                finally:
                    released = True
                    events.append("free")

            def train() -> dict[str, float]:
                prepare_report()
                events.append("train")
                return {}

            learner.storage = SimpleNamespace(detect_and_clear_stale_slots=lambda: None, num_shards=local_size)
            learner.buffer = SimpleNamespace(
                acquire=acquire, ready_to_draw=lambda: True, min_complete_slots=1, draw_report=lambda: report
            )
            learner.algo = SimpleNamespace(
                consumer_granularity=granularity, train_on=lambda batch: train(), update=train,
                action_chunk_size=1,
            )
            learner._publish_policy = lambda: events.append("publish")
            throughputs: list[int] = []
            logged: list[tuple[dict[str, float], int]] = []
            totals: list[tuple[int, int]] = []
            real_metrics = learner._reduce_episode_metrics

            def metrics(
                specs: dict[str, dict[str, str | bool | tuple[int, ...]]],
                info: dict[str, torch.Tensor],
                contributions: int,
                counters: tuple[int, int],
            ) -> tuple[dict[str, float], tuple[int, int]]:
                result, global_counters = real_metrics(specs, info, contributions, counters)
                totals.append(global_counters)
                return result, global_counters

            def throughput(steps: int, now: float, *, iter_start: float) -> tuple[float, float]:
                throughputs.append(steps)
                return float(steps), float(steps)

            def log(values: dict[str, float], *, env_steps: int, ckpt_mgr: None) -> dict[str, float]:
                logged.append((dict(values), env_steps))
                return values

            def reduce(values: torch.Tensor, *, op: dist.ReduceOp) -> None:
                assert granularity == "window" or not released, "metrics must fence training before lease release"
                assert values.device == device
                assert values.dtype == torch.float32
                assert dist.get_backend() == backend
                events.append("reduce")
                real_reduce(values, op=op)

            def barrier() -> None:
                assert released, "the existing iteration fence must follow lease release"
                events.append("barrier")
                real_barrier()

            def tolist(tensor: torch.Tensor) -> list[float]:
                events.append("materialize")
                return real_tolist(tensor)

            learner._reduce_episode_metrics = metrics
            learner._update_throughput, learner._log_metrics = throughput, log
            with (
                patch("dex_scale.learners.dex_rl.nvtx_range", lambda name: nullcontext()),
                patch("dex_scale.learners.dex_rl.time", SimpleNamespace(perf_counter=lambda: 10.0)),
                patch("dex_scale.utils.hang_debug.install"),
                patch.object(dist, "barrier", side_effect=barrier),
                patch.object(dist, "new_group", side_effect=AssertionError("reporting must reuse the training group")),
                patch.object(dist, "all_reduce", side_effect=reduce),
                patch.object(torch.Tensor, "tolist", tolist),
                patch.object(torch.Tensor, "item", side_effect=AssertionError("no extra scalar host read")),
                patch.object(torch.cuda, "synchronize", side_effect=AssertionError("no extra device synchronization")),
            ):
                learner.run()
            expected_events = ["train", "publish"]
            if world_size > 1:
                expected_events.append("reduce")
            expected_events.append("materialize")
            if granularity == "slot":
                expected_events.append("free")
            if world_size > 1:
                expected_events.append("barrier")
            assert events == expected_events * 2
            expected_totals = [
                (sum(inserted_by_node) + i * len(local_sizes), sum(trained_by_node) + i * len(local_sizes))
                for i in range(2)
            ]
            assert totals == expected_totals
            for iteration, ((inserted, trained), (values, env_steps)) in enumerate(zip(totals, logged, strict=True)):
                expected_reads = (iteration + 1) * 6 * world_size if granularity == "slot" else trained
                assert throughputs[iteration] == expected_reads
                assert env_steps == (expected_reads if granularity == "slot" else inserted)
                assert values["Info/score"] == pytest.approx((world_size + 1) / 2)
                assert values["Perf/replay_ratio"] == pytest.approx(trained / inserted)
                assert values["Perf/fresh_transitions_per_s"] == pytest.approx(inserted / 1e-6)
            # Accounting must not mutate the node-local report used by other consumers.
            assert report.inserted_transitions == inserted_by_node[node] + 1
            assert report.trained_transitions == trained_by_node[node] + 1

        for granularity in ("slot", "window"):
            run_loop(granularity, inserted_by_node, trained_by_node)
            # Exercise carries across packed limbs and sums wider than one
            # node's 64-bit counters, including an exact one-step increment.
            run_loop(
                granularity,
                [2**63 - 1 - i for i in range(len(local_sizes))],
                [2**64 - 2 - i for i in range(len(local_sizes))],
            )
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("local_sizes", [(1,), (2,), (1, 1), (2, 2)])
def test_fixed_replay_rates_have_job_scope(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, local_sizes: tuple[int, ...]
) -> None:
    # Gloo is only the CPU test harness; the learner reuses whichever training
    # backend is active. The opt-in test below exercises the same path on NCCL.
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setenv("GLOO_SOCKET_IFNAME", "lo")
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    monkeypatch.setenv("MKL_NUM_THREADS", "1")
    mp.spawn(
        _reporting_rank,
        args=(local_sizes, f"file://{tmp_path / 'reporting'}", "gloo"),
        nprocs=sum(local_sizes),
        join=True,
    )


@pytest.mark.gpu
@pytest.mark.timeout(90)
@pytest.mark.parametrize("local_sizes", [(2,), (1, 1)])
def test_fixed_replay_reporting_reuses_nccl(tmp_path: Path, local_sizes: tuple[int, ...]) -> None:
    if os.environ.get("DEX_SCALE_TEST_NCCL") != "1" or torch.cuda.device_count() < 2:
        pytest.skip("Set DEX_SCALE_TEST_NCCL=1 and provide two GPUs")
    mp.spawn(
        _reporting_rank,
        args=(local_sizes, f"file://{tmp_path / 'nccl_reporting'}", "nccl"),
        nprocs=2,
        join=True,
    )
