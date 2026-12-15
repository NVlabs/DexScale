"""Task order follows requested GPU pools; a worker always uses its own device."""

from unittest.mock import patch

import pytest

from dex_scale.orchestration.multi_task_orchestrator import MultiTaskOrchestrator
from dex_scale.orchestration.worker_discovery import WorkerDiscovery


def _worker(pid, gpu, index=0):
    return {
        "pid": pid,
        "port": 9000 + pid,
        "gpu_pool": str(gpu),
        "worker_index": index,
        "status": "idle",
        "script_dir": "/nonexistent",
    }


@pytest.mark.parametrize("enable_http", [False, True])
@pytest.mark.parametrize(
    "gpus, workers, expected",
    [
        (["cuda:0", "cuda:1"], [_worker(2, 1), _worker(1, 0)], [1, 2]),
        (["cuda:1", "cuda:0"], [_worker(1, 0), _worker(2, 1)], [2, 1]),
        (
            ["cuda:0", "cuda:1"],
            [_worker(2, 1), _worker(4, 1, 1), _worker(1, 0), _worker(3, 0, 1)],
            [1, 2, 3, 4],
        ),
        (
            ["cuda:0", "cuda:1"],
            [_worker(2, 1), _worker(3, 1, 1), _worker(1, 0)],
            [1, 2, 3],
        ),
    ],
    ids=["reversed-discovery", "requested-reverse", "balanced-pool", "uneven-pool"],
)
def test_discovery_interleaves_requested_gpu_order(enable_http, gpus, workers, expected):
    manager = WorkerDiscovery(gpus, len(workers), enable_http=enable_http)
    with patch("dex_scale.orchestration.worker_discovery.DexScaleServer.discover_sim_workers", return_value=workers):
        discovered = manager.discover_workers()
    assert [worker["pid"] for worker in discovered] == expected


@pytest.mark.parametrize(
    "workers, physics, count, expected",
    [
        (
            [_worker(2, 1), _worker(1, 0)],
            None,
            2,
            [("NewtonTask", "cuda:0", 1), ("PhysXTask", "cuda:1", 2)],
        ),
        (
            [_worker(2, 1), _worker(1, 0)],
            ["0:0:newton_mjwarp", "1:0:physx"],
            2,
            [("NewtonTask", "cuda:0", 1), ("PhysXTask", "cuda:1", 2)],
        ),
        (
            [_worker(1, 0), _worker(2, 1)],
            ["1:0:physx"],
            1,
            [("NewtonTask", "cuda:1", 2)],
        ),
    ],
    ids=["task-defaults", "task-device-pairing", "explicit-slot-priority"],
)
def test_start_uses_selected_workers_physical_devices(workers, physics, count, expected, tmp_path):
    with (
        patch("dex_scale.orchestration.base_orchestrator.LearnerManager") as learner_cls,
        patch("dex_scale.orchestration.base_orchestrator.LearnerControl"),
        patch("dex_scale.orchestration.base_orchestrator.threading.Thread"),
        patch("dex_scale.orchestration.base_orchestrator.atexit.register"),
        patch("dex_scale.orchestration.base_orchestrator.signal.signal"),
        patch("dex_scale.orchestration.worker_discovery.DexScaleServer.discover_sim_workers", return_value=workers),
        patch("dex_scale.orchestration.rollout_manager.RolloutManager.submit_rollout_assignment"),
        patch("dex_scale.orchestration.rollout_manager.RolloutManager.declare_collector_tasks"),
        patch.object(MultiTaskOrchestrator, "_write_state_file"),
    ):
        learner_cls.return_value.buffer_name = "test_buffer"
        orchestrator = MultiTaskOrchestrator(
            rollout_tasks=["NewtonTask", "PhysXTask"],
            total_envs=count * 64,
            envs_per_rollout=64,
            learner_gpus=["cuda:2"],
            rollout_gpus=["cuda:0", "cuda:1"],
            physics=physics,
            enable_http=True,
            logdir=str(tmp_path),
        )
        assert orchestrator.start()

    requests = list(orchestrator.rollout_manager.rollout_assignments.values())
    assert [(request.task, request.assigned_gpu, request.worker_id) for request in requests] == expected
    assert all(request.assigned_gpu == f"cuda:{request.dex_worker['gpu_pool']}" for request in requests)
