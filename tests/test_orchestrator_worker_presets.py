# Copyright (c) 2025, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# This work is made available under the NVIDIA License. See the LICENSE file in the
# repository root for its terms.

"""Per-slot presets fail loud against the workers a run actually uses, and survive restarts.

A slot-map entry that matches no discovered worker, or a registry-discovered worker under a
slot map, stops the run right after discovery (learner included) instead of silently doing
nothing; a rollout restart only moves to an idle worker that runs the same backend.
"""

from __future__ import annotations

from unittest.mock import patch

import pytest

from dex_scale.orchestration.multi_task_orchestrator import MultiTaskOrchestrator
from dex_scale.orchestration.rollout_manager import RolloutManager
from dex_scale.orchestration.single_task_orchestrator import SingleTaskOrchestrator
from dex_scale.orchestration.types import LearnerInfo, RolloutAssignment


def _worker(pid: int, gpu: str, worker_index: int | None, **metadata: str | bool | None) -> dict:
    """An idle worker as discovery reports it; ``worker_index`` None mimics the filesystem registry."""
    worker = {"pid": pid, "port": None, "gpu_pool": gpu, "status": "idle", "script_dir": "/nonexistent"}
    if worker_index is not None:
        worker["worker_index"] = worker_index
    worker.update(metadata)
    return worker


def _manager(physics: list[str] | None = None, camera_renderer: list[str] | None = None) -> RolloutManager:
    return RolloutManager(
        tasks=["Test-Task"],
        envs_per_rollout=8,
        buffer_name="buf",
        enable_http=False,
        physics=physics,
        camera_renderer=camera_renderer,
    )


# ---- playback_presets --------------------------------------------------------------------------


def _assigned(manager: RolloutManager, workers: list[dict], tasks: list[str] | None = None) -> RolloutManager:
    for index, worker in enumerate(workers):
        task = (tasks or manager.tasks)[index % len(tasks or manager.tasks)]
        manager.rollout_assignments[worker["pid"]] = RolloutAssignment(
            worker_id=worker["pid"], assigned_gpu=f"cuda:{worker['gpu_pool']}", dex_worker=worker,
            rollout_idx=index, task=task)
    return manager


@pytest.mark.parametrize("physics,task_args,per_task_args,expected", [
    (["isaacsim_physx"], [], {}, {"physics": "isaacsim_physx"}),
    (None, [], {}, {}),
    (None, ["physics=newton"], {}, {"physics": "newton"}),
    (["0:0:isaacsim_physx", "0:1:newton"], [], {}, {"physics": None}),
    (["0:0:isaacsim_physx"], [], {}, {"physics": None}),
    (["0:0:isaacsim_physx"], ["physics=isaacsim_physx"], {}, {"physics": "isaacsim_physx"}),
    (None, ["physics=isaacsim_physx"], {"B": ["physics=newton"]}, {"physics": None}),
    (["isaacsim_physx"], [], {"B": ["physics=newton"]}, {"physics": "isaacsim_physx"}),
])
def test_playback_presets_follow_the_submitted_collectors(physics, task_args, per_task_args, expected):
    manager = _manager(physics=physics)
    manager.task_args, manager.per_task_args = task_args, per_task_args
    _assigned(manager, [_worker(1, "0", 0), _worker(2, "0", 1)], tasks=["A", "B"])
    assert manager.playback_presets() == expected


def test_playback_presets_record_a_shared_camera_renderer():
    manager = _assigned(_manager(camera_renderer=["rtx"]), [_worker(1, "0", 0, kit_cameras_enabled=True)])
    assert manager.playback_presets() == {"renderer": "rtx"}


# ---- check_worker_presets -----------------------------------------------------------------------


def test_slot_map_entry_must_match_a_worker_of_the_run():
    manager = _manager(physics=["0:0:newton_mjwarp", "0:3:physx"])
    with pytest.raises(ValueError, match=r"NodeConfig.physics / --physics names worker slot\(s\) \['0:3'\]") as excinfo:
        manager.check_worker_presets([_worker(1, "0", 0), _worker(2, "0", 1)])
    assert "['0:0', '0:1']" in str(excinfo.value)


def test_camera_renderer_slot_map_is_checked_too():
    with pytest.raises(ValueError, match="NodeConfig.camera_renderer / --enable_cameras"):
        _manager(camera_renderer=["1:0:isaacsim_rtx"]).check_worker_presets([_worker(1, "0", 0)])


def test_matching_slot_maps_and_bare_names_pass():
    _manager(physics=["0:1:newton_mjwarp"], camera_renderer=["0:0:isaacsim_rtx"]).check_worker_presets(
        [_worker(1, "0", 0), _worker(2, "0", 1)]
    )
    # A bare name needs no slot, so registry-discovered workers are fine.
    _manager(physics=["newton_mjwarp"]).check_worker_presets([_worker(1, "0", None)])
    _manager().check_worker_presets([_worker(1, "0", None)])


def test_rtx_selection_requires_camera_capable_worker():
    worker = _worker(1, "0", 0, kit_cameras_enabled=False)
    with pytest.raises(ValueError, match="Restart.*--enable_cameras"):
        _manager(camera_renderer=["rtx"]).check_worker_presets([worker])


def test_newton_renderer_does_not_require_kit_cameras():
    worker = _worker(1, "0", 0, kit_cameras_enabled=False)
    _manager(camera_renderer=["newton_renderer"]).check_worker_presets([worker])


def test_rtx_selection_accepts_camera_capable_worker():
    worker = _worker(1, "0", 0, kit_cameras_enabled=True)
    _manager(camera_renderer=["isaacsim_rtx"]).check_worker_presets([worker])


def test_registry_discovered_worker_under_a_slot_map_names_the_fix():
    with pytest.raises(RuntimeError, match="worker_index.*--disable_http.*--dex_server_port"):
        _manager(physics=["0:0:newton_mjwarp"]).check_worker_presets([_worker(1, "0", None)])


# ---- orchestrator start -------------------------------------------------------------------------


@pytest.mark.parametrize(
    "orchestrator_cls, task_kwargs",
    [
        (SingleTaskOrchestrator, {"task": "TestTask"}),
        (MultiTaskOrchestrator, {"rollout_tasks": ["TestTask", "OtherTask"]}),
    ],
    ids=["single_task", "multi_task"],
)
@pytest.mark.parametrize(
    "discovered, expected",
    [
        ([_worker(1001, "0", None)], "without --disable_http"),  # registry discovery: no pool slot
        ([_worker(1001, "0", 1)], "names worker slot(s) ['0:0']"),  # slot map fits no worker of the run
    ],
)
def test_start_stops_the_run_before_any_rollout_when_presets_do_not_fit(
    orchestrator_cls, task_kwargs, discovered, expected, tmp_path, capsys
):
    """Both orchestrators share ``start()``; the multi-task one forwards the presets through its own constructor."""
    with (
        patch("dex_scale.orchestration.base_orchestrator.LearnerManager") as learner_cls,
        patch("dex_scale.orchestration.base_orchestrator.WorkerDiscovery") as worker_cls,
    ):
        learner = learner_cls.return_value
        learner.start.return_value = True
        learner.buffer_name = "buf"
        learner.get_info.return_value = LearnerInfo()
        worker_cls.return_value.discover_workers.return_value = discovered
        orchestrator = orchestrator_cls(
            **task_kwargs,
            total_envs=8,
            envs_per_rollout=8,
            learner_gpus=["cuda:1"],
            rollout_gpus=["cuda:0"],
            enable_http=True,
            logdir=str(tmp_path),
            physics=["0:0:newton_mjwarp"],
        )
        assert orchestrator.start() is False

    assert orchestrator.rollout_manager.rollout_assignments == {}
    learner.stop.assert_called_once()
    learner.wait_for_ready.assert_not_called()
    out = capsys.readouterr().out
    assert expected in out
    assert "Step 3" not in out



def test_start_records_playback_presets_before_any_collector_is_submitted(tmp_path):
    """The learner reads the record once a submitted collector publishes env info."""
    events: list[str] = []
    with (
        patch("dex_scale.orchestration.base_orchestrator.LearnerManager") as learner_cls,
        patch("dex_scale.orchestration.base_orchestrator.WorkerDiscovery") as worker_cls,
        patch("dex_scale.cluster.launch_provenance.record_playback_presets",
              side_effect=lambda logdir, run, presets: events.append(f"record {presets}")),
        patch.object(RolloutManager, "submit_rollout_assignment",
                     side_effect=lambda *args, **kwargs: events.append("submit")),
    ):
        learner = learner_cls.return_value
        learner.start.return_value = True
        learner.buffer_name = "buf"
        learner.get_info.return_value = LearnerInfo()
        worker_cls.return_value.discover_workers.return_value = [_worker(1, "0", 0)]
        orchestrator = SingleTaskOrchestrator(
            task="Test-Task", total_envs=8, envs_per_rollout=8, learner_gpus=["cuda:1"],
            rollout_gpus=["cuda:0"], enable_http=True, logdir=str(tmp_path), physics=["isaacsim_physx"],
        )
        orchestrator.shutdown = lambda *args, **kwargs: None
        orchestrator._write_state_file = lambda *args, **kwargs: None
        orchestrator.start()

    assert events[:2] == ["record {'physics': 'isaacsim_physx'}", "submit"]

# ---- restart keeps the backend ------------------------------------------------------------------


def _failed_request(worker: dict) -> RolloutAssignment:
    request = RolloutAssignment(worker_id=worker["pid"], assigned_gpu=f"cuda:{worker['gpu_pool']}", dex_worker=worker)
    request.mark_failed()
    return request


def _restart(
    manager: RolloutManager, request: RolloutAssignment, candidates: list[dict], monkeypatch
) -> tuple[bool, list[list[str]]]:
    submitted: list[list[str]] = []
    monkeypatch.setattr(
        manager, "_submit_via_filesystem", lambda request, template, name, args: submitted.append(list(args)) or True
    )
    restarted = manager.restart_rollout_assignment(request, "/nonexistent/rollout.py", available_workers=candidates)
    return restarted, submitted


def test_restart_moves_only_to_a_worker_with_the_same_presets(monkeypatch):
    manager = _manager(physics=["0:0:newton_mjwarp", "0:1:physx", "0:2:newton_mjwarp"])
    request = _failed_request(_worker(1, "0", 0))
    restarted, submitted = _restart(manager, request, [_worker(2, "0", 1), _worker(3, "0", 2)], monkeypatch)
    assert restarted and request.dex_worker["pid"] == 3
    assert submitted[0][submitted[0].index("--physics") + 1] == "newton_mjwarp"


def test_restart_is_refused_when_every_idle_worker_runs_another_backend(monkeypatch, capsys):
    manager = _manager(physics=["0:0:newton_mjwarp", "0:1:physx"], camera_renderer=["0:0:isaacsim_rtx"])
    failed = _worker(1, "0", 0)
    request = _failed_request(failed)
    restarted, submitted = _restart(manager, request, [_worker(2, "0", 1)], monkeypatch)
    assert (restarted, submitted, request.dex_worker) == (False, [], failed)
    out = capsys.readouterr().out
    assert "Not restarting request 1" in out and "('newton_mjwarp', 'isaacsim_rtx')" in out


def test_restart_ignores_legacy_pool_preset_metadata(monkeypatch):
    """Only the experiment selects physics, even with stale discovery metadata."""
    request = _failed_request(_worker(1, "0", 0, physics="newton_mjwarp"))
    candidates = [_worker(2, "0", 1, physics=None), _worker(3, "0", 2, physics="newton_mjwarp")]
    restarted, _ = _restart(_manager(), request, candidates, monkeypatch)
    assert restarted and request.dex_worker["pid"] == 2


def test_restart_without_presets_takes_the_first_idle_worker(monkeypatch):
    request = _failed_request(_worker(1, "0", None))
    restarted, _ = _restart(_manager(), request, [_worker(2, "0", None), _worker(3, "0", None)], monkeypatch)
    assert restarted and request.dex_worker["pid"] == 2


def test_global_experiment_selection_survives_restart_with_legacy_pool_metadata(monkeypatch):
    manager = _manager(physics=["physx"], camera_renderer=["rtx"])
    request = _failed_request(_worker(1, "0", 0, kit_cameras_enabled=True))
    candidates = [_worker(2, "0", 1, physics="newton_mjwarp", camera_renderer="newton_renderer",
                          kit_cameras_enabled=True)]
    restarted, submitted = _restart(manager, request, candidates, monkeypatch)
    assert restarted and request.dex_worker["pid"] == 2
    assert manager.presets_for(candidates[0]) == ("physx", "rtx")
    assert submitted[0][submitted[0].index("--physics") + 1] == "physx"
    assert submitted[0][submitted[0].index("--enable_cameras") + 1] == "rtx"


def test_restart_skips_workers_without_required_camera_support(monkeypatch):
    manager = _manager(camera_renderer=["rtx"])
    request = _failed_request(_worker(1, "0", 0, kit_cameras_enabled=True))
    candidates = [_worker(2, "0", 1, kit_cameras_enabled=False),
                  _worker(3, "0", 2, kit_cameras_enabled=True)]
    restarted, submitted = _restart(manager, request, candidates, monkeypatch)
    assert restarted and request.dex_worker["pid"] == 3
    assert submitted[0][submitted[0].index("--enable_cameras") + 1] == "rtx"


def test_named_slots_are_ordered_first_so_they_land_in_a_smaller_run():
    """Three idle slots, a run of two, the map names the last one discovered."""
    from dex_scale.orchestration.rollout_manager import RolloutManager

    manager = RolloutManager.__new__(RolloutManager)
    manager.physics_default, manager.physics_by_slot = None, {"0:2": "newton_mjwarp"}
    manager.camera_renderer_default, manager.camera_renderer_by_slot = None, {}
    workers = [{"gpu_pool": "0", "worker_index": i} for i in range(3)]
    ordered = manager.order_workers_for_presets(workers)
    assert [w["worker_index"] for w in ordered] == [2, 0, 1]
    manager.check_worker_presets(ordered[:2])  # the named slot is in the run
    manager.physics_by_slot = {}
    assert manager.order_workers_for_presets(workers) == workers  # no map: discovery order
