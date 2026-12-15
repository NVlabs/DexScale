# Copyright (c) 2025, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# This work is made available under the NVIDIA License. See the LICENSE file in the
# repository root for its terms.

"""``NodeConfig.camera_renderer`` reaches each rollout's ``create_isaac_env`` per worker.

The orchestrator resolves the experiment's request per pool worker slot and passes
``--enable_cameras`` to the rollout script; an omitted selection keeps the task's
renderer, independently of physics and the worker's startup camera capability.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from dex_scale.rollouts import dex_rl as rollout_module
from dex_scale.rollouts.dex_rl import DexRLRollout
from dex_scale.orchestration.rollout_manager import RolloutManager, parse_camera_renderer_spec
from dex_scale.orchestration.types import RolloutAssignment

# ---- orchestrator side --------------------------------------------------------


def test_parse_camera_renderer_spec_forms():
    assert parse_camera_renderer_spec(None) == (None, {})
    assert parse_camera_renderer_spec(["isaacsim_rtx"]) == ("isaacsim_rtx", {})
    assert parse_camera_renderer_spec(["0:0:isaacsim_rtx", "1:0:rtx"]) == (None, {"0:0": "isaacsim_rtx", "1:0": "rtx"})


@pytest.mark.parametrize("tokens", [["isaacsim_rtx", "rtx"], ["isaacsim_rtx", "0:0:rtx"]])
def test_parse_camera_renderer_spec_rejects_ambiguous_token_mixes(tokens):
    with pytest.raises(ValueError, match="--enable_cameras"):
        parse_camera_renderer_spec(tokens)


def _worker(pid: int, gpu: str, worker_index: int | None) -> dict:
    worker = {"pid": pid, "port": None, "gpu_pool": gpu, "script_dir": "/nonexistent"}
    if worker_index is not None:
        worker["worker_index"] = worker_index
    return worker


def _submitted_args(manager: RolloutManager, worker: dict, monkeypatch) -> list[str]:
    captured: list[list[str]] = []
    monkeypatch.setattr(
        manager, "_submit_via_filesystem", lambda request, template, name, args: captured.append(list(args)) or True
    )
    request = RolloutAssignment(worker_id=worker["pid"], assigned_gpu=f"cuda:{worker['gpu_pool']}", dex_worker=worker)
    assert manager.submit_rollout_assignment(request, "/nonexistent/dex_scale.runners.rollout")
    return captured[0]


def _manager(camera_renderer: list[str] | None, physics: list[str] | None = None) -> RolloutManager:
    return RolloutManager(
        tasks=["Test-Task"],
        envs_per_rollout=8,
        buffer_name="buf",
        enable_http=False,
        physics=physics,
        camera_renderer=camera_renderer,
    )


def test_unset_camera_renderer_passes_no_flag(monkeypatch):
    assert "--enable_cameras" not in _submitted_args(_manager(None), _worker(1, "0", 0), monkeypatch)


def test_single_name_reaches_every_worker(monkeypatch):
    manager = _manager(["isaacsim_rtx"])
    for worker in (_worker(1, "0", 0), _worker(2, "1", None)):
        args = _submitted_args(manager, worker, monkeypatch)
        assert args[args.index("--enable_cameras") + 1] == "isaacsim_rtx"


def test_per_slot_map_resolves_by_gpu_pool_and_worker_index(monkeypatch):
    manager = _manager(["0:1:isaacsim_rtx"])
    pinned = _submitted_args(manager, _worker(1, "0", 1), monkeypatch)
    assert pinned[pinned.index("--enable_cameras") + 1] == "isaacsim_rtx"
    assert "--enable_cameras" not in _submitted_args(
        manager, _worker(2, "0", 0), monkeypatch
    )  # unlisted: task default


def test_per_slot_map_needs_the_pool_slot():
    """A registry-discovered worker has no worker_index: refuse rather than guess a slot."""
    with pytest.raises(RuntimeError, match="worker_index"):
        _manager(["0:0:isaacsim_rtx"]).camera_renderer_for(_worker(1, "0", None))


def test_camera_renderer_and_physics_are_selected_independently(monkeypatch):
    manager = _manager(["0:0:isaacsim_rtx"], physics=["newton_mjwarp"])
    both = _submitted_args(manager, _worker(1, "0", 0), monkeypatch)
    assert both[both.index("--enable_cameras") + 1] == "isaacsim_rtx"
    assert both[both.index("--physics") + 1] == "newton_mjwarp"
    physics_only = _submitted_args(manager, _worker(2, "0", 1), monkeypatch)
    assert "--enable_cameras" not in physics_only
    assert physics_only[physics_only.index("--physics") + 1] == "newton_mjwarp"


# ---- rollout side -------------------------------------------------------------


class _Probe(DexRLRollout):
    """Only the state ``create_environment`` reads."""

    def __init__(self, config: dict) -> None:
        self.config = {"envs_per_rollout": 8, **config}
        self.task = "Test-Task"
        self.device = "cpu"
        self.worker_id = 7
        self.preserve_simulation = False


@pytest.fixture
def created(monkeypatch):
    """Stub everything ``create_environment`` touches except the preset decisions."""
    import dex_rl.utils.dex_rl_cfg as dex_rl_cfg
    import dex_rl.utils.launch as launch
    import dex_rl.utils.seed as seed

    monkeypatch.setattr(launch, "register_task", lambda task: None)
    monkeypatch.setattr(dex_rl_cfg, "resolve_dex_rl_entry_point", lambda *a: "/nonexistent/cfg.yaml")
    monkeypatch.setattr(
        dex_rl_cfg,
        "load_dex_rl_cfg",
        lambda **kw: {"obs_groups": None, "env": None, "algo_cfg": {}, "clip_actions": None},
    )
    monkeypatch.setattr(seed, "set_seed", lambda s, rank_offset=0: s)
    calls: list[dict] = []
    monkeypatch.setattr(rollout_module, "create_isaac_env", lambda **kw: calls.append(kw) or SimpleNamespace())
    return calls


def _selector(created: list[dict], selector: str) -> str | None:
    tokens = [t for t in created[-1]["task_overrides"] if t.startswith(f"{selector}=")]
    assert len(tokens) <= 1
    return tokens[0].partition("=")[2] if tokens else None


def _create(config: dict, created: list[dict]) -> str | None:
    """The renderer name the rollout forwarded as Isaac Lab's ``renderer=`` selector, or None."""
    _Probe({"config": "x", "seed": 1, **config}).create_environment()
    return _selector(created, "renderer")


def test_experiment_request_reaches_create_isaac_env(created, monkeypatch):
    monkeypatch.delenv("DEX_CAMERA_RENDERER", raising=False)
    assert _create({"camera_renderer": "isaacsim_rtx"}, created) == "isaacsim_rtx"


def test_legacy_worker_environment_does_not_override_task_default(created, monkeypatch):
    monkeypatch.setenv("DEX_CAMERA_RENDERER", "newton_renderer")
    assert _create({"camera_renderer": None}, created) is None


def test_experiment_request_ignores_legacy_worker_environment(created, monkeypatch):
    monkeypatch.setenv("DEX_CAMERA_RENDERER", "newton_renderer")
    assert _create({"camera_renderer": "rtx"}, created) == "rtx"


def test_neither_set_keeps_dex_rl_on_the_tasks_default(created, monkeypatch):
    monkeypatch.delenv("DEX_CAMERA_RENDERER", raising=False)
    assert _create({"camera_renderer": None}, created) is None


def test_camera_renderer_leaves_the_physics_decision_alone(created, monkeypatch):
    monkeypatch.setenv("DEX_PHYSICS", "newton_mjwarp")
    monkeypatch.delenv("DEX_CAMERA_RENDERER", raising=False)
    assert _create({"camera_renderer": "isaacsim_rtx", "physics": "newton_mjwarp"}, created) == "isaacsim_rtx"
    assert created[-1]["task_overrides"] == ["physics=newton_mjwarp", "renderer=isaacsim_rtx"]



def test_the_rollout_passes_no_kit_capability_to_dex_rl(created, monkeypatch):
    """Whether the worker started Kit cameras is Isaac Lab's to discover: its ``Camera`` raises
    in a process without camera support, and the rollout fails with that error while the
    worker stays alive. Nothing about the capability crosses into dex-rl."""
    monkeypatch.delenv("DEX_CAMERA_RENDERER", raising=False)
    _create({"camera_renderer": "isaacsim_rtx"}, created)
    assert "kit_cameras_enabled" not in created[-1]
