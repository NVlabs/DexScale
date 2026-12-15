# Copyright (c) 2025, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# This work is made available under the NVIDIA License. See the LICENSE file in the
# repository root for its terms.

"""``NodeConfig.physics`` reaches each rollout's ``create_isaac_env`` per worker.

The orchestrator resolves the experiment's request per pool worker slot and
passes ``--physics`` to the rollout script. An omitted selection keeps the task's
own physics configuration, independently of the worker's process environment.
"""

from __future__ import annotations

import inspect
from types import SimpleNamespace

import dex_rl.utils.env
import pytest

from dex_scale.rollouts import dex_rl as rollout_module
from dex_scale.rollouts.dex_rl import DexRLRollout
from dex_scale.orchestration.rollout_manager import RolloutManager, parse_physics_spec
from dex_scale.orchestration.types import RolloutAssignment

# ---- orchestrator side --------------------------------------------------------


def test_parse_physics_spec_forms():
    assert parse_physics_spec(None) == (None, {})
    assert parse_physics_spec(["newton_mjwarp"]) == ("newton_mjwarp", {})
    assert parse_physics_spec(["0:0:newton_mjwarp", "1:0:physx"]) == (None, {"0:0": "newton_mjwarp", "1:0": "physx"})


@pytest.mark.parametrize("tokens", [["newton_mjwarp", "physx"], ["newton_mjwarp", "0:0:physx"]])
def test_parse_physics_spec_rejects_ambiguous_token_mixes(tokens):
    with pytest.raises(ValueError, match="--physics"):
        parse_physics_spec(tokens)


@pytest.mark.parametrize("tokens", [[""], ["  "], ["0:0: "]])
def test_parse_physics_spec_rejects_blank_names(tokens):
    with pytest.raises(ValueError, match="preset name|per-worker spec"):
        parse_physics_spec(tokens)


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


def _manager(physics: list[str] | None) -> RolloutManager:
    return RolloutManager(
        tasks=["Test-Task"], envs_per_rollout=8, buffer_name="buf", enable_http=False, physics=physics
    )


def test_unset_physics_passes_no_flag(monkeypatch):
    assert "--physics" not in _submitted_args(_manager(None), _worker(1, "0", 0), monkeypatch)


def test_single_name_reaches_every_worker(monkeypatch):
    manager = _manager(["newton_mjwarp"])
    for worker in (_worker(1, "0", 0), _worker(2, "1", None)):
        args = _submitted_args(manager, worker, monkeypatch)
        assert args[args.index("--physics") + 1] == "newton_mjwarp"


def test_per_slot_map_resolves_by_gpu_pool_and_worker_index(monkeypatch):
    manager = _manager(["0:1:newton_mjwarp"])
    pinned = _submitted_args(manager, _worker(1, "0", 1), monkeypatch)
    assert pinned[pinned.index("--physics") + 1] == "newton_mjwarp"
    assert "--physics" not in _submitted_args(manager, _worker(2, "0", 0), monkeypatch)  # unlisted slot: task default


def test_per_slot_map_needs_the_pool_slot():
    """A registry-discovered worker has no worker_index: refuse rather than guess a slot."""
    with pytest.raises(RuntimeError, match="worker_index"):
        _manager(["0:0:newton_mjwarp"]).physics_for(_worker(1, "0", None))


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
    """Stub everything ``create_environment`` touches except the physics decision."""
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


def test_the_yamls_routed_task_tokens_are_forwarded_and_the_selection_wins(created, monkeypatch):
    """``load_dex_rl_cfg(extra_args=)`` routes an experiment's bare task tokens into the YAML
    dict (``task_overrides``); the rollout forwards those too, its resolved selection winning."""
    import dex_rl.utils.dex_rl_cfg as dex_rl_cfg

    monkeypatch.setattr(dex_rl_cfg, "load_dex_rl_cfg", lambda **kw: {
        "obs_groups": None, "env": None, "algo_cfg": {}, "clip_actions": None,
        "task_overrides": ["physics=physx", "renderer=newton_renderer"]})
    monkeypatch.delenv("DEX_PHYSICS", raising=False)
    monkeypatch.delenv("DEX_CAMERA_RENDERER", raising=False)
    _Probe({"config": "x", "seed": 1, "physics": "newton_mjwarp"}).create_environment()
    assert created[-1]["task_overrides"] == ["physics=newton_mjwarp", "renderer=newton_renderer"]


def _create(config: dict, created: list[dict]) -> str | None:
    """The physics name the rollout forwarded as Isaac Lab's ``physics=`` selector, or None."""
    _Probe({"config": "x", "seed": 1, **config}).create_environment()
    tokens = [t for t in created[-1]["task_overrides"] if t.startswith("physics=")]
    assert len(tokens) <= 1
    return tokens[0].partition("=")[2] if tokens else None


def test_experiment_request_reaches_create_isaac_env(created, monkeypatch):
    monkeypatch.delenv("DEX_PHYSICS", raising=False)
    assert _create({"physics": "newton_mjwarp"}, created) == "newton_mjwarp"


def test_legacy_worker_environment_does_not_override_task_default(created, monkeypatch, capsys):
    monkeypatch.setenv("DEX_PHYSICS", "newton_kamino")
    assert _create({"physics": None}, created) is None
    assert "[Rollout 7] physics preset: task default" in capsys.readouterr().out


def test_experiment_request_ignores_legacy_worker_environment(created, monkeypatch, capsys):
    monkeypatch.setenv("DEX_PHYSICS", "newton_kamino")
    assert _create({"physics": "physx"}, created) == "physx"
    assert "[Rollout 7] physics preset: physx" in capsys.readouterr().out


def test_neither_set_forwards_no_selector(created, monkeypatch, capsys):
    monkeypatch.delenv("DEX_PHYSICS", raising=False)
    assert _create({"physics": None}, created) is None
    assert "[Rollout 7] physics preset: task default" in capsys.readouterr().out


def test_a_name_dex_scale_has_never_heard_of_is_forwarded_unjudged(created, monkeypatch):
    """Preset names are the task cfg's; Isaac Lab lists them on an unknown one at env creation."""
    monkeypatch.delenv("DEX_PHYSICS", raising=False)
    assert _create({"physics": "custom_solver"}, created) == "custom_solver"


# ---- dex-rl companion contract ------------------------------------------------


def test_create_isaac_env_takes_task_overrides_and_no_preset_keywords():
    """The rollout tests above stub ``create_isaac_env``, so a dex-rl pin or branch with a
    different surface must fail in the CPU pre-gate rather than at env creation."""
    parameters = set(inspect.signature(dex_rl.utils.env.create_isaac_env).parameters)
    assert {"task_overrides", "env_overrides", "env_yaml_block"} <= parameters
    assert not {"physics", "camera_renderer", "kit_cameras_enabled"} & parameters
