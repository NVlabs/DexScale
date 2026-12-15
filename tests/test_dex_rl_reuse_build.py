"""Dex-rl fingerprints native environment inputs before rebuilding fresh owners."""

from __future__ import annotations

import copy
import sys
import types
from pathlib import Path
from unittest.mock import create_autospec

import pytest
import yaml
from dex_rl.config_data import config_root

from dex_scale.rollouts.dex_rl import DexRLRollout
from dex_scale.utils.env_reuse import EnvReuseRefused, assert_env_reusable

pytestmark = pytest.mark.replay_buffer


@pytest.fixture
def rollout_builder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from dex_rl.utils import dex_rl_cfg, launch

    path = tmp_path / "experiment.yaml"
    monkeypatch.setattr(launch, "register_task", lambda task: None)
    monkeypatch.setattr(dex_rl_cfg, "resolve_dex_rl_entry_point", lambda *args: str(path))
    monkeypatch.delenv("DEX_PHYSICS", raising=False)
    monkeypatch.delenv("DEX_CAMERA_RENDERER", raising=False)

    def build(
        config: dict, *, overrides=(), num_envs=256, seed=42, device="cuda:0", physics=None, camera_renderer=None
    ):
        path.write_text(yaml.safe_dump(config))
        rollout = DexRLRollout.__new__(DexRLRollout)
        rollout.task = "Isaac-Ant-Direct"
        rollout.device = device
        rollout.worker_id = 7
        rollout.preserve_simulation = False
        rollout.config = {
            "algorithm": "ppo",
            "envs_per_rollout": num_envs,
            "seed": seed,
            "config_overrides": list(overrides),
            "physics": physics,
            "camera_renderer": camera_renderer,
        }
        return rollout

    return build


@pytest.fixture
def fingerprint(rollout_builder):
    def build(config, **kwargs):
        return rollout_builder(config, **kwargs)._reuse_build()

    return build


@pytest.fixture
def config() -> dict:
    return {
        "algorithm": "ppo",
        "env": {"scene": {"env_spacing": 2.5}, "camera": {"width": 64}, "rewards": {"alive": 1.0}},
        "obs_groups": {"obs": ["joint_pos", "joint_vel"]},
        "policy": {"hidden_dims": [64, 64]},
        "clip_actions": 1.0,
        "algo_cfg": {"num_updates": 100000, "optimizer": {"lr": 0.001}, "normalization": {"obs": {"clip": 5.0}}},
    }


@pytest.mark.parametrize(
    "override",
    [
        "algo_cfg.num_updates=10",
        "algo_cfg.optimizer.lr=0.0002",
        "algo_cfg.normalization.obs.clip=3.0",
        "algo_cfg.new_learner_parameter=8",
        "policy.hidden_dims=[128,128]",
        "clip_actions=2.0",
    ],
)
def test_training_policy_and_wrapper_changes_reuse_native_stage(fingerprint, config, override):
    assert_env_reusable(fingerprint(config), fingerprint(config, overrides=[override]))


def test_shipped_ant_budget_change_reuses_native_stage(fingerprint):
    from dex_rl.utils.dex_rl_cfg import load_dex_rl_cfg

    path = config_root() / "ant/dex_rl_ppo_cfg.yaml"
    config = load_dex_rl_cfg(config_path=str(path), algorithm="ppo")
    assert_env_reusable(
        fingerprint(config, overrides=["algo_cfg.num_updates=100000"]),
        fingerprint(config, overrides=["algo_cfg.num_updates=10"]),
    )


def test_missing_task_config_reports_registration_error_before_fingerprinting(fingerprint, config, monkeypatch):
    from dex_rl.utils import dex_rl_cfg

    monkeypatch.setattr(dex_rl_cfg, "resolve_dex_rl_entry_point", lambda *args: None)
    with pytest.raises(RuntimeError, match="No dex-rl entry point for task 'Isaac-Ant-Direct'"):
        fingerprint(config)


@pytest.mark.parametrize(
    "override,path",
    [
        ("env.scene.env_spacing=3.0", "env.scene.env_spacing"),
        ("env.camera.width=128", "env.camera.width"),
        ("obs_groups.obs=[image]", "obs_groups.obs"),
    ],
)
def test_environment_and_observation_changes_refuse_reuse(fingerprint, config, override, path):
    with pytest.raises(EnvReuseRefused, match=path):
        assert_env_reusable(fingerprint(config), fingerprint(config, overrides=[override]))


@pytest.mark.parametrize(
    "override",
    [
        "env.reward_cfg.yaw_weight=3.0",
        "env.rewards.alive=2.0",
        "env.episode_length_s=30.0",
    ],
)
@pytest.mark.parametrize("has_env", [True, False])
def test_runtime_parameters_reuse_without_mutating_incoming_config(rollout_builder, config, override, has_env):
    if not has_env:
        config.pop("env")
    before = rollout_builder(config)._reuse_build()
    rollout = rollout_builder(config, overrides=[override])
    assert_env_reusable(before, rollout._reuse_build())
    assert rollout.config["config_overrides"] == [override]


@pytest.mark.parametrize(
    "change,path",
    [
        ({"num_envs": 512}, "num_envs"),
        ({"device": "cuda:1"}, "device"),
    ],
)
def test_native_geometry_and_device_changes_refuse_reuse(fingerprint, config, change, path):
    with pytest.raises(EnvReuseRefused, match=path):
        assert_env_reusable(fingerprint(config), fingerprint(config, **change))


def test_reseed_reuses_native_stage(fingerprint, config):
    assert_env_reusable(fingerprint(config), fingerprint(config, seed=17))


_BACKEND_PRESETS = [
    ("physics", "DEX_PHYSICS", "physx", "newton_mjwarp"),
    ("camera_renderer", "DEX_CAMERA_RENDERER", "isaacsim_rtx", "newton_renderer"),
]


@pytest.mark.parametrize("key,env_var,before,after", _BACKEND_PRESETS)
def test_requested_backend_change_refuses_reuse(fingerprint, config, key, env_var, before, after):
    with pytest.raises(EnvReuseRefused, match="sim.task_overrides"):
        assert_env_reusable(fingerprint(config, **{key: before}), fingerprint(config, **{key: after}))


@pytest.mark.parametrize("key,env_var,before,after", _BACKEND_PRESETS)
def test_legacy_worker_environment_does_not_change_reuse_fingerprint(
    fingerprint, config, monkeypatch, key, env_var, before, after
):
    monkeypatch.setenv(env_var, before)
    live = fingerprint(config)
    monkeypatch.setenv(env_var, after)
    assert_env_reusable(live, fingerprint(config))


@pytest.mark.parametrize("key,env_var,before,after", _BACKEND_PRESETS)
def test_explicit_backend_selection_ignores_legacy_worker_environment(
    fingerprint, config, monkeypatch, key, env_var, before, after
):
    monkeypatch.setenv(env_var, before)
    live = fingerprint(config, **{key: before})
    monkeypatch.setenv(env_var, after)
    requested = fingerprint(config, **{key: before})
    selector = "renderer" if key == "camera_renderer" else key
    assert requested.sim_cfg["task_overrides"] == [f"{selector}={before}"]
    assert_env_reusable(live, requested)


@pytest.mark.parametrize("key,env_var,before,after", _BACKEND_PRESETS)
def test_unset_backend_and_explicit_backend_require_fresh_stage(fingerprint, config, key, env_var, before, after):
    with pytest.raises(EnvReuseRefused, match="sim.task_overrides"):
        assert_env_reusable(fingerprint(config), fingerprint(config, **{key: before}))


def test_env_override_is_retained_when_yaml_has_no_env_section(fingerprint, config):
    config.pop("env")
    before = fingerprint(config, overrides=["env.camera.width=64"])
    after = fingerprint(config, overrides=["env.camera.width=128"])
    with pytest.raises(EnvReuseRefused, match="env"):
        assert_env_reusable(before, after)


def test_raw_env_override_order_is_preserved(fingerprint, config):
    config.pop("env")
    overrides = ["env.scene.env_spacing=2.0", "env.scene.env_spacing=3.0"]
    with pytest.raises(EnvReuseRefused, match="env"):
        assert_env_reusable(
            fingerprint(config, overrides=overrides), fingerprint(config, overrides=list(reversed(overrides)))
        )


@pytest.mark.parametrize("target", ["env", "obs_groups"])
def test_project_transform_derived_environment_inputs_remain_guarded(
    fingerprint,
    config,
    monkeypatch: pytest.MonkeyPatch,
    target: str,
):
    module = types.ModuleType("reuse_fingerprint_transform")

    def transform(resolved):
        updates = resolved["algo_cfg"]["num_updates"]
        if target == "env":
            resolved["env"]["scene"]["env_spacing"] = float(updates)
        else:
            resolved["obs_groups"]["obs"] = [f"image_{updates}"]

    module.transform = transform
    monkeypatch.setitem(sys.modules, module.__name__, module)
    config["_config_transform"] = f"{module.__name__}:transform"
    with pytest.raises(EnvReuseRefused, match=target):
        assert_env_reusable(fingerprint(config), fingerprint(config, overrides=["algo_cfg.num_updates=10"]))


def test_same_path_yaml_environment_edit_is_not_hidden(fingerprint, config):
    before = fingerprint(config)
    changed = copy.deepcopy(config)
    changed["env"]["camera"]["width"] = 128
    with pytest.raises(EnvReuseRefused, match="camera.width"):
        assert_env_reusable(before, fingerprint(changed))


@pytest.mark.parametrize("source", ["yaml", "cli", "transform"])
@pytest.mark.parametrize("selector", ["physics", "renderer", "custom_scene"])
def test_native_task_selector_changes_refuse_reuse(fingerprint, config, monkeypatch, source, selector):
    def build(value):
        candidate = copy.deepcopy(config)
        token = f"{selector}={value}"
        overrides = []
        if source == "yaml":
            candidate["task_overrides"] = [token]
        elif source == "cli":
            overrides = [token]
        else:
            module = types.ModuleType("reuse_selector_transform")
            module.transform = lambda resolved: resolved.update(task_overrides=[token])
            monkeypatch.setitem(sys.modules, module.__name__, module)
            candidate["_config_transform"] = f"{module.__name__}:transform"
        return fingerprint(candidate, overrides=overrides)

    with pytest.raises(EnvReuseRefused, match="sim.task_overrides"):
        assert_env_reusable(build("before"), build("after"))


@pytest.mark.parametrize("key,selector", [("physics", "physics"), ("camera_renderer", "renderer")])
def test_per_node_selection_overrides_task_selectors_for_reuse(fingerprint, config, key, selector):
    config["task_overrides"] = [f"{selector}=yaml_default"]
    live = fingerprint(config, **{key: "per_node"})
    requested = fingerprint(config, overrides=[f"{selector}=cli_choice"], **{key: "per_node"})
    assert requested.sim_cfg["task_overrides"] == [f"{selector}=per_node"]
    assert_env_reusable(live, requested)


@pytest.mark.parametrize("preserve_simulation", [False, True])
def test_factory_and_reuse_share_effective_task_selectors(rollout_builder, config, monkeypatch, preserve_simulation):
    from dex_rl.utils import env as env_utils
    from dex_rl.utils import seed

    from dex_scale.rollouts import dex_rl as rollout_module

    config["task_overrides"] = ["physics=yaml_physics", "renderer=yaml_renderer", "custom_scene=small"]
    rollout = rollout_builder(
        config,
        overrides=["physics=cli_physics", "custom_scene=large", "env.camera.width=128"],
        physics="per_node_physics",
        camera_renderer="per_node_renderer",
    )
    rollout.preserve_simulation = preserve_simulation
    factory = create_autospec(env_utils.create_isaac_env, return_value=object())
    monkeypatch.setattr(rollout_module, "create_isaac_env", factory)
    monkeypatch.setattr(seed, "set_seed", lambda value, **kwargs: value)

    build = rollout._reuse_build()
    assert rollout.create_environment() is factory.return_value
    kwargs = factory.call_args.kwargs
    assert set(kwargs["task_overrides"]) == {
        "physics=per_node_physics",
        "renderer=per_node_renderer",
        "custom_scene=large",
    }
    assert kwargs["task_overrides"] == build.sim_cfg["task_overrides"]
    assert kwargs["env_overrides"] == ["env.camera.width=128"] + (
        ["env.sim.enable_stage_reuse=True"] if preserve_simulation else []
    )


def test_training_scalar_overrides_do_not_reach_native_task_parser(rollout_builder, config, monkeypatch):
    from dex_rl.utils import env as env_utils
    from dex_rl.utils import seed

    from dex_scale.rollouts import dex_rl as rollout_module

    rollout = rollout_builder(
        config,
        overrides=["clip_actions=2.0", "rollout_horizon=16", "algo_cfg.num_updates=10"],
    )
    factory = create_autospec(env_utils.create_isaac_env, return_value=object())
    monkeypatch.setattr(rollout_module, "create_isaac_env", factory)
    monkeypatch.setattr(seed, "set_seed", lambda value, **kwargs: value)

    rollout.create_environment()
    kwargs = factory.call_args.kwargs
    assert kwargs["env_overrides"] == []
    assert kwargs["task_overrides"] == []
    assert kwargs["clip_actions"] == 2.0
    assert rollout._cfg["rollout_horizon"] == 16


@pytest.mark.parametrize("source", ["yaml", "cli"])
def test_reused_reward_values_reach_environment_factory(rollout_builder, config, monkeypatch, source):
    from dex_rl.utils import env as env_utils
    from dex_rl.utils import seed

    from dex_scale.rollouts import dex_rl as rollout_module

    config["env"]["reward_cfg"] = {"yaw_weight": 1.5}
    before = rollout_builder(config)._reuse_build()
    overrides = []
    if source == "yaml":
        config["env"]["reward_cfg"]["yaw_weight"] = 3.0
    else:
        overrides = ["env.reward_cfg.yaw_weight=3.0"]
    rollout = rollout_builder(config, overrides=overrides)
    assert_env_reusable(before, rollout._reuse_build())
    factory = create_autospec(env_utils.create_isaac_env, return_value=object())
    monkeypatch.setattr(rollout_module, "create_isaac_env", factory)
    monkeypatch.setattr(seed, "set_seed", lambda value, **kwargs: value)
    rollout.create_environment()
    assert factory.call_args.kwargs["env_yaml_block"]["reward_cfg"]["yaw_weight"] == 3.0
    assert factory.call_args.kwargs["env_overrides"] == overrides


def test_a_clock_seed_is_resolved_once_per_build(rollout_builder, config, monkeypatch):
    """Launcher seed=-1 resolves once; each build gets its own clock value and rank offset."""
    import itertools

    from dex_rl.utils import env as env_utils
    from dex_rl.utils import seed

    from dex_scale.rollouts import dex_rl as rollout_module

    rollout = rollout_builder(config, seed=-1)
    factory = create_autospec(env_utils.create_isaac_env, return_value=object())
    monkeypatch.setattr(rollout_module, "create_isaac_env", factory)
    clock = itertools.count(1000)
    monkeypatch.setattr(
        seed, "set_seed", lambda value, rank_offset=0: (next(clock) if value == -1 else value) + rank_offset
    )
    monkeypatch.setenv("NODE_RANK", "2")
    monkeypatch.setenv("ROLLOUT_IDX", "3")

    rollout.create_environment()
    rollout.create_environment()
    assert [call.kwargs["seed"] for call in factory.call_args_list] == [3003, 3004]


def test_policy_player_folds_overrides_into_effective_env(monkeypatch):
    from types import SimpleNamespace

    from dex_scale.runners import eval_policy
    from dex_scale.utils import sim_lifecycle

    builds = []
    monkeypatch.setattr(sim_lifecycle, "create_or_adopt_env", lambda **kw: builds.append(kw["reuse_build"]))
    args = SimpleNamespace(task="Example", device="cpu", num_envs=4, seed=42)
    worker = SimpleNamespace(current_request=SimpleNamespace(reuse_sim=True), simulation_app=None)
    eval_policy._build_env(
        args, ["env.rewards.alive=2", "env.episode_length_s=5", "env.reward_cfg.spawn_sensor=true"], {}, worker=worker
    )
    assert builds[0].env_cfg["env"]["reward_cfg"]["spawn_sensor"] is True


def test_player_and_rollout_normalize_absent_environment_identically(monkeypatch, rollout_builder, config):
    from types import SimpleNamespace

    from dex_scale.runners import eval_policy
    from dex_scale.utils import sim_lifecycle

    resolved = dict(config)
    resolved.pop("env", None)
    rollout = rollout_builder(resolved)
    expected = rollout._reuse_build()
    builds = []
    monkeypatch.setattr(sim_lifecycle, "create_or_adopt_env", lambda **kw: builds.append(kw["reuse_build"]))
    args = SimpleNamespace(
        task=rollout.task,
        device=str(rollout.device),
        num_envs=rollout.config["envs_per_rollout"],
        seed=rollout.config.get("seed"),
    )
    worker = SimpleNamespace(current_request=SimpleNamespace(reuse_sim=True), simulation_app=None)
    eval_policy._build_env(args, [], resolved, worker=worker)
    assert builds[0] == expected


@pytest.mark.parametrize(
    "tokens",
    [
        ["env.scene.env_spacing=3.0"],
        ["env.reward_cfg.tag=2026-11-31"],
        ["env.reward_cfg.tag=!!int x"],
        ["env.reward_cfg.tag=!!timestamp x"],
    ],
)
def test_player_matches_rollout_with_recorded_environment_overrides(monkeypatch, rollout_builder, config, tokens):
    from types import SimpleNamespace

    from dex_scale.runners import eval_policy
    from dex_scale.utils import sim_lifecycle

    rollout = rollout_builder(config, overrides=tokens)
    expected = rollout._reuse_build()
    builds = []
    monkeypatch.setattr(sim_lifecycle, "create_or_adopt_env", lambda **kw: builds.append(kw["reuse_build"]))
    args = SimpleNamespace(task=rollout.task, device=str(rollout.device), num_envs=256, seed=42)
    worker = SimpleNamespace(current_request=SimpleNamespace(reuse_sim=True), simulation_app=None)
    eval_policy._build_env(args, [], rollout._load_task_config(), worker=worker)
    assert builds[0] == expected


def test_a_different_asset_tree_set_refuses_reuse(rollout_builder, config, monkeypatch):
    from dex_scale.rollouts import dex_rl

    monkeypatch.setattr(dex_rl, "prepare_asset_trees", lambda trees, **kwargs: dict(trees))
    monkeypatch.setattr(dex_rl, "configure_asset_trees", lambda trees, **kwargs: None)
    monkeypatch.setattr(dex_rl, "asset_tree_paths", lambda trees: {})
    before = rollout_builder(config)
    before.config["asset_trees"] = {"robot": "hf://datasets/o/assets@" + "a" * 40 + "/robots/robot/v1"}
    after = rollout_builder(config)
    after.config["asset_trees"] = {"robot": "hf://datasets/o/assets@" + "a" * 40 + "/robots/robot/v2"}
    assert_env_reusable(before._reuse_build(), before._reuse_build())
    with pytest.raises(EnvReuseRefused, match="asset_trees"):
        assert_env_reusable(before._reuse_build(), after._reuse_build())
