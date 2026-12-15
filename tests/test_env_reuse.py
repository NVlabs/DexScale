"""The env-reuse guard: a hot simulation serves only the build it was made for."""

import dataclasses

import pytest

from dex_scale.utils.env_reuse import (
    REUSE_ALLOWED_FIELDS,
    EnvReuseRefused,
    SimBuild,
    assert_env_reusable,
    describe_reuse,
    diff_cfgs,
    environment_fingerprint,
)

pytestmark = [pytest.mark.replay_buffer]


@dataclasses.dataclass
class SimCfg:
    dt: float = 1 / 120
    device: str = "cuda:0"
    physx: dict = dataclasses.field(default_factory=lambda: {"solver_type": 1, "gpu_max_rigid_contact_count": 2**23})


@dataclasses.dataclass
class SceneCfg:
    num_envs: int = 4096
    env_spacing: float = 2.5


@dataclasses.dataclass
class EnvCfg:
    seed: int = 42
    decimation: int = 2
    scene: SceneCfg = dataclasses.field(default_factory=SceneCfg)
    sim: SimCfg = dataclasses.field(default_factory=SimCfg)
    rewards: dict = dataclasses.field(default_factory=lambda: {"alive": 1.0, "progress": 2.0})
    observations: tuple = ("joint_pos", "joint_vel")


def _build(**changes) -> SimBuild:
    cfg = EnvCfg()
    for path, value in changes.items():
        obj, *parts = [cfg] + path.split("__")
        for part in parts[:-1]:
            obj = getattr(obj, part) if not isinstance(obj, dict) else obj[part]
        if isinstance(obj, dict):
            obj[parts[-1]] = value
        else:
            setattr(obj, parts[-1], value)
    return SimBuild(task_id="Isaac-Ant-Direct", env_cfg=cfg, sim_cfg=cfg.sim)


def test_identical_builds_are_reusable_and_a_seed_change_is_not_baked():
    assert_env_reusable(_build(), _build())
    assert_env_reusable(_build(), _build(seed=7))  # applied at reset, not baked
    assert REUSE_ALLOWED_FIELDS == frozenset({"seed"})


def _dexrl_build(*, reward=2.0, seed=42, num_envs=4096):
    """The resolved environment inputs selected by DexRLRollout._reuse_build."""
    env_cfg = {
        "num_envs": num_envs,
        "seed": seed,
        "env": {"rewards": {"alive": 1.0, "progress": reward}},
        "obs_groups": {"obs": ["joint_pos", "joint_vel"]},
        "env_overrides": [],
    }
    return SimBuild(task_id="Isaac-Ant-Direct", env_cfg=env_cfg, sim_cfg={"device": "cuda:0"})


def test_resolved_cfg_fingerprint_reuses_reward_edits_and_reseed():
    assert_env_reusable(_dexrl_build(), _dexrl_build())  # identical -> reuse
    assert_env_reusable(_dexrl_build(), _dexrl_build(seed=7))  # reseed -> top-level seed allowlisted
    assert_env_reusable(_dexrl_build(), _dexrl_build(reward=0.5))
    with pytest.raises(EnvReuseRefused, match="env.num_envs"):
        assert_env_reusable(_dexrl_build(), _dexrl_build(num_envs=8192))


@pytest.mark.parametrize(
    "change, path",
    [
        ({"decimation": 4}, "env.decimation"),
        ({"scene__num_envs": 8192}, "env.scene.num_envs"),
        ({"observations": ("joint_pos",)}, "env.observations"),
        ({"sim__dt": 1 / 60}, "sim.dt"),
        ({"sim__device": "cuda:1"}, "sim.device"),
        ({"sim__physx__solver_type": 0}, "sim.physx.solver_type"),
    ],
)
def test_a_baked_difference_refuses_and_names_the_path(change, path):
    with pytest.raises(EnvReuseRefused) as err:
        assert_env_reusable(_build(), _build(**change))
    assert path in str(err.value) and "must be rebuilt" in str(err.value)


def test_a_different_task_refuses_even_with_identical_cfgs():
    live, new = _build(), _build()
    with pytest.raises(EnvReuseRefused, match="task_id"):
        assert_env_reusable(live, dataclasses.replace(new, task_id="Isaac-Humanoid-Direct"))


def test_every_difference_is_listed_at_once():
    with pytest.raises(EnvReuseRefused) as err:
        assert_env_reusable(_build(), _build(decimation=4, rewards__alive=0.0, sim__dt=1 / 60))
    text = str(err.value)
    assert "2 field(s) differ" in text
    for path in ("env.decimation", "sim.dt"):
        assert path in text


def test_diff_handles_dicts_dataclasses_absent_keys_and_sequences():
    live = {"a": 1, "nested": {"x": [1, 2]}, "only_live": True}
    new = {"a": 1, "nested": {"x": [1, 3]}, "only_new": "y"}
    differences = diff_cfgs(live, new)
    assert differences[0] == ("nested.x[1]", 2, 3)
    assert differences[1][:2] == ("only_live", True)
    assert repr(differences[1][2]) == "<absent>"
    assert differences[2][0] == "only_new" and differences[2][2] == "y"
    assert repr(differences[2][1]) == "<absent>"
    assert diff_cfgs(EnvCfg(), EnvCfg()) == []


def test_describe_names_the_build():
    cfg = EnvCfg()
    build = SimBuild(task_id="Isaac-Ant-Direct", env_cfg=cfg, sim_cfg=cfg.sim)
    assert (
        describe_reuse(build)
        == "reusing the hot simulation for Isaac-Ant-Direct: 4096 envs, sim dt=0.008333333333333333"
    )


@pytest.mark.parametrize("field", ["reward_cfg.yaw_weight", "rewards.alive", "episode_length_s"])
def test_runtime_environment_parameters_reuse(field):
    import copy

    before = _dexrl_build()
    after = copy.deepcopy(before)
    target = after.env_cfg["env"]
    parts = field.split(".")
    for part in parts[:-1]:
        target = target.setdefault(part, {})
    target[parts[-1]] = 3.0
    assert_env_reusable(before, after)


@pytest.mark.parametrize(
    "path,value",
    [
        ("reward_cfg", {"body_names": ["hand"]}),
        ("rewards", {"term": {"func": "new.module:reward"}}),
        ("scene", {"reward_cfg": {"yaw_weight": 3.0}}),
        ("unknown_gain", 3.0),
    ],
)
def test_unknown_and_structural_environment_edits_stay_guarded(path, value):
    before = SimBuild("Task", {}, {})
    after = SimBuild("Task", {path: value}, {})
    with pytest.raises(EnvReuseRefused):
        assert_env_reusable(before, after)


def test_environment_override_order_matches_factory():
    fingerprint = environment_fingerprint(
        {}, num_envs=1, seed=42, overrides=["env.sim.dt=0.01", "env.sim.dt=0.02", "env.reward_cfg.yaw_weight='3'"]
    )
    assert fingerprint["env"] == {"sim": {"dt": 0.02}, "reward_cfg": {"yaw_weight": "3"}}


def test_numeric_reward_sequences_remain_structural():
    before = SimBuild("Task", {"reward_cfg": {"indices": [1, 2]}}, {})
    after = SimBuild("Task", {"reward_cfg": {"indices": [1, 3]}}, {})
    with pytest.raises(EnvReuseRefused, match="indices"):
        assert_env_reusable(before, after)


@pytest.mark.parametrize("value", [True, False])
def test_boolean_reward_composition_stays_structural(value):
    before = SimBuild("Task", {"reward_cfg": {"spawn_sensor": not value}}, {})
    after = SimBuild("Task", {"reward_cfg": {"spawn_sensor": value}}, {})
    with pytest.raises(EnvReuseRefused, match="spawn_sensor"):
        assert_env_reusable(before, after)
    token = f"env.reward_cfg.spawn_sensor={str(value).lower()}"
    effective = environment_fingerprint({}, num_envs=1, seed=42, overrides=[token])
    assert effective["env"]["reward_cfg"]["spawn_sensor"] is value


def test_allowed_reward_differences_are_logged(capsys):
    assert_env_reusable(_dexrl_build(reward=2), _dexrl_build(reward=4))
    output = capsys.readouterr().out
    assert "env.env.rewards.progress" in output
    assert "2, 4" in output


@pytest.mark.parametrize("value", ["*x", "!Tag", "@x", "2026-11-31", "!!int x", "!!timestamp x"])
def test_non_yaml_override_remains_structural(value):
    token = f"env.reward_cfg.weight={value}"
    effective = environment_fingerprint({}, num_envs=1, seed=42, overrides=[token])
    assert effective["env"]["reward_cfg"]["weight"] == value
    with pytest.raises(EnvReuseRefused):
        assert_env_reusable(SimBuild("Task", {}, {}), SimBuild("Task", effective["env"], {}))


def test_new_reward_block_is_logged(capsys):
    assert_env_reusable(SimBuild("Task", {}, {}), SimBuild("Task", {"reward_cfg": {"weight": 2}}, {}))
    assert "reward_cfg" in capsys.readouterr().out


@pytest.mark.parametrize("value", [True, "<absent>"])
def test_reward_type_and_absence_spelling_do_not_bypass_guard(value):
    live = SimBuild("Task", {"reward_cfg": {"weight": 1.0}}, {})
    new = SimBuild("Task", {"reward_cfg": {"weight": value}}, {})
    with pytest.raises(EnvReuseRefused):
        assert_env_reusable(live, new)


def test_mapping_and_leaf_overrides_do_not_share_fingerprint():
    def build(token):
        return SimBuild("Task", environment_fingerprint({}, num_envs=1, seed=42, overrides=[token]), {})

    with pytest.raises(EnvReuseRefused):
        assert_env_reusable(build("env.X.joint_pos={knee: 0.5}"), build("env.X.joint_pos.knee=0.5"))
