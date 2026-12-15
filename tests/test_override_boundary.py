"""The override boundary between dex_scale and dex-rl.

dex_scale forwards ``task_args`` / ``per_task_args`` to both agents as
``key=value`` tokens; variant keys (``algorithm``, ``distill_modality``,
``teacher_ckpt``) are lifted onto the algorithm config first, everything else goes
to dex-rl's override parser, which now refuses a token that cannot take effect
on the loaded YAML. Both hosts decide membership with the same function,
``dex_rl.utils.dex_rl_cfg.unknown_overrides`` — nothing here re-implements it.
"""
import copy
import pathlib
import runpy

from dex_rl.config_data import config_root
import pytest
import yaml
from dex_rl.utils.dex_rl_cfg import (
    ALWAYS_KNOWN_PREFIXES,
    RUN_CONFIG_TOP_LEVEL_KEYS,
    apply_dex_rl_overrides,
    unknown_overrides,
)

from dex_scale.learners.dex_rl import DexRLLearner
from dex_scale.rollouts.dex_rl import DexRLRollout

pytestmark = [pytest.mark.replay_buffer]

REPO = pathlib.Path(__file__).resolve().parents[1]
DEX_RL = config_root()
dextrah = pytest.importorskip("dextrah")
KUKA = pathlib.Path(dextrah.__file__).resolve().parents[1] / "dextrah" / "envs" / "kuka_allegro" / "lift" / "agents"


# Every shipped launch config and the YAML its task resolves to.
SHIPPED = {
    "experiments/configs/ant.py": DEX_RL / "ant" / "dex_rl_ppo_cfg.yaml",
    "experiments/configs/ant_quickstart.py": DEX_RL / "ant" / "dex_rl_ppo_cfg.yaml",
    "experiments/configs/cartpole_sac.py": DEX_RL / "cartpole" / "dex_rl_sac_cfg.yaml",
    "experiments/configs/ant_sac.py": DEX_RL / "ant" / "dex_rl_sac_cfg.yaml",
    "experiments/configs/ant_sac_trailing.py": DEX_RL / "ant" / "dex_rl_sac_cfg.yaml",
    "experiments/configs/ant_td3.py": DEX_RL / "ant" / "dex_rl_td3_cfg.yaml",
    "experiments/configs/ant_td3_trailing.py": DEX_RL / "ant" / "dex_rl_td3_cfg.yaml",
    "experiments/configs/shadow_hand_sac.py": DEX_RL / "shadow_hand_ff" / "dex_rl_sac_cfg.yaml",
    "experiments/configs/shadow_hand_sac_trailing.py": DEX_RL / "shadow_hand_ff" / "dex_rl_sac_cfg.yaml",
    "experiments/configs/shadow_hand_sac_trailing_ddp.py": DEX_RL / "shadow_hand_ff" / "dex_rl_sac_cfg.yaml",
    "experiments/configs/shadow_hand_td3.py": DEX_RL / "shadow_hand_ff" / "dex_rl_td3_cfg.yaml",
    "experiments/configs/shadow_hand_td3_trailing.py": DEX_RL / "shadow_hand_ff" / "dex_rl_td3_cfg.yaml",
    "experiments/configs/shadow_hand_vision.py": DEX_RL / "shadow_hand_ff" / "dex_rl_ppo_rnd_cfg.yaml",
    "experiments/configs/dextrah_async_vanilla_ppo.py": KUKA / "dex_rl_ppo_cfg.yaml",
    "experiments/configs/dextrah_kuka_allegro_cotrain_reuse.py": KUKA / "dex_rl_ppo_cfg.yaml",
    "experiments/configs/dextrah_kuka_allegro_cotrain_ppo.py": KUKA / "dex_rl_ppo_cfg.yaml",
    "experiments/configs/dextrah_kuka_allegro_newton_reuse.py": KUKA / "dex_rl_ppo_cfg.yaml",
    "experiments/configs/dex.py": KUKA / "dex_rl_ppo_cfg.yaml",
    "experiments/configs/dex_4r4l_coresident.py": KUKA / "dex_rl_ppo_cfg.yaml",
    "experiments/configs/dex_ddp.py": KUKA / "dex_rl_ppo_cfg.yaml",
    "experiments/configs/dex_distill.py": KUKA / "dex_rl_dagger_cfg.yaml",
    "experiments/configs/dex_distill_ddp.py": KUKA / "dex_rl_dagger_cfg.yaml",
}


def _tokens(config_file: str) -> list[str]:
    cfg = runpy.run_path(str(REPO / config_file), run_name="__cfg_check__")["config"]
    tokens = cfg.build_task_args_list()
    for task_args in (cfg.per_task_args or {}).values():
        tokens += [f"{k}={v}" for k, v in task_args.items()]
    return tokens


def _forwarded(tokens: list[str], agent) -> list[str]:
    """What reaches dex-rl after the agent lifts its variant keys."""
    config = {"config_overrides": list(tokens)}
    agent._lift_variant_keys(config)
    return config["config_overrides"]


def test_every_dex_rl_launch_config_forwards_only_tokens_dex_rl_can_apply():
    from dex_scale.cluster.config import ExperimentConfig  # noqa: F401  (configs import it)

    shipped = sorted(p for p in (REPO / "experiments" / "configs").glob("*.py") if "rl_games" not in p.name and p.name != "__init__.py")
    missing = [str(p.relative_to(REPO)) for p in shipped if str(p.relative_to(REPO)) not in SHIPPED]
    assert not missing, f"add these launch configs to SHIPPED with their task's YAML: {missing}"
    absent = sorted({str(p) for p in SHIPPED.values() if not p.exists()})
    assert not absent, f"SHIPPED names YAMLs the installed dex-rl/dextrah do not carry: {absent}"
    for config_file, yaml_path in SHIPPED.items():
        cfg = yaml.safe_load(yaml_path.read_text())
        for agent in (DexRLLearner, DexRLRollout):
            forwarded = _forwarded(_tokens(config_file), agent)
            assert unknown_overrides(cfg, forwarded) == [], (config_file, agent.__name__)


@pytest.mark.parametrize("config_file", sorted(SHIPPED))
def test_every_shipped_config_applies_cleanly_to_its_yaml(config_file):
    """The whole boundary end to end: lift, then dex-rl's own apply (which
    raises on a token that cannot take effect; a block missing below a spelled
    section is created with a printed notice — dex's YAMLs rely
    on that until they spell algo_cfg.replay themselves)."""
    cfg = yaml.safe_load(SHIPPED[config_file].read_text())
    apply_dex_rl_overrides(copy.deepcopy(cfg), _forwarded(_tokens(config_file), DexRLLearner))


def test_dagger_launch_configs_pass_no_critic_override():
    """The DAgger students are pure BC and dextrah's DAgger YAMLs spell no
    ``critic:`` block (nothing reads a BC student's critic,
    ``init_policy_ckpt`` seeds the PPO stage from the policy alone), so a
    ``critic.*`` token would name a section the YAML lacks and dex-rl refuses it."""
    dagger = [f for f, y in SHIPPED.items() if y.name.startswith("dex_rl_dagger")]
    assert "experiments/configs/dex_distill.py" in dagger
    for config_file in dagger:
        critic_tokens = [t for t in _tokens(config_file) if t.startswith("critic.")]
        assert critic_tokens == [], (config_file, critic_tokens)


def test_variant_keys_are_lifted_and_never_reach_dex_rl():
    tokens = ["algorithm=dagger", "distill_modality=state", "teacher_ckpt=/ckpt.pth", "algo_cfg.lr=0.001"]
    for agent in (DexRLLearner, DexRLRollout):
        assert _forwarded(tokens, agent) == ["algo_cfg.lr=0.001"], agent.__name__


def test_membership_is_by_section_not_leaf_and_env_is_always_known():
    cfg = yaml.safe_load((DEX_RL / "ant" / "dex_rl_ppo_cfg.yaml").read_text())
    assert "env" not in cfg or isinstance(cfg["env"], dict)
    assert unknown_overrides({"algo_cfg": {}}, ["env.num_envss=1"]) == []             # env: always known, leaf typos are the env pass's notice
    assert unknown_overrides(cfg, ["algo_cfg.minibatch_sizee=1"]) == []               # unknown leaf under a known section passes the boundary
    assert unknown_overrides(cfg, ["rollout_horizon=8"]) == []                         # bare run-config key
    assert "rollout_horizon" in RUN_CONFIG_TOP_LEVEL_KEYS and {"env", "evaluation"} <= set(ALWAYS_KNOWN_PREFIXES)
    # A bare key dex-rl does not own is a task override (Isaac Lab's ``physics=NAME``), so
    # it passes the boundary and Isaac Lab judges it at env creation; a section the YAML
    # does not spell is still refused here.
    assert unknown_overrides(cfg, ["min_final_rewad=-12", "q_critic.lr=1"]) == ["q_critic.lr=1"]
    assert unknown_overrides(cfg, ["physics=newton_mjwarp", "renderer=isaacsim_rtx"]) == []


def _learner_with(token: str) -> DexRLLearner:
    learner = DexRLLearner({"task": "Isaac-Ant-Direct", "config": str(DEX_RL / "ant" / "dex_rl_ppo_cfg.yaml"),
                            "algorithm": "ppo", "config_overrides": ["algorithm=ppo", token],
                            "envs_per_rollout": 8192, "policy_device": "cpu", "seed": 0})
    learner.algorithm_config = learner.load_algorithm_config()
    return learner


def test_a_typoed_section_fails_the_launch_loudly():
    """End to end through the learner's own override step: a section the YAML does not spell refuses."""
    with pytest.raises(ValueError, match="q_critic"):
        _learner_with("q_critic.lr=0.001")._apply_config_overrides()


def test_a_bare_key_dex_rl_does_not_own_is_recorded_for_the_task_parser():
    """``physics=NAME`` is Isaac Lab's selector: the learner records it under ``task_overrides``
    (the snapshot says which engine the run asked for) and the rollouts forward it to Isaac Lab,
    which validates it at env creation. The same route carries a typo'd bare key, so a
    ``min_final_rewad=-12`` no longer fails at the launch pre-gate; it fails in every rollout
    when Isaac Lab cannot override a key its config does not spell."""
    learner = _learner_with("physics=newton_mjwarp")
    learner._apply_config_overrides()
    assert learner.algorithm_config["task_overrides"] == ["physics=newton_mjwarp"]
    assert "physics" not in learner.algorithm_config


@pytest.mark.parametrize("components", [["policy"], ["policy", "critic", "value_normalizer"]])
def test_warm_start_options_keep_their_types_through_the_host(components):
    import json
    from dex_rl.config import TrainingRunConfig

    tokens = [f"init_components={json.dumps(components)}", 'init_policy_perturb={"shrink": 0.5}']
    forwarded = _forwarded(tokens, DexRLLearner)
    assert forwarded == tokens
    cfg = {"policy": {}, "algo_cfg": {}}
    apply_dex_rl_overrides(cfg, forwarded)
    exp = TrainingRunConfig.from_dex_rl_cfg(cfg, task_id="test", algorithm="ppo", num_envs=4, device="cpu")
    assert exp.init_components == components
    assert exp.init_policy_perturb == {"shrink": 0.5}
