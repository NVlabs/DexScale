"""The dex_rl learner's config-load path, end to end on the shipped files.

Loads a real dex-rl YAML through ``DexRLLearner.load_algorithm_config``, applies
the exact ``task_args`` a shipped experiment config sends, and builds the
algorithm's run config from the result — the setup path a launch runs before
any GPU is touched, on the CPU.
"""
import pathlib
import runpy

from dex_rl.config_data import config_root
import pytest
from dex_rl.buffers.compose import check_composition
from dex_rl.buffers.slot_table import ReplayRules

from dex_scale.learners.dex_rl import DexRLLearner, plan_buffer_read

pytestmark = [pytest.mark.replay_buffer]

dextrah = pytest.importorskip("dextrah")
ANT_YAML = config_root() / "ant"
KUKA_YAML = pathlib.Path(dextrah.__file__).resolve().parents[1] / "dextrah" / "envs" / "kuka_allegro" / "lift" / "agents"
REPO = pathlib.Path(__file__).resolve().parents[1]



def _shipped_task_args(config_file: str) -> dict:
    module = runpy.run_path(str(REPO / config_file), run_name="__cfg_check__")
    return dict(module["config"].task_args)


def _learner(yaml_name: "str | pathlib.Path", algorithm: str, task_args: dict) -> DexRLLearner:
    yaml_path = yaml_name if isinstance(yaml_name, pathlib.Path) else ANT_YAML / yaml_name
    return DexRLLearner({
        "task": "Isaac-Ant-Direct",
        "config": str(yaml_path),
        "algorithm": algorithm,
        "config_overrides": [f"{k}={v}" for k, v in task_args.items()],
        "envs_per_rollout": 8192,
        "policy_device": "cpu",
        "seed": 42,
    })


def _load(learner: DexRLLearner) -> dict:
    cfg = learner.load_algorithm_config()
    learner.algorithm_config = cfg
    learner._apply_config_overrides()
    return cfg


PPO_RULES = {"sampling": "OldestFirst", "retention": "FreeAfterUse", "flow_control": "NoFlowControl"}


@pytest.mark.parametrize("config_file,yaml_path", [
    ("experiments/configs/ant.py", ANT_YAML / "dex_rl_ppo_cfg.yaml"),
])
def test_ppo_yaml_plus_shipped_task_args_builds_the_run_config(config_file, yaml_path, capsys):
    from dex_rl.algos.registry import get_config_class

    task_args = _shipped_task_args(config_file)
    assert task_args["algorithm"] == "ppo"
    learner = _learner(yaml_path, "ppo", task_args)
    cfg = _load(learner)
    # Layout is shared; capacity/read settings belong to the active host.
    if cfg.get("buffer"):
        assert "buffer.window_mode is shared" in capsys.readouterr().out
    # Neither the YAML nor the shipped task_args spell PPO's replay defaults: the run
    # config resolves them from the algorithm's table, and the learner reads that.
    assert not {"sampling", "retention", "flow_control"} & set(cfg["algo_cfg"].get("replay") or {})
    assert "planner" not in cfg["algo_cfg"]
    exp = get_config_class("ppo").from_dex_rl_cfg(cfg, task_id="Isaac-Ant-Direct", algorithm="ppo",
                                                  num_envs=8192, device="cpu", seed=42)
    assert exp.algo_cfg["replay"] == PPO_RULES
    assert exp.algo_cfg["planner"] == "EpochPermutation"
    learner._exp = exp                       # what create_policy() stores before the buffer is built
    assert learner.replay_rules() == {"retention": "FreeAfterUse", "flow_control": "NoFlowControl"}


def test_sac_yaml_loads_with_its_per_draw_policy():
    from dex_rl.algos.registry import get_config_class

    learner = _learner("dex_rl_sac_cfg.yaml", "sac", {"algorithm": "sac"})
    cfg = _load(learner)
    replay = cfg["algo_cfg"]["replay"]
    assert replay["min_complete_slots"] >= 1
    # sampling is OffPolicy's default, declared in dex_rl/algos/off_policy/algo.py, not spelled in the YAML.
    from dex_rl.algos.registry import get_algorithm_class
    assert get_algorithm_class("sac").resolve_replay_config(replay)["sampling"] == "UniformWindows"
    exp = get_config_class("sac").from_dex_rl_cfg(cfg, task_id="Isaac-Ant-Direct", algorithm="sac",
                                                  num_envs=8192, device="cpu", seed=42)
    assert exp.algo_cfg["replay"]["min_complete_slots"] == replay["min_complete_slots"]
    learner._exp = exp
    assert learner.replay_rules()["min_complete_slots"] == replay["min_complete_slots"]


def test_recycle_oldest_livelock_config_is_refused_before_any_gpu_exists():
    """OldestFirst re-selects the oldest complete round and RecycleOldest never
    frees it: the learner re-reads one round at GPU speed. The composition
    check refuses it, naming the strategy that makes retention legal — before
    the buffer is built."""
    from dex_rl.algos.registry import get_config_class
    from dex_rl.buffers.sampling import OldestFirst

    task_args = _shipped_task_args("experiments/configs/ant.py")
    task_args["algo_cfg.replay.retention"] = "RecycleOldest"           # Explicit retention override on the shipped ant.py
    learner = _learner("dex_rl_ppo_cfg.yaml", "ppo", task_args)
    cfg = _load(learner)
    exp = get_config_class("ppo").from_dex_rl_cfg(cfg, task_id="Isaac-Ant-Direct", algorithm="ppo",
                                                  num_envs=8192, device="cpu", seed=42)
    rules = ReplayRules.from_config(exp.algo_cfg["replay"])
    # ppo_with_target tau=1.0 is a target-anchored surrogate: staleness-tolerant.
    with pytest.raises(ValueError, match="LeastTrainedFirst"):
        check_composition(strategy=OldestFirst(), replay_rules=rules, learner_read="zero_copy",
                          consumer_granularity="slot", staleness_tolerant=True)
    # The healthy shapes pass the same check.
    from dex_rl.buffers.sampling import LeastTrainedFirst
    check_composition(strategy=LeastTrainedFirst(), replay_rules=rules, learner_read="zero_copy",
                      consumer_granularity="slot", staleness_tolerant=True)
    # Without a staleness-tolerant surrogate a retained pool needs ReplayRatio (rule f).
    with pytest.raises(ValueError, match="ReplayRatio"):
        check_composition(strategy=LeastTrainedFirst(), replay_rules=rules, learner_read="zero_copy",
                          consumer_granularity="slot", staleness_tolerant=False)


ANT_ENV_INFO = {"obs_shape": (36,), "action_shape": (8,), "obs_groups": {"obs": ["policy"], "states": []},
                "obs_space_shapes": {"policy": (36,)}, "obs_shape_metadata": {"is_dict": False}}


def _built(task_args: dict) -> DexRLLearner:
    """Discover algorithm requirements on CPU before storage is allocated."""
    learner = _learner("dex_rl_ppo_cfg.yaml", "ppo", task_args)
    _load(learner)
    learner.create_policy(ANT_ENV_INFO)
    return learner


def _bind_cpu_buffer(learner: DexRLLearner, rules: ReplayRules) -> None:
    from dex_rl.buffers import SlotBuffer

    algo = learner.algo
    # Binding needs the read geometry and schema, not a simulation-sized allocation.
    buffer = SlotBuffer(horizon=algo.rollout_horizon, slots_per_round=1, device="cpu",
                        replay_rules=rules)
    algo.bind_buffer(buffer)


def test_ppo_declares_specs_before_the_gpu_buffer_exists():
    from dex_rl.buffers.flow import NoFlowControl
    from dex_rl.buffers.retention import FreeAfterUse
    from dex_rl.buffers.sampling import OldestFirst

    learner = _built(_shipped_task_args("experiments/configs/ant.py"))
    assert learner.algo.buffer is None
    assert learner.algo.sampling is None
    assert learner._buffer_specs == learner.algo.tensor_specs(learner._window_mode)
    assert {"obs", "action", "reward", "done"} <= {s.name for s in learner._buffer_specs}
    assert plan_buffer_read(learner.algo.consumer_granularity, 8192, None) == 8192
    rules = ReplayRules.from_config(learner.replay_rules())
    _bind_cpu_buffer(learner, rules)
    assert isinstance(learner.algo.sampling, OldestFirst)
    assert learner.algo.buffer.replay_rules is rules
    assert isinstance(rules.retention, FreeAfterUse)
    assert isinstance(rules.flow, NoFlowControl)
    # The algorithm resolved its replay defaults into the shared algo_cfg dict at
    # construction, so the saved config and W&B carry the rules in force.
    assert learner._exp.algo_cfg["replay"] == PPO_RULES
    assert learner._exp.algo_cfg["planner"] == "EpochPermutation"


@pytest.mark.parametrize("minimum", [0, -1, True, 1.5])
def test_read_plan_rejects_invalid_window_intake(minimum: int | float) -> None:
    with pytest.raises(ValueError, match="min_complete_slots"):
        plan_buffer_read("window", None, minimum)


def test_staleness_tolerance_is_derived_from_the_surrogate():
    task_args = _shipped_task_args("experiments/configs/ant.py")
    task_args["algo_cfg.replay.retention"] = "RecycleOldest"
    task_args["algo_cfg.replay.sampling"] = "LeastTrainedFirst"
    retained = ReplayRules.from_config({"retention": "RecycleOldest"})
    # ant ships ppo_with_target: a target-anchored loss tolerates the retained pool's staleness.
    _bind_cpu_buffer(_built(task_args), retained)
    # Plain PPO does not; the refusal names the bound (rule f).
    task_args["algo_cfg.policy_surrogate"] = "ppo"
    with pytest.raises(ValueError, match="ReplayRatio"):
        _bind_cpu_buffer(_built(task_args), retained)
    # Rule (e) is not staleness: OldestFirst over a retained pool stays refused under any surrogate.
    task_args["algo_cfg.policy_surrogate"] = "ppo_with_target"
    task_args["algo_cfg.replay.sampling"] = "OldestFirst"
    with pytest.raises(ValueError, match="LeastTrainedFirst"):
        _bind_cpu_buffer(_built(task_args), retained)


def test_call_form_plugin_blocks_reach_the_host_as_the_mapping_form_does():
    """A knob written as ``ReplayRatio(target=1.0, tolerance_rounds=1)`` — the
    form the config comments show — builds the same policy on the host as the
    mapping form, through the learner's replay_rules and BufferConfig."""
    from dex_scale.replay_buffers.config import BufferConfig

    task_args = _shipped_task_args("experiments/configs/ant.py")
    task_args["algo_cfg.replay.sampling"] = "LeastTrainedFirst"
    task_args["algo_cfg.replay.retention"] = "KeepKUses(k=2)"
    task_args["algo_cfg.replay.flow_control"] = "ReplayRatio(target=1.0, tolerance_rounds=1)"
    learner = _built(task_args)
    host = BufferConfig(**learner.replay_rules(), learner_read="zero_copy", round_slots=8192, seed=0).replay_rules()
    want = ReplayRules.from_config({"retention": {"type": "KeepKUses", "k": 2},
                                  "flow_control": {"type": "ReplayRatio", "target": 1.0, "tolerance_rounds": 1}})
    assert vars(host.retention) == vars(want.retention) and vars(host.flow) == vars(want.flow)
