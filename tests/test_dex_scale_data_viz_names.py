"""dex_scale_data_viz, the data-plane visualizer (tools/dex_scale_data_viz), speaks the shipped vocabulary.

Compare the browser model's vocabulary and validation with the runtime contracts.
"""
import inspect
import json
import pathlib
import shutil
import subprocess
from types import SimpleNamespace

import pytest
from dex_rl.config_data import config_root

import torch
pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")

SIM = pathlib.Path(__file__).resolve().parents[1] / "tools" / "dex_scale_data_viz"


def _sim_names() -> dict:
    out = subprocess.run(
        ["node", "-e", "console.log(JSON.stringify(require('./sim.js').NAMES))"],
        cwd=SIM, capture_output=True, text=True, check=True)
    return json.loads(out.stdout)


def _sim_accepts(cfg: dict) -> bool:
    script = """
const {makeSim} = require('./sim.js');
try { makeSim(JSON.parse(process.argv[1])); console.log('true'); }
catch (error) { console.log('false'); }
"""
    result = subprocess.run(
        ["node", "-e", script, json.dumps(cfg)], cwd=SIM,
        capture_output=True, text=True, check=True)
    return json.loads(result.stdout)


@pytest.mark.replay_buffer
def test_sim_plugins_and_knobs_match_the_code():
    import dex_rl.algos.batch_samplers  # noqa: F401 — register concrete planners
    from dex_rl.buffers.slot_table import ReplayRules
    from dex_rl.core.flow_control import FlowControl
    from dex_rl.core.planner import MinibatchPlanner
    from dex_rl.core.plugin import registered_builtins
    from dex_rl.core.replay_sampler import ReplaySampler
    from dex_rl.core.retention import Retention
    from dex_rl.core.types import validate_window_mode

    from dex_scale.replay_buffers.config import CLAIM_LOCALITIES, LEARNER_READS

    names = _sim_names()
    registry = {"sampling": ReplaySampler, "retention": Retention, "flow_control": FlowControl}
    for knob, base in registry.items():
        builtins = registered_builtins(base)
        assert sorted(names[knob]) == sorted(builtins), knob
        # constructor parameters, name for name
        for plugin, params in builtins.items():
            declared = [p for p in inspect.signature(params).parameters if p != "self"]
            assert sorted(names["params"][plugin]) == sorted(declared), plugin
    assert sorted(names["algo_cfg_replay"]) == sorted(ReplayRules.REPLAY_KEYS)
    assert sorted(names["learner_read"]) == sorted(LEARNER_READS)
    assert sorted(names["replay_buffer"]) == ["capacity_slots", "claim_locality", "learner_read", "stale_timeout_s"]
    assert sorted(names["claim_locality"]) == sorted(CLAIM_LOCALITIES)
    assert names["window_mode"] == ["default", "logical", "trailing"]
    for mode in names["window_mode"]:
        assert validate_window_mode(mode) == mode
    assert names["window_mode_config"] == "buffer.window_mode"
    assert names["window_mode_override"] == 'task_args["buffer.window_mode"]'
    for name, sampler in registered_builtins(ReplaySampler).items():
        requirements = sampler.requirements
        assert names["strategy_declarations"][name] == {
            key: getattr(requirements, key) for key in names["strategy_declarations"][name]
        }
    planners = registered_builtins(MinibatchPlanner)
    assert sorted(names["planner"]) == sorted(planners)
    html = (SIM / "index.html").read_text()
    for name in planners:
        assert name in html
    assert "algo_cfg.planner" in html


_WINDOW = {
    "granularity": "window", "sampling": "UniformWindows", "retention": "RecycleOldest",
    "flow_control": "NoFlowControl", "learner_read": "copy_out", "window_mode": "default",
    "rollout_gpus": 1, "learner_gpus": 1, "envs_per_rollout": 4, "capacity_slots": 32,
    "rollout_horizon": 4, "n_step": 3, "min_complete_slots": 4, "batch_size": 4,
    "fill_ticks": 4, "update_ticks": 3,
}


def _runtime_accepts(cfg: dict) -> bool:
    """Run real host composition with CPU metadata; no IPC or GPU allocation needed."""
    from dex_rl.buffers.sampling import build_strategy
    from dex_rl.buffers.slot_table import SlotTable
    from dex_rl.core.types import TensorSpec

    from dex_scale.replay_buffers import BufferConfig, SharedSlotBuffer, SharedStorageConfig

    def plugin(name):
        return {"type": cfg[name], **cfg.get(f"{name}_params", {})}

    try:
        round_slots = cfg["envs_per_rollout"] * cfg["rollout_gpus"]
        replay = BufferConfig(
            retention=plugin("retention"), flow_control=plugin("flow_control"),
            learner_read=cfg["learner_read"], window_mode=cfg["window_mode"],
            min_complete_slots=cfg.get("min_complete_slots"), round_slots=round_slots,
        )
        strategy = build_strategy(plugin("sampling"), granularity=cfg["granularity"])
        trailing = cfg["n_step"] if cfg["window_mode"] == "trailing" else 0
        storage_cfg = SharedStorageConfig(
            timesteps=cfg["rollout_horizon"], max_num_slots=cfg["capacity_slots"],
            num_shards=cfg["learner_gpus"], replay_buffer=replay,
            trailing_steps={"observations": trailing} if trailing else {},
        )
        rules = replay.replay_rules()
        table = SlotTable(cfg["capacity_slots"], cfg["rollout_horizon"], rules,
                          round_slots=round_slots, learner_read=cfg["learner_read"])
        storage = SimpleNamespace(
            device=torch.device("cpu"),
            role="owner", is_dict_obs=False, shard_index=0,
            num_shards=cfg["learner_gpus"], slots_per_shard=cfg["capacity_slots"] // cfg["learner_gpus"],
            config=storage_cfg, slot_manager=SimpleNamespace(table=table, replay_rules=rules),
        )
        reader = SharedSlotBuffer(storage, slots=cfg["envs_per_rollout"],
                                  specs=[TensorSpec("obs", (1,), trailing_steps=trailing)], info_specs={})
        reader.check_composition(
            strategy, cfg["granularity"], min_draw_span=cfg["n_step"] + 1,
            staleness_tolerant=cfg.get("policy_surrogate", "ppo") in ("ppo_with_target", "decoupled"),
        )
    except (TypeError, ValueError):
        return False
    return True


@pytest.mark.replay_buffer
@pytest.mark.parametrize("changes,accepted", [
    ({}, True),
    ({"window_mode": "trailing", "capacity_slots": 8}, False),
    ({"window_mode": "trailing", "capacity_slots": 12}, True),
    ({"window_mode": "logical", "capacity_slots": 4}, False),
    ({"window_mode": "logical", "capacity_slots": 8}, True),
    ({"window_mode": "logical", "rollout_horizon": 1, "capacity_slots": 12}, False),
    ({"window_mode": "logical", "rollout_horizon": 1, "capacity_slots": 16}, True),
    ({"window_mode": "logical", "rollout_horizon": 1, "min_complete_slots": 1}, False),
    ({"min_complete_slots": 0}, False),
    ({"min_complete_slots": 32}, True),
    ({"min_complete_slots": 33}, False),
    ({"learner_gpus": 2, "min_complete_slots": 16}, True),
    ({"learner_gpus": 2, "min_complete_slots": 17}, False),
    ({"flow_control": "ReplayRatio", "flow_control_params": {"target": 1, "tolerance_rounds": 1},
      "min_complete_slots": 8}, False),
    ({"flow_control": "ReplayRatio", "flow_control_params": {"target": 2, "tolerance_rounds": 1},
      "min_complete_slots": 8}, True),
    ({"sampling": "PrioritizedWindows", "sampling_params": {"alpha": 0}}, False),
    ({"sampling": "PrioritizedWindows", "sampling_params": {"alpha": 0.6}}, True),
    ({"flow_control": "MinFreshFraction", "flow_control_params": {"fraction": 2}}, False),
    ({"flow_control": "MinFreshFraction", "flow_control_params": {"fraction": 0.25}}, True),
    ({"flow_control": "ReplayRatio", "flow_control_params": {"target": 0, "tolerance_rounds": 1}}, False),
    ({"flow_control": "ReplayRatio", "flow_control_params": {"target": 1, "tolerance_rounds": 0.5}}, False),
])
def test_visualizer_matches_runtime_window_validation(changes, accepted):
    cfg = {**_WINDOW, **changes}
    assert _runtime_accepts(cfg) is accepted
    assert _sim_accepts(cfg) is accepted


@pytest.mark.replay_buffer
@pytest.mark.parametrize("surrogate", ["ppo", "ppo_with_target", "decoupled"])
@pytest.mark.parametrize("paced", [False, True])
def test_visualizer_derives_ppo_replay_legality_from_the_surrogate(surrogate, paced):
    cfg = {**_WINDOW, "granularity": "slot", "sampling": "UniformReplay",
           "policy_surrogate": surrogate, "learner_batch_slots": 4}
    del cfg["min_complete_slots"]
    if paced:
        cfg.update(flow_control="ReplayRatio", flow_control_params={"target": 1, "tolerance_rounds": 1})
    accepted = paced or surrogate != "ppo"
    assert _runtime_accepts(cfg) is accepted
    assert _sim_accepts(cfg) is accepted


@pytest.mark.replay_buffer
@pytest.mark.parametrize("prefix,experiment,task_config", [
    ("ant.py (", "ant.py", "ant/dex_rl_ppo_cfg.yaml"),
    ("Shadow Hand SAC · logical (", "shadow_hand_sac.py", "shadow_hand_ff/dex_rl_sac_cfg.yaml"),
    ("Shadow Hand SAC · trailing (", "shadow_hand_sac_trailing.py", "shadow_hand_ff/dex_rl_sac_cfg.yaml"),
])
def test_named_presets_match_shipped_experiment_settings(prefix, experiment, task_config):
    from dex_rl.algos.registry import get_algorithm_class
    from dex_rl.core.plugin import normalize_block
    from dex_rl.utils.dex_rl_cfg import load_dex_rl_cfg

    from dex_scale.cluster.helpers import load_config
    from dex_scale.replay_buffers import BufferConfig

    result = subprocess.run(
        ["node", "-e", "const {PRESETS,PARAM_DEFAULTS}=require('./sim.js'); "
         "console.log(JSON.stringify(Object.fromEntries(Object.entries(PRESETS).map("
         "([name,cfg])=>[name,{...PARAM_DEFAULTS,...cfg}]))))"],
        cwd=SIM, capture_output=True, text=True, check=True)
    matches = [cfg for name, cfg in json.loads(result.stdout).items() if name.startswith(prefix)]
    assert len(matches) == 1, prefix
    preset = matches[0]
    experiment_cfg = load_config(str(SIM.parents[1] / "experiments" / "configs" / experiment))
    node = experiment_cfg.get_per_node(0)
    yaml_path = config_root() / task_config
    cfg = load_dex_rl_cfg(config_path=str(yaml_path), extra_args=experiment_cfg.build_task_args_list())
    assert cfg is not None
    expected = {
        "rollout_gpus": len(node.rollout_gpus), "learner_gpus": len(node.learner_gpus),
        "envs_per_rollout": node.envs_per_rollout, "capacity_slots": node.capacity_slots,
        "learner_read": node.replay_buffer["learner_read"],
        "claim_locality": BufferConfig.from_dict(node.buffer_args).claim_locality,
        "stale_timeout_s": node.replay_buffer["stale_timeout_s"],
        "rollout_horizon": cfg["rollout_horizon"],
        "window_mode": cfg.get("buffer", {}).get("window_mode", "default"),
    }
    algorithm = cfg["algo_cfg"]
    # The shipped configs state only what differs from the algorithm's REPLAY_DEFAULTS.
    replay = get_algorithm_class(experiment_cfg.task_args.get("algorithm", "ppo")).resolve_replay_config(
        algorithm.get("replay"))
    for key in ("sampling", "retention", "flow_control"):
        expected[key] = normalize_block(replay[key], f"algo_cfg.replay.{key}")["type"]
    if node.learner_batch_slots is None:
        expected.update(granularity="window", min_complete_slots=replay["min_complete_slots"],
                        batch_size=algorithm["batch_size"], n_step=algorithm["n_step"])
    else:
        expected.update(granularity="slot", learner_batch_slots=node.learner_batch_slots,
                        policy_surrogate=algorithm["policy_surrogate"])
    assert {key: preset[key] for key in expected} == expected


@pytest.mark.slow          # ~20 s of node; run directly with `node tools/dex_scale_data_viz/test.cjs`
# 40-52 s locally and 2-3x that on a loaded 4-CPU runner, so the 120 s suite ceiling would trip
# it wherever pytest-timeout IS loaded. Inert in test:mr, which does not load the plugin at all.
@pytest.mark.timeout(300)
def test_sim_laws_pass():
    result = subprocess.run(["node", "test.cjs"], cwd=SIM, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout[-2000:]
