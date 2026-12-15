"""Shipped experiment configs state only the replay rules that differ from the algorithm's table.

dex-rl's algorithms own their replay defaults (``REPLAY_DEFAULTS`` / ``PLANNER_DEFAULT``)
and write the resolved block back into ``algo_cfg``. A ``task_args`` token equal to what
the algorithm resolves without it is a restatement, which dex-rl's own configs no longer
carry; this sweep keeps dex-scale's configs to the same rule.
"""
import glob
import pathlib

import pytest

from dex_scale.cluster.helpers import load_config

pytestmark = [pytest.mark.replay_buffer]

REPO = pathlib.Path(__file__).resolve().parents[1]
CONFIG_FILES = sorted(
    str(pathlib.Path(path).relative_to(REPO))
    for pattern in ("experiments/configs/*.py",)
    for path in glob.glob(str(REPO / pattern))
    if pathlib.Path(path).name != "__init__.py"
)
REPLAY_PREFIX = "algo_cfg.replay."


def restated_tokens(task_args: dict) -> list[str]:
    """The ``algo_cfg.replay.*`` / ``algo_cfg.planner`` tokens whose algorithm resolves
    the same value without them. ``min_complete_slots`` has no default and never counts."""
    from dex_rl.algos.registry import get_algorithm_class
    from dex_rl.core.plugin import normalize_block

    cls = get_algorithm_class(task_args.get("algorithm", "ppo"))
    replay = {k[len(REPLAY_PREFIX):]: v for k, v in task_args.items() if k.startswith(REPLAY_PREFIX)}
    restated = []
    for key, value in replay.items():
        if key == "min_complete_slots":
            continue
        without = cls.resolve_replay_config({k: v for k, v in replay.items() if k != key})
        if normalize_block(without.get(key), key) == normalize_block(value, key):
            restated.append(REPLAY_PREFIX + key)
    planner = task_args.get("algo_cfg.planner")
    if planner is not None and normalize_block(planner, "planner") == normalize_block(cls.PLANNER_DEFAULT, "planner"):
        restated.append("algo_cfg.planner")
    return restated


def test_the_sweep_tells_a_restatement_from_a_choice():
    ppo = {"algorithm": "ppo", "algo_cfg.replay.sampling": "OldestFirst",
           "algo_cfg.replay.retention": "FreeAfterUse", "algo_cfg.planner": "EpochPermutation"}
    assert restated_tokens(ppo) == ["algo_cfg.replay.sampling", "algo_cfg.replay.retention", "algo_cfg.planner"]
    # The sampling default follows the retention rule: spelled under a retaining rule it is still a restatement.
    assert restated_tokens({"algorithm": "ppo", "algo_cfg.replay.retention": "RecycleOldest",
                            "algo_cfg.replay.sampling": "LeastTrainedFirst"}) == ["algo_cfg.replay.sampling"]
    assert restated_tokens({"algorithm": "ppo", "algo_cfg.replay.retention": "KeepKUses(k=2)",
                            "algo_cfg.replay.sampling": "OldestFirst"}) == []
    assert restated_tokens({"algorithm": "sac", "algo_cfg.replay.min_complete_slots": 64,
                            "algo_cfg.replay.flow_control": {"type": "ReplayRatio", "target": 1.0,
                                                             "tolerance_rounds": 1}}) == []
    assert restated_tokens({"algorithm": "td3", "algo_cfg.replay.flow_control": {"type": "NoFlowControl"}}) == \
        ["algo_cfg.replay.flow_control"]


@pytest.mark.parametrize("config_file", CONFIG_FILES)
def test_shipped_config_states_only_what_differs_from_the_algorithm(config_file):
    config = load_config(str(REPO / config_file))
    if config.learner != "dex_rl":
        assert not [k for k in config.task_args if k.startswith("algo_cfg.")], config_file
        return
    assert restated_tokens(config.task_args) == [], f"{config_file} restates the algorithm's defaults"
    for task, per_task in (config.per_task_args or {}).items():
        assert restated_tokens({**config.task_args, **per_task}) == [], f"{config_file} [{task}]"
