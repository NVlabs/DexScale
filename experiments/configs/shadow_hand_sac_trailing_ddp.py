"""Two learner shards with collector-filled tails and shared NCCL updates."""

from dataclasses import replace
from pathlib import Path

from dex_scale.cluster.helpers import load_config

config = load_config(str(Path(__file__).with_name("shadow_hand_sac_trailing.py"))).model_copy(deep=True)
config.name = "shadow_hand_sac_trailing_ddp"
# dex-rl explicitly requires eager execution for distributed off-policy updates.
config.task_args["algo_cfg.compile_mode"] = "null"
config.per_node = [
    replace(
        node,
        learner_gpus=["cuda:0", "cuda:1"],
        # Same per-shard capacity as the single-learner config.
        replay_buffer={**node.replay_buffer, "capacity_slots": 1048576},
        rollout_policy_sync_strategy="copy",
    )
    for node in config.per_node
]
