"""Single-GPU Ant PPO startup check; twenty updates do not establish convergence."""

from dex_scale.cluster.config import ExperimentConfig, NodeConfig

config = ExperimentConfig(
    name="ant_quickstart",
    tasks=["Isaac-Ant-Direct"],
    learner="dex_rl",
    rollout="dex_rl",
    seed=42,
    per_node=NodeConfig(
        rollout_gpus=["cuda:0"],
        learner_gpus=["cuda:0"],
        envs_per_rollout=1024,
        physics="isaacsim_physx",
        replay_buffer={"capacity_slots": 2048, "learner_read": "zero_copy"},
        learner_batch_slots=1024,
        learner_inference_policy="frozen",
        rollout_policy_sync_strategy="copy",
    ),
    task_args={
        "algorithm": "ppo",
        "rollout_horizon": 16,
        "algo_cfg.num_updates": 20,
        "algo_cfg.minibatch_size": 8192,
    },
    wandb=None,
)
