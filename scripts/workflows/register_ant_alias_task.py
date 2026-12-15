"""Register ``Isaac-Ant-Direct-Alias``: the Ant direct task under a second name.

Test-bed helper for admitting a task on the go (``dex_scale rollout add --task
Isaac-Ant-Direct-Alias``): the same environment and dex-rl config as
``Isaac-Ant-Direct`` (identical observation and action spaces), so a multi-task
run with a reserved task slot can exercise task admission, the task one-hot and
per-task metrics without a second simulator asset.
"""
import gymnasium as gym
import isaaclab_tasks  # noqa: F401  (registers Isaac-Ant-Direct)
from dex_rl.task_configs import register_task_configs

register_task_configs()  # attaches dex_rl_entry_point_cfg to the registered Isaac tasks
if "Isaac-Ant-Direct-Alias" not in gym.registry:
    spec = gym.spec("Isaac-Ant-Direct")
    gym.register(
        id="Isaac-Ant-Direct-Alias",
        entry_point=spec.entry_point,
        disable_env_checker=True,
        kwargs=dict(spec.kwargs or {}),
    )
