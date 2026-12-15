"""Expose the orchestrator's one-hot ``task_id`` on a ``TrainingEnv``.

Active whenever the multi-task orchestrator passes ``max_num_tasks`` / ``task_index`` to the rollout. The environment is built from the obs groups WITHOUT the key (its observation graph is sized from them and
must never be asked for a host tensor); the wrapper re-declares the full groups and patches the declared spaces so dex-rl's
``EnvInfo`` probes report the key. The policy YAML decides whether to consume it (``task_id`` in ``obs_groups.obs``).
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch
from dex_rl.core.vec_env import CameraObservationCadence, PolicyObservationCadence, SelectiveObservationCadence
from dex_rl.utils.checkpoint import EXTRA_STATE_KEY

from dex_scale.utils.task_id import TASK_ID_KEY, task_id_one_hot, task_id_space, validate_task_slots


def env_obs_groups(obs_groups: Mapping[str, Any] | None, key: str = TASK_ID_KEY):
    """The declared groups without the host key (policy ``obs`` and critic ``states``), for building the env."""
    if not obs_groups or not any(key in (keys or []) for keys in obs_groups.values()):
        return obs_groups
    return {group: [k for k in keys if k != key] for group, keys in obs_groups.items()}


def evaluation_task_config(checkpoint: str, run_cfg: Mapping[str, Any], task: str) -> dict[str, int]:
    """Recover the trained task slot and reserved one-hot width for checkpoint playback.

    Only host-conditioned policies need this metadata. Tensor storage stays memory-mapped
    and on the meta device: this read never materializes training/optimizer tensors.
    Like PolicyPlayer's loader, the checkpoint must come from a trusted source.
    """
    groups = run_cfg.get("obs_groups") or {}
    # Playback loads only the actor. A critic-only code is stripped from the
    # environment groups below, but requires no wrapper or checkpoint metadata.
    if TASK_ID_KEY not in (groups.get("obs") or []):
        return {}
    shape = ((run_cfg.get("policy") or {}).get("obs_specs") or {}).get(TASK_ID_KEY, {}).get("shape")
    if (
        not isinstance(shape, (list, tuple))
        or len(shape) != 1
        or isinstance(shape[0], bool)
        or not isinstance(shape[0], int)
        or shape[0] <= 0
    ):
        raise ValueError("playback requires a resolved policy.obs_specs.task_id.shape=[width] in dex_rl_exp.yaml")
    state = torch.load(checkpoint, map_location="meta", mmap=True, weights_only=False)
    slots = (state.get(EXTRA_STATE_KEY) or {}).get("task_slots")
    if not isinstance(slots, dict) or not slots:
        raise ValueError(
            "task-conditioned playback requires the checkpoint's saved extra_state.task_slots; "
            "the task index cannot be inferred safely from the task name or checkpoint weights"
        )
    if task not in slots:
        raise ValueError(
            f"Task {task!r} has no saved checkpoint slot. Tasks admitted after launch are not "
            "recorded in this launch-time map and cannot be played safely; declare the task in "
            "task_slots at launch and use a checkpoint containing that declaration. "
            f"Saved task_slots={slots}"
        )
    width = validate_task_slots(slots, [task], max_num_tasks=shape[0])
    return {"task_index": slots[task], "max_num_tasks": width}


def _num_envs(env) -> int:
    """Isaac Lab's ``num_envs`` lives on the unwrapped env; gymnasium's OrderEnforcing/PassiveEnvChecker wrappers
    between it and TrainingEnv do not forward arbitrary attributes."""
    for candidate in (getattr(env, "unwrapped", None), env):
        n = getattr(candidate, "num_envs", None) if candidate is not None else None
        if n is not None:
            return int(n)
    raise AttributeError("TaskIDGymEnvWrapper: the environment exposes no num_envs (checked env.unwrapped and env)")


def wrap_task_id(
    env, obs_groups: Mapping[str, Any] | None, config: Mapping[str, Any], *, device: str, worker_id: Any = None
):
    """Wrap ``env`` when the orchestrator runs multi-task (``max_num_tasks > 0``); otherwise return ``env``."""
    max_num_tasks = int(config.get("max_num_tasks") or 0)
    task_index = config.get("task_index", -1)
    if max_num_tasks <= 0 or task_index is None or int(task_index) < 0:
        return env
    wrapped = TaskIDGymEnvWrapper(env, int(task_index), max_num_tasks, device=device, obs_groups=obs_groups)
    print(
        f"[Rollout {worker_id}] Multi-task: TaskIDGymEnvWrapper active (task_index={task_index}, max_num_tasks={max_num_tasks})"
    )
    return wrapped


class TaskIDGymEnvWrapper:
    """``TrainingEnv`` plus the constant ``task_id`` one-hot; everything else forwards to the wrapped env."""

    def __init__(
        self,
        env,
        task_index: int,
        max_num_tasks: int,
        *,
        device: str,
        obs_groups: Mapping[str, Any] | None = None,
        key: str = TASK_ID_KEY,
    ):
        self.env = env
        # Runtime protocols inspect concrete attributes, not __getattr__ delegation.
        # Preserve optional cadence for the executor and evaluation's camera windows.
        if isinstance(env, PolicyObservationCadence):
            self.request_policy_observation = env.request_policy_observation
        if isinstance(env, SelectiveObservationCadence):
            self.request_observation_keys = self._request_observation_keys
        if isinstance(env, CameraObservationCadence):
            self.request_camera_observation = env.request_camera_observation
        self.key = key
        self.task_index = task_index
        self.max_num_tasks = max_num_tasks
        self._task_id = task_id_one_hot(task_index, max_num_tasks, _num_envs(env), device)
        groups = obs_groups if obs_groups is not None else getattr(env, "obs_groups", None)
        self.obs_groups = {g: list(k) for g, k in groups.items()} if groups else None
        states = list((self.obs_groups or {}).get("states") or [])
        # The critic concat is built by TrainingEnv from env keys in ``states`` order; the host appends its one-hot
        # at the end, so a declared critic task_id must be the last critic key.
        self._critic_task_id = key in states
        if self._critic_task_id and states[-1] != key:
            raise ValueError(f"{key!r} must be the last entry of obs_groups.states (got {states})")
        siblings = [k for k in ((self.obs_groups or {}).get("obs") or []) if k != key]
        self._declare_in_spaces(env, siblings, key, max_num_tasks)

    def _request_observation_keys(self, keys: tuple[str, ...], *, camera: bool) -> None:
        """Consume the host's constant identity: it is not a declared native env key."""
        # Preserve the input tuple without allocating when no host key needs removal.
        if self.key in keys:
            keys = tuple(key for key in keys if key != self.key)
        self.env.request_observation_keys(keys, camera=camera)

    @staticmethod
    def _declare_in_spaces(env, siblings, key, max_num_tasks) -> None:
        unwrapped = getattr(env, "unwrapped", env)
        seen: set = set()
        for space in (
            getattr(unwrapped, "single_observation_space", None),
            getattr(unwrapped, "observation_space", None),
            getattr(env, "observation_space", None),
        ):
            if space is None or id(space) in seen or not hasattr(space, "spaces"):
                continue
            seen.add(id(space))
            inner = space.spaces.get("policy")
            target = inner if inner is not None and hasattr(inner, "spaces") else space
            if key in target.spaces:
                continue
            sibling = next((k for k in siblings if k in target.spaces), None)
            if sibling is None:  # no declared policy key here: patch only if the Dict holds per-key Boxes already
                sibling = next((k for k, sp in target.spaces.items() if hasattr(sp, "shape") and sp.shape), None)
            if sibling is None:
                continue
            # Keep the sibling's batch convention: per-env spaces get (max_num_tasks,), batched ones (N, max_num_tasks).
            target.spaces[key] = task_id_space(max_num_tasks, tuple(target.spaces[sibling].shape)[:-1])

    def __getattr__(self, name):
        # The bare split lacks the one-hot; readers must use the wrapped critic observation.
        if name == "_critic_obs":
            raise AttributeError("read TaskIDGymEnvWrapper.critic_obs, not the wrapped env's private _critic_obs")
        return getattr(self.env, name)

    @property
    def critic_obs(self):
        critic = self.env.critic_obs
        if not self._critic_task_id or critic is None:
            return critic
        return torch.cat((critic, self._task_id.to(critic.dtype)), dim=-1)

    def _inject(self, obs):
        if isinstance(obs, dict):
            obs[self.key] = self._task_id
        return obs

    def _inject_final(self, info):
        final = info.get("final_obs") if isinstance(info, dict) else None
        if isinstance(final, dict):
            info = {**info, "final_obs": {**final, self.key: self._task_id}}
        return info

    def reset(self):
        obs, info = self.env.reset()
        return self._inject(obs), info

    def step(self, actions):
        obs, reward, terminated, truncated, info = self.env.step(actions)
        return self._inject(obs), reward, terminated, truncated, self._inject_final(info)
