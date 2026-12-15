# Copyright (c) 2025, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# This work is made available under the NVIDIA License. See the LICENSE file in the
# repository root for its terms.

"""Metrics file utilities for DexScale dashboards."""

from __future__ import annotations

import json
import math
import os
import time
from numbers import Real


def write_metrics_file(
    logdir: str,
    run_name: str,
    iteration: int,
    max_iterations: int,
    metrics: dict[str, float],
    wandb_url: str | None = None,
):
    """Write latest metrics to a JSON file for dashboard consumption.

    File: ``logdir/run_name/metrics.json``
    Overwritten each iteration — single small file, no accumulation.
    Absent reward retains the last observation and its age; non-finite observations
    set ``reward_nonfinite`` with a null reward instead of hiding divergence.
    Uses atomic write (tmp + rename) to avoid partial reads.
    """
    try:
        metrics_path = os.path.join(logdir, run_name, "metrics.json")
        os.makedirs(os.path.dirname(metrics_path), exist_ok=True)

        # Preserve start_time across iterations — used by dashboards to
        # compute wall-clock-based ETA (elapsed / progress). Without
        # preservation each write would reset start_time and the ETA
        # would always read as "0 seconds elapsed".
        previous = {}
        try:
            with open(metrics_path) as f:
                previous = json.load(f)
        except (FileNotFoundError, json.JSONDecodeError):
            pass
        now = time.time()
        start_time = previous.get("start_time") or now
        # No episode may finish this update. Retain the last observed value for
        # display, with its age; training and best-checkpoint metrics stay fresh-only.
        reward = metrics.get("episode_reward", metrics.get("Env/ep_rew_mean"))
        reward_iteration = reward_timestamp = None
        reward_nonfinite = False
        if isinstance(reward, Real) and not isinstance(reward, bool):
            reward_nonfinite = not math.isfinite(reward)
            reward = None if reward_nonfinite else float(reward)
            reward_iteration, reward_timestamp = iteration, now
        elif "episode_reward" not in metrics and "Env/ep_rew_mean" not in metrics and previous.get("iteration", -1) <= iteration:
            reward = previous.get("reward")
            reward_nonfinite = previous.get("reward_nonfinite", False)
            reward_iteration = previous.get("reward_iteration")
            reward_timestamp = previous.get("reward_timestamp")
        else:
            reward = None

        # Best/<tag> = CheckpointManager.best_scores per-bucket high-water marks.
        best_scores = {k[len("Best/"):]: v for k, v in metrics.items()
                       if k.startswith("Best/")}
        data = {
            "iteration": iteration,
            "max_iterations": max_iterations or 0,
            "progress": round(iteration / max(max_iterations or 1, 1), 4),
            "reward": reward,
            "reward_nonfinite": reward_nonfinite,
            "reward_iteration": reward_iteration,
            "reward_timestamp": reward_timestamp,
            "fps": (metrics.get("Perf/learner_fps") or metrics.get("fps_total")
                    or metrics.get("Perf/fps_total", 0)),
            "fps_rollout": metrics.get("fps_rollout") or metrics.get("Perf/fps_rollout", 0),
            "env_steps": metrics.get("env_steps") or metrics.get("Perf/env_steps", 0),
            "best_scores": best_scores,
            # Already-host scalar metrics only: do not extract CUDA tensors for
            # the dashboard. Each write replaces this snapshot, including {}.
            "adr": {
                key: float(value) for key, value in metrics.items()
                if key.startswith("Info/")
                and key.rsplit("/", 1)[-1] in {"adr", "adr_level", "adr_num_increments"}
                and isinstance(value, Real) and not isinstance(value, bool)
                and math.isfinite(value)
            },
            "start_time": start_time,
            "timestamp": now,
            "wandb_url": wandb_url,
        }

        tmp = metrics_path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(data, f)
        os.replace(tmp, metrics_path)
    except Exception:
        pass
