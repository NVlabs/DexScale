# Copyright (c) 2025, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# This work is made available under the NVIDIA License. See the LICENSE file in the
# repository root for its terms.

"""Attach Isaac Lab's native step-driven video recorder to an already-built env.

``DirectRLEnv`` steps and closes every entry of ``self.video_recorders``; appending
one after construction records without mutating the env cfg dex-rl built. Clips are
written as ``<output_dir>/<prefix>_<index>.mp4`` once ``video_length`` steps elapse
or the recorder is closed.
"""

from __future__ import annotations

from pathlib import Path


def base_env(env):
    """Isaac Lab env under dex-rl's ``TrainingEnv`` and the gym wrappers."""
    inner = getattr(env, "env", env)
    return getattr(inner, "unwrapped", inner)


def attach_video_recorder(env, *, source: str, output_dir: Path, video_length: int, prefix: str):
    from isaaclab.envs.utils.video_recorder import VideoRecorder
    from isaaclab.envs.utils.video_recorder_cfg import VideoRecorderCfg

    base = base_env(env)
    if not hasattr(base, "video_recorders"):
        raise RuntimeError(f"{type(base).__name__} has no video_recorders; Isaac Lab 3 native recording required")
    output_dir.mkdir(parents=True, exist_ok=True)
    cfg = VideoRecorderCfg(
        source=source,
        output_dir=str(output_dir),
        video_length=video_length,
        video_interval=0,
        output_filename_prefix=prefix,
    )
    recorder = VideoRecorder(cfg, base)
    base.video_recorders.append(recorder)
    return recorder


def detach_video_recorder(env, recorder) -> None:
    """Flush the clip and stop the env from stepping the recorder on later segments."""
    recorder.close()
    recorders = getattr(base_env(env), "video_recorders", None)
    if recorders is not None and recorder in recorders:
        recorders.remove(recorder)


def render_fps(env) -> int:
    base = base_env(env)
    fps = (getattr(base, "metadata", None) or {}).get("render_fps")
    if fps:
        return int(fps)
    step_dt = getattr(base, "step_dt", None)
    return int(round(1.0 / step_dt)) if step_dt else 30
