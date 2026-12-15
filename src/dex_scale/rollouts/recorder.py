"""Dormant clip recorder: a dex_rl rollout variant that records instead of collecting.

Runs on a dedicated worker slot with a few envs. It builds the same environment and
policy as a collector and attaches to the learner's policy manager like one, but never
attaches to replay storage, never shares env info and never writes a transition. It
sleeps until the published policy version advances by ``recorder_every_versions`` or an
on-demand request lands under ``<run_dir>/eval/record_requests``, then runs a
deterministic segment with Isaac Lab's video recorder attached, appends a clip record
to ``eval/eval.json`` and logs the clip into the training W&B run.

The policy copy is private (``rollout_policy_sync_strategy`` is forced to ``copy``):
an aliased policy would tear while the learner updates it mid-clip.
"""

from __future__ import annotations

import sys
import time
import traceback
import uuid
from pathlib import Path
from typing import Any

import torch

from dex_scale.rollouts.dex_rl import DexRLRollout
from dex_scale.rollouts import register_rollout
from dex_scale.lifecycle.learner_session import ExperimentStopped
from dex_scale.utils import eval_records
from dex_scale.utils.eval_wandb import TrainingRunAttachment
from dex_scale.utils.paths import run_dir as resolve_run_dir
from dex_scale.utils.record_requests import clip_due, park_failed_request, requests_dir, take_record_request
from dex_scale.utils.video_clips import attach_video_recorder, detach_video_recorder, render_fps


class LearnerRetired(RuntimeError):
    """The attached learner generation is no longer ready; reattach to the next one."""


@register_rollout("dex_rl_recorder")
class DexRLRecorder(DexRLRollout):
    """See module docstring."""

    def __init__(self, config: dict[str, Any]) -> None:
        config = dict(config)
        config["rollout_policy_sync_strategy"] = "copy"
        super().__init__(config)
        source = config.get("recorder_video_source")
        if not source:
            raise ValueError("dex_rl_recorder requires recorder_video_source (Isaac Lab VideoRecorderCfg.source)")
        self.video_source: str = source
        self.video_length = int(config.get("recorder_video_length", 300))
        self.every_versions = int(config.get("recorder_every_versions", 100))
        self.poll_interval_s = float(config.get("recorder_poll_s", 2.0))
        for name, value in (
            ("recorder_video_length", self.video_length),
            ("recorder_every_versions", self.every_versions),
        ):
            if value <= 0:
                raise ValueError(f"{name} must be positive, got {value}")
        self.run_dir = Path(resolve_run_dir(config))
        self._last_recorded_version: int | None = None
        self._wandb: TrainingRunAttachment | None = None
        self.clips_recorded = 0

    # ------------------------------------------------------------------ setup

    def setup(self) -> None:
        """Env and policy like a collector; no env-info publication, no storage."""
        self._apply_config_overrides()
        self.env = self._create_environment()
        self.policy = self.create_policy_wrapper()
        self.connect_learner(timeout=self.config.get("metadata_timeout", 900.0))
        self._write_heartbeat(time.time())
        self._dispatch_hooks_setup_complete()

    def get_networks_for_sharing(self) -> dict[str, torch.nn.Module]:
        """Only the actor; a recorder has no use for the learner's critic networks."""
        return {}

    def connect_learner(self, *, timeout: float | None = None) -> None:
        """Attach to the policy manager of the next ready learner generation."""
        if self._session is None:
            raise ValueError("buffer_name is required to locate the learner's policy manager")
        started = last_heartbeat = time.monotonic()
        while True:
            with self._session.attach(after=self._connection_generation) as endpoint:
                if endpoint is not None:
                    self.policy_manager = self._connect_to_policy()
                    self.policy_manager.load_policy(force=True)
                    self._initial_policy_version = self.policy_manager.current_version
                    self._last_recorded_version = None  # version counters restart with each allocation
                    self.on_learner_connected()
                    self._connection_generation = endpoint.generation
                    print(
                        f"[Recorder {self.worker_id}] attached to learner generation "
                        f"{endpoint.generation[:8]} at policy v{self._initial_policy_version}"
                    )
                    return
            now = time.monotonic()
            if timeout is not None and now - started >= timeout:
                raise TimeoutError("timed out waiting for a ready learner allocation")
            if now - last_heartbeat >= 10.0:
                self._write_heartbeat(time.time())
                last_heartbeat = now
            time.sleep(0.1)

    def check_connection(self) -> None:
        endpoint = self._session.read()
        if endpoint is not None and endpoint.state == "stopped":
            raise ExperimentStopped("experiment stopped")
        if endpoint is None or endpoint.generation != self._connection_generation or endpoint.state != "ready":
            raise LearnerRetired("learner generation retired")

    def disconnect_learner(self) -> None:
        if self.policy_manager is not None:
            self.policy_manager.close()
            self.policy_manager = None

    # ------------------------------------------------------------------ loop

    def run(self) -> None:
        from dex_scale.utils.hang_debug import install as install_hang_debug

        install_hang_debug()

        print(
            f"[Recorder {self.worker_id}] dormant: clip every {self.every_versions} policy versions, "
            f"source={self.video_source}, {self.video_length} steps, requests in {requests_dir(self.run_dir)}"
        )
        last_heartbeat = time.time()
        try:
            while not self.should_stop():
                try:
                    self.check_connection()
                    self.sync_policy_if_updated()
                    version = self.policy_manager.current_version
                    request = take_record_request(self.run_dir)
                    if request is not None or clip_due(version, self._last_recorded_version, self.every_versions):
                        try:
                            self.record_clip(version, request=request)
                        except (LearnerRetired, ExperimentStopped):
                            raise
                        except Exception:
                            # One bad clip must not end the dormant recorder; the operator's
                            # request is kept with the error instead of vanishing.
                            traceback.print_exc()
                            if request is not None:
                                parked = park_failed_request(self.run_dir, request, sys.exc_info()[1])
                                print(f"[Recorder {self.worker_id}] clip failed; request kept at {parked}")
                            self._last_recorded_version = version
                        continue
                except LearnerRetired:
                    print(f"[Recorder {self.worker_id}] learner retiring; waiting for its replacement")
                    self.disconnect_learner()
                    self.connect_learner()
                    continue
                now = time.time()
                if now - last_heartbeat >= 10.0:
                    self._write_heartbeat(now)
                    last_heartbeat = now
                time.sleep(self.poll_interval_s)
        except ExperimentStopped:
            print(f"[Recorder {self.worker_id}] experiment stopped")

    def record_clip(self, version: int, *, request: dict[str, Any] | None = None) -> eval_records.EvalRecord:
        """One deterministic segment of ``video_length`` steps with the recorder attached."""
        from dex_rl.utils.evaluation import EvaluationRunner
        from dex_rl.utils.normalization import obs_clip_from_cfg
        from dex_rl.utils.policy_runtime import PolicyRuntime

        video_length = int((request or {}).get("video_length") or self.video_length)
        record_id = f"clip_v{version}_{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        num_envs = int(self.config["envs_per_rollout"])
        clips_dir = eval_records.clips_dir(self.run_dir)
        recorder = attach_video_recorder(
            self.env,
            source=self.video_source,
            output_dir=clips_dir,
            video_length=video_length,
            prefix=record_id,
        )
        started = time.time()
        try:
            runtime = PolicyRuntime(
                self.policy,
                device=str(self.device),
                num_envs=num_envs,
                clip_observations=obs_clip_from_cfg(self._cfg.get("algo_cfg") or {}),
                clip_actions=self._cfg.get("clip_actions"),
            )
            result = EvaluationRunner(runtime, self.env, num_envs=num_envs, device=str(self.device)).run(
                max_env_steps=video_length * num_envs,
            )
        finally:
            detach_video_recorder(self.env, recorder)
            self.rollout_policy.reset(torch.ones(num_envs, dtype=torch.bool, device=self.device))

        clip_paths = sorted(clips_dir.glob(f"{record_id}_*.mp4"))
        n = len(result.episode_returns)
        record = eval_records.EvalRecord(
            record_id=record_id,
            checkpoint="",
            iteration=None,
            task=self.task,
            num_envs=num_envs,
            num_episodes=n,
            env_steps=result.env_steps,
            elapsed_s=result.elapsed_seconds,
            ep_rew_mean=sum(result.episode_returns) / n if n else None,
            ep_len_mean=sum(result.episode_lengths) / n if n else None,
            info_means={k: float(v) for k, v in result.info_means.items()},
            success_key=None,
            success_rate=None,
            clips=[p.name for p in clip_paths],
            wandb_logged=False,
            kind="clip",
            policy_version=version,
            worker={"pid": self.worker_id, "device": str(self.device), "request": (request or {}).get("request_file")},
        )
        if self.config.get("recorder_wandb", True):
            try:
                if self._wandb is None:
                    self._wandb = TrainingRunAttachment.from_run_dir(self.run_dir)
                if self._wandb is not None:
                    self._wandb.log({"Eval/policy_version": version}, clip_paths, fps=render_fps(self.env))
                    record.wandb_logged = True
            except Exception as exc:  # the clip exists on disk; W&B is best effort
                print(f"[Recorder {self.worker_id}] ⚠️  W&B logging failed: {exc!r}")
        eval_records.append_eval_record(self.run_dir, record)
        self._last_recorded_version = version
        self.clips_recorded += 1
        print(
            f"[Recorder {self.worker_id}] ● clip {record_id}: {len(clip_paths)} file(s), "
            f"{result.env_steps} env steps in {time.time() - started:.1f}s" + (" (on demand)" if request else "")
        )
        return record

    # ------------------------------------------------------------------ teardown

    def on_shutdown(self) -> None:
        if self._wandb is not None:
            try:
                self._wandb.close()
            finally:
                self._wandb = None
        super().on_shutdown()
