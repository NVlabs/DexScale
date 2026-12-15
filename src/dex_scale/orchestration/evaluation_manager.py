# Copyright (c) 2025, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# This work is made available under the NVIDIA License. See the LICENSE file in the
# repository root for its terms.

"""Schedule and submit policy evaluations for one running experiment.

dex-rl owns *what* an evaluation is (``EvaluationRunner``, the deterministic
``PolicyRuntime``, the ``Eval/*`` metric names). This module owns *where and
when* one runs: which idle worker, which checkpoint, at what checkpoint cadence,
and how the result reaches the run directory that ``/server/state`` reads.

One evaluator per experiment, not per node: every DDP rank holds the same
weights and only rank 0 writes checkpoints, so a second evaluator per node
would repeat the measurement while occupying a worker. The policy comes from
the newest periodic checkpoint rather than a live IPC attach, so the evaluator
never joins the learner's connection count or throttles frozen-policy
publishes. See ``docs/evaluation_service_design.md``.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from dex_scale.utils import eval_records

_VIDEO_SOURCE_KINDS = ("visualizer", "sensor")
_DEX_RL_AGENT_PREFIX = "dex_rl"


@dataclass(frozen=True)
class EvaluationSettings:
    """Experiment-level evaluation knobs; travels as one JSON CLI arg."""

    every_checkpoints: int = 1
    num_envs: int = 64
    num_episodes: int = 64
    gpu: str | None = None
    video_source: str | None = None
    video_length: int = 200
    success_key: str | None = None
    wandb: bool = True
    inflight_timeout_s: float = 3600.0
    #: Use the node's recorder-role worker (``serve --recorder GPU:IDX``) for clips.
    recorder: bool = False
    recorder_envs: int = 4
    recorder_every_versions: int = 100
    recorder_video_source: str | None = None
    recorder_video_length: int = 300

    def __post_init__(self) -> None:
        for name in ("every_checkpoints", "num_envs", "num_episodes", "video_length"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"evaluation.{name} must be a positive integer, got {value!r}")
        if self.inflight_timeout_s <= 0:
            raise ValueError(f"evaluation.inflight_timeout_s must be positive, got {self.inflight_timeout_s!r}")
        for name in ("video_source", "recorder_video_source"):
            source = getattr(self, name)
            if source is not None and source.split(":", 1)[0] not in _VIDEO_SOURCE_KINDS:
                raise ValueError(
                    f"evaluation.{name} must start with one of {_VIDEO_SOURCE_KINDS} "
                    f"(Isaac Lab VideoRecorderCfg.source), got {source!r}"
                )
        for name in ("recorder_envs", "recorder_every_versions", "recorder_video_length"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"evaluation.{name} must be a positive integer, got {value!r}")
        if self.recorder and self.recorder_video_source is None:
            raise ValueError("evaluation.recorder requires evaluation.recorder_video_source")

    def to_json(self) -> str:
        return json.dumps(asdict(self), sort_keys=True)

    @classmethod
    def from_json(cls, payload: str) -> EvaluationSettings:
        return cls(**json.loads(payload))

    def replace(self, **overrides: Any) -> EvaluationSettings:
        values = asdict(self)
        values.update({k: v for k, v in overrides.items() if v is not None})
        return EvaluationSettings(**values)


def video_source_needs_kit(source: str | None) -> bool:
    """Kit cameras back scene sensors and the Kit viewport; Newton visualizers do not need them."""
    if source is None:
        return False
    parts = source.split(":")
    kind = parts[0]
    if kind == "sensor":
        return True
    return kind == "visualizer" and (len(parts) < 2 or parts[1] in ("", "kit"))


def build_eval_args(
    *,
    run_dir: str,
    checkpoint: str,
    task: str,
    learner: str,
    device: str,
    settings: EvaluationSettings,
    setup_scripts: list[str] | None,
    record_id: str,
    worker_id: int | None = None,
) -> list[str]:
    """CLI tokens for ``dex_scale.runners.eval_policy`` (injected via ``sys.argv``)."""
    if not learner.startswith(_DEX_RL_AGENT_PREFIX):
        raise ValueError(f"evaluation requires a dex_rl learner (deterministic EvaluationRunner); got learner={learner!r}")
    args = [
        "--run_dir",
        run_dir,
        "--checkpoint",
        checkpoint,
        "--task",
        task,
        "--learner",
        learner,
        "--device",
        device,
        "--num_envs",
        str(settings.num_envs),
        "--num_episodes",
        str(settings.num_episodes),
        "--record_id",
        record_id,
    ]
    if worker_id is not None:
        args.extend(["--worker_id", str(worker_id)])
    if settings.video_source:
        args.extend(["--video_source", settings.video_source, "--video_length", str(settings.video_length)])
    if settings.success_key:
        args.extend(["--success_key", settings.success_key])
    if not settings.wandb:
        args.append("--no_wandb")
    for script in setup_scripts or []:
        args.extend(["--setup_script", script])
    return args


def choose_worker(
    workers: list[dict[str, Any]],
    *,
    settings: EvaluationSettings,
    learner_gpus: list[str] | None,
) -> dict[str, Any] | None:
    """First idle worker satisfying the GPU pin and camera capability, preferring non-learner GPUs."""
    idle = [w for w in workers if w.get("status") == "idle" and w.get("role", "collector") == "collector"]
    if settings.gpu is not None:
        gpu_id = settings.gpu.rsplit(":", 1)[-1]
        idle = [w for w in idle if str(w.get("gpu_pool")) == gpu_id]
    if video_source_needs_kit(settings.video_source):
        idle = [w for w in idle if w.get("kit_cameras_enabled")]
    if not idle:
        return None
    learner_ids = {g.rsplit(":", 1)[-1] for g in (learner_gpus or [])}
    idle.sort(key=lambda w: str(w.get("gpu_pool")) in learner_ids)
    return idle[0]


def submit_eval_script(
    worker: dict[str, Any],
    args: list[str],
    script_name: str,
    *,
    enable_http: bool,
) -> None:
    """Hand the evaluator script to one worker over HTTP or its queue directory."""
    from dex_scale.utils.script_utils import inject_cli_args, publish_script

    script_path = Path(__file__).resolve().parents[1] / "runners" / "eval_policy.py"
    if enable_http and worker.get("port"):
        from dex_scale.utils.worker_requests import post_json

        result = post_json(
            f"http://localhost:{worker['port']}/submit",
            {
                "script_path": str(script_path),
                "script_name": script_name,
                "args": args,
                "modify_script": True,
                "create_new_stage": True,
            },
        )
        if result.get("status") != "success":
            raise RuntimeError(f"evaluation submission failed: {result.get('message', result)}")
        return
    script_dir = worker.get("script_dir")
    if not script_dir:
        raise RuntimeError(f"worker {worker.get('pid')} exposes neither an HTTP port nor a script_dir")
    content = "# __CREATE_NEW_STAGE__\n" + script_path.read_text()
    publish_script(Path(script_dir), script_name, inject_cli_args(content, args))


def discover_workers(*, enable_http: bool, dex_server_port: int) -> list[dict[str, Any]]:
    from dex_scale.server import DexScaleServer

    if enable_http:
        return DexScaleServer.discover_sim_workers(server_ports=[dex_server_port], hosts="localhost")
    return DexScaleServer.discover_sim_workers(include_stale=False)


class EvaluationManager:
    """Poll for new checkpoints and evaluate every k-th one on an idle worker.

    ``discover`` and ``submit`` are injectable so the cadence logic is testable
    without a DexScaleServer.
    """

    def __init__(
        self,
        settings: EvaluationSettings,
        *,
        run_dir: str,
        task: str,
        learner: str,
        learner_gpus: list[str] | None,
        setup_scripts: list[str] | None,
        enable_http: bool,
        dex_server_port: int,
        discover: Callable[[], list[dict[str, Any]]] | None = None,
        submit: Callable[[dict[str, Any], list[str], str], None] | None = None,
        now: Callable[[], float] = time.time,
    ) -> None:
        self.settings = settings
        self.run_dir = run_dir
        self.task = task
        self.learner = learner
        self.learner_gpus = list(learner_gpus or [])
        self.setup_scripts = list(setup_scripts or [])
        self.enable_http = enable_http
        self.dex_server_port = dex_server_port
        self._discover = discover or (
            lambda: discover_workers(enable_http=enable_http, dex_server_port=dex_server_port)
        )
        self._submit = submit or (
            lambda worker, args, name: submit_eval_script(worker, args, name, enable_http=enable_http)
        )
        self._now = now
        self._last_checkpoint: str | None = None
        self._checkpoints_seen = 0
        self._inflight: dict[str, Any] | None = None

    # ------------------------------------------------------------------ cadence

    def poll(self) -> dict[str, Any] | None:
        """Submit when a new checkpoint completes the cadence and nothing is in flight."""
        latest = eval_records.find_latest_checkpoint(self.run_dir)
        if latest is None:
            return None
        checkpoint, iteration = latest
        if checkpoint == self._last_checkpoint:
            return None
        self._last_checkpoint = checkpoint
        self._checkpoints_seen += 1
        if self._checkpoints_seen % self.settings.every_checkpoints != 0:
            return None
        if self._inflight is not None and not self._inflight_done():
            print(
                f"[Evaluation] skipping {Path(checkpoint).name}: evaluation of "
                f"{Path(self._inflight['checkpoint']).name} still running"
            )
            return None
        try:
            return self.submit(checkpoint, iteration)
        except RuntimeError as exc:
            print(f"[Evaluation] ✗ {exc}")
            self._checkpoints_seen -= 1  # re-arm on the next checkpoint instead of a full cadence later
            return None

    def _inflight_done(self) -> bool:
        assert self._inflight is not None
        records = eval_records.read_eval_records(self.run_dir)
        if any(r.get("record_id") == self._inflight["record_id"] for r in records):
            return True
        return self._now() - self._inflight["submitted_at"] > self.settings.inflight_timeout_s

    # ------------------------------------------------------------------ submit

    def submit(
        self,
        checkpoint: str,
        iteration: int | None,
        *,
        settings: EvaluationSettings | None = None,
    ) -> dict[str, Any]:
        """Evaluate ``checkpoint`` now on the first eligible idle worker; loud when none."""
        settings = settings or self.settings
        worker = choose_worker(self._discover(), settings=settings, learner_gpus=self.learner_gpus)
        if worker is None:
            need = []
            if settings.gpu:
                need.append(f"on {settings.gpu}")
            if video_source_needs_kit(settings.video_source):
                need.append("started with `dex_scale serve --enable_cameras`")
            raise RuntimeError("no idle worker " + " ".join(need) + " for evaluation")
        record_id = eval_records.new_record_id(iteration)
        args = build_eval_args(
            run_dir=self.run_dir,
            checkpoint=checkpoint,
            task=self.task,
            learner=self.learner,
            device=f"cuda:{worker['gpu_pool']}",
            settings=settings,
            setup_scripts=self.setup_scripts,
            record_id=record_id,
            worker_id=worker.get("pid"),
        )
        script_name = f"eval_request_{worker['pid']}.py"
        self._submit(worker, args, script_name)
        self._inflight = {
            "checkpoint": checkpoint,
            "submitted_at": self._now(),
            "record_id": record_id,
        }
        print(
            f"[Evaluation] ▶ {Path(checkpoint).name} → worker {worker['pid']} "
            f"(cuda:{worker['gpu_pool']}), record {record_id}"
        )
        return {
            "record_id": record_id,
            "checkpoint": checkpoint,
            "iteration": iteration,
            "worker": {"pid": worker.get("pid"), "port": worker.get("port"), "gpu": worker.get("gpu_pool")},
        }

    def state(self) -> dict[str, Any]:
        """Bookkeeping for ``orchestrator.json``."""
        return {
            "settings": asdict(self.settings),
            "checkpoints_seen": self._checkpoints_seen,
            "inflight": self._inflight,
        }


# ---------------------------------------------------------------------------
# On-demand entry shared by `dex_scale eval run` and POST /experiments/<name>/eval
# ---------------------------------------------------------------------------


def submit_for_experiment(
    state: dict[str, Any],
    state_path: Path,
    *,
    overrides: dict[str, Any] | None = None,
    checkpoint: str | None = None,
) -> dict[str, Any]:
    """Evaluate a running experiment described by its ``orchestrator.json``.

    Defaults come from the experiment's authored ``evaluation`` block when it
    has one; ``overrides`` (CLI flags or HTTP body) win field by field.
    """
    authored = (state.get("evaluation") or {}).get("settings")
    base = EvaluationSettings(**authored) if authored else EvaluationSettings()
    settings = base.replace(**(overrides or {}))
    run_dir = str(state_path.parent)
    task = state.get("learner_task") or (state.get("tasks") or [None])[0] or _single_task(state)
    manager = EvaluationManager(
        settings,
        run_dir=run_dir,
        task=task,
        learner=state["learner_name"],
        learner_gpus=state.get("learner_gpus"),
        setup_scripts=state.get("setup_scripts"),
        enable_http=bool(state.get("enable_http")),
        dex_server_port=int(state.get("dex_server_port", 9000)),
    )
    if checkpoint is None:
        latest = eval_records.find_latest_checkpoint(run_dir)
        if latest is None:
            raise RuntimeError(f"no periodic checkpoint under {run_dir}/nn yet")
        checkpoint, iteration = latest
    else:
        iteration = eval_records.checkpoint_iteration(checkpoint)
    return manager.submit(checkpoint, iteration)


def _single_task(state: dict[str, Any]) -> str:
    tasks = sorted({r.get("task") for r in state.get("rollouts", []) if r.get("task")})
    if len(tasks) != 1:
        raise RuntimeError(
            f"cannot infer the evaluation task from orchestrator.json rollouts {tasks}; "
            "the orchestrator records learner_task for new runs"
        )
    return tasks[0]
