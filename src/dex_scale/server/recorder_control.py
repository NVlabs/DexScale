# Copyright (c) 2025, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# This work is made available under the NVIDIA License. See the LICENSE file in the
# repository root for its terms.

"""Play a chosen policy on the pool's recorder-role worker and watch it through rerun.

Independent of any orchestrator or learner: the dashboard (or ``dex_scale`` CLI) names a
checkpoint and a task, the DexScaleServer submits ``runners/eval_policy.py`` to an idle
recorder worker through the ordinary worker ``/submit`` path with the stage flags
(``reuse_sim`` / ``create_new_stage``), and the worker's rerun visualizer streams the
episodes to the browser. Stopping is the worker's ordinary ``/kill`` interrupt.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import quote, urlsplit

import requests

from dex_scale.utils.worker_requests import submit_script

PLAY_SCRIPT = Path(__file__).resolve().parents[1] / "runners" / "eval_policy.py"


def viewer_listening(host: str, web_port: int | None, *, timeout: float = 0.3) -> bool:
    """Whether rerun's web viewer answers yet; it starts with the worker's first simulation."""
    if not web_port:
        return False
    import socket

    try:
        with socket.socket() as sock:
            sock.settimeout(timeout)
            return sock.connect_ex((host, int(web_port))) == 0
    except OSError:  # unresolvable host: the viewer is not reachable from here
        return False


def viewer_serving(viewer_url: str, *, timeout: float) -> bool:
    """Whether the viewer answers HTTP at ``viewer_url`` within ``timeout`` seconds.

    An SSH port forward accepts TCP connections while nothing listens at its remote end,
    so only an HTTP response shows that Rerun is serving there. Its status line takes the
    forward's full round trip, so ``timeout`` must allow for a remote link.
    """
    try:
        # Headers suffice: the status line shows Rerun answering, its page is not needed.
        with requests.get(viewer_url, timeout=timeout, stream=True) as response:
            return response.ok
    except requests.RequestException:
        return False


def check_viewer_url(viewer_url: str) -> str:
    """Return ``viewer_url`` if it is an absolute http(s) URL; raise ``ValueError`` otherwise."""
    endpoint = urlsplit(viewer_url)
    if endpoint.scheme not in ("http", "https") or not endpoint.hostname:
        raise ValueError(f"viewer URL must be an absolute http or https URL, got {viewer_url!r}")
    try:
        _ = endpoint.port  # urlsplit checks the port only when it is read
    except ValueError as error:
        raise ValueError(f"viewer URL has an invalid port, got {viewer_url!r}: {error}") from None
    return viewer_url


def rerun_viewer_url(host: str, web_port: int, grpc_port: int) -> str:
    """Rerun viewer URL; remote workers require forwarding both loopback ports."""
    source = quote(f"rerun+http://{host}:{grpc_port}/proxy", safe="")
    return f"http://{host}:{web_port}/?url={source}"


def recorder_workers(pool_status: dict[str, Any], *, host: str) -> list[dict[str, Any]]:
    """Recorder-role workers from ``get_worker_pool_status()`` with their viewer URLs."""
    recorders = []
    for gpu_id, pool in (pool_status.get("gpu_pools") or {}).items():
        for w in pool.get("workers") or []:
            if w.get("role") != "recorder":
                continue
            web, grpc = w.get("rerun_web_port"), w.get("rerun_grpc_port")
            recorders.append(
                {
                    "gpu": int(gpu_id),
                    "worker_index": w.get("worker_index"),
                    "pid": w.get("pid"),
                    "port": w.get("port"),
                    "status": w.get("status"),
                    "is_busy": bool(w.get("is_busy")),
                    "currently_executing": w.get("currently_executing"),
                    "visualizer": w.get("visualizer"),
                    "kit_cameras_enabled": w.get("kit_cameras_enabled"),
                    "rerun_web_port": web,
                    "rerun_grpc_port": grpc,
                    "viewer_url": rerun_viewer_url(host, web, grpc) if web and grpc else None,
                    "viewer_ready": viewer_listening("localhost", web),
                    "last_failure": w.get("last_failure"),
                }
            )
    return recorders


@dataclass
class PlayRequest:
    """What to play: a checkpoint (path or ``wandb:`` ref) on a task, on a few envs."""

    checkpoint: str
    task: str
    num_envs: int = 4
    #: 0 and 0 → play until stopped.
    num_episodes: int = 0
    max_steps: int = 0
    #: Playback speed as a fraction of real time; half speed by default so a shared GPU and
    #: the live viewer are never saturated. 0 disables pacing.
    pace: float = 0.5
    seed: int = 42
    #: Step live visualizers every Nth env step (3 → 20 Hz on a 60 Hz env); 1 = every step.
    viewer_stride: int = 3
    #: Isaac Lab recorder source; None streams only.
    video_source: str | None = None
    video_length: int = 300
    #: Run directory for eval.json / clips / W&B; None keeps the play ephemeral.
    run_dir: str | None = None
    setup_scripts: list[str] = field(default_factory=list)
    env_overrides: list[str] = field(default_factory=list)
    reuse_sim: bool = True
    #: Replay on the task-code revisions the checkpoint's run recorded (see utils/revision_pins).
    replay_revision: bool = False
    #: Filled from the run's record when ``replay_revision`` is set; ``{repo: commit}``.
    pins: dict[str, str] = field(default_factory=dict)
    #: Pin a recorder slot (``GPU:IDX``); None takes the first idle recorder.
    slot: str | None = None

    def __post_init__(self) -> None:
        if not self.checkpoint or not self.task:
            raise ValueError("play requires a checkpoint and a task")
        for name in ("num_envs", "video_length", "viewer_stride"):
            if int(getattr(self, name)) <= 0:
                raise ValueError(f"{name} must be positive")
        for name in ("num_episodes", "max_steps"):
            if int(getattr(self, name)) < 0:
                raise ValueError(f"{name} must be non-negative")
        if not 0.0 <= float(self.pace) <= 1.0:
            raise ValueError(f"pace must be between 0 (unpaced) and 1 (real time), got {self.pace}")
        # ``pin:REPO=REF`` tokens in the overrides field pin task code by hand (runs without a
        # usable launch record); they are not environment overrides.
        from dex_scale.utils.revision_pins import parse_pin

        manual = [t for t in self.env_overrides if t.startswith("pin:")]
        self.env_overrides = [t for t in self.env_overrides if not t.startswith("pin:")]
        for token in manual:
            repo, ref = parse_pin(token[len("pin:") :])
            self.pins[repo] = ref
        if self.pins:
            self.reuse_sim = False  # pinned code needs a fresh stage
        bad = [t for t in self.env_overrides if not t.startswith("env.")]
        if bad:
            raise ValueError(f"env_overrides must be env.* tokens (or pin:REPO=REF), got {bad}")

    @classmethod
    def from_dict(cls, body: dict[str, Any]) -> PlayRequest:
        unknown = sorted(set(body) - set(cls.__dataclass_fields__))
        if unknown:
            raise ValueError(f"unknown play fields: {unknown}")
        values = dict(body)
        if isinstance(values.get("setup_scripts"), str):
            values["setup_scripts"] = [t for t in values["setup_scripts"].replace(",", " ").split() if t]
        if isinstance(values.get("env_overrides"), str):
            # Whitespace only: YAML list values such as env.command_x=[0.7,0.7] contain commas.
            values["env_overrides"] = values["env_overrides"].split()
        return cls(**values)

    def script_args(self, device: str) -> list[str]:
        args = [
            "--checkpoint",
            self.checkpoint,
            "--task",
            self.task,
            "--device",
            device,
            "--num_envs",
            str(self.num_envs),
            "--num_episodes",
            str(self.num_episodes),
            "--max_steps",
            str(self.max_steps),
            "--seed",
            str(self.seed),
        ]
        if self.pace > 0:
            args.extend(["--pace", f"{float(self.pace):g}"])
        if self.viewer_stride > 1:
            args.extend(["--viewer_stride", str(self.viewer_stride)])
        if self.run_dir:
            args.extend(["--run_dir", self.run_dir])
        else:
            args.append("--no_wandb")
        if self.video_source:
            args.extend(["--video_source", self.video_source, "--video_length", str(self.video_length)])
        for script in self.setup_scripts:
            args.extend(["--setup_script", script])
        for repo, commit in sorted(self.pins.items()):
            args.extend(["--pin", f"{repo}={commit}"])
        args.extend(self.env_overrides)
        return args


def choose_recorder(recorders: list[dict[str, Any]], slot: str | None) -> dict[str, Any]:
    candidates = [r for r in recorders if slot is None or f"{r['gpu']}:{r['worker_index']}" == slot]
    if not candidates:
        raise RuntimeError(
            "this pool has no recorder-role worker"
            + (f" at slot {slot}" if slot else "")
            + "; start it with `dex_scale serve --recorder GPU:IDX`"
        )
    idle = [r for r in candidates if r["status"] == "idle" and not r["is_busy"]]
    if not idle:
        busy = ", ".join(
            f"{r['gpu']}:{r['worker_index']} ({r.get('currently_executing') or 'busy'})" for r in candidates
        )
        raise RuntimeError(f"recorder busy: {busy}; stop it first")
    if not idle[0].get("port"):
        raise RuntimeError("recorder worker has no HTTP port; start the pool with worker HTTP enabled")
    return idle[0]


def _resolve_replay(worker_url: str, request: PlayRequest, timeout: float) -> list[str]:
    """Pin the task-code repos to the checkpoint's recorded revisions; pinned code needs a fresh stage."""
    from dex_scale.utils import revision_pins

    builds = requests.get(f"http://{worker_url}/info", timeout=timeout).json().get("builds") or {}
    recorded, warnings = revision_pins.replay_pins(revision_pins.recorded_dependencies(request.checkpoint), builds)
    request.pins = {**recorded, **request.pins}  # a manual pin:REPO=REF wins over the record
    request.reuse_sim = False
    return warnings


def _post_play(
    worker_url: str, worker: dict[str, Any], request: PlayRequest, device: str, timeout: float
) -> dict[str, Any]:
    warnings = _resolve_replay(worker_url, request, timeout) if request.replay_revision else []
    payload = {
        "script_path": str(PLAY_SCRIPT),
        "script_name": f"play_request_{worker['pid']}.py",
        "args": request.script_args(device),
        "modify_script": True,
        "create_new_stage": not request.reuse_sim,
        "reuse_sim": request.reuse_sim,
    }
    response = submit_script(f"http://{worker_url}/submit", json=payload, timeout=timeout)
    response.raise_for_status()
    result = response.json()
    if result.get("status") != "success":
        raise RuntimeError(f"recorder refused the play script: {result.get('message', result)}")
    return {
        "worker": worker,
        "script_name": payload["script_name"],
        "viewer_url": worker["viewer_url"],
        "script_path": result.get("script_path"),
        "pins": dict(request.pins),
        "warnings": warnings,
    }


def _post_kill(worker_url: str, timeout: float) -> dict[str, Any]:
    response = requests.post(f"http://{worker_url}/kill", timeout=timeout)
    body = response.json() if response.content else {}
    return {
        "status": body.get("status", "error" if response.status_code >= 400 else "success"),
        "message": body.get("message"),
    }


def submit_play(request: PlayRequest, recorders: list[dict[str, Any]], *, timeout: float = 10.0) -> dict[str, Any]:
    """Submit the play script to an idle recorder worker; returns worker, script and viewer URL."""
    worker = choose_recorder(recorders, request.slot)
    return _post_play(f"localhost:{worker['port']}", worker, request, f"cuda:{worker['gpu']}", timeout)


def stop_play(
    recorders: list[dict[str, Any]], slot: str | None = None, *, timeout: float = 10.0
) -> list[dict[str, Any]]:
    """Interrupt whatever the recorder(s) are playing; returns one result per worker asked."""
    targets = [r for r in recorders if (slot is None or f"{r['gpu']}:{r['worker_index']}" == slot) and r.get("port")]
    if not targets:
        raise RuntimeError("no recorder-role worker to stop")
    return [
        {"pid": w["pid"], "slot": f"{w['gpu']}:{w['worker_index']}", **_post_kill(f"localhost:{w['port']}", timeout)}
        for w in targets
    ]


# ---------------------------------------------------------------------------
# Direct worker mode: the dashboard addresses one recorder worker's own HTTP API,
# with no DexScaleServer in the loop (``dex_scale dashboard --recorder HOST:PORT``).
# ---------------------------------------------------------------------------


def direct_recorder(worker: str, *, viewer_url: str | None = None, timeout: float = 5.0) -> dict[str, Any]:
    """One recorder described by its own ``/info`` and ``/status``; ``viewer_url`` overrides the derived one."""
    host = worker.rsplit(":", 1)[0]
    info = requests.get(f"http://{worker}/info", timeout=timeout).json()
    status = requests.get(f"http://{worker}/status", timeout=timeout).json()
    if info.get("role", "collector") != "recorder":
        raise RuntimeError(
            f"worker {worker} is a {info.get('role', 'collector')}, not a recorder; "
            "start it with `dex_scale serve --recorder GPU:IDX`"
        )
    web, grpc = info.get("rerun_web_port"), info.get("rerun_grpc_port")
    device = info.get("device") or "cuda:0"
    viewer_ready = viewer_serving(viewer_url, timeout=timeout) if viewer_url else viewer_listening(host, web)
    return {
        "worker_url": worker,
        "gpu": int(str(device).rsplit(":", 1)[-1]) if ":" in str(device) else 0,
        "worker_index": None,
        "pid": info.get("pid"),
        "port": info.get("port"),
        "status": "busy" if status.get("is_busy") else "idle",
        "is_busy": bool(status.get("is_busy")),
        "currently_executing": status.get("currently_executing"),
        "visualizer": info.get("visualizer"),
        "kit_cameras_enabled": None,
        "rerun_web_port": web,
        "rerun_grpc_port": grpc,
        "viewer_url": viewer_url or (rerun_viewer_url(host, web, grpc) if web and grpc else None),
        "viewer_ready": viewer_ready,
        "last_failure": status.get("last_failure"),
        "device": device,
    }


def direct_play(
    worker: str, request: PlayRequest, *, viewer_url: str | None = None, timeout: float = 10.0
) -> dict[str, Any]:
    recorder = direct_recorder(worker, viewer_url=viewer_url)
    if recorder["is_busy"]:
        raise RuntimeError(
            f"recorder {worker} is busy ({recorder.get('currently_executing') or 'playing'}); stop it first"
        )
    return _post_play(worker, recorder, request, recorder["device"], timeout)


def direct_stop(worker: str, *, timeout: float = 10.0) -> list[dict[str, Any]]:
    return [{"worker_url": worker, **_post_kill(worker, timeout)}]
