"""
Evaluate or play one checkpoint — on a persistent rollout/recorder worker or standalone.

The loop is dex-rl's ``EvaluationRunner`` over a ``PolicyPlayer`` (deterministic
actions, eval mode, no replay writes), the env is dex-rl's ``create_isaac_env``
with the run's recorded ``dex_rl_exp.yaml``, and clips come from Isaac Lab's
native step-driven ``VideoRecorder``. With ``--run_dir`` results append to
``<run_dir>/eval/eval.json`` (see ``dex_scale.utils.eval_records``) and, when
the run has a W&B URL, land in the training run as ``Eval/*`` metrics and
``Eval/Video/*`` clips. Without ``--run_dir`` the script plays a checkpoint
ephemerally: ``--num_episodes 0 --max_steps 0`` runs until the worker's ``/kill``
interrupt, ``--pace F`` paces steps to F× real time so a viewer (rerun) sees smooth motion
without saturating the stream or the GPU.

Submitted to a worker by ``EvaluationManager``, ``dex_scale eval run`` or the
recorder control (``POST /recorder/play``); arguments arrive through ``sys.argv``,
so every top-level import stays above ``main`` and no Isaac Lab module is imported
at module scope. On a persistent worker with ``reuse_sim`` the hot stage is adopted
when the build matches.

Standalone::

    isim -m dex_scale.runners.eval_policy \\
        --run_dir logs/experiments/ant_dex_rl_20260924 --task Isaac-Ant-Direct \\
        --num_envs 64 --num_episodes 64 --video_source visualizer:kit
"""

import argparse
import os
import sys
import tempfile
import time
import traceback
from contextlib import ExitStack
from pathlib import Path

from dex_scale.utils import eval_records
from dex_scale.utils.eval_wandb import TrainingRunAttachment, wandb_run_ref
from dex_scale.utils.video_clips import attach_video_recorder, render_fps


def _parse_args(argv):
    parser = argparse.ArgumentParser(description="Evaluate or play a dex_scale checkpoint")
    parser.add_argument(
        "--run_dir",
        type=str,
        default=None,
        help="Run directory holding nn/ checkpoints, wandb_url.txt and eval/. "
        "Omit to play a checkpoint ephemerally (no records, no W&B).",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Checkpoint path or wandb: ref (default: newest nn/last_*.pth under --run_dir)",
    )
    parser.add_argument("--task", type=str, required=True, help="Isaac Lab task name")
    parser.add_argument("--learner", type=str, default="dex_rl_ppo", help="dex_rl learner name")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--num_envs", type=int, default=64)
    parser.add_argument(
        "--num_episodes", type=int, default=64, help="Stop after this many completed episodes (0 = use --max_steps)"
    )
    parser.add_argument(
        "--max_steps",
        type=int,
        default=0,
        help="Stop after this many env steps (0 = no cap; with --num_episodes 0 play until killed)",
    )
    parser.add_argument(
        "--pace",
        type=float,
        default=0.0,
        help="Playback speed as a fraction of real time (1.0 = real time, 0.5 = half speed, 0 = unpaced); "
        "pacing sleeps between env steps, which also lightens the live viewer stream",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--pin",
        action="append",
        default=[],
        metavar="REPO=COMMIT",
        help="Import this task-code repo from a worktree at COMMIT for this play (replay on the recorded revision)",
    )
    parser.add_argument(
        "--viewer_stride",
        type=int,
        default=1,
        help="Step live visualizers (rerun, viser, kit viewport) only every Nth env step; 1 = every step",
    )
    parser.add_argument(
        "--video_source",
        type=str,
        default=None,
        help="Isaac Lab VideoRecorderCfg.source, e.g. visualizer:kit or sensor:tiled_camera:rgb",
    )
    parser.add_argument("--video_length", type=int, default=200, help="Env steps per clip")
    parser.add_argument(
        "--success_key", type=str, default=None, help="Step-info key reported as the headline success rate"
    )
    parser.add_argument("--no_wandb", action="store_true", help="Do not log into the training W&B run")
    parser.add_argument(
        "--setup_script",
        type=str,
        action="append",
        default=None,
        help="Python script(s) to exec before env creation (task registration)",
    )
    parser.add_argument("--record_id", type=str, default=None)
    parser.add_argument("--worker_id", type=int, default=None)
    args, unknown = parser.parse_known_args(argv)
    env_overrides = [token for token in unknown if token.startswith("env.")]
    stray = [token for token in unknown if not token.startswith("env.")]
    if stray:
        parser.error(f"unrecognized arguments: {stray}")
    if args.run_dir is None and args.checkpoint is None:
        parser.error("--checkpoint is required when --run_dir is not given")
    if args.pace < 0.0:
        parser.error("--pace must be >= 0")
    return args, env_overrides


def _report_task_code(paths: dict[str, Path]) -> None:
    """Name the checkout each task-code package resolved to, so a pinned play is verifiable in the log."""
    import importlib.util

    from dex_scale.utils.revision_pins import CARRIED, REPLAYABLE

    for repo, primary in REPLAYABLE.items():
        for package in (primary, *CARRIED.get(repo, ())):
            spec = importlib.util.find_spec(package)
            origin = spec.origin if spec and spec.origin else None
            pinned = (
                origin is not None and repo in paths and Path(origin).resolve().is_relative_to(paths[repo].resolve())
            )
            print(f"[Eval] {package} ← {origin or 'not importable'}" + (" (pinned)" if pinned else ""), flush=True)


def _run_setup_scripts(paths):
    for path in paths or []:
        if not os.path.exists(path):
            raise FileNotFoundError(f"Setup script not found: {path}")
        print(f"[Eval] Running setup script: {path}")
        with open(path, encoding="utf-8") as f:
            exec(f.read(), {"__name__": "__main__"})


def _simulation(video_requested: bool):
    """(simulation_app, persistent_worker | None) — a worker already owns Isaac Sim."""
    worker = globals().get("dex_scale_sim_worker")
    if worker is not None:
        return worker.simulation_app, worker
    from isaaclab.app import AppLauncher

    launcher = AppLauncher({"enable_cameras": video_requested})
    return launcher.app, None


def eval_metrics(record: eval_records.EvalRecord) -> dict:
    """dex-rl's ``Eval/*`` vocabulary, so learner-side and service-side evaluations chart together."""
    payload = {
        "Eval/episodes": record.num_episodes,
        "Eval/env_steps": record.env_steps,
        "Eval/Perf/fps": record.env_steps / record.elapsed_s if record.elapsed_s > 0 else 0.0,
    }
    if record.ep_rew_mean is not None:
        payload["Eval/Env/ep_rew_mean"] = record.ep_rew_mean
    if record.ep_len_mean is not None:
        payload["Eval/Env/ep_len_mean"] = record.ep_len_mean
    for key, value in record.info_means.items():
        payload[f"Eval/Info/{key}"] = value
    if record.iteration is not None:
        payload["update"] = record.iteration
    return payload


def _log_wandb(ref, record: eval_records.EvalRecord, clip_paths, fps: int) -> None:
    attachment = TrainingRunAttachment(ref)
    try:
        attachment.log(eval_metrics(record), clip_paths, fps=fps)
    finally:
        attachment.close()


def _build_env(args, env_overrides, run_cfg, *, worker, task_config=None, asset_trees=None):
    """The run's environment on ``num_envs`` envs; adopts the worker's hot stage when asked and compatible."""
    from dex_rl.utils.env import create_isaac_env
    from dex_rl.utils.normalization import obs_clip_from_cfg

    from dex_scale.rollouts.task_identity import env_obs_groups, wrap_task_id
    from dex_scale.utils import sim_lifecycle
    from dex_scale.utils.asset_trees import asset_tree_paths

    algo_cfg = run_cfg.get("algo_cfg") or {}

    def build():
        extra = ["env.sim.enable_stage_reuse=True"] if worker is not None else []
        import gymnasium

        try:
            with sim_lifecycle.seed_replicator_from_env() as on_env_cfg_finalized:
                env = create_isaac_env(
                    task_id=args.task,
                    device=args.device,
                    num_envs=args.num_envs,
                    seed=args.seed,
                    obs_groups=env_obs_groups(run_cfg.get("obs_groups")),
                    env_yaml_block=run_cfg.get("env"),
                    env_overrides=(list(env_overrides) + extra) or None,
                    task_overrides=run_cfg.get("task_overrides"),
                    clip_obs=obs_clip_from_cfg(algo_cfg),
                    clip_actions=run_cfg.get("clip_actions"),
                    on_env_cfg_finalized=on_env_cfg_finalized,
                )
            return wrap_task_id(env, run_cfg.get("obs_groups"), task_config or {}, device=args.device, worker_id="eval")
        except gymnasium.error.NameNotFound as error:
            raise RuntimeError(
                f"task {args.task!r} is not registered on this worker; pass the workflow script that "
                "registers it with --setup_script (the Policy Player's 'Setup scripts' field)"
            ) from error

    if worker is None:
        return build()
    from dex_scale.utils.env_reuse import SimBuild, describe_reuse, environment_fingerprint

    build_id = SimBuild(
        task_id=args.task,
        env_cfg=environment_fingerprint(
            run_cfg, num_envs=args.num_envs, seed=args.seed, overrides=list(env_overrides),
        ),
        sim_cfg={
            "device": args.device,
            "task_overrides": run_cfg.get("task_overrides") or [],
            "asset_trees": dict(asset_trees or {}),
            "asset_paths": asset_tree_paths(asset_trees or {}),
        },
    )
    return sim_lifecycle.create_or_adopt_env(
        reuse_sim=bool(worker.current_request.reuse_sim),
        reuse_build=build_id,
        build_env=build,
        describe=f"[Eval] {describe_reuse(build_id)}",
        log=lambda m: print(f"[Eval] {m}", flush=True),
        app=worker.simulation_app,
    )


class RealTimePacer:
    """Progress callback that sleeps so vector steps land ``step_period`` seconds apart.

    Falls behind gracefully: a late step resets the deadline instead of sprinting to catch up.
    ``slept`` and ``steps`` report what the pacing actually did.
    """

    def __init__(self, step_period: float) -> None:
        self.step_period = step_period
        self.slept = 0.0
        self.steps = 0
        self.late = 0
        self._deadline = time.perf_counter()

    def __call__(self, _progress) -> None:
        self.steps += 1
        self._deadline += self.step_period
        delay = self._deadline - time.perf_counter()
        if delay > 0:
            time.sleep(delay)
            self.slept += delay
        else:
            self.late += 1
            self._deadline = time.perf_counter()


def real_time_pacer(step_period: float):
    return RealTimePacer(step_period) if step_period > 0.0 else None


def _step_period(env) -> float:
    from dex_scale.utils.video_clips import base_env

    return float(getattr(base_env(env), "step_dt", 0.0) or 0.0)


def _evaluate(args, env_overrides, checkpoint: str, iteration, record_id: str, worker_info, *, worker=None):
    from dex_rl.utils.checkpoint import load_run_config, resolve_checkpoint
    from dex_rl.utils.evaluation import EvaluationRunner
    from dex_rl.utils.policy_player import PolicyPlayer

    from dex_scale.integrations.dex.asset_inputs import configure_asset_trees
    from dex_scale.rollouts.task_identity import evaluation_task_config
    from dex_scale.utils.asset_trees import checkpoint_asset_trees, resolve_tree_references
    from dex_scale.utils.checkpoint_spec import localize_checkpoint

    # A frozen library snapshot lands as a local run directory first, so the run config beside nn/ is found.
    ckpt_path = resolve_checkpoint(localize_checkpoint(checkpoint))
    run_cfg = load_run_config(ckpt_path)
    asset_trees = checkpoint_asset_trees(ckpt_path)
    configure_asset_trees(asset_trees, source=ckpt_path)
    task_config = evaluation_task_config(ckpt_path, run_cfg, args.task)
    if task_config:
        print(
            f"[Eval] Saved task slot {task_config['task_index']} / {task_config['max_num_tasks']}: {args.task}",
            flush=True,
        )
    unbounded = args.num_episodes == 0 and args.max_steps == 0
    print(
        f"[Eval] {Path(ckpt_path).name} (update {iteration}) · {args.task} · {args.num_envs} envs · "
        + ("until stopped" if unbounded else f"{args.num_episodes} episodes / {args.max_steps} steps")
        + f" · {args.device}"
        + (f" · pace {args.pace:g}x real time" if args.pace > 0 else ""),
        flush=True,
    )

    env = _build_env(args, env_overrides, run_cfg, worker=worker, task_config=task_config, asset_trees=asset_trees)
    clips_dir = eval_records.clips_dir(args.run_dir) if args.run_dir else Path(tempfile.mkdtemp(prefix="dex_clips_"))
    recorder = pacer = None
    try:
        if args.viewer_stride > 1:
            from dex_scale.utils.video_clips import base_env
            from dex_scale.utils.viewer_stride import thin_visualizers

            wrapped = thin_visualizers(getattr(base_env(env), "sim", None), args.viewer_stride)
            print(
                f"[Eval] viewer stride {args.viewer_stride}: {wrapped} visualizer(s) stepped every "
                f"{args.viewer_stride} env steps",
                flush=True,
            )
        pacer = real_time_pacer(_step_period(env) / args.pace) if args.pace > 0 else None
        if pacer is not None:
            print(
                f"[Eval] pacing at {args.pace:g}x real time: {pacer.step_period * 1000:.2f} ms per env step", flush=True
            )
        if args.video_source:
            recorder = attach_video_recorder(
                env,
                source=args.video_source,
                output_dir=clips_dir,
                video_length=args.video_length,
                prefix=record_id,
            )
        player = PolicyPlayer(
            ckpt_path, resolve_tree_references(run_cfg, asset_trees), device=args.device, num_envs=args.num_envs
        )
        runner = EvaluationRunner(player.runtime, env, num_envs=args.num_envs, device=args.device)
        result = runner.run(
            num_episodes=args.num_episodes,
            max_env_steps=args.max_steps,
            progress_callback=pacer,
            should_continue=(lambda: True) if unbounded else None,
        )
        info_means = {k: float(v) for k, v in result.info_means.items()}
        if args.success_key and args.success_key not in info_means:
            raise KeyError(
                f"--success_key {args.success_key!r} never appeared in step info; seen: {sorted(info_means)}"
            )
    except BaseException:
        # An interrupted or failed segment must still hand the stage back to the worker.
        if pacer is not None and pacer.steps:
            print(
                f"[Eval] paced {pacer.steps} steps: slept {pacer.slept:.1f}s, {pacer.late} late "
                f"(sim slower than real time on {100 * pacer.late / pacer.steps:.0f}% of steps)",
                flush=True,
            )
        if recorder is not None:
            recorder.close()
        _release_env(env, persistent=worker is not None)
        raise
    if recorder is not None:
        recorder.close()

    if pacer is not None:
        print(f"[Eval] paced {pacer.steps} steps: slept {pacer.slept:.1f}s, {pacer.late} late", flush=True)
    clip_paths = sorted(clips_dir.glob(f"{record_id}_*.mp4")) if recorder is not None else []
    n = len(result.episode_returns)
    record = eval_records.EvalRecord(
        record_id=record_id,
        checkpoint=str(ckpt_path),
        iteration=iteration,
        task=args.task,
        num_envs=args.num_envs,
        num_episodes=n,
        env_steps=result.env_steps,
        elapsed_s=result.elapsed_seconds,
        ep_rew_mean=sum(result.episode_returns) / n if n else None,
        ep_len_mean=sum(result.episode_lengths) / n if n else None,
        info_means=info_means,
        success_key=args.success_key,
        success_rate=info_means.get(args.success_key) if args.success_key else None,
        clips=[p.name for p in clip_paths],
        wandb_logged=False,
        worker=worker_info,
    )
    return record, env, clip_paths, render_fps(env)


def _release_env(env, persistent: bool) -> None:
    if env is None:
        return
    if persistent:
        from dex_scale.utils.sim_lifecycle import clear_process_caches, release_environment

        release_environment(getattr(env, "env", env))
        clear_process_caches()
    else:
        env.close()


def main(argv=None):
    args, env_overrides = _parse_args(sys.argv[1:] if argv is None else argv)
    run_dir = Path(args.run_dir) if args.run_dir else None
    if args.checkpoint:
        checkpoint, iteration = args.checkpoint, eval_records.checkpoint_iteration(args.checkpoint)
    else:
        latest = eval_records.find_latest_checkpoint(run_dir)
        if latest is None:
            raise FileNotFoundError(f"no periodic checkpoint under {run_dir / 'nn'}")
        checkpoint, iteration = latest
    record_id = args.record_id or eval_records.new_record_id(iteration)

    from dex_scale.utils.revision_pins import parse_pin, pinned_imports

    pins = dict(parse_pin(token) for token in args.pin)
    simulation_app, worker = _simulation(bool(args.video_source))
    worker_info = {"pid": os.getpid(), "worker_id": args.worker_id, "device": args.device}

    with ExitStack() as standalone:
        if worker is None:
            standalone.callback(simulation_app.close)

        def release_pinned_simulation() -> None:
            if worker is None:
                # Close before asset unlock; the enclosing stack owns every other exit.
                standalone.close()
            else:
                try:
                    worker.begin_cleanup()
                except KeyboardInterrupt:
                    # A once-per-request interrupt may already be pending at this boundary.
                    worker.begin_cleanup()
                # A retained stage can read asset files lazily, after environment detach.
                worker.prepare_simulation(reuse_sim=False, create_new_stage=True)

        with pinned_imports(pins, release_consumers=release_pinned_simulation) as paths:
            _run_setup_scripts(args.setup_script)
            _report_task_code(paths)
            _main_segment(args, env_overrides, checkpoint, iteration, record_id, worker_info, run_dir, worker=worker)


def _main_segment(args, env_overrides, checkpoint, iteration, record_id, worker_info, run_dir, *, worker):
    started = time.time()
    try:
        record, env, clip_paths, fps = _evaluate(
            args, env_overrides, checkpoint, iteration, record_id, worker_info, worker=worker
        )
    except KeyboardInterrupt:
        # The worker's /kill interrupt ends an open-ended play; nothing to record.
        print("[Eval] stopped", flush=True)
        return
    except BaseException as exc:
        if run_dir is not None:
            eval_records.append_eval_record(
                run_dir,
                eval_records.EvalRecord(
                    record_id=record_id,
                    checkpoint=checkpoint,
                    iteration=iteration,
                    task=args.task,
                    num_envs=args.num_envs,
                    num_episodes=0,
                    env_steps=0,
                    elapsed_s=time.time() - started,
                    ep_rew_mean=None,
                    ep_len_mean=None,
                    info_means={},
                    success_key=args.success_key,
                    success_rate=None,
                    clips=[],
                    wandb_logged=False,
                    status="error",
                    error="".join(traceback.format_exception_only(type(exc), exc)).strip(),
                    worker=worker_info,
                ),
            )
        raise

    try:
        if run_dir is not None:
            ref = None if args.no_wandb else wandb_run_ref(run_dir)
            if ref is not None:
                try:
                    _log_wandb(ref, record, clip_paths, fps)
                    record.wandb_logged = True
                except Exception as exc:  # the evaluation itself succeeded; keep the record
                    print(f"[Eval] ⚠️  W&B logging failed: {exc!r}")
            path = eval_records.append_eval_record(run_dir, record)
        else:
            path = "(ephemeral play, no record)"
        headline = f"success_rate={record.success_rate:.3f}  " if record.success_rate is not None else ""
        print(
            f"[Eval] ✓ {headline}ep_rew_mean={record.ep_rew_mean}  episodes={record.num_episodes}  "
            f"env_steps={record.env_steps}  elapsed={record.elapsed_s:.1f}s  clips={len(record.clips)}  → {path}",
            flush=True,
        )

    finally:
        _release_env(env, persistent=worker is not None)


if __name__ == "__main__":
    main()
