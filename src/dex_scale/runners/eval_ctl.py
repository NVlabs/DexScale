#!/usr/bin/env python3
"""
Evaluation control for a running orchestrator (backs ``dex_scale eval``).

Reads ``logs/experiments/<name>/orchestrator.json`` like ``dex_scale rollout``
and submits ``dex_scale.runners.eval_policy`` to one idle worker. Settings
default to the experiment's authored ``evaluation`` block; flags override.

Usage (on the server host)::

    dex_scale eval run --experiment_name ant_dex_rl --num_episodes 32 --video_source visualizer:kit
    dex_scale eval record --experiment_name ant_dex_rl --video_length 600
    dex_scale eval status --experiment_name ant_dex_rl
"""

import argparse
import json
import sys
from pathlib import Path

from dex_scale.utils.orchestrator_state import state_file as _state_file
from dex_scale.utils import eval_records


def _load_state(args) -> tuple[dict, Path]:
    state_path = Path(args.state_file) if getattr(args, "state_file", None) else _state_file(args.experiment_name)
    if not state_path.exists():
        raise FileNotFoundError(f"orchestrator state not found: {state_path}")
    return json.loads(state_path.read_text()), state_path


def _overrides(args) -> dict:
    return {
        "num_envs": args.num_envs,
        "num_episodes": args.num_episodes,
        "gpu": args.gpu,
        "video_source": args.video_source,
        "video_length": args.video_length,
        "success_key": args.success_key,
        "wandb": False if args.no_wandb else None,
    }


def cmd_run(args) -> int:
    from dex_scale.orchestration.evaluation_manager import submit_for_experiment

    state, state_path = _load_state(args)
    result = submit_for_experiment(state, state_path, overrides=_overrides(args), checkpoint=args.checkpoint)
    if args.json:
        print(json.dumps(result))
    else:
        w = result["worker"]
        print(
            f"✓ Submitted evaluation {result['record_id']} of {Path(result['checkpoint']).name} "
            f"to worker {w['pid']} (cuda:{w['gpu']})"
        )
    return 0


def cmd_record(args) -> int:
    from dex_scale.utils.record_requests import write_record_request

    _, state_path = _load_state(args)
    path = write_record_request(state_path.parent, video_length=args.video_length, note=args.note)
    print(f"✓ Clip requested: {path.name} (the recorder picks it up at its next poll)")
    return 0


def cmd_status(args) -> int:
    _, state_path = _load_state(args)
    records = eval_records.read_eval_records(state_path.parent)
    if args.json:
        print(json.dumps(records))
        return 0
    if not records:
        print(f"No evaluations recorded under {eval_records.eval_file(state_path.parent)}")
        return 0
    print(f"{'ITER':>7}  {'STATUS':6}  {'SUCCESS':>8}  {'RETURN':>9}  {'EPISODES':>8}  {'CLIPS':>5}  RECORD")
    for r in records:
        sr = f"{r['success_rate']:.3f}" if r.get("success_rate") is not None else "—"
        rew = f"{r['ep_rew_mean']:.2f}" if r.get("ep_rew_mean") is not None else "—"
        print(
            f"{str(r.get('iteration', '—')):>7}  {r.get('status', 'ok'):6}  {sr:>8}  {rew:>9}  "
            f"{r.get('num_episodes', 0):>8}  {len(r.get('clips') or []):>5}  {r.get('record_id')}"
        )
    return 0


def add_arguments(parser: argparse.ArgumentParser) -> None:
    sub = parser.add_subparsers(dest="eval_command", required=True)

    run = sub.add_parser("run", help="Evaluate the newest (or a given) checkpoint on an idle worker now.")
    run.add_argument("--experiment_name", type=str, required=True)
    run.add_argument("--state_file", type=str, default=None, help="Explicit orchestrator.json path.")
    run.add_argument("--checkpoint", type=str, default=None, help="Checkpoint path or wandb: ref.")
    run.add_argument("--gpu", type=str, default=None, help="Pin the evaluator to one worker GPU (cuda:N).")
    run.add_argument("--num_envs", type=int, default=None)
    run.add_argument("--num_episodes", type=int, default=None)
    run.add_argument(
        "--video_source",
        type=str,
        default=None,
        help="Isaac Lab recorder source (visualizer:kit, sensor:NAME[:rgb|depth]).",
    )
    run.add_argument("--video_length", type=int, default=None, help="Env steps per clip.")
    run.add_argument("--success_key", type=str, default=None, help="Step-info key for the headline success rate.")
    run.add_argument("--no_wandb", action="store_true", help="Skip logging into the training W&B run.")
    run.add_argument("--json", action="store_true", help="Print the submission as one JSON document.")

    record = sub.add_parser("record", help="Ask the experiment's dormant recorder for a clip now.")
    record.add_argument("--experiment_name", type=str, required=True)
    record.add_argument("--state_file", type=str, default=None)
    record.add_argument("--video_length", type=int, default=None, help="Env steps for this clip.")
    record.add_argument("--note", type=str, default=None)

    status = sub.add_parser("status", help="List recorded evaluations of an experiment.")
    status.add_argument("--experiment_name", type=str, required=True)
    status.add_argument("--state_file", type=str, default=None)
    status.add_argument("--json", action="store_true")


def run(args: argparse.Namespace) -> int:
    try:
        return {"run": cmd_run, "status": cmd_status, "record": cmd_record}[args.eval_command](args)
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        print(f"✗ {exc}")
        return 1


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_arguments(parser)
    sys.exit(run(parser.parse_args(argv)))


if __name__ == "__main__":
    main()
