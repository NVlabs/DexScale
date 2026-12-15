"""Standalone test: does a dex_scale worker release an env across cycles?

Repeats the worker's real rollout lifecycle -- build the env, step it, then tear
it down with ``force_clear_isaaclab_env`` -- N times in one process, and reports
what survives each cycle. PASS = nothing accumulates.

Every second cycle is *abandoned*: it skips teardown entirely, standing in for a
job killed mid-run. That is the path that actually regresses in practice, since
an interrupted script never reaches ``force_clear_isaaclab_env``; the worker
purges Kit's stat cache after every script so the abandoned env still dies.

The verdict is driven by **live object counts**, not GPU megabytes. Kit, PhysX
and warp keep allocator pools that never shrink back, so ``nvidia-smi`` carries a
large one-time warm-up step plus tens of MB of run-to-run noise; a leak of a
whole environment can hide inside that. Counting the Isaac Lab objects that
survive teardown is exact: a clean cycle leaves zero, and a leak shows up as
steady growth. GPU memory is still reported, as a secondary signal.

The verdict is residue, not growth. A correct teardown leaves nothing behind,
and growth alone is too weak a test: re-staging between cycles can cap the
survivors at a constant -- one retained env instead of N -- which a growth-only
check reads as healthy. Growth and GPU megabytes are still reported, to
distinguish an unbounded leak from a fixed one.

Run::

    tests/run_env_close_memory_leak.sh
    tests/run_env_close_memory_leak.sh --task Isaac-Ant-Direct --cycles 4
"""
from __future__ import annotations

import argparse
import gc
import os
import subprocess
import sys
import traceback


# ---------------------------------------------------------------------------
# Argv must be parsed before AppLauncher consumes/strips it.
# ---------------------------------------------------------------------------

def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", default="Isaac-Ant-Direct")
    # Kept small on purpose: the leak shows up per *cycle*, not per env, so a
    # tiny scene finds it just as reliably and keeps the run short.
    parser.add_argument("--num-envs", type=int, default=64)
    parser.add_argument("--cycles", type=int, default=3)
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--slack-mb", type=int, default=150,
                        help="Allowed GPU growth after the warm-up cycle (MB).")
    parser.add_argument("--enable-cameras", action="store_true")
    parser.add_argument("--no-abrupt", dest="abrupt", action="store_false",
                        help="Only run clean teardown cycles; by default every "
                             "second cycle is abandoned to mimic a killed run.")
    return parser.parse_args()


args = _parse_args()


# ---------------------------------------------------------------------------
# AppLauncher boot (must run before any isaaclab imports).
# ---------------------------------------------------------------------------

from isaaclab.app import AppLauncher  # noqa: E402

app_launcher = AppLauncher(headless=True, enable_cameras=args.enable_cameras)
simulation_app = app_launcher.app

import gymnasium as gym  # noqa: E402
import omni.usd  # noqa: E402

import isaaclab_tasks  # noqa: E402,F401 — registers Isaac-* tasks
from isaaclab_tasks.utils.parse_cfg import parse_env_cfg  # noqa: E402
from isaaclab.envs.utils.spaces import sample_space  # noqa: E402

# Optional: register the dex lift tasks when dextrah is installed.
try:
    import dextrah.envs.kuka_allegro.lift.gym_setup  # noqa: F401
except ModuleNotFoundError as e:
    if e.name != "dextrah":
        raise

import torch  # noqa: E402

from dex_scale.utils.isaaclab_cleanup import (  # noqa: E402
    force_clear_isaaclab_env,
    purge_omni_stat_cache,
)


# The owners that pin an environment's GPU state. Each one is a single instance
# per live env, so a post-teardown count above zero is a whole env still
# resident. ``ProxyArray`` is warp-backed memory, invisible to torch's allocator.
_TRACKED_CLASSES = (
    "SimulationContext",
    "InteractiveScene",
    "Articulation",
    "ArticulationData",
    "ProxyArray",
)


def _live_counts() -> dict[str, int]:
    """Count surviving Isaac Lab objects, by class name."""
    gc.collect()
    gc.collect()
    counts = dict.fromkeys(_TRACKED_CLASSES, 0)
    for obj in gc.get_objects():
        # A dead weakproxy raises on any attribute access, and a Kit process
        # holds plenty of them.
        try:
            name = type(obj).__name__
        except Exception:
            continue
        if name in counts:
            counts[name] += 1
    return counts


def _nvidia_smi_used_mb() -> int:
    """Report this process's GPU usage, including PhysX / Carb / warp."""
    pid = os.getpid()
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-compute-apps=pid,used_memory",
                "--format=csv,noheader,nounits",
            ],
            text=True,
        )
    except Exception as e:
        print(f"[nvidia-smi] {e!r}")
        return -1
    total = 0
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 2:
            continue
        try:
            row_pid, mb = int(parts[0]), int(parts[1])
        except ValueError:
            continue
        if row_pid == pid:
            total += mb
    return total


def _one_cycle(task_name: str, device: str, num_envs: int, num_steps: int,
               abandon: bool) -> None:
    """Build, step and tear down one env the way a rollout worker does.

    Args:
        abandon: Skip teardown, standing in for a run killed mid-flight. The
            worker still purges Kit's stat cache after every script, so an
            abandoned env must not survive into the next cycle.
    """
    omni.usd.get_context().new_stage()

    env_cfg = parse_env_cfg(task_name, device=device, num_envs=num_envs)
    env = gym.make(task_name, cfg=env_cfg, disable_env_checker=True)

    env.reset()
    with torch.inference_mode():
        for _ in range(num_steps):
            actions = sample_space(
                env.unwrapped.single_action_space,
                device=env.unwrapped.device,
                batch_size=num_envs,
            )
            env.step(actions)

    # The worker's teardown, not a bare ``env.close()`` -- that is the path a
    # regression would actually appear in.
    if not abandon:
        force_clear_isaaclab_env(env)
    del env
    # Mirrors ScriptExecutor, which purges after every script so an interrupted
    # run cannot leave the cache pinning whatever was live.
    purge_omni_stat_cache()


def main() -> int:
    print("\n=== dex_scale env-teardown leak test ===")
    print(f"task       : {args.task}")
    print(f"num_envs   : {args.num_envs}")
    print(f"cycles     : {args.cycles}  (cycle 0 is warm-up)")
    print(f"steps/cycle: {args.steps}")
    print(f"slack      : {args.slack_mb} MB\n", flush=True)

    if args.cycles < 3:
        print("[error] need at least 3 cycles: one warm-up plus two to compare")
        return 1

    per_cycle: list[tuple[dict[str, int], int]] = []
    for i in range(args.cycles):
        # Abandon every second cycle, but never the last: a killed run leaves
        # its env resident until the next teardown collects it, so the verdict
        # is only meaningful after a cycle that actually tore down.
        abandon = args.abrupt and i % 2 == 1 and i < args.cycles - 1
        _one_cycle(args.task, "cuda", args.num_envs, args.steps, abandon)
        counts, mb = _live_counts(), _nvidia_smi_used_mb()
        per_cycle.append((counts, mb))
        live = " ".join(f"{k}={v}" for k, v in counts.items() if v)
        kind = "abandoned" if abandon else "clean    "
        print(f"[cycle {i} {kind}]  gpu={mb:5d} MB  survivors: {live or 'none'}",
              flush=True)

    base_counts, base_mb = per_cycle[1]
    last_counts, last_mb = per_cycle[-1]

    # Residue is the primary signal. A correct teardown leaves *nothing*, so a
    # non-zero count is a leak even when it stays flat: re-staging each cycle
    # can cap the survivors at a constant (one env retained rather than N),
    # which growth-only checks read as healthy.
    residue = {k: v for k, v in last_counts.items() if v}
    grown = {
        name: (base_counts[name], last_counts[name])
        for name in _TRACKED_CLASSES
        if last_counts[name] > base_counts[name]
    }
    mb_growth = last_mb - base_mb

    print(f"\n[verdict]  (after {args.cycles} cycles)")
    if residue:
        print(f"  SURVIVED teardown: {residue}")
    else:
        print("  nothing survived teardown")
    for name, (was, now) in grown.items():
        print(f"  GROWING  {name}: {was} -> {now}")
    print(f"  gpu growth since cycle 1: {mb_growth:+d} MB  "
          f"(budget: {args.slack_mb} MB)")

    leaked = bool(residue) or bool(grown) or mb_growth > args.slack_mb
    print(f"  RESULT: {'LEAK ❌' if leaked else 'CLEAN ✓'}", flush=True)
    return 1 if leaked else 0


if __name__ == "__main__":
    rc = 1
    try:
        rc = main()
    except Exception:
        traceback.print_exc()
    # ``simulation_app.close()`` tears the process down itself and reports its
    # own status, which would make every run look like a pass. Exiting straight
    # from here keeps the verdict as the process status so CI can gate on it;
    # the OS reclaims the GPU state either way.
    sys.stdout.flush()
    os._exit(rc)
