"""Exercise fresh → reuse → fresh requests through the real persistent worker.

Every completed script releases its environment objects. The worker must leave
its context, USD stage, prims and timeline untouched until the next submission.
The next request alone decides whether to rebuild or adopt that context.

A probe-only app wrapper records the idle state on the worker's main thread,
after ScriptExecutor drops script globals and collects garbage. Only then does
it enqueue the next request. No probe code prepares or tears down the sim.
Weak references check that preserving the scene did not retain env/scene objects;
repeated adoption checks both stepping and a bounded GPU-memory plateau.
Reuse is observed from before worker preparation through subsequent steps and idle:
physics setup, graph capture, spawning and cloning must not execute, and simulator
physics graphs/models and captured control buffers must keep their identity. Fresh
asset/data/physics-view wrappers are required and old camera outputs must collect.

    python scripts/utils/probe_reuse_then_plain.py --task Isaac-Ant-Direct \
        --device cuda:1 --num_envs 16 --steps 10 --reuse_cycles 3 --physics newton_mjwarp

Use ``--physics isaacsim_physx`` for the Isaac Sim PhysX backend. Omitting
``--physics`` preserves the task's registered physics default.
"""
import argparse
import gc
import json
import os
import tempfile
import time
import weakref
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", default="Isaac-Ant-Direct")
parser.add_argument("--num_envs", type=int, default=16)
parser.add_argument("--steps", type=int, default=10)
parser.add_argument("--physics", default=None,
                    help="Isaac Lab physics preset (e.g. newton_mjwarp or isaacsim_physx); omitted uses task default")
parser.add_argument("--reuse_cycles", type=int, default=3,
                    help="adopt cycles after each fresh build (at least 3 for a measured memory plateau)")
parser.add_argument("--timeout", type=float, default=900.0, help="seconds before the worker is forced to stop")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
if args.reuse_cycles < 3:
    parser.error("--reuse_cycles must be at least 3 to measure two or more plateau samples")
args.headless = True                     # IL3 reads headless off the namespace, not a CLI flag
app = AppLauncher(args).app

import omni.timeline  # noqa: E402
import omni.usd  # noqa: E402
import pynvml  # noqa: E402
import torch  # noqa: E402
from isaaclab.sim import SimulationContext  # noqa: E402
from probe_hot_sim_identity import (  # noqa: E402
    HotReuseMonitor,
    disposable_refs,
    entity_refs,
    identity_changes,
    sim_identity,
)

from dex_scale.server.sim_worker_registry import DexScaleSimWorkerRegistry  # noqa: E402
from dex_scale.sim_worker.worker import DexScaleSimWorker  # noqa: E402
from dex_scale.sim_worker.script_executor import (  # noqa: E402
    CREATE_NEW_STAGE_MARKER,
    REUSE_SIM_MARKER,
)

# The executor supplies dex_scale_sim_worker, simulation_app, gym and torch; headers carry
# only each request's parameters. The idle observer lives outside script globals.
SCRIPT_BODY = '''
import weakref

import omni.timeline
import omni.usd
from isaaclab.sim import SimulationContext
from isaaclab_tasks.utils import parse_env_cfg

from dex_scale.utils import sim_lifecycle
from dex_scale.utils.env_reuse import SimBuild

request = dex_scale_sim_worker.current_request
before = SimulationContext.instance()
record = {
    "tag": TAG,
    "reuse_sim": request.reuse_sim,
    "live_before": before is not None,
    "tag_before": getattr(before, "_probe_tag", None),
}
overrides = () if PHYSICS is None else (f"physics={PHYSICS}",)
cfg = parse_env_cfg(TASK, device=DEVICE, num_envs=NUM_ENVS, overrides=overrides)
cfg.sim.enable_stage_reuse = True
record["physics_preset"] = PHYSICS
record["physics_config"] = f"{type(cfg.sim.physics).__module__}.{type(cfg.sim.physics).__name__}"
build = SimBuild(task_id=TASK, env_cfg={"num_envs": NUM_ENVS},
                 sim_cfg={"device": DEVICE, "physics_preset": PHYSICS})
env = sim_lifecycle.create_or_adopt_env(
    reuse_sim=request.reuse_sim, reuse_build=build, build_env=lambda: gym.make(TASK, cfg=cfg),
    describe=f"[{TAG}] adopting the hot sim", log=print, app=simulation_app)
after = SimulationContext.instance()
record["physics_manager"] = f"{after.physics_manager.__module__}.{after.physics_manager.__name__}"
record["adopted"] = before is not None and after is before
record["env_sim_is_live_context"] = env.unwrapped.sim is after
dex_scale_sim_worker.probe.observe_environment(record, env, after, "construction")
after._probe_tag = TAG

obs, _ = env.reset()
first = obs["policy"].clone()
for _ in range(STEPS):
    obs, *_ = env.step(torch.as_tensor(env.action_space.sample(), device=DEVICE))
record["physics_stepping"] = not torch.allclose(first, obs["policy"])
record["physics_dt_ok"] = after.physics_manager.get_physics_dt() == after.cfg.dt
entity_refs, identity = dex_scale_sim_worker.probe.observe_environment(record, env, after, "stepping")

stage = omni.usd.get_context().get_stage()
prims = tuple(str(prim.GetPath()) for prim in stage.Traverse())
timeline = omni.timeline.get_timeline_interface()
playing, stopped = timeline.is_playing(), timeline.is_stopped()
refs = {"env": weakref.ref(env), "unwrapped_env": weakref.ref(env.unwrapped),
        "scene": weakref.ref(env.unwrapped.scene)}
sim_lifecycle.release_environment(env)
sim_lifecycle.clear_process_caches()
env = None
record["release_kept_context"] = SimulationContext.instance() is after
record["release_kept_stage"] = omni.usd.get_context().get_stage() == stage
record["release_kept_prims"] = tuple(str(prim.GetPath()) for prim in stage.Traverse()) == prims
record["release_kept_timeline"] = (timeline.is_playing(), timeline.is_stopped()) == (playing, stopped)
record["prim_count"] = len(prims)
dex_scale_sim_worker.probe.finished_script(record, after, stage, prims, (playing, stopped), refs, entity_refs, identity)
'''

FRESH_TAGS = ("A", "C")
SCRIPTS: list[tuple[str, bool]] = (
    [("A", False)] + [(f"B{i}", True) for i in range(1, args.reuse_cycles + 1)]
    + [("C", False), ("D", True)] + [(f"E{i}", True) for i in range(1, args.reuse_cycles + 1)])


def retained_owners(ref) -> list[str]:
    """Describe retained objects without storing their owners in probe results."""
    value = ref()
    if value is None:
        return []
    owners = []
    for holder in gc.get_referrers(value):
        if isinstance(holder, dict):
            keys = [str(key) for key, item in holder.items() if item is value]
            types = [f"{type(owner).__module__}.{type(owner).__name__}"
                     for owner in gc.get_referrers(holder) if not isinstance(owner, (dict, list))]
            owners.append(f"dict keys={keys} owners={types}")
        else:
            owners.append(f"{type(holder).__module__}.{type(holder).__name__}")
    return owners


class IdleProbeApp:
    """Observe the real worker's idle update without changing its lifecycle."""

    def __init__(self, out: Path) -> None:
        self.out = out
        self.worker: DexScaleSimWorker | None = None
        self.pending = None
        self.idle_since: float | None = None
        self.next_script = 0
        self.deadline = time.monotonic() + args.timeout
        self.records: list[dict] = []
        self.monitor: HotReuseMonitor | None = None
        self.last_identity: dict | None = None
        self.last_context_ref: weakref.ReferenceType | None = None
        self.last_disposable_refs = {}

    def observe_environment(self, record, env, context, phase):
        refs = entity_refs(env)
        identity = sim_identity(context, env=env, include_graph_buffers=record["reuse_sim"] or phase == "stepping")
        if record["reuse_sim"]:
            if self.last_identity is None or self.monitor is None:
                raise RuntimeError("Reuse ran without a prior allocation snapshot and active monitor")
            changes = identity_changes(self.last_identity, identity)
            record[f"{phase}_kept_physics_and_graph_buffers"] = not changes
            record[f"{phase}_identity_changes"] = changes
        elif phase == "construction" and self.last_identity is not None:
            record["fresh_replaced_context"] = context is not self.last_context_ref()
            record["fresh_replaced_physics"] = identity["physics"] != self.last_identity["physics"]
        record["entity_count"] = len(refs)
        owned_refs = disposable_refs(refs)
        if record["reuse_sim"] and phase == "construction":
            record["fresh_asset_and_view_wrappers"] = (
                bool(self.last_disposable_refs)
                and all(ref() is None for ref in self.last_disposable_refs.values())
                and all(ref() is not None for ref in owned_refs.values())
                and {name for name in owned_refs if not name.startswith("image:")}
                    == {name for name in self.last_disposable_refs if not name.startswith("image:")})
        if phase == "stepping":
            record["asset_view_ref_count"] = sum(name.startswith("view:") for name in owned_refs)
            record["image_output_ref_count"] = sum(name.startswith("image:") for name in owned_refs)
        record["physics_identity"] = identity["physics"]
        return owned_refs, identity

    def finished_script(self, record, context, stage, prims, timeline_state, refs, entities, identity) -> None:
        changes = identity_changes(identity, sim_identity(context))
        record["release_kept_physics_and_graph_buffers"] = not changes
        record["release_identity_changes"] = changes
        self.pending = record, context, stage, prims, timeline_state, refs, entities, identity
        self.idle_since = None

    def queue_next(self) -> None:
        tag, reuse_sim = SCRIPTS[self.next_script]
        if reuse_sim:
            if self.monitor is not None:
                raise RuntimeError("Previous reuse monitor was not closed")
            self.monitor = HotReuseMonitor(omni.usd.get_context().get_stage())
        marker = REUSE_SIM_MARKER if reuse_sim else CREATE_NEW_STAGE_MARKER
        header = (f"{marker}\nTAG = {tag!r}\nDEVICE = {args.device!r}\nTASK = {args.task!r}\n"
                  f"NUM_ENVS = {args.num_envs}\nSTEPS = {args.steps}\nPHYSICS = {args.physics!r}\n")
        (self.worker.script_dir / f"{self.next_script:02d}_{tag}.py").write_text(header + SCRIPT_BODY)
        self.next_script += 1

    def update(self) -> None:
        app.update()
        if self.worker is None or self.worker.executor.current_request is not None:
            return
        if self.pending is not None:
            if self.idle_since is None:
                self.idle_since = time.monotonic()
            if time.monotonic() - self.idle_since < 0.2:
                return
            record, context, stage, prims, timeline_state, refs, entities, identity = self.pending
            self.pending = None
            current_stage = omni.usd.get_context().get_stage()
            timeline = omni.timeline.get_timeline_interface()
            record.update(
                idle_kept_context=SimulationContext.instance() is context,
                idle_kept_stage=current_stage == stage,
                idle_kept_prims=current_stage is not None and
                    tuple(str(prim.GetPath()) for prim in current_stage.Traverse()) == prims,
                idle_kept_timeline=(timeline.is_playing(), timeline.is_stopped()) == timeline_state,
                env_objects_collected=all(ref() is None for ref in refs.values()),
                retained_objects=[name for name, ref in refs.items() if ref() is not None],
            )
            changes = identity_changes(identity, sim_identity(context))
            record["idle_kept_physics_and_graph_buffers"] = not changes
            record["idle_identity_changes"] = changes
            record["asset_view_objects_collected"] = all(ref() is None for ref in entities.values())
            record["image_outputs_collected"] = all(ref() is None for name, ref in entities.items()
                                                       if name.startswith("image:"))
            record["retained_asset_view_objects"] = [name for name, ref in entities.items() if ref() is not None]
            self.last_disposable_refs = entities
            self.last_identity = sim_identity(context)
            self.last_context_ref = weakref.ref(context)
            if self.monitor is not None:
                record["hot_operations"] = self.monitor.close()
                self.monitor = None
                record["reuse_performed_no_rebuild"] = not record["hot_operations"]["calls"]
                record["reuse_performed_no_prim_resync"] = record["hot_operations"]["usd_resync_count"] == 0
            if not record["env_objects_collected"] or not record["asset_view_objects_collected"]:
                record["retained_owners"] = {name: retained_owners(ref) for name, ref in {**refs, **entities}.items()
                                             if ref() is not None}
            torch.cuda.synchronize(args.device)
            record["torch_mb"] = torch.cuda.memory_allocated(args.device) / 2**20
            pynvml.nvmlInit()
            handle = pynvml.nvmlDeviceGetHandleByUUID(f"GPU-{torch.cuda.get_device_properties(args.device).uuid}")
            record["process_mb"] = next(
                p.usedGpuMemory for p in pynvml.nvmlDeviceGetComputeRunningProcesses(handle)
                if p.pid == os.getpid()) / 2**20
            with self.out.open("a") as f:
                f.write(json.dumps(record) + "\n")
            self.records.append(record)
            print(f"[probe idle] {record}", flush=True)
            passed = all(record[f"{phase}_kept_{part}"] for phase in ("release", "idle")
                         for part in ("context", "stage", "prims", "timeline", "physics_and_graph_buffers"))
            if record["reuse_sim"]:
                passed = passed and all(record[key] for key in (
                    "construction_kept_physics_and_graph_buffers", "stepping_kept_physics_and_graph_buffers",
                    "reuse_performed_no_rebuild", "reuse_performed_no_prim_resync", "fresh_asset_and_view_wrappers"))
            if not passed or not record["env_objects_collected"] or not record["asset_view_objects_collected"]:
                self.worker.shutdown_requested = True
            elif self.next_script < len(SCRIPTS):
                self.queue_next()
            else:
                self.worker.shutdown_requested = True
        if list(self.worker.failed_dir.glob("*.py")) or time.monotonic() >= self.deadline:
            print("[probe] Script failed or deadline exceeded; stopping worker", flush=True)
            self.worker.shutdown_requested = True


def lifecycle_checks(records: list[dict]) -> dict[str, bool]:
    checks: dict[str, bool] = {}
    previous_tag = None
    for record in records:
        tag = record["tag"]
        if tag in FRESH_TAGS:
            checks[f"{tag}_built_fresh"] = not record["live_before"] and not record["adopted"]
            if tag == "C":
                checks["C_replaced_context_and_physics"] = (
                    record["fresh_replaced_context"] and record["fresh_replaced_physics"])
        else:
            checks[f"{tag}_adopted_{previous_tag}_context"] = (
                record["live_before"] and record["tag_before"] == previous_tag and record["adopted"]
                and record["env_sim_is_live_context"])
            checks[f"{tag}_no_physics_setup_capture_spawn_clone"] = record["reuse_performed_no_rebuild"]
            checks[f"{tag}_no_usd_prim_resync"] = record["reuse_performed_no_prim_resync"]
            checks[f"{tag}_construction_preserved_physics_graph_buffers"] = record["construction_kept_physics_and_graph_buffers"]
            checks[f"{tag}_stepping_preserved_physics_graph_buffers"] = record["stepping_kept_physics_and_graph_buffers"]
        checks[f"{tag}_release_preserved_scene"] = all(record[f"release_kept_{part}"]
                                                       for part in ("context", "stage", "prims", "timeline"))
        checks[f"{tag}_idle_preserved_scene"] = all(record[f"idle_kept_{part}"]
                                                    for part in ("context", "stage", "prims", "timeline"))
        if record["reuse_sim"]:
            checks[f"{tag}_fresh_asset_view_wrappers"] = record["fresh_asset_and_view_wrappers"]
        checks[f"{tag}_env_objects_collected"] = record["env_objects_collected"]
        checks[f"{tag}_asset_data_view_objects_collected"] = record["asset_view_objects_collected"]
        checks[f"{tag}_camera_outputs_collected"] = record["image_outputs_collected"]
        checks[f"{tag}_release_preserved_physics_graph_buffers"] = record["release_kept_physics_and_graph_buffers"]
        checks[f"{tag}_idle_preserved_physics_graph_buffers"] = record["idle_kept_physics_and_graph_buffers"]
        checks[f"{tag}_created_asset_views"] = record["entity_count"] > 0 and record["asset_view_ref_count"] > 0
        checks[f"{tag}_scene_has_prims"] = record["prim_count"] > 10
        previous_tag = tag
    checks["physics_live_every_script"] = all(r["physics_stepping"] and r["physics_dt_ok"] for r in records)
    return checks


def memory_checks(records: list[dict]) -> dict[str, bool]:
    by_tag = {r["tag"]: r for r in records}
    hot = [r["torch_mb"] for r in records]
    checks = {"torch_flat_across_idle_states": max(hot) - min(hot) < 8.0}
    for series in ("B", "E"):
        footprint = [by_tag[f"{series}{i}"]["process_mb"] for i in range(1, args.reuse_cycles + 1)]
        tail = footprint[len(footprint) // 2:]      # growth must stop: the later adopts hold a plateau
        span = max(tail) - min(tail) if tail else float("inf")
        print(f"[probe] {series} process memory: {footprint} MB; "
              f"plateau_samples={len(tail)}, plateau_span={span:.1f} MB", flush=True)
        checks[f"process_plateaus_over_{series}_adopts"] = len(tail) >= 2 and span < 64.0
    return checks


def main() -> int:
    root = Path(tempfile.mkdtemp(prefix="probe_reuse_then_plain_"))
    DexScaleSimWorkerRegistry.REGISTRY_DIR = root / "registry"       # never touch the live /tmp/dex_workers
    out = root / "records.jsonl"
    probe = IdleProbeApp(out)
    worker = DexScaleSimWorker(
        script_dir=str(root / "queue"), completed_dir=str(root / "completed"), failed_dir=str(root / "failed"),
        polling_interval=0.2, simulation_app=probe, args_cli=args, enable_http=False)
    probe.worker = worker
    worker.executor.probe = probe
    probe.queue_next()
    try:
        worker.run()
    finally:
        if probe.monitor is not None:
            probe.monitor.close()
            probe.monitor = None
    worker.stop()
    live_after_exit = SimulationContext.instance() is not None

    for error in sorted(worker.failed_dir.glob("*.error")):
        print(f"[probe] {error.name}:\n{error.read_text()}", flush=True)
    records = [json.loads(line) for line in out.read_text().splitlines()] if out.exists() else []
    for r in records:
        print(f"[probe] {r['tag']:>2} reuse_sim={r['reuse_sim']!s:5} live_before={r['live_before']!s:5} "
              f"adopted={r['adopted']!s:5} idle_stage={r['idle_kept_stage']!s:5} "
              f"torch={r['torch_mb']:.2f} MB process={r['process_mb']:.0f} MB", flush=True)

    checks = {"every_script_ran": [r["tag"] for r in records] == [tag for tag, _ in SCRIPTS],
              "worker_exit_dropped_hot_context": not live_after_exit}
    if checks["every_script_ran"]:
        checks.update(lifecycle_checks(records))
        checks.update(memory_checks(records))
    for name, passed in checks.items():
        print(f"[probe] {'OK  ' if passed else 'FAIL'} {name}", flush=True)
    ok = all(checks.values())
    print(f"\nRESULT: {'REUSE-THEN-PLAIN OK' if ok else 'REUSE-THEN-PLAIN FAILED'} "
          f"({sum(checks.values())}/{len(checks)} checks; records in {out})", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    app.close(exit_code=main())
