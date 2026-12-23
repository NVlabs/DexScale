"""Read-only instrumentation for the persistent-worker reuse probe."""
from __future__ import annotations

import sys
import weakref
from collections import Counter


def entity_refs(env) -> dict[str, weakref.ReferenceType]:
    """Observe native lifecycle owners, including nested, non-scene wrappers."""
    refs = {}
    for entity in env.unwrapped.sim._environment_views:
        path = getattr(entity.cfg, "prim_path", type(entity).__name__)
        kind = f"{type(entity).__module__}.{type(entity).__name__}"
        refs[f"{kind}:{path}"] = weakref.ref(entity)
    return refs


def disposable_refs(refs: dict[str, weakref.ReferenceType]) -> dict[str, weakref.ReferenceType]:
    """Track wrappers, native views and camera outputs without extending their lives."""
    import torch
    import warp as wp
    from isaaclab.utils.warp import ProxyArray

    result = {}

    def image_refs(value, name, seen):
        if value is None or id(value) in seen:
            return
        seen.add(id(value))
        if isinstance(value, ProxyArray):
            result[name] = weakref.ref(value)
            image_refs(value.warp, f"{name}:warp", seen)
            image_refs(value._torch_cache, f"{name}:torch", seen)
        elif isinstance(value, (torch.Tensor, wp.array)):
            result[name] = weakref.ref(value)
            if isinstance(value, wp.array):
                image_refs(getattr(value, "_tensor", None), f"{name}:tensor_owner", seen)
                image_refs(value._ref, f"{name}:array_owner", seen)
            else:
                image_refs(value._base, f"{name}:tensor_owner", seen)
        elif isinstance(value, dict):
            for key, child in value.items():
                image_refs(child, f"{name}:{key}", seen)

    for name, ref in refs.items():
        entity = ref()
        if entity is None:
            continue
        result[f"entity:{name}"] = ref
        data = getattr(entity, "_data", None)
        if data is not None:
            result[f"data:{name}"] = weakref.ref(data)
            output = getattr(data, "output", {})
            image_refs(output, f"image:{name}", set())
        for field, value in vars(entity).items():
            if field in ("_root_view", "_root_physx_view", "_physics_view", "_contact_view", "_view"):
                if value is not None:
                    result[f"view:{name}:{field}"] = weakref.ref(value)
    return result


def _graph_addresses(bindings) -> dict[str, tuple]:
    """Serialize only the arrays that production explicitly promotes to graph storage."""
    from dataclasses import fields, is_dataclass

    import torch
    import warp as wp

    result = {}

    def visit(value, path):
        if isinstance(value, torch.Tensor):
            result[path] = (value.data_ptr(), tuple(value.shape), str(value.dtype))
        elif isinstance(value, wp.array):
            result[path] = (value.ptr, tuple(value.shape), str(value.dtype))
        elif is_dataclass(value):
            for item in fields(value):
                visit(getattr(value, item.name), f"{path}.{item.name}")
        elif isinstance(value, dict):
            for name, child in value.items():
                visit(child, f"{path}.{name}")

    visit(bindings, "graph")
    return result


def sim_identity(context, refs=None, *, env=None, include_graph_buffers=True) -> dict:
    """Snapshot persistent backend allocations; asset/view wrappers are disposable."""
    manager = context.backend_manager
    if manager.__module__.startswith("isaaclab_newton."):
        backend = manager.backend
        physics = {
            name: id(getattr(backend, name))
            for name in ("solver", "actuators", "contacts", "collision_pipeline", "model", "control")
        }
        physics["backend"] = id(backend)
        physics["graphs"] = {repr(key): id(graph) for key, graph in backend.graphs.items()}
        # A solver may swap the two state references while stepping.
        physics["state_ids"] = sorted(id(getattr(backend, name)) for name in ("state_0", "state_1"))
    elif manager.__module__.startswith("isaaclab_isaacsim."):
        physics = {"backend": id(manager.backend), "simulation_view": id(manager.get_physics_sim_view())}
    else:
        raise RuntimeError(f"Reuse probe does not support physics manager {manager}")

    graph_buffers = {}
    if include_graph_buffers and manager.__module__.startswith("isaaclab_newton."):
        graph_buffers = _graph_addresses(manager._articulation_graph_buffers)
    return {"physics": physics, "graph_buffers": graph_buffers}


def identity_changes(before: dict, after: dict) -> list[str]:
    """Require every backend object and graph-owned address to remain unchanged."""
    changed = []
    if before["physics"] != after["physics"]:
        changed.append("physics")
    if before["graph_buffers"] != after["graph_buffers"]:
        changed.append("graph_buffers")
    return changed


class HotReuseMonitor:
    """Observe real function execution, including beneath scoped constructor patches.

    Profiling records original Isaac Lab/Warp code entering, so lifecycle adapters
    can replace public methods with no-ops without hiding an executed rebuild.
    The monitor spans worker preparation, the script and subsequent idle updates.
    """

    def __init__(self, stage) -> None:
        from pxr import Tf, Usd

        self.calls: Counter[str] = Counter()
        self.reuse_requests: Counter[str] = Counter()
        self.constructors: Counter[str] = Counter()
        self.resynced_paths: list[str] = []
        self.resync_count = 0
        self.world_resync_count = 0
        self._previous_profile = sys.getprofile()
        if self._previous_profile is not None:
            raise RuntimeError("Reuse probe requires the main thread's profiler to be unused")
        self._notice = Tf.Notice.Register(Usd.Notice.ObjectsChanged, self._objects_changed, stage)
        sys.setprofile(self._profile)

    def _objects_changed(self, notice, _stage) -> None:
        paths = [str(path) for path in notice.GetResyncedPaths() if path.IsPrimPath()]
        self.resync_count += len(paths)
        self.world_resync_count += sum(path == "/World" or path.startswith("/World/") for path in paths)
        self.resynced_paths.extend(paths[:max(0, 20 - len(self.resynced_paths))])

    def _profile(self, frame, event, _arg) -> None:
        if event != "call":
            return
        module = frame.f_globals.get("__name__", "")
        name = frame.f_code.co_name
        operation = None
        if module.startswith(("isaaclab.physics.", "isaaclab_newton.physics.", "isaaclab_isaacsim.physics.")):
            if name in {"initialize", "reset", "close", "stop", "play", "start_simulation", "initialize_solver",
                        "set_decimation", "_warmup_and_create_views", "_build_solver"}:
                operation = "physics_lifecycle"
            elif name == "_capture_graph":
                operation = "graph_capture"
        elif module == "isaaclab.sim.simulation_context" and name in {
            "reset", "stop", "play", "clear_stage", "clear_instance"
        }:
            operation = "context_lifecycle"
        elif module.startswith(("warp.", "torch.cuda.")) and name in {"capture_begin", "capture_end"}:
            # Render and sensor-read graphs may use fresh output allocations.
            # The retained physics/actuator graph must never be recaptured.
            caller = frame.f_back
            while caller is not None:
                caller_module = caller.f_globals.get("__name__", "")
                if caller_module == "isaaclab_newton.physics.newton_backend" and caller.f_code.co_name == "capture_graph":
                    # The shared helper also serves disposable query buffers. A BVH refit
                    # calls it from the backend itself, so still counts as physics work.
                    owner = caller.f_back
                    if owner is not None and owner.f_globals.get("__name__", "").startswith(
                        ("isaaclab_newton.renderers.", "isaaclab_newton.sensors.")
                    ):
                        operation = None
                        break
                if (caller_module.startswith(("isaaclab_newton.physics.", "isaaclab_isaacsim.physics."))
                        or ".actuators." in caller_module):
                    operation = "graph_capture"
                caller = caller.f_back
        elif module.startswith(("isaaclab.cloner", "isaaclab_newton.cloner", "isaaclab_isaacsim.cloner")):
            if name in {"replicate", "usd_replicate", "newton_physics_replicate", "_replicate_newton",
                        "replicate_builder_mapping"}:
                operation = "clone"
        elif ".sim.spawners." in module and name.startswith(("spawn_", "_spawn_")):
            operation = "spawn"
        elif name == "__init__" and module in {
            "isaaclab.assets.asset_base", "isaaclab.sensors.sensor_base", "isaaclab.terrains.terrain_importer"
        }:
            self.constructors[f"{module}.{name}"] += 1
        elif name == "__init__" and type(frame.f_locals.get("self")).__name__.endswith("View"):
            if module.startswith(("isaaclab", "newton.", "omni.physics.tensors")):
                self.constructors[f"view:{module}.{type(frame.f_locals.get('self')).__name__}"] += 1
        if operation is not None:
            # Native reuse executes ordinary constructors. Their guarded public
            # requests are permitted; backend work, graph capture and stage
            # authoring are observed independently below those entry points.
            guarded_request = (
                (module == "isaaclab.cloner.replicate_session" and name == "replicate")
                or (module == "isaaclab.cloner.usd" and name == "usd_replicate")
                or (module == "isaaclab.sim.spawners.from_files.from_files" and name == "spawn_ground_plane")
                or (module.startswith("isaaclab_newton.physics.") and name == "set_decimation")
                or (module == "isaaclab.physics.physics_manager" and name == "set_decimation")
                or (module == "isaaclab.sim.simulation_context" and name == "reset")
            )
            if guarded_request:
                from isaaclab.sim import SimulationContext

                context = SimulationContext.instance()
                if context is not None and context.is_reusing_stage:
                    self.reuse_requests[f"{module}.{name}"] += 1
                    return
            self.calls[f"{operation}:{module}.{name}"] += 1

    def result(self) -> dict:
        return {"calls": dict(self.calls), "reuse_requests": dict(self.reuse_requests),
                "constructors": dict(self.constructors), "usd_resync_count": self.resync_count,
                "world_resync_count": self.world_resync_count,
                "usd_resynced_paths": self.resynced_paths.copy()}

    def close(self) -> dict:
        sys.setprofile(self._previous_profile)
        self._notice.Revoke()
        return self.result()
