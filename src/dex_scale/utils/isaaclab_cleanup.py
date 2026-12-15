"""Safely close an IsaacLab env inside a long-lived worker.

Mirrors IsaacLab's iterative-env teardown pattern (verified leak-free by
``tests/test_env_close_memory_leak.py`` on Isaac-Ant).

Earlier Isaac Lab versions needed the app-control-on-stop handle nulled first,
because ``sim.clear_instance()`` fired a timeline STOP callback whose default
handler shut the Kit app down — fatal in a worker meant to outlive the env.
Isaac Lab 3's ``SimulationContext.stop`` subscribes to nothing, so there is no
handler left to disarm.

After ``env.close()`` we run process-global sweeps for state that
``DirectRLEnv.close()`` doesn't touch: replicator caches, render-product
``HydraTexture`` wrappers, leftover singletons.

Env-object reference cleanup is the *caller's* responsibility — see
``dex_worker/script_executor.py::_drop_worker_refs_to_script``.
"""
from __future__ import annotations

import gc
from typing import Any

import torch

_SINGLETON_TARGETS = (
    # (qualified module prefix, tensor attribute names)
    ("isaaclab.terrains.terrain_importer",
     ("env_origins", "terrain_origins", "terrain_levels", "terrain_types")),
)


def _stop_simulation_and_close_env(env: Any) -> bool:
    """Close the inner env."""
    try:
        from isaaclab.sim import SimulationContext
    except Exception:
        return False
    sim = SimulationContext.instance()
    if sim is None:
        return False

    inner = env
    for attr in ("env", "unwrapped"):
        nxt = getattr(inner, attr, None)
        if nxt is not None and nxt is not inner:
            inner = nxt
    try:
        inner.close()
    except Exception as e:
        print(f"[isaaclab_cleanup] inner env close failed: {e!r}")
    return True


def _purge_isaaclab_singletons() -> int:
    """Release terrain tensors left reachable after environment teardown."""
    n = 0
    for obj in gc.get_objects():
        try:
            tmod = type(obj).__module__
        except Exception:
            continue
        for prefix, attrs in _SINGLETON_TARGETS:
            if tmod != prefix:
                continue
            for attr in attrs:
                v = getattr(obj, attr, None)
                if isinstance(v, torch.Tensor):
                    try:
                        setattr(obj, attr, None)
                        n += 1
                    except Exception:
                        pass
            break
    return n


def _destroy_render_products() -> int:
    """Destroy every live ``HydraTexture`` (vision tasks)."""
    try:
        from omni.replicator.core.scripts.utils.viewport_manager import HydraTexture
    except Exception:
        return 0
    n = 0
    for obj in gc.get_objects():
        try:
            if isinstance(obj, HydraTexture) and obj.hydra_texture is not None:
                obj.destroy()
                n += 1
        except Exception:
            continue
    return n


def _purge_replicator_annotator_cache() -> bool:
    """Clear replicator's process-global ``AnnotatorCache.annotators`` dict."""
    try:
        from omni.replicator.core.scripts.utils.annotator_utils import AnnotatorCache
        AnnotatorCache.clear()
        return True
    except Exception:
        return False


# Isaac Lab camera-side holders of per-env image tensors. ``CameraData``
# / ``TiledCameraData`` carry the images directly in an ``output`` dict;
# ``Camera`` / ``TiledCamera`` sensors hold a ``_data`` (or ``data``)
# attribute pointing at a Data instance. We match by class name +
# ``isaaclab.*`` module prefix to avoid same-named classes elsewhere.
_CAMERA_DATA_CLASSES = ("CameraData", "TiledCameraData")
_CAMERA_SENSOR_CLASSES = ("Camera", "TiledCamera")


def _clear_output_dict(data_obj) -> bool:
    """Clear the ``output`` dict on a CameraData-like object. Returns True
    iff a non-empty dict was cleared."""
    out = getattr(data_obj, "output", None)
    if isinstance(out, dict) and out:
        try:
            out.clear()
            return True
        except Exception:
            pass
    return False


def _purge_camera_buffers(*, exclude_ids: set[int] | None = None) -> int:
    """Clear the per-env image tensor dict on every Isaac Lab camera
    sensor / data object in the process.

    The big per-env tensors (``(N, H, W, C)`` RGB / depth /
    segmentation, typically ~14-42 MB each for a 192-env stereo
    setup) live in ``CameraData.output`` — a ``dict[str, Tensor]``
    populated each render. The sensor wrapper (``TiledCamera`` /
    ``Camera``) holds the Data instance via ``._data`` / ``.data``;
    we walk both so we catch the buffers whether the sensor or its
    data class is the gc-visible owner.

    ``exclude_ids`` protects simulator-owned cameras and their data while a
    persistent worker retains its visualizers. Returns cleared dict count.
    """
    n_cleared = 0
    for obj in gc.get_objects():
        if exclude_ids is not None and id(obj) in exclude_ids:
            continue
        try:
            cname = type(obj).__name__
        except Exception:
            continue
        if cname not in _CAMERA_DATA_CLASSES and cname not in _CAMERA_SENSOR_CLASSES:
            continue
        # ``type(obj).__module__`` can be a ``getset_descriptor`` (not a
        # string) for some heap-walker hits, e.g. unbound descriptors
        # from C extensions. Guard the prefix check so this doesn't
        # crash the whole cleanup chain.
        try:
            if not type(obj).__module__.startswith("isaaclab."):
                continue
        except Exception:
            continue
        try:
            if cname in _CAMERA_DATA_CLASSES:
                if _clear_output_dict(obj):
                    n_cleared += 1
            else:  # sensor wrapper — walk into the data class
                for attr in ("_data", "data"):
                    data_obj = getattr(obj, attr, None)
                    if data_obj is None:
                        continue
                    if exclude_ids is not None and id(data_obj) in exclude_ids:
                        break
                    if _clear_output_dict(data_obj):
                        n_cleared += 1
                    break
        except Exception:
            continue
    return n_cleared


def _release_physics_manager_sim() -> int:
    """Drop the physics manager's cached ``SimulationContext``.

    ``PhysicsManager`` holds the active sim in a class variable and clears it
    only when ``close()`` finds ``sim.physics_manager is cls``. That guard does
    not fire in practice: after ``env.close()`` the class variable is still set
    even though ``SimulationContext._instance`` is ``None``, and calling
    ``sim.physics_manager.close()`` by hand does not clear it either. Clearing
    it directly releases the sim, its interactive scene, the articulations and
    their warp arrays -- otherwise they stay resident for the life of the
    worker. The backend teardown itself already ran via ``clear_instance``;
    only the stale cache is left.
    """
    from isaaclab.physics.physics_manager import PhysicsManager

    if PhysicsManager._sim is None:
        return 0
    PhysicsManager._sim = None
    PhysicsManager._cfg = None
    return 1


def _pump_app_updates(num_frames: int) -> int:
    """Let Kit run the teardown it defers to its update loop.

    ``env.close()`` mostly *queues* work: USD stage close, PhysX release, Fabric
    and replicator resource drops all execute on a later app update. A
    persistent worker sits idle between scripts and never pumps that loop, so
    the queued teardown would otherwise never run and its GPU memory stays
    resident for the life of the process.
    """
    import omni.kit.app

    app = omni.kit.app.get_app()
    for _ in range(num_frames):
        app.update()
    return num_frames


def purge_omni_stat_cache() -> int:
    """Drop Kit's memoised ``os.stat`` failures.

    Kit installs ``omni.ext._impl.stat_cache`` on CPython's import path and
    memoises failed stats as exception *objects*. An exception owns its
    traceback, and every frame strongly references ``f_back``, so storing one
    pins the whole call stack that triggered the import; re-raising it on a
    later hit appends further stacks to the same object. Isaac Lab 3 resolves
    its physics backend through lazy ``import_module`` calls made from inside
    ``env.__init__``, so the pinned stack is the env constructor -- it holds the
    env, sim, scene and their warp arrays (~700 MB per rollout). Reloading our
    own modules before each script re-probes those paths, so the cost recurs
    per run. Kit only invalidates the cache on an app update, which never
    happens while a worker sits idle between scripts.
    """
    try:
        from omni.ext._impl.stat_cache import refresh_stat_cache, reset_stat_cache
    except Exception:
        return 0
    reset_stat_cache()
    refresh_stat_cache()
    return 1


def _teardown_fabrics_sim() -> dict:
    """Call fabrics-sim's optional ``teardown_all`` hook.

    ``fabrics_sim/cleanup.py`` nulls tensor attrs on every live
    ``Kinematics`` / ``TaskmapContainer`` / fabric-term instance —
    releases ~50 MB per Kuka-Allegro env. No-op if the cleanup module
    isn't present (older fabrics-sim install).
    """
    try:
        from fabrics_sim.cleanup import teardown_all
        return teardown_all()
    except Exception:
        return {}


def force_clear_isaaclab_env(env: Any) -> dict:
    """Close *env* and sweep process-global IsaacLab state.

    Returns counters for diagnostic logging. Safe on non-IsaacLab envs.
    """
    counts = {
        "sim_stopped": 0,
        "render_products": 0,
        "singletons": 0,
        "rep_cache": 0,
        "camera_buffers": 0,
        "stat_cache": 0,
        "app_updates": 0,
        "physics_manager": 0,
        "fabrics_sim": {},
    }

    # Each step wrapped independently so one failure doesn't poison the
    # rest of the cleanup chain. A crash in (say) ``_purge_camera_buffers``
    # would otherwise skip the fabrics-sim teardown and leak its state
    # every cycle.
    def _safe(key, fn, *args):
        try:
            counts[key] = fn(*args)
        except BaseException as e:
            print(f"[isaaclab_cleanup] {key} failed: {type(e).__name__}: {e}")

    if env is not None:
        _safe("sim_stopped", lambda e: int(_stop_simulation_and_close_env(e)), env)
        _safe("app_updates", _pump_app_updates, 4)
    _safe("render_products", _destroy_render_products)
    _safe("singletons", _purge_isaaclab_singletons)
    _safe("rep_cache", lambda: int(_purge_replicator_annotator_cache()))
    _safe("camera_buffers", _purge_camera_buffers)
    _safe("stat_cache", purge_omni_stat_cache)
    _safe("fabrics_sim", _teardown_fabrics_sim)
    _safe("physics_manager", _release_physics_manager_sim)
    _safe("app_updates", _pump_app_updates, 4)
    return counts
