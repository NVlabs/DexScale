"""Persistent workers using Isaac Lab's native environment detach/reuse APIs.

Job completion releases environment and asset views while physics and captured
graph storage remain owned by the simulation. Compatible incoming jobs bind
fresh views to that runtime; fresh jobs and worker exit use full teardown.
Isaac Lab owns view and backend lifetimes; this module chooses when to reuse.

Env factories seed Replicator from their final config with
:func:`seed_replicator_from_env`, on both fresh and adopted stages.
"""
from __future__ import annotations

import logging
import weakref
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import TYPE_CHECKING, TypeVar, cast

from dex_scale.utils.env_reuse import EnvReuseRefused, SimBuild, assert_env_reusable, to_plain

if TYPE_CHECKING:
    import gymnasium as gym
    from isaaclab.envs import DirectMARLEnvCfg, DirectRLEnv, DirectRLEnvCfg, ManagerBasedEnvCfg
    from isaaclab.sim import SimulationContext
    from isaacsim import SimulationApp

EnvT = TypeVar("EnvT")

logger = logging.getLogger(__name__)

REPLICATOR_SEED_SETTING = "/omni/replicator/globalSeed"
REPLICATOR_GRAPH_PATH = "/Replicator/SDGPipeline"


def _simulation_context() -> type[SimulationContext]:
    """Load after AppLauncher; no Kit dependency for a Newton context."""
    from isaaclab.sim import SimulationContext
    return SimulationContext


def live_sim_context() -> SimulationContext | None:
    """Return the live simulation, if a previous script left one."""
    return _simulation_context().instance()


# The build each live context was made from, so the next script can compare its
# config against the hot sim's without the previous env object (already torn
# down). Keyed weakly by the context so the entry dies with it. The worker
# hot-reloads dex_scale.* between scripts; re-executing this module keeps the
# existing mapping instead of starting empty.
_reuse_builds: weakref.WeakKeyDictionary[SimulationContext, SimBuild] = globals().get(
    "_reuse_builds", weakref.WeakKeyDictionary())


def record_reuse_build(build: SimBuild) -> None:
    """Remember the build the live SimulationContext was made from.

    Read back by :func:`get_reuse_build` on the next script to decide reuse.
    Without a live context nothing can be reused next time, so there is nothing
    to record.
    """
    sc = live_sim_context()
    if sc is not None:
        _reuse_builds[sc] = build


def get_reuse_build() -> SimBuild | None:
    """The build recorded for the live context, or ``None``."""
    sc = live_sim_context()
    return None if sc is None else _reuse_builds.get(sc)


def _pump(app: SimulationApp | None, n: int = 2) -> None:
    """Let Kit run the stop/clear callbacks it defers to its update loop."""
    if app is not None:
        for _ in range(n):
            app.update()


def full_teardown(*, app: SimulationApp | None = None) -> None:
    """Destroy simulation at the next fresh request, failure, or worker exit."""
    SimulationContext = _simulation_context()
    sc = SimulationContext.instance()
    if sc is None:
        return
    try:
        sc.stop()
    finally:
        # Native clear collects context cycles after dropping its singleton.
        # Do not keep the context reachable through this caller during that GC.
        del sc
        # A failing timeline/visualizer callback must not strand native resources.
        try:
            SimulationContext.clear_instance()
        except RuntimeError as err:
            if SimulationContext.instance() is not None:
                raise
            # Services can report errors after the instance has already been cleared.
            print(f"[sim_lifecycle] Warning: a service failed to close during full teardown: {err!r}")
        _pump(app)


def release_environment(env: gym.Env) -> None:
    """Detach native views without altering the live stage; caller drops the env."""
    u = cast("DirectRLEnv", env.unwrapped)
    u.detach()


def create_or_adopt_env(
    *,
    reuse_sim: bool,
    reuse_build: SimBuild,
    build_env: Callable[[], EnvT],
    describe: str | None = None,
    log: Callable[[str], None] = print,
    app: SimulationApp | None = None,
    on_decision: Callable[[str], None] | None = None,
    seed: int | None = None,
) -> EnvT:
    """Build an env, adopting the hot SimulationContext when eligible.

    The persistent worker's reuse decision, factored out so it is testable
    without an env class:

    - ``reuse_sim=False`` → tear any hot context fully down, build fresh.
    - else if a live context exists AND ``reuse_build`` matches the build recorded
      for it (:func:`dex_scale.utils.env_reuse.assert_env_reusable`; ``seed``
      allowlisted) → adopt the live context via :func:`adopt_live_sim_context`
      (reuse the context and USD stage).
    - else (no live context, or the guard refuses) → :func:`full_teardown` then
      build fresh.

    ``build_env`` is the caller's env factory (``gym.make`` / ``create_isaac_env``).
    Returns the env and records ``reuse_build`` for the next call's guard.

    ``seed`` is for factories whose final seed is already known. If a factory
    applies overrides or finalizes its config, omit it and use
    :func:`seed_replicator_from_env` at that factory's finalized-config boundary.
    This prevents a launcher seed from overriding the environment's effective seed.
    The supplied seed seeds replicator around ``build_env`` on both paths.
    Isaac Lab's ``DirectRLEnv.__init__`` calls ``rep.set_global_seed``, whose
    get-or-create graph lookup would author ``/Replicator/SDGPipeline`` on every build.
    Pre-setting the carb globalSeed makes that call return early, so a non-camera env
    gets no graph. A graph present after the build (a camera env's annotators, or the
    previous job's graph on an adopted stage) is then seeded with ``seed``. A missing
    or negative seed, or no Kit app, leaves replicator untouched.
    """
    # Isaac Lab resolves physics configuration in place during construction.
    # Compare and remember the authored inputs, never that mutated object.
    reuse_build = SimBuild(reuse_build.task_id, to_plain(reuse_build.env_cfg), to_plain(reuse_build.sim_cfg))
    has_live_context = live_sim_context() is not None
    reuse = False
    reason = "fresh stage requested" if not reuse_sim else "no compatible retained build"
    if has_live_context and reuse_sim:
        prev = get_reuse_build()
        if prev is not None:
            try:
                assert_env_reusable(prev, reuse_build)
                reuse = True
            except EnvReuseRefused as err:
                reason = f"reuse refused: {err}"
                log(f"{reason}; rebuilding automatically")

    seeded = seed is not None and seed >= 0 and preset_replicator_seed(int(seed))
    if reuse:
        if describe:
            log(describe)
        with adopt_live_sim_context():
            env = build_env()
    else:
        if has_live_context:
            full_teardown(app=app)
        env = build_env()
    if seeded:
        reseed_replicator_graph(int(seed))

    record_reuse_build(reuse_build)
    decision = "adopted retained simulation" if reuse else f"built fresh simulation ({reason})"
    log(decision)
    if on_decision is not None:
        on_decision(decision)
    return env


@contextmanager
def seed_replicator_from_env() -> Iterator[
    Callable[[DirectRLEnvCfg | DirectMARLEnvCfg | ManagerBasedEnvCfg], None]
]:
    """Seed around a successful build using its finalized-config callback.

    Preset before ``gym.make`` to avoid Replicator's graph creation before a stage
    exists. After construction, reseed only an existing graph. The launcher
    resolves its ``-1`` seed before the factory; an explicit final ``env.seed=-1``
    or ``None`` is left to the environment's existing semantics, not resolved here.
    """
    seeded_seed: int | None = None

    def on_env_cfg_finalized(env_cfg: DirectRLEnvCfg | DirectMARLEnvCfg | ManagerBasedEnvCfg) -> None:
        nonlocal seeded_seed
        seed = env_cfg.seed
        if seed is not None and seed >= 0 and preset_replicator_seed(seed):
            seeded_seed = seed

    yield on_env_cfg_finalized
    if seeded_seed is not None:
        reseed_replicator_graph(seeded_seed)


def preset_replicator_seed(seed: int) -> bool:
    """Write ``seed`` into the carb globalSeed setting before env construction; True when written.
    No carb, or carb importable without a running Kit app: nothing to seed, False."""
    try:
        import carb
        carb.settings.get_settings().set_int(REPLICATOR_SEED_SETTING, seed)
        return True
    except (ModuleNotFoundError, RuntimeError):
        return False


def replicator_graph_exists() -> bool:
    """Whether a replicator graph is already on the stage, WITHOUT creating one.
    ``omni.replicator.core.utils.get_graph`` is get-or-create and returns ``None`` without a USD
    stage, so it cannot be the probe; this performs the ``og.Controller().graph(path)`` check
    get_graph itself makes before it creates. False with no Kit, no stage, no OmniGraph or no graph."""
    try:
        import omni.graph.core as og
        import omni.usd
        stage = omni.usd.get_context().get_stage()
        if stage is None:
            return False
        return bool(og.Controller().graph(REPLICATOR_GRAPH_PATH))
    except Exception:  # noqa: BLE001 -- no Kit / no OmniGraph: no graph to seed
        return False


def reseed_replicator_graph(seed: int) -> bool:
    """After construction: if a replicator graph EXISTS, seed it; never create one.

    ``rep.set_global_seed`` returns before its graph write when the carb setting already equals the
    seed (the pre-set), so the setting is moved off the seed first, then set_global_seed writes both
    the setting and the graph variable. Its ``ValueError`` (the no-stage case) is caught and the
    pre-set restored. Logs one ``seeded`` / ``skipped`` line; True when a graph was seeded."""
    if not replicator_graph_exists():
        logger.info("No replicator graph on the stage, seed %d not applied (skipped)", seed)
        return False
    try:
        import carb
        import omni.replicator.core as rep
    except Exception:  # noqa: BLE001 -- no Kit / no replicator
        logger.info("Replicator unavailable, seed %d not applied (skipped)", seed)
        return False
    carb.settings.get_settings().set_int(REPLICATOR_SEED_SETTING, seed - 1 if seed > 0 else seed + 1)
    try:
        rep.set_global_seed(seed)
    except ValueError as e:
        carb.settings.get_settings().set_int(REPLICATOR_SEED_SETTING, seed)
        logger.info("set_global_seed(%d) skipped (%s)", seed, e)
        return False
    logger.info("Replicator graph seeded with %d", seed)
    return True


def clear_process_caches() -> None:
    """Purge reporting caches without touching retained simulation owners.

    View owners release their own camera outputs during detach. Global sweeps
    could also mutate arrays still referenced by the live physics graph.
    """
    from dex_scale.utils.isaaclab_cleanup import purge_omni_stat_cache  # noqa: PLC0415
    # Cached stat exceptions can retain frames from environment imports.
    purge_omni_stat_cache()


@contextmanager
def adopt_live_sim_context(*, scene_edit: Callable[[], None] | None = None) -> Iterator[None]:
    """Construct fresh wrappers around retained physics.

    An explicit USD-only ``scene_edit`` runs at the native headless PhysX edit
    boundary. It requires a retained context and advances physics twice. This
    low-level hook does not bypass experiment configuration compatibility checks.
    """
    sc = live_sim_context()
    if sc is None:
        if scene_edit is not None:
            raise RuntimeError("scene_edit requires a retained simulation context")
        yield
        return

    options = {} if scene_edit is None else {"scene_edit": scene_edit}
    with sc.reuse_stage(**options):
        yield
