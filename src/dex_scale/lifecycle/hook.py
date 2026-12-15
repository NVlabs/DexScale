"""Hook, HookContext, HookSpec, Phase — the lifecycle primitives.

Design contract:

- :class:`Hook` is the user-facing base class. Subclasses override the
  ``on_<process>_<lifecycle>`` methods they care about. Unimplemented
  phases stay as the base class's no-op and are skipped at dispatch
  time (so a hook only pays for the phases it actually handles).
- :class:`HookContext` is what every handler receives. Same three
  guaranteed fields (``phase``, ``source``, ``run_dir``) on every call;
  phase-specific extras live in the open ``data`` dict.
- :class:`HookSpec` references a :class:`Hook` *subclass* directly (not
  a string). Cross-process serialization is the framework's problem —
  see :meth:`HookSpec.to_wire` / :meth:`HookSpec.from_wire`.
- :class:`Phase` is a ``StrEnum`` so phase comparisons stay typed but
  serialize to their dotted-string form for the wire.

Only phases with an actual fire site in :class:`Learner` /
:class:`Rollout` appear in :class:`Phase` and on
:class:`Hook`. To add a phase:

1. Add the enum member to :class:`Phase`.
2. Add the matching ``on_<phase>`` no-op default to :class:`Hook`.
3. Add the :func:`dispatch` call at the firing site in the learner or rollout.

Pre-declaring phases we haven't decided to fire is dead surface — wait
for the concrete need.
"""
from __future__ import annotations

import importlib
import traceback
from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING, Any, Dict, List, Type

if TYPE_CHECKING:
    from dex_scale.learners import Learner
    from dex_scale.rollouts import Rollout


class Phase(str, Enum):
    """Lifecycle phase identifier — dotted ``<process>.<lifecycle>``.

    Inherits from ``str`` so the value round-trips cleanly through JSON
    / argparse / pickle while keeping enum-typed comparisons in user
    code (``ctx.phase is Phase.LEARNER_SETUP_COMPLETE`` works).
    """

    ROLLOUT_SETUP_COMPLETE = "rollout.setup_complete"
    LEARNER_SETUP_COMPLETE = "learner.setup_complete"
    LEARNER_FIRST_UPDATE = "learner.first_update"

    @property
    def method_name(self) -> str:
        """``"on_rollout_setup_complete"`` etc. — the :class:`Hook` method
        the dispatcher calls for this phase."""
        return f"on_{self.value.replace('.', '_')}"


@dataclass(init=False)
class HookContext:
    """What every hook handler receives.

    Three guaranteed fields plus an open ``data`` dict for the
    phase-specific extras the framework populates (e.g. ``iteration``
    + ``path`` for a future ``LEARNER_CHECKPOINT_SAVED`` phase). The
    ``data`` keys are documented next to each firing site, not on this
    class — keeps the type signature uniform across phases.

    Access process-specific state through :attr:`source`: e.g.
    ``ctx.source.env`` on the rollout side, ``ctx.source.logger`` on the
    learner side. The context itself stays the same shape regardless
    of which process the hook is running in.
    """

    phase: Phase
    source: Learner | Rollout | None
    run_dir: str
    data: Dict[str, Any] = field(default_factory=dict)

    def __init__(
        self,
        phase: Phase,
        source: Learner | Rollout | None = None,
        run_dir: str | None = None,
        data: dict[str, Any] | None = None,
    ) -> None:
        if run_dir is None:
            raise TypeError("HookContext requires run_dir")
        self.phase = phase
        self.source = source
        self.run_dir = run_dir
        self.data = {} if data is None else data



class Hook:
    """Base class for learner and rollout lifecycle extensions.

    Subclass and override the ``on_<process>_<lifecycle>`` method(s)
    for the phases you care about. Defaults are no-ops, so a hook only
    pays the cost of phases it explicitly implements. A single
    instance lives for the lifetime of the learner or rollout, so handlers
    can carry state across phases (e.g. cache a directory path in
    ``on_*_setup_complete`` and reuse it later).

    Example::

        class UploadArtifactsDir(Hook):
            def __init__(self, subdir: str = "artifacts"):
                self.subdir = subdir

            def on_learner_first_update(self, ctx):
                d = os.path.join(ctx.run_dir, self.subdir)
                if os.path.isdir(d):
                    for f in sorted(os.listdir(d)):
                        ctx.source.logger.save_file(os.path.join(d, f))

    Reference this class from an experiment config via
    :class:`HookSpec`::

        hooks = [HookSpec(UploadArtifactsDir, args={"subdir": "exports"})]
    """

    # Only phases with an actual fire site. The dispatcher checks
    # ``is`` identity against these base methods to skip un-overridden
    # phases — so subclassing without overriding either costs zero per
    # phase fire.
    def on_rollout_setup_complete(self, ctx: HookContext) -> None: pass
    def on_learner_setup_complete(self, ctx: HookContext) -> None: pass
    def on_learner_first_update(self, ctx: HookContext) -> None: pass


@dataclass
class HookSpec:
    """Declarative reference to a :class:`Hook` subclass + init args.

    Carries the *class object* (not a string), so IDE goto-definition
    / refactor-rename / type-checking work at the call site. The
    cross-process wire format encodes the class as
    ``(module, qualname)`` internally — users never type those.

    Args:
        cls:  The :class:`Hook` subclass. Must be importable from the
              worker process (i.e. live in an installed package or in
              a module the worker imports at setup time — same
              constraint as any pickled class reference).
        args: ``**kwargs`` passed to ``cls(...)`` when the learner or rollout
              instantiates the hook. Must be JSON-serialisable (the
              experiment config travels across the wire as JSON).
    """

    cls: Type[Hook]
    args: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not (isinstance(self.cls, type) and issubclass(self.cls, Hook)):
            raise TypeError(
                f"HookSpec.cls must be a subclass of dex_scale.lifecycle.Hook; "
                f"got {self.cls!r}."
            )

    # ─── Wire format (orchestrator → worker, JSON-safe) ───────────────────
    #
    # The class object can't ride a JSON-encoded CLI arg, so the spec
    # encodes the class as its (module, qualname) and re-imports on the
    # receiving side. Users never see this — it's purely an internal
    # serialization concern of dex_scale's orchestrator.

    def to_wire(self) -> Dict[str, Any]:
        """Encode for the orchestrator → worker JSON CLI arg."""
        return {
            "module":   self.cls.__module__,
            "qualname": self.cls.__qualname__,
            "args":     dict(self.args),
        }

    @classmethod
    def from_wire(cls, payload: Dict[str, Any]) -> "HookSpec":
        """Reconstruct from a :meth:`to_wire` payload."""
        hook_cls = _resolve_hook_class(payload["module"], payload["qualname"])
        return cls(cls=hook_cls, args=dict(payload.get("args") or {}))


def _resolve_hook_class(module_name: str, qualname: str) -> Type[Hook]:
    """Import + walk dotted qualname → :class:`Hook` subclass."""
    obj: Any = importlib.import_module(module_name)
    for part in qualname.split("."):
        obj = getattr(obj, part)
    if not (isinstance(obj, type) and issubclass(obj, Hook)):
        raise TypeError(
            f"{module_name}.{qualname} resolved to {obj!r}, "
            f"which is not a dex_scale.lifecycle.Hook subclass."
        )
    return obj


# ─── Dispatch ─────────────────────────────────────────────────────────────


def instantiate_hooks(specs: List[HookSpec]) -> List[Hook]:
    """Construct one :class:`Hook` instance per spec.

    Logs and skips on construction failure; the learner or rollout shouldn't die
    because a single hook's constructor blew up.
    """
    hooks: List[Hook] = []
    for spec in specs:
        try:
            hooks.append(spec.cls(**spec.args))
        except Exception as e:
            print(f"[Hook] Failed to construct {spec.cls.__name__}({spec.args!r}): {e}")
            traceback.print_exc()
    return hooks


def dispatch(
    hooks: List[Hook],
    phase: Phase,
    source: Learner | Rollout | None = None,
    run_dir: str | None = None,
    **data: Any,
) -> None:
    """Fire ``phase`` on every hook that implements it.

    Skips hooks where the matching ``on_<phase>`` method wasn't
    overridden (still resolves to :class:`Hook`'s no-op default).
    Exceptions in a single hook are logged and swallowed — a broken
    hook never kills the learner or rollout loop.
    """
    method_name = phase.method_name
    base_default = getattr(Hook, method_name, None)
    ctx = HookContext(phase=phase, source=source, run_dir=run_dir, data=dict(data))

    for hook in hooks:
        bound = getattr(hook, method_name, None)
        if bound is None:
            continue
        # ``bound.__func__`` is the unbound function on the class;
        # compare against :class:`Hook`'s default to detect override.
        if base_default is not None and getattr(bound, "__func__", bound) is base_default:
            continue
        try:
            bound(ctx)
        except Exception as e:
            print(f"[Hook] {type(hook).__name__}.{method_name} raised: {e}")
            traceback.print_exc()
