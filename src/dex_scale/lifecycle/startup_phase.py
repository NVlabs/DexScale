"""The learner's fleet startup phase, as one collaborator.

``Learner.setup()`` needs a shared clock for the env_info and ready
waits, an abort span that publishes this rank's cause to peers, and the ready
wait itself. :class:`StartupPhase` carries them; :class:`NullStartupPhase`
stands in when the barrier is off, so the boot sequence reads the same either way.
"""
from __future__ import annotations

import contextlib
import os
import signal
import threading
import time
from collections.abc import Callable, Iterator, Mapping
from typing import Any

from dex_scale.lifecycle.startup_barrier import StartupBarrier, StartupBarrierError, barrier_enabled
from dex_scale.utils.distributed import is_torchrun_launched
from dex_scale.utils.startup_budgets import budget

Log = Callable[[str], None]


def learner_ready_budget(config: Mapping[str, Any]) -> float:
    """``--learner_ready_timeout`` as the orchestrator passed it (0 = barrier off).

    The runner's argparse already types the flag as float, so anything else
    here is a stub or a bug: fail loud instead of turning the barrier off
    behind a healthy-looking log. The env override is resolved once, in the
    orchestrator; the learner reads only its argv.
    """
    raw = config.get("learner_ready_timeout")
    if raw is None:
        return 0.0
    return budget("learner_ready_timeout", raw, zero_ok=True)


def session_stop_requested(session) -> bool:
    """The learner session (``LearnerSession``) carries the cooperative stop: ``LearnerManager.stop``
    sets ``stop_requested``, ``dex_scale stop`` marks the endpoint ``stopped``. Polled
    by the barrier wait so a stop landing in the env-skew window ends it now."""
    if session is None:
        return False
    endpoint = session.read()
    return endpoint is not None and (bool(endpoint.stop_requested) or endpoint.state == "stopped")


class NullStartupPhase:
    """Barrier off: node-local budgets, no fleet clock, a pass-through span."""

    def remaining(self) -> float | None:
        return None

    @contextlib.contextmanager
    def covering(self) -> Iterator[None]:
        yield

    def wait(self) -> None:
        return None


class StartupPhase:
    """Barrier on: one clock, an abort span, the ready wait."""

    def __init__(self, barrier: StartupBarrier, budget_s: float, *, rank: int, log: Log = print,
                 should_abort: Callable[[], bool] | None = None):
        self.barrier = barrier
        self.budget_s = float(budget_s)
        self.rank = int(rank)
        self._log = log
        # Polled beside the store: a cooperative stop must end the wait now, not after
        # the 60 s grace the signal path pays.
        self._should_abort = should_abort
        # One clock for the env_info wait and the barrier, armed when the barrier opened.
        self.deadline: float = time.monotonic() + self.budget_s
        # Set when the fleet wait returned; barrier.ready_marked flips when it STARTS.
        self._fleet_ready = False

    def remaining(self) -> float | None:
        """Fleet budget left; at least 1 s so a spent clock fails on the next poll, not hangs."""
        return max(1.0, self.deadline - time.monotonic())

    @contextlib.contextmanager
    def covering(self) -> Iterator[None]:
        """Any exit (exception, SIGTERM) publishes the reason first, so peers still polling fail
        with a cause instead of at their deadline. After the fleet wait, an ordinary failure
        (pg init, CUDA, model build) is first checked against the store: a peer that died there
        has published why, and this rank's generic pg-timeout error is only the symptom."""
        published: list[str] = []

        def _abort(reason: str) -> None:
            if published:
                return
            published.append(reason)
            try:
                self.barrier.abort(reason)
            except Exception as e:  # noqa: BLE001 — never mask the original exit
                self._log(f"[Learner rank={self.rank}] could not publish startup abort: {e}")

        def _when() -> str:
            if self._fleet_ready:
                return "after fleet ready (process group / policy build)"
            return "waiting for peers" if self.barrier.ready_marked else "before ready"

        on_main = threading.current_thread() is threading.main_thread()
        prev = None
        if on_main:
            def _on_term(signum, frame):
                _abort(f"rank {self.rank} got SIGTERM {_when()}")
                raise SystemExit(128 + signum)
            prev = signal.signal(signal.SIGTERM, _on_term)
        try:
            yield
        except StartupBarrierError:
            raise                               # another rank's abort or the fleet deadline
        except BaseException as e:  # noqa: BLE001 — SystemExit / KeyboardInterrupt too
            if self._fleet_ready and isinstance(e, Exception):
                cause = None
                try:
                    cause = self.barrier.peer_abort()
                except Exception as store_err:  # noqa: BLE001 — never mask the original failure
                    self._log(f"[Learner rank={self.rank}] could not read startup abort keys: {store_err}")
                if cause:
                    raise StartupBarrierError(f"startup aborted by: {cause}") from e
            try:
                text = str(e)                   # arbitrary user code: must not replace e
            except Exception:  # noqa: BLE001
                text = type(e).__name__
            _abort(f"rank {self.rank} exited {_when()}: {type(e).__name__}: {text}")
            raise
        finally:
            if on_main:
                signal.signal(signal.SIGTERM, prev if prev is not None else signal.SIG_DFL)

    def wait(self) -> None:
        """Publish ready and block until every rank has, on the shared clock."""
        self.barrier.mark_ready()
        self._log(f"[Learner rank={self.rank}] ready; waiting for all {self.barrier.world_size} ranks "
                  f"(deadline in {self.deadline - time.monotonic():.0f}s)...")
        waited = self.barrier.wait_all(self.deadline, log=self._log, should_abort=self._should_abort)
        self._fleet_ready = True
        self._log(f"[Learner rank={self.rank}] ✓ fleet ready after {waited:.0f}s")


def open_startup_phase(*, rank: int, world_size: int, budget_s: float, run_id: str,
                       log: Log = print,
                       should_abort: Callable[[], bool] | None = None) -> StartupPhase | NullStartupPhase:
    """Client on the elastic agent's store, or the null phase when the barrier is off."""
    if not barrier_enabled(world_size=world_size, timeout_s=budget_s):
        if is_torchrun_launched() and int(world_size) > 1 and budget_s > 0:
            # The only way to get here: workers do not share the agent's store.
            log(f"[Learner rank={rank}] startup barrier OFF: TORCHELASTIC_USE_AGENT_STORE is not True "
                f"(nothing listens at MASTER_PORT); ranks join the process group unsynchronised")
        return NullStartupPhase()
    barrier = StartupBarrier.from_torchrun_env(rank=rank, world_size=world_size, run_id=run_id, log=log)
    log(f"[Learner rank={rank}] startup barrier on {os.environ['MASTER_ADDR']}:{os.environ['MASTER_PORT']} "
        f"({barrier.prefix}), budget {budget_s:.0f}s")
    return StartupPhase(barrier, budget_s, rank=rank, log=log, should_abort=should_abort)
