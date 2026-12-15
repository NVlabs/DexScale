"""Fleet-wide startup barrier for multi-node learners.

Why: each learner rank used to enter ``init_process_group`` as soon as ITS
OWN node's rollouts had published env_info. Nodes building different env
families arrive minutes apart, and the store rendezvous inside
``init_process_group`` is bounded by the process-group timeout, so the fast
ranks died before the slow ones arrived. Widening that timeout only trades
boot safety for a slow NCCL hang detector.

Fix: before the first torch collective every rank publishes ``ready/<rank>``
on the store torchrun's elastic agent already serves at
``MASTER_ADDR:MASTER_PORT`` (the same store ``env://`` init connects to) and
waits, with one shared deadline, for all ``world_size`` keys. Rank 0 names the
missing ranks while waiting. A rank that fails before it is ready publishes
``abort/<rank>`` so the fleet fails fast with the cause. Only after the
barrier does the learner enter ``init_process_group``; with every rank
present the rendezvous takes seconds and the process-group timeout stays
tight.

Store failures are never retried or worked around: the process group needs
the same store a few lines later, so a lost store is a boot failure.
"""
from __future__ import annotations

import os
import socket
import threading
import time
from collections.abc import Callable
from datetime import timedelta

import torch.distributed as dist

from dex_scale.utils.distributed import is_torchrun_launched

STORE_OP_TIMEOUT_S = 60.0
_EXPIRED_GRACE_S = 5.0          # a healthy store answers a check() well inside this once the deadline passed
# Headroom the store constructor gets ON TOP of its client timeout. torch retries a refused
# connect on its own backoff, which overshoots that timeout (a CLOSED port surfaces at ~100 s,
# not at STORE_OP_TIMEOUT_S), and the backoff is not proportional - at a 2 s timeout the first
# retry alone adds ~2.3 s, so a multiplier cannot separate the two cases. A fixed margin lets
# torch's own error - the one carrying the --local_addr hint below - be what a refused or
# RST-visible store produces. The bound exists for the case torch never ends at all: a socket
# that ACCEPTS and never answers, which is exactly how a SIGSTOPped or partitioned rank-0 agent
# looks to the kernel (the handshake completes, so the client timeout never fires).
_CONNECT_OVERSHOOT_S = 60.0


class StartupBarrierError(RuntimeError):
    """The fleet did not become ready: a rank aborted or the deadline passed."""


def _bounded_call(op: str, fn: Callable[[], object], budget_s: float, on_timeout: str):
    """Run ``fn`` on a daemon thread; raise ``StartupBarrierError(on_timeout)`` if it outlives
    ``budget_s``. The thread is a daemon precisely because the call it carries may never
    return: a store that accepted the connection and went silent leaves it parked in the
    kernel's retransmit window, and the process must still be able to exit."""
    result: list = []

    def _run():
        try:
            result.append(fn())
        except BaseException as e:  # noqa: BLE001 — re-raised on the caller's thread
            result.append(e)

    t = threading.Thread(target=_run, name=f"dex-startup-barrier-{op}", daemon=True)
    t.start()
    t.join(timeout=budget_s)
    if t.is_alive():
        raise StartupBarrierError(on_timeout)
    if isinstance(result[0], BaseException):
        raise result[0]
    return result[0]


def barrier_enabled(*, world_size: int, timeout_s: float) -> bool:
    """On only under torchrun, with more than one rank and a positive budget.

    Also requires the workers to share the elastic agent's TCPStore
    (``TORCHELASTIC_USE_AGENT_STORE=True``, torchrun's default): that store
    is the one this barrier connects to at MASTER_ADDR:MASTER_PORT. With
    sharing disabled nothing listens there and the barrier is off.
    """
    shared_store = os.environ.get("TORCHELASTIC_USE_AGENT_STORE", "").lower() == "true"
    # ``timeout_s`` is a parsed budget (dex_scale.utils.startup_budgets.budget):
    # a non-number here is a caller bug, not "off".
    return (is_torchrun_launched() and shared_store
            and int(world_size) > 1 and float(timeout_s) > 0.0)


class StartupBarrier:
    """``mark_ready`` / ``wait_all(deadline)`` / ``abort(reason)`` on one TCPStore."""

    def __init__(self, store: dist.Store, rank: int, world_size: int, run_id: str,
                 restart_count: int = 0, log_every_s: float = 60.0, poll_s: float = 2.0):
        self.store = store
        self.rank = int(rank)
        self.world_size = int(world_size)
        self.log_every_s = float(log_every_s)
        self.poll_s = float(poll_s)
        # Run-scoped like torchrun's rdzv_id, and attempt-scoped: a restarted
        # attempt must not see the previous attempt's ready/abort keys.
        self.prefix = f"dex_scale_barrier/{run_id}/{int(restart_count)}"
        self.ready_marked = False

    @classmethod
    def from_torchrun_env(cls, rank: int, world_size: int, run_id: str,
                          op_timeout_s: float = STORE_OP_TIMEOUT_S,
                          log: Callable[[str], None] = print, **kw) -> StartupBarrier:
        """Client on the elastic agent's store at MASTER_ADDR:MASTER_PORT.

        MASTER_ADDR is the rendezvous-rank-0 agent's hostname unless torchrun got
        ``--local_addr`` (LearnerManager passes this node's routable IP): a pod in
        another workflow cannot resolve a hostname, and torch's own error for that
        is a socket timeout with a frame dump. Name the endpoint and the fix.

        The constructor is bounded like every other store op. Its own ``timeout``
        bounds connects and RST-visible deaths, NOT a socket that accepts and never
        answers - the very failure this module exists for - so an unbounded
        constructor would hang the learner here, before the barrier's first log
        line and before any abort span, until the orchestrator's own wait.
        """
        addr, port = os.environ["MASTER_ADDR"], int(os.environ["MASTER_PORT"])
        connect_budget = float(op_timeout_s) + _CONNECT_OVERSHOOT_S
        # Logged BEFORE the blocking call: the "startup barrier on ..." line is only
        # reached once the store answered, so without this a hang leaves no trace of
        # which endpoint it was waiting on.
        log(f"[Learner rank={rank}] connecting to the rendezvous agent's store at {addr}:{port} "
            f"(bounded by {connect_budget:.0f}s)")
        def unreachable(e: BaseException) -> StartupBarrierError:
            return StartupBarrierError(
                f"rank {rank}: cannot reach the rendezvous agent's store at {addr}:{port} "
                f"({type(e).__name__}: {str(e).splitlines()[0] if str(e) else ''}). MASTER_ADDR is the "
                f"rendezvous-rank-0 agent's hostname unless torchrun got --local_addr <routable ip> "
                f"(LearnerManager passes it for multi-node launches); a pod in another workflow "
                f"cannot resolve a hostname")

        # Resolve FIRST. torch re-enters getaddrinfo on its own retry after a jittered delay, so an
        # unresolvable MASTER_ADDR surfaces at 120-180 s - past the connect bound below, where it
        # would read as a silent store with no --local_addr hint. Resolving here names it at once.
        try:
            _bounded_call("getaddrinfo", lambda: socket.getaddrinfo(addr, port, type=socket.SOCK_STREAM),
                          float(op_timeout_s),
                          f"rank {rank}: resolving MASTER_ADDR {addr!r} did not finish within "
                          f"{float(op_timeout_s):.0f}s (DNS unresponsive). MASTER_ADDR is the rendezvous-rank-0 "
                          f"agent's hostname unless torchrun got --local_addr <routable ip>")
        except (socket.gaierror, UnicodeError) as e:     # UnicodeError: a DNS label over 63 chars
            raise unreachable(e) from e
        try:
            store = _bounded_call(
                "TCPStore",
                lambda: dist.TCPStore(addr, port, world_size, is_master=False,
                                      timeout=timedelta(seconds=op_timeout_s), wait_for_workers=False),
                connect_budget,
                f"rank {rank}: store not answering at {addr}:{port} within {connect_budget:.0f}s "
                f"({addr} resolved). Either the socket accepted and the store never replied - a stopped "
                f"or partitioned rank-0 agent - or the connection never completed (a closed port or a "
                f"host that drops packets; torch's own connect retries can outlast this bound). Check "
                f"that {addr}:{port} is the live rendezvous agent")
        except StartupBarrierError:
            raise
        except Exception as e:
            raise unreachable(e) from e
        restart = int(os.environ.get("TORCHELASTIC_RESTART_COUNT", "0") or 0)
        return cls(store, rank, world_size, run_id, restart_count=restart, **kw)

    def _bounded(self, op: str, fn: Callable[[], object], deadline: float):
        """Run one store call on a daemon thread, bounded by ``min(deadline, now + op timeout)``.

        The client timeout bounds connects and RST-visible deaths only. A store
        host that stopped answering (a SIGSTOPped or partitioned rank-0 agent -
        the multi-node failure this barrier exists for) leaves the call in the
        kernel's TCP retransmit for 15-30 min with no log line. A healthy store
        answers in milliseconds, so one op never legitimately needs more than
        STORE_OP_TIMEOUT_S: bounding each op by that surfaces a dead store in
        60 s wherever the fleet deadline stands, and keeps ``should_abort``
        polled at least that often. Once the deadline has passed a healthy
        store still gets a short grace, so an abort is seen even then.
        """
        now = time.monotonic()
        return _bounded_call(
            op, fn,
            max(_EXPIRED_GRACE_S, min(deadline, now + STORE_OP_TIMEOUT_S) - now),
            f"store unresponsive: {op}() still outstanding after "
            f"{min(STORE_OP_TIMEOUT_S, max(0.0, deadline - now)):.0f}s "
            f"(the rendezvous agent's store is up but not answering; a stopped or partitioned rank-0 node)")

    def _check(self, keys: list[str], deadline: float) -> bool:
        return bool(self._bounded("check", lambda: self.store.check(keys), deadline))

    def _get(self, key: str, deadline: float) -> bytes:
        return self._bounded("get", lambda: self.store.get(key), deadline)

    def _key(self, kind: str, rank: int) -> str:
        return f"{self.prefix}/{kind}/{rank}"

    def _set(self, key: str, value: bytes) -> None:
        self._bounded("set", lambda: self.store.set(key, value), time.monotonic() + STORE_OP_TIMEOUT_S)

    def mark_ready(self) -> None:
        self._set(self._key("ready", self.rank), str(time.time()).encode())
        self.ready_marked = True

    def abort(self, reason: str) -> None:
        """Bounded like every other op: on a dead rank-0 store the exiting rank must not
        sit in the retransmit window publishing a cause nobody can read (the abort span
        swallows the resulting StartupBarrierError and re-raises the original exit)."""
        self._set(self._key("abort", self.rank), str(reason)[:2000].encode())
        self._set(f"{self.prefix}/abort_any", b"1")

    def _present(self, kind: str, deadline: float) -> list[int]:
        return [r for r in range(self.world_size) if self._check([self._key(kind, r)], deadline)]

    def _aborts(self, deadline: float, exclude: int | None = None) -> str:
        parts = []
        for r in self._present("abort", deadline):
            if r == exclude:
                continue
            parts.append(f"rank {r} ({self._get(self._key('abort', r), deadline).decode(errors='replace')})")
        return "; ".join(parts) or "?"

    def peer_abort(self) -> str | None:
        """Another rank's published cause, or None. For the span after
        ``wait_all`` returned (``create_policy`` / process-group init), where a
        peer's death no longer fails this rank's wait."""
        bound = time.monotonic() + STORE_OP_TIMEOUT_S
        if not self._check([f"{self.prefix}/abort_any"], bound):
            return None
        causes = self._aborts(bound, exclude=self.rank)
        return None if causes == "?" else causes

    def wait_all(self, deadline: float, log: Callable[[str], None] = print,
                 should_abort: Callable[[], bool] | None = None) -> float:
        """Block until every rank is ready; return seconds waited.

        ``deadline`` is absolute ``time.monotonic()`` seconds, shared with the
        env_info wait that preceded it. Raises :class:`StartupBarrierError`
        on any rank's abort or when the deadline passes, naming the missing
        ranks. The store is polled at least once, so an abort is seen even
        when the deadline has already passed. ``should_abort`` is polled
        beside the store (a cooperative stop: ``learner stop / restart /
        abort``, ``dex_scale stop``) and raises a plain ``RuntimeError`` so
        the caller's abort span publishes it as this rank's cause.
        """
        t0 = time.monotonic()
        last_log = t0
        # mark_ready lands tens of ms apart across ranks, and the loop checks once before its
        # first sleep: a flat poll_s made every rank but the last pay the full 2 s on every
        # learner start and restart. Back off to it instead. The delay is CARRIED, not recomputed
        # from a count: 0.1 * 2 ** n converts an unbounded int to float and raised OverflowError on
        # the 1025th poll, ~34 min into a wait the 3600 s default allows.
        delay = 0.1
        all_ready = [self._key("ready", r) for r in range(self.world_size)]
        abort_any = f"{self.prefix}/abort_any"
        while True:
            if should_abort is not None and should_abort():
                raise RuntimeError("stop requested during startup")
            if self._check([abort_any], deadline):
                raise StartupBarrierError(f"startup aborted by: {self._aborts(deadline)}")
            waited = time.monotonic() - t0
            if self._check(all_ready, deadline):
                if self.rank == 0:
                    log(f"[StartupBarrier] all {self.world_size} ranks ready after {waited:.0f}s")
                return waited
            expired = time.monotonic() >= deadline
            if expired or (self.rank == 0 and time.monotonic() - last_log >= self.log_every_s):
                present = set(self._present("ready", deadline))
                missing = [r for r in range(self.world_size) if r not in present]
                if not missing:
                    continue
                shown = ", ".join(str(r) for r in missing[:16]) + (", ..." if len(missing) > 16 else "")
                if expired:
                    raise StartupBarrierError(
                        f"startup barrier timeout after {waited:.0f}s: {len(missing)}/{self.world_size} "
                        f"rank(s) never published ready: [{shown}]")
                log(f"[StartupBarrier] {len(present)}/{self.world_size} ranks ready after {waited:.0f}s; "
                    f"waiting for rank(s) [{shown}] (deadline in {deadline - time.monotonic():.0f}s)")
                last_log = time.monotonic()
            time.sleep(min(self.poll_s, delay))
            delay = min(self.poll_s, delay * 2)
