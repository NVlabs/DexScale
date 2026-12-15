"""StartupBarrier (dex_scale.lifecycle.startup_barrier) + the learner's StartupPhase around it
(dex_scale.lifecycle.startup_phase, driven by Learner.setup).

Each test is named for the failure it would have caught:

* lane C, 2026-09-12: fast ranks entered ``init_process_group`` minutes before
  the slow env-family node and died at the store rendezvous timeout.
* a restarted torchrun attempt reading the previous attempt's ready keys would
  make the barrier a silent no-op.
* a rank that dies before it is ready used to leave every other rank waiting
  to the deadline with no cause in any log.

CPU only: a real c10d TCPStore server in-process, barrier clients in threads.
"""
from __future__ import annotations

import os
import signal
import socket
import threading
import time
from datetime import timedelta

import pytest
import torch.distributed as dist

from dex_scale.learners.base import Learner
from dex_scale.lifecycle.startup_barrier import StartupBarrier, StartupBarrierError, barrier_enabled
from dex_scale.lifecycle.startup_phase import NullStartupPhase, StartupPhase, learner_ready_budget, open_startup_phase


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture
def server():
    """Stand-in for torchrun's elastic-agent store."""
    store = dist.TCPStore("127.0.0.1", 0, 1, is_master=True, wait_for_workers=False)
    port = store.port
    yield port
    del store


def _client(port, op_timeout=5.0):
    return dist.TCPStore("127.0.0.1", port, 1, is_master=False,
                         timeout=timedelta(seconds=op_timeout), wait_for_workers=False)


def _barrier(port, rank, world, run_id="run", restart=0, log_every=60.0):
    return StartupBarrier(_client(port), rank, world, run_id, restart_count=restart,
                          log_every_s=log_every, poll_s=0.05)


def _deadline(s):
    return time.monotonic() + s


# ───────────────────────────── the barrier ─────────────────────────────

def test_late_rank_releases_all_ranks_together(server):
    """lane C: the slow node arrives late; nobody times out, everyone leaves together."""
    world, late = 4, 0.8
    waited, logs = {}, []

    def run(rank):
        b = _barrier(server, rank, world, log_every=0.2)
        if rank == 3:
            time.sleep(late)
        b.mark_ready()
        waited[rank] = b.wait_all(_deadline(20), log=logs.append)

    ts = [threading.Thread(target=run, args=(r,)) for r in range(world)]
    for t in ts:
        t.start()
    for t in ts:
        t.join(timeout=15)
    assert set(waited) == set(range(world))
    assert waited[0] >= late * 0.8 and waited[3] < 0.5
    # the rank-0 line names the stuck rank before the deadline
    assert any("waiting for rank(s) [3]" in m for m in logs), logs
    assert any("all 4 ranks ready" in m for m in logs)


def test_deadline_names_missing_ranks(server):
    b0, b1 = _barrier(server, 0, 3), _barrier(server, 1, 3)
    b0.mark_ready()
    b1.mark_ready()
    with pytest.raises(StartupBarrierError, match=r"1/3 rank\(s\) never published ready: \[2\]"):
        b0.wait_all(_deadline(0.5), log=lambda m: None)


def test_abort_fails_the_fleet_fast_with_the_cause(server):
    b0, b2 = _barrier(server, 0, 3), _barrier(server, 2, 3)
    b0.mark_ready()
    b2.abort("rank 2 exited before ready: TimeoutError: env info")
    t0 = time.monotonic()
    with pytest.raises(StartupBarrierError, match=r"aborted by: rank 2 \(rank 2 exited before ready: TimeoutError"):
        b0.wait_all(_deadline(30), log=lambda m: None)
    assert time.monotonic() - t0 < 5.0


def test_abort_is_seen_even_when_the_deadline_already_passed(server):
    """A rank finishing its build right at the deadline still reports the fleet's cause, not its own timeout."""
    b0, b1 = _barrier(server, 0, 2), _barrier(server, 1, 2)
    b1.abort("rank 1 got SIGTERM before ready")
    with pytest.raises(StartupBarrierError, match="aborted by: rank 1"):
        b0.wait_all(_deadline(-10), log=lambda m: None)


def test_restart_count_scopes_the_keys(server):
    """A restarted attempt must not be released by the previous attempt's ready keys."""
    old = _barrier(server, 1, 2, restart=0)
    old.mark_ready()
    b0 = _barrier(server, 0, 2, restart=1)
    b0.mark_ready()
    with pytest.raises(StartupBarrierError, match=r"never published ready: \[1\]"):
        b0.wait_all(_deadline(0.4), log=lambda m: None)
    assert b0.prefix.endswith("/1") and old.prefix.endswith("/0")


def test_run_id_scopes_the_keys(server):
    _barrier(server, 0, 1, run_id="run_A").mark_ready()
    b = _barrier(server, 0, 1, run_id="run_B")
    with pytest.raises(StartupBarrierError):
        b.wait_all(_deadline(0.3), log=lambda m: None)


def test_store_loss_raises_immediately_instead_of_waiting_to_the_deadline():
    store = dist.TCPStore("127.0.0.1", 0, 1, is_master=True, wait_for_workers=False)
    port = store.port
    b = _barrier(port, 0, 2)
    b.mark_ready()
    del store
    t0 = time.monotonic()
    with pytest.raises(Exception) as ei:
        b.wait_all(_deadline(60), log=lambda m: None)
    assert not isinstance(ei.value, StartupBarrierError)   # a store error, not "timeout"
    assert time.monotonic() - t0 < 30


def test_barrier_enabled_only_under_torchrun_with_peers_and_a_budget(monkeypatch):
    for k in ("TORCHELASTIC_RUN_ID", "TORCHELASTIC_RESTART_COUNT"):
        monkeypatch.delenv(k, raising=False)
    assert barrier_enabled(world_size=16, timeout_s=3600) is False      # not torchrun
    monkeypatch.setenv("TORCHELASTIC_RUN_ID", "r")
    monkeypatch.delenv("TORCHELASTIC_USE_AGENT_STORE", raising=False)
    assert barrier_enabled(world_size=16, timeout_s=3600) is False      # nothing listens at MASTER_PORT
    monkeypatch.setenv("TORCHELASTIC_USE_AGENT_STORE", "True")
    assert barrier_enabled(world_size=16, timeout_s=3600) is True
    assert barrier_enabled(world_size=1, timeout_s=3600) is False       # nobody to wait for
    assert barrier_enabled(world_size=16, timeout_s=0) is False         # off by config
    with pytest.raises(TypeError):                                      # a parsed budget, never None
        barrier_enabled(world_size=16, timeout_s=None)


def test_from_torchrun_env_uses_the_agent_store_and_restart_count(server, monkeypatch):
    monkeypatch.setenv("MASTER_ADDR", "127.0.0.1")
    monkeypatch.setenv("MASTER_PORT", str(server))
    monkeypatch.setenv("TORCHELASTIC_RESTART_COUNT", "2")
    b = StartupBarrier.from_torchrun_env(rank=0, world_size=1, run_id="zero_wr32_s1")
    assert b.prefix == "dex_scale_barrier/zero_wr32_s1/2"
    b.mark_ready()
    assert b.wait_all(_deadline(5), log=lambda m: None) < 5


def test_cooperative_stop_ends_the_wait_now_not_after_the_signal_grace(server):
    """LearnerManager.stop sets stop_requested on the session and waits 60 s before SIGINT;
    a rank in the barrier must see it at once. Plain RuntimeError, so the abort span publishes
    it as this rank's cause (not a StartupBarrierError, which would be swallowed as a peer's)."""
    b = _barrier(server, 0, 2)
    b.mark_ready()
    t0 = time.monotonic()
    with pytest.raises(RuntimeError, match="stop requested during startup"):
        b.wait_all(_deadline(30), log=lambda m: None, should_abort=lambda: True)
    assert time.monotonic() - t0 < 5.0
    # ...and through the phase, the enclosing abort span names it for the peers
    ph = _phase(server, 1, 2, run_id="coop")
    ph._should_abort = lambda: True
    with pytest.raises(RuntimeError, match="stop requested during startup"):
        with ph.covering():
            ph.wait()
    other = _barrier(server, 0, 2, run_id="coop")
    other.mark_ready()
    # "waiting for peers", not "after ready": the stop landed inside the wait, and an operator
    # reading "after ready (process group / policy build)" would go looking at pg init / CUDA.
    with pytest.raises(StartupBarrierError, match=r"rank 1 exited waiting for peers: RuntimeError: stop requested"):
        other.wait_all(_deadline(10), log=lambda m: None)


def test_session_stop_request_is_what_the_learner_polls():
    from types import SimpleNamespace

    from dex_scale.lifecycle.startup_phase import session_stop_requested
    assert session_stop_requested(None) is False
    assert session_stop_requested(SimpleNamespace(read=lambda: None)) is False
    assert session_stop_requested(SimpleNamespace(read=lambda: SimpleNamespace(stop_requested=False, state="starting"))) is False
    assert session_stop_requested(SimpleNamespace(read=lambda: SimpleNamespace(stop_requested=True, state="starting"))) is True
    assert session_stop_requested(SimpleNamespace(read=lambda: SimpleNamespace(stop_requested=False, state="stopped"))) is True


class _HangingStore:
    """A store whose host stopped answering: check() never returns (kernel retransmit)."""

    def __init__(self):
        self.release = threading.Event()

    def check(self, keys):
        self.release.wait()
        return False

    def set(self, k, v):
        self.release.wait()

    def get(self, k):
        return b""


def test_unresponsive_store_fails_at_the_deadline_instead_of_hanging_to_tcp_giveup(monkeypatch):
    """A SIGSTOPped / partitioned rank-0 agent leaves check() in TCP retransmit for 15-30 min with
    no log line. The bounded check raises at the deadline with a cause; peer_abort (no deadline of
    its own) is bounded by the store op timeout."""
    import dex_scale.lifecycle.startup_barrier as sb
    monkeypatch.setattr(sb, "_EXPIRED_GRACE_S", 0.2)
    monkeypatch.setattr(sb, "STORE_OP_TIMEOUT_S", 0.2)
    store = _HangingStore()
    b = StartupBarrier(store, rank=0, world_size=2, run_id="hang", poll_s=0.05)
    t0 = time.monotonic()
    with pytest.raises(StartupBarrierError, match="store unresponsive"):
        b.wait_all(_deadline(0.5), log=lambda m: None)
    assert time.monotonic() - t0 < 3.0                # the deadline plus the grace, not minutes
    t0 = time.monotonic()
    with pytest.raises(StartupBarrierError, match="store unresponsive: check"):
        b.wait_all(_deadline(3600), log=lambda m: None)      # far deadline: the op timeout bounds it
    assert time.monotonic() - t0 < 3.0
    t0 = time.monotonic()
    with pytest.raises(StartupBarrierError, match="store unresponsive"):
        b.peer_abort()
    assert time.monotonic() - t0 < 3.0
    # the exit path too: an abort nobody can read must not hold the exiting rank
    t0 = time.monotonic()
    with pytest.raises(StartupBarrierError, match="store unresponsive: set"):
        b.abort("rank 0 exited")
    assert time.monotonic() - t0 < 3.0
    ph = StartupPhase(b, 30.0, rank=0, log=lambda m: None)
    with pytest.raises(ValueError, match="the original exit"):            # not the store error
        with ph.covering():
            raise ValueError("the original exit")
    store.release.set()


def test_unreachable_rendezvous_agent_is_named_with_the_fix(monkeypatch):
    """Cross-workflow pods cannot resolve the rendezvous agent's hostname: torch's own error is a
    socket timeout with a frame dump, before the 'startup barrier on' line, and peers never see an
    abort. The connect names addr:port and --local_addr."""
    monkeypatch.setenv("MASTER_ADDR", "127.0.0.1")
    monkeypatch.setenv("MASTER_PORT", str(_free_port()))          # nothing listens here
    monkeypatch.setenv("TORCHELASTIC_RESTART_COUNT", "0")
    with pytest.raises(StartupBarrierError, match=r"cannot reach the rendezvous agent's store at 127\.0\.0\.1:\d+ .*--local_addr") as ei:
        StartupBarrier.from_torchrun_env(rank=3, world_size=4, run_id="x", op_timeout_s=2.0)
    assert ei.value.__cause__ is not None


def test_silent_store_socket_does_not_hang_the_constructor(monkeypatch):
    """The failure the module exists for: a SIGSTOPped or partitioned rank-0 agent. The kernel
    still completes the handshake, so the client timeout never fires and the constructor sat in
    the retransmit window -- before the 'startup barrier on' line and before any abort span, i.e.
    worse than the unbounded check() it replaced. Bounded now, and the log names the endpoint
    BEFORE the blocking call so a hang leaves a trace.

    A raw listen() that never accepts is the real shape; test_unresponsive_store_* uses a Python
    fake and never reaches this line. The call runs on a thread the TEST joins with its own bound:
    CI loads no pytest-timeout, so with the constructor bound reverted this must FAIL, not hang
    the job to its 30-minute limit."""
    silent = socket.socket()
    silent.bind(("127.0.0.1", 0))
    silent.listen(1)                       # backlog completes the handshake; nothing ever reads
    port = silent.getsockname()[1]
    monkeypatch.setenv("MASTER_ADDR", "127.0.0.1")
    monkeypatch.setenv("MASTER_PORT", str(port))
    monkeypatch.setenv("TORCHELASTIC_RESTART_COUNT", "0")
    # the margin torch's retry backoff needs on a CLOSED port (the test above) is what makes the
    # real bound 60 s + the client timeout; zero it so this case does not take a minute
    monkeypatch.setattr("dex_scale.lifecycle.startup_barrier._CONNECT_OVERSHOOT_S", 0.0)
    lines: list[str] = []
    outcome: list[BaseException | None] = []

    def construct():
        try:
            StartupBarrier.from_torchrun_env(rank=3, world_size=4, run_id="x", op_timeout_s=2.0,
                                             log=lines.append)
            outcome.append(None)
        except BaseException as e:  # noqa: BLE001 -- inspected on the test thread
            outcome.append(e)

    t = threading.Thread(target=construct, daemon=True)
    try:
        t.start()
        t.join(15.0)
        # bounded; unbounded it sat here until the orchestrator's own 6000 s wait
        assert not t.is_alive(), "from_torchrun_env still blocked on a silent socket after 15 s"
        assert isinstance(outcome[0], StartupBarrierError), outcome
        assert f"store not answering at 127.0.0.1:{port}" in str(outcome[0])
        assert any("connecting to the rendezvous agent's store" in m and str(port) in m for m in lines), lines
    finally:
        silent.close()


def test_unresolvable_master_addr_is_named_at_once_not_after_torchs_retry(monkeypatch):
    """torch re-enters getaddrinfo on its own retry after a jittered delay up to 60 s, so an
    unresolvable MASTER_ADDR surfaced at 120-180 s, past the connect bound, and read as a silent
    store without the --local_addr hint. Resolved up front, it is named in seconds."""
    monkeypatch.setenv("MASTER_ADDR", "dex-rdzv-agent.invalid")     # RFC 6761: never resolves
    monkeypatch.setenv("MASTER_PORT", str(_free_port()))
    monkeypatch.setenv("TORCHELASTIC_RESTART_COUNT", "0")
    # The same race at test scale: at a 20 s client timeout torch reports the bad name at ~26 s
    # (measured: its retry re-resolves), so with no margin the connect bound fires first and the
    # error would read "store not answering" -- unless the name is resolved before the connect.
    monkeypatch.setattr("dex_scale.lifecycle.startup_barrier._CONNECT_OVERSHOOT_S", 0.0)
    t0 = time.monotonic()
    with pytest.raises(StartupBarrierError, match=r"cannot reach .*dex-rdzv-agent\.invalid.*gaierror.*--local_addr"):
        StartupBarrier.from_torchrun_env(rank=3, world_size=4, run_id="x", op_timeout_s=20.0,
                                         log=lambda m: None)
    assert time.monotonic() - t0 < 10.0


def test_backoff_survives_a_wait_past_1100_polls(server, monkeypatch):
    """The poll delay was recomputed as 0.1 * 2 ** n: the int-to-float conversion raised
    OverflowError on poll 1025 (~34 min at poll_s 2.0, inside the 3600 s default), and covering()
    published it as the rank's cause -- the fleet died in the slow-node case the barrier exists
    for. Drive the real loop past 1100 polls on a fake clock: the deadline error, not overflow."""
    import dex_scale.lifecycle.startup_barrier as sb
    clock = [time.monotonic()]
    sleeps: list[float] = []

    class _Clock:
        @staticmethod
        def monotonic():
            return clock[0]

        @staticmethod
        def time():
            return time.time()

        @staticmethod
        def sleep(s):
            sleeps.append(s)
            clock[0] += s

    monkeypatch.setattr(sb, "time", _Clock)
    b = StartupBarrier(_client(server), 0, 2, "overflow", poll_s=2.0)   # rank 1 never arrives
    b.mark_ready()
    with pytest.raises(StartupBarrierError, match=r"1/2 rank\(s\) never published ready: \[1\]"):
        b.wait_all(clock[0] + 2400.0, log=lambda m: None)
    assert len(sleeps) > 1100, len(sleeps)
    assert max(sleeps) == 2.0 and sleeps[:3] == [0.1, 0.2, 0.4]


# ───────────────────────── the learner's StartupPhase ─────────────────────────

class _Learner(Learner):
    def load_algorithm_config(self):
        return {}

    def create_policy(self, env_info):
        pass

    def run(self):
        pass

    def get_extra_buffer_tensors(self, env_info):
        return []


def _learner(**config):
    lr = _Learner.__new__(_Learner)
    lr.config = dict(config)
    lr.rank = config.get("rank", 0)
    lr.world_size = config.get("world_size", 1)
    lr.distributed = config.get("distributed", False)
    lr.local_rank = 0
    lr.env_info = None
    lr._startup = NullStartupPhase()   # what __init__ installs; setup() opens the real one
    lr._session = None            # LearnerSession is built in __init__, which this stub skips
    lr._connection_generation = None
    lr.storage = None
    lr.policy_manager = None
    return lr


def _phase(port, rank, world, run_id="run", budget=30.0):
    """A StartupPhase on a fresh barrier client, silent."""
    return StartupPhase(_barrier(port, rank, world, run_id=run_id), budget, rank=rank, log=lambda m: None)


def _open(**config):
    lr = _learner(**config)
    return open_startup_phase(rank=lr.rank, world_size=lr.world_size, budget_s=learner_ready_budget(lr.config),
                              run_id=str(lr.config.get("run_name") or "dex_scale"))


def _torchrun_env(monkeypatch, port):
    monkeypatch.setenv("TORCHELASTIC_RUN_ID", "t")
    monkeypatch.setenv("TORCHELASTIC_RESTART_COUNT", "0")
    monkeypatch.setenv("TORCHELASTIC_USE_AGENT_STORE", "True")
    monkeypatch.setenv("MASTER_ADDR", "127.0.0.1")
    monkeypatch.setenv("MASTER_PORT", str(port))


def test_phase_is_null_when_not_torchrun_or_single_rank_or_zero_budget(monkeypatch, server, capsys):
    for k in ("TORCHELASTIC_RUN_ID", "TORCHELASTIC_RESTART_COUNT"):
        monkeypatch.delenv(k, raising=False)
    assert isinstance(_open(learner_ready_timeout=3600, world_size=4), NullStartupPhase)
    _torchrun_env(monkeypatch, server)
    assert isinstance(_open(learner_ready_timeout=3600, world_size=1), NullStartupPhase)
    assert isinstance(_open(learner_ready_timeout=0, world_size=4), NullStartupPhase)
    assert isinstance(_open(world_size=4), NullStartupPhase)                  # by hand: no flag, off
    ph = _open(learner_ready_timeout=3600, world_size=4, run_name="r1")
    assert isinstance(ph, StartupPhase) and ph.barrier.prefix == "dex_scale_barrier/r1/0"
    assert ph.deadline is not None and "startup barrier on 127.0.0.1" in capsys.readouterr().out
    # sharing disabled: off, but SAID, so the old unsynchronised-join death mode is not silent
    monkeypatch.setenv("TORCHELASTIC_USE_AGENT_STORE", "False")
    assert isinstance(_open(learner_ready_timeout=3600, world_size=4), NullStartupPhase)
    assert "startup barrier OFF: TORCHELASTIC_USE_AGENT_STORE is not True" in capsys.readouterr().out


def test_env_info_wait_uses_the_remaining_budget_one_clock(server):
    """One deadline for env_info wait + barrier, not two sequential budgets; the null phase
    keeps the node-local startup_timeout."""
    assert NullStartupPhase().remaining() is None           # caller falls back to startup_timeout
    ph = _phase(server, 0, 2, budget=100.0)                 # clock armed when the barrier opened
    assert 95.0 < ph.remaining() <= 100.0
    ph.deadline = time.monotonic() - 5.0
    assert ph.remaining() == 1.0                            # spent: fail on the next poll, do not hang


def test_learner_ready_budget_comes_from_argv_not_env_and_fails_loud(monkeypatch):
    """The env override is resolved once, in the orchestrator; the learner reads only its argv.
    Argparse types the flag as float, so anything else is a stub or a bug: no silent 'barrier off'."""
    monkeypatch.setenv("DEX_SCALE_LEARNER_READY_TIMEOUT_S", "120")
    assert learner_ready_budget({}) == 0.0
    assert learner_ready_budget({"learner_ready_timeout": 0}) == 0.0
    assert learner_ready_budget({"learner_ready_timeout": "3600"}) == 3600.0
    with pytest.raises(ValueError, match="learner_ready_timeout must be seconds"):
        learner_ready_budget({"learner_ready_timeout": "garbage"})
    with pytest.raises(ValueError, match="must be >= 0"):
        learner_ready_budget({"learner_ready_timeout": -3600})
    with pytest.raises(ValueError, match="must be >= 0"):
        learner_ready_budget({"learner_ready_timeout": float("nan")})


def test_exception_before_ready_publishes_abort_then_reraises(server):
    ph = _phase(server, 1, 2)
    with pytest.raises(TimeoutError, match="env info never came"):
        with ph.covering():
            raise TimeoutError("env info never came")
    other = _barrier(server, 0, 2)
    other.mark_ready()
    with pytest.raises(StartupBarrierError, match=r"rank 1 \(rank 1 exited before ready: TimeoutError: env info never came\)"):
        other.wait_all(_deadline(10), log=lambda m: None)


def test_barrier_error_after_ready_publishes_no_second_cause(server):
    """A barrier timeout / another rank's abort is not this rank's fault: no second cause."""
    ph = _phase(server, 0, 2)
    with pytest.raises(StartupBarrierError):
        with ph.covering():
            ph.barrier.mark_ready()
            ph.barrier.wait_all(_deadline(0.3), log=lambda m: None)
    assert not ph.barrier.store.check([f"{ph.barrier.prefix}/abort_any"])


def test_non_barrier_failure_while_waiting_for_peers_still_publishes_abort(server):
    """A rank dying between mark_ready and wait_all returning (SIGTERM, OOM) must name
    its cause for peers still polling, or they die at their deadline. (A death inside
    create_policy, after every wait_all returned, is the create_policy tests below.)

    It is labelled "waiting for peers": ready_marked alone flips at the START of the wait,
    so reporting "after ready (process group / policy build)" here points the operator at a
    phase this rank never reached."""
    ph = _phase(server, 1, 2)
    with pytest.raises(RuntimeError, match="CUDA init failed"):
        with ph.covering():
            ph.barrier.mark_ready()
            raise RuntimeError("CUDA init failed")
    peer = _barrier(server, 0, 2)
    peer.mark_ready()
    with pytest.raises(StartupBarrierError, match=r"rank 1 exited waiting for peers: RuntimeError: CUDA init failed"):
        peer.wait_all(_deadline(10), log=lambda m: None)


def test_an_exception_whose_str_raises_still_publishes_the_real_cause(server):
    """``{e}`` was formatted INSIDE the except BaseException block. ``str(e)`` is arbitrary user
    code: when it raises, the formatting error replaces the original exception, nothing is
    published, and the peers fail with the wrong reason (or none)."""
    class _Hostile(RuntimeError):
        def __str__(self):
            raise ValueError("str failed")

    ph = _phase(server, 1, 2, run_id="hostile")
    with pytest.raises(_Hostile):
        with ph.covering():
            ph.barrier.mark_ready()
            raise _Hostile("never rendered")
    peer = _barrier(server, 0, 2, run_id="hostile")
    cause = peer._get(peer._key("abort", 1), time.monotonic() + 10).decode()
    assert "_Hostile" in cause and "str failed" not in cause


def test_sigterm_before_ready_publishes_abort_and_exits_143(server):
    ph = _phase(server, 2, 3)
    before = signal.getsignal(signal.SIGTERM)
    with pytest.raises(SystemExit) as ei:
        with ph.covering():
            os.kill(os.getpid(), signal.SIGTERM)
            time.sleep(2.0)           # the handler runs at the next bytecode boundary
    assert ei.value.code == 128 + signal.SIGTERM
    assert signal.getsignal(signal.SIGTERM) == before      # handler restored
    other = _barrier(server, 0, 3)
    with pytest.raises(StartupBarrierError, match="rank 2 got SIGTERM before ready"):
        other.wait_all(_deadline(10), log=lambda m: None)


def _setup_stubs(lr, monkeypatch, calls):
    lr._hooks = []
    monkeypatch.setattr(lr, "load_algorithm_config", lambda: calls.append("load_cfg") or {})
    monkeypatch.setattr(lr, "_print_env_info", lambda: None)
    monkeypatch.setattr(lr, "get_networks_for_sharing", lambda: None)
    monkeypatch.setattr(lr, "_dispatch_hooks_setup_complete", lambda: None)
    monkeypatch.setattr(lr, "_init_distributed", lambda: calls.append("init_pg"))
    monkeypatch.setattr(lr, "_apply_config_overrides", lambda: None)
    monkeypatch.setattr("dex_scale.learners.base.ipc.signal_ready", lambda name: name)


def test_setup_order_env_info_then_ready_then_wait_then_policy(server, monkeypatch):
    """setup() drives the phase in the order the fix depends on."""
    _torchrun_env(monkeypatch, server)
    calls = []
    lr = _learner(rank=0, world_size=2, learner_ready_timeout=30, run_name="order", buffer_name="b",
                  use_buffer=False)
    _setup_stubs(lr, monkeypatch, calls)
    monkeypatch.setattr(lr, "_discover_env_info", lambda: calls.append("env_info") or {"obs_shape": (1,)})
    monkeypatch.setattr(lr, "create_policy", lambda env_info: calls.append("create_policy"))
    _barrier(server, 1, 2, run_id="order").mark_ready()      # the peer is already up
    real_wait = StartupBarrier.wait_all

    def wait(self, deadline, log=print, **kw):
        calls.append("wait_all")
        return real_wait(self, deadline, log=lambda m: None, **kw)

    real_mark = StartupBarrier.mark_ready

    def mark(self):
        calls.append("mark_ready")
        real_mark(self)

    monkeypatch.setattr(StartupBarrier, "wait_all", wait)
    monkeypatch.setattr(StartupBarrier, "mark_ready", mark)
    import dex_scale.lifecycle.startup_phase as sp
    real_open = sp.open_startup_phase
    monkeypatch.setattr(sp, "open_startup_phase", lambda **kw: calls.append("open_barrier") or real_open(**kw))
    lr.distributed = True
    lr.setup()
    # the phase (and its abort span) is open before load_algorithm_config runs
    assert calls[:6] == ["open_barrier", "load_cfg", "env_info", "mark_ready", "wait_all", "create_policy"]
    assert isinstance(lr._startup, StartupPhase)


def test_exception_in_load_algorithm_config_publishes_abort(server, monkeypatch):
    """dex-rl's config-path discovery lives in load_algorithm_config; a failure there must reach the fleet."""
    _torchrun_env(monkeypatch, server)
    lr = _learner(rank=1, world_size=2, learner_ready_timeout=30, run_name="cfgfail", buffer_name="b")
    lr._hooks = []
    lr.distributed = True

    def bad_cfg():
        raise KeyError("algo_cfg.num_updates")

    monkeypatch.setattr(lr, "load_algorithm_config", bad_cfg)
    with pytest.raises(KeyError):
        lr.setup()
    peer = _barrier(server, 0, 2, run_id="cfgfail")
    peer.mark_ready()
    with pytest.raises(StartupBarrierError, match=r"rank 1 exited before ready: KeyError: 'algo_cfg.num_updates'"):
        peer.wait_all(_deadline(10), log=lambda m: None)


def test_single_node_keeps_the_node_local_env_info_budget(monkeypatch):
    """world_size 1 (no torchrun): the null phase, so no fleet clock and the env_info wait keeps
    startup_timeout, not the fleet budget (was: 3600 s to give up on a hung single-node rollout
    instead of 900 s)."""
    for var in ("TORCHELASTIC_RUN_ID", "TORCHELASTIC_RESTART_COUNT", "TORCHELASTIC_USE_AGENT_STORE"):
        monkeypatch.delenv(var, raising=False)
    calls, budgets = [], []
    lr = _learner(rank=0, world_size=1, learner_ready_timeout=3600, startup_timeout=900.0,
                  run_name="solo", buffer_name="b", use_buffer=False)
    _setup_stubs(lr, monkeypatch, calls)
    monkeypatch.setattr(lr, "_discover_env_info", lambda: budgets.append(
        lr._startup.remaining() or lr.config.get("startup_timeout")) or {"obs_shape": (1,)})
    monkeypatch.setattr(lr, "create_policy", lambda env_info: calls.append("create_policy"))
    lr.setup()
    assert isinstance(lr._startup, NullStartupPhase)
    assert budgets == [900.0]
    assert "create_policy" in calls


def test_create_policy_failure_publishes_abort_and_a_peer_reads_the_cause(server, monkeypatch):
    """create_policy (pg init, CUDA init, model build) runs inside the abort span: a rank dying
    there publishes its cause, and a peer whose own pg init then fails with a generic store
    error raises that cause instead."""
    _torchrun_env(monkeypatch, server)
    calls = []
    lr = _learner(rank=1, world_size=2, learner_ready_timeout=30, run_name="pgfail", buffer_name="b",
                  use_buffer=False)
    _setup_stubs(lr, monkeypatch, calls)
    monkeypatch.setattr(lr, "_discover_env_info", lambda: {"obs_shape": (1,)})

    def bad_policy(env_info):
        raise RuntimeError("CUDA init failed")

    monkeypatch.setattr(lr, "create_policy", bad_policy)
    lr.distributed = True
    _barrier(server, 0, 2, run_id="pgfail").mark_ready()     # the peer is up: wait_all returns
    with pytest.raises(RuntimeError, match="CUDA init failed"):
        lr.setup()

    # the surviving rank: its init_process_group dies at pg_timeout with a store error
    ph0 = _phase(server, 0, 2, run_id="pgfail")
    with pytest.raises(StartupBarrierError,
                       match=r"startup aborted by: rank 1 \(rank 1 exited after fleet ready \(process group / "
                             r"policy build\): RuntimeError: CUDA init failed\)") as ei:
        with ph0.covering():
            ph0._fleet_ready = True                          # it left its wait before rank 1 died
            raise RuntimeError("Connection reset by peer")
    assert isinstance(ei.value.__cause__, RuntimeError)     # the local error stays attached


def test_create_policy_failure_without_a_peer_abort_is_this_ranks_own(server):
    """No abort key on the store: the local exception propagates unchanged and the span
    publishes it as this rank's cause. SystemExit / KeyboardInterrupt, and anything before
    the fleet wait returned, are never translated; the null phase is a pass-through."""
    ph = _phase(server, 0, 2, run_id="own")
    other = _barrier(server, 1, 2, run_id="own")
    other.mark_ready()                                       # so ph.wait() returns: the fleet IS ready
    with pytest.raises(ValueError, match="model build failed"):
        with ph.covering():
            ph.wait()
            raise ValueError("model build failed")
    assert ph.barrier.peer_abort() is None                   # own abort is not a 'peer' cause
    assert "rank 0 (rank 0 exited after fleet ready (process group / policy build): ValueError" in other.peer_abort()
    ph1 = StartupPhase(other, 30.0, rank=1, log=lambda m: None)
    with pytest.raises(ValueError, match="before the wait"):  # a peer cause is on the store,
        with ph1.covering():                                  # but this rank never left the wait
            raise ValueError("before the wait")
    ph1._fleet_ready = True
    with pytest.raises(SystemExit):                          # even with a peer cause on the store
        with ph1.covering():
            raise SystemExit(143)
    with pytest.raises(ValueError):
        with NullStartupPhase().covering():
            raise ValueError("barrier off")
