"""Startup budgets and the four learner_manager argv bugs.

Each test is named for the incident it would have caught:

* two launches of one config shared ``--rdzv_id experiment_name``; the retry
  joined the first launch's store (zero wr32_s1 double launch).
* ``--rdzv_conf timeout=700`` set the etcd key; the c10d handler reads
  ``join_timeout``, so every lane ran torch's 600 s default.
* ``NCCL_TIMEOUT=1800`` was read by neither torch nor NCCL while looking like
  a watchdog.
* co-resident single-node lanes fell back to one default rendezvous port;
  stopping one killed the other mid-rendezvous (the 15-min cycle arm).
"""
from __future__ import annotations

import inspect
import tempfile
from datetime import timedelta
from unittest import mock

import pytest

from dex_scale.cluster.config import Dep, ExperimentConfig, NodeConfig
from dex_scale.orchestration.learner_manager import LearnerManager


def _cfg(**over):
    d = dict(name="t", tasks=["Test-Task-v0"], learner="dex_rl", rollout="dex_rl",
             deps=[Dep(path="/w/a", repo="o/a", branch="main")],
             rollout_setup_scripts=["s.py"],
             per_node=NodeConfig(rollout_gpus=["cuda:0"], learner_gpus=["cuda:1"], envs_per_rollout=64,
                              replay_buffer={"capacity_slots": 128}, learner_batch_slots=128))
    d.update(over)
    return ExperimentConfig(**d)


def _mgr(**kw):
    base = dict(task="T", learner="dex_rl", envs_per_rollout=64, learner_gpus=["cuda:0"],
                logdir="/tmp", buffer_name="b", experiment_name="exp_cfg",
                distributed=True, rank=1, world_size=2, master_addr="10.0.0.1", master_port=29501)
    base.update(kw)
    return LearnerManager(**base)


def _flag(argv, name):
    return argv[argv.index(name) + 1]


# ───────────────────────────── B2: rendezvous id ─────────────────────────────

def test_rdzv_id_is_the_run_name():
    argv = _mgr(run_name="zero_wr32_s1_20260916_1938")._build_command()
    assert _flag(argv, "--rdzv_id") == "zero_wr32_s1_20260916_1938"


def test_two_launches_of_one_config_never_share_a_rendezvous():
    a = _mgr(run_name="zero_wr32_s1_20260916_1930")._build_command()
    b = _mgr(run_name="zero_wr32_s1_20260916_1938")._build_command()
    assert _flag(a, "--rdzv_id") != _flag(b, "--rdzv_id")


def test_rdzv_id_falls_back_to_experiment_name_and_says_so(capsys):
    argv = _mgr(run_name=None)._build_command()
    assert _flag(argv, "--rdzv_id") == "exp_cfg"
    assert "experiment_name fallback" in capsys.readouterr().out
    _mgr(run_name="r")._build_command()
    assert "rdzv_id:   r (run_name)" in capsys.readouterr().out


# ───────────────────────────── B1: join window ─────────────────────────────

def test_rdzv_conf_is_the_key_the_c10d_handler_reads():
    """Parse our --rdzv_conf exactly as torchrun does; the old key was inert."""
    from torch.distributed.elastic.rendezvous import RendezvousParameters
    from torch.distributed.elastic.rendezvous.dynamic_rendezvous import _get_timeout
    from torch.distributed.elastic.rendezvous.utils import _parse_rendezvous_config

    def join_timeout_for(conf: str):
        params = RendezvousParameters(backend="c10d", endpoint="127.0.0.1:29400", run_id="t",
                                      min_nodes=1, max_nodes=1, **_parse_rendezvous_config(conf))
        return _get_timeout(params, "join")

    argv = _mgr(rdzv_timeout=1500.0)._build_command()
    assert _flag(argv, "--rdzv_conf") == "join_timeout=1500,is_host=false"
    assert join_timeout_for(_flag(argv, "--rdzv_conf")) == timedelta(seconds=1500)
    assert join_timeout_for("timeout=1500") is None       # handler falls back to its default
    assert not any(a.startswith("timeout=") for a in argv)


def test_rdzv_budget_default_is_config_default():
    assert _flag(_mgr()._build_command(), "--rdzv_conf") == f"join_timeout={int(_cfg().rdzv_timeout)},is_host=false"


# ───────────────────────────── B3: process-group timeout ─────────────────────────────

def test_no_nccl_timeout_folklore_pg_timeout_is_the_knob(monkeypatch):
    monkeypatch.delenv("NCCL_TIMEOUT", raising=False)
    monkeypatch.delenv("DEXRL_PG_TIMEOUT_S", raising=False)
    env = _mgr(pg_timeout=600.0)._prepare_environment()
    assert "NCCL_TIMEOUT" not in env and env["DEXRL_PG_TIMEOUT_S"] == "600"
    # single-node multi-GPU learner (torchrun without --distributed) gets it too
    assert _mgr(distributed=False, pg_timeout=450.0)._prepare_environment()["DEXRL_PG_TIMEOUT_S"] == "450"
    # an operator-set value wins (same rule as the NCCL policy)
    monkeypatch.setenv("DEXRL_PG_TIMEOUT_S", "1800")
    assert _mgr(pg_timeout=600.0)._prepare_environment()["DEXRL_PG_TIMEOUT_S"] == "1800"


def test_base_learner_init_process_group_uses_pg_timeout(monkeypatch):
    from dex_scale.learners.base import Learner

    class _L(Learner):
        load_algorithm_config = create_policy = run = get_extra_buffer_tensors = lambda *a, **k: None

    monkeypatch.setenv("DEXRL_PG_TIMEOUT_S", "321")
    lr = _L.__new__(_L)
    lr.config = {"master_addr": "localhost", "master_port": 29500}
    lr.rank, lr.world_size, lr.local_rank = 0, 2, 0
    with mock.patch("dex_scale.learners.base.dist.is_initialized", return_value=False), \
            mock.patch("dex_scale.learners.base.dist.init_process_group") as ipg:
        lr._init_distributed()
    assert ipg.call_args.kwargs["timeout"] == timedelta(seconds=321)


# ───────────────────────────── B4: master_port for single-node jobs ─────────────────────────────

def test_launch_argv_carries_master_port_and_budgets_for_single_node_jobs():
    from dex_scale.cluster.commands.launch import _build_orchestrator_args
    cfg = _cfg(master_port=8981, rdzv_timeout=1200.0, pg_timeout=300.0, learner_ready_timeout=2400.0)
    single = _build_orchestrator_args(cfg, rank=0, world_size=1, master_addr="localhost")
    assert _flag(single, "--master_port") == "8981" and "--distributed" not in single
    assert _flag(single, "--learner_ready_timeout") == "2400.0"
    assert _flag(single, "--rdzv_timeout") == "1200.0"
    assert _flag(single, "--pg_timeout") == "300.0"
    multi = _build_orchestrator_args(cfg, rank=1, world_size=2, master_addr="10.0.0.1")
    assert _flag(multi, "--master_port") == "8981" and "--distributed" in multi


def test_master_port_reaches_the_torchrun_endpoint_for_single_node_multi_gpu():
    argv = _mgr(distributed=False, learner_gpus=["cuda:0", "cuda:1"], master_addr="localhost",
                master_port=8981)._build_command()
    assert _flag(argv, "--rdzv_endpoint") == "localhost:8981"


# ───────────────────────────── learner_ready_timeout plumbing ─────────────────────────────

def test_config_budget_defaults_are_the_shared_constants_and_bad_values_fail_at_config_time():
    """One default per budget (dex_scale.utils.startup_budgets), read by the config field, the
    orchestrator / manager constructors and the runners' argparse; a bad --set fails locally."""
    from pydantic import ValidationError

    from dex_scale.orchestration.base_orchestrator import BaseOrchestrator
    from dex_scale.orchestration.learner_manager import LearnerManager
    from dex_scale.utils.startup_budgets import LEARNER_READY_TIMEOUT_S, PG_TIMEOUT_S, RDZV_TIMEOUT_S, STARTUP_TIMEOUT_S
    c = _cfg()
    assert (c.startup_timeout, c.learner_ready_timeout, c.rdzv_timeout, c.pg_timeout) == (
        STARTUP_TIMEOUT_S, LEARNER_READY_TIMEOUT_S, RDZV_TIMEOUT_S, PG_TIMEOUT_S)
    assert _cfg(learner_ready_timeout=0).learner_ready_timeout == 0.0
    for ctor, names in ((BaseOrchestrator, ("learner_timeout", "learner_ready_timeout", "rdzv_timeout", "pg_timeout")),
                        (LearnerManager, ("startup_timeout", "learner_ready_timeout", "rdzv_timeout", "pg_timeout"))):
        params = inspect.signature(ctor.__init__).parameters
        assert [params[n].default for n in names] == [STARTUP_TIMEOUT_S, LEARNER_READY_TIMEOUT_S,
                                                       RDZV_TIMEOUT_S, PG_TIMEOUT_S], ctor
    for bad in (dict(rdzv_timeout=-1), dict(pg_timeout=0), dict(startup_timeout="soon"),
                dict(learner_ready_timeout=-3600), dict(learner_ready_timeout=float("nan"))):
        with pytest.raises(ValidationError, match="must be|valid number"):   # pydantic parses the type first
            _cfg(**bad)


def test_learner_argv_carries_the_flag_only_when_on():
    on = _mgr(learner_ready_timeout=3600.0)._build_command()
    assert _flag(on, "--learner_ready_timeout") == "3600.0"
    assert on.index("--learner_ready_timeout") > on.index("dex_scale.runners.learner")   # a learner arg
    assert "--learner_ready_timeout" not in _mgr(learner_ready_timeout=0.0)._build_command()
    # one default: a hand-built manager forwards the fleet default; the orchestrator is what
    # turns the barrier off (0) on a single node
    assert _flag(_mgr()._build_command(), "--learner_ready_timeout") == "3600.0"


_LIVE = []


@pytest.fixture(autouse=True)
def _shutdown_orchestrators():
    """An orchestrator's atexit hook otherwise runs at interpreter exit and swallows pytest's summary."""
    yield
    while _LIVE:
        o = _LIVE.pop()
        try:
            o.shutdown()
        except Exception:  # noqa: BLE001
            pass


def _orchestrator(**kw):
    from dex_scale.orchestration.single_task_orchestrator import SingleTaskOrchestrator
    logdir = tempfile.mkdtemp(prefix="dex_scale_budget_test_")
    with mock.patch("dex_scale.orchestration.base_orchestrator.LearnerManager") as lm, \
            mock.patch("dex_scale.orchestration.base_orchestrator.RolloutManager") as rm, \
            mock.patch("dex_scale.orchestration.base_orchestrator.WorkerDiscovery") as wm:
        wm.return_value.discover_workers.return_value = []
        lm.return_value = mock.Mock(buffer_name="b")
        orch = SingleTaskOrchestrator(task="TestTask", total_envs=64, learner_gpus=["cuda:1"],
                                      rollout_gpus=["cuda:0"], enable_http=False, logdir=logdir, **kw)
        _LIVE.append(orch)
        return orch, lm.call_args.kwargs, rm.call_args.kwargs


# a two-node launch: the barrier is a fleet device, off with one node
_FLEET = dict(distributed=True, rank=0, world_size=2, master_addr="10.0.0.1")


def test_orchestrator_forwards_budgets_and_floors_its_waits():
    orch, lm, rm = _orchestrator(learner_ready_timeout=3600.0, rdzv_timeout=1800.0, pg_timeout=600.0,
                                 learner_timeout=900.0, **_FLEET)
    assert (lm["learner_ready_timeout"], lm["rdzv_timeout"], lm["pg_timeout"]) == (3600.0, 1800.0, 600.0)
    assert lm["startup_timeout"] == 900.0                    # node-local waits stay node-local
    # the learner reaches ready only after the torchrun join, the barrier and pg init, in sequence:
    # this node (and its rollouts) must not give up before their sum
    assert orch.effective_startup_timeout == 1800.0 + 3600.0 + 600.0
    assert rm["startup_timeout"] == 1800.0 + 3600.0 + 600.0  # rollouts' ready + policy-metadata waits


def test_learner_ready_wait_is_the_sum_of_the_sequential_phases():
    """rdzv join, then env_info + barrier, then init_process_group: an equal budget made the
    orchestrator give up first ('Learner buffer timeout', no missing-rank list). The old
    rdzv <= ready constraint is gone with it - the phases no longer share a budget."""
    orch, _, rm = _orchestrator(learner_ready_timeout=1200.0, rdzv_timeout=1800.0, pg_timeout=300.0,
                                learner_timeout=900.0, **_FLEET)
    assert orch.effective_startup_timeout == rm["startup_timeout"] == 1800.0 + 1200.0 + 300.0
    orch, _, rm = _orchestrator(learner_ready_timeout=0.0, rdzv_timeout=1800.0, learner_timeout=900.0, **_FLEET)
    assert orch.effective_startup_timeout == rm["startup_timeout"] == 900.0     # barrier off: node-local
    orch, _, _ = _orchestrator(learner_ready_timeout=1200.0, rdzv_timeout=1800.0, learner_timeout=900.0)
    assert orch.effective_startup_timeout == 900.0                              # one node: barrier off


def test_single_node_turns_the_barrier_off_on_both_sides(capsys):
    """No --distributed / world_size 1: nobody to wait for, so the fleet budget is 0 for this
    node's waits AND the learner's argv, and every startup wait stays node-local (was: an hour
    to give up on a hung single-node learner, and a boot line claiming a fleet barrier)."""
    for kw in ({}, dict(distributed=True, rank=0, world_size=1, master_addr="10.0.0.1")):
        orch, lm, rm = _orchestrator(learner_ready_timeout=3600.0, learner_timeout=900.0, **kw)
        assert orch.learner_ready_timeout == 0.0 and lm["learner_ready_timeout"] == 0.0
        assert orch.effective_startup_timeout == 900.0 and rm["startup_timeout"] == 900.0
        assert "--learner_ready_timeout" not in _mgr(learner_ready_timeout=lm["learner_ready_timeout"])._build_command()
        assert "(fleet barrier OFF, single node)" in capsys.readouterr().out
    orch, lm, _ = _orchestrator(learner_ready_timeout=3600.0, learner_timeout=900.0, **_FLEET)
    assert orch.learner_ready_timeout == 3600.0 and lm["learner_ready_timeout"] == 3600.0
    assert "(fleet barrier)" in capsys.readouterr().out


def test_budgets_come_from_config_and_argv_only_and_bad_values_fail_loud(monkeypatch):
    """No DEX_* env path: the DexScaleServer spawns the orchestrator, so a shell export never reached it
    anyway and --set already overrides the same fields. A garbage or negative budget raises on
    both sides instead of a warn-and-continue that reads as 'barrier OFF'."""
    monkeypatch.setenv("DEX_RDZV_TIMEOUT_S", "2400")
    monkeypatch.setenv("DEX_SCALE_LEARNER_READY_TIMEOUT_S", "0")
    orch, lm, _ = _orchestrator(learner_ready_timeout=3600.0, rdzv_timeout=1500.0, **_FLEET)
    assert orch.rdzv_timeout == 1500.0 and lm["rdzv_timeout"] == 1500.0          # env ignored
    assert orch.learner_ready_timeout == 3600.0 and lm["learner_ready_timeout"] == 3600.0
    assert _flag(_mgr(rdzv_timeout=lm["rdzv_timeout"])._build_command(), "--rdzv_conf") == "join_timeout=1500,is_host=false"
    # ...=0 (from --set) turns the barrier off on BOTH sides
    orch, lm, rm = _orchestrator(learner_ready_timeout=0.0, learner_timeout=900.0, **_FLEET)
    assert orch.learner_ready_timeout == 0.0 and lm["learner_ready_timeout"] == 0.0
    assert orch.effective_startup_timeout == 900.0 and rm["startup_timeout"] == 900.0
    assert "--learner_ready_timeout" not in _mgr(learner_ready_timeout=lm["learner_ready_timeout"])._build_command()
    for bad in (dict(rdzv_timeout="garbage"), dict(learner_ready_timeout=-3600.0), dict(pg_timeout=0.0),
                dict(learner_timeout=float("inf"))):
        with pytest.raises(ValueError, match="must be"):
            _orchestrator(**bad, **_FLEET)
    for bad in (dict(learner_ready_timeout="garbage"), dict(learner_ready_timeout=None), dict(pg_timeout=-1)):
        with pytest.raises(ValueError, match="must be"):
            _mgr(**bad)
    assert _mgr(learner_ready_timeout=0)._build_command()                        # 0 = off is a value


def test_rollout_metadata_wait_outlasts_the_barrier():
    from dex_scale.rollouts.base import Rollout

    class _R(Rollout):
        create_environment = create_policy_wrapper = fill_buffer = lambda *a, **k: None

    ro = _R.__new__(_R)
    ro.config = {"buffer_name": "b", "startup_timeout": 3600.0}
    ro.policy, ro.device = object(), "cuda:0"
    ro.get_networks_for_sharing = lambda: {}
    with mock.patch("dex_scale.rollouts.base.SharedPolicy") as pm:
        ro._connect_to_policy()
    assert pm.call_args.kwargs["metadata_timeout"] == 3600.0
    ro.config = {"buffer_name": "b", "startup_timeout": 300.0}
    with mock.patch("dex_scale.rollouts.base.SharedPolicy") as pm:
        ro._connect_to_policy()
    assert pm.call_args.kwargs["metadata_timeout"] == 900.0          # never below the old default


def test_rollout_ready_wait_gets_the_same_budget_as_the_metadata_wait(monkeypatch):
    """The wait that actually gates on the learner becoming ``ready`` is connect_learner in
    setup(); it must be floored by startup_timeout exactly like the metadata wait, or the
    fleet budget is unreachable (every rollout gives up at 900 s while the learner still
    sits at the barrier)."""
    from dex_scale.rollouts.base import Rollout

    class _R(Rollout):
        create_environment = create_policy_wrapper = fill_buffer = lambda *a, **k: None

    ro = _R.__new__(_R)
    ro.config = {"buffer_name": "b", "startup_timeout": 3600.0}
    ro._hooks = []
    seen = {}
    for name in ("_apply_config_overrides", "_share_env_info", "_dispatch_hooks_setup_complete"):
        monkeypatch.setattr(ro, name, lambda *a, **k: None)
    monkeypatch.setattr(ro, "_create_environment", lambda: object())
    monkeypatch.setattr(ro, "_write_heartbeat", lambda ts: None)
    monkeypatch.setattr(ro, "connect_learner", lambda *, timeout=None: seen.setdefault("timeout", timeout))
    ro.setup()
    assert seen["timeout"] == 3600.0 == ro._startup_wait_timeout()
    ro.config["startup_timeout"] = 300.0
    assert ro._startup_wait_timeout() == 900.0                    # never below the old default
    ro.config["metadata_timeout"] = 1200.0
    assert ro._startup_wait_timeout() == 1200.0                   # an explicit metadata_timeout still counts


def test_torchrun_gets_this_nodes_routable_ip_as_local_addr(monkeypatch):
    """The elastic agent advertises MASTER_ADDR by hostname unless torchrun gets --local_addr; a pod
    in another OSMO workflow cannot resolve it, so the barrier / pg init would time out connecting.
    Rank 0 advertises the master address itself, other ranks the interface IP on the route to it."""
    argv = _mgr(rank=0)._build_command()
    assert _flag(argv, "--local_addr") == "10.0.0.1"
    assert argv.index("--local_addr") < argv.index("dex_scale.runners.learner")     # a torchrun arg

    class _Sock:
        def __init__(self, *a): pass
        def connect(self, addr): self.addr = addr
        def getsockname(self): return ("10.0.0.7", 0)
        def close(self): pass

    monkeypatch.setattr("socket.socket", _Sock)
    assert _flag(_mgr(rank=1)._build_command(), "--local_addr") == "10.0.0.7"
    # single node (no --distributed): torchrun for local multi-GPU only, nothing to advertise
    solo = _mgr(distributed=False, rank=0, world_size=1, learner_gpus=["cuda:0", "cuda:1"])._build_command()
    assert "torch.distributed.run" in solo and "--local_addr" not in solo


def test_local_addr_probe_survives_ipv6_and_names_an_unresolvable_master(monkeypatch):
    """The probe used a hard-coded AF_INET UDP socket, so an IPv6 master (_prepare_environment
    treats ::1 as a supported loopback) or a name this node cannot resolve raised gaierror inside
    _build_command -> start(). That escapes BaseOrchestrator.start() / restart_learner() /
    start_replacement_learner() BARE, and on the restart path it lands after the old learner was
    already stopped: the run is left with no learner and an error the control routes do not expect."""
    argv = _mgr(rank=1, master_addr="::1")._build_command()          # no gaierror
    if "--local_addr" in argv:
        assert ":" in _flag(argv, "--local_addr")                    # a v6 address, not a v4 one

    with pytest.raises(RuntimeError, match=r"cannot resolve master_addr 'no-such-host\.invalid'.*--local_addr"):
        _mgr(rank=1, master_addr="no-such-host.invalid")._build_command()

    class _Unroutable:                                               # resolves, no route to it
        def __init__(self, *a): pass
        def connect(self, addr): raise OSError(101, "Network is unreachable")
        def getsockname(self): raise AssertionError("not reached")
        def close(self): pass

    monkeypatch.setattr("socket.socket", _Unroutable)
    # no route is as fatal as no name: the rendezvous a moment later would fail the same way
    with pytest.raises(RuntimeError, match=r"no route to master_addr '10\.0\.0\.1'.*Network is unreachable"):
        _mgr(rank=1)._build_command()


def test_local_addr_probe_tries_each_family_and_keeps_socket_errors_inside(monkeypatch):
    """socket() sat OUTSIDE the try: with ipv6.disable=1 a ::1 master raised a bare EAFNOSUPPORT
    out of start(). Every resolved address is tried, IPv4 first (a dual-stack name whose AAAA sorts
    first must not advertise a v6 address peers cannot reach), and only a total failure that is not
    a routing error falls back to the pre-flag launch."""
    import socket as _socket

    tried = []

    class _NoV6:                                                     # ipv6.disable=1
        def __init__(self, family, *a):
            tried.append(family)
            if family == _socket.AF_INET6:
                raise OSError(97, "Address family not supported by protocol")
            self.family = family
        def connect(self, addr): pass
        def getsockname(self): return ("10.0.0.9", 0)
        def close(self): pass

    dual = [(_socket.AF_INET6, _socket.SOCK_DGRAM, 0, "", ("fd00::1", 29500, 0, 0)),
            (_socket.AF_INET, _socket.SOCK_DGRAM, 0, "", ("10.0.0.1", 29500))]
    monkeypatch.setattr("socket.getaddrinfo", lambda *a, **k: dual)
    monkeypatch.setattr("socket.socket", _NoV6)
    assert _flag(_mgr(rank=1)._build_command(), "--local_addr") == "10.0.0.9"
    assert tried[0] == _socket.AF_INET                               # v4 first despite AAAA sorting first

    v6_only = [dual[0]]
    monkeypatch.setattr("socket.getaddrinfo", lambda *a, **k: v6_only)
    fallback = _mgr(rank=1, master_addr="::1")._build_command()     # EAFNOSUPPORT, not a bare OSError
    # launchable without the flag: torchrun then advertises the hostname, the pre-flag behaviour
    assert "--local_addr" not in fallback and "torch.distributed.run" in fallback


def test_hand_set_world_without_torchrun_fails_loud(monkeypatch):
    """The torchrun predicate is the sole source of args.distributed/rank/world_size. A launcher
    that sets RANK=1 WORLD_SIZE=2 LOCAL_RANK=1 by hand, with no elastic agent, made dex-scale run
    as rank 0 of 1 while dex-rl's DistributedContext.from_env still read rank 1 of 2."""
    import argparse

    from dex_scale.runners.learner import _refuse_split_world

    monkeypatch.setenv("RANK", "1")
    monkeypatch.setenv("WORLD_SIZE", "2")
    with pytest.raises(RuntimeError, match=r"WORLD_SIZE=2 .*not launched by torchrun"):
        _refuse_split_world(argparse.Namespace(distributed=False))
    _refuse_split_world(argparse.Namespace(distributed=True))      # explicit --distributed: the args agree
    monkeypatch.setenv("WORLD_SIZE", "1")
    _refuse_split_world(argparse.Namespace(distributed=False))     # a world of one is not a split
    monkeypatch.delenv("WORLD_SIZE")
    _refuse_split_world(argparse.Namespace(distributed=False))
