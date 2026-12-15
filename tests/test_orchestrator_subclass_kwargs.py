"""The learner_ready_timeout / rdzv_timeout / pg_timeout contract, end to end.

The chain is ExperimentConfig -> launch argv -> orchestrator runner argparse ->
concrete orchestrator constructor -> BaseOrchestrator -> LearnerManager ->
learner argv -> run_learner config. It has three hand-maintained kwarg lists
(runner call, subclass signature, super().__init__ forward) and it broke twice
while the feature was first landed: a flag reached BaseOrchestrator but not the
subclass, so boot raised TypeError.

Two layers pin it:

1. ``test_*_runner_kwargs_accepted`` parse the runners' constructor calls and
   check every kwarg against the real signatures (cheap, structural).
2. ``test_round_trip_*`` EXECUTE the chain: real config, real launch argv,
   the runner's real ``main()`` and argparse, the real orchestrator classes
   (process managers mocked), a real LearnerManager argv and the real
   run_learner argparse. A missing kwarg anywhere raises TypeError here; a
   dropped or renamed flag fails the value assertions. No source grep.
"""
from __future__ import annotations

import ast
import inspect
import os
import sys
import tempfile
from pathlib import Path
from unittest import mock

import pytest

from dex_scale.cluster.config import Dep, ExperimentConfig, NodeConfig
from dex_scale.orchestration.learner_manager import LearnerManager
from dex_scale.orchestration.multi_task_orchestrator import MultiTaskOrchestrator
from dex_scale.orchestration.single_task_orchestrator import SingleTaskOrchestrator

REPO = Path(__file__).resolve().parents[1]
RUNNERS = REPO / "src" / "dex_scale" / "runners"
ORCH = REPO / "src" / "dex_scale" / "orchestration"
BUDGETS = ("learner_ready_timeout", "rdzv_timeout", "pg_timeout")


# ───────────────────────────── layer 1: structural ─────────────────────────────

def _runner_ctor_kwargs(path: Path, cls_name: str) -> set[str]:
    tree = ast.parse(path.read_text())
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and getattr(node.func, "id", None) == cls_name:
            found |= {kw.arg for kw in node.keywords if kw.arg is not None}
    assert found, f"no {cls_name}(...) call found in {path}"
    return found


def _ctor_params(cls) -> set[str]:
    return set(inspect.signature(cls.__init__).parameters) - {"self"}


def _forwarded_verbatim_to_super_init(path: Path) -> set[str]:
    """kwargs the module passes to ``super().__init__`` as ``k=k``, whatever the formatting."""
    tree = ast.parse(path.read_text())
    found: set[str] = set()
    for node in ast.walk(tree):
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "__init__"
                and isinstance(node.func.value, ast.Call) and getattr(node.func.value.func, "id", None) == "super"):
            found |= {kw.arg for kw in node.keywords
                      if kw.arg is not None and isinstance(kw.value, ast.Name) and kw.value.id == kw.arg}
    assert found, f"no super().__init__(...) call found in {path}"
    return found


@pytest.mark.parametrize("cls,runner,module", [
    (SingleTaskOrchestrator, "single_task_orchestrator.py", "single_task_orchestrator.py"),
    (MultiTaskOrchestrator, "multi_task_orchestrator.py", "multi_task_orchestrator.py"),
])
def test_runner_kwargs_accepted_and_budgets_forwarded(cls, runner, module):
    kw = _runner_ctor_kwargs(RUNNERS / runner, cls.__name__)
    missing = kw - _ctor_params(cls)
    assert not missing, f"runner passes kwargs {cls.__name__}.__init__ rejects: {sorted(missing)}"
    forwarded = _forwarded_verbatim_to_super_init(ORCH / module)
    for k in BUDGETS:
        assert k in _ctor_params(cls), (cls.__name__, k)
        assert k in forwarded, f"{cls.__name__} does not forward {k} to BaseOrchestrator"


# ───────────────────────────── layer 2: executed round trip ─────────────────────────────

def _cfg(tasks, **over):
    d = dict(name="rt", tasks=tasks, learner="dex_rl", rollout="dex_rl",
             deps=[Dep(path="/w/a", repo="o/a", branch="main")],
             rollout_setup_scripts=[],
             per_node=NodeConfig(rollout_gpus=["cuda:0"], learner_gpus=["cuda:1"], envs_per_rollout=64,
                              replay_buffer={"capacity_slots": 128}, learner_batch_slots=128),
             learner_ready_timeout=2400.0, rdzv_timeout=1200.0, pg_timeout=300.0, master_port=8981)
    d.update(over)
    return ExperimentConfig(**d)


_LIVE = []


@pytest.fixture(autouse=True)
def _shutdown_orchestrators(monkeypatch):
    for k in ("TORCHELASTIC_RUN_ID", "TORCHELASTIC_RESTART_COUNT"):
        monkeypatch.delenv(k, raising=False)
    yield
    while _LIVE:
        o = _LIVE.pop()
        try:
            o.shutdown()
        except Exception:  # noqa: BLE001
            pass


def _run_runner_main(runner_module: str, cls_name: str, argv: list[str], monkeypatch) -> dict:
    """Run the runner's real main() on ``argv``; return the kwargs it passed to the orchestrator class."""
    import importlib
    mod = importlib.import_module(f"dex_scale.runners.{runner_module}")
    with mock.patch.object(mod, cls_name) as ctor, \
            mock.patch.object(sys, "argv", ["runner", *argv]), \
            mock.patch.dict(os.environ, {}, clear=False):
        ctor.return_value.start.return_value = False        # stop right after construction
        monkeypatch.chdir(tempfile.mkdtemp(prefix="dex_scale_rt_"))  # runner writes logs/<run>/ under cwd; restored after
        with pytest.raises(SystemExit) as ei:
            mod.main()
        assert ei.value.code == 1
        return ctor.call_args.kwargs


def _construct_real(cls, kwargs) -> tuple:
    with mock.patch("dex_scale.orchestration.base_orchestrator.LearnerManager") as lm, \
            mock.patch("dex_scale.orchestration.base_orchestrator.RolloutManager") as rm, \
            mock.patch("dex_scale.orchestration.base_orchestrator.WorkerDiscovery") as wm:
        wm.return_value.discover_workers.return_value = []
        lm.return_value = mock.Mock(buffer_name="b")
        kwargs = dict(kwargs, logdir=tempfile.mkdtemp(prefix="dex_scale_rt_log_"), enable_http=False)
        orch = cls(**kwargs)
        _LIVE.append(orch)
        return orch, lm.call_args.kwargs, rm.call_args.kwargs


def _learner_config_from_argv(learner_argv: list[str]) -> dict:
    """Run run_learner's real main() up to agent construction; return the config it built."""
    from dex_scale.runners import learner as learner_runner
    captured = {}

    class _Recorder:
        __name__ = "_Recorder"

        def __init__(self, config):
            captured.update(config)

        def setup(self):
            raise RuntimeError("stop after config")

        def on_shutdown(self):
            pass

    # run_learner selects this rank's GPU before building the learner; the contract
    # under test is argv -> config, so it must also run on a GPU-less CI box.
    with mock.patch.object(learner_runner, "get_learner", return_value=_Recorder), \
            mock.patch("torch.cuda.set_device"), \
            mock.patch("torch.cuda.get_device_properties", return_value=mock.Mock(uuid="00000000-0000-0000-0000-000000000001")), \
            mock.patch.object(sys, "argv", ["run_learner", *learner_argv]):
        with pytest.raises(RuntimeError, match="stop after config"):
            learner_runner.main()
    return captured


@pytest.mark.parametrize("tasks,runner_module,cls,world_size", [
    (["Test-Task-v0"], "single_task_orchestrator", SingleTaskOrchestrator, 1),
    (["Test-Task-v0"], "single_task_orchestrator", SingleTaskOrchestrator, 2),
    # the multi-task runner has no --distributed/--rank/--world_size/--master_addr:
    # multi-task is single-node on develop, so only that path is round-tripped.
    (["Test-Task-v0", "Test-Task-v1"], "multi_task_orchestrator", MultiTaskOrchestrator, 1),
])
def test_round_trip_config_to_learner(tasks, runner_module, cls, world_size, monkeypatch):
    from dex_scale.cluster.commands.launch import _build_orchestrator_args
    cfg = _cfg(tasks)
    argv = _build_orchestrator_args(cfg, rank=0, world_size=world_size,
                                    master_addr="localhost" if world_size == 1 else "10.0.0.1")

    # launch argv -> runner argparse -> orchestrator ctor kwargs
    kwargs = _run_runner_main(runner_module, cls.__name__, argv, monkeypatch)
    for k in BUDGETS:
        assert kwargs[k] == getattr(cfg, k), k
    assert kwargs["master_port"] == cfg.master_port               # B4: single-node too, both runners

    # ctor kwargs -> real orchestrator -> LearnerManager kwargs (TypeError here = the contract broke)
    orch, lm_kwargs, rm_kwargs = _construct_real(cls, kwargs)
    # one node: the fleet barrier is off on both sides (nobody to wait for)
    ready = cfg.learner_ready_timeout if world_size > 1 else 0.0
    for k in BUDGETS:
        assert lm_kwargs[k] == (ready if k == "learner_ready_timeout" else getattr(cfg, k)), k
    # under the barrier the learner-ready wait is the sum of the sequential phases
    wait = cfg.rdzv_timeout + ready + cfg.pg_timeout if ready > 0 else cfg.startup_timeout
    assert orch.effective_startup_timeout == wait
    assert rm_kwargs["startup_timeout"] == wait

    # LearnerManager -> learner argv -> run_learner config
    real_lm = LearnerManager(**{k: v for k, v in lm_kwargs.items() if k != "hooks_json"} | {"hooks_json": None})
    cmd = real_lm._build_command()
    learner_argv = cmd[cmd.index("dex_scale.runners.learner") + 1:]
    config = _learner_config_from_argv(learner_argv)
    assert config["learner_ready_timeout"] == ready
    assert real_lm._prepare_environment()["DEXRL_PG_TIMEOUT_S"] == str(int(cfg.pg_timeout))
    if world_size > 1:
        assert cmd[cmd.index("--rdzv_conf") + 1] == f"join_timeout={int(cfg.rdzv_timeout)},is_host={str(real_lm.rank == 0).lower()}"
        assert cmd[cmd.index("--rdzv_endpoint") + 1] == f"10.0.0.1:{cfg.master_port}"
