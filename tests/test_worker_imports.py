"""Control-plane imports do not initialize the worker's training runtime."""

import os
import subprocess
import sys
import textwrap
from pathlib import Path


def _run(script: str, tmp_path: Path) -> None:
    result = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(script), str(tmp_path)],
        capture_output=True,
        text=True,
        env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"},
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_worker_request_import_does_not_load_training_runtime(tmp_path: Path) -> None:
    _run(
        """
        import sys
        from importlib import import_module, reload
        from pathlib import Path

        import dex_scale.sim_worker as worker
        from dex_scale.sim_worker import ScriptRequest
        from dex_scale.sim_worker.script_executor import CREATE_NEW_STAGE_MARKER, REUSE_SIM_MARKER

        request = ScriptRequest(Path('queued.py'), create_new_stage=False, reuse_sim=True)
        assert request.reuse_sim and not request.create_new_stage
        assert worker.ScriptRequest is ScriptRequest
        assert CREATE_NEW_STAGE_MARKER != REUSE_SIM_MARKER
        reloaded = reload(import_module('dex_scale.sim_worker.script_executor'))
        assert reloaded.ScriptRequest is not ScriptRequest
        assert worker.ScriptRequest is reloaded.ScriptRequest
        assert 'flask' not in sys.modules
        runtime = ('torch', 'dex_rl', 'wandb', 'rl_games', 'isaaclab', 'warp', 'dex_scale.learners.base', 'dex_scale.rollouts.base',
                   'dex_scale.sim_worker.worker')
        loaded = [prefix for prefix in runtime if prefix in sys.modules]
        assert not loaded, loaded
        """,
        tmp_path,
    )


def test_worker_exports_without_optional_flask(tmp_path: Path) -> None:
    _run(
        """
        import sys

        sys.modules['flask'] = None
        import dex_scale.sim_worker as worker

        assert 'DexScaleSimWorkerHTTP' not in worker.__all__
        from dex_scale.sim_worker import *
        assert DexScaleSimWorker is worker.DexScaleSimWorker
        assert ScriptRequest is worker.ScriptRequest
        assert DexScaleSimWorkerAPI is worker.DexScaleSimWorkerAPI
        """,
        tmp_path,
    )


def test_orchestrator_construction_does_not_load_training_runtime(tmp_path: Path) -> None:
    _run(
        """
        import atexit
        import os
        import sys

        from dex_scale.orchestration import SingleTaskOrchestrator

        orchestrator = SingleTaskOrchestrator(
            task='Isaac-Ant', total_envs=2, envs_per_rollout=2,
            buffer_name=f'import_probe_{os.getpid()}', logdir=sys.argv[1],
        )
        atexit.unregister(orchestrator._atexit_cleanup)
        assert orchestrator.learner_manager.process is None
        assert not orchestrator.rollout_manager.rollout_assignments
        runtime = ('torch', 'dex_rl', 'wandb', 'rl_games', 'isaaclab', 'warp', 'dex_scale.learners.base', 'dex_scale.rollouts.base')
        loaded = [prefix for prefix in runtime if prefix in sys.modules]
        assert not loaded, loaded
        """,
        tmp_path,
    )


def test_executor_preloads_implementations_and_builds_before_scripts(tmp_path: Path) -> None:
    _run(
        """
        import sys
        from importlib import import_module
        from pathlib import Path

        import dex_scale.sim_worker as worker
        from dex_scale.sim_worker.script_executor import ScriptExecutor

        root = Path(sys.argv[1])
        executor = ScriptExecutor(root, root, root, None, None, enable_interrupt_trace=False)
        from dex_scale.utils.build_info import loaded_builds
        assert 'dex_scale.learners.base' in sys.modules
        assert 'dex_scale.rollouts.base' in sys.modules
        assert loaded_builds.cache_info().currsize == 1
        assert executor.current_request is None
        modules = {
            'DexScaleSimWorker': 'worker', 'ScriptRequest': 'script_executor',
            'DexScaleSimWorkerAPI': 'api', 'DexScaleSimWorkerHTTP': 'http_api',
        }
        assert set(worker.__all__) == set(modules)
        for name, module in modules.items():
            assert getattr(worker, name) is getattr(import_module(f'dex_scale.sim_worker.{module}'), name)
        """,
        tmp_path,
    )
