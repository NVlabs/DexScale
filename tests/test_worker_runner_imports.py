"""Spawned copy helpers import the worker runner without simulator dependencies."""

import os
import subprocess
import sys
import textwrap

import pytest


def _run(script: str) -> None:
    result = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(script)],
        env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"},
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("spawn_reexecution", [False, True])
def test_runner_import_does_not_boot_simulator(spawn_reexecution: bool) -> None:
    _run(f"""
        import importlib
        import runpy
        import sys

        forbidden = ('isaaclab', 'isaacsim', 'carb', 'torch', 'dex_scale.sim_worker.worker')
        class RejectRuntimeImport:
            def find_spec(self, fullname, path=None, target=None):
                if any(fullname == prefix or fullname.startswith(prefix + '.') for prefix in forbidden):
                    raise AssertionError('runtime import during child bootstrap: ' + fullname)
        sys.meta_path.insert(0, RejectRuntimeImport())
        if {spawn_reexecution!r}:
            runner = runpy.run_module('dex_scale.runners.sim_worker', run_name='__mp_main__')
            assert callable(runner['main'])
        else:
            runner = importlib.import_module('dex_scale.runners.sim_worker')
            assert callable(runner.main)
        assert not any(name in sys.modules for name in forbidden)
    """)


def test_runner_main_loads_launcher_before_worker_and_preserves_cli() -> None:
    _run("""
        import argparse
        import multiprocessing as mp
        import sys
        import types
        from unittest.mock import Mock

        events = []
        preload = Mock()
        mp.set_forkserver_preload = preload
        app = Mock()
        app.close.side_effect = lambda: events.append('app.close')
        class Launcher:
            @staticmethod
            def add_app_launcher_args(parser):
                parser.add_argument('--device', default='cpu')
                parser.add_argument('--headless', action='store_true')
            def __init__(self, args):
                assert args.device == 'cuda:1' and args.enable_cameras and args.headless
                events.append('launcher')
                self.app = app
        launcher_module = types.ModuleType('isaaclab.app')
        launcher_module.AppLauncher = Launcher
        sys.modules['isaaclab.app'] = launcher_module
        import dex_scale.runners.sim_worker as runner
        runner._ensure_default_dirs = lambda args: None
        class Worker:
            def __init__(self, **kwargs):
                assert events == ['launcher']
                assert kwargs['simulation_app'] is app and kwargs['gpu_pool'] == 'cuda:1'
                assert kwargs['p2p_context'].get_start_method() == 'forkserver'
                events.append('worker')
            def setup_signal_handlers(self):
                events.append('signals')
            def run(self):
                events.append('run')
        worker_module = types.ModuleType('dex_scale.sim_worker.worker')
        worker_module.DexScaleSimWorker = Worker
        sys.modules['dex_scale.sim_worker.worker'] = worker_module
        sys.argv = ['worker', '--device', 'cuda:1', '--headless', '--enable_cameras']
        runner.main()
        preload.assert_called_once_with(['dex_scale.replay_buffers._p2p_forkserver'])
        assert events == ['launcher', 'worker', 'signals', 'run', 'app.close']
    """)
