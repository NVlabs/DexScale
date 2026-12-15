"""IPC subprocess imports must not bootstrap unrelated training frameworks."""

import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest


def _run_imports(source: str) -> None:
    env = os.environ.copy()
    src = str(Path(__file__).resolve().parents[1] / "src")
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (src, env.get("PYTHONPATH"))))
    result = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(source)],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_utility_metadata_import_avoids_training_frameworks() -> None:
    _run_imports("""
        import sys
        from dex_scale.utils import EnvInfoSharing, process_manager
        assert EnvInfoSharing.__name__ == 'EnvInfoSharing'
        assert callable(process_manager.spawn_process)
        unexpected = {'torch', 'rl_games', 'ray', 'dex_rl'}.intersection(sys.modules)
        assert not unexpected, sorted(unexpected)
    """)


@pytest.mark.parametrize(
    "statement",
    [
        "from dex_scale.replay_buffers import P2PCopyProcess",
        "from dex_scale.replay_buffers.p2p_copy_process import p2p_copy_worker",
    ],
)
def test_p2p_bootstrap_avoids_learner_and_rl_games_imports(statement: str) -> None:
    _run_imports(f"""
        import sys
        {statement}
        import torch
        forbidden = {{'dex_rl', 'rl_games', 'ray', 'torch._inductor',
                      'dex_scale.replay_buffers.config',
                      'dex_scale.replay_buffers.slot_buffer',
                      'dex_scale.replay_buffers.shared_gpu_storage'}}
        unexpected = forbidden.intersection(sys.modules)
        assert not unexpected, sorted(unexpected)
        assert not torch.cuda.is_initialized()
    """)


def test_package_public_exports_keep_canonical_identity() -> None:
    _run_imports("""
        from importlib import import_module
        import dex_scale.utils as utils
        import dex_scale.replay_buffers as replay

        utility_modules = [
            'config_overrides', 'distributed', 'gpu_utils',
            'ipc', 'http_helpers', 'process_manager', 'shared_memory_utils',
            'script_utils', 'profiling_utils',
        ]
        assert utils.__all__ == ['EnvInfoSharing', *utility_modules]
        assert utils.EnvInfoSharing is import_module('dex_scale.utils.env_info_sharing').EnvInfoSharing
        for name in utility_modules:
            assert getattr(utils, name) is import_module(f'dex_scale.utils.{name}')

        replay_modules = {
            'P2PCopyProcess': 'p2p_copy_process',
            'BufferConfig': 'config',
            'SharedGPUStorage': 'shared_gpu_storage',
            'SharedMetadata': 'shared_metadata',
            'SharedSlotBuffer': 'slot_buffer',
            'SharedStorageConfig': 'config',
            'SlotManager': 'slot_manager',
            'StorageTensorSpec': 'tensor_store',
            'TensorStore': 'tensor_store',
        }
        assert replay.__all__ == list(replay_modules)
        for name, module in replay_modules.items():
            assert getattr(replay, name) is getattr(import_module(f'dex_scale.replay_buffers.{module}'), name)
        for package in (utils, replay):
            exported = {}
            exec(f'from {package.__name__} import *', exported)
            for name in package.__all__:
                assert exported[name] is getattr(package, name)
            assert not hasattr(package, 'unknown_export')
    """)


def test_package_exports_follow_reloaded_runtime_classes() -> None:
    _run_imports("""
        from importlib import import_module, reload
        import dex_scale.utils as utils
        import dex_scale.replay_buffers as replay

        for package, name, module_name in (
            (utils, 'EnvInfoSharing', 'dex_scale.utils.env_info_sharing'),
            (replay, 'SharedGPUStorage', 'dex_scale.replay_buffers.shared_gpu_storage'),
            (replay, 'SharedSlotBuffer', 'dex_scale.replay_buffers.slot_buffer'),
        ):
            previous = getattr(package, name)
            module = reload(import_module(module_name))
            assert getattr(module, name) is not previous
            assert getattr(package, name) is getattr(module, name)
    """)
