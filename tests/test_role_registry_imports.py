"""Role discovery stays independent and persistent workers keep loaded classes."""

import os
import subprocess
import sys
import textwrap

import pytest


def run_probe(script, tmp_path):
    result = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(script), str(tmp_path)],
        capture_output=True, text=True, timeout=90,
        env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1",
             "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "WANDB_MODE": "disabled"},
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("role,implementation", [("learner", "DexRLLearner"), ("rollout", "DexRLRollout")])
def test_selection_does_not_import_opposite_role_or_rl_games(tmp_path, role, implementation):
    other = "rollouts" if role == "learner" else "learners"
    run_probe(f'''
        import importlib.abc
        import sys
        from importlib import import_module

        class RejectUnselected(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname == 'rl_games' or fullname.startswith(('rl_games.', 'dex_scale.{other}')):
                    raise AssertionError('Unselected import: ' + fullname)

        sys.meta_path.insert(0, RejectUnselected())
        module = import_module('dex_scale.{role}s')
        selected = module.get_{role}('dex_rl')
        assert selected is module.{implementation}
        assert selected.__module__ == 'dex_scale.{role}s.dex_rl'
        assert 'dex_rl.algos.ppo' in sys.modules and 'dex_rl.algos.dagger' in sys.modules
        import torch
        assert not torch.cuda.is_initialized()
    ''', tmp_path)


def test_registry_imports_need_no_training_or_simulator_dependencies(tmp_path):
    run_probe('''
        import importlib.abc
        import sys
        class RejectRuntime(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname.split('.')[0] in {'torch', 'dex_rl', 'gym', 'gymnasium', 'isaaclab', 'rl_games'}:
                    raise AssertionError(fullname)
        sys.meta_path.insert(0, RejectRuntime())
        from dex_scale.learners import register_learner, get_learner
        from dex_scale.rollouts import register_rollout, get_rollout
        import dex_scale.learners as learners
        import dex_scale.rollouts as rollouts
        assert {'Learner', 'DexRLLearner'} <= set(dir(learners))
        assert {'Rollout', 'DexRLRollout'} <= set(dir(rollouts))
        class Custom: pass
        register_learner('custom')(Custom)
        register_rollout('custom')(Custom)
        assert get_learner('custom') is get_rollout('custom') is Custom
    ''', tmp_path)


@pytest.mark.parametrize("role", ["learner", "rollout"])
@pytest.mark.parametrize("first_load", ["opposite", "public", "listing"])
def test_custom_registration_survives_discovery_reload_and_independent_clear(tmp_path, role, first_load):
    run_probe(f"ROLE = {role!r}\nFIRST_LOAD = {first_load!r}\n" + textwrap.dedent('''
        import contextlib
        import importlib
        import io
        package = importlib.import_module('dex_scale.' + ROLE + 's')
        registry = importlib.import_module(package.__name__ + '.registry')
        other_role = 'rollout' if ROLE == 'learner' else 'learner'
        other = importlib.import_module('dex_scale.' + other_role + 's.registry')
        register = getattr(registry, 'register_' + ROLE)
        get = getattr(registry, 'get_' + ROLE)
        class Custom: pass
        register('dex_rl')(Custom)
        register('custom_only')(Custom)
        getattr(other, 'register_' + other_role)('opposite_only')(Custom)
        name = 'DexRLLearner' if ROLE == 'learner' else 'DexRLRollout'
        messages = io.StringIO()
        with contextlib.redirect_stderr(messages):
            if FIRST_LOAD == 'public':
                getattr(package, name)
            elif FIRST_LOAD == 'listing':
                getattr(registry, 'list_' + ROLE + 's')()
            getattr(other, 'get_' + other_role)('dex_rl')
            concrete = getattr(package, name)
        assert get('dex_rl') is Custom and concrete is not Custom
        assert 'Overwriting' not in messages.getvalue()
        importlib.reload(registry)
        assert getattr(registry, 'get_' + ROLE)('custom_only') is Custom
        registry.clear()
        assert get('dex_rl') is concrete
        assert 'custom_only' not in getattr(registry, 'list_' + ROLE + 's')()
        assert getattr(other, 'get_' + other_role)('opposite_only') is Custom
        importlib.reload(package)
        assert getattr(package, name) is concrete
    '''), tmp_path)


@pytest.mark.parametrize("role", ["learner", "rollout"])
def test_failed_import_restores_registration_and_preserves_import_error(tmp_path, role):
    run_probe(f"ROLE = {role!r}\n" + textwrap.dedent('''
        import importlib
        import dex_scale._registry as engine
        registry = importlib.import_module('dex_scale.' + ROLE + 's.registry')
        package = importlib.import_module('dex_scale.' + ROLE + 's')
        get = getattr(registry, 'get_' + ROLE)
        register = getattr(registry, 'register_' + ROLE)
        class Custom: pass
        class Partial: pass
        register('dex_rl')(Custom)
        original = engine.import_module
        def fail_import(name):
            if name == 'dex_scale.' + ROLE + 's.dex_rl':
                register('dex_rl')(Partial)
                raise ImportError('missing selected dependency')
            return original(name)
        engine.import_module = fail_import
        for registered in (True, False):
            if not registered:
                registry.clear()
            try:
                registry.load_builtins('dex_rl')
            except ValueError as error:
                assert isinstance(error.__cause__, ImportError)
            else:
                raise AssertionError('Unavailable implementation accepted')
            if registered:
                assert get('dex_rl') is Custom
            else:
                assert 'dex_rl' not in getattr(registry, 'list_' + ROLE + 's')()
        engine.import_module = original
        concrete = get('dex_rl')
        assert concrete is getattr(package, 'DexRLLearner' if ROLE == 'learner' else 'DexRLRollout')
        try:
            get('unknown')
        except ValueError as error:
            assert 'unknown' in str(error) and 'Available ' + ROLE + 's' in str(error)
        else:
            raise AssertionError('Unknown implementation accepted')
    '''), tmp_path)



def test_worker_preloads_before_fingerprint_and_preserves_classes(tmp_path):
    run_probe('''
        import sys
        from pathlib import Path
        from dex_scale.sim_worker.script_executor import ScriptExecutor
        from dex_scale.learners import get_learner
        from dex_scale.rollouts import get_rollout
        from dex_scale.utils.build_info import loaded_builds, build_hashes
        root = Path(sys.argv[1])
        executor = ScriptExecutor(root, root, root, None, None, enable_interrupt_trace=False)
        builds = loaded_builds()
        assert builds['dex_rl'] and builds == build_hashes()
        classes = [get_learner('dex_rl'), get_rollout('dex_rl')]
        for _ in range(2):
            executor.reload_modules()
            assert classes == [get_learner('dex_rl'), get_rollout('dex_rl')]
            assert loaded_builds() is builds
            from dex_scale.utils import build_info
            assert build_info.loaded_builds() is builds
    ''', tmp_path)
