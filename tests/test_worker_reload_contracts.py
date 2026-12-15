"""Persistent agents and extension hooks keep their contracts across real reloads."""

import os
import subprocess
import sys
import textwrap


def test_worker_reload_preserves_shutdown_exceptions_and_hook_abc(tmp_path):
    # Run the real worker reload in another interpreter: reloading the framework
    # inside pytest would invalidate classes imported by unrelated collected tests.
    script = textwrap.dedent("""
        from pathlib import Path
        from types import SimpleNamespace
        from uuid import uuid4

        from dex_scale.rollouts.base import Rollout
        from dex_scale.sim_worker.script_executor import ScriptExecutor
        from dex_scale.lifecycle import Hook, HookSpec

        class ExistingHook(Hook):
            pass

        wire = HookSpec(ExistingHook).to_wire()
        root = Path(__import__('sys').argv[1])
        executor = ScriptExecutor(root, root, root, None, None, enable_interrupt_trace=False)
        failures = []
        for cycle in range(2):
            executor.reload_modules()
            from dex_scale.lifecycle import HookSpec
            from dex_scale.lifecycle.learner_session import LearnerSession
            from dex_scale.replay_buffers.config import BufferConfig
            from dex_scale.replay_buffers.shared_metadata import SharedMetadata
            from dex_scale.replay_buffers.slot_manager import SlotManager

            try:
                assert HookSpec.from_wire(wire).cls is ExistingHook
            except Exception as error:
                failures.append(('hook', cycle, repr(error)))

            name = 'reload_contract_' + uuid4().hex
            session = LearnerSession(name, directory=root)
            session.stop()
            metadata = SharedMetadata(name, max_num_slots=1, create=True)
            manager = SlotManager(metadata, replay_buffer=BufferConfig(round_slots=1))
            try:
                manager.claim_range(worker_id=1, num_slots=1)
                metadata.request_shutdown()
                events = []

                def reconnect():
                    events.append('reconnect')
                    with session.attach():
                        raise AssertionError('a stopped experiment cannot attach')

                rollout = SimpleNamespace(
                    worker_id=1, should_stop=lambda: False,
                    collect_rollout=lambda: manager.claim_range(1, 1, timeout=0.1),
                    disconnect_learner=lambda: events.append('disconnect'),
                    connect_learner=reconnect,
                )
                try:
                    Rollout._run_continuous(rollout)
                    assert events == ['disconnect', 'reconnect']
                except Exception as error:
                    failures.append(('blocked claim shutdown', cycle, repr(error)))

                # Also exercise ExperimentStopped even if the first catch failed.
                rollout.collect_rollout = reconnect
                try:
                    Rollout._run_continuous(rollout)
                except Exception as error:
                    failures.append(('experiment shutdown', cycle, repr(error)))
            finally:
                metadata.close()
                metadata.unlink()
        assert not failures, failures
    """)
    result = subprocess.run(
        [sys.executable, "-c", script, str(tmp_path)], capture_output=True, text=True,
        env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "PYTHONDONTWRITEBYTECODE": "1"}, timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_worker_reload_rebinds_dex_rl_model_factories_to_reloaded_classes(tmp_path):
    # dex_rl.models.build holds no registry: reloading it with its package keeps the
    # policy class it constructs identical to the one the reloaded package exports.
    script = textwrap.dedent("""
        import sys
        from pathlib import Path

        import dex_rl.models.factory  # noqa: F401  (imports dex_rl.models.build)
        from dex_scale.sim_worker.script_executor import ScriptExecutor

        root = Path(sys.argv[1])
        executor = ScriptExecutor(root, root, root, None, None, enable_interrupt_trace=False)
        executor.reload_prefixes.add('dex_rl.models')
        before = sys.modules['dex_rl.models.policies.composed'].ComposedPolicy
        executor.reload_modules()
        composed = sys.modules['dex_rl.models.policies.composed'].ComposedPolicy
        assert composed is not before, 'dex_rl.models.policies.composed was not reloaded'
        assert sys.modules['dex_rl.models.build'].ComposedPolicy is composed
    """)
    result = subprocess.run(
        [sys.executable, "-c", script, str(tmp_path)], capture_output=True, text=True,
        env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "PYTHONDONTWRITEBYTECODE": "1"}, timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr
