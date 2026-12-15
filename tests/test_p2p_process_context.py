"""P2P context policy stays explicit and detached helpers follow their creator."""

import multiprocessing as mp
import os
import subprocess
import sys
import textwrap
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from dex_scale.replay_buffers.p2p_copy_process import P2PCopyProcess


def _run(script: str, tmp_path: Path) -> None:
    path = tmp_path / "probe.py"
    path.write_text(textwrap.dedent(script))
    result = subprocess.run(
        [sys.executable, str(path)], capture_output=True, text=True, timeout=30,
        env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "16",
             "MKL_NUM_THREADS": "16", "OPENBLAS_NUM_THREADS": "16"},
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_default_context_does_not_replace_process_policy(tmp_path: Path) -> None:
    _run("""
        import multiprocessing as mp
        from dex_scale.replay_buffers.p2p_copy_process import P2PCopyProcess
        if __name__ == '__main__':
            mp.set_start_method('forkserver')
            helper = P2PCopyProcess('cuda:0', 'unused', identity='test')
            assert helper.mp_ctx.get_start_method() == 'spawn'
            assert mp.get_start_method() == 'forkserver'
            helper.stop()
    """, tmp_path)


@pytest.mark.parametrize("method", ["spawn", "forkserver"])
def test_explicit_context_is_used_without_creating_a_process(method: str) -> None:
    context = mp.get_context(method)
    helper = P2PCopyProcess("cuda:0", "unused", identity="test", mp_context=context)
    assert helper.mp_ctx is context
    assert helper.process is None
    helper.stop()


def test_fork_context_is_refused_before_start() -> None:
    with pytest.raises(ValueError, match="spawn or forkserver"):
        P2PCopyProcess("cuda:0", "unused", identity="test", mp_context=mp.get_context("fork"))


def test_worker_passes_context_to_its_script_executor(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from dex_scale.sim_worker import worker as dex_worker

    context = mp.get_context("forkserver")
    monkeypatch.setattr(dex_worker, "DexScaleSimWorkerRegistry", Mock())
    worker = dex_worker.DexScaleSimWorker(
        str(tmp_path / "queue"), str(tmp_path / "done"), str(tmp_path / "failed"),
        1.0, None, None, enable_http=False, p2p_context=context,
    )
    assert worker.executor.p2p_context is context


def test_rollout_attachment_forwards_context_without_serializing_it(monkeypatch: pytest.MonkeyPatch) -> None:
    from dex_scale.rollouts import base as base_rollout

    context = mp.get_context("forkserver")
    config = SimpleNamespace(device="cuda:1", use_separate_process=False)
    storage = Mock()
    storage.load_config.return_value = config
    monkeypatch.setattr(base_rollout, "SharedGPUStorage", storage)
    agent = SimpleNamespace(config={"buffer_name": "test", "worker_id": 2}, device="cuda:0", p2p_context=context)
    base_rollout.Rollout._attach_storage(agent)
    storage.assert_called_once_with(config, role="writer", verbose=False, p2p_context=context)
    assert vars(config) == {"device": "cuda:0", "use_separate_process": True}


def test_forkserver_preload_changes_only_the_server_thread_policy(tmp_path: Path) -> None:
    _run("""
        import multiprocessing as mp
        import os
        import sys
        from pathlib import Path

        def child(connection):
            import torch
            connection.send({
                'env': [os.environ[key] for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS')],
                'torch_threads': torch.get_num_threads(),
                'server_threads': len(list(Path(f'/proc/{os.getppid()}/task').iterdir())),
                'cuda': torch.cuda.is_initialized(),
            })
            connection.close()

        if __name__ == '__main__':
            mp.set_forkserver_preload(['dex_scale.replay_buffers._p2p_forkserver'])
            context = mp.get_context('forkserver')
            receiver, sender = context.Pipe(duplex=False)
            process = context.Process(target=child, args=(sender,))
            process.start()
            sender.close()
            try:
                assert receiver.poll(10)
                result = receiver.recv()
                process.join(timeout=10)
                assert process.exitcode == 0
                assert result == {'env': ['1', '1', '1'], 'torch_threads': 1, 'server_threads': 1, 'cuda': False}
                assert 'torch' not in sys.modules
                assert all(os.environ[key] == '16' for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'))
            finally:
                if process.is_alive():
                    process.kill()
                    process.join()
                process.close()
                receiver.close()
    """, tmp_path)


def test_creator_watch_stops_child_while_forkserver_survives(tmp_path: Path) -> None:
    _run("""
        import multiprocessing as mp
        import os
        import time
        import psutil

        def keeper():
            time.sleep(20)

        def helper(report):
            from dex_scale.replay_buffers.p2p_copy_process import _watch_creator
            _watch_creator()
            report.send((os.getpid(), os.getppid()))
            report.close()
            time.sleep(20)

        def creator(report):
            context = mp.get_context('forkserver')
            keep = context.Process(target=keeper)
            keep.start()
            report.send(keep.pid)
            child = context.Process(target=helper, args=(report,))
            child.start()
            report.close()
            child.join()
            keep.kill()
            keep.join()

        def alive(process):
            try:
                return process.status() != psutil.STATUS_ZOMBIE
            except psutil.NoSuchProcess:
                return False

        if __name__ == '__main__':
            context = mp.get_context('spawn')
            receiver, sender = context.Pipe(duplex=False)
            parent = context.Process(target=creator, args=(sender,))
            parent.start()
            sender.close()
            keep = child = None
            try:
                assert receiver.poll(10)
                keep = psutil.Process(receiver.recv())
                assert receiver.poll(10)
                child_pid, server_pid = receiver.recv()
                child = psutil.Process(child_pid)
                server = psutil.Process(server_pid)
                parent.kill()
                parent.join(timeout=5)
                deadline = time.monotonic() + 3
                while alive(child) and time.monotonic() < deadline:
                    time.sleep(0.01)
                assert not alive(child), 'copy helper outlived its creator'
                assert alive(server) and alive(keep), 'test requires a surviving forkserver'
            finally:
                for process in (child, keep):
                    if process is not None and alive(process):
                        try:
                            process.kill()
                        except psutil.NoSuchProcess:
                            pass  # exited, or reaped as an orphan, after the alive() check
                if parent.is_alive():
                    parent.kill()
                    parent.join(timeout=5)
                parent.close()
                receiver.close()
    """, tmp_path)
