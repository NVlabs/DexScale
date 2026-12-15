"""Regression: ``Learner.on_shutdown`` must be idempotent.

The bug
=======
``on_shutdown`` is called from two places:
  1. The training loop's ``finally`` block
     (e.g. ``dex_rl/learner.py:580``) — runs at the end of training
     OR on signal.
  2. The runner script's ``finally`` block (``dex_scale/runners/learner.py``) —
     runs after the training loop returns.

Both fire on every run. Pre-fix, ``on_shutdown`` ran its full
cleanup sequence on each call — the second invocation re-entered
buffer/policy-manager close paths whose handles were already torn
down, surfacing:

  [Learner] Warning: Error cleaning up policy manager: TypeError(
      "'NoneType' object is not subscriptable")
  [Learner] Warning: Error cleaning up DDP: AssertionError()

The fix
=======
A ``_shutdown_done`` latch in ``__init__`` flips True on first
invocation; subsequent calls early-return as no-ops. The first
invocation also nulls ``self.storage`` and ``self.policy_manager``
in ``finally`` blocks so any code path that re-reads them sees None
explicitly rather than a partially-torn-down object.

What this test pins
===================
1. ``_shutdown_done`` is initialized to ``False`` in ``__init__``.
2. ``on_shutdown`` early-returns when ``_shutdown_done`` is already
   ``True`` (no "Shutting down..." print, no cleanup calls).
3. After a real ``on_shutdown`` invocation, ``buffer`` and
   ``policy_manager`` are set to ``None``.
4. A second ``on_shutdown`` call is a silent no-op — does NOT
   re-enter buffer.close, policy_manager.close, or
   dist.destroy_process_group.
"""

from __future__ import annotations

import inspect
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from dex_scale.learners.base import Learner


def _make_learner_instance():
    """Build a concrete-enough Learner subclass instance so we
    can drive ``on_shutdown`` without going through full setup.

    Bypasses abstract-method enforcement by subclassing and stubbing
    the abstracts. We don't call ``setup`` — we just construct, then
    inject mock buffer/policy_manager fields directly.
    """
    class _StubLearner(Learner):
        # Stub the actual abstract methods on Learner.
        def load_algorithm_config(self):
            return {}
        def create_policy(self, env_info, algorithm_config):
            return None
        def get_extra_buffer_tensors(self, env_info, algorithm_config):
            return []
        def run(self):
            pass

    return _StubLearner(config={
        "task": "stub",
        "policy_device": "cuda:0",
    })


def test_shutdown_done_initialized_false():
    """The idempotency latch must start False in __init__."""
    learner = _make_learner_instance()
    assert hasattr(learner, "_shutdown_done"), (
        "Learner.__init__ must initialize the _shutdown_done latch"
    )
    assert learner._shutdown_done is False


def test_first_on_shutdown_call_runs_cleanup_and_flips_latch():
    """The first invocation runs the full cleanup path and flips the
    latch. Subsequent calls become no-ops."""
    learner = _make_learner_instance()

    # Wire up mocks for the cleanup sites.
    learner.storage = MagicMock()
    learner.storage.role = "owner"
    learner.policy_manager = MagicMock()
    learner.distributed = False  # skip dist.destroy_process_group
    learner.local_rank = 0
    learner._ready_shm_name = None

    # First call: cleanup fires, latch flips, handles nulled.
    learner.on_shutdown()

    assert learner._shutdown_done is True
    assert learner.storage is None, (
        "buffer handle must be nulled after on_shutdown — prevents "
        "re-entry from finding a partially-torn-down object"
    )
    assert learner.policy_manager is None


def test_second_on_shutdown_call_is_no_op():
    """The second invocation must NOT re-enter buffer.close or
    policy_manager.close, because the handles are already gone and
    re-entry was the original bug."""
    learner = _make_learner_instance()

    buffer_mock = MagicMock()
    buffer_mock.role = "owner"
    policy_mgr_mock = MagicMock()
    learner.storage = buffer_mock
    learner.policy_manager = policy_mgr_mock
    learner.distributed = False
    learner.local_rank = 0
    learner._ready_shm_name = None

    # First call: real cleanup.
    learner.on_shutdown()
    assert buffer_mock.close.call_count == 1
    assert policy_mgr_mock.close.call_count == 1

    # Second call: must early-return without re-running cleanup.
    learner.on_shutdown()
    assert buffer_mock.close.call_count == 1, (
        "BUG: second on_shutdown call re-invoked buffer.close — "
        "idempotency latch isn't working"
    )
    assert policy_mgr_mock.close.call_count == 1


def test_second_call_does_not_call_destroy_process_group():
    """The pre-fix AssertionError trace showed DDP destroy being
    called a second time, after the first call already destroyed
    the process group. Pin that destroy_process_group is called at
    most once."""
    learner = _make_learner_instance()
    learner.storage = None
    learner.policy_manager = None
    learner.distributed = True
    learner.local_rank = 0
    learner._ready_shm_name = None

    with patch("dex_scale.learners.base.dist") as mock_dist:
        learner.on_shutdown()
        learner.on_shutdown()

        assert mock_dist.destroy_process_group.call_count == 1, (
            "BUG: dist.destroy_process_group called more than once. "
            "Pre-fix this surfaced as AssertionError on the second call."
        )


def test_shutdown_done_latch_in_source():
    """Code-shape sanity: ``on_shutdown`` must read ``_shutdown_done``
    and early-return."""
    src = inspect.getsource(Learner.on_shutdown)
    assert "_shutdown_done" in src, (
        "on_shutdown must check _shutdown_done to avoid double-cleanup"
    )


def test_failed_attachment_fence_can_be_retried_before_storage_teardown():
    learner = _make_learner_instance()
    learner._session = MagicMock()
    learner._connection_generation = "allocation"
    learner._session.invalidate.side_effect = [OSError("record unavailable"), None]
    storage = learner.storage = MagicMock(role="owner")
    with pytest.raises(OSError, match="record unavailable"):
        learner.on_shutdown()
    assert not learner._shutdown_done
    storage.request_shutdown.assert_not_called()
    storage.close.assert_not_called()
    learner.on_shutdown()
    storage.close.assert_called_once()


def test_failed_finish_does_not_hold_owner_reservation():
    learner = _make_learner_instance()
    learner._session = MagicMock()
    learner._connection_generation = "allocation"
    learner._session.finish.side_effect = OSError("record unavailable")
    learner.on_shutdown()
    learner._session.release_owner.assert_called_once()


def test_metadata_cleanup_failure_does_not_reclassify_confirmed_drain(monkeypatch, capsys):
    from types import SimpleNamespace

    from dex_scale.utils import EnvInfoSharing

    learner = _make_learner_instance()
    learner.config["buffer_name"] = "cleanup"
    learner._session = MagicMock()
    learner._connection_generation = "allocation"
    learner._session.read.return_value = SimpleNamespace(generation="allocation", state="stopped")
    monkeypatch.setattr(EnvInfoSharing, "cleanup", MagicMock(side_effect=OSError("metadata unavailable")))
    learner.on_shutdown()
    output = capsys.readouterr().out
    assert "metadata unavailable" in output
    assert "Shutdown complete" in output
    assert "client drain failed" not in output
    learner._session.release_owner.assert_called_once()


@pytest.mark.parametrize("final,drained,rank,cleared", [
    (True, True, 0, True), (False, True, 0, False),
    (True, False, 0, False), (True, True, 1, False),
])
def test_only_final_drained_owner_clears_environment_metadata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, final: bool, drained: bool, rank: int, cleared: bool,
) -> None:
    from dex_scale.lifecycle.learner_session import LearnerSession
    from dex_scale.utils import EnvInfoSharing

    session = LearnerSession("cleanup", directory=tmp_path)
    generation = session.begin(owner_count=2)
    session.publish_ready(generation)
    if final:
        session.stop()
    info = tmp_path / "cleanup_env_info.json"
    info.write_text("{}")
    info.with_suffix(".writers.json").write_text("{}")
    lock = info.with_suffix(".writers.lock")
    lock.touch()
    inode = lock.stat().st_ino
    monkeypatch.setattr(EnvInfoSharing, "_get_info_path", lambda name: info)
    learner = _make_learner_instance()
    learner.config["buffer_name"] = "cleanup"
    learner.local_rank = rank
    learner._session = session
    learner._connection_generation = generation
    learner.storage = MagicMock(role="owner")
    learner.storage.wait_for_all_connections_closed.return_value = drained
    learner.on_shutdown()

    assert info.exists() is not cleared
    assert info.with_suffix(".writers.json").exists() is not cleared
    assert lock.stat().st_ino == inode
    assert session.path.exists()
