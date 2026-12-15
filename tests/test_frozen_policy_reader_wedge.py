"""A rollout that dies inside read_guard leaves the reader count wedged; a
blocking publish must give up loudly instead of spinning forever."""
import os

import pytest

from dex_scale.policy_sharing import frozen_policy
from dex_scale.policy_sharing.frozen_policy import FrozenPolicyBuffer
from dex_scale.utils.shared_memory_utils import SharedMemoryLock

pytestmark = pytest.mark.replay_buffer


@pytest.fixture
def make_snapshot():
    made = []

    def make(**bounds):
        snap = FrozenPolicyBuffer(f"test_frozen_wedge_{os.getpid()}", is_owner=True,
                                  frozen_device="cpu", publish="blocking", **bounds)
        made.append(snap)
        return snap

    yield make
    for snap in made:
        snap.close()
        snap._lock.unlink()


def test_blocking_publish_gives_up_on_a_wedged_reader(make_snapshot, capsys):
    snapshot = make_snapshot(reader_drain_s=0.05)
    snapshot._state[frozen_policy._IDX_READERS] = 1          # the dead rollout's count
    published = []
    assert snapshot.publish({}, lambda: published.append(True)) is False
    assert published == []
    assert snapshot._state[frozen_policy._IDX_WRITING] == 0  # nothing left half-open
    assert "reader(s) still inside read_guard" in capsys.readouterr().out
    assert snapshot._lock.acquire(block=False)               # the lock was released
    snapshot._lock.release()


def test_publish_proceeds_once_readers_drain(make_snapshot):
    snapshot = make_snapshot()
    published = []
    assert snapshot.publish({}, lambda: published.append(True)) is True
    assert published == [True]


def test_a_timed_out_reacquire_does_not_post_a_lock_it_does_not_hold(make_snapshot, monkeypatch):
    """The spin loop releases, sleeps and re-acquires; if the re-acquire times out the
    finally must not release a semaphore another process holds (that would break
    mutual exclusion for every later reader/writer)."""
    snapshot = make_snapshot(reader_drain_s=10.0, lock_timeout_s=0.05)
    snapshot._state[frozen_policy._IDX_READERS] = 1
    other = SharedMemoryLock(f"{snapshot.policy_name}_frozen_lock", create=False)
    grabbed = []

    def grab_during_the_spin(seconds):                 # another process takes the lock while we sleep
        if not grabbed:
            assert other.acquire(block=False)
            grabbed.append(True)
    monkeypatch.setattr(frozen_policy.time, "sleep", grab_during_the_spin)
    with pytest.raises(RuntimeError, match="state lock not released"):
        snapshot.publish({}, lambda: None)
    assert snapshot._lock.acquire(block=False) is False   # still the other holder's; not over-posted
    other.release()
    assert snapshot._lock.acquire(block=False) is True
    snapshot._lock.release()
