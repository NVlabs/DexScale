"""The metadata semaphore is not robust: a bounded acquire turns a dead
holder into a loud error instead of a silent cluster-wide hang."""
import os

import pytest

from dex_scale.replay_buffers import SharedStorageConfig
from dex_scale.replay_buffers.shared_metadata import MetadataLockTimeout, SharedMetadata

pytestmark = pytest.mark.replay_buffer


@pytest.fixture
def md():
    md = SharedMetadata(f"test_lock_timeout_{os.getpid()}", max_num_slots=8, create=True, lock_timeout_s=0.05)
    yield md
    md.close()
    md.unlink()


def test_a_held_lock_fails_loud_after_the_bound(md):
    md._lock.acquire()                                  # a holder that died mid-critical-section
    with pytest.raises(MetadataLockTimeout, match="not released within 0.05s"):
        with md:
            pass
    assert md.acquire_lock(timeout=0.01) is False       # an explicit bound keeps the bool contract
    assert md.acquire_lock(block=False) is False
    md._lock.release()
    with md:                                            # released: the normal fast path
        pass
    assert md.acquire_lock() is True
    md.release_lock()


def test_the_bound_rides_the_published_storage_config():
    # Writers rebuild SharedStorageConfig from the owner's saved dict, so the
    # bound must survive the round trip to reach every attached process.
    cfg = SharedStorageConfig(timesteps=4, max_num_slots=8, metadata_lock_timeout_s=3.0)
    assert SharedStorageConfig.from_dict(cfg.to_dict()).metadata_lock_timeout_s == 3.0
