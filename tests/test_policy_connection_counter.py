"""Concurrent rollout detaches must acknowledge every policy client exactly once."""

import gc
import multiprocessing as mp
import time
from multiprocessing import shared_memory
from uuid import uuid4

import numpy as np
import pytest
import torch

from dex_scale.policy_sharing.shared_policy import SharedPolicy

pytestmark = pytest.mark.replay_buffer


class _SlowCounter:
    """Widen the shared read/write interval to exercise concurrent decrements."""

    def __init__(self, array):
        self.array = array

    def __getitem__(self, index):
        value = self.array[index]
        if index == 1:
            time.sleep(0.1)
        return value

    def __setitem__(self, index, value):
        self.array[index] = value


def _detach_client(name, attached):
    manager = SharedPolicy.__new__(SharedPolicy)
    manager.version_shm_name = name
    manager.is_owner = False
    manager.device = torch.device("cpu")
    manager.sync_strategy = "copy"
    manager._shared_states = {}
    manager._local_states = {}
    manager._sampleable_tensors = []
    manager._frozen = None
    manager._attach_version_shm()
    manager.version_counter = _SlowCounter(manager.version_counter)
    # There are no GPU objects in this control-plane test. Remove unrelated
    # collection latency so all detach attempts reach the counter together.
    gc.collect = lambda: 0
    attached.wait(timeout=30)
    manager._close_client()


def test_simultaneous_client_detach_preserves_the_global_count():
    name = f"policy_count_{uuid4().hex}"
    segment = shared_memory.SharedMemory(name=name, create=True, size=16)
    counter = np.ndarray((2,), dtype=np.int64, buffer=segment.buf)
    counter[:] = 0
    context = mp.get_context("spawn")
    attached = context.Barrier(4)
    workers = [context.Process(target=_detach_client, args=(name, attached)) for _ in range(3)]
    try:
        for worker in workers:
            worker.start()
        attached.wait(timeout=30)
        for worker in workers:
            worker.join(timeout=30)
            assert worker.exitcode == 0
        assert int(counter[1]) == 0, "lost decrements strand an otherwise fully drained learner"
    finally:
        for worker in workers:
            if worker.is_alive():
                worker.terminate()
                worker.join(timeout=5)
        del counter
        segment.close()
        segment.unlink()
