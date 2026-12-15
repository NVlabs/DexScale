"""A failed collective fences training and releases each native handle once."""

import ctypes as ct
from contextlib import nullcontext
from functools import partial
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import torch.distributed as dist

from dex_scale.elastic.collectives import ElasticCollectives
from dex_scale.elastic.nccl import NCCLCommunicator, NCCLError


@pytest.fixture
def native(monkeypatch):
    library = Mock()

    def version(address):
        ct.cast(address, ct.POINTER(ct.c_int)).contents.value = 22907
        return 0

    def initialize(address, size, uid, rank):
        ct.cast(address, ct.POINTER(ct.c_void_p)).contents.value = 101
        return 0

    def grow(parent, size, uid, rank, address, config):
        ct.cast(address, ct.POINTER(ct.c_void_p)).contents.value = 202
        return 0

    def shrink(parent, ranks, count, address, config, flags):
        ct.cast(address, ct.POINTER(ct.c_void_p)).contents.value = 202
        return 0

    library.ncclGetVersion.side_effect = version
    library.ncclCommInitRank.side_effect = initialize
    library.ncclCommGrow.side_effect = grow
    library.ncclCommShrink.side_effect = shrink
    library.ncclCommDestroy.return_value = 0
    library.ncclCommAbort.return_value = 0
    library.ncclGetErrorString.return_value = b"destroy failed"
    monkeypatch.setattr(ct, "CDLL", lambda path: library)
    monkeypatch.setattr(torch.cuda, "device", lambda device: nullcontext())
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device: None)
    communicator = NCCLCommunicator(torch.device("cuda:0"))
    communicator.initialize(bytes(128), rank=0, size=2)
    return communicator, library


@pytest.mark.parametrize("change", ["grow", "shrink"])
def test_new_communicator_is_still_owned_when_parent_destruction_fails(native, change):
    communicator, library = native
    library.ncclCommDestroy.return_value = 1
    with pytest.raises(NCCLError, match="destroy failed"):
        if change == "grow":
            communicator.grow(bytes(128), rank=0, size=3)
        else:
            communicator.shrink((1,))
    communicator.abort()
    assert library.ncclCommAbort.call_args.args[0].value == 202
    assert library.ncclCommDestroy.call_args.args[0].value == 101
    communicator.abort()
    assert library.ncclCommAbort.call_count == 1


def test_failed_destroy_does_not_leave_an_invalid_handle_for_abort(native):
    communicator, library = native
    library.ncclCommDestroy.return_value = 1
    with pytest.raises(NCCLError, match="destroy failed"):
        communicator.close()
    communicator.abort()
    library.ncclCommAbort.assert_not_called()


@pytest.fixture
def backend(monkeypatch):
    native = Mock(rank=0, size=1, version=22907)
    native.unique_id.return_value = bytes(128)
    control = Mock(spec=dist.ProcessGroup)
    monkeypatch.setattr("dex_scale.elastic.collectives.NCCLCommunicator", lambda *args: native)
    monkeypatch.setattr(dist, "is_initialized", lambda: False)
    monkeypatch.setattr(dist, "init_process_group", lambda *args, **kwargs: None)
    monkeypatch.setattr(dist, "destroy_process_group", lambda *args: None)
    monkeypatch.setattr(dist, "group", SimpleNamespace(WORLD=control))
    group = ElasticCollectives(store=dist.HashStore(), run_id="failure-test", worker_id="a", device="cuda:0")
    assert group.transition(before=(), after=("a",), generation=0)
    return group, native, control


@pytest.mark.parametrize("operation", ["all_reduce", "broadcast", "barrier", "synchronize", "all_gather_bytes"])
def test_collective_failure_fences_subsequent_training(backend, operation):
    group, native, control = backend
    error = RuntimeError("collective failed")
    tensor = torch.ones(1)
    if operation == "all_reduce":
        control.allreduce.side_effect = error
        call = partial(group.all_reduce, tensor, dist.ReduceOp.SUM)
    elif operation == "broadcast":
        control.broadcast.side_effect = error
        call = partial(group.broadcast, tensor, 0)
    elif operation == "barrier":
        control.barrier.side_effect = error
        call = group.barrier
    elif operation == "synchronize":
        native.synchronize.side_effect = error
        call = group.synchronize
    elif operation == "all_gather_bytes":
        control.allgather.side_effect = error
        call = partial(group.all_gather_bytes, b"message")
    else:
        raise ValueError(operation)
    with pytest.raises(RuntimeError, match="collective failed"):
        call()
    with pytest.raises(RuntimeError, match="training is fenced"):
        group.all_reduce(tensor, dist.ReduceOp.SUM)
    group.close()
    native.abort.assert_called_once()


def test_byte_gather_limits_padded_allocation_before_allocating(backend, monkeypatch):
    group, native, control = backend
    group.members = ("a", "b")
    native.size = 2

    def gather_lengths(outputs, inputs):
        outputs[0][0].fill_(36 * 1024 * 1024)
        outputs[0][1].fill_(4)
        return Mock()

    def no_payload_allocation(*args, **kwargs):
        raise AssertionError("Oversized padded payload was allocated")

    control.allgather.side_effect = gather_lengths
    monkeypatch.setattr(torch, "zeros", no_payload_allocation)
    with pytest.raises(ValueError, match="64 MiB"):
        group.all_gather_bytes(b"tiny")


def test_invalid_gradient_bucket_fences_the_cohort_before_allocating_a_stream(backend, monkeypatch):
    group, native, _ = backend
    stream = Mock(side_effect=AssertionError("Unexpected stream allocation"))
    monkeypatch.setattr(torch.cuda, "Stream", stream)
    with pytest.raises(ValueError, match="Gradient buckets must reside"):
        group.reduce_gradients(torch.ones(1), overlap=True)
    stream.assert_not_called()
    with pytest.raises(RuntimeError, match="training is fenced"):
        group.barrier()
    group.close()
    native.abort.assert_called_once()
