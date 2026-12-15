"""NCCL communicator ownership, independent of torch process-group lifetimes."""

from __future__ import annotations

import ctypes as ct

import torch
import torch.distributed as dist


class NCCLError(RuntimeError):
    """A native collective failed; callers must fence the learner cohort."""


class _UniqueId(ct.Structure):
    _fields_ = [("internal", ct.c_char * 128)]


_DTYPES = {
    torch.int8: 0,
    torch.uint8: 1,
    torch.int32: 2,
    torch.int64: 4,
    torch.float16: 6,
    torch.float32: 7,
    torch.float64: 8,
    torch.bfloat16: 9,
}
_REDUCTIONS = {
    dist.ReduceOp.SUM: 0,
    dist.ReduceOp.PRODUCT: 1,
    dist.ReduceOp.MAX: 2,
    dist.ReduceOp.MIN: 3,
    dist.ReduceOp.AVG: 4,
}


class NCCLCommunicator:
    """Own one native communicator on a fixed CUDA device.

    Membership changes require a host boundary on every participant. Collectives
    enqueue on the caller's stream; ``synchronize`` must precede a membership
    change or destruction. Library selection is explicit: loading an older NCCL
    never falls back to process restarts or torch group reinitialization.
    """

    def __init__(self, device: torch.device, library: str = "libnccl.so.2") -> None:
        if device.type != "cuda" or device.index is None:
            raise ValueError("NCCL requires an explicit CUDA device index")
        self.device = device
        self.rank = -1
        self.size = 0
        self._comm = ct.c_void_p()
        self._lib = ct.CDLL(library)
        self._lib.ncclGetVersion.argtypes = [ct.POINTER(ct.c_int)]
        self._lib.ncclGetVersion.restype = ct.c_int
        version = ct.c_int()
        result = self._lib.ncclGetVersion(ct.byref(version))
        if result:
            raise NCCLError(f"ncclGetVersion failed with status {result}")
        self.version = version.value
        if self.version < 22900:
            raise NCCLError(f"NCCL elasticity needs runtime >= 2.29; {library} reports {self.version}")
        pointer = ct.c_void_p
        signatures = {
            "ncclGetUniqueId": [ct.POINTER(_UniqueId)],
            "ncclCommGetUniqueId": [pointer, ct.POINTER(_UniqueId)],
            "ncclCommInitRank": [ct.POINTER(pointer), ct.c_int, _UniqueId, ct.c_int],
            "ncclCommGrow": [pointer, ct.c_int, ct.POINTER(_UniqueId), ct.c_int, ct.POINTER(pointer), pointer],
            "ncclCommShrink": [pointer, ct.POINTER(ct.c_int), ct.c_int, ct.POINTER(pointer), pointer, ct.c_int],
            "ncclCommDestroy": [pointer],
            "ncclCommAbort": [pointer],
            "ncclAllReduce": [pointer, pointer, ct.c_size_t, ct.c_int, ct.c_int, pointer, pointer],
            "ncclBroadcast": [pointer, pointer, ct.c_size_t, ct.c_int, ct.c_int, pointer, pointer],
            "ncclGetErrorString": [ct.c_int],
        }
        for name, arguments in signatures.items():
            try:
                function = getattr(self._lib, name)
            except AttributeError as error:
                raise NCCLError(f"{library} reports {self.version} but does not export {name}") from error
            function.argtypes = arguments
            function.restype = ct.c_char_p if name == "ncclGetErrorString" else ct.c_int

    def _check(self, result: int) -> None:
        if result:
            raise NCCLError(self._lib.ncclGetErrorString(result).decode())

    def unique_id(self, *, grow: bool = False) -> bytes:
        """Generate one rendezvous ID on the coordinator, once per admission."""
        uid = _UniqueId()
        if grow:
            if not self._comm.value:
                raise ValueError("Growth requires an existing communicator")
            self.synchronize()
            self._check(self._lib.ncclCommGetUniqueId(self._comm, ct.byref(uid)))
        else:
            self._check(self._lib.ncclGetUniqueId(ct.byref(uid)))
        return bytes(uid)

    def initialize(self, uid: bytes, *, rank: int, size: int) -> None:
        """Create an initial communicator; every initial learner calls this."""
        if self._comm.value or not 0 <= rank < size:
            raise ValueError("Invalid initial NCCL membership")
        with torch.cuda.device(self.device):
            self._check(self._lib.ncclCommInitRank(ct.byref(self._comm), size, _UniqueId.from_buffer_copy(uid), rank))
        self.rank, self.size = rank, size

    def grow(self, uid: bytes, *, rank: int, size: int) -> None:
        """Append new ranks while retaining this process and all its tensors."""
        existing = bool(self._comm.value)
        if not 0 <= rank < size or (existing and (size <= self.size or rank != self.rank)):
            raise ValueError("Growth must append ranks without renumbering survivors")
        self.synchronize()
        identifier = _UniqueId.from_buffer_copy(uid)
        new = ct.c_void_p()
        uid_pointer = ct.byref(identifier) if not existing or self.rank == 0 else None
        with torch.cuda.device(self.device):
            self._check(
                self._lib.ncclCommGrow(self._comm, size, uid_pointer, -1 if existing else rank, ct.byref(new), None)
            )
            parent = self._comm
            self._comm, self.rank, self.size = new, rank, size
            if existing:
                # Destroy invalidates the parent even on an error. Keep the
                # new handle owned so fault cleanup can abort it exactly once.
                self._check(self._lib.ncclCommDestroy(parent))

    def shrink(self, excluded: tuple[int, ...]) -> None:
        """Remove ranks; only survivors call this, departing ranks call close."""
        if (
            not excluded
            or tuple(sorted(set(excluded))) != excluded
            or excluded[0] < 0
            or excluded[-1] >= self.size
            or self.rank in excluded
        ):
            raise ValueError("Shrink needs valid sorted exclusions and a surviving caller")
        self.synchronize()
        new = ct.c_void_p()
        ranks = (ct.c_int * len(excluded))(*excluded)
        with torch.cuda.device(self.device):
            self._check(self._lib.ncclCommShrink(self._comm, ranks, len(excluded), ct.byref(new), None, 0))
            parent, self._comm = self._comm, new
            self.rank -= sum(rank < self.rank for rank in excluded)
            self.size -= len(excluded)
            self._check(self._lib.ncclCommDestroy(parent))

    def _tensor_type(self, tensor: torch.Tensor) -> int:
        if not self._comm.value:
            raise RuntimeError("No active NCCL communicator")
        if tensor.device != self.device or not tensor.is_contiguous() or tensor.dtype not in _DTYPES:
            raise ValueError(
                f"NCCL needs a contiguous supported tensor on {self.device}, got {tensor.dtype} on {tensor.device}"
            )
        return _DTYPES[tensor.dtype]

    def all_reduce(self, tensor: torch.Tensor, op: dist.ReduceOp.RedOpType) -> None:
        """Enqueue an in-place reduction on the caller's CUDA stream."""
        dtype = self._tensor_type(tensor)
        if op not in _REDUCTIONS:
            raise ValueError(f"Unsupported NCCL reduction {op}")
        with torch.cuda.device(self.device):
            self._check(
                self._lib.ncclAllReduce(
                    tensor.data_ptr(),
                    tensor.data_ptr(),
                    tensor.numel(),
                    dtype,
                    _REDUCTIONS[op],
                    self._comm,
                    torch.cuda.current_stream(self.device).cuda_stream,
                )
            )

    def broadcast(self, tensor: torch.Tensor, source: int) -> None:
        """Enqueue an in-place broadcast on the caller's CUDA stream."""
        dtype = self._tensor_type(tensor)
        if not 0 <= source < self.size:
            raise ValueError("Invalid NCCL broadcast source")
        with torch.cuda.device(self.device):
            self._check(
                self._lib.ncclBroadcast(
                    tensor.data_ptr(),
                    tensor.data_ptr(),
                    tensor.numel(),
                    dtype,
                    source,
                    self._comm,
                    torch.cuda.current_stream(self.device).cuda_stream,
                )
            )

    def synchronize(self) -> None:
        """Drain all device streams before changing or destroying membership."""
        torch.cuda.synchronize(self.device)

    def close(self) -> None:
        """Gracefully release only communication resources; tensors stay owned."""
        if self._comm.value:
            self.synchronize()
            with torch.cuda.device(self.device):
                handle, self._comm = self._comm, ct.c_void_p()
                self.rank, self.size = -1, 0
                self._check(self._lib.ncclCommDestroy(handle))
        self.rank, self.size = -1, 0

    def abort(self) -> None:
        """Fault cleanup; does not establish successful completion or a drain."""
        if self._comm.value:
            with torch.cuda.device(self.device):
                handle, self._comm = self._comm, ct.c_void_p()
                self.rank, self.size = -1, 0
                self._check(self._lib.ncclCommAbort(handle))
        self.rank, self.size = -1, 0
