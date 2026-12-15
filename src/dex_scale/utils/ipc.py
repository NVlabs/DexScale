"""
Inter-Process Communication utilities.

Helpers for:
- Shared memory signaling
- Shutdown coordination
- Process synchronization and per-client CUDA IPC exports
"""

import warnings
from collections.abc import Iterable, Mapping
from multiprocessing import shared_memory
from multiprocessing.connection import Client, Listener
from threading import Event, Thread
from typing import Optional, Tuple

import torch


def signal_ready(flag_name: str, worker_id: Optional[int] = None) -> str:
    """
    Signal readiness via shared memory flag.
    
    Creates or updates a 1-byte shared memory segment to signal that
    a process (e.g., learner) is ready for other processes to connect.
    
    Args:
        flag_name: Name for the shared memory segment
        worker_id: Optional worker ID for logging
        
    Returns:
        The flag name (for cleanup later)
    """
    log_prefix = f"[Worker {worker_id}]" if worker_id is not None else "[Process]"
    
    try:
        # Create a tiny shared memory segment (just 1 byte for the flag)
        shm = shared_memory.SharedMemory(name=flag_name, create=True, size=1)
        shm.buf[0] = 1  # Set flag to 1 (ready)
        shm.close()
        print(f"{log_prefix} ✓ Signaled ready via shared memory")
        
    except FileExistsError:
        # Already exists from previous run, just set it
        shm = shared_memory.SharedMemory(name=flag_name, create=False)
        shm.buf[0] = 1
        shm.close()
        print(f"{log_prefix} ✓ Signaled ready (reusing existing flag)")
        
    except Exception as e:
        print(f"{log_prefix} Warning: Failed to signal ready: {e}")
    
    return flag_name


def cleanup_ready_flag(flag_name: str, worker_id: Optional[int] = None):
    """
    Clean up a ready flag shared memory segment.
    
    Args:
        flag_name: Name of the shared memory segment
        worker_id: Optional worker ID for logging
    """
    log_prefix = f"[Worker {worker_id}]" if worker_id is not None else "[Process]"
    
    try:
        shm = shared_memory.SharedMemory(name=flag_name, create=False)
        shm.close()
        shm.unlink()
        print(f"{log_prefix} ✓ Cleaned up ready flag")
        
    except FileNotFoundError:
        pass  # Already cleaned up
        
    except Exception as e:
        print(f"{log_prefix} Warning: Error cleaning up ready flag: {e}")


def wait_for_ready_flag(flag_name: str, timeout: float = 120.0, worker_id: Optional[int] = None, verbose: bool = True) -> bool:
    """
    Wait for a ready flag to be set.
    
    Args:
        flag_name: Name of the shared memory segment
        timeout: Maximum time to wait in seconds
        worker_id: Optional worker ID for logging
        verbose: If False, suppress timeout warnings (useful for polling loops)
        
    Returns:
        True if flag was set, False if timeout
    
    Note:
        Uses direct file I/O to avoid resource_tracker warnings. The ready flag
        is created/unlinked by the owner process, so we just read the file
        without registering with Python's resource tracker.
    """
    import time
    import os
    
    log_prefix = f"[Worker {worker_id}]" if worker_id is not None else "[Process]"
    shm_path = f"/dev/shm/{flag_name}"
    
    start_time = time.time()
    while time.time() - start_time < timeout:
        try:
            # Use direct file operations to avoid resource_tracker
            # Open, read, close without creating a SharedMemory object
            with open(shm_path, 'rb') as f:
                is_ready = f.read(1)[0] == 1
            
            if is_ready:
                if verbose:
                    print(f"{log_prefix} ✓ Ready flag detected")
                return True
                
        except (FileNotFoundError, IndexError):
            pass  # Not created yet or empty
            
        time.sleep(0.5)
    
    if verbose:
        print(f"{log_prefix} ⚠️  Timeout waiting for ready flag")
    return False


# =============================================================================
# CUDA IPC tensor helpers
# =============================================================================

def get_cuda_ipc_handle(tensor: torch.Tensor) -> Tuple:
    """Return a CUDA IPC handle tuple for the given tensor."""
    storage = tensor.untyped_storage()
    return storage._share_cuda_()


def _dtype_from_str(dtype_str: str) -> torch.dtype:
    """``'torch.float32'`` / ``'float32'`` → :class:`torch.dtype`."""
    dt = getattr(torch, dtype_str.removeprefix("torch."), None)
    if not isinstance(dt, torch.dtype):
        raise ValueError(f"unknown dtype string {dtype_str!r}")
    return dt


def open_ipc_storage(handle: Tuple, device: torch.device):
    """Open a CUDA IPC handle into its untyped shared storage — ONCE per
    owner storage. Some torch/CUDA builds (isaac-sim's 2.5.1+cu118) return a
    *distinct* mapping per open, so tensors that shared one storage on the
    owner must reuse one opened storage here (see :func:`attach_cuda_tensors`)."""
    dev = torch.device(device)
    with torch.cuda.device(dev):  # _new_shared_cuda ignores the device arg
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            storage_cls = type(torch.empty(0, dtype=torch.uint8, device=dev).untyped_storage())
        return storage_cls._new_shared_cuda(*handle)


def view_into_storage(storage, shape, dtype, device, *,
                      storage_offset: int = 0, stride=None) -> torch.Tensor:
    """View at (offset, stride) into an opened IPC storage. ``storage_offset``
    is in elements of ``dtype`` (matches the owner's ``tensor.storage_offset()``)."""
    dev = torch.device(device)
    with torch.cuda.device(dev):
        t = torch.empty(0, dtype=dtype, device=dev)
        if stride is None:
            t.set_(storage, storage_offset, shape)
        else:
            t.set_(storage, storage_offset, shape, stride)
    return t


def tensor_from_ipc_handle(
    handle: Tuple,
    shape: Tuple[int, ...],
    dtype: torch.dtype,
    device: torch.device,
    *,
    storage_offset: int = 0,
    stride: Optional[Tuple[int, ...]] = None,
) -> torch.Tensor:
    """Reconstruct ONE tensor from its own handle (fresh storage). For
    tensors that share a storage, use :func:`publish_cuda_tensors` /
    :func:`attach_cuda_tensors` so the storage is opened once."""
    return view_into_storage(open_ipc_storage(handle, device), shape, dtype,
                             device, storage_offset=storage_offset, stride=stride)


def publish_cuda_tensors(named_tensors: Mapping[str, torch.Tensor]) -> dict:
    """Storage-deduped IPC payload: share each distinct storage once (keyed by
    owner ``data_ptr``), record each tensor as a view spec. Tensors sharing a
    storage on the owner (LSTM flat weights, aliased buffers) reattach as views
    of ONE opened storage. ``sid`` is an opaque owner-side join key only.
    Each payload transfers one reference per storage and must be consumed once.
    Use :class:`CUDATensorServer` when several clients attach over time.
    """
    storages: dict = {}
    tensors: dict = {}
    try:
        for name, t in named_tensors.items():
            if not t.is_cuda:
                raise RuntimeError(f"tensor {name!r} is not on a CUDA device")
            sid = t.untyped_storage().data_ptr()
            if sid not in storages:
                storages[sid] = t.untyped_storage()._share_cuda_()
            tensors[name] = {
                'sid': sid, 'shape': tuple(t.shape), 'dtype': str(t.dtype),
                'storage_offset': t.storage_offset(), 'stride': tuple(t.stride()),
            }
    except Exception:
        for handle in storages.values():
            release_ipc_handle(handle)
        raise
    return {'storages': storages, 'tensors': tensors}


def attach_cuda_tensors(payload: dict, device: torch.device) -> "dict[str, torch.Tensor]":
    """Consume one export: open each storage once and rebuild its tensor views."""
    opened = {}
    try:
        for sid, handle in payload['storages'].items():
            opened[sid] = open_ipc_storage(handle, device)
    except Exception:
        # Opened storages own their reference and release it on destruction.
        # Only tickets that never reached an importer still belong to us.
        for sid, handle in payload['storages'].items():
            if sid not in opened:
                release_ipc_handle(handle)
        raise
    return {
        name: view_into_storage(
            opened[m['sid']], tuple(m['shape']), _dtype_from_str(m['dtype']),
            device, storage_offset=m['storage_offset'],
            stride=tuple(m['stride']) if m['stride'] is not None else None)
        for name, m in payload['tensors'].items()
    }


class CUDATensorServer:
    """Export one fresh CUDA reference per storage for each attaching client.

    A ``_share_cuda_`` reference is consumed once by the importing process.
    Persisting that reference in a reusable file undercounts multiple clients.
    This owner-side endpoint performs exports only at attachment; tensor reads
    and writes continue directly through CUDA IPC. Close clients before owners.
    """

    def __init__(self, tensors: Mapping[str, torch.Tensor]) -> None:
        self._tensors = dict(tensors)
        self._listener = Listener(family="AF_UNIX")
        self.address: str = self._listener.address
        self._stopped = Event()
        self._thread = Thread(target=self._serve, name="cuda-ipc-exports", daemon=True)
        self._thread.start()

    def _serve(self) -> None:
        while not self._stopped.is_set():
            with self._listener.accept() as connection:
                if self._stopped.is_set():
                    break
                try:
                    if not connection.poll(5.0):
                        raise TimeoutError("CUDA IPC client did not send its tensor selection")
                    names = connection.recv()
                    tensors = self._tensors  # One immutable export snapshot.
                    if names is not None:
                        if not isinstance(names, list) or not all(isinstance(name, str) for name in names):
                            raise ValueError("CUDA IPC selection must be a list of tensor names")
                        missing = set(names) - tensors.keys()
                        if missing:
                            raise ValueError(f"CUDA IPC tensors missing: {sorted(missing)}")
                        tensors = {name: tensors[name] for name in names}
                    payload = publish_cuda_tensors(tensors)
                except Exception as error:
                    payload = {"error": str(error)}
                try:
                    connection.send(payload)
                except (BrokenPipeError, ConnectionResetError, EOFError):
                    # No complete payload reached this client, so ownership
                    # of its exported references never left the producer.
                    if "storages" in payload:
                        for handle in payload["storages"].values():
                            release_ipc_handle(handle)

    def add_tensors(self, tensors: Mapping[str, torch.Tensor]) -> None:
        """Publish initialized additions without replacing any existing export."""
        if self._stopped.is_set():
            raise RuntimeError("CUDA IPC service is closed")
        overlap = self._tensors.keys() & tensors.keys()
        if overlap:
            raise ValueError(f"Cannot replace live CUDA IPC tensors: {sorted(overlap)}")
        # The service keeps the previous dictionary snapshot for an in-flight
        # export. Only the owning training thread publishes a new snapshot.
        self._tensors = {**self._tensors, **tensors}

    def close(self) -> None:
        """Stop attachment service before releasing the owner's tensors."""
        if self._stopped.is_set():
            return
        self._stopped.set()
        # Wake accept() without polling while the owner is training.
        with Client(self.address):
            pass
        self._thread.join()
        self._listener.close()
        self._tensors.clear()


def request_cuda_tensors(address: str, device: torch.device, *,
                         timeout: float = 30.0, names: set[str] | None = None) -> dict[str, torch.Tensor]:
    """Attach using references exported exclusively for this client.

    A dead owner refuses the connection; a wedged one accepts and never
    answers, so the wait for its export is bounded.
    """
    with Client(address) as connection:
        connection.send(None if names is None else sorted(names))
        if not connection.poll(timeout):
            raise TimeoutError(f"CUDA IPC owner at {address} accepted the connection but sent no "
                               f"export within {timeout:.0f}s")
        payload = connection.recv()
    if "error" in payload:
        raise RuntimeError(f"CUDA IPC export failed: {payload['error']}")
    return attach_cuda_tensors(payload, device)


def share_tensor_inplace(tensor: torch.Tensor | None) -> torch.Tensor | None:
    """Call share_memory_ on the tensor if it exists, returning the tensor."""
    if tensor is None:
        return None
    tensor.share_memory_()
    return tensor


def share_tensors_iter(tensors: Iterable[torch.Tensor | None]) -> None:
    """Share all tensors in the iterable (ignores None entries)."""
    for tensor in tensors:
        if tensor is not None:
            tensor.share_memory_()


def share_tensor_dict(tensors: Mapping[str, torch.Tensor]) -> None:
    """Share all tensors in a mapping."""
    for tensor in tensors.values():
        tensor.share_memory_()


def release_ipc_handle(handle: Tuple) -> None:
    """
    Release a CUDA IPC handle created via storage._share_cuda_().

    Note:
        PyTorch exposes no public API to decrement cross-process IPC refcounts.
        Uses private torch.UntypedStorage._release_ipc_counter_cuda; on a
        _share_cuda_() 8-tuple, [4]=ref_counter_handle, [5]=ref_counter_offset.
    """
    try:
        torch.UntypedStorage._release_ipc_counter_cuda(handle[4], handle[5])
    except Exception as e:
        print(f"[IPC] Warning: Failed to release IPC handle: {e!r} ({type(e).__name__})")
