"""
GPU buffer tensor management and CUDA IPC operations.

Handles:
- GPU tensor creation and layout ([T, N, *shape] 3D structure)
- CUDA IPC handle generation and serialization
- Cross-process tensor attachment via CUDA IPC
- Extra tensor registration for algorithm-specific data
"""

import pickle
from dataclasses import dataclass, field
from pathlib import Path

import torch

from dex_scale.utils.ipc import (
    CUDATensorServer,
    request_cuda_tensors,
)


@dataclass
class StorageTensorSpec:
    """Physical tensor layout used by storage and CUDA IPC.

    Assembly translates dex-rl's algorithm TensorSpecs into these declarations
    and adds host reporting aggregates. Algorithms use dex_rl.core.types.TensorSpec.

    Tensor types:
    1. Per-environment per-timestep: [T, N, *shape] - different value per env per step
    2. Scalar aggregate per-timestep: [T, *shape] - single value per step (accumulated across workers)
    3. Per-batch: [N, *shape] - written once per batch

    Examples:
        Per-environment: observations, actions, per-env infos
        Scalar aggregate: mean reward components (accumulated from all workers)
        Per-batch: RNN states, aggregated statistics

    Args:
        name: Unique name for this tensor
        shape: Tensor shape (excluding T, N dimensions for per-env, or T for scalar)
               e.g., () for scalar, (D,) for D-dimensional vectors
        dtype: Data type ('float32', 'float16', 'int32', 'bool', etc.)
        per_timestep: If True, tensor includes T dimension; if False, batch-level only
        is_scalar_aggregate: If True, shape is [T, *shape] (no N dimension)
                           If False, shape is [T, N, *shape] (includes N dimension)
                           Only applies when per_timestep=True
    """
    name: str
    shape: tuple[int, ...] = field(default_factory=tuple)  # () for scalar
    dtype: str = 'float32'
    per_timestep: bool = True
    is_scalar_aggregate: bool = False  # True = [T, *shape], False = [T, N, *shape]


class TensorStore:
    """
    Manages GPU tensors and CUDA IPC for cross-process sharing.

    3D tensor structure: [TIMESTEPS, NUM_SLOTS, *SHAPE]
    - Timesteps: Sequence length / horizon length
    - Num slots: Maximum parallel workers/environments
    - Shape: Tensor-specific dimensions
    """

    def __init__(
        self,
        buffer_name: str,
        timesteps: int,
        num_slots: int,
        device: str = 'cuda:0',
        create: bool = True,
        trailing_steps: dict[str, int] | None = None,
    ):
        """
        Initialize the tensor store.

        Args:
            buffer_name: Unique buffer name for IPC handles
            timesteps: Number of timesteps (T dimension)
            num_slots: Number of parallel slots (N dimension)
            device: GPU device
            create: If True, create tensors. If False, attach to existing.
        """
        self.buffer_name = buffer_name
        self.timesteps = timesteps
        self.num_slots = num_slots
        self.device = torch.device(device)
        self.create = create
        self.trailing_steps = trailing_steps or {}

        # Storage for tensors
        self.core_tensors: dict[str, torch.Tensor] = {}
        self.extra_tensors: dict[str, torch.Tensor] = {}

        # Cached tensor names for fast iteration
        self._extra_tensor_names: list[str] = []

        self._ipc_server: CUDATensorServer | None = None
        # An attacher has no tensors until attach_via_ipc(); a multi-shard writer keeps
        # per-shard stores instead, so its own store must not answer as if empty.
        self._attached = create

        # Dtype mapping
        self.dtype_map = {
            'float32': torch.float32,
            'float64': torch.float64,
            'float16': torch.float16,
            'int32': torch.int32,
            'int64': torch.int64,
            'bool': torch.bool,
        }

    def create_tensor(
        self,
        name: str,
        shape: tuple[int, ...],
        dtype: str = 'float32',
        per_timestep: bool = True,
        is_scalar_aggregate: bool = False
    ) -> torch.Tensor:
        """
        Create a tensor with specified shape and dtype.

        Args:
            name: Tensor name
            shape: Shape (excluding T, N dimensions)
            dtype: Data type string
            per_timestep: If True, includes T dimension; if False, batch-level only
            is_scalar_aggregate: If True, creates [T, *shape] (no N). If False, [T, N, *shape]

        Returns:
            Initialized torch tensor on GPU
        """
        torch_dtype = self._dtype(dtype)

        if per_timestep:
            if is_scalar_aggregate:
                # Scalar aggregate: [T, *shape] - no environment dimension
                full_shape = (self.timesteps, *shape)
            else:
                # Per-environment per-timestep: [T, N, *shape]
                full_shape = (self.timesteps + self.trailing_steps.get(name, 0), self.num_slots, *shape)
        else:
            # Per-batch tensor: [N, *shape]
            full_shape = (self.num_slots, *shape)

        tensor = torch.zeros(full_shape, dtype=torch_dtype, device=self.device)
        return tensor

    def create_core_tensors(
        self,
        obs_shape: tuple[int, ...],
        action_shape: tuple[int, ...],
        obs_dtype: str = 'float32',
        action_dtype: str = 'float32'
    ):
        """
        Create core tensors (observations, actions, rewards, dones).

        Args:
            obs_shape: Observation shape (for largest key if dict obs)
            action_shape: Action shape
            obs_dtype: Observation dtype
            action_dtype: Action dtype
        """
        T = self.timesteps
        N = self.num_slots

        obs_dtype_torch = self._dtype(obs_dtype)
        action_dtype_torch = self._dtype(action_dtype)

        # Core trajectory tensors [T, N, *shape]
        self.core_tensors['observations'] = torch.zeros(
            (T + self.trailing_steps.get('observations', 0), N, *obs_shape), dtype=obs_dtype_torch, device=self.device
        )
        self.core_tensors['actions'] = torch.zeros(
            (T + self.trailing_steps.get('actions', 0), N, *action_shape), dtype=action_dtype_torch, device=self.device
        )
        self.core_tensors['rewards'] = torch.zeros(
            (T + self.trailing_steps.get('rewards', 0), N), dtype=torch.float32, device=self.device
        )
        self.core_tensors['dones'] = torch.zeros(
            (T + self.trailing_steps.get('dones', 0), N), dtype=torch.bool, device=self.device
        )

        # Bootstrap tensors [N, *shape] - for value bootstrapping
        self.core_tensors['last_obs'] = torch.zeros(
            (N, *obs_shape), dtype=obs_dtype_torch, device=self.device
        )
        self.core_tensors['last_dones'] = torch.zeros(
            (N,), dtype=torch.bool, device=self.device
        )

    def create_extra_tensors(self, specs: list[StorageTensorSpec]):
        """
        Create extra tensors from specifications.

        Args:
            specs: List of StorageTensorSpec defining extra tensors
        """
        for spec in specs:
            tensor = self.create_tensor(
                name=spec.name,
                shape=spec.shape,
                dtype=spec.dtype,
                per_timestep=spec.per_timestep,
                is_scalar_aggregate=spec.is_scalar_aggregate
            )
            self.extra_tensors[spec.name] = tensor

        # Cache tensor names for fast iteration
        self._extra_tensor_names = list(self.extra_tensors.keys())

    def enable_cuda_ipc(self) -> dict:
        """Publish discovery metadata; each client requests fresh IPC references."""
        if not self.create:
            raise RuntimeError("Only creator process can enable CUDA IPC")
        if self._ipc_server is not None:
            raise RuntimeError("CUDA IPC is already enabled")
        # Allocation/initialization precedes exports from the service thread.
        torch.cuda.current_stream(self.device).synchronize()
        self._ipc_server = CUDATensorServer(self.get_all_tensors())
        discovery = {
            "ipc_address": self._ipc_server.address,
            "owner_device": str(self.device),
            "core_names": list(self.core_tensors),
        }
        handles_path = Path(f"/tmp/{self.buffer_name}_cuda_handles.pkl")
        with handles_path.open("wb") as stream:
            pickle.dump(discovery, stream)
        return discovery

    def _dtype(self, name: str) -> torch.dtype:
        try:
            return self.dtype_map[name]
        except KeyError:
            raise ValueError(f"unsupported storage dtype {name!r}; expected one of {sorted(self.dtype_map)}") from None

    def prepare_info_tensors(self, specs: dict) -> dict[str, torch.Tensor]:
        """Allocate only missing scalar reports, before the cohort's commit vote."""
        if not self.create:
            raise RuntimeError("Only a storage owner can expand scalar reports")
        tensors = {}
        for key, spec in specs.items():
            name = f"info_{key}"
            if name in self.extra_tensors:
                continue
            if not spec.get("is_scalar_aggregate"):
                continue  # Per-environment payloads can be absent on another node.
            if tuple(spec["shape"]) != ():
                raise ValueError(f"Info expansion requires scalar fields: {key}")
            tensors[name] = torch.zeros(self.timesteps, dtype=self._dtype(spec["dtype"]), device=self.device)
        if tensors and self.device.type == "cuda":
            torch.cuda.current_stream(self.device).synchronize()
        return tensors

    def publish_info_tensors(self, tensors: dict[str, torch.Tensor]) -> None:
        """Commit prepared scalar additions; old views and replay allocations survive."""
        if not tensors:
            return
        if not self.create or self._ipc_server is None:
            raise RuntimeError("Info expansion requires a live owner export")
        for name, tensor in tensors.items():
            if not name.startswith("info_") or tensor.shape != (self.timesteps,) or name in self.extra_tensors:
                raise ValueError(f"Invalid scalar Info addition: {name}")
        self._ipc_server.add_tensors(tensors)
        self.extra_tensors.update(tensors)
        self._extra_tensor_names = list(self.extra_tensors)

    def attach_info_tensors(self, names: set[str]) -> dict[str, torch.Tensor]:
        """Map acknowledged additions without replacing existing imported views."""
        missing = names - self.extra_tensors.keys()
        if not missing:
            return {name: self.extra_tensors[name] for name in names}
        if self.create or any(not name.startswith("info_") for name in missing):
            raise ValueError("Only imported scalar Info fields can be attached here")
        with Path(f"/tmp/{self.buffer_name}_cuda_handles.pkl").open("rb") as stream:
            handles = pickle.load(stream)
        imported = request_cuda_tensors(handles["ipc_address"], self.device, names=missing)
        for name in missing:
            if name not in imported or imported[name].shape != (self.timesteps,):
                raise ValueError(f"Acknowledged scalar Info field is unavailable: {name}")
        self.extra_tensors.update({name: imported[name] for name in missing})
        self._extra_tensor_names = list(self.extra_tensors)
        return {name: self.extra_tensors[name] for name in names}

    def attach_via_ipc(self):
        """
        Attach to existing tensors via CUDA IPC.

        Raises:
            RuntimeError: If IPC handles not found or attachment fails
        """
        if self.create:
            raise RuntimeError("Creator process should not attach via IPC")

        handles_path = Path(f"/tmp/{self.buffer_name}_cuda_handles.pkl")

        try:
            with open(handles_path, 'rb') as f:
                handles = pickle.load(f)
        except FileNotFoundError:
            raise RuntimeError(
                f"CUDA IPC handles not found at {handles_path}\n"
                f"Make sure the creator process has created the buffer first."
            ) from None

        # CUDA IPC handles are tied to the device they were created on; the
        # tensor lives in the owner's memory even for P2P-capable pairs. So
        # honor the device declared by the owner's discovery file.
        self.device = torch.device(handles['owner_device'])

        try:
            # dtype/shape/offset/stride round-trip through the payload, so no
            # per-name inference is needed.
            tensors = request_cuda_tensors(handles['ipc_address'], self.device)
            core_names = set(handles['core_names'])
            self.core_tensors = {}
            self.extra_tensors = {}
            for name, tensor in tensors.items():
                if name in core_names:
                    self.core_tensors[name] = tensor
                else:
                    self.extra_tensors[name] = tensor

            # Cache extra tensor names
            self._extra_tensor_names = list(self.extra_tensors.keys())
            self._attached = True

        except Exception as e:
            raise RuntimeError(
                f"Failed to attach GPU tensors via CUDA IPC: {e}\n"
                f"The creator process may have terminated prematurely."
            ) from e

    def _require_attached(self) -> None:
        if not self._attached:
            raise RuntimeError(
                f"TensorStore {self.buffer_name!r} is not attached: a writer spanning several "
                "shards holds per-shard tensors in SharedGPUStorage.shard_tensors; query "
                "SharedGPUStorage.extra_tensor_names() / per-shard accessors instead")

    def get_core_tensor(self, name: str) -> torch.Tensor:
        """Get a core tensor by name."""
        self._require_attached()
        return self.core_tensors[name]

    def get_extra_tensor(self, name: str) -> torch.Tensor:
        """Get an extra tensor by name."""
        self._require_attached()
        return self.extra_tensors[name]

    def get_extra_tensor_names(self) -> list[str]:
        """Get list of extra tensor names (cached for performance)."""
        self._require_attached()
        return self._extra_tensor_names

    def get_all_tensors(self) -> dict[str, torch.Tensor]:
        """
        Get all tensors (core + extra) as a single dictionary.

        Returns:
            Dictionary mapping tensor names to tensors.
            Includes all core tensors (observations, actions, rewards, dones,
            last_obs, last_dones) and all extra tensors.
        """
        self._require_attached()
        all_tensors = {}

        # Add all core tensors
        all_tensors.update(self.core_tensors)

        # Add all extra tensors
        all_tensors.update(self.extra_tensors)

        return all_tensors

    def attach_local(self, owner: "TensorStore") -> None:
        """Borrow tensors within the owner's process without exporting CUDA IPC tickets."""
        if self.create or self._attached:
            raise RuntimeError("Tensor store is already bound")
        self.core_tensors = dict(owner.core_tensors)
        self.extra_tensors = dict(owner.extra_tensors)
        self._extra_tensor_names = list(owner.extra_tensors)
        self.device = owner.device
        self._attached = True

    def close(self):
        """
        Close and clean up tensors.

        Owners stop exports and drop their tensors. Each imported storage owns
        its own reference; PyTorch retains allocations until clients release it.
        """
        import gc

        if self.create:
            if self._ipc_server is not None:
                self._ipc_server.close()
                self._ipc_server = None
            self.core_tensors.clear()
            self.extra_tensors.clear()

            torch.cuda.ipc_collect()
            torch.cuda.synchronize()
            gc.collect()
        else:
            # Attacher: Delete tensors to release IPC handles
            for tensor in list(self.core_tensors.values()) + list(self.extra_tensors.values()):
                del tensor

            self.core_tensors.clear()
            self.extra_tensors.clear()

            # Force CUDA to release IPC handles. ipc_collect() is needed on the
            # attacher side too — empty_cache alone reclaims allocator cache but
            # leaves peer-mapped pages from the (now-closed) owner reachable.
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
                try:
                    torch.cuda.ipc_collect()
                except Exception:
                    pass
                gc.collect()
