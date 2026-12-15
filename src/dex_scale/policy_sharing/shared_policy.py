"""
GPU-to-GPU Policy Sharing via CUDA IPC.

This module enables direct GPU-to-GPU weight synchronization between
learner and rollout processes, bypassing CPU memory for faster updates.

Architecture:
    Learner (cuda:1) → CUDA IPC → Rollout Process (cuda:0)
    Version tracking: Shared memory (no file I/O!)

Benefits vs CPU-based sharing:
    - 2-4x faster weight updates (~1-2ms vs ~4-5ms)
    - No CPU bottleneck
    - Direct PCIe/NVLink transfer
    - Zero-overhead version tracking via shared memory
    - No file locking or I/O on policy synchronization
"""

import torch
import torch.distributed as dist

from dex_scale.utils import live_owners
import logging
import fcntl
import pickle
import random
import warnings
import weakref
from pathlib import Path
from typing import Dict, List, Literal, Optional, Tuple
import time
from multiprocessing import shared_memory
import numpy as np
import mmap
import os
import struct

from dex_scale.utils.debug import is_debug_enabled
from dex_scale.utils.ipc import CUDATensorServer, request_cuda_tensors


def _persistent_named_buffers(module: torch.nn.Module):
    """Like ``named_buffers()`` but filtered to ``state_dict()`` keys —
    excludes ``persistent=False`` buffers. Used by the IPC publisher so
    the attacher's ``load_state_dict(strict=True)`` matches exactly.

    ``remove_duplicate=False`` mirrors the parameter-side fix: BlockGraph
    + ``Critic`` attach the obs_normalizer twice — once via
    ``add_module("_obs_norm_module", norm)`` (canonical) and once via the
    plain attribute ``self.obs_normalizer = norm`` (alias). PyTorch's
    default dedup-by-tensor-identity would publish only one path; the
    attacher's strict load then fails with::

        Missing key(s): obs_normalizer.{mean,var,count}

    Aliased buffers share storage — same IPC handle is reused under both
    keys, so the cost is two extra dict entries per aliased buffer.
    """
    non_persistent = set()
    for prefix, sub in module.named_modules(remove_duplicate=False):
        for n in sub._non_persistent_buffers_set:
            non_persistent.add(f"{prefix}.{n}" if prefix else n)
    for name, buf in torch.nn.Module.named_buffers(module, remove_duplicate=False):
        if name not in non_persistent:
            yield name, buf


# Per-module logger; named after the manager class so users can route
# its output via ``logging.getLogger("dex_scale.policy_sharing.shared_policy")``
# without touching the rest of the package's log surface. Defaults to
# stderr via the root handler when no application config takes over.
_log = logging.getLogger(__name__)


class AliasDriftWarning(UserWarning):
    """Raised via ``warnings.warn`` when the IPC alias between owner
    and attacher silently breaks at runtime (e.g. cuDNN reflatten).

    Distinct UserWarning subclass so callers can filter / promote:
        warnings.filterwarnings("error",
                                category=AliasDriftWarning)
    to turn alias drift into a hard test failure during CI.
    """


class SharedPolicy:
    """
    Manages GPU-to-GPU policy weight sharing via CUDA IPC.

    The learner exposes model parameters on its GPU via CUDA IPC.
    Rollout processes attach to those parameters and copy directly to their GPU.

    This is significantly faster than CPU-based sharing:
        CPU path:  GPU1 → CPU → GPU0  (~4-5ms)
        GPU path:  GPU1 → GPU0         (~1-2ms)

    OPTIMIZATIONS:
    - Version counter stored in shared memory (no file I/O!)
    - Single-writer version updates
    - ~1000x faster than file-based version tracking
    - Connection-count locking only at attachment and detachment

    Usage:
        # Learner (cuda:1)
        manager = SharedPolicy(
            policy_name='ant_policy',
            networks={'model': learner_model, 'central_value_net': cv_net},
            device='cuda:1',
            is_owner=True,
        )

        # After training (instant, no I/O!)
        manager.publish()  # Updates version in shared memory

        # Rollout Process (cuda:0)
        manager = SharedPolicy(
            policy_name='ant_policy',
            networks={'model': rollout_model},
            device='cuda:0',
            is_owner=False,
        )

        # Check for updates (reads from shared memory)
        if manager.update_policy_if_needed():
            print("Loaded new policy via GPU-to-GPU transfer!")
    """

    def __init__(
        self,
        policy_name: str,
        networks: Dict[str, torch.nn.Module],
        device: torch.device,
        *,
        is_owner: bool = True,
        max_params: int = 1000,  # Max number of parameter tensors
        metadata_timeout: float = 60.0,  # Timeout for waiting for metadata file (seconds)
        local_rank: int = 0,
        creates_shared: bool | None = None,
        local_world_size: int = 1,
        force_sync_strategy: Optional[Literal["alias", "copy"]] = None,
        alignment_check_every: int = 30,
        alignment_check_rng_seed: int = 0,
        inference_policy: Literal["shared", "frozen"] = "shared",
        frozen_publish: Literal["best_effort", "blocking"] = "best_effort",
        frozen_reader_drain_s: float = 5.0,
    ):
        """
        Initialize GPU policy sharing manager.

        Args:
            policy_name: Unique name for this policy
            networks: Dict mapping network names to PyTorch modules to share.
                      Owner (learner) publishes all entries; attacher (rollout)
                      supplies only the networks it wants to receive.
            device: Device where the networks live
            is_owner: True for learner (exposes params), False for rollout process (attaches)
            max_params: Maximum number of parameter tensors to share
            metadata_timeout: Timeout in seconds for waiting for metadata file (rollout processes only)
            local_rank: This rank's local index (0-based). Default 0 for single-rank back-compat.
            local_world_size: Total number of local ranks. Default 1 for single-rank back-compat.
            force_sync_strategy: Override auto-detect. ``None`` (default) =
                pick ``"alias"`` for colocated rollouts and ``"copy"`` for
                cross-GPU. ``"copy"`` forces COPY regardless of colocation —
                use when a module is known to have internal storage caches
                that re-allocate (cuDNN reflatten of LSTMs, custom
                ``_apply``-style hooks) and you want belt-and-suspenders
                correctness. ``"alias"`` forces ALIAS even cross-device,
                which only makes sense for tests / pathological setups —
                will fail at attach if devices differ.
            alignment_check_every: When debug is enabled (via
                ``DEX_SCALE_DEBUG`` / ``--debug``), how often (in
                ``load_policy`` calls) to run the sampled alignment
                check. ``30`` by default — drift detected within ~30
                horizons. Set ``0`` to disable even under debug.
                **Production runs (debug OFF) skip this code path
                entirely** regardless of the value here.
            alignment_check_rng_seed: Seed for the sampling RNG.
                Reproducible across runs makes regression debugging
                easier — fix the seed, the same tensors get sampled at
                the same iters.
        """
        self.policy_name = policy_name
        self.networks: Dict[str, torch.nn.Module] = networks
        self.device = torch.device(device)
        self.is_owner = is_owner
        self.max_params = max_params
        self.metadata_timeout = metadata_timeout
        self.local_rank = local_rank
        # Which owner creates the shared version counter and topology: rank 0 of
        # a fixed cohort, or the explicit creator of an elastic allocation
        # (whose rank is its shard index and may not be 0).
        self._owns_shared = creates_shared if creates_shared is not None else local_rank == 0
        self.attached_rank: int | None = None
        self.local_world_size = local_world_size
        self.force_sync_strategy = force_sync_strategy
        # Frozen: rollouts read a published snapshot, not live storage (forces COPY).
        # _frozen is None in "shared" mode → every frozen branch below no-ops.
        self.inference_policy = inference_policy
        self.frozen_publish = frozen_publish
        self.frozen_publish_skips = 0   # publish calls that published nothing
        self._frozen = None
        self._closed = False
        if is_owner:
            # Before any segment is touched (the frozen buffer below unlinks and
            # recreates its state and lock under this name).
            live_owners.refuse_if_live(f"{policy_name}/rank{local_rank}")
        if inference_policy == "frozen":
            from dex_scale.policy_sharing.frozen_policy import FrozenPolicyBuffer
            self.force_sync_strategy = "copy"
            if is_owner:
                # Each rank publishes separate storage. Its state and lock must
                # have the same owner; clients resolve that rank from topology.
                self._frozen = FrozenPolicyBuffer(
                    f"{policy_name}_rank{local_rank}", is_owner=True, frozen_device=device,
                    publish=frozen_publish, reader_drain_s=frozen_reader_drain_s,
                )
        # Sampled alignment check is DEBUG-only (zero prod cost).
        self._alignment_check_enabled = is_debug_enabled()
        self.alignment_check_every = alignment_check_every
        self._alignment_rng = random.Random(alignment_check_rng_seed)
        self._iters_since_alignment_check = 0
        # Pre-cached at end of _attach_to_shared_params for the sampled
        # alignment check.  Each entry is
        #   (net_name, tensor_name, current_tensor, expected_data_ptr)
        # so the per-iter sample is one ``random.choice`` + one
        # ``data_ptr()`` read + one int compare — no ``named_parameters``
        # walk, no ``dict()`` build on the hot path.  Empty on owner
        # side or when sample checks are disabled.
        self._sampleable_tensors: List[Tuple[str, str, torch.Tensor, int]] = []

        # Per-rank metadata file: each learner rank writes its own.
        # Naming is rank-suffixed uniformly (including single-rank) for consistency.
        self.metadata_path = Path(f"/tmp/{policy_name}_rank{local_rank}_gpu_policy_meta.pkl")
        # Topology file (rank 0 only): maps {rank: device_str} for all local ranks.
        self.topology_path = Path(f"/tmp/{policy_name}_topology.pkl")

        # Shared memory for version counter (fast, no file I/O)
        self.version_shm_name = f"{policy_name}_policy_version"

        # Initialize role-specific attributes to None (explicit state tracking)
        # Owner attributes (learner)
        self.shared_param_buffers = None
        self.shared_buffer_buffers = None
        self.version_shm = None
        self.version_counter = None
        self._version_fd: int | None = None
        self._connection_counted = False
        # For each named tensor we publish, remember the storage pointer
        # at publish time. ``recheck_alignment`` on the owner compares
        # against the current pointer — if a tensor's storage was
        # re-allocated post-publish (cuDNN reflatten on owner side,
        # late ``set_obs_normalizer`` / ``add_module`` mutation, etc.),
        # the rollout's IPC alias is reading stale storage even though
        # both sides "look healthy" in isolation.
        self._published_data_ptrs: Dict[str, Dict[str, int]] = {}
        self._tensor_servers: dict[str, CUDATensorServer] = {}

        # Attacher attributes (rollout)
        self.shared_metadata = None
        self.version_mmap = None
        self.sync_strategy: Literal["alias", "copy"] | None = None
        # Per-network shared state dicts (populated by _attach_to_shared_params)
        self._shared_states: Dict[str, Dict[str, torch.Tensor]] = {}
        self._local_states: Dict[str, Dict[str, torch.Tensor]] = {}

        # Setup
        if is_owner:
            self._create_ipc_handles()
            # Version SHM is a SINGLE POSIX object shared across all DDP ranks
            # (POSIX SHM names live in a process-global namespace). Only rank 0
            # creates it; other learner ranks attach so they can read the
            # counter, but never bump it (publish is rank-0-gated). Without
            # this gate, ranks 1+ race against rank 0's create call and crash
            # with FileExistsError.
            if self._owns_shared:
                self._create_version_shm()
            else:
                self._attach_version_shm()
        else:
            try:
                self._attach_to_shared_params()
                self._attach_version_shm()
            except BaseException:
                # A strict state-dict load can fail after assigning some aliases.
                # The loaded rollout module must not keep that partial attachment.
                self._close_client()
                raise

        # Track current version (for rollout processes to detect updates)
        self.current_version = self._get_version()
        if is_owner:
            live_owners.register(f"{policy_name}/rank{local_rank}", "SharedPolicy")

        if not is_owner:
            print(f"[SharedPolicy] Attached to '{policy_name}' on {device}")
            print(f"  Current version: {self.current_version}")

    # =============================================================================
    # Helper Methods for Tensor Management
    # =============================================================================

    def _copy_tensors_to_shared(
        self,
        source_dict: Dict[str, torch.Tensor],
        shared_dict: Dict[str, torch.Tensor]
    ) -> None:
        """
        Copy tensors from source to shared buffers on default stream.

        Args:
            source_dict: Source tensors (e.g., model parameters)
            shared_dict: Shared buffer tensors (IPC handles)
        """
        for name, tensor in source_dict.items():
            if name in shared_dict:
                # Copy .data (no autograd) into shared buffer
                shared_dict[name].copy_(tensor.detach())

    def _copy_tensors_from_shared(
        self,
        local_dict: Dict[str, torch.Tensor],
        shared_dict: Dict[str, torch.Tensor],
        tensor_type: str = "tensor"
    ) -> None:
        """
        Copy tensors from shared buffers to local tensors on default stream.

        Args:
            local_dict: Local tensors (e.g., model parameters)
            shared_dict: Shared buffer tensors (IPC handles)
            tensor_type: Description for logging
        """
        for name, local_tensor in local_dict.items():
            if name not in shared_dict:
                print(f"[SharedPolicy] Warning: {tensor_type.capitalize()} {name} not in shared {tensor_type}s")
                continue
            shared_tensor = shared_dict[name]
            local_tensor.data.copy_(shared_tensor)

    def _free_shared_tensor_dict(
        self,
        tensor_dict: Dict[str, torch.Tensor],
        dict_name: str
    ) -> None:
        """
        Free GPU memory for a dictionary of shared tensors.

        Args:
            tensor_dict: Dictionary of tensors to free
            dict_name: Name for logging
        """
        print(f"[SharedPolicy] Freeing {len(tensor_dict)} {dict_name}...")
        for name, tensor in tensor_dict.items():
            try:
                if tensor.is_cuda:
                    tensor.untyped_storage().resize_(0)
            except Exception as e:
                print(f"[SharedPolicy] Warning: Failed to resize {name}: {e}")
            del tensor
        tensor_dict.clear()
        print(f"[SharedPolicy] {dict_name.capitalize()} freed")

    def _attach_tensors_for_network(
        self,
        net_payload: dict[str, str],
        learner_device: torch.device,
    ) -> Dict[str, torch.Tensor]:
        """Request one network's fresh export, preserving shared-storage views."""
        return request_cuda_tensors(net_payload["address"], learner_device)

    # =============================================================================
    # RNN-alias safety: keep cuDNN from silently breaking the IPC alias
    # =============================================================================
    #
    # ``nn.LSTM`` / ``nn.GRU`` / ``nn.RNN`` (all ``nn.RNNBase``) maintain an
    # internal ``_flat_weights`` cache so cuDNN can use its fast path. The
    # cache is reset whenever the LSTM's underlying ``Parameter`` objects
    # are replaced — exactly what ``load_state_dict(strict=True,
    # assign=True)`` does on the attacher side.  On the next forward,
    # ``_update_flat_weights`` notices the change, calls
    # ``flatten_parameters``, and (because the IPC-attached tensors don't
    # already alias into a single contiguous buffer) allocates fresh
    # storage and copies into it.
    #
    # That fresh storage is independent of the IPC handles. The attacher's
    # subsequent forwards use the new local copy; the owner's optimizer
    # mutates the IPC-shared storage; the two diverge silently.  Training
    # symptoms: ``ratio ≈ 1`` in PPO (rollout's log_prob_old matches the
    # learner's log_prob_new because the rollout's policy never moved),
    # policy gradient ≈ 0, reward plateaus.  Bug discovered while
    # debugging the 2026-05-21 dextrah LSTM regression.
    #
    # Two-part recipe:
    #   * Owner: call ``flatten_parameters()`` ONCE before publishing IPC
    #     handles. The owner's storage is then stable across all
    #     subsequent forwards + optimizer steps. Pre-flattening also
    #     covers RNNs nested in currently-frozen submodules (e.g. a
    #     ``TrainableModule(cnn, finetune_after=N)`` with an LSTM inside
    #     it): we walk ``module.modules()`` eagerly, regardless of
    #     ``requires_grad``.
    #   * Attacher: after ``load_state_dict(...assign=True)``, manually
    #     re-prime ``_flat_weights`` and ``_flat_weight_refs`` to point
    #     at the freshly assigned (IPC-aliased) Parameters. This makes
    #     ``_weights_have_changed()`` return False on the next forward,
    #     so cuDNN doesn't try to recompact and break the alias.

    @staticmethod
    def _force_flatten_owner_rnns(networks: Dict[str, torch.nn.Module]) -> int:
        """Pre-compact every RNN submodule's weights into a single
        contiguous buffer, THEN neuter ``flatten_parameters`` so
        nothing can move the storage out from under the IPC handles.

        Critical: ``torch.nn.LSTM.flatten_parameters`` is **NOT**
        idempotent.  Every call invokes
        ``torch._cudnn_rnn_flatten_weight`` which reallocates storage.
        Callers that explicitly reflatten on every forward would move the
        owner's storage every iter, leaving the IPC handles
        snapshotted at publish time pointing to stale memory.

        The published IPC handle is correct IFF the owner's storage
        stays at the location it was at publish.  By replacing
        ``flatten_parameters`` with a no-op after the initial
        compaction, we guarantee that invariant.  cuDNN keeps using
        its fast path because the layout was already set up by the
        initial call; subsequent re-flattens are pure churn and
        actively harmful for IPC.

        Walks ``module.modules()`` for each registered network, so it
        finds RNNs nested arbitrarily deep — including in submodules
        that are currently frozen (``requires_grad=False``) but will
        be unfrozen later by a DAgger-style phase schedule.

        Returns the count of modules touched (informational logging).
        """
        n_flattened = 0
        for module in networks.values():
            for sub in module.modules():
                if isinstance(sub, torch.nn.RNNBase):
                    sub.flatten_parameters()
                    # Storage is now flat. Lock it down — subsequent
                    # callers cannot move it.
                    sub.flatten_parameters = lambda *a, **kw: None
                    n_flattened += 1
        return n_flattened

    @staticmethod
    def _reprime_attacher_rnns(module: torch.nn.Module) -> int:
        """Reset every RNN submodule's cuDNN bookkeeping to match the
        just-assigned Parameter objects, AND neuter
        ``flatten_parameters`` so upstream callers can't reallocate
        storage out from under us.

        After ``module.load_state_dict(..., strict=True, assign=True)``,
        every ``nn.RNNBase`` inside ``module`` has had its weight
        Parameters replaced.  Two cuDNN paths can then break the
        IPC alias:

          (a) ``_update_flat_weights`` on first forward: notices the
              swap via ``_weights_have_changed`` and calls
              ``flatten_parameters``, which reallocates storage.
          (b) An explicit ``flatten_parameters()`` call from a module
              containing a ``torch.nn.RNNBase``. This bypasses the weak-ref check
              entirely and just runs ``_cudnn_rnn_flatten_weight``,
              which reallocates whenever the weights have unique
              ``data_ptr``\\s.  Our slice-offset fix gives the weights
              unique offsets into one storage → check passes →
              reallocate fires → alias dies.

        Fix for both paths:

          (a) Refresh ``_flat_weight_refs`` so ``_weights_have_changed``
              returns False — prevents the implicit forward-time
              reflatten.
          (b) Replace the bound ``flatten_parameters`` method on the
              instance with a no-op — prevents the explicit
              caller-driven reflatten. Owner has already flattened
              before publishing IPC, so any further flatten on the
              attacher is pure alias-breaking churn.

        Returns the count of modules touched.
        """
        n_reprimed = 0
        for sub in module.modules():
            if isinstance(sub, torch.nn.RNNBase):
                sub._flat_weights = [
                    getattr(sub, n) for n in sub._flat_weights_names
                ]
                sub._flat_weight_refs = [
                    weakref.ref(w) for w in sub._flat_weights
                ]
                # Instance-level shadow of the class method — only
                # affects this specific RNN module (other LSTMs in the
                # process still use the stock implementation).
                sub.flatten_parameters = lambda *a, **kw: None
                n_reprimed += 1
        return n_reprimed

    # =============================================================================
    # Integrity checks: catch silent alias drift
    # =============================================================================

    def _verify_ipc_alignment(self, *, raise_on_drift: bool = True) -> List[str]:
        """Walk every network's parameters + buffers and verify each tensor's
        underlying storage still matches what was published over IPC.

        On OWNER: compares ``current data_ptr`` vs
        ``self._published_data_ptrs[net][name]`` recorded at publish
        time.  If different, the owner re-allocated the storage backing
        a parameter post-publish — the rollout's IPC alias is still
        pointing at the old (now stale) storage.

        On ATTACHER: compares ``current data_ptr`` vs the IPC tensor in
        ``self._shared_states[net][name]``.  If different, cuDNN (or
        similar) re-flattened a module's weights on the rollout side
        and the alias is broken.

        Two failure modes both sides catch:

        1. **Soft drift** — same name, different storage.  Usually
           cuDNN reflatten; recovery is to switch to COPY mode.
        2. **Hard mismatch** — a name added or removed post-publish
           (DAgger ``perform_surgery`` after attach, ad-hoc
           ``set_obs_normalizer``, ...).  Auto-recovery isn't possible
           without re-publishing IPC; raise loudly.

        Returns a list of drifted tensor names (for callers that want to
        log without raising — e.g. ``recheck_alignment`` after rewrap).
        """
        drifted: List[str] = []
        for net_name, module in self.networks.items():
            current = {
                **{n: p.data for n, p in module.named_parameters(remove_duplicate=False)},
                **{n: b.data for n, b in _persistent_named_buffers(module)},
            }

            if self.is_owner:
                published_ptrs = self._published_data_ptrs.get(net_name, {})
                module_only = set(current) - set(published_ptrs)
                handle_only = set(published_ptrs) - set(current)
                if module_only or handle_only:
                    msg = (
                        f"[SharedPolicy] '{net_name}' (owner) IPC "
                        f"schema drifted: module-only={sorted(module_only)}, "
                        f"published-only={sorted(handle_only)}. A "
                        f"Parameter was added or removed after IPC "
                        f"publish. No auto-recovery possible — "
                        f"re-publish IPC."
                    )
                    if raise_on_drift:
                        raise RuntimeError(msg)
                    drifted.extend(f"{net_name}.{n}" for n in module_only | handle_only)
                    continue
                if self._frozen is not None:
                    # Frozen mode exports the snapshot, not the live parameters: the
                    # rollouts alias the snapshot, so that is the storage that must not
                    # move. The owner's live parameter storage is independent.
                    current = self._frozen.frozen[net_name]
                for name, t in current.items():
                    if t.untyped_storage().data_ptr() != published_ptrs[name]:
                        drifted.append(f"{net_name}.{name}")
                continue

            # Attacher path.
            shared_state = self._shared_states.get(net_name, {})
            module_only = set(current) - set(shared_state)
            handle_only = set(shared_state) - set(current)
            if module_only or handle_only:
                msg = (
                    f"[SharedPolicy] '{net_name}' IPC schema drifted: "
                    f"module-only={sorted(module_only)}, "
                    f"handle-only={sorted(handle_only)}. A Parameter was "
                    f"added or removed after IPC publish (e.g. a late "
                    f"set_obs_normalizer / add_module call). No "
                    f"auto-recovery possible — re-publish IPC."
                )
                if raise_on_drift:
                    raise RuntimeError(msg)
                drifted.extend(f"{net_name}.{n}" for n in module_only | handle_only)
                continue
            for name, t in current.items():
                ipc_t = shared_state[name]
                if t.untyped_storage().data_ptr() != ipc_t.untyped_storage().data_ptr():
                    drifted.append(f"{net_name}.{name}")

        if drifted and raise_on_drift:
            raise RuntimeError(
                f"[SharedPolicy] '{self.policy_name}' "
                f"({'owner' if self.is_owner else 'attacher'}): storage "
                f"drift on {len(drifted)} tensor(s) — cuDNN reflatten or "
                f"similar internal recompaction has broken the IPC "
                f"alias. First few: {drifted[:5]}. To recover, set "
                f"force_sync_strategy='copy' on the SharedPolicy."
            )
        return drifted

    def _build_sampleable_tensors(self) -> None:
        """Pre-cache (net_name, tensor_name, tensor_ref, expected_ipc_data_ptr)
        tuples for the sampled alignment check.  Called once at end of
        attach so ``_maybe_sample_alignment`` is O(1) per call (no
        ``named_parameters`` walk, no ``dict()`` build on the hot path).

        ``tensor_ref`` is the LIVE attacher-side tensor — at sample
        time we read its current ``data_ptr()`` and compare to the
        cached ``expected_ipc_data_ptr``.  If they differ, the alias
        was silently broken (cuDNN reflatten, etc).
        """
        self._sampleable_tensors = []
        for net_name, module in self.networks.items():
            shared_state = self._shared_states.get(net_name, {})
            for name, p in module.named_parameters(remove_duplicate=False):
                ipc_t = shared_state.get(name)
                if ipc_t is not None:
                    self._sampleable_tensors.append(
                        (net_name, name, p.data, ipc_t.untyped_storage().data_ptr())
                    )
            for name, b in _persistent_named_buffers(module):
                ipc_t = shared_state.get(name)
                if ipc_t is not None:
                    self._sampleable_tensors.append(
                        (net_name, name, b.data, ipc_t.untyped_storage().data_ptr())
                    )

    def _maybe_sample_alignment(self) -> None:
        """Sampled alignment check, called every ``load_policy`` in
        alias mode. **Gated by ``DEX_SCALE_DEBUG``** — entirely
        skipped in production (one bool branch and return).

        When enabled: picks one random pre-cached tuple every
        ``alignment_check_every`` calls.  Cost: one int increment,
        one compare, one ``random.choice``, one ``data_ptr()``
        syscall, one int compare.  Sub-microsecond per call.

        If drift is detected, emits ``AliasDriftWarning``, atomically
        flips ``sync_strategy`` to ``"copy"``, and refreshes all
        networks from shared so the next inference sees fresh weights.
        """
        # Production fast path: bool branch + return.
        if not self._alignment_check_enabled:
            return
        if (
            self.sync_strategy != "alias"
            or self.alignment_check_every <= 0
            or not self._sampleable_tensors
        ):
            return
        self._iters_since_alignment_check += 1
        if self._iters_since_alignment_check < self.alignment_check_every:
            return
        self._iters_since_alignment_check = 0

        net_name, tname, tensor_ref, expected_ptr = self._alignment_rng.choice(
            self._sampleable_tensors
        )
        if tensor_ref.untyped_storage().data_ptr() != expected_ptr:
            msg = (
                f"ALIAS DRIFT on '{net_name}.{tname}' "
                f"(policy='{self.policy_name}'). Falling back to COPY "
                f"mode. Likely cause: cuDNN re-flattened an RNN's "
                f"weights, breaking the IPC alias. Training continues "
                f"with a one-time refresh + per-iter cross-storage "
                f"copy. Call recheck_alignment() to confirm scope."
            )
            warnings.warn(msg, AliasDriftWarning, stacklevel=2)
            _log.warning("[SharedPolicy] %s", msg)
            self.sync_strategy = "copy"
            # Refresh all networks now so the next inference is correct.
            for nn_name, mod in self.networks.items():
                shared_state = self._shared_states.get(nn_name, {})
                param_dict = {n: p for n, p in mod.named_parameters(remove_duplicate=False)}
                buffer_dict = {n: b for n, b in _persistent_named_buffers(mod)}
                self._copy_tensors_from_shared(
                    param_dict, shared_state, f"{nn_name} parameter"
                )
                self._copy_tensors_from_shared(
                    buffer_dict, shared_state, f"{nn_name} buffer"
                )

    def recheck_alignment(self) -> List[str]:
        """Public API: run the full integrity check now and return any
        drifted tensor names. Does NOT raise — caller decides.

        Intended for the algorithm's ``_maybe_rewrap_distributed`` hook:
        when DAgger crosses a ``finetune_after`` threshold and rebuilds
        the DDP wrapper, call this to verify the unfreeze didn't
        introduce new drift (e.g. an LSTM that had been frozen and
        unforwarded suddenly gets its first cuDNN compaction).

        Owner: drift means a learner-side parameter's storage was re-
        allocated post-publish, so rollouts on IPC are reading stale
        memory.  Logs a loud warning — there's no auto-recovery
        without re-publishing IPC handles (which would require the
        rollouts to re-attach).

        Attacher (alias mode): drift triggers an atomic fallback to
        COPY mode + immediate refresh — same path as the sampled check.
        """
        drifted = self._verify_ipc_alignment(raise_on_drift=False)
        if not drifted:
            return drifted

        if self.is_owner:
            msg = (
                f"OWNER-side drift on {len(drifted)} tensor(s) for "
                f"'{self.policy_name}'. Rollouts attached via IPC are "
                f"reading from the OLD storage and will silently use "
                f"stale weights. Re-publish IPC to recover. First few: "
                f"{drifted[:5]}"
            )
            warnings.warn(msg, AliasDriftWarning, stacklevel=2)
            _log.warning("[SharedPolicy] %s", msg)
            return drifted

        if self.sync_strategy == "alias":
            msg = (
                f"recheck_alignment found drift on {len(drifted)} "
                f"tensor(s); switching '{self.policy_name}' to COPY "
                f"mode. Drifted: {drifted[:5]}"
            )
            warnings.warn(msg, AliasDriftWarning, stacklevel=2)
            _log.warning("[SharedPolicy] %s", msg)
            self.sync_strategy = "copy"
            # Refresh now.
            for net_name, mod in self.networks.items():
                shared_state = self._shared_states.get(net_name, {})
                param_dict = {n: p for n, p in mod.named_parameters(remove_duplicate=False)}
                buffer_dict = {n: b for n, b in _persistent_named_buffers(mod)}
                self._copy_tensors_from_shared(
                    param_dict, shared_state, f"{net_name} parameter"
                )
                self._copy_tensors_from_shared(
                    buffer_dict, shared_state, f"{net_name} buffer"
                )
        return drifted

    # =============================================================================
    # IPC Handle Creation and Attachment
    # =============================================================================

    def _create_ipc_handles(self):
        """
        Serve CUDA IPC attachments for all registered networks (owner only).

        Shared mode exports training storage directly; frozen mode exports the
        snapshot. Each client receives its own reference to that storage when
        it attaches. Alias-mode rollouts see live parameter values; copy-mode
        rollouts pull on each version bump.

        CRITICAL: Share BOTH parameters (weights) AND buffers (RunningMeanStd
        stats). The buffers carry running normalization statistics and are
        essential for correct learning.
        """
        # Pre-flatten every RNN submodule BEFORE publishing IPC handles.
        # Otherwise cuDNN compacts the LSTM weights on the rollout's first
        # forward (after load_state_dict replaces the Parameter objects),
        # allocates fresh storage, and silently breaks the alias. See the
        # comment block above `_force_flatten_owner_rnns` for the full
        # explanation. Cheap one-time cost; sub-millisecond per LSTM.
        n_flat = self._force_flatten_owner_rnns(self.networks)
        if n_flat:
            _log.info(
                "[SharedPolicy] Pre-flattened %d RNN module(s) "
                "before IPC publish (alias-safety against cuDNN reflatten)",
                n_flat,
            )

        # One attachment endpoint per network (params+buffers together —
        # disjoint names, so dedup spans both). ``remove_duplicate=False``
        # publishes every BlockGraph alias path so the attacher's strict
        # load_state_dict finds all keys; aliased names share a storage and
        # collapse to one share.
        networks_meta: dict[str, dict[str, str]] = {}
        published_states: dict[str, dict[str, torch.Tensor]] = {}
        total_params = total_buffers = 0
        # Frozen mode: publish the snapshot buffer (storage-aware clone preserves
        # aliasing → same IPC dedup as live), not live training storage.
        if self._frozen is not None:
            self._frozen.allocate({
                net: {
                    **{n: p.data for n, p in m.named_parameters(remove_duplicate=False)},
                    **{n: b.data for n, b in _persistent_named_buffers(m)},
                }
                for net, m in self.networks.items()
            })
        for net_name, module in self.networks.items():
            param_dict  = {n: p.data for n, p in module.named_parameters(remove_duplicate=False)}
            buffer_dict = {n: b.data for n, b in _persistent_named_buffers(module)}
            publish_src = (self._frozen.frozen[net_name] if self._frozen is not None
                           else {**param_dict, **buffer_dict})
            published_states[net_name] = publish_src
            # Snapshot storage pointers for later integrity checks: if the
            # owner re-allocates a tensor's storage post-publish (cuDNN
            # reflatten, late set_obs_normalizer, ...), recheck_alignment()
            # compares against this snapshot to surface the stale alias.
            self._published_data_ptrs[net_name] = {
                n: t.untyped_storage().data_ptr()
                for n, t in publish_src.items()
            }
            total_params += len(param_dict)
            total_buffers += len(buffer_dict)
            print(f"[SharedPolicy] Sharing '{net_name}': "
                  f"{len(param_dict)} parameters + {len(buffer_dict)} buffers "
                  f"({len(set(self._published_data_ptrs[net_name].values()))} distinct storages)")

        # No separate shared buffers — IPC points straight at training storage.
        self.shared_param_buffers  = None
        self.shared_buffer_buffers = None

        # Complete initialization once before the service can export from its
        # own thread. Later attachments add no synchronization to training.
        torch.cuda.synchronize(self.device)
        for net_name, state in published_states.items():
            server = CUDATensorServer(state)
            self._tensor_servers[net_name] = server
            networks_meta[net_name] = {"address": server.address}

        # Save metadata
        metadata = {
            'networks': networks_meta,
            'device': str(self.device),
            'timestamp': time.time(),
            'inference_policy': self.inference_policy,  # attacher adopts the owner's mode
        }

        with open(self.metadata_path, 'wb') as f:
            pickle.dump(metadata, f)

        # Topology file: collected via all_gather_object so rank 0 can write a
        # complete {rank: device_str} map for rollouts to discover colocated ranks.
        if self.local_world_size > 1 and dist.is_initialized():
            # The default process group spans the WORLD (e.g. 8 ranks in 2-node
            # × 4-learner DDP), not just this node's 4 learners. Size the
            # output list to ``world_size`` so all_gather_object's internal
            # size check passes, tag each entry with its global rank so
            # cross-node entries don't collide on identical local_rank keys
            # (every node has a local rank 0, 1, ...), and filter on the
            # owner side to keep only entries from THIS node before writing
            # the per-node topology file.
            world_size = dist.get_world_size()
            global_rank = dist.get_rank()
            my_node_id = global_rank // self.local_world_size
            my_entry = (global_rank, self.local_rank, str(self.device))
            gathered = [None] * world_size
            dist.all_gather_object(gathered, my_entry)
            if self.local_rank == 0:
                topology = {}
                for entry in gathered:
                    if entry is None:
                        continue
                    g_rank, l_rank, dev = entry
                    if g_rank // self.local_world_size == my_node_id:
                        topology[l_rank] = dev
                with open(self.topology_path, 'wb') as f:
                    pickle.dump(topology, f)
        else:
            # Single-rank (or dist not initialized): rank 0 writes trivial
            # topology IF none already exists.  Tests that simulate a
            # multi-rank setup without torch.distributed pre-write a richer
            # topology; we must not clobber it.
            if self._owns_shared and not self.topology_path.exists():
                topology = {self.local_rank: str(self.device)}
                with open(self.topology_path, 'wb') as f:
                    pickle.dump(topology, f)

        print("[SharedPolicy] Published CUDA IPC attachment endpoints:")
        print(f"  Networks: {list(networks_meta.keys())}")
        print(f"  Total: {total_params} parameters + {total_buffers} buffers")
        print(f"  Device: {self.device}")
        print(f"  Metadata: {self.metadata_path}")
        if self._owns_shared:
            print(f"  Topology: {self.topology_path}")
        self._fingerprint("post-ipc-publish")

    @staticmethod
    def update_topology(path: Path, entries: dict[int, str], *, remove: tuple[int, ...] = ()) -> None:
        """Merge ``{rank: device}`` entries into the topology file atomically (caller serializes owners)."""
        topology: dict[int, str] = {}
        if path.exists():
            with open(path, 'rb') as f:
                topology = pickle.load(f)
        topology = {r: d for r, d in topology.items() if r not in remove}
        topology.update(entries)
        tmp = path.with_suffix(path.suffix + ".tmp")
        with open(tmp, 'wb') as f:
            pickle.dump(topology, f)
        os.replace(tmp, path)

    def _create_version_shm(self):
        """Create shared memory for version counter + connection tracking (owner only)."""
        # Clean up existing if any
        try:
            shm = shared_memory.SharedMemory(name=self.version_shm_name)
            shm.close()
            shm.unlink()
        except FileNotFoundError:
            pass

        # Create shared memory for version (int64) + connection_count (int64)
        self.version_shm = shared_memory.SharedMemory(
            name=self.version_shm_name,
            create=True,
            size=16  # 2 x int64
        )

        # Initialize: [version, connection_count]
        self.version_counter = np.ndarray((2,), dtype=np.int64, buffer=self.version_shm.buf)
        self.version_counter[0] = 0  # version
        self.version_counter[1] = 0  # connection_count

        print(f"[SharedPolicy] Created version shared memory with connection tracking")
        print(f"  SHM name: {self.version_shm_name}")

    def _attach_version_shm(self):
        """Attach to version SHM created by rank 0.

        Rollouts (``is_owner=False``) bump ``connection_count`` so rank 0 can
        wait for them on shutdown. Non-rank-0 LEARNER owners (DDP peers of
        rank 0) attach for read access only — they never bump the counter,
        otherwise rank 0's cleanup wait would block forever waiting for
        phantom 'connections' that are actually its own DDP siblings.
        """
        # Wait for shared memory to exist (rank 0 creates, others attach)
        shm_path = f"/dev/shm/{self.version_shm_name}"
        max_wait = 30
        waited = 0

        while not Path(shm_path).exists() and waited < max_wait:
            time.sleep(0.1)
            waited += 0.1

        if not Path(shm_path).exists():
            raise TimeoutError(f"Version shared memory not found: {self.version_shm_name}")

        # Use direct mmap for reliability (same as GPU buffer approach)
        fd = os.open(shm_path, os.O_RDWR)
        try:
            self.version_mmap = mmap.mmap(fd, 16)  # 2 x int64
        except BaseException:
            os.close(fd)
            raise
        self._version_fd = fd

        # Create numpy array view: [version, connection_count]
        self.version_counter = np.ndarray((2,), dtype=np.int64, buffer=self.version_mmap)

        # Only rollout attachers bump connection_count.  DDP peer owners
        # read-only attach.
        if not self.is_owner:
            count = self._change_connection_count(1)
            self._connection_counted = True
            print(f"[SharedPolicy] Attached, connection count: {count}")

        print(f"[SharedPolicy] Attached to version shared memory")

    def _change_connection_count(self, delta: int) -> int:
        """Serialize client acknowledgements on this allocation's SHM inode.

        The retained descriptor stays tied to the mapped allocation even if its
        name is later reused. This lock is never taken for policy publication,
        inference or ordinary version reads, and process exit releases it.
        """
        if self._version_fd is None:
            raise RuntimeError("policy connection counter is not attached")
        fcntl.flock(self._version_fd, fcntl.LOCK_EX)
        try:
            count = int(self.version_counter[1]) + delta
            if count < 0:
                raise RuntimeError("policy connection count would become negative")
            self.version_counter[1] = count
            return count
        finally:
            fcntl.flock(self._version_fd, fcntl.LOCK_UN)

    def _attach_to_shared_params(self):
        """
        Attach to learner's shared networks via CUDA IPC (rollout process only).

        Topology-driven sync strategy:
          colocated (rollout device == owner's device): ALIAS the IPC tensors.
            Rollout's params ARE the learner's training storage. Zero sync work.
          uncolocated: build a local mirror on rollout's device; copy from the
            shared handle at each version bump (via maybe_sync()).

        Multi-rank: reads the topology file written by rank 0 to find which rank
        lives on the same device as this rollout, then attaches to that rank's IPC.
        Falls back to the lowest live rank if no colocated rank is found.

        For each network in self.networks:
          - If the learner published it: load weights into the rollout-side module.
          - If the learner published a name the rollout didn't register: skip with
            a debug print.
          - If the rollout registered a name the learner didn't publish: raise.
        """
        # Wait for topology file to exist (written by rank 0 after all ranks publish).
        max_wait = self.metadata_timeout
        wait_time = 0
        while not self.topology_path.exists():
            if wait_time >= max_wait:
                raise TimeoutError(
                    f"Timeout waiting for GPU policy topology file: {self.policy_name} "
                    f"(waited {max_wait}s, topology file: {self.topology_path})"
                )
            time.sleep(0.5)
            wait_time += 0.5

        with open(self.topology_path, 'rb') as f:
            topology = pickle.load(f)

        # Choose a live owner, preferring a colocated device. Rank zero may have retired.
        if not topology:
            raise RuntimeError("No live policy owner remains in the allocation")
        rollout_device_str = str(torch.device(self.device))
        target_rank = None
        for rank, dev_str in topology.items():
            if str(torch.device(dev_str)) == rollout_device_str:
                target_rank = rank
                break
        if target_rank is None:
            target_rank = min(topology)
        self.attached_rank = target_rank

        # Compute and wait for that rank's per-rank metadata file.
        target_metadata_path = Path(f"/tmp/{self.policy_name}_rank{target_rank}_gpu_policy_meta.pkl")
        wait_time = 0
        while not target_metadata_path.exists():
            if wait_time >= max_wait:
                raise TimeoutError(
                    f"Timeout waiting for GPU policy metadata (rank {target_rank}): "
                    f"{self.policy_name} (waited {max_wait}s, file: {target_metadata_path})"
                )
            time.sleep(0.5)
            wait_time += 0.5

        # Load metadata
        with open(target_metadata_path, 'rb') as f:
            self.shared_metadata = pickle.load(f)

        owner_device   = torch.device(self.shared_metadata['device'])
        rollout_device = torch.device(self.device)
        published_networks = self.shared_metadata['networks']

        # Attacher adopts frozen mode from the owner's metadata (single source of
        # truth). Must precede the sync-strategy decision — it forces COPY.
        if self.shared_metadata.get('inference_policy') == 'frozen' and self._frozen is None:
            from dex_scale.policy_sharing.frozen_policy import FrozenPolicyBuffer
            self.inference_policy = 'frozen'
            self.force_sync_strategy = 'copy'
            self._frozen = FrozenPolicyBuffer(
                f"{self.policy_name}_rank{target_rank}", is_owner=False, frozen_device=rollout_device,
                publish=self.frozen_publish,
            )

        # Determine sync strategy.  Default is colocation-driven; an explicit
        # ``force_sync_strategy`` overrides — set ``"copy"`` to opt out of
        # alias for networks suspected of having internal storage caches
        # we don't know how to keep aligned (escape hatch for
        # belt-and-suspenders correctness).
        is_colocated = (owner_device == rollout_device)
        if self.force_sync_strategy is not None:
            if self.force_sync_strategy == "alias" and not is_colocated:
                raise ValueError(
                    f"force_sync_strategy='alias' requires colocated devices; "
                    f"owner={owner_device}, rollout={rollout_device}"
                )
            self.sync_strategy = self.force_sync_strategy
            strategy_desc = (
                f"{self.sync_strategy.upper()} (forced via "
                f"force_sync_strategy)"
            )
        elif is_colocated:
            self.sync_strategy = "alias"
            strategy_desc = (
                f"ALIAS — NO COPY (rollout shares learner's weights in-place "
                f"on {owner_device}; per-iter sync is a no-op)"
            )
        else:
            self.sync_strategy = "copy"
            strategy_desc = (
                f"COPY (cross-GPU: {owner_device} → {rollout_device}; "
                f"each version bump triggers a cuda-to-cuda copy)"
            )

        # Warn about published networks that the rollout didn't ask for.
        for pub_name in published_networks:
            if pub_name not in self.networks:
                print(
                    f"[SharedPolicy] '{self.policy_name}' publishes '{pub_name}' "
                    f"but rollout did not request it; skipping."
                )

        # Attach each network the rollout requested.
        total_tensors = 0
        for net_name, module in self.networks.items():
            if net_name not in published_networks:
                raise ValueError(
                    f"[SharedPolicy] Rollout requested network '{net_name}' for policy "
                    f"'{self.policy_name}', but the learner did not publish it. "
                    f"Published networks: {sorted(published_networks.keys())}"
                )

            net_payload = published_networks[net_name]
            shared_state = self._attach_tensors_for_network(net_payload, owner_device)
            total_tensors += len(shared_state)

            if self.sync_strategy == "alias":
                module.requires_grad_(False)
                module.load_state_dict(shared_state, strict=True, assign=True)
                # Re-prime cuDNN's RNN bookkeeping immediately so the next
                # forward DOESN'T re-flatten (which would silently allocate
                # fresh storage and break the alias). Must run BEFORE any
                # inference path touches the LSTM/GRU/RNN.
                n_reprimed = self._reprime_attacher_rnns(module)
                if n_reprimed:
                    _log.info(
                        "[SharedPolicy] Re-primed %d RNN module(s) "
                        "in '%s' (alias-safety)",
                        n_reprimed, net_name,
                    )
                # In alias mode we keep a reference to prevent GC of the IPC tensors.
                self._shared_states[net_name] = shared_state
                self._local_states[net_name]  = {}
            else:
                local_state = {
                    name: torch.empty_like(t, device=rollout_device).copy_(t)
                    for name, t in shared_state.items()
                }
                module.requires_grad_(False)
                module.load_state_dict(local_state, strict=True, assign=True)
                self._shared_states[net_name] = shared_state   # source: owner's device
                self._local_states[net_name]  = local_state    # destination: rollout's device

        print(
            f"[SharedPolicy] Attached '{self.policy_name}': "
            f"{len(self.networks)} networks, "
            f"{total_tensors} tensors [{strategy_desc}]"
        )
        print(
            f"[SharedPolicy] Rollout on {rollout_device} → "
            f"attached to rank {target_rank} ({owner_device})"
        )

        # Build sample list for per-iter alignment checks (alias mode only).
        if self.sync_strategy == "alias":
            self._build_sampleable_tensors()
            # Full integrity check now — catches any drift introduced during
            # attach (e.g. an RNN we don't know how to re-prime, or a
            # post-publish parameter mutation that snuck in).  Raises loudly
            # rather than silently degrading; users who hit this can set
            # force_sync_strategy="copy" to opt out of alias.
            self._verify_ipc_alignment(raise_on_drift=True)

        self._fingerprint("post-attach")

    def _str_to_dtype(dtype_str: str) -> torch.dtype:
        """Convert a dtype string (e.g. ``"torch.float32"``) to a ``torch.dtype``.

        Resolves via :func:`getattr` on the ``torch`` module so the mapping
        auto-includes every dtype torch ships (``bfloat16``, ``float8_*``,
        ``complex``, ...). Raises on anything that isn't a real
        ``torch.dtype`` attribute — IPC silent-fallback corrupts element-size
        math (storage sized for the real dtype, receiver interprets as
        float32) and the failure surfaces far from the cause.
        """
        name = dtype_str.removeprefix("torch.")
        dt = getattr(torch, name, None)
        if not isinstance(dt, torch.dtype):
            raise ValueError(
                f"Unknown dtype string {dtype_str!r}; not a valid "
                f"torch.dtype attribute. Pass a string of the form "
                f"'torch.<dtype_name>'."
            )
        return dt

    def _fingerprint(self, prefix: str) -> None:
        """Print a per-tensor fingerprint of every owned/aliased network.

        Gated on ``DEX_SCALE_DEBUG=1`` — silent otherwise. Use to verify the
        rollout's priv_critic actually sees the learner's training updates:
        if owner and attacher fingerprints diverge after a ``publish /
        load_policy`` cycle, the IPC alias chain is broken.

        For each network we print the device, a single representative param's
        mean (e.g. value_head.weight.mean), and — if an ``obs_normalizer``
        submodule exists — its first mean / var / count values.  These are
        the quantities that drive the GAE bootstrap, so a stale rollout-side
        critic shows up here immediately.
        """
        if not is_debug_enabled():
            return
        try:
            v = self._get_version() if self.version_counter is not None else -1
            for net_name, module in self.networks.items():
                # First param mean — cheap, deterministic, captures any update.
                p_summary = "(no params)"
                for pname, p in module.named_parameters(remove_duplicate=False):
                    p_summary = f"{pname}.mean={p.detach().mean().item():.6g}"
                    break
                # obs_normalizer state — the rollout's critic uses these stats.
                n_summary = "(no obs_normalizer)"
                norm = getattr(module, "obs_normalizer", None) or \
                       getattr(module, "_obs_norm_module", None)
                if norm is not None and hasattr(norm, "mean"):
                    n_summary = (f"obs_normalizer.mean[0]={norm.mean.flatten()[0].item():.6g} "
                                 f"var[0]={norm.var.flatten()[0].item():.6g} "
                                 f"count={float(norm.count.flatten()[0].item()):.1f}")
                role = "owner" if self.is_owner else "attacher"
                print(f"[DEX_SCALE_DEBUG] {prefix} {role}@{self.device} "
                      f"net={net_name} v={v} {p_summary} | {n_summary}")
        except Exception as e:
            print(f"[DEX_SCALE_DEBUG] {prefix} fingerprint failed: {e!r}")

    def publish(self, *, version: int | None = None):
        """Signal rollouts that a new policy version is available (owner, rank 0 only).

        IPC handles point directly to training storage — no memcpy. Alias-mode
        rollouts (colocated) see updated weights immediately after the next
        version check; copy-mode rollouts (uncolocated) cross-GPU pull on the
        next collection iter.

        Only LOCAL_RANK==0 bumps the global version counter; other learner
        ranks' training storage is byte-identical via DDP allreduce.
        """
        if not self.is_owner:
            raise RuntimeError("Only owner can publish policy")
        if version is not None and (type(version) is not int or version < self.current_version):
            raise ValueError("An explicit policy version must not go backwards")
        next_version = self.current_version + 1 if version is None else version

        local_rank = int(os.environ.get("LOCAL_RANK", 0))

        # Frozen mode: refresh the snapshot under the RW-lock. RANK-LOCAL — every
        # owner rank refreshes its own buffer (rollouts attach per colocated rank),
        # so this runs before the rank-0 gate; only rank 0 bumps the version.
        if self._frozen is not None:
            live_by_net = {
                net: {
                    **{n: p.data for n, p in m.named_parameters(remove_duplicate=False)},
                    **{n: b.data for n, b in _persistent_named_buffers(m)},
                }
                for net, m in self.networks.items()
            }

            def _bump():
                if local_rank == 0:  # only rank 0 owns the global version counter
                    self.current_version = next_version
                    self.version_counter[0] = self.current_version

            if not self._frozen.publish(live_by_net, on_published=_bump):
                self.frozen_publish_skips += 1
            self._fingerprint("post-publish")
            return

        if local_rank != 0:
            return  # non-rank-0 learners: no-op; rank 0 owns the version counter

        # Synchronize device to ensure optimizer.step() writes are flushed to
        # GPU memory and visible to other processes reading via IPC.
        torch.cuda.synchronize(self.device)

        # Atomically increment version in shared memory.
        # No memcpy — IPC handles point directly to training storage.
        self.current_version = next_version
        self.version_counter[0] = self.current_version

        # Verify write (ensure version is visible to other processes)
        assert self.version_counter[0] == self.current_version, \
            f"Version write failed: {self.version_counter[0]} != {self.current_version}"

        self._fingerprint("post-publish")


    @property
    def latest_version(self) -> int:
        """The owner's currently published version without copying any model tensors."""
        return self._get_version()

    def _get_version(self) -> int:
        """Get current policy version from shared memory."""
        if self.version_counter is None:
            return 0

        try:
            if not self.is_owner:
                # Rollout process using mmap - force re-read from shared memory
                self.version_mmap.seek(0)
                version_bytes = self.version_mmap.read(8)
                version = struct.unpack('q', version_bytes)[0]  # 'q' = int64
                self.version_mmap.seek(0)  # Reset position
                return version
            else:
                # Owner using SharedMemory - direct access
                return int(self.version_counter[0])
        except Exception as e:
            print(f"[SharedPolicy] Error reading version: {e}")
            return 0

    def load_policy(self, force: bool = False) -> bool:
        """Load policy from shared GPU memory (rollout process only).

        Behavior depends on sync_strategy set at attach time:
          alias — version number is still tracked so callers know whether a
                  new policy was published; no actual data copy.
          copy  — cross-GPU pull via maybe_sync().

        Args:
            force: If True, load even if version hasn't changed.

        Returns:
            True if policy was loaded / version was bumped.
        """
        if self.is_owner:
            return False  # Owner doesn't need to load

        # Check version
        new_version = self._get_version()
        if not force and new_version <= self.current_version:
            return False  # No update available

        sync_strategy = getattr(self, "sync_strategy", "copy")

        if sync_strategy == "alias":
            # Alias mode: params are live — just advance the version counter.
            # But first: defensive sampled alignment check. If cuDNN (or
            # any other internal storage cache) has silently broken the
            # alias since attach, this detects it, atomically flips
            # sync_strategy to "copy", AND refreshes stale data in-place
            # (one-time on the fallback iter). Either way, by the time
            # this returns we can claim "policy at the requested version".
            self._maybe_sample_alignment()
            self.current_version = new_version
            return True

        # copy mode: cross-GPU pull for every registered network.
        # CRITICAL: Ensure any previous GPU operations complete before overwriting.
        torch.cuda.synchronize(self.device)

        def _pull_all() -> None:
            for net_name, module in self.networks.items():
                shared_state = self._shared_states.get(net_name, {})
                param_dict  = {name: param for name, param in module.named_parameters(remove_duplicate=False)}
                buffer_dict = {name: buf   for name, buf   in _persistent_named_buffers(module)}
                self._copy_tensors_from_shared(param_dict,  shared_state, f"{net_name} parameter")
                self._copy_tensors_from_shared(buffer_dict, shared_state, f"{net_name} buffer")
            # Synchronize so all weights are updated before inference — and,
            # in frozen mode, BEFORE the read-guard releases (the guard's
            # contract: the writer may overwrite once the last reader exits).
            torch.cuda.synchronize(self.device)

        if self._frozen is not None:
            # Frozen snapshot: pull under the RW read-lock. Without it a
            # "blocking" publish sees zero readers and overwrites the
            # snapshot while this cross-GPU copy is in flight — torn,
            # mixed-version weights on the worker.
            with self._frozen.read_guard():
                _pull_all()
        else:
            _pull_all()

        self.current_version = new_version
        self._fingerprint("post-load_policy")
        return True

    def update_policy_if_needed(self) -> bool:
        """
        Check for policy updates and load if available (rollout process only).

        This is a convenience method that calls load_policy(force=False).

        Returns:
            True if policy was updated, False otherwise
        """
        return self.load_policy(force=False)

    def _read_connection_count(self) -> int:
        """Read the shared count through either rank zero's allocation or an mmap."""
        return int(self.version_counter[1])

    def wait_for_all_connections_closed(self, timeout: float = 5.0) -> bool:
        """
        Wait for all rollout processes to close their connections (owner only).

        NOTE: Uses a short timeout (5s) because rollout scripts may be killed
        by the orchestrator before they can properly decrement the counter.
        """
        if not self.is_owner:
            return True

        initial_count = self._read_connection_count()
        print(f"[SharedPolicy] Waiting for {initial_count} connection(s) to close...")

        start_time = time.time()
        while time.time() - start_time < timeout:
            try:
                num_connections = self._read_connection_count()
                if num_connections == 0:
                    # Clients release their IPC mappings before acknowledging
                    # detachment, so no additional grace period is needed.
                    from datetime import datetime
                    timestamp = datetime.now().strftime("%H:%M:%S")
                    print(f"[SharedPolicy] ✓ All rollout connections closed at {timestamp}")
                    return True
            except Exception as e:
                print(f"[SharedPolicy] Error reading connection count: {e}")
                print(f"[SharedPolicy] Proceeding with cleanup despite error")
                return False
            time.sleep(0.1)

        # Timeout - rollout scripts were likely killed before decrementing
        num_connections = self._read_connection_count()
        print(f"[SharedPolicy] ⚠️  Timeout after {timeout}s (still {num_connections} connection(s) active)")
        print(f"[SharedPolicy] Proceeding with cleanup (rollout may have been killed)")
        return False

    def _close_client(self) -> None:
        """Preserve loaded networks locally before acknowledging IPC detachment."""
        from dex_scale.policy_sharing.frozen_policy import clone_network_tensors

        devices = {tensor.device for state in self._shared_states.values()
                   for tensor in state.values() if tensor.device.type == "cuda"}
        if self.device.type == "cuda":
            devices.add(self.device)
        for device in devices:
            torch.cuda.synchronize(device)
        if self.sync_strategy == "alias":
            private = clone_network_tensors(
                {name: module.state_dict() for name, module in self.networks.items()},
                self.device,
            )
            for name, module in self.networks.items():
                module.load_state_dict(private[name], strict=True, assign=True)
                self._reprime_attacher_rnns(module)
            # Copies must finish before the last reference to their source drops.
            for device in devices:
                torch.cuda.synchronize(device)
        self._shared_states.clear()
        self._local_states.clear()
        self._sampleable_tensors.clear()
        self.shared_metadata = None
        if self._frozen is not None:
            self._frozen.close()
            self._frozen = None
        import gc
        gc.collect()
        if devices:
            torch.cuda.ipc_collect()
        # The owner may free its export as soon as it observes this decrement.
        if self._connection_counted:
            self._change_connection_count(-1)
            self._connection_counted = False
        self.version_counter = None
        if self.version_mmap is not None:
            self.version_mmap.close()
            self.version_mmap = None
        if self._version_fd is not None:
            os.close(self._version_fd)
            self._version_fd = None

    def close(self, *, wait_clients: bool = True):
        """Release IPC resources; attached rollout modules retain private weights.

        ``wait_clients=False`` is for an owner leaving a live allocation: the
        connection counter is shared by every owner, so it cannot be drained by one.
        """
        if self._closed:
            return
        if not self.is_owner:
            self._close_client()
            self.networks = {}
            self._closed = True
            return
        # Stop issuing references before draining existing clients and exports.
        for server in self._tensor_servers.values():
            server.close()
        self._tensor_servers.clear()
        # Every storage owner drains writers before reaching policy teardown.
        # Rank zero additionally owns the policy connection counter's mapping.
        if self._owns_shared and wait_clients:
            print("[SharedPolicy] Waiting for rollout connections to close...")
            self.wait_for_all_connections_closed()
        if self.version_shm is not None:
            self.version_shm.close()
        elif self.version_mmap is not None:
            self.version_mmap.close()
        if self._version_fd is not None:
            os.close(self._version_fd)
            self._version_fd = None

        if self.shared_param_buffers is not None:
            self._free_shared_tensor_dict(self.shared_param_buffers, "parameter buffers")
        if self.shared_buffer_buffers is not None:
            self._free_shared_tensor_dict(self.shared_buffer_buffers, "model buffers")
        import gc
        gc.collect()

        # Frozen synchronization state and snapshot tensors belong to this
        # manager. The owner's readers have drained before this point.
        if self._frozen is not None:
            self._frozen.close()
            self._frozen = None

        # Clear network references (both owner and attacher)
        self.networks = {}
        self._closed = True
        live_owners.release(f"{self.policy_name}/rank{self.local_rank}")

    def unlink(self, *, shared: bool = True, last_owner: bool = False):
        """Delete this rank's metadata file and, for the shared-files owner, topology and version SHM.

        ``shared=False`` withdraws one owner's export from a live allocation;
        ``last_owner`` lets a non-creator that is the allocation's last owner
        remove the shared files too.
        """
        if self.is_owner:
            live_owners.release(f"{self.policy_name}/rank{self.local_rank}")
        if not self.is_owner:
            return

        # Each rank unlinks its own per-rank metadata file.
        self.metadata_path.unlink(missing_ok=True)
        if not shared:
            return

        if not (self._owns_shared or last_owner):
            return
        self.topology_path.unlink(missing_ok=True)
        try:
            if self.version_shm is not None:
                self.version_shm.unlink()
            else:
                shared_memory.SharedMemory(name=self.version_shm_name).unlink()
        except FileNotFoundError:
            pass
        except Exception as e:
            print(f"[SharedPolicy] Warning: Could not unlink version SHM: {e}")
