"""Memory accounting and live-tensor diagnostics.

Two groups of helpers:

* **Size formatters / startup accounting** — used by learners and rollouts at startup to
  print a one-line summary of model / optimizer / buffer sizes. Cheap.
* **Live-tensor inventory** — walks ``gc.get_objects()`` to attribute every
  live ``torch.Tensor`` to its owner. Used by the dex_worker after each
  script run for leak diagnosis. Auto-fires only under ``DEX_SCALE_DEBUG=1``.
"""
from __future__ import annotations

import gc
import sys
import types
from collections import defaultdict
from typing import Iterable, Optional

import torch


def model_bytes(model: torch.nn.Module) -> int:
    """Bytes for *model*'s parameters + buffers (no grads, no optimizer)."""
    n = 0
    for p in model.parameters():
        n += p.numel() * p.element_size()
    for b in model.buffers():
        n += b.numel() * b.element_size()
    return n


def optimizer_bytes(optimizer: torch.optim.Optimizer | None) -> int:
    """Bytes held in optimizer state tensors (e.g. Adam moment estimates).

    Returns 0 when *optimizer* is None or its state is empty (lazy optimizers
    haven't taken a step yet — values get allocated on the first ``step()``,
    so call this after the first update for an informative number).
    """
    if optimizer is None:
        return 0
    n = 0
    for state in optimizer.state.values():
        for v in state.values():
            if torch.is_tensor(v):
                n += v.numel() * v.element_size()
    return n


def tensors_bytes(tensors: Iterable[torch.Tensor]) -> int:
    """Bytes for an iterable of tensors."""
    return sum(t.numel() * t.element_size() for t in tensors)


def fmt_mb(b: int) -> str:
    """Format byte count as ``XX.Y MB``."""
    return f"{b / 1024 / 1024:.1f} MB"


def fmt_gb(b: int) -> str:
    """Format byte count as ``X.YY GB``."""
    return f"{b / 1024 / 1024 / 1024:.2f} GB"


def _tensor_storage_key(t: torch.Tensor):
    """Identify the underlying storage so views of the same allocation dedupe."""
    try:
        storage = t.untyped_storage()
        return (storage.data_ptr(), storage.nbytes())
    except Exception:
        return (id(t), -1)


def _tensor_bytes(t: torch.Tensor) -> int:
    """Actual GPU bytes used by ``t``'s storage.

    ``t.numel() * t.element_size()`` returns the tensor's *logical* size, which
    can be wrong after ``untyped_storage().resize_(0)`` — the storage shrinks
    to 0 bytes but the Tensor still reports its original shape. Always read
    the storage directly so leaked-but-released residue counts as 0.
    """
    try:
        return t.untyped_storage().nbytes()
    except Exception:
        return t.numel() * t.element_size()


def _describe_cell_referrer(cell) -> str:
    """Resolve a ``builtins.cell`` to the function whose ``__closure__`` owns it.

    ``gc.get_referrers(cell)`` normally returns the ``__closure__`` tuple; one
    more hop lands on the owning function. Falls back to listing referrer types
    when the cell lives in something less standard (method, list, etc.).
    """
    descs: list[str] = []
    for holder in gc.get_referrers(cell):
        if isinstance(holder, tuple):
            for fn in gc.get_referrers(holder):
                if isinstance(fn, types.FunctionType) and fn.__closure__ is holder:
                    qn = f"{fn.__module__}.{fn.__qualname__}"
                    descs.append(f"fn={qn}")
                    break
            else:
                descs.append(f"<tuple len={len(holder)} (closure?)>")
        elif isinstance(holder, types.FunctionType):
            descs.append(f"fn={holder.__module__}.{holder.__qualname__}")
        else:
            t = type(holder)
            descs.append(f"<{t.__module__}.{t.__name__}>")
        if len(descs) >= 4:
            break
    return f"<cell held by: {' | '.join(descs)}>" if descs else f"<builtins.cell id={id(cell):#x}>"


def _describe_referrer(ref) -> str:
    """One-line description of a referrer object for leak attribution output."""
    if isinstance(ref, dict):
        # Summarize keys — but a Tensor/Parameter key (e.g. Adam.state) prints
        # its full data when str()'d. Skip those and label by class instead.
        keys = []
        for k in list(ref.keys())[:3]:
            if isinstance(k, torch.Tensor):
                t = type(k)
                keys.append(f"<{t.__module__}.{t.__name__} shape={tuple(k.shape)}>")
            else:
                keys.append(repr(k))
        for owner in gc.get_referrers(ref):
            if getattr(owner, "__dict__", None) is ref:
                return f"<dict on {type(owner).__module__}.{type(owner).__name__}> keys≈[{', '.join(keys)}]"
        return f"<dict id={id(ref):#x}> keys≈[{', '.join(keys)}]"
    if isinstance(ref, list):
        return f"<list len={len(ref)} id={id(ref):#x}>"
    if isinstance(ref, tuple):
        return f"<tuple len={len(ref)}>"
    if type(ref).__name__ == "cell" and type(ref).__module__ == "builtins":
        return _describe_cell_referrer(ref)
    t = type(ref)
    return f"<{t.__module__}.{t.__name__} id={id(ref):#x}>"


def print_warp_array_inventory(file=None) -> None:
    """Walk gc for ``warp.types.array`` instances on CUDA and sum sizes.

    Warp arrays back fabrics-sim / dextrah's GPU buffers. They are NOT torch
    tensors and don't show up in ``memory_allocated()`` or the torch tensor
    inventory — but nvidia-smi sees them. Knowing how much warp holds tells
    us whether the residue is fabric / kinematics state vs PhysX / RTX.
    """
    try:
        from warp.types import array as warp_array
    except Exception:
        return
    out = file if file is not None else sys.stdout
    per_device: dict[str, list[int]] = defaultdict(list)
    seen: set = set()
    for obj in gc.get_objects():
        try:
            if not isinstance(obj, warp_array):
                continue
            if id(obj) in seen:
                continue
            seen.add(id(obj))
            device = str(getattr(obj, "device", "?"))
            if "cuda" not in device.lower():
                continue
            nbytes = int(getattr(obj, "capacity", 0) or 0)
            if nbytes == 0:
                # Older warp versions: derive from shape × dtype.
                try:
                    shape = tuple(obj.shape)
                    nbytes = 1
                    for d in shape:
                        nbytes *= int(d)
                    nbytes *= int(obj.dtype._length_ * obj.dtype._type_.size)
                except Exception:
                    continue
            per_device[device].append(nbytes)
        except Exception:
            continue
    print("\n=== Warp array inventory ===", file=out)
    if not per_device:
        print("(no warp arrays found)", file=out)
    else:
        for device in sorted(per_device):
            sizes = per_device[device]
            print(
                f"    {device}  total={fmt_mb(sum(sizes))}  arrays={len(sizes)}",
                file=out,
            )
    print("=" * 60, file=out, flush=True)


def print_cuda_allocator_breakdown(file=None) -> None:
    """Compare ``memory_allocated()`` to the sum of Python-visible storages.

    Helps explain residue that Python's gc can't see: the gap between the
    allocator's number and the sum of live tensor storages comes from tensors
    held by C-extension state (IsaacLab PhysX views, omni Carb buffers, CUDA
    stream scratch, …). When ``c_extension_held`` is nonzero but stable across
    cycles, that's worker-process overhead — not a leak.
    """
    if not torch.cuda.is_available():
        return
    out = file if file is not None else sys.stdout
    per_device_visible: dict = defaultdict(int)
    seen: set = set()
    for obj in gc.get_objects():
        try:
            if not isinstance(obj, torch.Tensor) or obj.device.type != "cuda":
                continue
            key = _tensor_storage_key(obj)
            if key in seen:
                continue
            seen.add(key)
            per_device_visible[str(obj.device)] += _tensor_bytes(obj)
        except Exception:
            continue
    print("\n=== CUDA allocator breakdown ===", file=out)
    for i in range(torch.cuda.device_count()):
        dev = f"cuda:{i}"
        allocated = torch.cuda.memory_allocated(i)
        visible = per_device_visible.get(dev, 0)
        c_held = max(0, allocated - visible)
        print(
            f"    {dev}  allocated={fmt_mb(allocated)}  "
            f"python_visible={fmt_mb(visible)}  "
            f"c_extension_held={fmt_mb(c_held)}",
            file=out,
        )
    print("=" * 60, file=out, flush=True)


def _iter_live_tensors(device: Optional[str], include_cpu: bool):
    """Yield ``(storage_key, tensor)`` for each unique-storage live tensor.

    Dedupes by storage (views of the same allocation count once) and filters
    by device. Any tensor whose properties raise during inspection is skipped
    (handles weakref proxies and dead C++-backed wrappers).
    """
    seen: set = set()
    for obj in gc.get_objects():
        try:
            if not isinstance(obj, torch.Tensor):
                continue
            if device is not None and str(obj.device) != device:
                continue
            if not include_cpu and obj.device.type == "cpu":
                continue
            key = _tensor_storage_key(obj)
            if key in seen:
                continue
            seen.add(key)
            yield key, obj
        except Exception:
            continue


def print_live_tensor_inventory(
    label: str = "",
    top_n: int = 20,
    min_mb: float = 0.5,
    include_cpu: bool = False,
    file=None,
) -> None:
    """Print a per-device summary of live torch tensors, biggest first.

    Args:
        label: Short tag printed in the header (e.g. ``"after-rollout"``).
        top_n: Number of largest tensors to print individually per device.
        min_mb: Tensors smaller than this get aggregated into "other".
        include_cpu: If False (default), only GPU devices are reported.
        file: Output stream; defaults to ``sys.stdout``.
    """
    out = file if file is not None else sys.stdout
    gc.collect()
    per_device: dict[str, list] = defaultdict(list)
    for _key, t in _iter_live_tensors(device=None, include_cpu=include_cpu):
        nbytes = _tensor_bytes(t)
        per_device[str(t.device)].append((nbytes, tuple(t.shape), t.dtype))

    print(f"\n=== Live tensor inventory{(' — ' + label) if label else ''} ===", file=out)
    if not per_device:
        print("(no live tensors found)", file=out)
        print("=" * 60, file=out, flush=True)
        return

    for device in sorted(per_device):
        # Sort by nbytes only — tuples (nbytes, shape, dtype) fall back to
        # comparing torch.dtype on ties, which is unsupported.
        entries = sorted(per_device[device], key=lambda e: e[0], reverse=True)
        total = sum(e[0] for e in entries)
        print(f"\n[{device}]  total = {fmt_mb(total)}  (count={len(entries)})", file=out)
        small_bytes = 0
        small_count = 0
        for i, (nbytes, shape, dtype) in enumerate(entries):
            if i < top_n and nbytes / 1024 / 1024 >= min_mb:
                print(
                    f"    {fmt_mb(nbytes):>10}  shape={shape}  dtype={str(dtype).removeprefix('torch.')}",
                    file=out,
                )
            else:
                small_bytes += nbytes
                small_count += 1
        if small_count:
            print(
                f"    {fmt_mb(small_bytes):>10}  ({small_count} other tensors < {min_mb} MB each)",
                file=out,
            )

    # CUDA allocator stats are authoritative for what's actually reserved
    # (vs what gc can see — IPC mappings have allocator=0).
    if torch.cuda.is_available():
        print("\n[torch.cuda allocator]", file=out)
        for i in range(torch.cuda.device_count()):
            print(
                f"    cuda:{i}  allocated={fmt_mb(torch.cuda.memory_allocated(i))}"
                f"  reserved={fmt_mb(torch.cuda.memory_reserved(i))}",
                file=out,
            )
    print("=" * 60, file=out, flush=True)


def print_tensors_by_owner(
    device: Optional[str] = None,
    min_total_mb: float = 0.0,
    include_cpu: bool = False,
    file=None,
) -> None:
    """Group live tensors by their owning object, print attribute names.

    For each Python object whose ``__dict__`` (or a dict it contains) holds at
    least one tensor on the target device::

        [type: x.y.Class id=0x...]  total=NNN.NN MB  (K tensors)
            attr1            NN.N MB  shape=(...)  dtype=...
            ...

    The most informative residue view because it names BOTH the owning class
    and the attribute. Use when the inventory shows many small tensors and you
    can't tell where they live.
    """
    out = file if file is not None else sys.stdout
    gc.collect()

    # owner_id -> (owner_obj, [(attr_name, tensor), ...])
    by_owner: dict = {}
    orphans: list = []

    # Track our own walker state so it doesn't get falsely attributed (the
    # underlying gc.get_objects() return list and our by_owner / orphans dicts
    # would otherwise show up as a giant `<builtins.list>` owner).
    internal: set = {id(by_owner), id(orphans)}
    all_objs = gc.get_objects()
    internal.add(id(all_objs))
    internal.add(id(internal))

    for obj in all_objs:
        try:
            if not isinstance(obj, torch.Tensor):
                continue
            if device is not None and str(obj.device) != device:
                continue
            if not include_cpu and obj.device.type == "cpu":
                continue
            if not _record_owner(obj, by_owner, internal):
                orphans.append(obj)
        except Exception:
            continue

    print(f"\n=== Tensors by owner (device={device!r}) ===", file=out)
    rows = []
    for _id, (owner, items) in by_owner.items():
        total = sum(_tensor_bytes(t) for _, t in items)
        if total / 1024 / 1024 >= min_total_mb:
            rows.append((total, owner, items))
    rows.sort(key=lambda r: r[0], reverse=True)

    for total, owner, items in rows:
        try:
            ot = type(owner)
            desc = f"{ot.__module__}.{ot.__name__} id={id(owner):#x}"
        except Exception:
            desc = f"<unknown id={id(owner):#x}>"
        print(f"\n[{desc}]  total={fmt_mb(total)}  ({len(items)} tensors)", file=out)
        items.sort(key=lambda kv: _tensor_bytes(kv[1]), reverse=True)
        for attr, t in items:
            try:
                nbytes = _tensor_bytes(t)
                print(
                    f"    {attr:>30s}  {fmt_mb(nbytes):>10}  shape={tuple(t.shape)}"
                    f"  dtype={str(t.dtype).removeprefix('torch.')}",
                    file=out,
                )
            except Exception:
                continue

    if orphans:
        print(f"\n[unattributed tensors]  count={len(orphans)}", file=out)
        orphans.sort(key=lambda t: _tensor_bytes(t), reverse=True)
        for t in orphans[:20]:
            try:
                print(
                    f"    {fmt_mb(_tensor_bytes(t)):>10}  shape={tuple(t.shape)}"
                    f"  dtype={str(t.dtype).removeprefix('torch.')}",
                    file=out,
                )
            except Exception:
                continue

    print("=" * 60, file=out, flush=True)


def _record_owner(obj: torch.Tensor, by_owner: dict, internal: set) -> bool:
    """Attribute *obj* to one owner and append to *by_owner*. Returns True on hit."""
    for ref in gc.get_referrers(obj):
        if id(ref) in internal:
            continue
        try:
            if isinstance(ref, dict):
                # Is this dict the __dict__ of some object?
                for owner in gc.get_referrers(ref):
                    try:
                        if getattr(owner, "__dict__", None) is ref:
                            attr = next((k for k, v in ref.items() if v is obj), "?")
                            by_owner.setdefault(id(owner), (owner, []))[1].append((attr, obj))
                            return True
                    except Exception:
                        continue
                # Plain dict — attribute by key.
                for k, v in ref.items():
                    if v is obj:
                        by_owner.setdefault(id(ref), (ref, []))[1].append((f"[{k!r}]", obj))
                        return True
            elif isinstance(ref, (list, tuple)):
                idx = next((i for i, v in enumerate(ref) if v is obj), -1)
                if idx >= 0:
                    by_owner.setdefault(id(ref), (ref, []))[1].append((f"[{idx}]", obj))
                    return True
        except Exception:
            continue
    return False


def _walk_referrer_chain(obj, depth: int, indent: str, file, visited: set) -> None:
    """Recursively print referrers of *obj* up to *depth* levels.

    Stops at module / type / function referrers (those name the holder
    unambiguously) and at cycles. Recurses only through containers
    (list / tuple / dict / cell) since that's where leaks usually hide.
    """
    if depth <= 0 or id(obj) in visited:
        return
    visited.add(id(obj))
    for ref in gc.get_referrers(obj):
        if id(ref) in visited:
            continue
        print(f"{indent}← {_describe_referrer(ref)}", file=file)
        if isinstance(ref, (types.ModuleType, type, types.FunctionType)):
            continue
        if isinstance(ref, (list, tuple, dict)) or type(ref).__name__ == "cell":
            _walk_referrer_chain(ref, depth - 1, indent + "  ", file, visited)


def print_tensor_referrers(
    device: Optional[str] = None,
    min_mb: float = 50.0,
    max_refs: int = 4,
    chain_depth: int = 1,
    file=None,
) -> None:
    """List referrers per live tensor ≥ ``min_mb`` on *device*.

    Args:
        max_refs: max direct referrers per tensor to print.
        chain_depth: how many levels of *parent* referrers to walk above each
            direct referrer. ``0`` matches the original 1-level behavior; ``2``
            is enough to identify holder modules behind huge intermediate lists.
    """
    out = file if file is not None else sys.stdout
    gc.collect()
    big = [
        (_tensor_bytes(t), t)
        for _key, t in _iter_live_tensors(device, include_cpu=False)
        if _tensor_bytes(t) / 1024 / 1024 >= min_mb
    ]
    big.sort(key=lambda e: e[0], reverse=True)
    print(f"\n=== Tensor referrers (device={device!r}, min_mb={min_mb}) ===", file=out)
    for nbytes, t in big:
        print(
            f"\n{fmt_mb(nbytes)}  shape={tuple(t.shape)}"
            f"  dtype={str(t.dtype).removeprefix('torch.')}  device={t.device}",
            file=out,
        )
        shown = 0
        visited: set = {id(t)}
        for r in gc.get_referrers(t):
            print(f"    ← {_describe_referrer(r)}", file=out)
            if chain_depth > 0:
                _walk_referrer_chain(r, chain_depth, "      ", out, visited)
            shown += 1
            if shown >= max_refs:
                break
        if shown == 0:
            print("    (no python referrers — likely held via storage / C++)", file=out)
    print("=" * 60, file=out, flush=True)


# ──────────────────────────────────────────────────────────────────────────
# Shutdown helpers — release GPU storage held by Python references.
# ──────────────────────────────────────────────────────────────────────────


def release_module_tensors(module: torch.nn.Module) -> None:
    """Zero param/buffer storage on every submodule + call ``release_state()``.

    Used at learner or rollout shutdown to free GPU memory held via IPC-aliased weights
    and transient module state (such as LSTM ``(h, c)``) that pins storage
    even after the wrapper attribute is cleared.
    Exceptions per-module are swallowed so a partial failure doesn't leave
    later modules un-released.
    """
    try:
        for p in module.parameters():
            p.data = torch.empty(0, device=p.device, dtype=p.dtype)
        for b in module.buffers():
            b.data = torch.empty(0, device=b.device, dtype=b.dtype)
        for sub in module.modules():
            release = getattr(sub, "release_state", None)
            if callable(release):
                try:
                    release()
                except Exception:
                    pass
    except Exception:
        pass


def zero_tensors_in(obj, max_depth: int = 8) -> None:
    """Recursively walk ``obj`` and zero the storage of every reachable Tensor.

    Catches per-step cached obs, mask tensors, RGB images held by any
    attribute path. Setting ``.data = torch.empty(0)`` releases GPU
    storage even when multiple Python refs still hold the tensor. Skips
    ``nn.Module`` / CUDA Stream subtrees — recursing into them is either
    redundant (use :func:`release_module_tensors` instead) or unsafe.
    """
    _skip = (torch.nn.Module, torch.cuda.Stream)
    seen: set = set()

    def _walk(o, depth: int) -> None:
        if depth > max_depth or o is None or id(o) in seen:
            return
        seen.add(id(o))
        if isinstance(o, torch.Tensor):
            try:
                o.data = torch.empty(0, device=o.device, dtype=o.dtype)
            except Exception:
                pass
            return
        try:
            if isinstance(o, dict):
                for v in list(o.values()):
                    _walk(v, depth + 1)
            elif isinstance(o, (list, tuple, set, frozenset)):
                for v in list(o):
                    _walk(v, depth + 1)
            elif isinstance(o, _skip):
                return
            elif hasattr(o, "__dict__"):
                for v in list(vars(o).values()):
                    _walk(v, depth + 1)
        except Exception:
            pass

    _walk(obj, 0)
