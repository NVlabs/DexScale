"""Quick leak probe — call this from a worker between rollout scripts to
check whether the 933k-object list and the 344 MB tensor footprint grow
across cycles or stay flat.

Usage (from inside the worker process between scripts)::

    from scripts.utils.probe_worker_leak import probe
    probe(cycle_label="after-cycle-1")

Prints one line you can grep across cycles:

    [leak-probe after-cycle-1] gc_objs=933508 cuda0_tensors=431 cuda0_mb=344.0  \
        biggest_list_len=933508 biggest_dict_keys=200 frames_alive=23

What to look for:
- ``gc_objs`` growing each cycle → real Python-object leak.
- ``cuda0_tensors`` / ``cuda0_mb`` growing → GPU tensor leak.
- ``biggest_list_len`` matching ``gc_objs`` → the giant list IS the
  diagnostic's own ``gc.get_objects()`` snapshot (no real leak, just
  inspection artifact).
- ``biggest_list_len`` >> ``gc_objs`` and persistent → a real registry
  is hoarding refs; track down via ``gc.get_referrers(biggest_list)``.
"""
from __future__ import annotations

import gc
import sys
import torch


def probe(cycle_label: str = "") -> None:
    gc.collect()
    gc.collect()  # twice — first pass may release containers, second collects them

    objs = gc.get_objects()
    n_objs = len(objs)

    cuda0_tensors = 0
    cuda0_bytes = 0
    seen_storage = set()
    biggest_list = (0, None)
    biggest_dict = (0, None)
    n_frames = 0

    for obj in objs:
        try:
            if isinstance(obj, torch.Tensor) and str(obj.device) == "cuda:0":
                key = obj.untyped_storage().data_ptr()
                if key in seen_storage:
                    continue
                seen_storage.add(key)
                cuda0_tensors += 1
                cuda0_bytes += obj.element_size() * obj.numel()
                continue
            t = type(obj)
            if t is list:
                if len(obj) > biggest_list[0]:
                    biggest_list = (len(obj), id(obj))
                continue
            if t is dict:
                if len(obj) > biggest_dict[0]:
                    biggest_dict = (len(obj), id(obj))
                continue
            if t.__name__ == "frame":
                n_frames += 1
        except Exception:
            continue

    # Free objs reference BEFORE we print — otherwise it shows up as the
    # biggest list itself.
    del objs

    print(
        f"[leak-probe {cycle_label}] gc_objs={n_objs} "
        f"cuda0_tensors={cuda0_tensors} cuda0_mb={cuda0_bytes/1024/1024:.1f}  "
        f"biggest_list_len={biggest_list[0]} biggest_dict_keys={biggest_dict[0]} "
        f"frames_alive={n_frames}",
        flush=True,
    )


if __name__ == "__main__":
    probe(sys.argv[1] if len(sys.argv) > 1 else "standalone")
