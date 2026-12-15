# Copyright (c) 2025, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# This work is made available under the NVIDIA License. See the LICENSE file in the
# repository root for its terms.

"""On-demand all-threads traceback dump for hang debugging.

When a DDP learner deadlocks at an NCCL collective, or a rollout times
out at ``SlotManager.claim_slots``, the only useful diagnostic is the
Python stack of every thread on every process at the moment of the
hang. Python's stdlib ``faulthandler`` does exactly this with two lines
of setup — no ``py-spy`` install, no root, works inside the OSMO
container.

Usage — call once early in process startup (rollout entry, learner
entry)::

    from dex_scale.utils.hang_debug import install
    install()

Then any of the following dump all threads to stderr:

  - external trigger:   ``kill -USR1 <pid>``
  - in-process trigger: :func:`dump_now`  (call from any error path)
  - segfault / abort:   automatic, via ``faulthandler.enable()``

The dump shows up in OSMO logs prefixed with the rank, so two ranks
hung at the same NCCL collective produce two stacks the user can diff
to identify the desync point.
"""
from __future__ import annotations

import faulthandler
import os
import signal
import sys


def install() -> None:
    """Enable faulthandler + SIGUSR1 traceback dump. Idempotent."""
    if getattr(install, "_done", False):
        return
    # Crash signals (SEGV / FPE / ABRT / BUS / ILL) → all-threads dump.
    faulthandler.enable(file=sys.stderr, all_threads=True)
    # ``kill -USR1 <pid>`` → all-threads dump without killing the process.
    # SIGUSR1 is a no-op by default; the rollout / learner can also raise
    # it on themselves from within a timeout handler.
    if hasattr(signal, "SIGUSR1"):
        faulthandler.register(
            signal.SIGUSR1, file=sys.stderr, all_threads=True, chain=False,
        )
    install._done = True


def dump_now(label: str = "") -> None:
    """Dump every thread's traceback to stderr immediately.

    Call from a timeout / error path where you want to see what every
    thread is doing right now. The optional ``label`` is printed on a
    line above the dump so multi-process logs are greppable.
    """
    if label:
        print(f"[hang_debug] {label} pid={os.getpid()}", file=sys.stderr, flush=True)
    faulthandler.dump_traceback(file=sys.stderr, all_threads=True)
