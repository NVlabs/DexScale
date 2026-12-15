"""Preload only in the clean P2P forkserver, before it creates any children."""

import os
import sys

if "torch" in sys.modules:
    raise RuntimeError("P2P forkserver thread policy must be configured before importing Torch")

# The worker keeps its own CPU thread policy. Only this clean server and its
# copy children need one thread; do not inherit native BLAS thread pools.
for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[name] = "1"

import torch  # noqa: E402

if torch.cuda.is_initialized():
    raise RuntimeError("P2P forkserver preload must not initialize CUDA")
