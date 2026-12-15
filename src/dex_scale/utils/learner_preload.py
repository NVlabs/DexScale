"""CPU-only preload for the server's persistent learner forkserver.

Do not import learners, rollouts, task code, W&B, or initialize CUDA here. Job children load
current source and own all training state; the parent only retains Torch imports.
Thread-count environment variables are deliberately left unchanged.
"""

import os

import torch

PRELOAD_PID = os.getpid()

if torch.cuda.is_initialized():
    raise RuntimeError("Learner preload initialized CUDA")
