"""Resume must load the checkpoint on every learner rank, not rank 0 only.

The cross-rank normalizer merge needs all ranks to start from an identical
baseline; on resume that holds only if every rank loads the checkpoint (so
``_load_from_state_dict`` rebuilds ``_synced_*`` everywhere). A rank-0-only
load would silently diverge obs/value/critic normalizers. Pinned
structurally: the load block sits at method-body level, not under a rank guard.
"""
from __future__ import annotations

import inspect
import textwrap

from dex_scale.learners.base import Learner


def test_resume_load_is_not_rank_gated():
    src = textwrap.dedent(inspect.getsource(Learner.setup))
    lines = src.splitlines()

    guard = next(i for i, ln in enumerate(lines) if "self._resume_spec()" in ln)
    call = next(i for i, ln in enumerate(lines) if "self.load_checkpoint(" in ln)
    assert call > guard

    # Same indentation as a known unconditional sibling (the distributed init).
    sibling = next(i for i, ln in enumerate(lines) if "if self.distributed:" in ln)
    indent = lambda ln: len(ln) - len(ln.lstrip())
    assert indent(lines[guard]) == indent(lines[sibling]), (
        "checkpoint-load block is nested deeper than sibling setup statements — "
        "likely wrapped in a rank guard, which would diverge normalizers on resume."
    )

    # No rank guard between the checkpoint gate and the load call.
    region = "\n".join(lines[guard:call + 1])
    for token in ("rank == 0", "rank==0", "local_rank == 0", "local_rank==0"):
        assert token not in region, f"resume load gated by `{token}` — must load on all ranks"


class _StubLearner(Learner):
    """Concrete Learner with the abstract hooks stubbed, so a bare
    instance can exercise load_checkpoint without the heavy real __init__."""
    def load_algorithm_config(self, *a, **k): ...
    def create_policy(self, *a, **k): ...
    def get_extra_buffer_tensors(self, *a, **k): return {}
    def run(self, *a, **k): ...
    def restore_checkpoint_state(self, checkpoint): ...


def _make_bare_learner():
    """A learner with __init__ skipped — just enough to call load_checkpoint."""
    learner = object.__new__(_StubLearner)
    learner.device = "cpu"
    learner.current_iteration = 0
    return learner


def test_resume_recovers_iteration_from_dex_rl_update_key(tmp_path):
    """dex-rl's CheckpointManager stores the iteration under ``update`` (its
    own resume reads it back the same way). load_checkpoint must recover it, or
    current_iteration silently resets to 0 on resume — breaking max_iterations
    and the logging step while optimizer/LR (restored separately) look fine."""
    import torch
    ckpt = tmp_path / "last_dexrl_ep_137.pth"
    torch.save({"update": 137, "model": {}}, ckpt)   # dex-rl checkpoint format
    learner = _make_bare_learner()
    learner.load_checkpoint(str(ckpt))
    assert learner.current_iteration == 137


def test_resume_recovers_iteration_from_iteration_key(tmp_path):
    """The rl_games learner (and base save_checkpoint) store it under
    ``iteration`` — both conventions must resume correctly."""
    import torch
    ckpt = tmp_path / "checkpoint_88.pth"
    torch.save({"iteration": 88, "model": {}}, ckpt)
    learner = _make_bare_learner()
    learner.load_checkpoint(str(ckpt))
    assert learner.current_iteration == 88
