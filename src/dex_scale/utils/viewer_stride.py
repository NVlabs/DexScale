# Copyright (c) 2025, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# This work is made available under the NVIDIA License. See the LICENSE file in the
# repository root for its terms.

"""Forward only every Nth visualizer step so a live viewer gets a watchable frame rate.

Isaac Lab steps every visualizer once per environment step from ``sim.render()`` and has
no stride of its own; at 60 Hz a browser viewer receives far more frames than anyone can
watch and rerun blocks the simulation when the viewer falls behind. Wrapping each
visualizer's ``step`` keeps the simulation cadence and the recorded mp4 untouched.
"""

from __future__ import annotations

from typing import Any


class SteppedVisualizer:
    """Calls the wrapped visualizer's ``step`` once per ``stride`` calls with the elapsed time."""

    def __init__(self, step, stride: int) -> None:
        if stride < 1:
            raise ValueError(f"stride must be >= 1, got {stride}")
        self._step = step
        self.stride = stride
        self.calls = 0
        self.forwarded = 0
        self._pending_dt = 0.0

    def __call__(self, dt: float) -> None:
        if dt == 0.0:
            # Isaac Lab pumps paused visualizers with step(0.0) so their UI stays
            # responsive; those are not frames and must not be thinned.
            self._step(0.0)
            return
        self.calls += 1
        self._pending_dt += float(dt)
        if self.calls % self.stride:
            return
        pending, self._pending_dt = self._pending_dt, 0.0
        self.forwarded += 1
        self._step(pending)


def thin_visualizers(sim: Any, stride: int) -> int:
    """Wrap every visualizer on ``sim`` with ``stride``; returns how many were wrapped."""
    if stride <= 1:
        return 0
    visualizers = getattr(sim, "visualizers", None)
    if visualizers is None:
        visualizers = getattr(sim, "_visualizers", None) or []
    wrapped = 0
    for viz in visualizers:
        step = getattr(viz, "step", None)
        if step is None or isinstance(step, SteppedVisualizer):
            continue
        viz.step = SteppedVisualizer(step, stride)
        wrapped += 1
    return wrapped
