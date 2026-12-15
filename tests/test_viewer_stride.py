# Copyright (c) 2025, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# This work is made available under the NVIDIA License. See the LICENSE file in the
# repository root for its terms.

"""Visualizer stride: forward every Nth step with the elapsed time, leave the simulation alone."""

import types

import pytest

from dex_scale.utils.viewer_stride import SteppedVisualizer, thin_visualizers


def test_stepped_visualizer_forwards_every_nth_call_with_accumulated_dt():
    seen = []
    stepped = SteppedVisualizer(seen.append, 3)
    for _ in range(7):
        stepped(0.01)
    assert len(seen) == 2 and all(abs(dt - 0.03) < 1e-9 for dt in seen)
    assert stepped.calls == 7 and stepped.forwarded == 2
    stepped(0.0)  # pause pump passes straight through
    assert seen[-1] == 0.0 and stepped.calls == 7
    with pytest.raises(ValueError):
        SteppedVisualizer(seen.append, 0)


def test_thin_visualizers_wraps_each_once_and_skips_stride_one():
    calls = {"a": 0, "b": 0}
    viz_a = types.SimpleNamespace(step=lambda dt: calls.__setitem__("a", calls["a"] + 1))
    viz_b = types.SimpleNamespace(step=lambda dt: calls.__setitem__("b", calls["b"] + 1))
    sim = types.SimpleNamespace(visualizers=[viz_a, viz_b])
    assert thin_visualizers(sim, 1) == 0
    assert thin_visualizers(sim, 2) == 2
    assert thin_visualizers(sim, 2) == 0  # already wrapped
    for _ in range(4):
        sim.visualizers[0].step(0.1)
        sim.visualizers[1].step(0.1)
    assert calls == {"a": 2, "b": 2}
    assert thin_visualizers(None, 2) == 0 and thin_visualizers(types.SimpleNamespace(), 2) == 0
