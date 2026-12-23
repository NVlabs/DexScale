# Copyright (c) 2025, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# This work is made available under the NVIDIA License. See the LICENSE file in the
# repository root for its terms.

"""Configure recorder visualization; Isaac Lab owns the loopback Rerun server process."""

from __future__ import annotations

RECORDER_RECORDING_ID = "dex-scale-recorder"


def install_recorder_recording_id() -> bool:
    """Keep one recording identity in the browser across recorder plays. Idempotent."""
    try:
        import rerun as rr
    except ImportError:
        return False
    if getattr(rr, "_dex_scale_recorder_recording", False):
        return True
    original_init = rr.init

    def init_one_recording(application_id, *args, **kwargs):
        # Reconnecting the browser must not accumulate a recording for every play.
        kwargs["recording_id"] = RECORDER_RECORDING_ID
        return original_init(application_id, *args, **kwargs)

    rr.init = init_one_recording
    rr._dex_scale_recorder_recording = True
    return True


def disable_live_plots() -> bool:
    """Stop Isaac Lab from streaming per-step scalar plots into the recorder's rerun viewer.

    ``VisualizerCfg.enable_live_plots`` defaults to True and the ``--viz`` selection offers no way
    to turn it off; live plots are the one data stream that is not overwritten per step, so they
    grow the viewer's memory for as long as a play runs. A recorder shows the scene, not plots.
    Call after Isaac Sim is up (the visualizer package imports Kit modules)."""
    try:
        from isaaclab_visualizers.rerun.rerun_visualizer import RerunVisualizer
    except ImportError:
        return False
    RerunVisualizer.supports_live_plots = lambda self: False
    return True
