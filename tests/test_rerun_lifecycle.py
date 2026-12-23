# Copyright (c) 2025, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# This work is made available under the NVIDIA License. See the LICENSE file in the
# repository root for its terms.

"""Recorder workers suppress scalar plots while Isaac Lab owns Rerun's lifecycle."""

import sys
import types
from unittest.mock import patch

from dex_scale.utils.rerun_lifecycle import (
    RECORDER_RECORDING_ID,
    disable_live_plots,
    install_recorder_recording_id,
)


def test_plays_share_one_recording_without_intercepting_server_lifecycle() -> None:
    module = types.ModuleType("rerun")
    recordings = []
    module.init = lambda application_id, **kwargs: recordings.append(kwargs["recording_id"])
    disconnect = module.disconnect = lambda: None
    with patch.dict(sys.modules, {"rerun": module}):
        assert install_recorder_recording_id() is True
        first = module.init
        assert install_recorder_recording_id() is True
        assert module.init is first
        module.init("isaaclab-simulation", recording_id="first-play")
        module.init("isaaclab-simulation", recording_id="second-play")
        assert module.disconnect is disconnect
    assert recordings == [RECORDER_RECORDING_ID, RECORDER_RECORDING_ID]
    with patch.dict(sys.modules, {"rerun": None}):
        assert install_recorder_recording_id() is False


def test_disable_live_plots_patches_the_rerun_visualizer():
    pkg = types.ModuleType("isaaclab_visualizers")
    sub = types.ModuleType("isaaclab_visualizers.rerun")
    mod = types.ModuleType("isaaclab_visualizers.rerun.rerun_visualizer")

    class RerunVisualizer:
        def supports_live_plots(self):
            return True

    mod.RerunVisualizer = RerunVisualizer
    with patch.dict(
        sys.modules,
        {
            "isaaclab_visualizers": pkg,
            "isaaclab_visualizers.rerun": sub,
            "isaaclab_visualizers.rerun.rerun_visualizer": mod,
        },
    ):
        assert disable_live_plots() is True
        assert RerunVisualizer().supports_live_plots() is False
    with patch.dict(sys.modules, {"isaaclab_visualizers": None}):
        assert disable_live_plots() is False
