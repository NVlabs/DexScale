# Copyright (c) 2025, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# This work is made available under the NVIDIA License. See the LICENSE file in the
# repository root for its terms.

"""Recorder workers keep rerun's servers alive across simulation teardowns."""

import sys
import types
from unittest.mock import patch

from dex_scale.utils.rerun_lifecycle import disable_live_plots, install_persistent_rerun_servers


def _fake_rerun():
    calls = {"serve": [], "disconnect": 0, "grpc": [], "init": []}
    module = types.ModuleType("rerun")
    module.serve_web_viewer = lambda *a, **k: calls["serve"].append((a, k))
    module.serve_grpc = lambda *a, **k: calls["grpc"].append((a, k)) or "rerun+http://x:9876/proxy"
    module.init = lambda app, *a, **k: calls["init"].append((app, k))
    module.disconnect = lambda *a, **k: calls.__setitem__("disconnect", calls["disconnect"] + 1)
    module.get_global_data_recording = lambda: "recording-1"
    return module, calls


def test_web_viewer_starts_once_and_disconnect_keeps_servers():
    module, calls = _fake_rerun()
    with patch.dict(sys.modules, {"rerun": module}):
        assert install_persistent_rerun_servers() is True
        module.serve_web_viewer(web_port=9090, connect_to="rerun+http://x:9876/proxy")
        module.serve_web_viewer(web_port=9090, connect_to="rerun+http://x:9876/proxy")
        module.disconnect()
        module.disconnect()
    assert len(calls["serve"]) == 1  # second simulation reuses the running web server
    assert calls["serve"][0][1]["open_browser"] is False  # the dashboard embeds the viewer
    assert calls["disconnect"] == 0  # the gRPC server stays listening


def test_plays_share_one_bounded_recording():
    from dex_scale.utils.rerun_lifecycle import RECORDER_RECORDING_ID, RERUN_SERVER_MEMORY_LIMIT

    module, calls = _fake_rerun()
    with patch.dict(sys.modules, {"rerun": module}):
        assert install_persistent_rerun_servers() is True
        module.serve_grpc(grpc_port=9876)
        module.init("isaaclab-simulation", recording_id="per-play-uuid")
        module.init("isaaclab-simulation", recording_id="another-uuid")
    assert calls["grpc"][0][1]["server_memory_limit"] == RERUN_SERVER_MEMORY_LIMIT
    assert [k["recording_id"] for _, k in calls["init"]] == [RECORDER_RECORDING_ID, RECORDER_RECORDING_ID]


def test_install_is_idempotent():
    module, calls = _fake_rerun()
    with patch.dict(sys.modules, {"rerun": module}):
        assert install_persistent_rerun_servers() is True
        first = module.serve_web_viewer
        assert install_persistent_rerun_servers() is True
        assert module.serve_web_viewer is first


def test_missing_rerun_is_reported_not_raised():
    with patch.dict(sys.modules, {"rerun": None}):
        assert install_persistent_rerun_servers() is False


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
