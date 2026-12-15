# Copyright (c) 2025, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# This work is made available under the NVIDIA License. See the LICENSE file in the
# repository root for its terms.

"""Keep rerun's in-process servers alive for a recorder worker's lifetime.

rerun's ``serve_web_viewer`` returns no handle and neither ``disconnect`` nor
``rerun_shutdown`` releases the web-viewer port (verified with rerun 0.36.2), so after
Isaac Lab tears a simulation down the next ``RerunVisualizer`` fails its port check:
"Rerun web port 9090 is in use". Treating both servers as worker-lifetime resources
avoids that: the web server is started once, the recording that owns the gRPC server is
pinned so later ``rr.init`` calls cannot drop it, ``disconnect`` keeps it listening, and
Isaac Lab's ``_ensure_rerun_server`` then attaches each new visualizer to the existing
endpoint as a client. Ports are released when the worker process exits.
"""

from __future__ import annotations

#: The gRPC server's replay buffer (rerun's default is 1 GiB); live plays need little history.
RERUN_SERVER_MEMORY_LIMIT = "256MiB"
#: Every play logs into this one recording, so the viewer never accumulates recordings.
RECORDER_RECORDING_ID = "dex-scale-recorder"


def install_persistent_rerun_servers() -> bool:
    """Patch the rerun SDK so its servers outlive individual simulations. Idempotent."""
    try:
        import rerun as rr
    except ImportError:
        return False
    if getattr(rr, "_dex_scale_persistent_servers", False):
        return True
    state = {"web_started": False, "server_recording": None}
    original_serve_web_viewer = rr.serve_web_viewer
    original_serve_grpc = rr.serve_grpc
    original_init = rr.init

    def serve_web_viewer_once(*args, **kwargs):
        if state["web_started"]:
            return None
        state["web_started"] = True
        # The dashboard embeds the viewer; Newton's call would also pop a browser tab on the worker host.
        kwargs["open_browser"] = False
        result = original_serve_web_viewer(*args, **kwargs)
        # The gRPC server is a sink of the recording that called serve_grpc; a later
        # rr.init replaces that recording and would drop the server with it.
        state["server_recording"] = rr.get_global_data_recording()
        return result

    def serve_grpc_bounded(*args, **kwargs):
        # A play is watched live, not recorded: keep the server's replay buffer small.
        kwargs.setdefault("server_memory_limit", RERUN_SERVER_MEMORY_LIMIT)
        return original_serve_grpc(*args, **kwargs)

    def init_one_recording(application_id, *args, **kwargs):
        # One recording for the worker's lifetime: each play overwrites the scene instead of
        # piling up a new recording in the viewer (and its memory) per play.
        kwargs["recording_id"] = RECORDER_RECORDING_ID
        return original_init(application_id, *args, **kwargs)

    def keep_servers_connected(*args, **kwargs):
        return None

    rr.serve_web_viewer = serve_web_viewer_once
    rr.serve_grpc = serve_grpc_bounded
    rr.init = init_one_recording
    rr.disconnect = keep_servers_connected
    rr._dex_scale_persistent_servers = True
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
