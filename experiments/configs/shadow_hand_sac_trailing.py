"""Collector-filled TensorSpec tails; all other settings match Shadow Hand SAC."""

from pathlib import Path

from dex_scale.cluster.helpers import load_config

config = load_config(str(Path(__file__).with_name("shadow_hand_sac.py"))).model_copy(deep=True)
config.name = "shadow_hand_sac_trailing"
config.task_args["buffer.window_mode"] = "trailing"
