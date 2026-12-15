"""Collector-filled tails; all other settings match shadow_hand_td3."""

from pathlib import Path

from dex_scale.cluster.helpers import load_config

config = load_config(str(Path(__file__).with_name("shadow_hand_td3.py"))).model_copy(deep=True)
config.name = "shadow_hand_td3_trailing"
config.task_args["buffer.window_mode"] = "trailing"
