"""Graph-config builders for recurrent ComposedPolicy / Critic.

dex_scale tests can't import dex_rl's private test fixtures, so these build
the real post-BlockGraph objects via the public graph-config API.
"""
from __future__ import annotations

from typing import Dict


def lstm_policy_cfg(obs_dim: int, action_dim: int, *, lstm_units: int = 32,
                    obs_key: str = "obs") -> Dict:
    """Graph config for a recurrent ComposedPolicy (LSTM → Gaussian + value)."""
    return {
        "obs_keys": [obs_key],
        "obs_specs": {obs_key: {"shape": [obs_dim], "dtype": "float32"}},
        "graph": {
            "encoder": {
                "type": "LSTMEncoderBlock",
                "inputs": {"x": obs_key, "dones": "_dones"},
                "predict_inputs": {"x": obs_key},
                "outputs": {"embedding": "emb"},
                "input_dim": obs_dim, "lstm_units": lstm_units,
                "lstm_layers": 1, "mlp_units": [], "activation": "elu",
                "layer_norm": True, "before_mlp": True,
                "concat_input": False, "concat_output": False,
            },
            "action_head": {
                "type": "GaussianActionHeadBlock",
                "inputs": {"emb": "emb", "action": "action"},
                "outputs": {"loc": "loc", "scale": "scale",
                            "log_prob": "log_prob", "entropy": "entropy"},
                "predict_inputs": {"emb": "emb"},
                "predict_outputs": {"loc": "loc", "scale": "scale",
                                    "action": "action", "log_prob": "log_prob",
                                    "entropy": "entropy"},
                "input_dim": lstm_units, "action_dim": action_dim,
                "log_std_init": 0.0, "mean_activation": "none",
                "sigma_mode": "free",
                "log_std_bounds": [float("-inf"), float("inf")],
                "sampling_mode": "icdf",
            },
            "value_head": {
                "type": "LinearValueHeadBlock",
                "inputs": {"emb": "emb"}, "outputs": {"value": "value"},
                "input_dim": lstm_units,
            },
        },
    }


def lstm_priv_critic_cfg(critic_dim: int, *, lstm_units: int = 16,
                         normalize_input: bool = True) -> Dict:
    """Config for a recurrent Critic (graph + training knobs)."""
    return {
        "obs_specs": {"critic_obs": {"shape": [critic_dim], "dtype": "float32"}},
        "normalize_input": normalize_input,
        "num_epochs": 1, "minibatch_size": 8,
        "optimizer": {"type": "torch.optim.Adam", "lr": 3e-4},
        "graph": {
            "encoder": {
                "type": "LSTMEncoderBlock",
                "inputs": {"x": "critic_obs", "dones": "_dones"},
                "predict_inputs": {"x": "critic_obs"},
                "outputs": {"embedding": "priv_emb"},
                "input_dim": critic_dim, "lstm_units": lstm_units,
                "lstm_layers": 1, "mlp_units": [], "activation": "elu",
                "layer_norm": True, "before_mlp": True,
                "concat_input": False, "concat_output": False,
            },
            "value_head": {
                "type": "LinearValueHeadBlock",
                "inputs": {"emb": "priv_emb"}, "outputs": {"value": "value"},
                "input_dim": lstm_units,
            },
        },
    }


def make_lstm_policy(obs_dim: int, action_dim: int, *, num_envs: int = 1,
                     lstm_units: int = 32, obs_key: str = "obs", device: str = "cpu"):
    """Build a recurrent ComposedPolicy on ``device``."""
    from dex_rl.models.policies.composed import ComposedPolicy
    cfg = lstm_policy_cfg(obs_dim, action_dim, lstm_units=lstm_units, obs_key=obs_key)
    return ComposedPolicy(cfg, num_envs=num_envs).to(device)


def make_lstm_priv_critic(critic_dim: int, *, num_envs: int = 1,
                          lstm_units: int = 16, normalize_input: bool = True,
                          device: str = "cpu"):
    """Build a recurrent Critic on ``device``."""
    from neural_blocks import BlockGraph, BlockGraphConfig
    from dex_rl.models.critics.critic import Critic
    cfg = lstm_priv_critic_cfg(critic_dim, lstm_units=lstm_units,
                               normalize_input=normalize_input)
    graph = BlockGraph.from_config(BlockGraphConfig.from_dict(cfg["graph"]))
    return Critic(graph=graph, cfg=cfg, device=device,
                            num_envs=num_envs).to(device)
