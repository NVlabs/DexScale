"""Policy-sync fixtures must produce states the policy can restore."""

import importlib

import pytest
import torch

from tests._graph_fixtures import make_lstm_policy


@pytest.mark.parametrize("fixture", ["asymmetric_ac", "multi_attacher", "production_scale"])
def test_mutation_covers_every_persistent_floating_buffer(fixture: str) -> None:
    mutate = importlib.import_module(f"tests.test_policy_sync_{fixture}")._mutate_all
    policy = make_lstm_policy(16, 4, num_envs=8, lstm_units=32, device="cpu")
    policy.register_buffer("calibration_offset", torch.full((4,), 17.0))
    policy.register_buffer("_free_log_std_extra", torch.full((4,), 17.0))
    policy.register_buffer("scratch", torch.full((4,), 17.0), persistent=False)
    before = {name: buffer.clone() for name, buffer in policy.named_buffers()}
    persistent_names = policy.state_dict().keys()
    expected = set()
    for name, buffer in policy.named_buffers():
        if (
            name in persistent_names
            and buffer.is_floating_point()
            and name.rsplit(".", 1)[-1] not in {"_free_log_std_space", "_free_log_std_bounds"}
        ):
            expected.add(name)

    mutate(policy, seed=11)

    changed = {name for name, buffer in policy.named_buffers() if not torch.equal(buffer, before[name])}
    assert {"calibration_offset", "_free_log_std_extra"} <= expected
    assert changed == expected


@pytest.mark.parametrize("fixture", ["asymmetric_ac", "multi_attacher", "production_scale"])
def test_mutated_policy_restores_with_its_serialized_configuration(fixture: str) -> None:
    mutate = importlib.import_module(f"tests.test_policy_sync_{fixture}")._mutate_all
    policy = make_lstm_policy(16, 4, num_envs=8, lstm_units=32, device="cpu")
    restored = make_lstm_policy(16, 4, num_envs=8, lstm_units=32, device="cpu")

    mutate(policy, seed=11)
    state = policy.state_dict()
    restored.load_state_dict(state)

    for name, tensor in restored.state_dict().items():
        torch.testing.assert_close(tensor, state[name], rtol=0, atol=0)
