"""Host diagnostics accept algorithms exposing only the core contract."""

from types import SimpleNamespace

import pytest
import torch
from dex_rl.core.algorithm import Algorithm

from dex_scale.learners.dex_rl import DexRLLearner

pytestmark = pytest.mark.replay_buffer


class CustomAlgorithm(Algorithm):
    def __init__(self):
        self.policy = torch.nn.Linear(2, 1)
        self.training_state = torch.optim.Adam(self.policy.parameters())
        self.policy(torch.ones(1, 2)).sum().backward()
        self.training_state.step()

    def update(self):
        return {}

    def optimizers(self):
        return {"custom": self.training_state}


def test_memory_report_uses_declared_optimizers(monkeypatch, capsys):
    algo = CustomAlgorithm()
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device: 1000)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda device: 2000)
    learner = SimpleNamespace(algo=algo, device="cpu")
    DexRLLearner._print_post_step_memory(learner)
    assert "optimizer_state=" in capsys.readouterr().out
