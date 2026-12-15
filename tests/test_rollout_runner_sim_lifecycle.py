"""The real rollout runner preserves worker simulations and reports cleanup errors."""

import json
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest

from dex_scale.runners import rollout


@pytest.fixture
def runner(monkeypatch):
    agents = []
    for name in ("NUM_ROLLOUTS", "ROLLOUT_IDX", "NODE_RANK"):
        monkeypatch.delenv(name, raising=False)

    class Agent:
        def __init__(self, config):
            self.config = config
            self.preserve_simulation = False
            self.simulation_app = None
            self.p2p_context = None
            self.setup = Mock()
            self.run = Mock()
            self.on_shutdown = Mock()
            self.report_collection_exit = Mock()
            agents.append(self)

    monkeypatch.setattr(rollout, "get_rollout", lambda name: Agent)
    monkeypatch.setattr(sys, "argv", ["rollout", "--task", "Ant", "--envs_per_rollout", "1",
                                     "--worker_id", "1", "--buffer_name", "test"])
    simulation = Mock()
    sim_module = ModuleType("isaaclab.sim")
    sim_module.SimulationContext = SimpleNamespace(instance=lambda: simulation)
    monkeypatch.setitem(sys.modules, "isaaclab.sim", sim_module)
    return agents, Agent, simulation


@pytest.mark.parametrize("incoming_reuse", [None, False, True])
def test_worker_keeps_simulation_even_when_incoming_request_was_fresh(runner, monkeypatch, incoming_reuse):
    agents, _, simulation = runner
    if incoming_reuse is None:
        monkeypatch.delattr(rollout, "dex_scale_sim_worker", raising=False)
    else:
        worker = SimpleNamespace(current_request=SimpleNamespace(reuse_sim=incoming_reuse),
                                 simulation_app=object(), begin_cleanup=Mock(), p2p_context=object())
        monkeypatch.setattr(rollout, "dex_scale_sim_worker", worker, raising=False)

    rollout.main()

    agent = agents[0]
    assert agent.preserve_simulation is (incoming_reuse is not None)
    assert agent.config["reuse_sim"] is (incoming_reuse is True)
    agent.on_shutdown.assert_called_once_with()
    if incoming_reuse is None:
        simulation.stop.assert_called_once_with()
    else:
        simulation.stop.assert_not_called()
        assert worker.current_request.setup_complete is True
        assert agent.p2p_context is worker.p2p_context
        worker.begin_cleanup.assert_called_once_with()


def test_cleanup_failure_reaches_the_executor_instead_of_reporting_completion(runner, monkeypatch):
    agents, Agent, simulation = runner
    worker = SimpleNamespace(current_request=SimpleNamespace(reuse_sim=False),
                             simulation_app=object(), begin_cleanup=Mock(), p2p_context=None)
    monkeypatch.setattr(rollout, "dex_scale_sim_worker", worker, raising=False)
    initialize = Agent.__init__

    def broken_cleanup(self, config):
        initialize(self, config)
        self.on_shutdown.side_effect = RuntimeError("environment cleanup failed")

    monkeypatch.setattr(Agent, "__init__", broken_cleanup)
    with pytest.raises(RuntimeError, match="environment cleanup failed"):
        rollout.main()
    simulation.stop.assert_not_called()
    assert len(agents) == 1


@pytest.mark.parametrize("pending_interrupt", [False, True])
def test_cleanup_is_shielded_before_releasing_the_environment(runner, monkeypatch, pending_interrupt):
    agents, Agent, _ = runner
    worker = SimpleNamespace(current_request=SimpleNamespace(reuse_sim=False),
                             simulation_app=object(), begin_cleanup=Mock(), p2p_context=None)
    if pending_interrupt:
        worker.begin_cleanup.side_effect = [KeyboardInterrupt(), None]
    monkeypatch.setattr(rollout, "dex_scale_sim_worker", worker, raising=False)
    initialize = Agent.__init__

    def initialize_and_check(self, config):
        initialize(self, config)

        def shutdown():
            assert worker.begin_cleanup.call_count == (2 if pending_interrupt else 1)

        self.on_shutdown.side_effect = shutdown

    monkeypatch.setattr(Agent, "__init__", initialize_and_check)
    rollout.main()
    agents[0].on_shutdown.assert_called_once_with()


def test_runner_reads_canonical_worker_binding(runner, monkeypatch):
    instances, _, _ = runner
    seal = {"extras": {}, "obs_stats": {}, "sources": {"donor": "Ant"}, "task_extras": {"Ant": {}}}
    connection = {"host": "127.0.0.1", "port": 12345, "run_id": "job", "timeout": 5}
    monkeypatch.setattr(sys, "argv", [*sys.argv, "--env_info_name", "job_metadata",
                                     "--metadata_seal", json.dumps(seal),
                                     "--metadata_connection", json.dumps(connection)])
    worker = SimpleNamespace(current_request=SimpleNamespace(reuse_sim=True), begin_cleanup=Mock(),
                             simulation_app=object(), p2p_context=object())
    monkeypatch.setattr(rollout, "dex_scale_sim_worker", worker, raising=False)
    rollout.main()
    assert instances[0].config["reuse_sim"] is True
    assert instances[0].config["env_info_name"] == "job_metadata"
    assert instances[0].config["metadata_seal"] == seal
    assert instances[0].config["metadata_connection"] == connection
    assert instances[0].config["buffer_name"] == "test"
    assert instances[0].config["config_overrides"] == []
    instances[0].on_shutdown.assert_called_once()
