"""Unit tests for Learner.local_rank and owner-predicate gating."""
import os
from unittest.mock import MagicMock, patch

from dex_scale.learners.base import Learner


class _MinimalLearner(Learner):
    """Smallest concrete subclass to instantiate Learner for tests."""
    def load_algorithm_config(self): return {}
    def create_policy(self, env_info): pass
    def get_extra_buffer_tensors(self, env_info): return []
    def run(self): pass


def test_local_rank_defaults_to_zero_when_unset():
    """When LOCAL_RANK is not in env, local_rank must default to 0."""
    with patch.dict(os.environ, {}, clear=True):
        learner = _MinimalLearner(config={'task': 'test'})
    assert learner.local_rank == 0
    assert learner.local_world_size == 1


def test_local_rank_reads_from_env():
    """LOCAL_RANK and LOCAL_WORLD_SIZE must be read from env vars."""
    with patch.dict(os.environ, {'LOCAL_RANK': '2', 'LOCAL_WORLD_SIZE': '4'}):
        learner = _MinimalLearner(config={'task': 'test'})
    assert learner.local_rank == 2
    assert learner.local_world_size == 4


def test_global_rank_and_world_size_unchanged():
    """Existing rank/world_size from config dict still works (back-compat for
    multi-node DDP which sets these via config, not env)."""
    learner = _MinimalLearner(config={
        'task': 'test', 'rank': 1, 'world_size': 2, 'distributed': True
    })
    assert learner.rank == 1
    assert learner.world_size == 2


def test_each_rank_creates_own_shard(monkeypatch):
    """Phase C: every learner rank creates its own buffer shard — including non-zero ranks.

    Replaces the old test_buffer_creation_only_on_local_rank_zero which tested the
    deprecated reader-attach pattern (rank-0 creates, others attach). With sharded
    ownership every rank is an OWNER of its own shard, so create_storage is
    called regardless of local_rank.
    """
    monkeypatch.setenv("LOCAL_RANK", "1")
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "2")

    learner = _MinimalLearner(config={
        'task': 'test', 'buffer_name': 'test_buf', 'use_buffer': True,
        'num_envs': 16, 'rank': 1, 'world_size': 2, 'distributed': True,
        'startup_timeout': 0.1,
    })
    # Allocation coordination is covered separately; this tests rank ownership.
    learner._session = None
    # Stub env_info discovery and buffer methods
    learner._discover_env_info = MagicMock(return_value={
        'obs_shape': (4,), 'action_shape': (2,), 'state_shape': None,
        'obs_shape_metadata': {}, 'rnn_info': {}, 'info_tensor_specs': {},
    })
    learner.create_storage = MagicMock()
    learner._setup_wandb = MagicMock()
    learner._create_policy_manager = MagicMock()
    learner._init_distributed = MagicMock()
    learner._dispatch_hooks_setup_complete = MagicMock()
    learner.load_algorithm_config = MagicMock(return_value={})

    learner.setup()

    # Phase C: LOCAL_RANK=1 SHOULD also call create_storage (owns shard 1)
    learner.create_storage.assert_called_once_with(learner.env_info)
    assert learner.storage is learner.create_storage.return_value


def test_all_ranks_create_policy_manager(monkeypatch):
    """Every rank creates its own SharedPolicy for per-rank IPC.

    Previously only LOCAL_RANK=0 created a policy manager; non-zero ranks got
    policy_manager=None.  After the per-rank IPC change every rank publishes
    its own IPC so colocated rollouts can ALIAS to it.
    """
    monkeypatch.setenv("LOCAL_RANK", "1")
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "2")
    learner = _MinimalLearner(config={
        'task': 'test', 'buffer_name': 'test_buf', 'use_buffer': False,
        'num_envs': 16, 'rank': 1, 'world_size': 2, 'distributed': True,
        'startup_timeout': 0.1,
    })
    # Allocation coordination is covered separately; this tests rank ownership.
    learner._session = None
    learner._discover_env_info = MagicMock(return_value={
        'obs_shape': (4,), 'action_shape': (2,), 'state_shape': None,
        'obs_shape_metadata': {}, 'rnn_info': {}, 'info_tensor_specs': {},
    })
    learner._setup_wandb = MagicMock()
    learner.load_algorithm_config = MagicMock(return_value={})
    # Non-empty networks dict — every rank should now call _create_policy_manager.
    learner.get_networks_for_sharing = MagicMock(return_value={'model': MagicMock()})
    mock_pm = MagicMock()
    learner._create_policy_manager = MagicMock(return_value=mock_pm)
    learner._init_distributed = MagicMock()
    learner._dispatch_hooks_setup_complete = MagicMock()

    learner.setup()

    # All ranks create a policy manager.
    learner._create_policy_manager.assert_called_once()
    assert learner.policy_manager is mock_pm

    # Every rank publishes its initial frozen export; the manager gates version bumps.
    mock_pm.publish.assert_called_once_with()
