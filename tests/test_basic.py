"""Basic tests to verify package structure."""

import pytest


def test_import_package():
    """Test that the package can be imported."""
    import dex_scale
    assert dex_scale.__version__ == "1.1.0"


def test_import_single_task_orchestrator():
    """Test that SingleTaskOrchestrator can be imported."""
    from dex_scale import SingleTaskOrchestrator, ProcessStatus, RolloutAssignment
    assert SingleTaskOrchestrator is not None
    assert ProcessStatus is not None
    assert RolloutAssignment is not None


def test_import_dex_server():
    """Test that DexScaleServer can be imported."""
    from dex_scale.server import DexScaleServer, DexScaleSimWorkerRegistry
    assert DexScaleServer is not None
    assert DexScaleSimWorkerRegistry is not None


def test_import_dex_worker():
    """Test that DexScaleSimWorker can be imported (may fail without Isaac Sim)."""
    try:
        from dex_scale.sim_worker import DexScaleSimWorker, ScriptRequest, DexScaleSimWorkerAPI
        assert DexScaleSimWorker is not None
    except ImportError:
        # Expected if Isaac Sim is not available
        pytest.skip("Isaac Sim not available")


def test_import_replay_buffers():
    """Test that replay buffer can be imported."""
    from dex_scale.replay_buffers import SharedGPUStorage
    assert SharedGPUStorage is not None


def test_import_policy_sharing():
    """Test that policy manager can be imported."""
    from dex_scale.policy_sharing import SharedPolicy
    assert SharedPolicy is not None

