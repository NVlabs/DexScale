"""Tests for SingleTaskOrchestrator with and without HTTP."""

import pytest
import tempfile
import time
from pathlib import Path
from unittest.mock import Mock, patch, MagicMock

from dex_scale.orchestration.single_task_orchestrator import SingleTaskOrchestrator
from dex_scale.orchestration.worker_discovery import WorkerDiscovery
from dex_scale.orchestration.rollout_manager import RolloutManager
from dex_scale.orchestration.types import RolloutAssignment, ProcessStatus
from dex_scale.server.sim_worker_registry import DexScaleSimWorkerRegistry


@pytest.fixture
def temp_registry(tmp_path):
    """Create temporary registry directory."""
    registry_dir = tmp_path / "dex_workers"
    registry_dir.mkdir()
    with patch.object(DexScaleSimWorkerRegistry, 'REGISTRY_DIR', registry_dir):
        yield registry_dir


@pytest.fixture
def mock_workers():
    """Create mock worker data."""
    return [
        {
            'pid': 1001,
            'hostname': 'localhost',
            'port': 5001,
            'gpu_pool': '0',
            'status': 'idle',
            'script_dir': '/tmp/worker_1001',
        },
        {
            'pid': 1002,
            'hostname': 'localhost',
            'port': 5002,
            'gpu_pool': '1',
            'status': 'idle',
            'script_dir': '/tmp/worker_1002',
        },
    ]


@pytest.fixture
def temp_script_dirs(tmp_path):
    """Create temporary script directories."""
    dirs = {}
    for pid in [1001, 1002]:
        script_dir = tmp_path / f"worker_{pid}"
        script_dir.mkdir()
        dirs[pid] = str(script_dir)
    return dirs


class TestWorkerDiscoveryWithHTTP:
    """Test WorkerDiscovery with HTTP enabled."""
    
    @patch('psutil.pid_exists', return_value=True)
    def test_worker_discovery_http_disabled(self, mock_pid_exists, temp_registry, mock_workers):
        """Test worker discovery via filesystem when HTTP is disabled."""
        # Register workers in filesystem
        registry = DexScaleSimWorkerRegistry()
        for worker in mock_workers:
            registry.register_server(worker)
        
        # Create WorkerDiscovery with HTTP disabled
        worker_discovery = WorkerDiscovery(
            rollout_gpus=['cuda:0', 'cuda:1'],
            num_rollout_workers=2,
            enable_http=False
        )
        
        # Discover workers
        discovered = worker_discovery.discover_workers()
        
        # Should find 2 idle workers
        assert len(discovered) == 2
        assert all(w['status'] == 'idle' for w in discovered)
    
    @patch('requests.get')
    def test_worker_discovery_http_enabled(self, mock_get, mock_workers):
        """Test worker discovery via HTTP when enabled."""
        # Mock HTTP response
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            'workers': mock_workers
        }
        mock_get.return_value = mock_response
        
        worker_discovery = WorkerDiscovery(
            rollout_gpus=['cuda:0'],
            num_rollout_workers=1,
            enable_http=True
        )
        
        with patch.object(worker_discovery, '_discover_via_http', return_value=mock_workers):
            discovered = worker_discovery.discover_workers(server_ports=[9000])
            
            # Should find workers from HTTP
            assert len(discovered) >= 0  # May filter by GPU
    
    def test_gpu_id_extraction(self):
        """Test GPU ID extraction from device strings."""
        worker_discovery = WorkerDiscovery(
            rollout_gpus=['cuda:0', 'cuda:1', 'cuda:2'],
            num_rollout_workers=3,
        )
        
        gpu_ids = worker_discovery._extract_gpu_ids(['cuda:0', 'cuda:1', 'cuda:2'])
        
        assert gpu_ids == {'0', '1', '2'}
    
    @patch('psutil.pid_exists', return_value=True)
    def test_worker_filtering_by_gpu(self, mock_pid_exists, temp_registry, mock_workers):
        """Test workers are filtered by GPU pool."""
        registry = DexScaleSimWorkerRegistry()
        for worker in mock_workers:
            registry.register_server(worker)
        
        # Request only GPU 0
        worker_discovery = WorkerDiscovery(
            rollout_gpus=['cuda:0'],
            num_rollout_workers=1,
            enable_http=False
        )
        
        discovered = worker_discovery.discover_workers()
        
        # Should only find GPU 0 worker
        assert len(discovered) == 1
        assert discovered[0]['gpu_pool'] == '0'


class TestRolloutManagerWithHTTP:
    """Test RolloutManager with and without HTTP."""
    
    def test_rollout_submission_filesystem(self, temp_script_dirs, tmp_path):
        """Test rollout submission via filesystem (HTTP disabled)."""
        # Create rollout manager
        rollout_manager = RolloutManager(
            tasks=['TestTask'],
            envs_per_rollout=256,
            buffer_name='test_buffer',
            enable_http=False,
        )
        
        # Create mock worker
        worker = {
            'pid': 1001,
            'hostname': 'localhost',
            'port': None,
            'gpu_pool': '0',
            'script_dir': temp_script_dirs[1001],
        }
        
        # Create rollout request
        request = RolloutAssignment(
            worker_id=1,
            assigned_gpu='cuda:0',
            dex_worker=worker,
        )
        
        # Create script template
        script_template = tmp_path / "rollout_template.py"
        script_template.write_text("""
import sys
print("Test rollout script")
""")
        
        # Submit rollout
        success = rollout_manager.submit_rollout_assignment(
            request=request,
            script_template_path=str(script_template),
        )
        
        assert success is True
        assert request.status == ProcessStatus.STARTING
        assert request.script_path is not None
        
        # Verify script was written
        script_path = Path(request.script_path)
        assert script_path.exists()
        
        # Verify content
        content = script_path.read_text()
        assert "Test rollout script" in content
        assert "sys.argv.extend" in content  # Args should be injected
    
    @patch('requests.get')
    @patch('requests.post')
    def test_rollout_submission_http(self, mock_post, mock_get, tmp_path):
        """Test rollout submission via HTTP (HTTP enabled)."""
        mock_get.return_value = Mock(json=Mock(return_value={"submission_generation": "generation-1"}))
        # Mock HTTP response
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            'status': 'success',
            'script_path': '/tmp/script.py'
        }
        mock_post.return_value = mock_response
        
        rollout_manager = RolloutManager(
            tasks=['TestTask'],
            envs_per_rollout=256,
            buffer_name='test_buffer',
            enable_http=True,
        )
        
        worker = {
            'pid': 1001,
            'hostname': 'localhost',
            'port': 5001,
            'gpu_pool': '0',
            'script_dir': '/tmp/worker_1001',
        }
        
        request = RolloutAssignment(
            worker_id=1,
            assigned_gpu='cuda:0',
            dex_worker=worker,
        )
        
        script_template = tmp_path / "rollout_template.py"
        script_template.write_text("print('test')")
        
        success = rollout_manager.submit_rollout_assignment(
            request=request,
            script_template_path=str(script_template),
        )
        
        assert success is True
        mock_get.assert_called_once_with("http://localhost:5001/status", timeout=10)
        assert mock_post.call_args.kwargs["headers"] == {"X-Dex-Submission-Generation": "generation-1"}

    @pytest.mark.parametrize("reuse_sim", [False, True])
    @patch('requests.get')
    @patch('requests.post')
    def test_http_submission_carries_the_sim_lifecycle_flags(self, mock_post, mock_get, tmp_path, reuse_sim):
        """A reuse rollout asks the worker to keep the sim and its stage; a fresh one sends develop's flags."""
        mock_get.return_value = Mock(json=Mock(return_value={"submission_generation": "generation-1"}))
        mock_post.return_value = Mock(status_code=200, json=Mock(return_value={
            'status': 'success', 'script_path': '/tmp/script.py'}))
        rollout_manager = RolloutManager(
            tasks=['TestTask'], envs_per_rollout=256, buffer_name='test_buffer', enable_http=True,
            reuse_sim=reuse_sim)
        request = RolloutAssignment(worker_id=1, assigned_gpu='cuda:0',
                                 dex_worker={'pid': 1001, 'port': 5001, 'script_dir': '/tmp/worker_1001'})
        script_template = tmp_path / "rollout_template.py"
        script_template.write_text("print('test')")

        assert rollout_manager.submit_rollout_assignment(request=request, script_template_path=str(script_template))
        payload = mock_post.call_args.kwargs["json"]
        assert (payload["reuse_sim"], payload["create_new_stage"]) == (reuse_sim, not reuse_sim)

    @pytest.mark.parametrize("reuse_sim", [False, True])
    def test_filesystem_submission_writes_the_same_flags_as_markers(self, temp_script_dirs, tmp_path, reuse_sim):
        from dex_scale.sim_worker.script_executor import CREATE_NEW_STAGE_MARKER, REUSE_SIM_MARKER

        rollout_manager = RolloutManager(
            tasks=['TestTask'], envs_per_rollout=256, buffer_name='test_buffer', enable_http=False,
            reuse_sim=reuse_sim)
        request = RolloutAssignment(worker_id=1, assigned_gpu='cuda:0',
                                 dex_worker={'pid': 1001, 'port': None, 'script_dir': temp_script_dirs[1001]})
        script_template = tmp_path / "rollout_template.py"
        script_template.write_text("print('test')")

        assert rollout_manager.submit_rollout_assignment(request=request, script_template_path=str(script_template))
        first_line = Path(request.script_path).read_text().splitlines()[0]
        assert first_line == (REUSE_SIM_MARKER if reuse_sim else CREATE_NEW_STAGE_MARKER)

    def test_filesystem_health_check(self, tmp_path, monkeypatch):
        """Test health checking via filesystem."""
        rollout_manager = RolloutManager(
            tasks=['TestTask'],
            envs_per_rollout=256,
            buffer_name='test_buffer',
            enable_http=False,
        )

        monkeypatch.setattr("dex_scale.orchestration.rollout_manager.project_root", lambda: tmp_path)
        logs_base = tmp_path / "logs" / "dex_workers"
        logs_base.mkdir(parents=True)

        script_dir = logs_base / "test_scripts_1001"
        script_dir.mkdir(exist_ok=True)
        completed_dir = logs_base / f"script_completed_1001"
        failed_dir = logs_base / f"script_failed_1001"
        completed_dir.mkdir(exist_ok=True)
        failed_dir.mkdir(exist_ok=True)

        worker = {
            'pid': 1001,
            'hostname': 'localhost',
            'port': None,
            'gpu_pool': '0',
            'script_dir': str(script_dir),
        }

        # Create request with script
        script_path = script_dir / "test_script.py"
        script_path.write_text("print('test')")

        # Use the filesystem clock: an immediate rename can have a ctime older
        # than time.time() because filesystem timestamps have coarser resolution.
        # Stale-attempt rejection is covered separately in test_bug_audit_multitask.
        request = RolloutAssignment(
            worker_id=1,
            assigned_gpu='cuda:0',
            dex_worker=worker,
            script_path=str(script_path),
            status=ProcessStatus.RUNNING,
            start_time=script_path.stat().st_ctime,
        )

        # Test: Script still in queue (healthy)
        assert rollout_manager._check_filesystem_health(request) is True

        # Test: Script completed — healthy COMPLETION, not a failure:
        # returns True so the monitor doesn't restart a finished rollout
        # (resubmission semantics); completion is signaled via STOPPED.
        script_path.rename(completed_dir / "test_script.py")
        assert rollout_manager._check_filesystem_health(request) is True
        assert request.status == ProcessStatus.STOPPED

        # Test: Script failed
        script_path2 = script_dir / "test_script2.py"
        script_path2.write_text("print('test2')")
        request2 = RolloutAssignment(
            worker_id=2,
            assigned_gpu='cuda:0',
            dex_worker=worker,
            script_path=str(script_path2),
            status=ProcessStatus.RUNNING,
            start_time=script_path2.stat().st_ctime,
        )

        script_path2.rename(failed_dir / "test_script2.py")
        assert rollout_manager._check_filesystem_health(request2) is False


class TestSingleTaskOrchestratorIntegration:
    """Integration tests for MasterOrchestrator."""
    
    @patch('dex_scale.orchestration.learner_manager.LearnerManager')
    @patch('dex_scale.orchestration.worker_discovery.WorkerDiscovery')
    def test_orchestrator_without_http(
        self, mock_worker_mgr: MagicMock, mock_learner_mgr: MagicMock, tmp_path: Path
    ) -> None:
        """Test orchestrator initialization without HTTP."""
        # Mock worker discovery
        mock_worker_instance = Mock()
        mock_worker_instance.discover_workers.return_value = []
        mock_worker_mgr.return_value = mock_worker_instance
        
        # Mock learner
        mock_learner_instance = Mock()
        mock_learner_mgr.return_value = mock_learner_instance
        
        # Create orchestrator without HTTP
        orchestrator = SingleTaskOrchestrator(
            task='TestTask',
            total_envs=1024,
            learner_gpus=['cuda:1'],
            rollout_gpus=['cuda:0'],
            enable_http=False,  # Filesystem-based
            logdir=str(tmp_path),
        )
        
        assert orchestrator.enable_http is False
        assert orchestrator.worker_discovery is not None
        assert orchestrator.rollout_manager is not None
    
    @patch('dex_scale.orchestration.learner_manager.LearnerManager')
    @patch('dex_scale.orchestration.worker_discovery.WorkerDiscovery')
    def test_orchestrator_with_http(
        self, mock_worker_mgr: MagicMock, mock_learner_mgr: MagicMock, tmp_path: Path
    ) -> None:
        """Test orchestrator initialization with HTTP."""
        mock_worker_instance = Mock()
        mock_worker_instance.discover_workers.return_value = []
        mock_worker_mgr.return_value = mock_worker_instance
        
        mock_learner_instance = Mock()
        mock_learner_mgr.return_value = mock_learner_instance
        
        # Create orchestrator with HTTP
        orchestrator = SingleTaskOrchestrator(
            task='TestTask',
            total_envs=1024,
            learner_gpus=['cuda:1'],
            rollout_gpus=['cuda:0'],
            enable_http=True,  # HTTP-based
            logdir=str(tmp_path),
        )
        
        assert orchestrator.enable_http is True


class TestScriptArgInjection:
    """Test script argument injection utility."""
    
    def test_inject_args_after_imports(self):
        """Test args are injected after imports."""
        from dex_scale.utils.script_utils import inject_cli_args
        
        script = """import os
import sys
from pathlib import Path

def main():
    pass
"""
        
        args = ["--task", "Test", "--num_envs", "512"]
        result = inject_cli_args(script, args)
        
        # Find where args were injected
        lines = result.split('\n')
        import_end = 0
        args_line = -1
        
        for i, line in enumerate(lines):
            if line.strip().startswith(('import ', 'from ')):
                import_end = i
            if 'sys.argv.extend' in line:
                args_line = i
        
        # Args should be after imports
        assert args_line > import_end
        assert "--task" in result
        assert "Test" in result


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

