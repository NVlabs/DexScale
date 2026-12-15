"""Tests for DexScaleSimWorker HTTP server functionality."""

import pytest
import time
import tempfile
from pathlib import Path
from unittest.mock import Mock, patch

from dex_scale.sim_worker.http_api import DexScaleSimWorkerHTTP
from dex_scale.server.sim_worker_registry import DexScaleSimWorkerRegistry


@pytest.fixture
def temp_dirs():
    """Create temporary directories for testing."""
    with tempfile.TemporaryDirectory() as tmpdir:
        script_dir = Path(tmpdir) / "scripts"
        completed_dir = Path(tmpdir) / "completed"
        failed_dir = Path(tmpdir) / "failed"
        
        script_dir.mkdir()
        completed_dir.mkdir()
        failed_dir.mkdir()
        
        yield {
            'script_dir': script_dir,
            'completed_dir': completed_dir,
            'failed_dir': failed_dir,
        }


@pytest.fixture
def mock_dex_worker(temp_dirs):
    """Create a mock DexScaleSimWorker."""
    worker = Mock()
    worker.script_dir = temp_dirs['script_dir']
    worker.completed_dir = temp_dirs['completed_dir']
    worker.failed_dir = temp_dirs['failed_dir']
    worker.executor = Mock()
    worker.executor.currently_executing = None
    worker.executor.script_queue.qsize.return_value = 0
    worker.executor.queued_scripts = []
    worker.executor.get_status.return_value = {
        "is_busy": False, "currently_executing": None, "queue_size": 0, "queued_scripts": 0,
    }
    return worker


class TestHTTPServerBasics:
    """Test basic HTTP server functionality."""
    
    def test_http_server_initialization(self, mock_dex_worker):
        """Test HTTP server initializes correctly."""
        http_server = DexScaleSimWorkerHTTP(
            dex_worker=mock_dex_worker,
            host="127.0.0.1",
            port=0,  # Auto-assign
            gpu_pool="cuda:0",
            dex_server_port=9000
        )
        
        assert http_server.dex_worker == mock_dex_worker
        assert http_server.host == "127.0.0.1"
        assert http_server.port == 0
        assert http_server.gpu_pool == "0"  # Should extract GPU ID
        assert http_server.dex_worker_port == 9000
    
    def test_gpu_pool_normalization(self, mock_dex_worker):
        """Test GPU pool ID is normalized correctly."""
        # Test with cuda:X format
        http_server = DexScaleSimWorkerHTTP(
            dex_worker=mock_dex_worker,
            host="127.0.0.1",
            port=0,
            gpu_pool="cuda:1",
        )
        assert http_server.gpu_pool == "1"
        
        # Test with plain number
        http_server = DexScaleSimWorkerHTTP(
            dex_worker=mock_dex_worker,
            host="127.0.0.1",
            port=0,
            gpu_pool="2",
        )
        assert http_server.gpu_pool == "2"
        
        # Test with None
        http_server = DexScaleSimWorkerHTTP(
            dex_worker=mock_dex_worker,
            host="127.0.0.1",
            port=0,
            gpu_pool=None,
        )
        assert http_server.gpu_pool is None


class TestWorkerRegistration:
    """Test worker registration in filesystem."""
    
    @patch('socket.gethostname', return_value='test-host')
    def test_worker_registration(self, mock_hostname, mock_dex_worker, tmp_path):
        """Test worker registers in filesystem after HTTP server starts."""
        # Create registry in temp location
        registry_dir = tmp_path / "dex_workers"
        registry_dir.mkdir()
        
        with patch.object(DexScaleSimWorkerRegistry, 'REGISTRY_DIR', registry_dir):
            http_server = DexScaleSimWorkerHTTP(
                dex_worker=mock_dex_worker,
                host="127.0.0.1",
                port=5000,
                gpu_pool="0",
                dex_server_port=9000
            )
            
            # Mock the server start without actually starting Flask
            with patch.object(http_server, '_server_thread'):
                http_server.actual_port = 5000
                
                # Manually call registration
                import os
                http_server.registry.register_server({
                    'pid': os.getpid(),
                    'hostname': 'test-host',
                    'port': 5000,
                    'script_dir': str(mock_dex_worker.script_dir.absolute()),
                    'status': 'idle',
                    'gpu_pool': '0',
                    'dex_server_port': 9000,
                })
                
                # Verify registration file exists
                registry_files = list(registry_dir.glob("server_*.json"))
                assert len(registry_files) == 1
                
                # Verify registration content
                import json
                with open(registry_files[0], 'r') as f:
                    reg_data = json.load(f)
                
                assert reg_data['hostname'] == 'test-host'
                assert reg_data['port'] == 5000
                assert reg_data['gpu_pool'] == '0'
                assert reg_data['status'] == 'idle'


class TestScriptSubmission:
    """Test script submission via HTTP API."""
    
    def test_script_submission_filesystem(self, mock_dex_worker, temp_dirs):
        """Test script submission writes to filesystem."""
        script_content = """
import sys
print("Hello from test script")
"""
        
        # Write script to queue
        script_path = temp_dirs['script_dir'] / "test_script.py"
        script_path.write_text(script_content)
        
        # Verify script exists
        assert script_path.exists()
        assert "Hello from test script" in script_path.read_text()
    
    def test_script_with_args_injection(self, temp_dirs):
        """Test script argument injection."""
        from dex_scale.utils.script_utils import inject_cli_args
        
        original_script = """import os
import sys
from pathlib import Path

def main():
    print("Test script")
"""
        
        args = ["--task", "TestTask", "--num_envs", "256"]
        modified_script = inject_cli_args(original_script, args)
        
        # Verify args were injected after imports
        assert "sys.argv.extend" in modified_script
        assert "--task" in modified_script
        assert "TestTask" in modified_script
        
        # Verify import statements are still present
        assert "import os" in modified_script
        assert "import sys" in modified_script


class TestHealthAndStatus:
    """Test health and status endpoints."""
    
    def test_worker_status_idle(self, mock_dex_worker):
        """Test worker status when idle."""
        http_server = DexScaleSimWorkerHTTP(
            dex_worker=mock_dex_worker,
            host="127.0.0.1",
            port=0,
        )
        
        status = http_server._get_worker_status()
        
        assert status['is_busy'] is False
        assert status['currently_executing'] is None
        assert status['queue_size'] == 0
        assert status['queued_scripts'] == 0
    
    def test_worker_status_busy(self, mock_dex_worker):
        """Test worker status when busy."""
        mock_dex_worker.executor.currently_executing = Path("/tmp/test_script.py")
        mock_dex_worker.executor.script_queue.qsize.return_value = 2
        mock_dex_worker.executor.queued_scripts = ["script1.py", "script2.py"]
        mock_dex_worker.executor.get_status.return_value = {
            "is_busy": True, "currently_executing": "/tmp/test_script.py",
            "queue_size": 2, "queued_scripts": 2,
        }
        
        http_server = DexScaleSimWorkerHTTP(
            dex_worker=mock_dex_worker,
            host="127.0.0.1",
            port=0,
        )
        
        status = http_server._get_worker_status()
        
        assert status['is_busy'] is True
        assert "test_script.py" in status['currently_executing']
        assert status['queue_size'] == 2
        assert status['queued_scripts'] == 2


class TestRegistryCleanup:
    """Test registry cleanup on shutdown."""
    
    def test_unregister_on_stop(self, mock_dex_worker, tmp_path):
        """Test worker unregisters when stopping."""
        registry_dir = tmp_path / "dex_workers"
        registry_dir.mkdir()
        
        with patch.object(DexScaleSimWorkerRegistry, 'REGISTRY_DIR', registry_dir):
            http_server = DexScaleSimWorkerHTTP(
                dex_worker=mock_dex_worker,
                host="127.0.0.1",
                port=5000,
            )
            
            # Register worker
            import os
            pid = os.getpid()
            http_server.registry.register_server({
                'pid': pid,
                'hostname': 'test-host',
                'port': 5000,
                'status': 'idle',
            })
            
            # Verify registered
            registry_files = list(registry_dir.glob(f"server_{pid}.json"))
            assert len(registry_files) == 1
            
            # Stop and unregister
            http_server._shutdown_flag.set()
            http_server.registry.unregister_server(pid)
            
            # Verify unregistered
            registry_files = list(registry_dir.glob(f"server_{pid}.json"))
            assert len(registry_files) == 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])




