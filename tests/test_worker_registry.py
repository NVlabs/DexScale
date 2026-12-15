"""Tests for DexScaleSimWorker filesystem registry."""

import pytest
import os
import time
import tempfile
from pathlib import Path
from unittest.mock import patch

from dex_scale.server.sim_worker_registry import DexScaleSimWorkerRegistry


@pytest.fixture
def temp_registry(tmp_path):
    """Create temporary registry directory."""
    registry_dir = tmp_path / "dex_workers"
    registry_dir.mkdir()
    with patch.object(DexScaleSimWorkerRegistry, 'REGISTRY_DIR', registry_dir):
        yield registry_dir


class TestWorkerRegistration:
    """Test worker registration and discovery."""
    
    def test_register_worker(self, temp_registry):
        """Test registering a worker."""
        registry = DexScaleSimWorkerRegistry()
        
        worker_info = {
            'pid': os.getpid(),
            'hostname': 'test-host',
            'port': 5000,
            'gpu_pool': '0',
            'script_dir': '/tmp/test',
            'status': 'idle',
        }
        
        registry.register_server(worker_info)
        
        # Verify registration file was created
        registry_files = list(temp_registry.glob("server_*.json"))
        assert len(registry_files) == 1
        
        # Verify file contents
        import json
        with open(registry_files[0], 'r') as f:
            stored_info = json.load(f)
        
        assert stored_info['pid'] == worker_info['pid']
        assert stored_info['hostname'] == worker_info['hostname']
        assert stored_info['port'] == worker_info['port']
        assert stored_info['gpu_pool'] == worker_info['gpu_pool']
        assert 'last_heartbeat' in stored_info
    
    def test_unregister_worker(self, temp_registry):
        """Test unregistering a worker."""
        registry = DexScaleSimWorkerRegistry()
        
        pid = os.getpid()
        worker_info = {
            'pid': pid,
            'hostname': 'test-host',
            'port': 5000,
            'status': 'idle',
        }
        
        # Register
        registry.register_server(worker_info)
        assert len(list(temp_registry.glob("server_*.json"))) == 1
        
        # Unregister
        registry.unregister_server(pid)
        assert len(list(temp_registry.glob("server_*.json"))) == 0
    
    def test_heartbeat_update(self, temp_registry):
        """Test updating heartbeat timestamp."""
        registry = DexScaleSimWorkerRegistry()
        
        pid = os.getpid()
        worker_info = {
            'pid': pid,
            'hostname': 'test-host',
            'port': 5000,
            'status': 'idle',
        }
        
        registry.register_server(worker_info)
        
        # Get initial heartbeat
        workers = registry.get_all_servers()
        initial_heartbeat = workers[0]['last_heartbeat']
        
        # Wait and update
        time.sleep(0.1)
        registry.update_heartbeat(pid)
        
        # Check heartbeat was updated
        workers = registry.get_all_servers()
        new_heartbeat = workers[0]['last_heartbeat']
        
        assert new_heartbeat > initial_heartbeat


class TestWorkerDiscovery:
    """Test worker discovery via registry."""
    
    @patch('psutil.pid_exists', return_value=True)
    def test_get_all_servers(self, mock_pid_exists, temp_registry):
        """Test getting all registered servers."""
        registry = DexScaleSimWorkerRegistry()
        
        # Register multiple workers
        for i in range(3):
            registry.register_server({
                'pid': 1000 + i,
                'hostname': 'test-host',
                'port': 5000 + i,
                'gpu_pool': str(i),
                'status': 'idle',
            })
        
        # Get all servers
        workers = registry.get_all_servers()
        
        assert len(workers) == 3
        assert all(w['status'] == 'idle' for w in workers)
    
    @patch('psutil.pid_exists')
    def test_filter_dead_processes(self, mock_pid_exists, temp_registry):
        """Test that dead processes are filtered out."""
        registry = DexScaleSimWorkerRegistry()
        
        # Register workers
        alive_pid = 1001
        dead_pid = 1002
        
        registry.register_server({
            'pid': alive_pid,
            'hostname': 'test-host',
            'port': 5001,
            'status': 'idle',
        })
        
        registry.register_server({
            'pid': dead_pid,
            'hostname': 'test-host',
            'port': 5002,
            'status': 'idle',
        })
        
        # Mock pid_exists
        def pid_check(pid):
            return pid == alive_pid
        
        mock_pid_exists.side_effect = pid_check
        
        # Get servers (should filter dead process)
        workers = registry.get_all_servers()
        
        assert len(workers) == 1
        assert workers[0]['pid'] == alive_pid
    
    @patch('psutil.pid_exists', return_value=True)
    def test_stale_heartbeat_detection(self, mock_pid_exists, temp_registry):
        """Test detection of workers with stale heartbeats."""
        registry = DexScaleSimWorkerRegistry()
        
        # Register worker with old heartbeat
        pid = 1001
        registry.register_server({
            'pid': pid,
            'hostname': 'test-host',
            'port': 5001,
            'status': 'idle',
        })
        
        # Manually set old heartbeat
        registry_file = temp_registry / f"server_{pid}.json"
        import json
        with open(registry_file, 'r') as f:
            worker_data = json.load(f)
        
        worker_data['last_heartbeat'] = time.time() - 120  # 2 minutes ago
        
        with open(registry_file, 'w') as f:
            json.dump(worker_data, f)
        
        # Get servers without stale
        workers = registry.get_all_servers(include_stale=False)
        assert len(workers) == 0  # Should be filtered out
        
        # Get servers with stale
        workers = registry.get_all_servers(include_stale=True)
        assert len(workers) == 1
        assert workers[0]['is_stale'] is True


class TestRegistryCleanup:
    """Test registry cleanup operations."""
    
    @patch('psutil.pid_exists')
    def test_cleanup_stale_entries(self, mock_pid_exists, temp_registry):
        """Test cleanup removes entries for dead processes."""
        registry = DexScaleSimWorkerRegistry()
        
        # Register workers
        registry.register_server({'pid': 1001, 'hostname': 'test', 'status': 'idle'})
        registry.register_server({'pid': 1002, 'hostname': 'test', 'status': 'idle'})
        
        # All processes are dead
        mock_pid_exists.return_value = False
        
        # Trigger cleanup
        registry._cleanup_stale_entries()
        
        # All should be removed
        assert len(list(temp_registry.glob("server_*.json"))) == 0
    
    def test_atomic_write(self, temp_registry):
        """Test that writes are atomic (use temp file)."""
        registry = DexScaleSimWorkerRegistry()
        
        pid = os.getpid()
        registry.register_server({
            'pid': pid,
            'hostname': 'test-host',
            'status': 'idle',
        })
        
        # Check no .tmp files left behind
        tmp_files = list(temp_registry.glob("*.tmp"))
        assert len(tmp_files) == 0
        
        # Check actual file exists
        registry_files = list(temp_registry.glob("server_*.json"))
        assert len(registry_files) == 1


class TestGPUPoolMatching:
    """Test GPU pool matching for worker discovery."""
    
    @patch('psutil.pid_exists', return_value=True)
    def test_gpu_pool_filtering(self, mock_pid_exists, temp_registry):
        """Test filtering workers by GPU pool."""
        registry = DexScaleSimWorkerRegistry()
        
        # Register workers on different GPUs
        for gpu_id in ['0', '1', '2']:
            registry.register_server({
                'pid': 1000 + int(gpu_id),
                'hostname': 'test-host',
                'port': 5000 + int(gpu_id),
                'gpu_pool': gpu_id,
                'status': 'idle',
            })
        
        # Get all workers
        all_workers = registry.get_all_servers()
        assert len(all_workers) == 3
        
        # Filter by GPU pool
        gpu0_workers = [w for w in all_workers if w['gpu_pool'] == '0']
        gpu1_workers = [w for w in all_workers if w['gpu_pool'] == '1']
        
        assert len(gpu0_workers) == 1
        assert len(gpu1_workers) == 1
        assert gpu0_workers[0]['pid'] == 1000
        assert gpu1_workers[0]['pid'] == 1001


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

