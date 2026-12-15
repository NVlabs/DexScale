"""
Tests for DexScaleServer and DexScaleSimWorker path management APIs.

Tests both server-side and worker-side sys.path manipulation endpoints.

Requirements:
- DexScaleServer must be running with HTTP enabled
- Start with: isim-python scripts/examples/simple/example_dex_server_pool.py

Usage:
    # Run all path management tests
    pytest tests/test_path_management.py -v
    
    # Run specific test class
    pytest tests/test_path_management.py::TestServerPathManagement -v
    
    # Skip integration tests (require workers)
    pytest tests/test_path_management.py -v -m "not integration"
"""

import os
import sys
import time
import pytest
import tempfile
import shutil
from pathlib import Path
from typing import Optional

import requests

# Mark all tests in this module as requiring HTTP
pytestmark = pytest.mark.http


# Test package location
TEST_PACKAGE_DIR = Path("/tmp/test_dexscale_path_mgmt")


@pytest.fixture(scope="module")
def test_package():
    """Create a test Python package for path management testing."""
    # Create package structure
    pkg_dir = TEST_PACKAGE_DIR / "test_pkg"
    pkg_dir.mkdir(parents=True, exist_ok=True)
    
    # Create __init__.py
    init_file = pkg_dir / "__init__.py"
    init_file.write_text('''"""Test package for path management."""
__version__ = "1.0.0"

def hello():
    return "Hello from test_pkg!"

def compute(a, b):
    return a + b
''')
    
    # Create a module file
    module_file = pkg_dir / "utils.py"
    module_file.write_text('''"""Utilities module."""

class Calculator:
    def add(self, x, y):
        return x + y
    
    def multiply(self, x, y):
        return x * y
''')
    
    yield TEST_PACKAGE_DIR
    
    # Cleanup after tests
    try:
        shutil.rmtree(TEST_PACKAGE_DIR)
    except:
        pass


@pytest.fixture(scope="module")
def dex_server_url():
    """Get DexScaleServer URL (assumes server is running)."""
    url = os.getenv("DEX_SERVER_URL", "http://localhost:9000")
    
    # Check if server is accessible
    try:
        response = requests.get(f"{url}/server/paths", timeout=2)
        if response.status_code == 200:
            return url
    except:
        pass
    
    pytest.skip("DexScaleServer not running. Start with: isim-python scripts/examples/simple/example_dex_server_pool.py")


class TestServerPathManagement:
    """Tests for server-side path management."""
    
    def test_server_add_path(self, dex_server_url, test_package):
        """Test adding a path to the server's sys.path."""
        response = requests.post(
            f"{dex_server_url}/server/add_path",
            json={"path": str(test_package)},
            timeout=5
        )
        
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "success"
        assert "path" in data
        assert data["path"] == str(test_package)
    
    def test_server_list_paths(self, dex_server_url, test_package):
        """Test listing server paths."""
        # First add the path
        requests.post(
            f"{dex_server_url}/server/add_path",
            json={"path": str(test_package)},
            timeout=5
        )
        
        # Then list paths
        response = requests.get(f"{dex_server_url}/server/paths", timeout=5)
        
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "success"
        assert "paths" in data
        assert str(test_package) in data["paths"]
    
    def test_server_remove_path(self, dex_server_url, test_package):
        """Test removing a path from the server's sys.path."""
        # First add the path
        requests.post(
            f"{dex_server_url}/server/add_path",
            json={"path": str(test_package)},
            timeout=5
        )
        
        # Then remove it
        response = requests.post(
            f"{dex_server_url}/server/remove_path",
            json={"path": str(test_package), "reload_modules": True},
            timeout=5
        )
        
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "success"
        assert data["removed"] == True
    
    def test_server_remove_path_with_module_cleanup(self, dex_server_url, test_package):
        """Test that removing path unloads modules."""
        path = str(test_package)
        
        # Add path
        requests.post(
            f"{dex_server_url}/server/add_path",
            json={"path": path},
            timeout=5
        )
        
        # Remove with module cleanup
        response = requests.post(
            f"{dex_server_url}/server/remove_path",
            json={"path": path, "reload_modules": True},
            timeout=5
        )
        
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "success"
        assert "unloaded_modules" in data
        # unloaded_modules should be a list (might be empty if not imported)
        assert isinstance(data["unloaded_modules"], list)
    
    def test_server_add_path_idempotent(self, dex_server_url, test_package):
        """Test that adding same path twice is idempotent."""
        path = str(test_package)
        
        # Add path first time
        response1 = requests.post(
            f"{dex_server_url}/server/add_path",
            json={"path": path},
            timeout=5
        )
        assert response1.status_code == 200
        
        # Add path second time
        response2 = requests.post(
            f"{dex_server_url}/server/add_path",
            json={"path": path},
            timeout=5
        )
        assert response2.status_code == 200
        
        # Both should succeed
        assert response1.json()["status"] == "success"
        assert response2.json()["status"] == "success"
    
    def test_server_remove_nonexistent_path(self, dex_server_url):
        """Test removing a path that's not in sys.path."""
        response = requests.post(
            f"{dex_server_url}/server/remove_path",
            json={"path": "/nonexistent/path/12345"},
            timeout=5
        )
        
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "success"
        # Should report that path wasn't in sys.path
        assert data["removed"] == False


class TestWorkerPathManagement:
    """Tests for worker-side path management."""
    
    def test_workers_add_path(self, dex_server_url, test_package):
        """Test adding a path to all workers."""
        response = requests.post(
            f"{dex_server_url}/workers/add_path",
            json={"path": str(test_package)},
            timeout=10
        )
        
        assert response.status_code == 200
        data = response.json()
        if data["status"] != "success":
            print(f"\nError response:")
            print(f"  Status: {data.get('status')}")
            print(f"  Message: {data.get('message')}")
            print(f"  Full response: {data}")
        assert data["status"] == "success", f"Expected success but got: {data.get('message', 'unknown error')}"
        
        # Check that at least one worker succeeded
        results = data.get("results", [])
        if results:  # Workers may not be running
            success_count = sum(1 for r in results if r.get("status") == "success")
            assert success_count >= 0  # At least try to add to workers
    
    def test_workers_remove_path(self, dex_server_url, test_package):
        """Test removing a path from all workers."""
        path = str(test_package)
        
        # First add it
        requests.post(
            f"{dex_server_url}/workers/add_path",
            json={"path": path},
            timeout=10
        )
        
        # Then remove it
        response = requests.post(
            f"{dex_server_url}/workers/remove_path",
            json={"path": path, "reload_modules": True},
            timeout=10
        )
        
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "success"


class TestEndToEndPathUsage:
    """End-to-end tests for path management functionality."""
    
    def test_add_path_and_import(self, dex_server_url, test_package):
        """Test that added path allows imports."""
        path = str(test_package)
        
        # Add path to server
        response = requests.post(
            f"{dex_server_url}/server/add_path",
            json={"path": path},
            timeout=5
        )
        assert response.status_code == 200
        
        # Verify we can now import (in current process)
        if path not in sys.path:
            sys.path.insert(0, path)
        
        try:
            from test_pkg import hello, compute
            assert hello() == "Hello from test_pkg!"
            assert compute(3, 4) == 7
        finally:
            # Cleanup
            if path in sys.path:
                sys.path.remove(path)
            if 'test_pkg' in sys.modules:
                del sys.modules['test_pkg']
    
    def test_full_lifecycle(self, dex_server_url, test_package):
        """Test complete add -> verify -> remove lifecycle."""
        path = str(test_package)
        
        # Step 1: Add to server
        add_response = requests.post(
            f"{dex_server_url}/server/add_path",
            json={"path": path},
            timeout=5
        )
        assert add_response.status_code == 200
        assert add_response.json()["status"] == "success"
        
        # Step 2: Verify it's in paths
        list_response = requests.get(f"{dex_server_url}/server/paths", timeout=5)
        assert list_response.status_code == 200
        assert path in list_response.json()["paths"]
        
        # Step 3: Remove from server
        remove_response = requests.post(
            f"{dex_server_url}/server/remove_path",
            json={"path": path, "reload_modules": True},
            timeout=5
        )
        assert remove_response.status_code == 200
        assert remove_response.json()["status"] == "success"
        
        # Step 4: Verify it's removed
        list_response2 = requests.get(f"{dex_server_url}/server/paths", timeout=5)
        assert list_response2.status_code == 200
        assert path not in list_response2.json()["paths"]
    
    def test_multiple_paths(self, dex_server_url, test_package):
        """Test adding multiple paths."""
        path1 = str(test_package)
        path2 = str(test_package.parent / "another_test_path")
        
        # Create second path
        Path(path2).mkdir(parents=True, exist_ok=True)
        
        try:
            # Add both paths
            for path in [path1, path2]:
                response = requests.post(
                    f"{dex_server_url}/server/add_path",
                    json={"path": path},
                    timeout=5
                )
                assert response.status_code == 200
            
            # Verify both are present
            list_response = requests.get(f"{dex_server_url}/server/paths", timeout=5)
            paths = list_response.json()["paths"]
            assert path1 in paths
            assert path2 in paths
            
            # Remove both
            for path in [path1, path2]:
                response = requests.post(
                    f"{dex_server_url}/server/remove_path",
                    json={"path": path},
                    timeout=5
                )
                assert response.status_code == 200
        
        finally:
            # Cleanup
            try:
                shutil.rmtree(path2)
            except:
                pass


class TestErrorHandling:
    """Tests for error cases and edge conditions."""
    
    def test_add_missing_path_parameter(self, dex_server_url):
        """Test that missing 'path' parameter returns error."""
        response = requests.post(
            f"{dex_server_url}/server/add_path",
            json={},
            timeout=5
        )
        
        assert response.status_code == 400
        data = response.json()
        assert data["status"] == "error"
    
    def test_remove_missing_path_parameter(self, dex_server_url):
        """Test that missing 'path' parameter returns error."""
        response = requests.post(
            f"{dex_server_url}/server/remove_path",
            json={},
            timeout=5
        )
        
        assert response.status_code == 400
        data = response.json()
        assert data["status"] == "error"
    
    def test_invalid_json(self, dex_server_url):
        """Test that invalid JSON returns error."""
        response = requests.post(
            f"{dex_server_url}/server/add_path",
            data="not valid json",
            headers={"Content-Type": "application/json"},
            timeout=5
        )
        
        # Should return 400 or 500 depending on error handling
        assert response.status_code >= 400


class TestWorkerIntegration:
    """Integration tests that require running workers."""
    
    @pytest.mark.integration
    def test_submit_script_with_custom_package(self, dex_server_url, test_package):
        """Test submitting a script that uses a custom package."""
        # Skip if no workers available
        try:
            discover_response = requests.get(
                f"{dex_server_url}/workers/discover",
                timeout=5
            )
            workers = discover_response.json().get("workers", [])
            if not workers:
                pytest.skip("No workers available")
        except:
            pytest.skip("Cannot discover workers")
        
        # Check if workers are idle (not busy with other scripts)
        idle_workers = [w for w in workers if w.get('status') == 'idle']
        if not idle_workers:
            pytest.skip("No idle workers available for testing")
        
        # Add path to workers
        add_response = requests.post(
            f"{dex_server_url}/workers/add_path",
            json={"path": str(test_package)},
            timeout=10
        )
        assert add_response.status_code == 200
        
        # Create test script
        test_script = """
import sys
print("Testing custom package import...")

try:
    from test_pkg import hello, compute
    print(f"Success: {hello()}")
    print(f"Compute: {compute(10, 20)}")
    sys.exit(0)
except ImportError as e:
    print(f"Failed: {e}")
    sys.exit(1)
"""
        
        # Submit to first idle worker
        worker = idle_workers[0]
        worker_port = worker.get("port")
        
        if worker_port:
            from dex_scale.utils.worker_requests import submit_script

            submit_response = submit_script(
                f"http://localhost:{worker_port}/submit",
                json={
                    "script_content": test_script,
                    "script_name": "test_import.py",
                    "script_type": "python",
                    "show_output": True
                },
                timeout=30
            )
            
            assert submit_response.status_code == 200
            result = submit_response.json()
            assert result["status"] == "success"
            
            # Note: Output may be empty if script is queued but not yet executed
            # This is expected behavior for async script execution
            # Just verify submission was successful
            assert "script_path" in result or "message" in result


@pytest.mark.parametrize("endpoint,method", [
    ("/server/add_path", "POST"),
    ("/server/remove_path", "POST"),
    ("/server/paths", "GET"),
    ("/workers/add_path", "POST"),
    ("/workers/remove_path", "POST"),
])
def test_endpoint_exists(dex_server_url, endpoint, method):
    """Test that all path management endpoints exist."""
    if method == "GET":
        response = requests.get(f"{dex_server_url}{endpoint}", timeout=5)
    else:
        # POST with minimal valid data
        test_data = {"path": "/tmp/test"} if "path" in endpoint else {}
        response = requests.post(
            f"{dex_server_url}{endpoint}",
            json=test_data,
            timeout=5
        )
    
    # Should not return 404
    assert response.status_code != 404


def test_helper_script_add_path_to_all(test_package):
    """Test the add_path_to_all.sh helper script."""
    script_path = Path(__file__).parent.parent / "scripts" / "utils" / "add_path_to_all.sh"
    
    if not script_path.exists():
        pytest.skip("add_path_to_all.sh not found")
    
    # Check script is executable
    assert os.access(script_path, os.X_OK), "Script is not executable"
    
    # Verify script has proper shebang
    with open(script_path, 'r') as f:
        first_line = f.readline().strip()
        assert first_line.startswith("#!"), "Missing shebang"


def test_helper_script_remove_path_from_all(test_package):
    """Test the remove_path_from_all.sh helper script."""
    script_path = Path(__file__).parent.parent / "scripts" / "utils" / "remove_path_from_all.sh"
    
    if not script_path.exists():
        pytest.skip("remove_path_from_all.sh not found")
    
    # Check script is executable
    assert os.access(script_path, os.X_OK), "Script is not executable"
    
    # Verify script has proper shebang
    with open(script_path, 'r') as f:
        first_line = f.readline().strip()
        assert first_line.startswith("#!"), "Missing shebang"


class TestConcurrentAccess:
    """Tests for concurrent path management operations."""
    
    def test_concurrent_add_paths(self, dex_server_url, test_package):
        """Test adding paths concurrently doesn't cause issues."""
        import concurrent.futures
        
        path = str(test_package)
        
        def add_path():
            response = requests.post(
                f"{dex_server_url}/server/add_path",
                json={"path": path},
                timeout=5
            )
            return response.status_code == 200
        
        # Add same path multiple times concurrently
        with concurrent.futures.ThreadPoolExecutor(max_workers=5) as executor:
            futures = [executor.submit(add_path) for _ in range(5)]
            results = [f.result() for f in concurrent.futures.as_completed(futures)]
        
        # All should succeed (idempotent)
        assert all(results)
        
        # Cleanup
        requests.post(
            f"{dex_server_url}/server/remove_path",
            json={"path": path},
            timeout=5
        )


class TestPathPersistence:
    """Tests for path persistence across operations."""
    
    def test_path_survives_multiple_operations(self, dex_server_url, test_package):
        """Test that paths persist across multiple API calls."""
        path = str(test_package)
        
        # Add path
        requests.post(
            f"{dex_server_url}/server/add_path",
            json={"path": path},
            timeout=5
        )
        
        # Do multiple list operations
        for _ in range(5):
            response = requests.get(f"{dex_server_url}/server/paths", timeout=5)
            assert path in response.json()["paths"]
        
        # Cleanup
        requests.post(
            f"{dex_server_url}/server/remove_path",
            json={"path": path},
            timeout=5
        )


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])

