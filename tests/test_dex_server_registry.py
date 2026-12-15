# Copyright (c) 2025, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# This work is made available under the NVIDIA License. See the LICENSE file in the
# repository root for its terms.

"""Tests for DexScaleServerRegistry (file-based server discovery)."""

import json
import os
import time
from unittest.mock import Mock, patch

import pytest

from dex_scale.server import server_registry


@pytest.fixture(autouse=True)
def isolated_registry(tmp_path):
    """Redirect registry to tmp_path for test isolation."""
    reg_dir = tmp_path / "dex_servers"
    with patch.object(server_registry, "REGISTRY_DIR", reg_dir):
        yield reg_dir


class TestRegister:
    def test_creates_file(self, isolated_registry):
        path = server_registry.register(port=9000, pid=12345)
        assert path.exists()
        assert path.name == "dex_server_12345.json"

    def test_file_content(self, isolated_registry):
        path = server_registry.register(port=9000, pid=12345)
        data = json.loads(path.read_text())
        assert data["pid"] == 12345
        assert data["port"] == 9000
        assert data["host"] == "localhost"
        assert "registered_at" in data
        assert "last_heartbeat" in data

    def test_metadata_included(self, isolated_registry):
        path = server_registry.register(
            port=9000, pid=12345, metadata={"gpus": 4}
        )
        data = json.loads(path.read_text())
        assert data["gpus"] == 4

    def test_creates_directory(self, isolated_registry):
        assert not isolated_registry.exists()
        server_registry.register(port=9000, pid=12345)
        assert isolated_registry.exists()


class TestUnregister:
    def test_removes_file(self, isolated_registry):
        path = server_registry.register(port=9000, pid=12345)
        assert path.exists()
        server_registry.unregister(pid=12345)
        assert not path.exists()

    def test_missing_file_no_error(self, isolated_registry):
        # Should not raise even if file doesn't exist
        server_registry.unregister(pid=99999)


class TestHeartbeat:
    def test_updates_timestamp(self, isolated_registry):
        path = server_registry.register(port=9000, pid=12345)
        original = json.loads(path.read_text())["last_heartbeat"]

        time.sleep(0.05)
        server_registry.heartbeat(pid=12345)

        updated = json.loads(path.read_text())["last_heartbeat"]
        assert updated > original

    def test_missing_file_no_error(self, isolated_registry):
        server_registry.heartbeat(pid=99999)


class TestDiscover:
    def test_finds_registered_server(self, isolated_registry):
        mock_sock = Mock()
        with patch("os.kill"), \
             patch("socket.socket", return_value=mock_sock):
            server_registry.register(port=9000, pid=os.getpid())
            servers = server_registry.discover()
            assert len(servers) == 1
            assert servers[0]["port"] == 9000
            assert servers[0]["address"] == "localhost:9000"

    def test_multiple_servers(self, isolated_registry):
        mock_sock = Mock()
        with patch("os.kill"), \
             patch("socket.socket", return_value=mock_sock):
            server_registry.register(port=9000, pid=os.getpid())
            # Simulate a second server with different PID
            entry = {
                "pid": os.getpid() + 1,
                "port": 9001,
                "host": "localhost",
                "last_heartbeat": time.time(),
            }
            reg_file = isolated_registry / f"dex_server_{os.getpid() + 1}.json"
            isolated_registry.mkdir(parents=True, exist_ok=True)
            reg_file.write_text(json.dumps(entry))

            servers = server_registry.discover()
            assert len(servers) == 2
            ports = {s["port"] for s in servers}
            assert ports == {9000, 9001}

    def test_skips_dead_process(self, isolated_registry):
        isolated_registry.mkdir(parents=True, exist_ok=True)
        # Write a registry file for a dead PID
        entry = {
            "pid": 999999,
            "port": 9000,
            "host": "localhost",
            "last_heartbeat": time.time(),
        }
        reg_file = isolated_registry / "dex_server_999999.json"
        reg_file.write_text(json.dumps(entry))

        # os.kill(999999, 0) will raise OSError for non-existent PID
        servers = server_registry.discover()
        assert len(servers) == 0
        # File should be cleaned up
        assert not reg_file.exists()

    def test_skips_when_port_not_listening(self, isolated_registry):
        """Entry with alive PID but port not listening is filtered out."""
        isolated_registry.mkdir(parents=True, exist_ok=True)
        entry = {
            "pid": os.getpid(),
            "port": 9000,
            "host": "localhost",
            "last_heartbeat": time.time() - 300,
        }
        reg_file = isolated_registry / f"dex_server_{os.getpid()}.json"
        reg_file.write_text(json.dumps(entry))

        mock_sock = Mock()
        mock_sock.connect.side_effect = ConnectionRefusedError
        with patch("os.kill"), \
             patch("socket.socket", return_value=mock_sock):
            servers = server_registry.discover()
            assert len(servers) == 0

    def test_empty_directory(self, isolated_registry):
        isolated_registry.mkdir(parents=True, exist_ok=True)
        servers = server_registry.discover()
        assert servers == []

    def test_missing_directory(self, isolated_registry):
        # isolated_registry doesn't exist yet
        servers = server_registry.discover()
        assert servers == []
