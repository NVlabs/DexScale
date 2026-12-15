# Copyright (c) 2025, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# This work is made available under the NVIDIA License. See the LICENSE file in the
# repository root for its terms.

"""Tests for DexScaleClient HTTP wrapper."""

from unittest.mock import Mock, patch

import pytest

try:
    import requests
    from dex_scale.cluster.client import DexScaleClient, DexScaleClientError
except ImportError:
    pytest.skip("pydantic or requests not installed", allow_module_level=True)


@pytest.fixture
def client():
    return DexScaleClient("localhost:9000", timeout=5)


@pytest.fixture
def mock_response():
    """Create a mock successful HTTP response."""
    resp = Mock()
    resp.status_code = 200
    resp.json.return_value = {"status": "success"}
    resp.raise_for_status = Mock()
    return resp


class TestGetEndpoints:
    @patch("requests.get")
    def test_health(self, mock_get, client, mock_response):
        mock_get.return_value = mock_response
        result = client.health()
        mock_get.assert_called_once_with("http://localhost:9000/health", timeout=5)
        assert result["status"] == "success"

    @patch("requests.get")
    def test_server_state(self, mock_get, client, mock_response):
        mock_get.return_value = mock_response
        client.server_state()
        mock_get.assert_called_once_with("http://localhost:9000/server/state", timeout=5)

    @patch("requests.get")
    def test_pool_status(self, mock_get, client, mock_response):
        mock_get.return_value = mock_response
        client.pool_status()
        mock_get.assert_called_once_with("http://localhost:9000/pool/status", timeout=5)

    @patch("requests.get")
    def test_list_scripts(self, mock_get, client, mock_response):
        mock_get.return_value = mock_response
        client.list_scripts()
        mock_get.assert_called_once_with("http://localhost:9000/scripts", timeout=5)

    @patch("requests.get")
    def test_script_status(self, mock_get, client, mock_response):
        mock_get.return_value = mock_response
        client.script_status("my_script")
        mock_get.assert_called_once_with("http://localhost:9000/scripts/my_script", timeout=5)


class TestPostEndpoints:
    @patch("requests.post")
    def test_run_script(self, mock_post, client, mock_response):
        mock_post.return_value = mock_response
        client.run_script("train.py", args=["--lr", "0.001"], name="train")
        call_args = mock_post.call_args
        payload = call_args.kwargs["json"]
        assert payload["script_path"] == "train.py"
        assert payload["args"] == ["--lr", "0.001"]
        assert payload["name"] == "train"
        assert "shell" not in payload

    @patch("requests.post")
    def test_run_script_shell_detection(self, mock_post, client, mock_response):
        mock_post.return_value = mock_response
        client.run_script("setup.sh")
        payload = mock_post.call_args.kwargs["json"]
        assert payload["shell"] is True

    @pytest.mark.parametrize("name", ["osmo_dataset_ds_0", None])
    @patch("requests.delete")
    @patch("requests.post", side_effect=KeyboardInterrupt)
    def test_interrupted_submission_reports_unknown_acceptance(self, mock_post, mock_delete, client, capsys, name):
        with pytest.raises(KeyboardInterrupt):
            client.run_script("download.py", name=name)
        output = capsys.readouterr().out
        assert "acceptance is unknown" in output
        command = f"dex_scale logs {name}" if name else "dex_scale status"
        assert f"{command} --servers localhost:9000" in output
        mock_post.assert_called_once()
        mock_delete.assert_not_called()

    @patch("requests.post")
    def test_kill_all_scripts(self, mock_post, client, mock_response):
        mock_post.return_value = mock_response
        client.kill_all_scripts()
        mock_post.assert_called_once_with(
            "http://localhost:9000/scripts/kill-all",
            json=None,
            timeout=5,
        )

    @patch("requests.post")
    def test_add_path(self, mock_post, client, mock_response):
        mock_post.return_value = mock_response
        client.add_path("/workspace/dex")
        payload = mock_post.call_args.kwargs["json"]
        assert payload == {"path": "/workspace/dex"}

    @patch("requests.post")
    def test_remove_path_with_reload(self, mock_post, client, mock_response):
        mock_post.return_value = mock_response
        client.remove_path("/workspace/dex", reload_modules=True)
        payload = mock_post.call_args.kwargs["json"]
        assert payload == {"path": "/workspace/dex", "reload_modules": True}

    @patch("requests.post")
    def test_workers_add_path(self, mock_post, client, mock_response):
        mock_response.json.return_value = {"status": "success", "results": [
            {"status": "success", "response": {"status": "success"}}]}
        mock_post.return_value = mock_response
        client.workers_add_path("/workspace/dex")
        assert "/workers/add_path" in mock_post.call_args.args[0]


class TestDeleteEndpoints:
    @patch("requests.delete")
    def test_stop_script(self, mock_delete, client, mock_response):
        mock_delete.return_value = mock_response
        client.stop_script("train_rank0")
        mock_delete.assert_called_once_with(
            "http://localhost:9000/scripts/train_rank0", timeout=5
        )


class TestErrorHandling:
    @patch("requests.get")
    def test_connection_error(self, mock_get, client):
        mock_get.side_effect = requests.ConnectionError("refused")
        with pytest.raises(DexScaleClientError, match="Connection refused"):
            client.health()

    @patch("requests.get")
    def test_timeout_error(self, mock_get, client):
        mock_get.side_effect = requests.Timeout("timed out")
        with pytest.raises(DexScaleClientError, match="timed out"):
            client.health()

    @patch("requests.get")
    def test_http_error(self, mock_get, client):
        resp = Mock()
        resp.status_code = 500
        http_err = requests.HTTPError(response=resp)
        resp.raise_for_status.side_effect = http_err
        mock_get.return_value = resp
        with pytest.raises(DexScaleClientError) as exc_info:
            client.health()
        assert exc_info.value.status_code == 500

    @patch("requests.get")
    def test_malformed_reply_is_a_client_error(self, mock_get, client):
        resp = Mock()
        resp.raise_for_status = Mock()
        resp.json.side_effect = requests.JSONDecodeError("Expecting value", "<html>proxy</html>", 0)
        mock_get.return_value = resp
        with pytest.raises(DexScaleClientError, match="Malformed reply"):
            client.script_status("train")

    @pytest.mark.parametrize(
        ("verb", "call"),
        [
            ("get", lambda c: c.health()),
            ("post", lambda c: c.add_path("/workspace/repo")),
            ("delete", lambda c: c.stop_script("train")),
        ],
    )
    @pytest.mark.parametrize("error", [requests.exceptions.ChunkedEncodingError, requests.TooManyRedirects])
    def test_any_other_request_failure_is_a_client_error(self, client, verb, call, error):
        with patch(f"requests.{verb}", side_effect=error("body cut off")):
            with pytest.raises(DexScaleClientError, match=r"^\[localhost:9000\] Request failed: body cut off$"):
                call(client)

    def test_error_includes_server(self):
        err = DexScaleClientError("something failed", "localhost:9000", 500)
        assert "localhost:9000" in str(err)
        assert err.server == "localhost:9000"
        assert err.status_code == 500


class TestRepr:
    def test_repr(self, client):
        assert repr(client) == "DexScaleClient('localhost:9000')"


class TestDiscoverIp:
    """Master-IP discovery for DDP launches.

    Rendezvous setup for multi-rank training needs a stable address
    every rank can reach rank 0 at. There are two regimes:

    * OSMO-port-forwarded server: ``localhost:<port>`` is a tunnel to
      a remote pod. Ask the pod for its OSMO-internal IP via
      ``osmo workflow exec ... hostname -i``.

    * Truly local server: dex_servers are real processes on this very
      host (e.g. local multi-GPU smoke run). ``127.0.0.1`` is the
      answer; no OSMO involved.

    The bug these tests pin: prior to this fix, the second regime
    raised ``DexScaleClientError("No OSMO workflow for port N")``, breaking
    ``dex_scale launch`` for any pure-local 2-GPU run. The launcher
    sees two localhost ports with no entry in
    ``osmo_dex_servers.json`` and gives up.
    """

    @patch("dex_scale.cluster.client._run_under_pty")
    def test_osmo_port_uses_osmo_exec(self, mock_exec, tmp_path, monkeypatch):
        monkeypatch.setattr("dex_scale.cluster.client._live_osmo_forward", lambda port: ("dex_server_run-3", "run-dex-server"))
        """Port present in osmo config → ask OSMO for the pod IP."""
        cfg = tmp_path / "osmo_dex_servers.json"
        cfg.write_text(
            '{"dex_servers": [{"local_port": 8002, '
            '"workflow_name": "dex_server_run-3", '
            '"task_name": "run-dex-server"}]}'
        )
        mock_exec.return_value = (0, b"192.0.2.72\n")
        client = DexScaleClient("localhost:8002", timeout=5)

        ip = client.discover_ip()

        assert ip == "192.0.2.72"
        mock_exec.assert_called_once()
        # The live tunnel identifies the workflow to query.
        argv = mock_exec.call_args[0][0]
        assert "dex_server_run-3" in argv
        assert "hostname -i" in argv

    def test_local_port_with_no_osmo_entry_falls_back_to_loopback(self, tmp_path):
        """Port missing from osmo config but server is localhost →
        return ``127.0.0.1`` (local multi-GPU rendezvous).

        This is the regression case for pure-local 2-GPU launches.
        The launcher should NOT need OSMO to discover master IP when
        both ranks are on this very host.
        """
        cfg = tmp_path / "osmo_dex_servers.json"
        cfg.write_text('{"dex_servers": []}')  # no entries
        # IPv4 + ``localhost`` cover the dex_scale CLI's actual input
        # format (``host:port`` strings produced by ``--servers …`` and
        # by the local-discovery code paths). Bracket-wrapped IPv6 like
        # ``[::1]:9000`` would need a different parser; the launcher
        # doesn't produce that today.
        for host in ("localhost", "127.0.0.1"):
            client = DexScaleClient(f"{host}:9000", timeout=5)
            assert client.discover_ip() == "127.0.0.1", (
                f"host {host!r} should resolve to 127.0.0.1 when no "
                f"OSMO mapping is present"
            )

    def test_missing_osmo_config_file_still_works_for_local(self, tmp_path):
        """If ``osmo_dex_servers.json`` doesn't exist at all, local
        servers must still resolve. dex_scale can be used purely
        locally without an OSMO config file ever being created.
        """
        client = DexScaleClient("localhost:9000", timeout=5)
        assert client.discover_ip() == "127.0.0.1"

    def test_remote_host_with_no_osmo_entry_resolves_to_itself(self, tmp_path):
        """Server points at a concrete non-local host with no OSMO
        mapping → there's no forwarding indirection, so the server
        address IS the rendezvous address. This is the in-cluster
        launch case (multi-node CI: the lead pod launches with raw
        peer pod IPs).
        """
        cfg = tmp_path / "osmo_dex_servers.json"
        cfg.write_text('{"dex_servers": []}')
        client = DexScaleClient("192.168.1.42:9000", timeout=5)
        assert client.discover_ip() == "192.168.1.42"

    @patch("dex_scale.cluster.client._run_under_pty")
    def test_osmo_exec_returning_empty_raises(self, mock_exec, tmp_path, monkeypatch):
        monkeypatch.setattr("dex_scale.cluster.client._live_osmo_forward", lambda port: ("wf", "t"))
        """OSMO returns an empty IP — that's a misconfigured pod;
        surface it loudly rather than handing a blank string to torchrun.
        """
        cfg = tmp_path / "osmo_dex_servers.json"
        cfg.write_text(
            '{"dex_servers": [{"local_port": 8002, '
            '"workflow_name": "wf", "task_name": "t"}]}'
        )
        mock_exec.return_value = (0, b"\n")
        client = DexScaleClient("localhost:8002", timeout=5)
        with pytest.raises(DexScaleClientError) as ei:
            client.discover_ip()
        assert "Empty IP" in str(ei.value)


class TestErrorPayload:
    """HTTP error bodies must survive into DexScaleClientError.payload — the
    launch claim-gate reads the per-GPU ``unavailable`` map from a 409."""

    def _error_response(self, status_code):
        resp = Mock()
        resp.status_code = status_code
        resp.raise_for_status.side_effect = requests.HTTPError(response=resp)
        return resp

    @patch("requests.post")
    def test_http_error_carries_json_payload(self, mock_post, client):
        resp = self._error_response(409)
        resp.json.return_value = {"unavailable": {"0": "not_ready"}}
        mock_post.return_value = resp
        with pytest.raises(DexScaleClientError) as exc:
            client.claim_workers([0], "job")
        assert exc.value.status_code == 409
        assert exc.value.payload["unavailable"] == {"0": "not_ready"}

    @patch("requests.post")
    def test_http_error_non_json_body_gives_empty_payload(self, mock_post, client):
        resp = self._error_response(500)
        resp.json.side_effect = ValueError("not json")
        mock_post.return_value = resp
        with pytest.raises(DexScaleClientError) as exc:
            client.claim_workers([0], "job")
        assert exc.value.payload == {}


def test_discover_ip_prefers_live_forward_over_stale_registry(tmp_path, monkeypatch):
    registry = tmp_path / "servers.json"
    registry.write_text('{"dex_servers":[{"local_port":8004,"workflow_name":"multi-56","task_name":"old"}]}')
    monkeypatch.setattr("dex_scale.cluster.client._live_osmo_forward", lambda port: ("multi-76", "dex-server_0"), raising=False)
    with patch("dex_scale.cluster.client._run_under_pty", return_value=(0, b"10.2.3.4")) as execute:
        assert DexScaleClient("localhost:8004").discover_ip() == "10.2.3.4"
    assert execute.call_args.args[0][3:5] == ["multi-76", "dex-server_0"]


@pytest.mark.parametrize("port_args", [["--port", "8004:9000"], ["--port=8004:9000"]])
def test_live_forward_requires_listener_ownership(monkeypatch, port_args):
    from types import SimpleNamespace

    from dex_scale.cluster.client import _live_osmo_forward

    stale = Mock()
    stale.info = {"cmdline": ["/bin/osmo", "workflow", "port-forward", *port_args, "multi-56", "old"]}
    stale.children.return_value = []
    stale.net_connections.return_value = []
    live = Mock()
    live.info = {"cmdline": ["python", "/bin/osmo", "workflow", "port-forward", "multi-76", "task-0", *port_args]}
    child = Mock()
    child.net_connections.return_value = [SimpleNamespace(status="LISTEN", laddr=SimpleNamespace(port=8004))]
    live.children.return_value = [child]
    live.net_connections.return_value = []
    monkeypatch.setattr("dex_scale.cluster.client.psutil.process_iter", lambda attrs: [stale, live])
    assert _live_osmo_forward(8004) == ("multi-76", "task-0")
    assert _live_osmo_forward(8005) is None


def test_remote_host_ignores_local_registry_and_tunnels(tmp_path, monkeypatch):
    registry = tmp_path / "servers.json"
    registry.write_text('{"dex_servers":[{"local_port":8004,"workflow_name":"dead","task_name":"old"}]}')
    monkeypatch.setattr("dex_scale.cluster.client._live_osmo_forward", Mock(side_effect=AssertionError))
    assert DexScaleClient("10.2.3.4:8004").discover_ip() == "10.2.3.4"


def test_unverifiable_forward_fails_instead_of_using_registry(monkeypatch):
    monkeypatch.setattr("dex_scale.cluster.client._live_osmo_forward",
                        Mock(side_effect=RuntimeError("Cannot verify OSMO listener ownership")))
    with pytest.raises(DexScaleClientError, match="Cannot verify"):
        DexScaleClient("localhost:8004").discover_ip()


def test_stale_registry_does_not_redirect_real_local_server(tmp_path, monkeypatch):
    registry = tmp_path / "servers.json"
    registry.write_text('{"dex_servers":[{"local_port":8004,"workflow_name":"dead","task_name":"old"}]}')
    monkeypatch.setattr("dex_scale.cluster.client._live_osmo_forward", lambda port: None)
    with patch("dex_scale.cluster.client._run_under_pty") as execute:
        assert DexScaleClient("localhost:8004").discover_ip() == "127.0.0.1"
    execute.assert_not_called()


@pytest.mark.parametrize("method", ["workers_add_path", "workers_remove_path"])
@pytest.mark.parametrize("payload", [
    {"status": "success", "results": [{"worker_pid": 1, "status": "success", "response": {"status": "success"}},
                                      {"worker_pid": 2, "status": "error", "message": "timeout"}]},
    {"status": "success", "results": [{"worker_pid": 1, "status": "success", "response": {"status": "error"}}]},
    {"status": "success", "results": []},
    {"status": "error", "message": "no workers"},
])
def test_worker_path_partial_failure_is_not_success(client, monkeypatch, method, payload):
    monkeypatch.setattr(client, "_post", lambda *args, **kwargs: payload)
    with pytest.raises(DexScaleClientError, match="worker"):
        getattr(client, method)("/workspace/repo")


@pytest.mark.parametrize("method", ["add_path", "remove_path"])
@patch("requests.post")
def test_server_path_error_body_is_not_success(mock_post, client, mock_response, method):
    mock_response.json.return_value = {"status": "error", "message": "path refresh failed"}
    mock_post.return_value = mock_response
    with pytest.raises(DexScaleClientError, match="path refresh failed"):
        getattr(client, method)("/workspace/repo")
