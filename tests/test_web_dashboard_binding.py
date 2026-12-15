"""Control endpoints stay on loopback unless their operator opts into a network bind."""

from unittest.mock import Mock

import pytest

from dex_scale.cli import main
from dex_scale.cluster.commands import web_dashboard


@pytest.mark.parametrize("host", [None, "0.0.0.0", "192.0.2.10"])
def test_dashboard_cli_binds_only_the_selected_interface(monkeypatch, capsys, host):
    app = Mock()
    monkeypatch.setattr(web_dashboard, "create_web_dashboard_app", lambda *a, **kw: app)
    args = ["dashboard", "--web", "--servers", "localhost:9000", "--port", "8123"]
    if host is not None:
        args += ["--host", host]

    main(args)

    expected = host or "127.0.0.1"
    app.run.assert_called_once_with(host=expected, port=8123, debug=False)
    url_host = "127.0.0.1" if expected == "0.0.0.0" else expected
    assert f"http://{url_host}:8123" in capsys.readouterr().out


def test_embedded_dashboard_defaults_to_loopback(monkeypatch):
    app = Mock()
    monkeypatch.setattr(web_dashboard, "create_web_dashboard_app", lambda *a, **kw: app)

    web_dashboard.run_web_dashboard(["localhost:9000"])

    app.run.assert_called_once_with(host="127.0.0.1", port=8080, debug=False)


@pytest.mark.parametrize("host", ["0.0.0.0", "::", "192.0.2.10", "dashboard.example"])
def test_network_bind_warns_before_start(monkeypatch, capsys, host):
    def run(**kwargs):
        assert "unauthenticated control" in capsys.readouterr().err

    app = Mock(run=run)
    monkeypatch.setattr(web_dashboard, "create_web_dashboard_app", lambda *a, **kw: app)
    web_dashboard.run_web_dashboard([], host=host)


@pytest.mark.parametrize("host", ["127.0.0.1", "127.0.0.2", "::1", "localhost"])
def test_loopback_does_not_warn(monkeypatch, capsys, host):
    monkeypatch.setattr(web_dashboard, "create_web_dashboard_app", lambda *a, **kw: Mock())
    web_dashboard.run_web_dashboard([], host=host)
    assert not capsys.readouterr().err


def test_ipv6_wildcard_prints_a_local_url(monkeypatch, capsys):
    app = Mock()
    monkeypatch.setattr(web_dashboard, "create_web_dashboard_app", lambda *a, **kw: app)
    web_dashboard.run_web_dashboard([], host="::")
    assert "http://[::1]:8080" in capsys.readouterr().out
    app.run.assert_called_once_with(host="::", port=8080, debug=False)


def test_host_requires_web_before_server_discovery(monkeypatch, capsys):
    discover = Mock(side_effect=AssertionError("must validate flags before discovery"))
    monkeypatch.setattr("dex_scale.cli.discover_servers", discover)
    with pytest.raises(SystemExit) as exc:
        main(["dashboard", "--host", "127.0.0.1"])
    assert exc.value.code != 0
    assert "--host" in capsys.readouterr().out
    discover.assert_not_called()
