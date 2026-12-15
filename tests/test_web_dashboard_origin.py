"""Browser requests from another origin cannot operate dashboard controls."""

from unittest.mock import Mock

import pytest

from dex_scale.cluster.commands import web_dashboard


@pytest.fixture
def control(monkeypatch):
    consolidate = Mock(return_value={"ok": True})
    monkeypatch.setattr("dex_scale.cluster.commands.osmo.run_osmo_consolidate", consolidate)
    monkeypatch.setattr(web_dashboard, "_load_osmo_port_to_workflow", lambda: {})
    return web_dashboard.create_web_dashboard_app([]).test_client(), consolidate


@pytest.mark.parametrize(
    "origin",
    [
        "https://elsewhere.example",
        "http://localhost:8081",
        "https://localhost:8080",
        "null",
        "http://[",
        "http://localhost:bad",
        "http://localhost:0",
    ],
)
def test_foreign_origin_cannot_consolidate(control, origin):
    client, consolidate = control
    response = client.post("/api/osmo/consolidate", base_url="http://localhost:8080", headers={"Origin": origin})
    assert response.status_code == 403
    consolidate.assert_not_called()


@pytest.mark.parametrize(
    "base_url,origin",
    [
        ("http://localhost:8080", "http://localhost:8080"),
        ("http://localhost", "http://localhost:80"),
        ("http://[::1]:8080", "http://[::1]:8080"),
    ],
)
def test_same_origin_controls_remain_available(control, base_url, origin):
    client, consolidate = control
    assert client.post("/api/osmo/consolidate", base_url=base_url, headers={"Origin": origin}).status_code == 200
    consolidate.assert_called_once_with()


@pytest.mark.parametrize("site", ["cross-site", "same-site"])
def test_cross_site_fetch_without_origin_cannot_consolidate(control, site):
    client, consolidate = control
    assert client.post("/api/osmo/consolidate", headers={"Sec-Fetch-Site": site}).status_code == 403
    consolidate.assert_not_called()


def test_non_browser_clients_remain_available(control):
    client, consolidate = control
    assert client.post("/api/osmo/consolidate").status_code == 200
    consolidate.assert_called_once_with()


def test_read_only_request_is_not_a_control_operation(control):
    client, consolidate = control
    assert client.get("/api/config", headers={"Origin": "https://elsewhere.example"}).status_code == 200
    consolidate.assert_not_called()


@pytest.mark.parametrize("method", ["get", "post"])
def test_untrusted_host_is_rejected_even_with_matching_origin(control, method):
    client, consolidate = control
    response = getattr(client, method)(
        "/api/osmo/consolidate",
        base_url="http://attacker.example:8080",
        headers={"Origin": "http://attacker.example:8080", "Sec-Fetch-Site": "same-origin"},
    )
    assert response.status_code == 403
    consolidate.assert_not_called()


@pytest.mark.parametrize("host", ["192.0.2.10", "dashboard.example", "2001:db8::1"])
def test_explicit_bind_address_is_trusted(monkeypatch, host):
    monkeypatch.setattr(web_dashboard, "_load_osmo_port_to_workflow", lambda: {})
    client = web_dashboard.create_web_dashboard_app([], host=host).test_client()
    url_host = f"[{host}]" if ":" in host else host
    assert client.get("/api/config", base_url=f"http://{url_host}:8080").status_code == 200


@pytest.mark.parametrize("host", ["0.0.0.0", "::"])
def test_wildcard_bind_does_not_trust_arbitrary_hosts(monkeypatch, host):
    monkeypatch.setattr(web_dashboard, "_load_osmo_port_to_workflow", lambda: {})
    client = web_dashboard.create_web_dashboard_app([], host=host).test_client()
    assert client.get("/api/config", base_url="http://attacker.example:8080").status_code == 403
    assert client.get("/api/config", base_url="http://localhost:8080").status_code == 200
