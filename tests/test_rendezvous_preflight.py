import socket

import pytest


def test_probe_proves_address_and_token_before_learner_starts():
    from dex_scale.utils.rendezvous_probe import RendezvousProbe, probe_rendezvous
    with RendezvousProbe(0) as listener:
        probe_rendezvous('127.0.0.1', listener.port, listener.token)
        with pytest.raises(RuntimeError, match='identity'):
            probe_rendezvous('127.0.0.1', listener.port, 'wrong')
    with pytest.raises(OSError):
        probe_rendezvous('127.0.0.1', listener.port, listener.token)


def test_probe_does_not_take_over_an_occupied_port():
    from dex_scale.utils.rendezvous_probe import RendezvousProbe
    with socket.create_server(('127.0.0.1', 0)) as occupied:
        with pytest.raises(OSError):
            RendezvousProbe(occupied.getsockname()[1])


def test_failed_node_probe_closes_master_and_preserves_error(monkeypatch):
    from unittest.mock import Mock

    from dex_scale.cluster.client import DexScaleClientError
    from dex_scale.cluster.commands import launch

    master = Mock()
    master.network_preflight.side_effect = [{'token': 'identity', 'port': 8910}, DexScaleClientError('cleanup failed', 'master')]
    peer = Mock()
    peer.network_preflight.side_effect = DexScaleClientError('unreachable master', 'peer')
    monkeypatch.setattr(launch, 'DexScaleClient', Mock(side_effect=[master, peer]))
    with pytest.raises(DexScaleClientError, match='unreachable master'):
        launch.validate_rendezvous(['peer'], 'master', 8910)
    master.network_preflight.assert_called_with('close', token='identity')


def test_old_server_preflight_names_required_upgrade(monkeypatch):
    from unittest.mock import Mock

    from dex_scale.cluster.client import DexScaleClient, DexScaleClientError

    client = DexScaleClient('old-pod:9000')
    monkeypatch.setattr(client, '_post', Mock(side_effect=DexScaleClientError('404', client.server, 404)))
    with pytest.raises(DexScaleClientError, match='restart.*DexScaleServer'):
        client.network_preflight('listen', port=8910)


def test_automatic_preflight_returns_one_selected_port_for_all_nodes(monkeypatch):
    from unittest.mock import Mock

    from dex_scale.cluster.commands import launch

    clients = {name: Mock() for name in ('master', 'peer')}
    clients['master'].network_preflight.return_value = {'token': 'identity', 'port': 32123}
    monkeypatch.setattr(launch, 'DexScaleClient', lambda server, **kwargs: clients[server])
    assert launch.validate_rendezvous(['master', 'peer'], '10.0.0.1', 0) == 32123
    clients['master'].network_preflight.assert_any_call('listen', port=0)
    for client in clients.values():
        client.network_preflight.assert_any_call('probe', host='10.0.0.1', port=32123, token='identity')
    clients['master'].network_preflight.assert_called_with('close', token='identity')


def test_preflight_without_selected_port_refuses_old_server_and_closes_probe(monkeypatch):
    from unittest.mock import Mock

    from dex_scale.cluster.client import DexScaleClientError
    from dex_scale.cluster.commands import launch

    client = Mock()
    client.network_preflight.return_value = {'token': 'identity'}
    monkeypatch.setattr(launch, 'DexScaleClient', lambda *args, **kwargs: client)
    with pytest.raises(DexScaleClientError, match='update and restart'):
        launch.validate_rendezvous(['master'], '10.0.0.1', 0)
    client.network_preflight.assert_called_with('close', token='identity')
