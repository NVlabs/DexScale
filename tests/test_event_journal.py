import concurrent.futures


def test_journal_concurrent_append_and_filter(tmp_path, monkeypatch):
    from dex_scale.utils.event_journal import read_events, record_event
    monkeypatch.setenv('DEX_SCALE_JOURNAL', str(tmp_path / 'events.jsonl'))
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(lambda i: record_event('launch', run='one' if i % 2 else 'two', cause=str(i)), range(40)))
    assert len(read_events(limit=100)) == 40
    events = read_events(run='one', limit=3)
    assert len(events) == 3
    assert all(event['run'] == 'one' and event['cause'] for event in events)


def test_journal_command_is_registered():
    from dex_scale.cli import build_parser
    args = build_parser().parse_args(['journal', '--name', 'job', '--limit', '20', '--json'])
    assert args.name == 'job' and args.limit == 20 and args.json


def test_remote_journal_filters_events(tmp_path, monkeypatch):
    from unittest.mock import Mock

    from dex_scale.server.http_api import DexScaleServerHTTPAPI
    from dex_scale.utils.event_journal import record_event

    monkeypatch.setenv('DEX_SCALE_JOURNAL', str(tmp_path / 'events.jsonl'))
    record_event('launch', run='one')
    record_event('stop_unconfirmed', run='two', cause='worker still busy')
    client = DexScaleServerHTTPAPI(Mock()).app.test_client()
    response = client.get('/journal?name=two&limit=1')
    assert response.status_code == 200
    assert response.get_json()['events'][0]['cause'] == 'worker still busy'
    assert client.get('/journal?limit=0').status_code == 400
