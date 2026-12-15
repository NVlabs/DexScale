import importlib.util
import json
import subprocess
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import psutil
import pytest


@pytest.fixture
def forwarding(monkeypatch):
    path = Path(__file__).parents[1] / "scripts/osmo/osmo_port_forward.py"
    spec = importlib.util.spec_from_file_location("osmo_port_forward", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "_is_listening", lambda _: False)
    return module


@pytest.mark.parametrize("bind_errors", [["authentication failed"], [None, "bind failed"], [None, None]])
def test_start_reports_failed_tunnels_to_cli(forwarding, monkeypatch, tmp_path, bind_errors):
    servers = [
        {
            "name": f"server-{i}",
            "workflow_name": "workflow-1",
            "task_name": f"server-{i}",
            "local_port": 8000 + i,
            "remote_port": 9000,
        }
        for i in range(len(bind_errors))
    ]
    monkeypatch.setattr(forwarding, "get_pid_dir", lambda: tmp_path)
    monkeypatch.setattr(forwarding, "_is_listening", lambda _: False)
    monkeypatch.setattr(forwarding, "load_config", lambda _: servers)
    monkeypatch.setattr(
        forwarding.subprocess, "Popen", Mock(side_effect=[SimpleNamespace(pid=1000 + i) for i in range(len(servers))])
    )
    waits = Mock(side_effect=lambda pending, **_: {name: bind_errors[int(name[-1])] for name in pending})
    monkeypatch.setattr(forwarding, "_wait_for_binds", waits)
    kill = Mock()
    monkeypatch.setattr(forwarding.os, "kill", kill)
    monkeypatch.setattr(forwarding.sys, "argv", ["osmo_port_forward.py", "start"])

    exit_code = 0
    try:
        forwarding.main()
    except SystemExit as result:
        exit_code = result.code

    assert exit_code == (1 if any(bind_errors) else 0)
    # Every tunnel is spawned first, then verified in one shared wait.
    assert waits.call_count == 1
    assert sorted(waits.call_args.args[0]) == [f"server-{i}" for i in range(len(bind_errors))]
    for i, error in enumerate(bind_errors):
        assert (tmp_path / f"server-{i}.pid").exists() == (error is None)
    assert kill.call_count == sum(error is not None for error in bind_errors)


def _server():
    return {
        "name": "server-0",
        "workflow_name": "workflow-1",
        "task_name": "worker-0",
        "local_port": 8000,
        "remote_port": 9000,
    }


def test_start_refuses_untracked_occupied_port(forwarding, monkeypatch, tmp_path):
    monkeypatch.setattr(forwarding, "get_pid_dir", lambda: tmp_path)
    monkeypatch.setattr(forwarding, "_is_listening", lambda _: True)
    monkeypatch.setattr(forwarding, "_wait_for_binds", lambda pending, **_: dict.fromkeys(pending))
    spawn = Mock(return_value=SimpleNamespace(pid=1234))
    monkeypatch.setattr(forwarding.subprocess, "Popen", spawn)
    assert forwarding.start_port_forwards([_server()]) == 1
    spawn.assert_not_called()


@pytest.mark.parametrize("changed", ["workflow", "task", "port", "process"])
def test_tracked_pid_must_match_tunnel_before_reuse(forwarding, monkeypatch, tmp_path, changed):
    (tmp_path / "server-0.pid").write_text("1234")
    argv = ["/usr/local/bin/osmo", "workflow", "port-forward", "--port", "8000:9000", "workflow-1", "worker-0"]
    index = {"workflow": 5, "task": 6, "port": 4, "process": 0}[changed]
    argv[index] = "other"
    monkeypatch.setattr(psutil, "Process", lambda _: SimpleNamespace(cmdline=lambda: argv))
    monkeypatch.setattr(forwarding, "get_pid_dir", lambda: tmp_path)
    monkeypatch.setattr(forwarding, "_is_listening", lambda _: True)
    kill = Mock()
    monkeypatch.setattr(forwarding.os, "kill", kill)
    spawn = Mock()
    monkeypatch.setattr(forwarding.subprocess, "Popen", spawn)
    assert forwarding.start_port_forwards([_server()]) == 1
    spawn.assert_not_called()
    assert all(call.args[1] == 0 for call in kill.call_args_list)


def test_bind_wait_does_not_accept_another_process_listener(forwarding, tmp_path):
    import socket
    import subprocess
    import sys

    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        port = listener.getsockname()[1]
        child = subprocess.Popen([sys.executable, "-c", "import sys; sys.stdin.read()"], stdin=subprocess.PIPE)
        try:
            error = forwarding._wait_for_bind(child.pid, port, tmp_path / "forward.log", timeout=0.2)
            assert error is not None
        finally:
            child.terminate()
            child.wait(timeout=5)


def test_bind_wait_accepts_listener_owned_by_child_of_cli(forwarding, tmp_path):
    import subprocess
    import sys

    server = (
        "import socket, sys; s=socket.socket(); s.bind(('127.0.0.1',0)); "
        "s.listen(); print(s.getsockname()[1],flush=True); sys.stdin.read()"
    )
    bootloader = "import subprocess,sys; p=subprocess.Popen([sys.executable,'-c',sys.argv[1]]); p.wait()"
    parent = subprocess.Popen(
        [sys.executable, "-c", bootloader, server], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
    )
    try:
        port = int(parent.stdout.readline())
        assert forwarding._wait_for_bind(parent.pid, port, tmp_path / "forward.log", timeout=1) is None
    finally:
        parent.stdin.close()
        parent.wait(timeout=5)


def test_bind_wait_rechecks_ownership_when_listener_appears(forwarding, monkeypatch, tmp_path):
    monkeypatch.setattr(forwarding.os, "kill", Mock())
    monkeypatch.setattr(forwarding, "_owns_listener", Mock(side_effect=[False, True]))
    monkeypatch.setattr(forwarding, "_is_listening", lambda _: True)
    assert forwarding._wait_for_bind(1234, 8000, tmp_path / "forward.log", timeout=1) is None


def test_matching_tracked_tunnel_is_reused(forwarding, monkeypatch, tmp_path):
    (tmp_path / "server-0.pid").write_text("1234")
    argv = ["/usr/local/bin/osmo", "workflow", "port-forward", "--port", "8000:9000", "workflow-1", "worker-0"]
    connection = SimpleNamespace(status=psutil.CONN_LISTEN, laddr=SimpleNamespace(port=8000, ip="127.0.0.1"))
    process = SimpleNamespace(cmdline=lambda: argv, children=lambda **_: [], connections=lambda **_: [connection])
    monkeypatch.setattr(psutil, "Process", lambda _: process)
    monkeypatch.setattr(forwarding, "get_pid_dir", lambda: tmp_path)
    monkeypatch.setattr(forwarding, "_tunnel_serves", lambda _: True)
    spawn = Mock()
    monkeypatch.setattr(forwarding.subprocess, "Popen", spawn)
    kill = Mock()
    monkeypatch.setattr(forwarding.os, "kill", kill)
    assert forwarding.start_port_forwards([_server()]) == 0
    spawn.assert_not_called()
    kill.assert_not_called()


def test_failed_health_preserves_bound_tunnel(forwarding, monkeypatch, tmp_path):
    (tmp_path / "server-0.pid").write_text("1234")
    argv = ["/usr/local/bin/osmo", "workflow", "port-forward", "--port", "8000:9000", "workflow-1", "worker-0"]
    connection = SimpleNamespace(status=psutil.CONN_LISTEN, laddr=SimpleNamespace(port=8000, ip="127.0.0.1"))
    process = SimpleNamespace(cmdline=lambda: argv, children=lambda **_: [], connections=lambda **_: [connection])
    monkeypatch.setattr(psutil, "Process", lambda _: process)
    monkeypatch.setattr(forwarding, "get_pid_dir", lambda: tmp_path)
    monkeypatch.setattr(forwarding, "_tunnel_serves", lambda _: False)
    monkeypatch.setattr(forwarding, "_is_listening", lambda _: False)
    monkeypatch.setattr(forwarding.time, "sleep", lambda _: None)
    spawn = Mock(return_value=SimpleNamespace(pid=4321))
    monkeypatch.setattr(forwarding.subprocess, "Popen", spawn)
    monkeypatch.setattr(forwarding, "_wait_for_binds", lambda pending, **_: dict.fromkeys(pending))
    kill = Mock()
    monkeypatch.setattr(forwarding.os, "kill", kill)
    assert forwarding.start_port_forwards([_server()]) == 1
    kill.assert_not_called()
    spawn.assert_not_called()
    assert (tmp_path / "server-0.pid").read_text() == "1234"


def test_listener_ownership_supports_declared_psutil_5_api(forwarding, monkeypatch):
    connection = SimpleNamespace(status=psutil.CONN_LISTEN, laddr=SimpleNamespace(port=8000, ip="127.0.0.1"))
    connections = Mock(return_value=[connection])
    process = SimpleNamespace(children=lambda **_: [], connections=connections)
    monkeypatch.setattr(psutil, "Process", lambda _: process)
    assert forwarding._owns_listener(1234, 8000)
    connections.assert_called_once_with(kind="tcp")


def test_stop_does_not_signal_reused_pid(forwarding, monkeypatch, tmp_path):
    (tmp_path / "server-0.pid").write_text("1234")
    monkeypatch.setattr(forwarding, "get_pid_dir", lambda: tmp_path)
    monkeypatch.setattr(psutil, "Process", lambda _: SimpleNamespace(cmdline=lambda: ["python", "train.py"]))
    kill = Mock()
    monkeypatch.setattr(forwarding.os, "kill", kill)
    forwarding.stop_port_forwards()
    kill.assert_not_called()


@pytest.mark.parametrize("matched, listening", [(False, True), (True, False)])
def test_status_does_not_report_unverified_forward_running(
    forwarding,
    monkeypatch,
    tmp_path,
    capsys,
    matched,
    listening,
):
    (tmp_path / "server-0.pid").write_text("1234")
    (tmp_path / "osmo_dex_servers.json").write_text(json.dumps({"dex_servers": [_server()]}))
    monkeypatch.setenv("DEX_SCALE_OSMO_CONFIG", str(tmp_path / "osmo_dex_servers.json"))
    monkeypatch.setattr(forwarding, "get_pid_dir", lambda: tmp_path)
    monkeypatch.setattr(forwarding, "_matches_forward", lambda *args: matched)
    monkeypatch.setattr(forwarding, "_owns_listener", lambda *args: listening)
    monkeypatch.setattr(forwarding.os, "kill", Mock())
    forwarding.show_status()
    assert "Summary: 0 running, 1 stopped" in capsys.readouterr().out


def _query_payload(*task_names):
    return {
        "name": "dex_server_run_multi-9",
        "status": "RUNNING",
        "groups": [{"name": "dex-servers", "tasks": [{"name": n, "status": "RUNNING"} for n in task_names]}],
    }


def test_dex_server_tasks_read_groups_and_legacy_root_tasks(forwarding):
    payload = _query_payload("dex-server_1", "dex-server_0", "sidecar")
    payload["tasks"] = [{"name": "run-dex-server", "status": "RUNNING"}]
    assert forwarding._dex_server_tasks(payload) == ["run-dex-server", "dex-server_1", "dex-server_0"]


def test_list_workflow_tasks_uses_query_not_spec(forwarding, monkeypatch):
    calls = []

    def run(cmd, **_):
        calls.append(cmd)
        return SimpleNamespace(
            returncode=0, stdout=json.dumps(_query_payload("dex-server_0", "dex-server_1")), stderr=""
        )

    monkeypatch.setattr(forwarding.subprocess, "run", run)
    assert forwarding._list_workflow_tasks("dex_server_run_multi-9") == ["dex-server_0", "dex-server_1"]
    assert calls == [["osmo", "workflow", "query", "dex_server_run_multi-9", "--format-type", "json"]]


def test_list_workflow_tasks_raises_instead_of_guessing(forwarding, monkeypatch):
    monkeypatch.setattr(forwarding.time, "sleep", lambda _: None)
    monkeypatch.setattr(
        forwarding.subprocess,
        "run",
        lambda *_, **__: SimpleNamespace(returncode=1, stdout="", stderr="Status Code: 503"),
    )
    with pytest.raises(RuntimeError, match="dex_server_run_multi-9.*503"):
        forwarding._list_workflow_tasks("dex_server_run_multi-9")


def test_refresh_leaves_config_untouched_when_tasks_unknown(forwarding, monkeypatch, tmp_path):
    config = tmp_path / "osmo_dex_servers.json"
    config.write_text('{"dex_servers": [{"local_port": 8000}]}')
    monkeypatch.setenv("DEX_SCALE_OSMO_CONFIG", str(tmp_path / "osmo_dex_servers.json"))
    workflows = json.dumps({"workflows": [{"name": "dex_server_run_multi-9", "pool": "p", "status": "RUNNING"}]})
    monkeypatch.setattr(
        forwarding.subprocess, "run", lambda *_, **__: SimpleNamespace(returncode=0, stdout=workflows, stderr="")
    )
    monkeypatch.setattr(forwarding, "_list_workflow_tasks", Mock(side_effect=RuntimeError("osmo down")))
    with pytest.raises(SystemExit) as exc:
        forwarding.refresh_config()
    assert exc.value.code == 1
    assert json.loads(config.read_text()) == {"dex_servers": [{"local_port": 8000}]}


def test_wait_for_binds_shares_one_deadline(forwarding, monkeypatch, tmp_path):
    states = {11: iter([forwarding._PENDING, None]), 22: iter(["process exited before binding"])}
    monkeypatch.setattr(forwarding, "_bind_state", lambda pid, port, log: next(states[pid]))
    monkeypatch.setattr(forwarding.time, "sleep", lambda _: None)
    result = forwarding._wait_for_binds(
        {"a": (11, 8000, tmp_path / "a.log"), "b": (22, 8001, tmp_path / "b.log")}, timeout=5
    )
    assert result == {"a": None, "b": "process exited before binding"}


def _osmo_cli(running: dict[str, list[str]]):
    """Fake ``osmo workflow list`` / ``query`` answering from ``running`` = {workflow: [tasks]}."""

    def run(cmd, **_):
        if cmd[:3] == ["osmo", "workflow", "list"]:
            payload = {"workflows": [{"name": n, "pool": "pool-a", "status": "RUNNING"} for n in running]}
        elif cmd[:3] == ["osmo", "workflow", "query"]:
            if cmd[3] not in running:
                return SimpleNamespace(returncode=0, stdout=json.dumps({"status": "PENDING"}), stderr="")
            payload = {"status": "RUNNING", "tasks": [{"name": t, "status": "RUNNING"} for t in running[cmd[3]]]}
        else:
            raise AssertionError(cmd)
        return SimpleNamespace(returncode=0, stdout=json.dumps(payload), stderr="")

    return run


def _registry(tmp_path, entries):
    path = tmp_path / "osmo_dex_servers.json"
    path.write_text(json.dumps({"dex_servers": entries}))
    return path


def _entry(workflow, task, port):
    return {
        "name": f"{workflow}_{task}",
        "workflow_name": workflow,
        "task_name": task,
        "local_port": port,
        "remote_port": 9000,
        "description": "existing",
    }


def test_refresh_keeps_registered_ports_and_appends_new_workflow(forwarding, monkeypatch, tmp_path):
    live = [_entry("dex_server_run_multi-76", f"dex-server_{i}", 8000 + i) for i in range(4)]
    path = _registry(tmp_path, live)
    running = {
        "dex_server_run_multi-76": [f"dex-server_{i}" for i in range(4)],
        "dex_server_run_multi_new-1": ["dex-server_1", "dex-server_0"],
    }
    monkeypatch.setattr(forwarding.subprocess, "run", _osmo_cli(running))
    forwarding.refresh_config(config_path=path)
    servers = json.loads(path.read_text())["dex_servers"]
    assert servers[:4] == live
    assert [(s["workflow_name"], s["task_name"], s["local_port"]) for s in servers[4:]] == [
        ("dex_server_run_multi_new-1", "dex-server_0", 8004),
        ("dex_server_run_multi_new-1", "dex-server_1", 8005),
    ]


def test_refresh_skips_ports_held_by_a_stopped_workflow(forwarding, monkeypatch, tmp_path):
    # multi-56 is gone but still registered on 8000; its port must not be handed out.
    path = _registry(tmp_path, [_entry("dex_server_run_multi-56", "dex-server_0", 8000)])
    monkeypatch.setattr(forwarding.subprocess, "run", _osmo_cli({"dex_server_run_multi-77": ["dex-server_0"]}))
    forwarding.refresh_config(config_path=path)
    servers = json.loads(path.read_text())["dex_servers"]
    assert [s["local_port"] for s in servers] == [8000, 8001]
    assert servers[0]["workflow_name"] == "dex_server_run_multi-56"


def test_refresh_workflow_filter_adds_only_the_named_workflow(forwarding, monkeypatch, tmp_path):
    path = _registry(tmp_path, [])
    running = {"dex_server_run_multi-76": ["dex-server_0"], "dex_server_run_multi_new-1": ["dex-server_0"]}
    monkeypatch.setattr(forwarding.subprocess, "run", _osmo_cli(running))
    forwarding.refresh_config(config_path=path, workflows=["dex_server_run_multi_new-1"])
    servers = json.loads(path.read_text())["dex_servers"]
    assert [(s["workflow_name"], s["local_port"]) for s in servers] == [("dex_server_run_multi_new-1", 8000)]


def test_refresh_refuses_a_workflow_that_is_not_running(forwarding, monkeypatch, tmp_path):
    path = _registry(tmp_path, [_entry("dex_server_run_multi-76", "dex-server_0", 8000)])
    monkeypatch.setattr(forwarding.subprocess, "run", _osmo_cli({"dex_server_run_multi-76": ["dex-server_0"]}))
    with pytest.raises(SystemExit):
        forwarding.refresh_config(config_path=path, workflows=["dex_server_run_multi_new-1"])
    assert json.loads(path.read_text())["dex_servers"] == [_entry("dex_server_run_multi-76", "dex-server_0", 8000)]


def test_start_workflow_filter_forwards_only_that_workflow(forwarding, monkeypatch):
    servers = [
        _entry("dex_server_run_multi-76", "dex-server_0", 8000),
        _entry("dex_server_run_multi_new-1", "dex-server_0", 8016),
    ]
    monkeypatch.setattr(forwarding, "load_config", lambda _: servers)
    started = Mock(return_value=0)
    monkeypatch.setattr(forwarding, "start_port_forwards", started)
    monkeypatch.setattr(
        forwarding.sys, "argv", ["osmo_port_forward.py", "start", "--workflow", "dex_server_run_multi_new-1"]
    )
    with pytest.raises(SystemExit) as exc:
        forwarding.main()
    assert exc.value.code == 0
    assert started.call_args.args[0] == [servers[1]]


def test_start_workflow_filter_refuses_unregistered_workflow(forwarding, monkeypatch):
    monkeypatch.setattr(forwarding, "load_config", lambda _: [_entry("dex_server_run_multi-76", "dex-server_0", 8000)])
    monkeypatch.setattr(
        forwarding.sys, "argv", ["osmo_port_forward.py", "start", "--workflow", "dex_server_run_nope-9"]
    )
    with pytest.raises(SystemExit) as exc:
        forwarding.main()
    assert exc.value.code == 1


def _tunnel(workflow, task, port):
    return {"pid": 1, "workflow_name": workflow, "task_name": task, "local_port": port, "remote_port": 9000}


def _reconcile(forwarding, monkeypatch, tmp_path, registry, tunnels, running, **kw):
    path = _registry(tmp_path, registry)
    monkeypatch.setattr(forwarding, "live_forwards", lambda: tunnels)
    monkeypatch.setattr(forwarding, "_running_workflows", lambda _prefix: [{"name": n} for n in running])
    monkeypatch.setattr(forwarding, "_workflow_stopped", lambda name: name not in running)
    rc = forwarding.reconcile_config(config_path=path, **kw)
    return rc, json.loads(path.read_text())["dex_servers"]


def test_reconcile_consistent_registry_is_left_alone(forwarding, monkeypatch, tmp_path):
    row = _entry("dex_server_run_multi-76", "dex-server_0", 8000)
    rc, servers = _reconcile(
        forwarding,
        monkeypatch,
        tmp_path,
        [row],
        [_tunnel("dex_server_run_multi-76", "dex-server_0", 8000)],
        {"dex_server_run_multi-76"},
    )
    assert rc == 0 and servers == [row]


def test_reconcile_reports_mismatch_and_fixes_row_to_tunnel(forwarding, monkeypatch, tmp_path):
    stale = [_entry("dex_server_run_multi-56", "dex-server_0", 8000)]
    tunnels = [_tunnel("dex_server_run_multi-76", "dex-server_0", 8000)]
    rc, servers = _reconcile(forwarding, monkeypatch, tmp_path, stale, tunnels, {"dex_server_run_multi-76"})
    assert rc == 1 and servers == stale
    rc, servers = _reconcile(forwarding, monkeypatch, tmp_path, stale, tunnels, {"dex_server_run_multi-76"}, fix=True)
    assert rc == 0
    assert [(s["workflow_name"], s["task_name"], s["local_port"]) for s in servers] == [
        ("dex_server_run_multi-76", "dex-server_0", 8000)
    ]


def test_reconcile_adds_unregistered_tunnel_keeping_its_port(forwarding, monkeypatch, tmp_path):
    tunnels = [_tunnel("dex_server_run_multi_new-1", "dex-server_3", 8035)]
    rc, servers = _reconcile(forwarding, monkeypatch, tmp_path, [], tunnels, {"dex_server_run_multi_new-1"}, fix=True)
    assert rc == 0
    assert servers[0]["local_port"] == 8035 and servers[0]["name"] == "dex-server-multi_new-1_3"


def test_reconcile_prunes_ghosts_only_when_asked(forwarding, monkeypatch, tmp_path):
    ghost = _entry("dex_server_run_multi-58", "dex-server_0", 8016)
    rc, servers = _reconcile(forwarding, monkeypatch, tmp_path, [ghost], [], set())
    assert rc == 1 and servers == [ghost]
    rc, servers = _reconcile(forwarding, monkeypatch, tmp_path, [ghost], [], set(), prune=True)
    assert rc == 0 and servers == []


def test_reconcile_keeps_a_down_tunnel_of_a_running_workflow(forwarding, monkeypatch, tmp_path):
    down = _entry("dex_server_run_multi-77", "dex-server_2", 8010)
    rc, servers = _reconcile(
        forwarding, monkeypatch, tmp_path, [down], [], {"dex_server_run_multi-77"}, fix=True, prune=True
    )
    assert rc == 1 and servers == [down]


def test_live_forwards_parses_port_forward_processes(forwarding, monkeypatch):
    argv = [
        "/usr/bin/osmo",
        "workflow",
        "port-forward",
        "--port",
        "8032:9000",
        "dex_server_run_multi_bugfixes-1",
        "dex-server_0",
    ]
    procs = [
        SimpleNamespace(info={"pid": 7, "cmdline": argv}),
        SimpleNamespace(info={"pid": 8, "cmdline": ["python", "x.py"]}),
    ]
    monkeypatch.setattr(psutil, "process_iter", lambda attrs: procs)
    monkeypatch.setattr(forwarding, "_owns_listener", lambda pid, port: pid == 7)
    assert forwarding.live_forwards() == [
        {
            "pid": 7,
            "workflow_name": "dex_server_run_multi_bugfixes-1",
            "task_name": "dex-server_0",
            "local_port": 8032,
            "remote_port": 9000,
        }
    ]


def test_live_forwards_ignores_process_without_listener(forwarding, monkeypatch):
    proc = SimpleNamespace(
        info={
            "pid": 7,
            "cmdline": ["/usr/bin/osmo", "workflow", "port-forward", "--port", "8000:9000", "workflow", "task"],
        }
    )
    monkeypatch.setattr(psutil, "process_iter", lambda attrs: [proc])
    monkeypatch.setattr(forwarding, "_owns_listener", lambda pid, port: False)
    assert forwarding.live_forwards() == []


def test_reconcile_without_fix_does_not_reorder_registry(forwarding, monkeypatch, tmp_path):
    rows = [_tunnel("dex_server_run-1", "dex-server_1", 8001), _tunnel("dex_server_run-1", "dex-server_0", 8000)]
    rc, saved = _reconcile(forwarding, monkeypatch, tmp_path, rows, rows, {"dex_server_run-1"})
    assert rc == 0
    assert saved == rows


def test_reconcile_does_not_prune_workflow_missing_from_discovery(forwarding, monkeypatch, tmp_path):
    row = _entry("outside_prefix-99", "dex-server_0", 8016)
    path = _registry(tmp_path, [row])
    monkeypatch.setattr(forwarding, "live_forwards", lambda: [])
    monkeypatch.setattr(forwarding, "_running_workflows", lambda prefix: [])
    monkeypatch.setattr(
        forwarding.subprocess,
        "run",
        lambda *args, **kwargs: SimpleNamespace(returncode=0, stdout='{"status":"RUNNING"}'),
    )
    assert forwarding.reconcile_config(config_path=path, prune=True) == 1
    assert json.loads(path.read_text())["dex_servers"] == [row]


def test_reconcile_write_failure_preserves_registry(forwarding, monkeypatch, tmp_path):
    row = _entry("old-1", "dex-server_0", 8000)
    path = _registry(tmp_path, [row])
    original = path.read_bytes()
    monkeypatch.setattr(forwarding, "live_forwards", lambda: [_tunnel("new-2", "dex-server_0", 8000)])
    monkeypatch.setattr(forwarding, "_running_workflows", lambda prefix: [])

    def fail_mid_write(data, stream, **kwargs):
        stream.write('{"dex_servers":')
        raise OSError("disk full")

    monkeypatch.setattr(forwarding.json, "dump", fail_mid_write)
    with pytest.raises(OSError, match="disk full"):
        forwarding.reconcile_config(config_path=path, fix=True)
    assert path.read_bytes() == original
    assert set(tmp_path.iterdir()) == {path, path.with_suffix(path.suffix + ".lock")}


@pytest.mark.parametrize("fix", [False, True])
def test_reconcile_checks_remote_destination_port(forwarding, monkeypatch, tmp_path, fix):
    row = _entry("dex_server_run_multi-76", "dex-server_0", 8000)
    tunnel = _tunnel(row["workflow_name"], row["task_name"], 8000)
    tunnel["remote_port"] = 9001
    rc, servers = _reconcile(
        forwarding,
        monkeypatch,
        tmp_path,
        [row],
        [tunnel],
        {row["workflow_name"]},
        fix=fix,
    )
    assert rc == (0 if fix else 1)
    assert servers[0]["remote_port"] == (9001 if fix else 9000)


@pytest.mark.parametrize("failure", [TimeoutError("slow gateway"), OSError("connection reset")])
def test_health_transport_failure_is_unconfirmed(forwarding, monkeypatch, failure):
    def fail(*args, **kwargs):
        assert kwargs["timeout"] == 10.0
        raise failure

    monkeypatch.setattr(forwarding.urllib.request, "urlopen", fail)
    assert forwarding._tunnel_serves(8000) is False


def test_health_503_is_unconfirmed(forwarding, monkeypatch):
    def fail(*args, **kwargs):
        raise forwarding.urllib.error.HTTPError(args[0], 503, "upstream unavailable", {}, None)

    monkeypatch.setattr(forwarding.urllib.request, "urlopen", fail)
    assert forwarding._tunnel_serves(8000) is False


def test_start_uses_working_directory_registry_not_imported_checkout(forwarding, monkeypatch, tmp_path):
    registry = tmp_path / "scripts/osmo/osmo_dex_servers.json"
    registry.parent.mkdir(parents=True)
    registry.write_text(json.dumps({"dex_servers": [_server()]}))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(forwarding.sys, "argv", ["osmo_port_forward.py", "start"])
    start = Mock(return_value=0)
    monkeypatch.setattr(forwarding, "start_port_forwards", start)
    with pytest.raises(SystemExit) as result:
        forwarding.main()
    assert result.value.code == 0
    assert start.call_args.args[0] == [_server()]


def test_explicit_registry_is_shared_by_cli_and_forwarder(forwarding, monkeypatch, tmp_path):
    from dex_scale.cluster.helpers import osmo_config_path

    registry = tmp_path / "fleet.json"
    registry.write_text(json.dumps({"dex_servers": [_server()]}))
    monkeypatch.setenv("DEX_SCALE_OSMO_CONFIG", str(registry))
    assert osmo_config_path() == registry
    assert forwarding.load_config() == [_server()]


def test_missing_registry_does_not_fall_back_to_code_checkout(monkeypatch, tmp_path):
    from dex_scale.cluster.helpers import osmo_config_path

    monkeypatch.delenv("DEX_SCALE_OSMO_CONFIG", raising=False)
    monkeypatch.chdir(tmp_path)
    assert osmo_config_path() is None


@pytest.mark.parametrize(
    "status, stopped",
    [
        ("RUNNING", False),
        ("PENDING", False),
        ("COMPLETED", True),
        ("FAILED", True),
        ("CANCELED", True),
        ("FAILED_CANCELED", True),
    ],
)
def test_workflow_stopped_recognises_composed_terminal_statuses(forwarding, monkeypatch, status, stopped):
    import json
    import subprocess

    monkeypatch.setattr(
        forwarding.subprocess,
        "run",
        lambda *a, **k: subprocess.CompletedProcess(a, 0, stdout=json.dumps({"status": status}), stderr=""),
    )
    assert forwarding._workflow_stopped("dex_server_run_x") is stopped


def test_running_workflows_uses_one_bounded_snapshot(forwarding, monkeypatch):
    rows = [{"name": f"dex_server_run-{i}", "status": "RUNNING"} for i in range(43)]
    calls = []

    def run(command, **kwargs):
        calls.append(command)
        count = int(command[command.index("--count") + 1])
        offset = int(command[command.index("--offset") + 1]) if "--offset" in command else 0
        return SimpleNamespace(returncode=0, stdout=json.dumps({"workflows": rows[offset : offset + count]}), stderr="")

    monkeypatch.setattr(forwarding.subprocess, "run", run)
    assert forwarding._running_workflows("dex_server_run") == rows
    assert len(calls) == 1


def test_refresh_named_workflow_uses_query_without_list(forwarding, monkeypatch, tmp_path):
    path = _registry(tmp_path, [])
    name = "dex_server_run-outside-first-page"
    calls = []

    def run(command, **kwargs):
        calls.append(command)
        assert command[:4] == ["osmo", "workflow", "query", name]
        return SimpleNamespace(
            returncode=0,
            stdout=json.dumps({**_query_payload("dex-server_0"), "name": name, "status": "RUNNING"}),
            stderr="",
        )

    monkeypatch.setattr(forwarding.subprocess, "run", run)
    monkeypatch.setattr(forwarding, "_is_listening", lambda _: False)
    forwarding.refresh_config(config_path=path, workflows=[name])
    assert [row["workflow_name"] for row in json.loads(path.read_text())["dex_servers"]] == [name]
    assert len(calls) == 1


def test_refresh_does_not_register_pending_tasks(forwarding, monkeypatch, tmp_path, capsys):
    path = _registry(tmp_path, [])
    name = "dex_server_run-mixed"
    payload = {
        "name": name,
        "status": "RUNNING",
        "tasks": [
            {"name": "dex-server_0", "status": "PENDING"},
            {"name": "dex-server_1", "status": "RUNNING"},
            {"name": "dex-server_2", "status": "FAILED"},
        ],
    }
    monkeypatch.setattr(
        forwarding.subprocess,
        "run",
        lambda *_, **__: SimpleNamespace(returncode=0, stdout=json.dumps(payload), stderr=""),
    )
    monkeypatch.setattr(forwarding, "_is_listening", lambda _: False)
    forwarding.refresh_config(config_path=path, workflows=[name])
    assert [row["task_name"] for row in json.loads(path.read_text())["dex_servers"]] == ["dex-server_1"]
    output = capsys.readouterr().out
    assert "dex-server_0: PENDING" in output and "dex-server_2: FAILED" in output


def test_refresh_skips_foreign_listeners_without_moving_registered_ports(forwarding, monkeypatch, tmp_path):
    existing = _entry("dex_server_run-old", "dex-server_0", 8002)
    path = _registry(tmp_path, [existing])
    monkeypatch.setattr(
        forwarding.subprocess, "run", _osmo_cli({"dex_server_run-new": ["dex-server_0", "dex-server_1"]})
    )
    monkeypatch.setattr(forwarding, "_is_listening", lambda port: port in {8000, 8003})
    forwarding.refresh_config(config_path=path)
    saved = json.loads(path.read_text())["dex_servers"]
    assert saved[0] == existing
    assert [row["local_port"] for row in saved] == [8002, 8001, 8004]


def test_force_drop_removes_exact_rows_without_querying_or_signalling(forwarding, monkeypatch, tmp_path):
    dropped = _entry("dex_server_run-stuck", "dex-server_0", 8000)
    kept = _entry("dex_server_run-stuck", "dex-server_1", 8001)
    path = _registry(tmp_path, [dropped, kept])
    monkeypatch.setattr(forwarding.subprocess, "run", Mock(side_effect=AssertionError("No remote commands")))
    monkeypatch.setattr(forwarding, "live_forwards", Mock(side_effect=AssertionError("No tunnel inspection")))
    monkeypatch.setattr(forwarding.os, "kill", Mock(side_effect=AssertionError("No signals")))
    assert forwarding.reconcile_config(config_path=path, force_drop=[dropped["name"]]) == 0
    assert json.loads(path.read_text())["dex_servers"] == [kept]


def test_force_drop_unknown_name_leaves_registry_untouched(forwarding, tmp_path):
    row = _entry("dex_server_run-stuck", "dex-server_0", 8000)
    path = _registry(tmp_path, [row])
    before = path.read_bytes()
    assert forwarding.reconcile_config(config_path=path, force_drop=[row["name"], "typo"]) == 1
    assert path.read_bytes() == before


@pytest.mark.parametrize("flag", ["fix", "prune"])
def test_force_drop_refuses_automatic_repair_options(forwarding, tmp_path, flag):
    row = _entry("dex_server_run-stuck", "dex-server_0", 8000)
    path = _registry(tmp_path, [row])
    original = path.read_bytes()
    assert forwarding.reconcile_config(config_path=path, force_drop=[row["name"]], **{flag: True}) == 1
    assert path.read_bytes() == original


def test_running_workflows_refuses_full_snapshot(forwarding, monkeypatch):
    page = [{"name": f"dex_server_run-{index}"} for index in range(1000)]
    run = Mock(return_value=SimpleNamespace(returncode=0, stdout=json.dumps({"workflows": page}), stderr=""))
    monkeypatch.setattr(forwarding.subprocess, "run", run)
    with pytest.raises(RuntimeError, match="1000-row limit"):
        forwarding._running_workflows("dex_server_run")
    assert run.call_count == 1


def test_discovery_failure_preserves_registry(forwarding, monkeypatch, tmp_path):
    row = _entry("dex_server_run-existing", "dex-server_0", 8016)
    path = _registry(tmp_path, [row])
    original = path.read_bytes()
    run = Mock(
        side_effect=[
            SimpleNamespace(
                returncode=0,
                stdout=json.dumps({"workflows": [{"name": f"dex_server_run-{index}"} for index in range(1000)]}),
                stderr="",
            ),
        ]
    )
    monkeypatch.setattr(forwarding.subprocess, "run", run)
    with pytest.raises(SystemExit):
        forwarding.refresh_config(config_path=path)
    assert path.read_bytes() == original


def test_pending_only_tasks_leave_registry_unchanged(forwarding, monkeypatch, tmp_path):
    row = _entry("dex_server_run-existing", "dex-server_0", 8016)
    path = _registry(tmp_path, [row])
    payload = {"status": "RUNNING", "tasks": [{"name": "dex-server_0", "status": "PENDING"}]}
    monkeypatch.setattr(
        forwarding.subprocess,
        "run",
        Mock(return_value=SimpleNamespace(returncode=0, stdout=json.dumps(payload), stderr="")),
    )
    forwarding.refresh_config(config_path=path, workflows=["dex_server_run-new"])
    assert json.loads(path.read_text())["dex_servers"] == [row]


def test_force_drop_cli_forwards_exact_names(monkeypatch):
    from dex_scale.cli import main
    from dex_scale.cluster.commands import osmo

    run = Mock(return_value=0)
    monkeypatch.setattr(osmo, "_run_script", run)
    with pytest.raises(SystemExit) as result:
        main(["osmo", "reconcile", "--force_drop", "dex-server-1_0", "dex-server-1_1"])
    assert result.value.code == 0
    run.assert_called_once_with("reconcile", "--force_drop", "dex-server-1_0", "dex-server-1_1")


def test_discovery_does_not_page_a_shrinking_status_filter(forwarding, monkeypatch):
    def run(command, **kwargs):
        assert command[command.index("--status") + 1] == "RUNNING"
        assert "--offset" not in command
        return SimpleNamespace(
            returncode=0,
            stdout=json.dumps(
                {"workflows": [{"name": "old", "status": "COMPLETED"}, {"name": "live", "status": "RUNNING"}]}
            ),
            stderr="",
        )

    monkeypatch.setattr(forwarding.subprocess, "run", run)
    assert forwarding._running_workflows("dex_server_run") == [{"name": "live", "status": "RUNNING"}]


@pytest.mark.parametrize("error", [subprocess.TimeoutExpired("osmo", 30), ValueError("invalid JSON")])
def test_failed_termination_probe_retains_registry(forwarding, monkeypatch, tmp_path, error):
    path = _registry(tmp_path, [_entry("dex_server_run-unknown", "dex-server_0", 8000)])
    original = path.read_text()
    monkeypatch.setattr(forwarding, "_running_workflows", lambda _: [])
    monkeypatch.setattr(forwarding, "live_forwards", lambda: [])
    monkeypatch.setattr(forwarding.subprocess, "run", Mock(side_effect=error))
    assert forwarding.reconcile_config(prune=True, config_path=path) == 1
    assert path.read_text() == original


def test_concurrent_refreshes_preserve_rows_and_assign_distinct_ports(forwarding, monkeypatch, tmp_path):
    import threading
    from concurrent.futures import ThreadPoolExecutor

    path = _registry(tmp_path, [])
    discovered = threading.Barrier(2)

    def query(name):
        discovered.wait(timeout=5)
        return {"status": "RUNNING", "tasks": [{"name": "dex-server_0", "status": "RUNNING"}]}

    monkeypatch.setattr(forwarding, "_query_workflow", query)
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs = [
            pool.submit(forwarding.refresh_config, workflows=[name], config_path=path)
            for name in ["dex_server_run-a", "dex_server_run-b"]
        ]
        for job in jobs:
            job.result(timeout=5)
    rows = json.loads(path.read_text())["dex_servers"]
    assert {row["workflow_name"] for row in rows} == {"dex_server_run-a", "dex_server_run-b"}
    assert {row["local_port"] for row in rows} == {8000, 8001}


def test_reconcile_discovery_failure_leaves_registry_unchanged(forwarding, monkeypatch, tmp_path, capsys):
    path = _registry(tmp_path, [_entry("dex_server_run-old", "dex-server_0", 8000)])
    before = path.read_bytes()
    monkeypatch.setattr(
        forwarding.subprocess, "run", Mock(return_value=SimpleNamespace(returncode=1, stdout="", stderr="offline"))
    )
    assert forwarding.reconcile_config(config_path=path, prune=True) == 1
    assert path.read_bytes() == before
    assert "registry unchanged" in capsys.readouterr().err


def test_reconcile_probes_outside_lock_and_keeps_concurrent_unverified_rows(forwarding, monkeypatch, tmp_path):
    import fcntl

    old = _entry("dex_server_run-old", "dex-server_0", 8000)
    added = _entry("dex_server_run-new", "dex-server_0", 8001)
    path = _registry(tmp_path, [old])
    monkeypatch.setattr(forwarding, "_running_workflows", lambda _: [])
    monkeypatch.setattr(forwarding, "live_forwards", lambda: [])

    def stopped(name):
        with path.with_suffix(path.suffix + ".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            forwarding._write_config(path, [old, added])
        return True

    monkeypatch.setattr(forwarding, "_workflow_stopped", stopped)
    assert forwarding.reconcile_config(config_path=path, prune=True) == 1
    assert json.loads(path.read_text())["dex_servers"] == [added]


def test_workflow_query_reports_missing_osmo_executable(forwarding, monkeypatch):
    monkeypatch.setattr(forwarding.time, "sleep", lambda _: None)
    monkeypatch.setattr(forwarding.subprocess, "run", Mock(side_effect=FileNotFoundError("osmo missing")))
    with pytest.raises(RuntimeError, match="osmo missing"):
        forwarding._query_workflow("workflow")


def test_reconcile_does_not_query_workflow_with_live_tunnel(forwarding, monkeypatch, tmp_path):
    config = tmp_path / "registry.yaml"
    row = _server()
    forwarding._write_config(config, [row])
    monkeypatch.setattr(forwarding, "_running_workflows", lambda _: [])
    monkeypatch.setattr(forwarding, "live_forwards", lambda: [dict(row)])
    stopped = Mock(return_value=False)
    monkeypatch.setattr(forwarding, "_workflow_stopped", stopped)
    forwarding.reconcile_config(config_path=config)
    stopped.assert_not_called()


def test_reconcile_refreshes_tunnels_after_concurrent_registry_update(forwarding, monkeypatch, tmp_path):
    from contextlib import contextmanager

    config = tmp_path / "registry.yaml"
    old = _server()
    new = dict(old, workflow_name="new-workflow", task_name="new-task")
    forwarding._write_config(config, [old])
    monkeypatch.setattr(forwarding, "_running_workflows", lambda _: [])
    held = False
    calls = []

    def live():
        calls.append(held)
        return [dict(new if held else old)]

    monkeypatch.setattr(forwarding, "live_forwards", live)

    @contextmanager
    def lock(_path):
        nonlocal held
        held = True
        forwarding._write_config(config, [new])
        try:
            yield
        finally:
            held = False

    monkeypatch.setattr(forwarding, "registry_lock", lock)
    assert forwarding.reconcile_config(config_path=config, fix=True) == 0
    assert forwarding.load_config(str(config)) == [new]
    assert calls == [False, True]


@pytest.mark.parametrize("stale_first", [False, True])
@pytest.mark.parametrize("fix", [False, True])
def test_reconcile_prunes_terminated_row_sharing_a_live_port(forwarding, monkeypatch, tmp_path, stale_first, fix):
    config = tmp_path / "registry.yaml"
    live = _server()
    stale = dict(live, name="stale", workflow_name="terminated")
    forwarding._write_config(config, [stale, live] if stale_first else [live, stale])
    monkeypatch.setattr(forwarding, "_running_workflows", lambda _: [{"name": live["workflow_name"]}])
    monkeypatch.setattr(forwarding, "live_forwards", lambda: [dict(live)])
    stopped = Mock(return_value=True)
    monkeypatch.setattr(forwarding, "_workflow_stopped", stopped)
    assert forwarding.reconcile_config(config_path=config, fix=fix, prune=True) == 0
    stopped.assert_called_once_with("terminated")
    assert forwarding.load_config(str(config)) == [live]


@pytest.mark.parametrize("fix,prune", [(False, False), (False, True), (True, False), (True, True)])
@pytest.mark.parametrize("live_tunnel", [False, True])
def test_reconcile_identical_destinations(forwarding, monkeypatch, tmp_path, capsys, fix, prune, live_tunnel):
    config = tmp_path / "registry.yaml"
    first = _server()
    duplicate = dict(first, name="alias")
    rows = [first, duplicate, dict(first)]
    forwarding._write_config(config, rows)
    monkeypatch.setattr(forwarding, "_running_workflows", lambda _: [{"name": first["workflow_name"]}])
    monkeypatch.setattr(forwarding, "live_forwards", lambda: [dict(first)] if live_tunnel else [])
    assert forwarding.reconcile_config(config_path=config, fix=fix, prune=prune) == (0 if fix and live_tunnel else 1)
    assert forwarding.load_config(str(config)) == ([first] if fix else rows)
    output = capsys.readouterr().out
    assert output.count("DUPLICATE") == 2
    assert output.count("DOWN ") == (0 if live_tunnel else 1)
    if fix and live_tunnel:
        assert forwarding.reconcile_config(config_path=config, fix=True) == 0
        assert "DUPLICATE" not in capsys.readouterr().out


@pytest.mark.parametrize("string_first", [False, True])
def test_reconcile_normalizes_remote_ports(forwarding, monkeypatch, tmp_path, capsys, string_first):
    config = tmp_path / "registry.yaml"
    live = _server()
    text_port = dict(live, name="alias", remote_port=str(live["remote_port"]))
    rows = [text_port, live] if string_first else [live, text_port]
    forwarding._write_config(config, rows)
    monkeypatch.setattr(forwarding, "_running_workflows", lambda _: [{"name": live["workflow_name"]}])
    monkeypatch.setattr(forwarding, "live_forwards", lambda: [dict(live)])
    assert forwarding.reconcile_config(config_path=config, fix=True) == 0
    assert forwarding.load_config(str(config)) == rows[:1]
    output = capsys.readouterr().out
    assert "DUPLICATE" in output
    assert "MISMATCH" not in output
    assert "DOWN " not in output


def test_reconcile_prunes_all_dead_duplicates_in_one_pass(forwarding, monkeypatch, tmp_path):
    config = tmp_path / "registry.yaml"
    row = _server()
    forwarding._write_config(config, [row, dict(row, name="alias"), dict(row)])
    monkeypatch.setattr(forwarding, "_running_workflows", lambda _: [])
    monkeypatch.setattr(forwarding, "live_forwards", lambda: [])
    monkeypatch.setattr(forwarding, "_workflow_stopped", lambda _: True)
    assert forwarding.reconcile_config(config_path=config, prune=True) == 0
    assert forwarding.load_config(str(config)) == []
