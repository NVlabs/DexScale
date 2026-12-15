import os
import subprocess
import sys
from uuid import uuid4

from dex_scale.utils.job_processes import stop_job_processes


def test_cleanup_finds_orphan_in_separate_session(tmp_path):
    token = uuid4().hex
    pid_file = tmp_path / "child"
    child_code = "import time; time.sleep(120)"
    code = (
        "import subprocess,sys,pathlib; "
        f'p=subprocess.Popen([sys.executable,"-c",{child_code!r}], start_new_session=True); '
        f"pathlib.Path({str(pid_file)!r}).write_text(str(p.pid))"
    )
    parent = subprocess.Popen([sys.executable, "-c", code], env={**os.environ, "DEX_SCALE_JOB_TOKEN": token})
    parent.wait(timeout=10)
    unrelated = subprocess.Popen([sys.executable, "-c", child_code])
    try:
        assert stop_job_processes(token, timeout=2)
        import psutil

        pid = int(pid_file.read_text())
        assert not psutil.pid_exists(pid) or psutil.Process(pid).status() == psutil.STATUS_ZOMBIE
        assert unrelated.poll() is None
    finally:
        unrelated.kill()
        unrelated.wait()
        stop_job_processes(token, timeout=1)


def test_server_stop_reaps_children_of_exited_parent(tmp_path):
    import psutil

    from dex_scale.server.server import DexScaleServer

    server = DexScaleServer.__new__(DexScaleServer)
    import threading
    server.lock = threading.RLock()
    server._worker_claims = {}
    server._cancelled_launches = set()
    server.standalone_processes = {}
    server._script_job_tokens = {}
    server._script_stop_records = {}
    server._script_errors = {}
    server.http_port = 9000
    server.warm_broker = None
    script = tmp_path / "parent.py"
    child_pid = tmp_path / "orphan.pid"
    script.write_text(
        "import subprocess,sys,pathlib\n"
        'child=subprocess.Popen([sys.executable,"-c","import time; time.sleep(120)"], start_new_session=True)\n'
        f"pathlib.Path({str(child_pid)!r}).write_text(str(child.pid))\n"
    )
    assert server.run_script(str(script), name="owned", cwd=str(tmp_path), show_output=False) == "owned"
    process = server.standalone_processes["owned"]
    try:
        process.wait(timeout=10)
        pid = int(child_pid.read_text())
        assert psutil.pid_exists(pid)
        assert server.stop_script("owned")
        assert not psutil.pid_exists(pid) or psutil.Process(pid).status() == psutil.STATUS_ZOMBIE
        assert "owned" not in server.standalone_processes
    finally:
        if "owned" in server.standalone_processes:
            server.stop_script("owned")
