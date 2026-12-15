"""CPU-only process/lifecycle probe, isolated from pytest's own process contexts."""

import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from uuid import uuid4

from dex_scale.utils.job_processes import JOB_TOKEN_ENV, job_processes
from dex_scale.utils.warm_broker import RemoteWarmProcess, WarmBroker
from dex_scale.utils.warm_process import WARM_ENV, WarmProcess, warm_learner_imports


def main() -> None:
    broker = WarmBroker()
    parent = broker.preload_pid
    assert "torch" not in sys.modules, "DexScaleServer must remain CPU/Torch-import free"
    assert warm_learner_imports() == parent
    with tempfile.TemporaryDirectory() as root:
        directory = Path(root)
        script = directory / "probe.py"
        script.write_text("""import json, os, torch
from dex_scale.utils.learner_preload import PRELOAD_PID
print(json.dumps({"pid": os.getpid(), "parent": PRELOAD_PID, "value": os.environ["PROBE_VALUE"],
                  "threads": torch.get_num_threads(), "cuda": torch.cuda.is_initialized(),
                  "sum": (torch.ones(3) + 1).sum().item()}), flush=True)
""")
        pids = []
        for value in ("first", "second"):
            env = {
                **os.environ,
                WARM_ENV: broker.address,
                JOB_TOKEN_ENV: uuid4().hex,
                "PROBE_VALUE": value,
                "OMP_NUM_THREADS": "2",
                "MKL_NUM_THREADS": "2",
            }
            child = WarmProcess([sys.executable, str(script)], env=env)
            output = child.stdout.read()
            errors = child.stderr.read()
            assert child.wait(10) == 0, errors
            row = json.loads(output)
            assert row["parent"] == parent and row["pid"] != parent
            assert row["value"] == value and row["sum"] == 6
            assert row["threads"] == 2 and row["cuda"] is False
            assert not job_processes(env[JOB_TOKEN_ENV])
            pids.append(row["pid"])
            child.stdout.close()
            child.stderr.close()
        assert len(set(pids)) == 2
        script.write_text("""import time
print("ready", flush=True)
time.sleep(60)
""")
        token = uuid4().hex
        child = WarmProcess([sys.executable, str(script)], env={**os.environ, JOB_TOKEN_ENV: token})
        assert child.stdout.readline().strip() == "ready"
        assert child.pid in {process.pid for process in job_processes(token)}
        os.killpg(child.pid, signal.SIGTERM)
        assert child.wait(10) == -signal.SIGTERM
        assert not job_processes(token)
        child.stdout.close()
        child.stderr.close()

        creator = subprocess.run(
            [sys.executable, str(Path(__file__).with_name("warm_process_owner.py")), str(script)],
            env={**os.environ, WARM_ENV: broker.address, JOB_TOKEN_ENV: uuid4().hex},
            capture_output=True,
            text=True,
            timeout=15,
        )
        assert creator.returncode == 0, creator.stderr
        owner = json.loads(creator.stdout)
        deadline = time.monotonic() + 10
        while True:
            status = broker.handle_request({"id": owner["id"], "action": "status"}, [])
            if status["returncode"] is not None:
                assert status["returncode"] == -signal.SIGKILL, status
                break
            assert time.monotonic() < deadline, "Creator death left a warm learner alive"
            time.sleep(0.05)

        # Both local ranks inherit imports, receive current job environment,
        # participate in a real Gloo collective, and release their job registrations.
        module = directory / "gloo_probe.py"
        module.write_text("""import json, os, sys, torch
import torch.distributed as dist
from dex_scale.utils.learner_preload import PRELOAD_PID
dist.init_process_group("gloo")
value = torch.tensor(dist.get_rank() + 1)
dist.all_reduce(value)
assert value.item() == 3
assert os.environ["PROBE_VALUE"] == "ddp"
assert torch.get_num_threads() == 2
# One write per rank: under unbuffered stdout, print() issues the text and the
# newline as separate writes, and the two ranks share this pipe.
sys.stdout.write("WARM_RANK=" + json.dumps({"parent": PRELOAD_PID, "rank": dist.get_rank()}) + "\\n")
sys.stdout.flush()
dist.destroy_process_group()
""")
        env = {
            **os.environ,
            WARM_ENV: broker.address,
            JOB_TOKEN_ENV: uuid4().hex,
            "PROBE_VALUE": "ddp",
            "PYTHONPATH": str(directory) + os.pathsep + os.environ.get("PYTHONPATH", ""),
            "OMP_NUM_THREADS": "2",
            "MKL_NUM_THREADS": "2",
        }
        command = [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            "--nproc_per_node",
            "2",
            "-m",
            "dex_scale.runners.warm_python",
            "gloo_probe",
        ]
        child = RemoteWarmProcess(command, env=env, address=broker.address)
        # Collect both streams concurrently to avoid a pipe-capacity deadlock.
        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(max_workers=2) as pool:
            stdout = pool.submit(child.stdout.read)
            stderr = pool.submit(child.stderr.read)
            code = child.wait(30)
            out, err = stdout.result(), stderr.result()
        assert code == 0, out + err
        ranks = [json.loads(match) for match in re.findall(r"WARM_RANK=(\{.*?\})", out)]
        assert {row["rank"] for row in ranks} == {0, 1}, out + err
        assert {row["parent"] for row in ranks} == {parent}, ranks
        assert not job_processes(env[JOB_TOKEN_ENV])
        child.stdout.close()
        child.stderr.close()
    broker.close()
    print("warm process checks passed")


if __name__ == "__main__":
    main()
