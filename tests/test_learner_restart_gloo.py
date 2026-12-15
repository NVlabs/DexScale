"""Exercise two node launchers and four learner ranks through a fresh restart."""

from __future__ import annotations

import json
import os
import socket
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from uuid import uuid4

import psutil
import pytest

from dex_scale.lifecycle.learner_session import LearnerSession
from dex_scale.orchestration.learner_manager import LearnerManager

pytestmark = pytest.mark.replay_buffer


def test_two_node_ddp_group_restarts_with_fresh_sessions(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    with socket.socket() as reserved:
        reserved.bind(("", 0))
        port = reserved.getsockname()[1]
    name = f"gloo_lifecycle_{uuid4().hex}"
    script = Path(__file__).with_name("helpers") / "gloo_learner_lifecycle.py"
    build_command = LearnerManager._build_command

    def probe_command(manager: LearnerManager) -> list[str]:
        command = build_command(manager)
        runner = command.index("dex_scale.runners.learner")
        assert command[runner - 1] == "-m"
        command[runner] = script.stem
        return command

    monkeypatch.setattr(LearnerManager, "_build_command", probe_command)
    monkeypatch.setenv("PYTHONPATH", str(script.parent) + os.pathsep + os.environ.get("PYTHONPATH", ""))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setenv("GLOO_SOCKET_IFNAME", "lo")
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    monkeypatch.setenv("MKL_NUM_THREADS", "1")
    signals = []
    kill_group = os.killpg

    def record_signal(group: int, signal: int) -> None:
        signals.append((group, signal))
        kill_group(group, signal)

    monkeypatch.setattr("dex_scale.orchestration.learner_manager.os.killpg", record_signal)
    managers = [
        LearnerManager(
            task="cpu-probe", envs_per_rollout=1, learner_gpus=["cuda:0", "cuda:1"],
            logdir=str(tmp_path), buffer_name=name, experiment_name=name,
            distributed=True, rank=node, world_size=2, master_addr="127.0.0.1", master_port=port,
        )
        for node in range(2)
    ]
    records: list[dict] = []

    def log(stream, label: str) -> None:
        with (tmp_path / f"{label}.log").open("a") as output:
            for line in stream:
                output.write(line)

    try:
        with ThreadPoolExecutor(max_workers=2) as executor:
            assert all(executor.map(lambda manager: manager.start(output_callback=log), managers))
            for cycle in range(2):
                assert all(executor.map(lambda manager: manager.wait_for_ready(timeout=60), managers))
                sessions = [LearnerSession(manager.buffer_name).read() for manager in managers]
                for session in sessions:
                    assert session is not None and session.owner_count == 2
                current = [json.loads(path.read_text()) for path in tmp_path.glob("*_rank*.json")]
                current = [record for record in current if record["generation"] in {s.generation for s in sessions}]
                assert sorted(record["rank"] for record in current) == [0, 1, 2, 3]
                assert all(record["collective"] == 10 and record["world_size"] == 4 for record in current)
                assert all(record["pgid"] not in {manager.get_pid() for manager in managers} for record in current)
                print("isolated stop vote median/p95 (us by rank):",
                      [(round(record["vote_median_us"]), round(record["vote_p95_us"])) for record in current])
                if cycle:
                    assert not {record["pid"] for record in current} & {record["pid"] for record in records}
                records.extend(current)
                # One node sees the stop request later; no rank may leave a
                # training collective until the CPU boundary vote agrees.
                def stop_node(node: int) -> bool:
                    time.sleep(0.1 * node)
                    return managers[node].stop(sigint_timeout=60)

                time.sleep(0.15)
                assert all(executor.map(stop_node, range(2)))
                assert not signals, "healthy boundary stop must not interrupt training with a signal"
                for manager in managers:
                    endpoint = LearnerSession(manager.buffer_name).read()
                    assert endpoint.state == "waiting"
                    assert endpoint.drained_ranks == (0, 1)
                assert all(not psutil.pid_exists(record["pid"]) for record in current)
                stopped = [json.loads(path.read_text()) for path in tmp_path.glob("*_rank*.json")]
                stopped = [record for record in stopped if record["generation"] in {s.generation for s in sessions}]
                assert len({record["iterations"] for record in stopped}) == 1
                assert all(record["iterations"] > 0 for record in stopped)
                print(f"iteration stop vote mean: {sum(record['vote_seconds'] for record in stopped) / 4:.6f}s")
                if not cycle:
                    assert all(executor.map(lambda manager: manager.start_replacement(fresh_start=True), managers))
    finally:
        with ThreadPoolExecutor(max_workers=2) as executor:
            list(executor.map(lambda manager: manager.stop(sigint_timeout=10), managers))
        for path in Path("/tmp").glob(f"{name}*"):
            if path.is_file():
                path.unlink()
