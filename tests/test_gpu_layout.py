"""GPU layout diagnostics preserve physical identity without initializing CUDA."""

import subprocess
from pathlib import Path
from unittest.mock import Mock

import pytest

from dex_scale.utils.gpu_layout import collect_gpu_layout, summarize_topology

TOPOLOGY = """GPU0 GPU1 GPU2 GPU3 NIC0 CPU Affinity NUMA Affinity GPU NUMA ID
GPU0 X PIX SYS SYS PIX 0-15 0 N/A
GPU1 PIX X SYS SYS PIX 0-15 0 N/A
GPU2 SYS SYS X PIX SYS 16-31 1 N/A
GPU3 SYS SYS PIX X SYS 16-31 1 N/A
NIC0 PIX PIX SYS SYS X
Legend:
SYS = Connection across NUMA nodes
"""


def test_topology_with_nics_summarizes_gpu_pairs_only():
    assert summarize_topology(TOPOLOGY) == "NUMA 0=[GPU0,GPU1]; NUMA 1=[GPU2,GPU3]; links PIX×2,SYS×4"


def test_unset_visibility_does_not_hide_inventory(monkeypatch):
    for key in ("NVIDIA_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES"):
        monkeypatch.delenv(key, raising=False)
    run = Mock(
        side_effect=[
            subprocess.CompletedProcess(
                [], 0, "4, GPU-first, 00000000:81:00.0, NVIDIA L40S\n7, GPU-last, 00000000:e1:00.0, NVIDIA L40S\n"
            ),
            subprocess.CompletedProcess([], 0, TOPOLOGY),
        ]
    )
    monkeypatch.setattr(subprocess, "run", run)
    result = collect_gpu_layout()
    assert [gpu["smi_index"] for gpu in result["gpus"]] == ["4", "7"]
    assert "4=00000000:81:00.0" in result["summary"]
    assert result["visibility"]["NVIDIA_VISIBLE_DEVICES"] is None
    assert all(call.kwargs["timeout"] == 3 for call in run.call_args_list)


def test_missing_smi_is_diagnostic_only(monkeypatch):
    monkeypatch.setattr(subprocess, "run", Mock(side_effect=FileNotFoundError("nvidia-smi")))
    result = collect_gpu_layout()
    assert result["gpus"] == []
    assert len(result["errors"]) == 2
    assert result["summary"].startswith("GPU inventory unavailable")


def test_boot_snapshot_is_cached_across_pool_restart(monkeypatch, capsys):
    from dex_scale.server.server import DexScaleServer
    from dex_scale.utils import gpu_layout

    query = Mock(
        return_value={
            "gpus": [{"smi_index": "0", "uuid": "GPU-first", "pci_bus_id": "00000000:81:00.0", "name": "NVIDIA L40S"}],
            "summary": "example",
            "visibility": {},
            "topology": "matrix",
            "errors": [],
        }
    )
    monkeypatch.setattr(gpu_layout, "collect_gpu_layout", query)
    server = DexScaleServer.__new__(DexScaleServer)
    server.gpu_layout = None
    server.worker_pool = Mock()
    server.start_worker_pool()
    server.start_worker_pool()
    query.assert_called_once()
    assert "nvidia-smi topo -m:\nmatrix" in capsys.readouterr().out


@pytest.mark.parametrize("retry_fails", [False, True])
def test_server_state_recovers_from_unavailable_boot_inventory(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    retry_fails: bool,
) -> None:
    from dex_scale.server.http_api import DexScaleServerHTTPAPI
    from dex_scale.server.server import DexScaleServer
    from dex_scale.utils import gpu_layout

    unavailable = {
        "gpus": [],
        "summary": "GPU inventory unavailable",
        "visibility": {},
        "topology": "",
        "errors": ["GPU layout query unavailable: temporary driver error"],
    }
    available = {
        "gpus": [{"smi_index": "0", "uuid": "GPU-first", "pci_bus_id": "00000000:81:00.0", "name": "NVIDIA L40S"}],
        "summary": "example",
        "visibility": {},
        "topology": "matrix",
        "errors": [],
    }
    snapshots = [unavailable, unavailable, available] if retry_fails else [unavailable, available]
    query = Mock(side_effect=snapshots)
    monkeypatch.setattr(gpu_layout, "collect_gpu_layout", query)
    monkeypatch.chdir(tmp_path)
    server = DexScaleServer.__new__(DexScaleServer)
    server.gpu_layout = None
    server.worker_pool = Mock()
    server.list_scripts = Mock(return_value=[])
    server.get_worker_pool_status = Mock(return_value={"gpu_pools": {}})
    server.get_worker_claims = Mock(return_value={})
    server.start_worker_pool()
    client = DexScaleServerHTTPAPI(server).app.test_client()

    if retry_fails:
        response = client.get("/server/state").get_json()
        assert response["gpu_layout"] == unavailable
        assert query.call_count == 2
    for _ in range(2):
        response = client.get("/server/state").get_json()
        assert response["gpu_layout"] == available
    assert query.call_count == len(snapshots)
    server.worker_pool.start.assert_called_once()


def test_status_displays_cached_summary(monkeypatch, capsys):
    from dex_scale.cluster.commands import status

    monkeypatch.setattr(
        status,
        "_query_server",
        lambda server: (
            server,
            {
                "gpu_layout": {"summary": "SMI [0=00000000:81:00.0]; links NV4×1"},
            },
            None,
        ),
    )
    status.run_status(["localhost:8000"])
    assert "GPUs    : SMI [0=00000000:81:00.0]; links NV4×1" in capsys.readouterr().out
