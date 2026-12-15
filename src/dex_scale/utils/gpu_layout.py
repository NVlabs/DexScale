"""GPU identity and interconnect diagnostics, without CUDA initialization."""

from __future__ import annotations

import csv
import os
import re
import subprocess
from collections import Counter
from typing import TypedDict


class GPULayout(TypedDict):
    gpus: list[dict[str, str]]
    topology: str
    summary: str
    visibility: dict[str, str | None]
    errors: list[str]


def visible_gpu_count(gpus: list[dict[str, str]], mask: str | None) -> int:
    """Count logical learner devices from the server inventory and CUDA mask."""
    if not gpus:
        raise ValueError("Server GPU inventory is unavailable")
    if mask is None:
        return len(gpus)
    if mask.strip() in ("", "-1"):
        return 0
    selected: set[str] = set()
    selector_kind = None
    for token in mask.split(","):
        token = token.strip()
        if token.isascii() and token.isdecimal() and int(token) < len(gpus):
            kind, identity = "ordinal", str(int(token))
        elif token.startswith("GPU-"):
            matches = [gpu["uuid"] for gpu in gpus if gpu["uuid"].startswith(token)]
            if len(matches) != 1:
                raise ValueError(f"CUDA_VISIBLE_DEVICES entry {token!r} does not identify one GPU")
            kind, identity = "uuid", matches[0]
        else:
            raise ValueError(f"Cannot validate CUDA_VISIBLE_DEVICES entry {token!r} against server inventory")
        # SMI order need not be CUDA order, so it cannot disambiguate mixed selectors.
        if selector_kind is not None and selector_kind != kind:
            raise ValueError("Use only ordinals or only GPU UUIDs in CUDA_VISIBLE_DEVICES for validation")
        selector_kind = kind
        if identity in selected:
            raise ValueError(f"CUDA_VISIBLE_DEVICES selects GPU {token!r} more than once")
        selected.add(identity)
    return len(selected)


def _query(args: list[str]) -> tuple[str, str | None]:
    try:
        result = subprocess.run(
            ["nvidia-smi", *args],
            capture_output=True,
            text=True,
            timeout=3,
            check=True,
        )
        return re.sub(r"\x1b\[[0-9;]*m", "", result.stdout).strip(), None
    except (OSError, subprocess.TimeoutExpired, subprocess.CalledProcessError) as exc:
        return "", f"GPU layout query unavailable: {exc}"


def summarize_topology(topology: str) -> str:
    """Summarize GPU-only pair links and NUMA groups from an SMI topology table."""
    lines = topology.splitlines()
    if not lines:
        return "topology unavailable"
    header = lines[0].split()
    devices = [token for token in header if re.fullmatch(r"GPU\d+", token)]
    # NIC columns precede the CPU/NUMA affinity columns on multi-node machines.
    try:
        affinity_column = header.index("CPU")
    except ValueError:
        return "topology unavailable"
    links: Counter[str] = Counter()
    numa: dict[str, list[str]] = {}
    for line in lines[1:]:
        fields = line.split()
        if not fields or fields[0] not in devices:
            continue
        gpu = fields[0]
        row = devices.index(gpu)
        for other in devices[row + 1 :]:
            column = header.index(other) + 1
            if column < len(fields):
                links[fields[column]] += 1
        # One row field per device/NIC, then CPU affinity and NUMA affinity.
        numa_column = affinity_column + 2
        if numa_column < len(fields):
            numa.setdefault(fields[numa_column], []).append(gpu)
    groups = "; ".join(f"NUMA {node}=[{','.join(gpus)}]" for node, gpus in sorted(numa.items()))
    pairs = ",".join(f"{link}×{count}" for link, count in sorted(links.items()))
    return "; ".join(part for part in (groups, f"links {pairs}" if pairs else "") if part) or "topology unavailable"


def collect_gpu_layout() -> GPULayout:
    """Query container-visible SMI inventory, retaining failure diagnostics."""
    inventory, inventory_error = _query(
        [
            "--query-gpu=index,uuid,pci.bus_id,name",
            "--format=csv,noheader",
        ]
    )
    topology, topology_error = _query(["topo", "-m"])
    gpus = []
    errors = [error for error in (inventory_error, topology_error) if error]
    for row in csv.reader(inventory.splitlines(), skipinitialspace=True):
        if len(row) != 4:
            errors.append("Unexpected nvidia-smi inventory format")
            continue
        index, uuid, bus_id, name = (field.strip() for field in row)
        gpus.append({"smi_index": index, "uuid": uuid, "pci_bus_id": bus_id, "name": name})
    ids = ",".join(f"{gpu['smi_index']}={gpu['pci_bus_id']}" for gpu in gpus)
    summary = f"SMI [{ids}]; {summarize_topology(topology)}" if gpus else "GPU inventory unavailable"
    visibility = {
        name: os.environ.get(name)
        for name in (
            "CUDA_VISIBLE_DEVICES",
            "CUDA_DEVICE_ORDER",
            "NVIDIA_VISIBLE_DEVICES",
        )
    }
    if visibility["CUDA_VISIBLE_DEVICES"] is not None:
        summary += f"; CUDA_VISIBLE_DEVICES={visibility['CUDA_VISIBLE_DEVICES']}"
    return {"gpus": gpus, "topology": topology, "summary": summary, "visibility": visibility, "errors": errors}
