# Copyright (c) 2025, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# This work is made available under the NVIDIA License. See the LICENSE file in the
# repository root for its terms.

"""Shared helpers for the dex_scale CLI."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Optional

from dex_scale.cluster.config import ExperimentConfig


def expand_server_specs(specs: list[str]) -> list[str]:
    """Expand ``host:ports`` specs into one ``host:port`` address per server.

    ``ports`` is a comma-separated list of ports and inclusive ranges, so
    ``localhost:8016-8023``, ``localhost:8001,8004,8009`` and
    ``localhost:8001-8003,8009`` are all accepted alongside the plain
    ``localhost:9000``. Order is kept and duplicates are dropped, so a range
    that overlaps an explicit port names each server once.

    Raises:
        ValueError: a spec has no port, a non-numeric or out-of-range port,
            or a descending range.
    """
    addresses: list[str] = []
    for spec in specs:
        host, sep, ports = spec.rpartition(":")
        if not sep or not host or not ports:
            raise ValueError(f"server spec {spec!r} must be host:port, host:A-B or host:A,B,C")
        for part in ports.split(","):
            low, dash, high = part.partition("-")
            first, last = _port(spec, low), _port(spec, high) if dash else _port(spec, low)
            if last < first:
                raise ValueError(f"server spec {spec!r}: range {part} is descending")
            for port in range(first, last + 1):
                address = f"{host}:{port}"
                if address not in addresses:
                    addresses.append(address)
    return addresses


def _port(spec: str, text: str) -> int:
    if not text.isdigit() or not 1 <= int(text) <= 65535:
        raise ValueError(f"server spec {spec!r}: {text!r} is not a port in 1-65535")
    return int(text)


def load_config(config_path: str) -> ExperimentConfig:
    """Import a Python experiment config file and extract the ``config`` variable."""
    path = Path(config_path).resolve()
    if not path.exists():
        print(f"Error: Config file not found: {path}")
        sys.exit(1)

    spec = importlib.util.spec_from_file_location("experiment_config", path)
    if spec is None or spec.loader is None:
        print(f"Error: Cannot load module from {path}")
        sys.exit(1)

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    config = getattr(module, "config", None)
    if config is None:
        print(f"Error: No 'config' variable found in {path}")
        sys.exit(1)

    if not isinstance(config, ExperimentConfig):
        print(f"Error: 'config' must be an ExperimentConfig instance, got {type(config).__name__}")
        sys.exit(1)

    return config


def apply_overrides(config: ExperimentConfig, overrides: list[str]) -> ExperimentConfig:
    """Apply KEY=VALUE overrides to a config, returning a new instance.

    Supports dotted keys for nested fields:
        seed=123                          -> config.seed = 123
        per_node.learner_batch_slots=2048  -> config.per_node.learner_batch_slots = 2048
    """
    updates: dict = {}
    for item in overrides:
        if "=" not in item:
            print(f"Error: Invalid override '{item}' — expected KEY=VALUE")
            sys.exit(1)
        key, value = item.split("=", 1)

        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            pass

        parts = key.split(".")
        d = updates
        for part in parts[:-1]:
            d = d.setdefault(part, {})
        d[parts[-1]] = value

    data = config.model_dump()
    _deep_merge(data, updates)
    return ExperimentConfig.model_validate(data)


def _deep_merge(base: dict, override: dict) -> None:
    """Recursively merge override into base."""
    for k, v in override.items():
        if k in base and isinstance(base[k], dict) and isinstance(v, dict):
            _deep_merge(base[k], v)
        else:
            base[k] = v


def discover_servers() -> list[str]:
    """Discover server addresses from local registry and OSMO config.

    Thin wrapper over :func:`discover_servers_with_metadata` that drops
    everything but the address. Used by callers that don't care about
    workflow/host affinity. New code that needs to make placement
    decisions (multi-node selection, co-located dispatch) should use
    :func:`discover_servers_with_metadata` directly.
    """
    return [m["address"] for m in discover_servers_with_metadata()]


def discover_servers_with_metadata() -> list[dict]:
    """Discover servers + their OSMO workflow / host metadata.

    Returns a list of ``{address, port, workflow_name, task_name, host,
    source}`` dicts. ``workflow_name`` is ``None`` for entries that
    came from the local registry (no OSMO context). ``host`` is parsed
    from the OSMO description (``"Auto-discovered (my-pool)"``
    → ``"my-pool"``); it's ``None`` when the description
    doesn't carry that hint.

    Sources match :func:`discover_servers`:

    1. Local registry (/tmp/dex_servers/) — locally running DexScaleServers.
    2. OSMO config (osmo_dex_servers.json) — every entry, no health
       prefilter (downstream :func:`server_capacity` does a real
       reachability check).
    """
    import re

    seen_ports: set[int] = set()
    out: list[dict] = []

    # 1. Local registry (trusted — process is alive). No OSMO context.
    try:
        from dex_scale.server.server_registry import discover
        for entry in discover():
            port = entry["port"]
            if port not in seen_ports:
                seen_ports.add(port)
                out.append({
                    "address": entry["address"],
                    "port": port,
                    "workflow_name": None,
                    "task_name": None,
                    "host": None,
                    "source": "local",
                })
    except Exception:
        pass

    # 2. OSMO config — preserves workflow_name + parses host from description.
    p = osmo_config_path()
    if p is not None:
        try:
            data = json.loads(p.read_text())
        except Exception:
            data = {}
        for s in data.get("dex_servers", []):
            port = s["local_port"]
            if port in seen_ports:
                continue
            seen_ports.add(port)
            host = None
            desc = s.get("description") or ""
            m = re.search(r"\(([^)]+)\)", desc)
            if m:
                host = m.group(1).strip()
            out.append({
                "address": f"localhost:{port}",
                "port": port,
                "workflow_name": s.get("workflow_name"),
                "task_name": s.get("task_name"),
                "host": host,
                "source": "osmo",
            })

    return out


def osmo_config_path() -> Path | None:
    """Locate the selected fleet registry without consulting the imported checkout."""
    from dex_scale.utils.osmo_registry import registry_path

    path = registry_path()
    return path if path.exists() else None


def osmo_entry_for_server(server: str) -> dict | None:
    """The ``osmo_dex_servers.json`` entry whose forwarded port is ``server``'s, if any."""
    p = osmo_config_path()
    if p is None:
        return None
    port = server.split(":")[-1]
    data = json.loads(p.read_text())
    for entry in data.get("dex_servers", []):
        if str(entry["local_port"]) == port:
            return entry
    return None


def filter_idle_servers(servers: list[str]) -> list[str]:
    """Filter to servers that have no active jobs."""
    from dex_scale.cluster.client import DexScaleClient, DexScaleClientError

    idle = []
    for server in servers:
        try:
            client = DexScaleClient(server, timeout=5)
            state = client.server_state()
            claims = state.get("worker_claims", {})
            scripts = state.get("running_scripts", [])
            workers_total = state.get("workers_total", 0)
            workers_available = state.get("workers_available", 0)
            workers_busy = state.get("workers_busy", 0)
            workers_starting = state.get("workers_starting", max(0, workers_total - workers_available))
            if (
                not claims
                and not scripts
                and workers_busy == 0
                and workers_starting == 0
                and workers_available >= workers_total
            ):
                idle.append(server)
        except DexScaleClientError:
            continue
    return idle


def _worker_ready_for_jobs(worker: dict) -> bool:
    """Return True when a pool worker has initialized enough to accept jobs."""
    if "is_ready" in worker:
        return bool(worker.get("is_ready"))

    readiness_fields = {"status", "script_dir", "completed_dir", "failed_dir"}
    if not any(field in worker for field in readiness_fields):
        # Older DexScaleServers did not expose readiness metadata. Preserve
        # compatibility instead of hiding otherwise usable servers.
        return True

    return (
        worker.get("status") in {"idle", "busy"}
        and all(worker.get(field) for field in ("script_dir", "completed_dir", "failed_dir"))
    )


def server_capacity(server: str, *, timeout: float = 5) -> Optional[dict]:
    """Probe a server for current capacity. Returns ``None`` if unreachable.

    Result fields:

    - ``gpu_ids``: sorted list of GPU indices the worker pool has
      registered workers on. Drives placement filtering — the server
      must own every GPU the experiment's :class:`NodeConfig` requests.
    - ``claims``: ``{gpu_id: job_name}`` of currently-held workers.
    - ``running_scripts``: list of script names (orchestrators) on the
      server. Non-empty means a launch is in flight here.
    - ``is_idle``: True iff no claims AND no running scripts.

    The probe runs synchronously over a single ``DexScaleClient`` HTTP
    request; allow ~5s for OSMO's port-forward warm-ups (a fresh tunnel
    can take ~2s for the first request, then sub-100ms thereafter).
    """
    from dex_scale.cluster.client import DexScaleClient, DexScaleClientError

    try:
        c = DexScaleClient(server, timeout=timeout)
        pool = c.pool_status()
        state = c.server_state()
    except DexScaleClientError:
        return None

    gpu_ids = []
    for gpu_id, gpu_pool in pool.get("pool", {}).get("gpu_pools", {}).items():
        if not str(gpu_id).lstrip("-").isdigit():
            continue
        workers = gpu_pool.get("workers", [])
        if any(_worker_ready_for_jobs(worker) for worker in workers):
            gpu_ids.append(int(gpu_id))
    gpu_ids.sort()

    claims = state.get("worker_claims", {}) or {}
    running = state.get("running_scripts", []) or []
    workers_total = state.get("workers_total", 0)
    workers_available = state.get("workers_available", 0)
    workers_busy = state.get("workers_busy", 0)
    workers_starting = state.get("workers_starting", max(0, workers_total - workers_available))
    return {
        "gpu_ids": gpu_ids,
        "claims": claims,
        "running_scripts": running,
        "workers_busy": workers_busy,
        "workers_starting": workers_starting,
        "is_idle": not claims and not running and workers_busy == 0 and workers_starting == 0,
    }


def _required_gpus(per_node) -> set[int]:
    """The GPUs an :class:`NodeConfig` needs registered in the worker pool.

    Only includes ``rollout_gpus`` — those are the GPUs that need a
    dex_worker process attached (rollouts pull from the pool).

    The learner GPU is **deliberately excluded**: the learner runs as a
    separate process spawned by the orchestrator, it doesn't claim
    workers, so it doesn't need the GPU to be in the worker pool — only
    on the machine. The dex_server doesn't currently surface
    "physical-GPUs-on-machine," so we trust the launch's later
    ``_validate_gpus`` to emit a soft warning if ``learner_gpu``'s
    index is suspicious (higher than any pool GPU); a misconfigured
    learner GPU surfaces as a CUDA error at start-up rather than a
    silent auto-select rejection here.

    Mirrors the hard/soft split in ``commands/launch.py::_validate_gpus``
    so auto-select and launch agree on what's actually required.
    """
    return {int(g.split(":")[-1]) for g in per_node.rollout_gpus}


def auto_select_servers(
    config: ExperimentConfig,
    *,
    num_nodes: Optional[int] = None,
    verbose: bool = True,
) -> list[str]:
    """Pick a set of servers that satisfy *config*'s requirements.

    Selection follows the request from the user:

    1. **Workflow affinity**: for multi-node experiments, prefer servers
       that came from the *same* OSMO workflow (e.g. all entries with
       ``workflow_name == "dex_server_run_multi-13"``). Same-workflow
       servers are typically on adjacent compute nodes with fast
       interconnect — the right place for DDP. Falls back to same-host
       grouping, then to mixed selection.
    2. **Capacity**: drop servers that can't supply every GPU the
       :class:`NodeConfig` config requests (rollout GPUs + learner GPU).
       Then drop servers whose pool is currently claimed by another
       job — running on a partially-claimed server fails downstream
       in :func:`_validate_gpus`.
    3. **Idle-first**: among workflows that survive (1) + (2), prefer
       the one with the most servers idle right now. Ties broken by
       (more total servers, then alphabetical workflow_name).

    Args:
        config: The :class:`ExperimentConfig` for the launch. Used to
            derive ``num_nodes`` (when not passed) via
            ``config.world_size``, and to read the per-node GPU layout.
        num_nodes: Override for the number of nodes to pick. When
            ``None``, uses ``config.world_size``.
        verbose: When True, prints the auto-selection trace so the user
            can see why each server was picked or rejected.

    Returns the chosen list of ``"host:port"`` addresses (length
    ``num_nodes``), or ``[]`` if no satisfying set exists. The caller
    is expected to ``sys.exit`` with a helpful message in that case.
    """
    if num_nodes is None:
        num_nodes = config.world_size

    metadata = discover_servers_with_metadata()
    if not metadata:
        if verbose:
            print("[auto-select] No servers discovered. "
                  "Start a DexScaleServer or set up OSMO port-forwards.")
        return []

    if verbose:
        wfs = sorted({m["workflow_name"] for m in metadata if m["workflow_name"]})
        print(f"[auto-select] Discovered {len(metadata)} server(s) "
              f"across {len(wfs)} OSMO workflow(s); need {num_nodes} node(s).")

    # 1. Capacity probe — fail-soft per server. Only rollout GPUs are
    #    required (workers must exist for those); learner GPU need only
    #    be a valid CUDA device on the machine, which the worker pool
    #    doesn't track. ``commands/launch.py::_validate_gpus`` emits a
    #    soft warning post-claim if the learner GPU looks suspicious.
    required_rollout = _required_gpus(config.get_per_node(0))
    eligible: list[dict] = []
    for m in metadata:
        cap = server_capacity(m["address"])
        if cap is None:
            if verbose:
                print(f"  ✗ {m['address']:24s}  unreachable")
            continue
        if not required_rollout.issubset(cap["gpu_ids"]):
            missing = sorted(required_rollout - set(cap["gpu_ids"]))
            if verbose:
                print(f"  ✗ {m['address']:24s}  rollout GPU(s) {missing} "
                      f"have no worker in pool (has cuda:{cap['gpu_ids']})")
            continue
        eligible.append({**m, **cap})
        if verbose:
            tag = "idle" if cap["is_idle"] else f"busy ({len(cap['claims'])} claim(s))"
            wf = m["workflow_name"] or "(local)"
            print(f"  • {m['address']:24s}  {tag:18s}  workflow={wf}")

    if len(eligible) < num_nodes:
        if verbose:
            print(f"[auto-select] Only {len(eligible)} eligible "
                  f"server(s); need {num_nodes}.")
        return []

    # 2. Single-node: short-circuit to the first idle eligible server.
    if num_nodes == 1:
        idle = [s for s in eligible if s["is_idle"]]
        choice = (idle or eligible)[0]
        if verbose:
            print(f"[auto-select] Picked {choice['address']} "
                  f"({'idle' if choice['is_idle'] else 'busy'}).")
        return [choice["address"]]

    # 3. Multi-node: rank workflow groups by affinity + idle-coverage.
    by_wf: dict[str, list[dict]] = {}
    for s in eligible:
        by_wf.setdefault(s["workflow_name"] or "__unmatched__", []).append(s)

    def _score(group: list[dict]) -> tuple:
        idle_count = sum(1 for s in group if s["is_idle"])
        # Prefer groups where ALL the slots we need are idle right now,
        # then more idle servers overall, then larger groups.
        return (
            -(idle_count >= num_nodes),  # full-coverage groups first
            -idle_count,
            -len(group),
        )

    ranked = sorted(by_wf.values(), key=_score)

    # 3a. Try same-workflow groups first.
    for group in ranked:
        # Skip the synthetic "no workflow" bucket here — it's
        # cross-source by construction, no affinity claim.
        if group[0]["workflow_name"] is None:
            continue
        idle_in_group = [s for s in group if s["is_idle"]]
        if len(idle_in_group) >= num_nodes:
            chosen = idle_in_group[:num_nodes]
            if verbose:
                wf = chosen[0]["workflow_name"]
                hosts = sorted({s["host"] or "?" for s in chosen})
                print(f"[auto-select] Same-workflow match: {wf} "
                      f"({num_nodes}/{len(group)} idle on host(s) {hosts}).")
            return [s["address"] for s in chosen]

    # 3b. Same-host fallback (covers local registry entries and OSMO
    # workflows spread across hosts where one host has a fat dex_server).
    by_host: dict[str, list[dict]] = {}
    for s in eligible:
        if s["host"]:
            by_host.setdefault(s["host"], []).append(s)
    for host, group in sorted(by_host.items(), key=lambda kv: _score(kv[1])):
        idle_in_host = [s for s in group if s["is_idle"]]
        if len(idle_in_host) >= num_nodes:
            chosen = idle_in_host[:num_nodes]
            if verbose:
                print(f"[auto-select] Same-host match: {host} "
                      f"({num_nodes}/{len(group)} idle).")
            return [s["address"] for s in chosen]

    # 3c. Last resort — pick across workflows, idle-first.
    idle_first = sorted(eligible, key=lambda s: (not s["is_idle"], s["address"]))
    chosen = idle_first[:num_nodes]
    if verbose:
        wfs = sorted({s["workflow_name"] or "(local)" for s in chosen})
        print(f"[auto-select] No same-workflow / same-host match; "
              f"spreading across workflows {wfs}.")
    return [s["address"] for s in chosen]


def resolve_servers(
    config: Optional[ExperimentConfig],
    explicit_servers: Optional[list[str]],
    *,
    num_nodes: Optional[int] = None,
) -> list[str]:
    """Resolve a server list for launch.

    Priority order:

    1. ``--servers`` from the CLI, if given.
    2. :meth:`ExperimentConfig.get_servers` if the config declares them
       (raises ``ValueError`` by default — kept for future config
       extensions).
    3. :func:`auto_select_servers` — picks a set of *config.world_size*
       servers with workflow / host affinity and capacity checks. This
       is the new default when nothing else is specified.
    4. Plain :func:`discover_servers` fallback when no config is
       available (e.g. status / cleanup commands without a config file).
    """
    if explicit_servers:
        return explicit_servers
    if config:
        try:
            return config.get_servers()
        except ValueError:
            pass
        chosen = auto_select_servers(config, num_nodes=num_nodes)
        if chosen:
            return chosen
        print("Error: No suitable servers found. "
              "Use --servers, set node_selection in config, or start a "
              "DexScaleServer with sufficient GPUs.")
        sys.exit(1)
    discovered = discover_servers()
    if discovered:
        return discovered
    print("Error: No servers found. Use --servers, set node_selection in config, or start a DexScaleServer.")
    sys.exit(1)
