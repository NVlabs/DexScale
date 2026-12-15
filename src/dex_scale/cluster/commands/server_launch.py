"""Submit one server-owned launch operation per node over the external transport."""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from uuid import uuid4

from pydantic import JsonValue

from dex_scale.cluster.client import DexScaleClient, DexScaleClientError
from dex_scale.cluster.commands.launch import (
    STARTUP_UNCONFIRMED,
    _build_orchestrator_args,
    _release_claims,
    _shutdown_pools,
    _validate_gpus,
    _wait_for_scripts,
    _wait_for_startup,
    claim_launch_workers,
    name_launch_args,
    startup_timeout,
    validate_rendezvous,
)
from dex_scale.cluster.commands.setup import ASSET_FETCH_TIMEOUT_S, fetch_asset_trees, run_setup
from dex_scale.cluster.config import ExperimentConfig
from dex_scale.cluster.launch_provenance import launch_metadata_env


def run_server_launch(
    config: ExperimentConfig,
    servers: list[str],
    *,
    run_name: str,
    skip_setup: bool,
    wait: bool,
    shutdown_on_exit: bool,
    boot_timeout: float,
    profile_learner: bool,
    profile_delay: int,
    profile_duration: int,
    submit_only: bool = False,
) -> int:
    """Dispatch nodes concurrently; uncertain submissions are never retried.

    Fixed single-node submission needs one external request. Multi-node and elastic
    launches first discover a routable rendezvous IP for participating learners.
    With multi-node asset trees, the client claims all target workers, sets up their
    dependencies and fills every cache before any orchestrator can start rendezvous.
    Other launches prepare inside each server over in-pod loopback. Server operations
    still validate placement, verify claims and journal submission on every node.
    """
    if submit_only and wait:
        raise ValueError("--submit_only and --wait are mutually exclusive")
    world_size = len(servers)
    preclaimed = False
    try:
        if world_size > 1 and config.asset_trees:
            if not _validate_gpus(config, servers):
                print("GPU placement is invalid; no launch submitted.")
                return 1
            if not claim_launch_workers(config, servers, run_name, boot_timeout):
                return 1
            preclaimed = True
            if not skip_setup:
                run_setup(config, servers, strict_paths=True)
            # A warm node must not start its rendezvous clock while a cold peer downloads assets.
            fetch_asset_trees(config, servers, f"{run_name}_prefetch")
            skip_setup = True
        master_addr = "localhost"
        if world_size > 1 or config.get_per_node(0).elastic:
            master_addr = DexScaleClient(servers[0], timeout=30).discover_ip()
            selected_port = validate_rendezvous(servers, master_addr, config.master_port)
            config = config.model_copy(update={"master_port": selected_port})
        env = launch_metadata_env(config, servers)
        if config.wandb and os.environ.get("WANDB_API_KEY"):
            env["WANDB_API_KEY"] = os.environ["WANDB_API_KEY"]
        # Hooks are already resolved into argv; never import task classes in DexScaleServer.
        wire_config = config.model_dump(mode="json", exclude={"hooks"})
        submissions = []
        for rank, server in enumerate(servers):
            operation_id = str(uuid4())
            script_name = f"{run_name}_rank{rank}" if world_size > 1 else run_name
            args = _build_orchestrator_args(
                config,
                rank,
                world_size,
                master_addr,
                profile_learner=profile_learner,
                profile_delay=profile_delay,
                profile_duration=profile_duration,
            )
            args = name_launch_args(args, config.name, run_name, wandb=bool(config.wandb))
            payload = {
                "operation_id": operation_id,
                "config": wire_config,
                "node_rank": rank,
                "run_name": run_name,
                "script_name": script_name,
                "args": args,
                "env": env,
                "skip_setup": skip_setup,
                "boot_timeout": boot_timeout,
            }
            submissions.append((server, operation_id, script_name, payload))
    except DexScaleClientError as exc:
        if preclaimed:
            _release_claims(servers, run_name)
        print(f"Launch preparation failed before any submission: {exc}")
        return 1
    except BaseException:
        if preclaimed:
            _release_claims(servers, run_name)
        raise

    def submit(
        server: str, operation_id: str, script_name: str, payload: dict[str, JsonValue]
    ) -> tuple[str, str | None]:
        print(f"[{server}] Launch operation {operation_id} ({script_name})")
        try:
            result = DexScaleClient(server).launch_experiment(
                payload,
                # The server fetches the experiment's asset trees before it submits.
                timeout=max(60.0, boot_timeout + config.startup_timeout + 60.0)
                + (ASSET_FETCH_TIMEOUT_S if config.asset_trees else 0.0),
            )
            process = result.get("process")
            if (
                result.get("state") != "submitted"
                or not isinstance(process, dict)
                or process.get("name") != script_name
            ):
                raise DexScaleClientError("Launch did not return a matching submitted process", server)
            print(f"[{server}] Submitted {script_name}; server timings: {result['timings_s']}")
            return server, script_name
        except DexScaleClientError as exc:
            print(f"[{server}] Launch failed or acceptance is unknown: {exc}")
            print(f"  Inspect GET http://{server}/server/launch/{operation_id} before launching again.")
            return server, None

    with ThreadPoolExecutor(max_workers=max(1, len(servers))) as pool:
        results = list(pool.map(lambda item: submit(*item), submissions))
    launched = [(server, name) for server, name in results if name is not None]
    if len(launched) != len(servers):
        print("Launch incomplete. Accepted nodes remain active; inspect operation records before cleanup or retry.")
        return 1
    if not submit_only:
        code = _wait_for_startup(launched, startup_timeout(config, servers))
        if code and (code != STARTUP_UNCONFIRMED or not wait):
            if code == 1 and wait and shutdown_on_exit:
                _shutdown_pools(servers)
            return code
        if code == STARTUP_UNCONFIRMED:
            print("Startup unconfirmed; --wait continues monitoring accepted jobs until completion.")
    if not wait:
        print(f"Launch complete. Monitor: dex_scale logs {run_name} --servers {' '.join(servers)}")
        return 0
    code = _wait_for_scripts(launched)
    if shutdown_on_exit:
        _shutdown_pools(servers)
    return code
