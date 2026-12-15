# Copyright (c) 2025, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# This work is made available under the NVIDIA License. See the LICENSE file in the
# repository root for its terms.

"""``dex_scale launch`` — launch experiment across cluster nodes."""

from __future__ import annotations

import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

from dex_scale.cluster.client import DexScaleClient, DexScaleClientError
from dex_scale.cluster.commands.setup import fetch_asset_trees, run_setup
from dex_scale.cluster.config import ExperimentConfig
from dex_scale.cluster.launch_provenance import launch_metadata_env
from dex_scale.cluster.output import print_status


def _server_host_port(server: str) -> tuple[str, str]:
    """Return (host, port) for a dex_server address like localhost:9000."""
    if server.startswith("[") and "]" in server:
        host, _, rest = server[1:].partition("]")
        port = rest[1:] if rest.startswith(":") else ""
        return host, port
    host, _, port = server.rpartition(":")
    if not host:
        return server, ""
    return host, port


def _is_loopback_host(host: str) -> bool:
    return host in {"localhost", "127.0.0.1", "::1"}


def _osmo_forwarded_ports(config: ExperimentConfig) -> set[str]:
    """Ports that look local but are OSMO tunnels to remote nodes."""
    import json

    if not config.osmo_config:
        return set()
    try:
        with open(config.osmo_config) as f:
            data = json.load(f)
    except FileNotFoundError:
        return set()
    except Exception:
        return set()
    return {
        str(entry.get("local_port"))
        for entry in data.get("dex_servers", [])
        if entry.get("local_port") is not None
    }


def _validate_local_learner_gpu_uniqueness(
    config: ExperimentConfig,
    servers: list[str],
) -> bool:
    """Reject duplicate learner GPUs across true-local multi-server launches.

    NCCL permits rank 0 on cuda:0 on machine A and rank 1 on cuda:0 on
    machine B. It does not permit two ranks in the same process group to bind
    the same physical GPU on one host. Multiple local DexScaleServers are just
    multiple worker pools on the same host, not separate NCCL nodes.
    """
    if len(servers) <= 1:
        return True

    osmo_ports = _osmo_forwarded_ports(config)
    seen: dict[str, tuple[int, str]] = {}
    ok = True

    for rank, server in enumerate(servers):
        host, port = _server_host_port(server)
        # OSMO port forwards use localhost:<port> on the launching machine but
        # execute learners on remote pods. Those may legitimately reuse cuda:N.
        if not _is_loopback_host(host) or port in osmo_ports:
            continue

        node = config.get_per_node(rank)
        for gpu in node.learner_gpus:
            if gpu in seen:
                prev_rank, prev_server = seen[gpu]
                print_status(
                    "\033[31mInvalid local multi-node learner placement:\033[0m "
                    f"rank {prev_rank} ({prev_server}) and rank {rank} "
                    f"({server}) both use {gpu} on this host."
                )
                ok = False
            else:
                seen[gpu] = (rank, server)

    if not ok:
        print(
            "\nNCCL requires one learner rank per physical GPU. Multiple "
            "local DexScaleServers share the same GPUs; they do not create new "
            "nodes. Use one local node config, assign globally disjoint "
            "learner_gpus across local ranks, or run the second DexScaleServer on "
            "a different machine/OSMO node."
        )
    return ok


def validate_rendezvous(servers: list[str], host: str, port: int) -> int:
    """Check reachability and select a port, without reserving it for torchrun.

    The listener must close before torchrun binds. A competing launch can win
    that handoff; rank zero's explicit is_host setting makes the collision fail
    instead of borrowing the competing job's store.
    """
    from concurrent.futures import ThreadPoolExecutor

    master = DexScaleClient(servers[0], timeout=60)
    listener = master.network_preflight('listen', port=port)
    token = listener['token']
    try:
        selected_port = listener.get('port')
        if type(selected_port) is not int or not 1 <= selected_port <= 65535:
            raise DexScaleClientError(
                "Server did not report its selected rendezvous port; update and restart DexScaleServer",
                servers[0],
            )
        if port and selected_port != port:
            raise DexScaleClientError("Server selected a different explicit rendezvous port", servers[0])

        def check(server: str) -> None:
            DexScaleClient(server, timeout=60).network_preflight('probe', host=host, port=selected_port, token=token)
        with ThreadPoolExecutor(max_workers=len(servers)) as pool:
            list(pool.map(check, servers))
    except Exception:
        try:
            master.network_preflight('close', token=token)
        except DexScaleClientError as exc:
            print(f"Rendezvous probe cleanup failed (listener expires automatically): {exc}")
        raise
    else:
        master.network_preflight('close', token=token)
    return selected_port


def _preset_tokens(flag: str, preset: str | dict[str, str] | None) -> list[str]:
    """One bare name for every rollout worker, or the pool's GPU:IDX:VALUE tokens."""
    if preset is None:
        return []
    if isinstance(preset, str):
        return [flag, preset]
    return [flag, *(f"{slot}:{name}" for slot, name in preset.items())]


def _recovery_run_id(config: ExperimentConfig) -> str | None:
    if config.wandb is None:
        return None
    run_id = config.wandb.run_id
    if config.wandb.resume_own_run and not run_id:
        workflow_id = os.environ.get("OSMO_WORKFLOW_ID")
        if not workflow_id:
            raise ValueError("wandb.resume_own_run needs a stable run id: set wandb.run_id or run under OSMO")
        run_id = f"{workflow_id}-{config.name}"
    return run_id


def _build_orchestrator_args(
    config: ExperimentConfig,
    rank: int,
    world_size: int,
    master_addr: str,
    profile_learner: bool = False,
    profile_delay: int = 30,
    profile_duration: int = 30,
) -> list[str]:
    """Translate ExperimentConfig into orchestrator CLI args."""
    unknown_tasks = set(config.per_task_args) - set(config.tasks)
    if unknown_tasks:
        raise ValueError(f"per_task_args names unknown tasks: {sorted(unknown_tasks)}")
    # Reserved slots (one_hot_width > 1) or a declared slot map need the multi-task orchestrator so a task
    # can be admitted later with `dex_scale rollout add`.
    is_multi_task = config.one_hot_width > 1 or config.task_slots is not None

    node = config.get_per_node(rank)
    if node.elastic and (world_size != 1 or config.learner != "dex_rl" or config.rollout != "dex_rl"):
        raise ValueError("Elastic launch currently supports one node with the dex_rl adapter")

    args = [
        "--learner", config.learner,
        "--rollout", config.rollout,
        "--total_envs", str(node.total_envs),
        "--envs_per_rollout", str(node.envs_per_rollout),
        "--seed", str(config.seed),
        "--experiment_name", config.name,
        "--startup_timeout", str(config.startup_timeout),
        "--learner_ready_timeout", str(config.learner_ready_timeout),
        "--rdzv_timeout", str(config.rdzv_timeout),
        "--pg_timeout", str(config.pg_timeout),
    ]
    if config.checkpoint:
        args.extend(["--checkpoint", config.checkpoint])
    # Pass each learner GPU separately (--learner_gpu is repeatable, dest=learner_gpus)
    for gpu in node.learner_gpus:
        args.extend(["--learner_gpu", gpu])
    if node.elastic:
        args.append("--elastic")

    # Task(s)
    if is_multi_task:
        # Multi-task: --rollout_task for each
        for task in config.node_tasks(rank):
            args.extend(["--rollout_task", task])
        args.extend(["--max_num_tasks", str(config.one_hot_width)])
        slots = config.task_slots
        if slots is None and world_size > 1:
            slots = {task: index for index, task in enumerate(dict.fromkeys(config.tasks))}
        if slots is not None:
            args.extend(["--task_index_map", json.dumps(slots, sort_keys=True)])
    else:
        # Single-task: --task
        args.extend(["--task", config.tasks[0]])

    # Rollout GPUs
    for gpu in node.rollout_gpus:
        args.extend(["--rollout_gpu", gpu])

    # Async-PPO knobs — per-node (required NodeConfig fields), emitted unconditionally.
    args.extend(["--capacity_slots", str(node.capacity_slots)])
    if node.learner_batch_slots is not None:
        args.extend(["--learner_batch_slots", str(node.learner_batch_slots)])
    args.extend(["--learner_inference_policy", node.learner_inference_policy])
    args.extend(["--frozen_policy_publish", node.frozen_policy_publish])
    args.extend(["--frozen_publish_drain_s", str(node.frozen_publish_drain_s)])
    args.extend(["--p2p_queue_size", str(node.p2p_queue_size)])
    args.extend(["--p2p_backpressure_timeout", str(node.p2p_backpressure_timeout)])
    if node.reload_modules:
        args.extend(["--reload_modules", *node.reload_modules])
    if node.rollout_stage == "reuse":
        args.extend(["--rollout_stage", node.rollout_stage])
    args.extend(["--rollout_policy_sync_strategy", node.rollout_policy_sync_strategy])
    if node.stale_timeout is not None:
        args.extend(["--stale_timeout", str(node.stale_timeout)])
    if node.metadata_lock_timeout_s is not None:
        args.extend(["--metadata_lock_timeout_s", str(node.metadata_lock_timeout_s)])
    import json as _json
    args.extend(["--replay_buffer", _json.dumps(node.buffer_args)])
    args.extend(_preset_tokens("--physics", node.physics))
    args.extend(_preset_tokens("--enable_cameras", node.camera_renderer))

    # Setup scripts (separate for rollout workers and learner)
    for script in config.rollout_setup_scripts:
        args.extend(["--rollout_setup_script", script])
    for script in config.learner_setup_scripts:
        args.extend(["--learner_setup_script", script])

    # Local multi-GPU learners also use torchrun rendezvous.
    args.extend(["--master_port", str(config.master_port)])
    # Distributed args
    if world_size > 1:
        args.extend([
            "--distributed",
            "--rank", str(rank),
            "--world_size", str(world_size),
            "--master_addr", master_addr,
        ])
    elif node.elastic:
        args.extend(["--master_addr", master_addr])

    # W&B — use config.name as the wandb run name so they match
    if config.wandb:
        args.extend(["--wandb_project", config.wandb.project])
        args.extend(["--wandb_entity", config.wandb.entity])
        wandb_name = config.wandb.name or config.name
        args.extend(["--wandb_name", wandb_name])
        # Run description / tags / group — the wandb.init(notes/tags/group)
        # triad. Only emit when set so we don't pollute the orchestrator
        # CLI with empty strings.
        if config.wandb.description:
            args.extend(["--wandb_notes", config.wandb.description])
        for tag in config.wandb.tags:
            args.extend(["--wandb_tag", tag])
        if config.wandb.group:
            args.extend(["--wandb_group", config.wandb.group])
        run_id = _recovery_run_id(config)
        if run_id:
            args.extend(["--wandb_run_id", run_id])
        if config.wandb.resume_own_run:
            args.append("--resume_own_run")

    # Task args
    task_args_list = config.build_task_args_list()
    if task_args_list:
        args.append("--task_args")
        args.extend(task_args_list)

    # Per-task args
    args.extend(config.build_per_task_args_list())

    # Learner and rollout lifecycle hooks (see dex_scale.lifecycle). One JSON-encoded
    # CLI arg carries the whole spec list; the orchestrator forwards it
    # to learner + rollout managers, which forward it to their runners.
    hooks_json = config.build_hooks_json()
    if hooks_json is not None:
        args.extend(["--hooks", hooks_json])
    # Commit-pinned asset trees (see dex_scale.utils.asset_trees); one JSON arg, forwarded like --hooks.
    if config.asset_trees:
        args.extend(["--asset_trees", json.dumps(config.asset_trees)])

    # Scheduled evaluation (see dex_scale.orchestration.evaluation_manager); one JSON arg.
    evaluation_json = config.build_evaluation_json()
    if evaluation_json is not None:
        args.extend(["--evaluation", evaluation_json])

    # Where co-trained students' normalizer statistics come from (dex_scale.utils.surgery_metadata); one JSON arg.
    if config.teacher_obs_stats is not None:
        args.extend(["--teacher_obs_stats", json.dumps(config.teacher_obs_stats)])

    # nsys profiling — learner side.
    if profile_learner:
        args.append("--profile_learner")
    if profile_delay != 30:
        args.extend(["--profile_delay", str(profile_delay)])
    if profile_duration != 30:
        args.extend(["--profile_duration", str(profile_duration)])

    return args


def _validate_gpus(config: ExperimentConfig, servers: list[str]) -> bool:
    """Validate rollout slots and the server-visible learner GPU ordinals."""
    from dex_scale.utils.gpu_layout import visible_gpu_count

    all_ok = True
    for rank, server in enumerate(servers):
        node = config.get_per_node(rank)
        requested_rollout = {int(g.split(":")[-1]) for g in node.rollout_gpus}
        client = DexScaleClient(server, timeout=30)
        try:
            pool = client.pool_status()
        except DexScaleClientError as e:
            raise DexScaleClientError(f"Pool status unavailable; GPU placement was not validated: {e}", server) from e

        if pool.get("status") == "error":
            raise DexScaleClientError(pool.get("message", "Pool status unavailable"), server)
        pool_data = pool.get("pool", {})
        gpu_pools = pool_data.get("gpu_pools", {})
        available = set()
        for k in gpu_pools:
            try:
                available.add(int(k))
            except (ValueError, TypeError):
                continue

        missing = requested_rollout - available
        if missing:
            print_status(f"\033[31m[{server}] Rollout GPU(s) cuda:{sorted(missing)} not in worker pool. "
                  f"Available: cuda:{sorted(available)}\033[0m")
            all_ok = False

        state = client.server_state()
        try:
            layout = state["gpu_layout"]
            if not layout["gpus"] and layout["errors"]:
                raise ValueError(f"Server GPU inventory is unavailable: {'; '.join(layout['errors'])}")
            learner_count = visible_gpu_count(layout["gpus"], layout["visibility"]["CUDA_VISIBLE_DEVICES"])
        except (KeyError, TypeError, ValueError) as exc:
            raise DexScaleClientError(f"Learner GPU placement was not validated: {exc}", server) from exc
        requested_learner = {int(g.split(":")[-1]) for g in node.learner_gpus}
        missing_learners = requested_learner - set(range(learner_count))
        if missing_learners:
            print(f"[{server}] Learner GPU(s) cuda:{sorted(missing_learners)} not visible to server. "
                  f"Visible logical ordinals: {list(range(learner_count))}")
            all_ok = False

    if all_ok:
        print_status("\033[32m✓ GPU validation passed\033[0m")
    return all_ok


def startup_timeout(config: ExperimentConfig, servers: list[str]) -> float:
    """Use the same startup budget as the orchestrator, including fleet rendezvous."""
    if len(servers) > 1 and config.learner_ready_timeout > 0:
        return config.rdzv_timeout + config.learner_ready_timeout + config.pg_timeout
    return config.startup_timeout


STARTUP_UNCONFIRMED = 2


def _wait_for_startup(
    server_to_script: list[tuple[str, str]], timeout: float, poll_interval: float = 2.0,
) -> int:
    """Return 0 for training, 1 for reported failure, or 2 for an unknown outcome."""
    print("Waiting for the first successful learner update on every node...")
    pending = list(server_to_script)
    deadline = time.monotonic() + timeout
    def read(server: str, name: str):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return None
        return DexScaleClient(server, timeout=min(30.0, remaining)).startup_status(name)

    with ThreadPoolExecutor(max_workers=max(1, min(32, len(pending)))) as pool:
        while pending and time.monotonic() < deadline:
            futures = {pool.submit(read, server, name): (server, name) for server, name in pending}
            for future in as_completed(futures):
                server, name = futures[future]
                try:
                    status = future.result()
                except DexScaleClientError as exc:
                    if exc.status_code in (400, 404, 409):
                        print(f"[{server}] Startup could not be confirmed for {name}: {exc}")
                        return STARTUP_UNCONFIRMED
                    print(f"[{server}] Startup status temporarily unavailable: {exc}")
                    continue
                if status is None:  # The shared deadline expired before this queued probe.
                    continue
                if status.get("state") == "training":
                    print(f"[{server}] ✓ Training started: {name} (first update completed)")
                    pending.remove((server, name))
                elif status.get("state") == "failed":
                    print(f"[{server}] ✗ Startup failed for {name}: {status.get('error', status)}")
                    return 1
                elif status.get("state") != "starting":
                    print(f"[{server}] Invalid startup status for {name}: {status}")
                    return STARTUP_UNCONFIRMED
            if pending:
                time.sleep(min(poll_interval, max(0.0, deadline - time.monotonic())))
    if pending:
        print(f"Startup confirmation timed out for {pending}. Accepted jobs were not cancelled; "
              "inspect status and logs before retrying.")
        return STARTUP_UNCONFIRMED
    return 0


def _wait_for_scripts(
    server_to_script: list[tuple[str, str]],
    poll_interval: float = 10.0,
) -> int:
    """Wait for all scripts and return their highest shell-style exit code.

    Signal exits use 128 + signal number; zero means every rank succeeded.

    Used by ``--wait``: the disaggregated single-job workflow drives
    OSMO task termination off of this function's exit code, so the
    OSMO task is marked failed iff the orchestrator was. Lost
    connections are retried for up to 60 seconds. An unreachable server
    or a removed script cannot establish completion and produces a nonzero
    exit code. Scripts are registered before their submission returns.
    """
    print()
    print(f"=== Waiting for {len(server_to_script)} rank(s) to finish ===")
    pending = list(server_to_script)
    final_codes: dict[tuple[str, str], int] = {}
    disconnected_since: dict[tuple[str, str], float] = {}
    while pending:
        next_pending = []
        for server, script_name in pending:
            client = DexScaleClient(server, timeout=10)
            try:
                resp = client.script_status(script_name)
                disconnected_since.pop((server, script_name), None)
                status = resp.get("script", resp) if isinstance(resp, dict) else None
                # Some servers return not-found as an HTTP-200 error envelope.
                # Missing status after an acknowledged submission is terminal.
                if not isinstance(status, dict) or type(status.get("running")) is not bool:
                    detail = resp.get("message", "script status is missing") if isinstance(resp, dict) else "invalid script status"
                    print(f"  [{server}] {script_name}: {detail}; completion could not be verified")
                    final_codes[(server, script_name)] = 1
                    continue
                if status["running"]:
                    next_pending.append((server, script_name))
                    continue
                rc = status.get("return_code")
                if type(rc) is not int:
                    print(f"  [{server}] {script_name}: exit code is missing or invalid; "
                          "completion could not be verified")
                    final_codes[(server, script_name)] = 1
                    continue
                # Popen reports signals as negative values; max(0, -9)
                # would otherwise hide a killed rank behind a successful peer.
                final_codes[(server, script_name)] = 128 - rc if rc < 0 else rc
                if rc == 0:
                    print_status(f"  [{server}] {script_name}: \033[32m✓ exited cleanly\033[0m")
                else:
                    err = status.get("error", "(no stderr captured)")
                    print_status(f"  [{server}] {script_name}: \033[31m✗ exit {rc}\033[0m")
                    if err:
                        print(f"    last stderr: {err.splitlines()[-1] if err else ''}")
            except DexScaleClientError as e:
                if e.status_code == 404:
                    print(f"  [{server}] {script_name}: script no longer registered; "
                          "completion could not be verified")
                    final_codes[(server, script_name)] = 1
                    continue
                now = time.monotonic()
                disconnected_at = disconnected_since.setdefault((server, script_name), now)
                if now - disconnected_at >= 60.0:
                    print(f"  [{server}] {script_name}: unreachable for 60s; "
                          "completion could not be verified")
                    final_codes[(server, script_name)] = 1
                else:
                    print(f"  [{server}] poll failed: {e} (retrying)")
                    next_pending.append((server, script_name))
        pending = next_pending
        if pending:
            time.sleep(poll_interval)

    return max(final_codes.values(), default=0)


def _shutdown_pools(servers: list[str]) -> None:
    """Send ``POST /pool/stop`` to each server. Best-effort: a failed
    request just logs and keeps going — the OSMO task wrapper will
    SIGTERM the ``dex_scale serve`` process anyway if shutdown didn't
    take, and the per-server failure shouldn't block the others.
    """
    print()
    print("=== Shutting down worker pools ===")
    for server in servers:
        client = DexScaleClient(server, timeout=10)
        try:
            client.pool_stop()
            print_status(f"  [{server}] \033[32m✓ pool stop requested\033[0m")
        except DexScaleClientError as e:
            print_status(f"  [{server}] \033[33m! pool stop failed: {e}\033[0m")


def _release_claims(servers: list[str], run_name: str) -> None:
    """Cancel unsubmitted launches, including claims whose reply was lost."""
    for server in servers:
        try:
            DexScaleClient(server, timeout=60).cancel_pending_launch(run_name)
        except DexScaleClientError as exc:
            print(f"[{server}] Pending launch cancellation unconfirmed for {run_name}: {exc}. "
                  "Inspect worker claims before retrying.")


def claim_launch_workers(
    config: ExperimentConfig, servers: list[str], run_name: str, boot_timeout: float
) -> bool:
    """Claim the launch's workers, cancelling partial claims if preparation cannot continue."""
    attempted: list[str] = []
    try:
        # Claim workers atomically (prevents race with concurrent launches).
        # The server refuses a claim with per-GPU ``"not_ready"`` while its
        # workers are still booting Isaac Sim, so retry those until
        # ``boot_timeout`` — a launch issued right after pool start must not
        # reach an orchestrator that discovers an empty worker pool. GPUs held
        # by another job abort immediately.
        for rank, server in enumerate(servers):
            attempted.append(server)
            node = config.get_per_node(rank)
            gpu_ids = [int(g.split(":")[-1]) for g in node.rollout_gpus]
            client = DexScaleClient(server, timeout=60)
            deadline = time.monotonic() + boot_timeout
            while True:
                try:
                    client.claim_workers(gpu_ids, run_name)
                    print(f"[{server}] Claimed GPUs {gpu_ids} for {run_name}")
                    break
                except DexScaleClientError as e:
                    if e.status_code == 404:
                        break  # server predates the claims endpoint
                    if e.status_code is None or e.status_code >= 500:
                        # A lost response is not a rejected claim. Read back ownership
                        # once; never repeat a mutation with unknown acceptance.
                        try:
                            claims = client.get_claims()["claims"]
                        except DexScaleClientError as read_error:
                            print(f"[{server}] Cannot reconcile claim: {read_error}")
                        else:
                            if all(claims.get(str(gpu)) == run_name for gpu in gpu_ids):
                                print(f"[{server}] Confirmed GPUs {gpu_ids} claimed after lost response")
                                break
                        print(f"[{server}] Claim acceptance remains unknown for {run_name}; "
                              "inspect worker claims before retrying. No training was submitted.")
                        _release_claims(servers[:rank + 1], run_name)
                        return False
                    unavailable = e.payload.get("unavailable") or {}
                    taken = {g: job for g, job in unavailable.items() if job != "not_ready"}
                    booting = sorted(g for g, job in unavailable.items() if job == "not_ready")
                    if e.status_code != 409 or taken:
                        if taken:
                            print_status(f"\033[31m[{server}] GPUs already claimed: {taken}\033[0m")
                            print("Another experiment is using these GPUs. Stop it first or use different GPUs.")
                        else:
                            print_status(f"\033[31m[{server}] Worker claim failed: {e}\033[0m")
                        _release_claims(servers[:rank], run_name)
                        return False
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        print_status(f"\033[31m[{server}] Workers on GPU {booting} still not ready "
                              f"after {int(boot_timeout)}s — aborting launch.\033[0m")
                        print("The pool may be stuck booting; check the pool log or "
                              "`dex_scale wait_ready`.")
                        _release_claims(servers[:rank], run_name)
                        return False
                    print(f"[{server}] Workers on GPU {booting} still booting — "
                          f"waiting ({int(remaining)}s left)")
                    time.sleep(5.0)
    except BaseException:
        _release_claims(attempted, run_name)
        raise
    return True


def name_launch_args(args: list[str], experiment_name: str, run_name: str, *, wandb: bool) -> list[str]:
    """Use one identity for claims, scripts, logs and W&B on every node."""
    result = []
    tokens = iter(args)
    for token in tokens:
        if token in {"--experiment_name", "--wandb_name", "--run_name"}:
            next(tokens)
        else:
            result.append(token)
    result.extend(["--experiment_name", experiment_name, "--run_name", run_name])
    if wandb:
        result.extend(["--wandb_name", run_name])
    return result


def validate_launch_placeholders(config: ExperimentConfig) -> None:
    """Reject unresolved example values after overrides, before contacting servers."""
    placeholder = re.compile(r"<[^<>]+>")
    if config.wandb is not None:
        entity = config.wandb.entity
        if placeholder.search(entity):
            raise ValueError(
                "Set wandb.entity to your W&B username or team in the experiment config, "
                "or set wandb=None there to disable logging. For dex_scale launch, "
                "use --set wandb.entity=NAME or --set wandb=null"
            )
    task_args = [("task_args", config.task_args)]
    task_args.extend((f"per_task_args.{task}", args) for task, args in config.per_task_args.items())
    for field, args in task_args:
        teacher = args.get("teacher_ckpt")
        if isinstance(teacher, str) and placeholder.search(teacher):
            raise ValueError(
                f"Replace {field}.teacher_ckpt={teacher!r} with a real checkpoint reference "
                f"in the experiment config. For dex_scale launch, "
                f"use --set {field}.teacher_ckpt=REFERENCE"
            )


def run_launch(config: ExperimentConfig, servers: list[str],
               skip_setup: bool = False,
               wait: bool = False,
               shutdown_on_exit: bool = False,
               boot_timeout: float = 600.0,
               profile_learner: bool = False,
               profile_delay: int = 30,
               profile_duration: int = 30,
               server_launch: bool = False,
               submit_only: bool = False) -> int:
    if submit_only and wait:
        raise ValueError("--submit_only and --wait are mutually exclusive")
    validate_launch_placeholders(config)
    _recovery_run_id(config)  # Validate before any worker claim or setup.
    world_size = len(servers)

    print()
    print(f"=== Launching {config.name} ===")
    print(f"  Nodes     : {world_size}")
    print(f"  Tasks     : {', '.join(config.tasks)}")
    print(f"  Learner   : {config.learner}")
    print(f"  Rollout   : {config.rollout}")
    print()

    # Generate run name (one name used everywhere: script, logs, W&B, claims).
    # CI exports DEX_RUN_BRANCH / DEX_RUN_COMMIT so the run name carries the
    # branch + commit under test — matching dex-rl's CI naming convention
    # (<branch>_<name>_<timestamp>_<commit>). Outside CI both are unset and the
    # name stays <config.name>_<timestamp>, byte-for-byte unchanged.
    from datetime import datetime
    ts = datetime.now().strftime('%Y%m%d_%H%M%S')
    branch = os.environ.get("DEX_RUN_BRANCH", "").strip()
    commit = os.environ.get("DEX_RUN_COMMIT", "").strip()
    branch_slug = branch.replace("/", "-").replace(" ", "-")  # W&B rejects '/'
    parts = ([branch_slug] if branch_slug else []) + [config.name, ts]
    if commit:
        parts.append(commit)
    run_name = "_".join(parts)
    print(f"  Run name: {run_name}")
    print()

    # 0. Pre-flight GPU check and claim workers
    if not _validate_local_learner_gpu_uniqueness(config, servers):
        print_status("\n\033[31mGPU validation failed. Fix the config or server pool and retry.\033[0m")
        return 1

    if server_launch:
        from dex_scale.cluster.commands.server_launch import run_server_launch

        return run_server_launch(
            config, servers, run_name=run_name, skip_setup=skip_setup, wait=wait, submit_only=submit_only,
            shutdown_on_exit=shutdown_on_exit, boot_timeout=boot_timeout,
            profile_learner=profile_learner, profile_delay=profile_delay, profile_duration=profile_duration,
        )

    try:
        valid_gpus = _validate_gpus(config, servers)
    except DexScaleClientError as exc:
        print(f"\nControl-plane preflight failed: {exc}. Check server/tunnel connectivity before retrying.")
        return 1
    if not valid_gpus:
        print("\nGPU placement is invalid. Fix the config or server pool and retry.")
        return 1

    if not claim_launch_workers(config, servers, run_name, boot_timeout):
        return 1

    # 1. Optionally run setup; the experiment's asset trees are fetched either way.
    try:
        if not skip_setup:
            run_setup(config, servers)
        fetch_asset_trees(config, servers, run_name)
    except DexScaleClientError as e:
        print_status(f"\033[31mSetup failed — {e}\033[0m")
        _release_claims(servers, run_name)
        return 1
    except BaseException:
        # No orchestrator has been submitted; an interrupted fetch must not strand its claims.
        _release_claims(servers, run_name)
        raise

    # 2. Discover a rendezvous address that late learners can reach too.
    if world_size > 1 or config.get_per_node(0).elastic:
        # ALWAYS go through the rank-0 dex_server's ``discover_ip``
        # endpoint, even when the user passed ``localhost:<port>``
        # addresses. With ``dex_scale osmo connect``'s port-forward
        # setup, ``localhost:8002`` on the launching machine is
        # mapped to OSMO node A's dex_server, and ``localhost:8003``
        # is mapped to node B's — they look local but the **learner
        # processes** live on the remote machines and have no way to
        # rendezvous via the launching host's ``localhost``.
        # ``discover_ip`` asks rank 0's dex_server "what IP can your
        # siblings reach you at?" — for OSMO that returns the node's
        # internal IP; for truly-local two-process tests it returns
        # 127.0.0.1, which still works.
        print("Discovering master IP...")
        client0 = DexScaleClient(servers[0])
        try:
            master_addr = client0.discover_ip()
            print(f"  Master IP: {master_addr}")
            selected_port = validate_rendezvous(servers, master_addr, config.master_port)
            config = config.model_copy(update={"master_port": selected_port})
        except DexScaleClientError as e:
            print_status(f"\033[31mError discovering master IP: {e}\033[0m")
            print("Set master_addr in config or ensure osmo CLI is available.")
            _release_claims(servers, run_name)
            return 1
    else:
        master_addr = "localhost"

    # 3. Build env vars
    try:
        env = launch_metadata_env(config, servers)
    except BaseException:
        # Workers are claimed by now; release them before propagating a provenance error or interrupt.
        _release_claims(servers, run_name)
        raise
    wandb_key = os.environ.get("WANDB_API_KEY")
    if wandb_key and config.wandb:
        env["WANDB_API_KEY"] = wandb_key

    # 4. Launch ranks
    print()
    launched: list[tuple[str, str]] = []  # (server, script_name) per rank
    for rank, server in enumerate(servers):
        client = DexScaleClient(server, timeout=60)
        script_args = _build_orchestrator_args(
            config, rank, world_size, master_addr,
            profile_learner=profile_learner,
            profile_delay=profile_delay,
            profile_duration=profile_duration,
        )
        script_args = name_launch_args(script_args, config.name, run_name, wandb=bool(config.wandb))
        script_name = f"{run_name}_rank{rank}" if world_size > 1 else run_name

        print(f"[Rank {rank}] Launching on {server} ...")
        try:
            result = client.run_script(
                script_path=config.resolved_runner,
                args=script_args,
                name=script_name,
                env=env if env else None,
            )
            # /run can return an HTTP-200 error envelope. Acceptance requires
            # the registered process identity, not merely an HTTP response.
            if not isinstance(result, dict):
                raise DexScaleClientError("Invalid submission response", server)
            if result.get("status") == "error":
                raise DexScaleClientError(result.get("message", "Submission failed"), server)
            process = result.get("process", result)
            accepted_name = process.get("name") if isinstance(process, dict) else None
            if not isinstance(accepted_name, str) or not accepted_name.strip():
                raise DexScaleClientError("Submission returned no registered process identity", server)
            print_status(f"[Rank {rank}] \033[32m✓ Submitted\033[0m (name: {accepted_name})")
            launched.append((server, accepted_name))
        except DexScaleClientError as e:
            print_status(f"[Rank {rank}] \033[31m✗ Failed: {e}\033[0m")
            # A failed response does not prove that the remote script never started.
            # Release only nodes where submission has not been attempted.
            _release_claims(servers[rank + 1:], run_name)
            print(f"Launch incomplete: submission failed for rank {rank} on {server}.")
            if launched:
                print("Previously accepted jobs remain active:")
                for accepted_server, accepted_name in launched:
                    print(f"  [{accepted_server}] {accepted_name}")
            print("Check server status before retrying; the failed request may have started a job.")
            return 1

        # Delay between ranks (rank 0 needs time to set up NCCL)
        if rank == 0 and world_size > 1:
            print(f"  Waiting 10s for rank 0 to initialize...")
            time.sleep(10)

    print()
    if not submit_only:
        rc = _wait_for_startup(launched, startup_timeout(config, servers))
        if rc and (rc != STARTUP_UNCONFIRMED or not wait):
            if rc == 1 and wait and shutdown_on_exit:
                _shutdown_pools(servers)
            return rc
        if rc == STARTUP_UNCONFIRMED:
            print("Startup unconfirmed; --wait continues monitoring accepted jobs until completion.")
    print("=== Launch complete ===")
    print()

    if not wait:
        print("Monitor with:")
        print(f"  dex_scale status --servers {' '.join(servers)}")
        print(f"  dex_scale logs {run_name} --servers {' '.join(servers)}")
        print()
        return 0

    # ``--wait`` path: block until every rank exits, then optionally
    # tear down the pools. The OSMO single-job workflow surfaces this
    # return code to the OSMO task wrapper, so a non-zero rc marks the
    # OSMO task failed.
    rc = _wait_for_scripts(launched)
    if shutdown_on_exit:
        _shutdown_pools(servers)
    print()
    print(f"=== Run finished with exit code {rc} ===")
    return rc
