# Copyright (c) 2025, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# This work is made available under the NVIDIA License. See the LICENSE file in the
# repository root for its terms.

"""``dex_scale`` — the one command for running and operating DexScale.

Command groups:

- experiments: ``launch``, ``stop``, ``status``, ``logs``, ``sweep``, ``dashboard``
- dependencies on the servers: ``setup``, ``sync``, ``cleanup``, ``reload_prefix``
- this machine: ``clean`` (kill stray DexScale processes)
- the servers themselves: ``serve`` (start one here), ``pool``, ``server``, ``wait_ready``
- live rollouts of a running job: ``rollout``
- learner processes within a running job: ``learner``
- transport and libraries: ``osmo``, ``policy``

Every multi-word flag and subcommand is spelled with underscores
(``--num_nodes``, ``wait_ready``); ``dex_scale <command> --help`` lists the rest.
"""

from __future__ import annotations

import argparse
import json
import math
import shlex
import sys
from dataclasses import replace

from dex_scale import __version__
from dex_scale.cluster.helpers import (
    apply_overrides,
    discover_servers,
    filter_idle_servers,
    load_config,
    resolve_servers,
)

_SERVER_SPEC_HELP = " Each token is host:port, host:A-B or host:A,B,C (e.g. localhost:8016-8023)."


class _ServerSpecs(argparse.Action):
    """Expand server specs at parse time so every command sees plain host:port addresses."""

    def __call__(self, parser, namespace, values, option_string=None):
        from dex_scale.cluster.helpers import expand_server_specs

        try:
            setattr(namespace, self.dest, expand_server_specs(values))
        except ValueError as e:
            raise argparse.ArgumentError(self, str(e)) from e


def _servers_arg(p: argparse.ArgumentParser, help: str = "Server addresses (e.g. localhost:9000).") -> None:
    p.add_argument("--servers", nargs="+", action=_ServerSpecs, help=help + _SERVER_SPEC_HELP)


def _positive_seconds(value: str) -> float:
    seconds = float(value)
    if not math.isfinite(seconds) or seconds <= 0:
        raise argparse.ArgumentTypeError("timeout must be a finite positive number of seconds")
    return seconds


def _viewer_url(value: str) -> str:
    from dex_scale.server.recorder_control import check_viewer_url

    try:
        return check_viewer_url(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError(str(error)) from None


def _asset_trees_json(value: str) -> dict[str, str]:
    try:
        trees = json.loads(value)
    except json.JSONDecodeError as error:
        raise argparse.ArgumentTypeError(f"--asset_trees is not JSON: {error}") from None
    if not isinstance(trees, dict) or not all(isinstance(t, str) and isinstance(r, str) for t, r in trees.items()):
        raise argparse.ArgumentTypeError("--asset_trees must be a JSON object of tree name -> pinned root")
    return trees


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="dex_scale",
        description="Run and operate DexScale: launch experiments on DexScaleServers, "
        "manage their worker pools and dependencies, and inspect results.",
    )
    parser.add_argument("--version", action="version", version=f"dex_scale {__version__}")
    sub = parser.add_subparsers(dest="command", metavar="<command>")

    # --- serve ---
    from dex_scale.runners import worker_pool

    p = sub.add_parser(
        "serve",
        help="Start a DexScaleServer with its Isaac Sim worker pool on this machine "
        "(run under the Isaac Sim Python interpreter).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=worker_pool.EPILOG,
    )
    worker_pool.add_arguments(p)

    # --- dashboard ---
    p = sub.add_parser("dashboard", help="Live cluster dashboard (terminal or --web).")
    _servers_arg(p)
    p.add_argument("--web", action="store_true", help="Serve the web dashboard instead.")
    p.add_argument("--host", default=None,
                   help="Web dashboard bind address (default: 127.0.0.1). Controls are unauthenticated.")
    p.add_argument("--port", type=int, default=8080, help="Web dashboard port (default: 8080).")
    p.add_argument(
        "--recorder", type=str, default=None, metavar="HOST:PORT",
        help="Web only: the recorder worker the Policy Player drives, by its own HTTP endpoint "
             "(no DexScaleServer needed); without it the Policy Player is disabled. --servers becomes optional.",
    )
    p.add_argument(
        "--viewer", type=_viewer_url, default=None, metavar="URL",
        help="Web only: rerun web viewer URL to embed for --recorder when the derived host/ports are not reachable.",
    )
    p.add_argument("--refresh", type=int, default=5, help="Terminal refresh period in seconds.")

    # --- status ---
    p = sub.add_parser("status", help="Show cluster status, or a job's servers and GPU placement.")
    p.add_argument("config", nargs="?", metavar="NAME",
                   help="Exact experiment/run name for live GPU placement, or a config .py to check cluster deps.")
    p.add_argument("--json", action="store_true", help="Return job placement as JSON (requires NAME).")
    _servers_arg(p)

    # --- setup ---
    p = sub.add_parser(
        "setup",
        help="Bootstrap deps on cluster nodes (full path: clone missing repos, checkout branch, add to sys.path).",
    )
    p.add_argument("config", help="Config .py")
    _servers_arg(p)
    p.add_argument(
        "--reload",
        action="store_true",
        help="Also drop cached modules from sys.modules on both "
        "server and workers before re-adding the paths. Use when "
        "code in an existing dep was edited and you want the new "
        "code picked up without a pool restart. For pure-code-pull "
        "iteration use 'dex_scale sync' instead — it's faster "
        "(no re-clone, no setup-script registration).",
    )

    # --- sync ---
    p = sub.add_parser(
        "sync",
        help="Hot-reload deps on already-running servers. Pulls latest, "
        "drops cached modules, re-adds path. No clone, no pool "
        "restart, no relaunch. The daily iteration command.",
    )
    # ``config`` is optional — sync also runs in "direct" mode with
    # just ``--path`` + ``--branch`` for one-shot iteration on a single
    # repo without writing a full ExperimentConfig.
    p.add_argument(
        "config",
        nargs="?",
        default=None,
        help="Experiment config .py (provides deps_root + dep list). "
        "Omit when using --path for ad-hoc single-repo sync.",
    )
    _servers_arg(p, "Required when no config is provided.")
    p.add_argument(
        "--deps",
        nargs="+",
        metavar="DEP_PATH",
        default=None,
        help="Sync only these deps from the config (matched by Dep.path). "
        "Default: every dep in config.deps. Ignored in direct mode.",
    )
    p.add_argument(
        "--branch",
        type=str,
        default=None,
        help="Check out this branch (overrides config's Dep.branch in "
        "config mode; sets the branch in direct mode). Useful for "
        "trying a feature branch without editing the config.",
    )
    p.add_argument(
        "--path",
        type=str,
        default=None,
        metavar="PATH",
        help="Direct mode — sync one repo at this absolute path on the "
        "remote, no config needed. Example: '/workspace/dex-rl'. "
        "Combine with --branch (required in this mode) and optionally "
        "--repo to clone if the dir doesn't exist yet.",
    )
    p.add_argument(
        "--repo",
        type=str,
        default=None,
        metavar="URL",
        help="Direct mode — full git URL to clone from if the --path "
        "directory doesn't exist on the remote. Otherwise unused.",
    )
    p.add_argument(
        "--no_pull",
        action="store_true",
        help="Skip git fetch/checkout/pull; just flush sys.modules and "
        "re-add paths. Use when you've edited files directly in the "
        "container or already manually pulled.",
    )
    p.add_argument(
        "--no_idle_check",
        action="store_true",
        help="Sync even if the server reports running scripts. By default "
        "sync refuses (reloading code under a running task corrupts "
        "the task's already-loaded modules).",
    )

    p = sub.add_parser("journal", help="Read persistent launch, stop and failure events.")
    _servers_arg(p, "Read journals from these servers; omitted reads the local journal.")
    p.add_argument("--name", help="Exact run/script name")
    p.add_argument("--limit", type=int, default=100, help="Recent events per server (1-10000)")
    p.add_argument("--json", action="store_true")

    # --- launch ---
    p = sub.add_parser("launch", help="Launch an experiment config on one or more servers.")
    p.add_argument("config", help="Config .py")
    _servers_arg(p, "Explicit server addresses (skips auto-selection).")
    p.add_argument("--all", action="store_true", help="Use every discovered server.")
    p.add_argument("--num_servers", type=int, help="Pick first N idle servers (legacy; no affinity).")
    p.add_argument(
        "--num_nodes",
        type=int,
        help="Auto-pick N servers with workflow / host affinity "
        "and capacity checks. Overrides config.world_size. "
        "If omitted, auto-selection uses config.world_size.",
    )
    p.add_argument("--skip_setup", action="store_true", help="Assume deps are already set up on the servers.")
    p.add_argument("--submit_only", action="store_true",
                   help="Return after submission instead of confirming the first learner update; incompatible with --wait.")
    p.add_argument("--server_launch", action="store_true", help="Run validation, claims and setup inside each server (requires updated servers).")
    p.add_argument(
        "--boot_timeout",
        type=float,
        default=600.0,
        help="Max seconds to wait for workers on the requested rollout "
        "GPUs to finish booting before aborting the launch (default: "
        "600). Isaac Sim workers take minutes to come up after the "
        "pool starts.",
    )
    p.add_argument(
        "--set",
        nargs="+",
        metavar="KEY=VALUE",
        help="Override config fields (dotted keys, e.g. per_node.envs_per_rollout=2048).",
    )
    p.add_argument(
        "--physics",
        nargs="+",
        metavar="NAME",
        help="Override every node's physics selection after --set. Use one task preset "
        "or GPU:IDX:NAME entries; omission preserves the config.",
    )
    p.add_argument(
        "--enable_cameras",
        dest="camera_renderer",
        nargs="+",
        metavar="RENDERER",
        help="Override every node's camera renderer after --set: rtx, isaacsim_rtx or "
        "newton_renderer, or GPU:IDX:NAME entries. Requires a renderer value and "
        "an already capable worker; omission preserves the config.",
    )
    p.add_argument("--reload_modules", nargs="+", metavar="MODULE",
                   help="Reload selected task modules before the next rollout job.")
    p.add_argument(
        "--rollout_stage",
        choices=("fresh", "reuse"),
        default=None,
        help="Override every node's rollout_stage after --set; omission preserves the config "
        "(fresh by default). Reuse keeps a compatible simulator stage between experiments.",
    )
    p.add_argument(
        "--wait",
        action="store_true",
        help="Block until every rank exits; propagate worst non-zero "
        "return code as this command's exit code. Used by "
        "disaggregated single-job OSMO workflows.",
    )
    p.add_argument(
        "--shutdown_on_exit",
        action="store_true",
        help="After --wait returns, POST /pool/stop on each server so "
        "the worker pool tears itself down. Useful when the "
        "OSMO task should exit (and free its GPU slot) as soon "
        "as the one job finishes.",
    )
    # nsys profiling — learner side. Rollout side lives on ``dex_scale serve``
    # via --enable_profiling / --profile_worker.
    p.add_argument("--profile_learner", action="store_true", help="Wrap the learner subprocess in nsys profile.")
    p.add_argument(
        "--profile_delay",
        type=int,
        default=30,
        help="Seconds to wait before nsys starts capturing (default: 30). "
        "Bump to ~300 for Isaac Sim workloads so capture lands in steady-state.",
    )
    p.add_argument("--profile_duration", type=int, default=30, help="Seconds of nsys capture window (default: 30).")

    # --- wait_ready ---
    p = sub.add_parser("wait_ready", help="Block until worker pools are booted.")
    p.add_argument(
        "--servers",
        nargs="+",
        required=True,
        action=_ServerSpecs,
        help="Server addresses to wait on (e.g. localhost:9000)." + _SERVER_SPEC_HELP,
    )
    p.add_argument("--timeout", type=float, default=600.0, help="Max seconds to wait before failing (default: 600).")
    p.add_argument(
        "--min_workers",
        type=int,
        default=None,
        help="Require at least N healthy workers per server instead of the full desired pool count.",
    )
    p.add_argument("--poll_interval", type=float, default=5.0,
                   help="Seconds between worker-pool readiness checks; does not control learner batch polling.")

    # --- sweep ---
    p = sub.add_parser(
        "sweep", help="Hyperparameter sweep over a config.",
        description=(
            "Runs each trial through completion and waits for worker GPU claims to be released "
            "before reusing its server. A server with unconfirmed cleanup is removed from this "
            "sweep; pending trials fail if no servers remain."
        ),
    )
    p.add_argument("config", help="Config .py")
    p.add_argument("--sweep", required=True, help="Sweep .yaml")
    _servers_arg(p)
    p.add_argument("--all", action="store_true")
    p.add_argument("--num_servers", type=int)
    p.add_argument("--count", type=int, default=10)

    # --- stop ---
    p = sub.add_parser("stop", help="Stop one active experiment or exact run and its _rankN scripts; refuse ambiguous names.")
    p.add_argument("name", help="Experiment name, exact run name or config .py")
    _servers_arg(p)

    # --- learner ---
    p = sub.add_parser("learner", help="Inspect, stop or start a learner group while keeping rollouts loaded")
    learner_sub = p.add_subparsers(dest="learner_command", required=True)
    actions = {
        "status": "Inspect every node's learner process and lifecycle state.",
        "stop": "Stop learner processes and release their allocations; keep rollouts loaded.",
        "start": "Start fresh learner processes after a clean stop, keeping rollout environments.",
        "restart": "Stop and start the complete learner group in one coordinated operation.",
        "modify": "Apply supported learner changes at an update boundary without restarting.",
        "abort": "Release an interrupted lifecycle operation after cleanup.",
        "complete": "Recover final completion acknowledgements for ready learners.",
        "resize": "Add learners on the listed GPUs, or remove them with --shrink.",
    }
    for action, help_text in actions.items():
        command = learner_sub.add_parser(action, help=help_text)
        command.add_argument("name", help="Exact experiment or run name (no prefix matching)")
        command.add_argument(
            "--servers",
            nargs="+",
            action=_ServerSpecs,
            help="DexScaleServer addresses to search for the job; otherwise discover locally." + _SERVER_SPEC_HELP,
        )
        command.add_argument("--json", action="store_true", help="Print one machine-readable JSON result")
        if action != "status":
            command.add_argument(
                "--timeout",
                type=_positive_seconds,
                default=1000.0 if action in ("start", "restart") else 120.0,
                help="Per-phase wait limit in seconds; timeout does not cancel an operation",
            )
        if action in ("start", "restart"):
            source = command.add_mutually_exclusive_group(required=True)
            source.add_argument("--checkpoint", help="Checkpoint path on the learner server")
            source.add_argument("--fresh_start", action="store_true", help="Explicitly reset training state")
            command.add_argument(
                "--config", dest="learner_config", help="Optional learner-only YAML overrides on each learner server"
            )
        if action == "modify":
            command.add_argument("--config", required=True, help="Python experiment config, resolved locally as for launch")
            command.add_argument("--checkpoint", help="Explicit checkpoint path on every learner node; policy weights only by default")
            command.add_argument("--restore_training_state", action="store_true", help="Explicitly restore full checkpoint training state")
        if action in ("abort", "complete"):
            command.add_argument(
                "--operation_id", required=True, help="Recover the named lifecycle operation after checking status"
            )
        if action == "resize":
            command.add_argument("--server", required=False, default=None, metavar="HOST:PORT",
                                 help="Server whose learner GPU placement will change")
            command.add_argument("--gpus", nargs="+", required=True, metavar="cuda:N",
                                 help="Learner GPUs to add, or to remove with --shrink")
            command.add_argument("--shrink", action="store_true", help="Remove the listed learners and drain their buffers")
            command.add_argument("--collectors", nargs="+", default=None, metavar="cuda:M",
                                 help="Collector GPUs admitted on the node together with its first learner "
                                      "(required when --server names a node new to the job)")
            command.add_argument("--task", default=None,
                                 help="Task for those collectors (default: the job's lead task)")

    # --- logs ---
    p = sub.add_parser("logs", help="View an experiment's training logs.")
    p.add_argument("name", help="Experiment name, exact run name or config .py")
    _servers_arg(p)
    p.add_argument("--tail", type=int, default=50)
    p.add_argument("--stderr", action="store_true")
    p.add_argument("--workers", action="store_true", help="Also tail saved worker-slot logs (may include other jobs)")

    # --- cleanup ---
    p = sub.add_parser("cleanup", help="Remove a config's deps from the servers.")
    p.add_argument("config", help="Config .py")
    _servers_arg(p)

    # --- clean ---
    p = sub.add_parser(
        "clean",
        help="Kill stray DexScale processes on this machine (stuck workers, "
        "unreleased GPU memory) and report what else still holds a GPU.",
    )
    p.add_argument("--dry_run", action="store_true", help="List what would be killed and exit.")
    p.add_argument("--force", action="store_true", help="Skip the confirmation prompt.")
    p.add_argument(
        "--include",
        action="append",
        default=[],
        metavar="REGEX",
        help="Also kill processes whose command line matches REGEX (repeatable).",
    )

    # --- pool ---
    p = sub.add_parser(
        "pool",
        help="Worker pools: status / start / stop / restart, fanned out to servers in parallel.",
    )
    pool_sub = p.add_subparsers(dest="pool_command", required=True, metavar="<action>")
    pool_help = {
        "status": "Show each server's worker pool.",
        "start": "Start stopped worker pools (POST /pool/start).",
        "stop": "Stop worker pools; the serving process exits (POST /pool/stop).",
        "restart": "Restart worker pools (POST /pool/restart). Fans out so total "
        "wall time ≈ slowest server (Isaac Sim warmup ~3-5 min each).",
    }
    for action, help_text in pool_help.items():
        sp = pool_sub.add_parser(action, help=help_text)
        sp.add_argument(
            "servers_pos",
            nargs="*",
            metavar="SERVER",
            action=_ServerSpecs,
            help="Positional server addresses (e.g. localhost:8000 host:9001). "
            "Falls back to --servers, then discovered servers." + _SERVER_SPEC_HELP,
        )
        _servers_arg(sp, "Server addresses (alternative to positional).")
        sp.add_argument("--timeout", type=int, default=600, help="Per-server HTTP timeout in seconds (default: 600).")

    # --- server ---
    from dex_scale.cluster.commands import server as server_cmd

    p = sub.add_parser(
        "server",
        help="Talk to one DexScaleServer: health, state, scripts, errors, run a script, paths, OSMO file transfer.",
    )
    server_cmd.add_arguments(p)

    # --- rollout ---
    p = sub.add_parser("rollout", help="Admit, replace, remove or list collectors of a running job through its orchestrator")
    rollout_sub = p.add_subparsers(dest="rollout_command", required=True)
    rollout_actions = {
        "add": "Admit a collector for a task on an idle worker GPU of the job's node.",
        "replace": "Replace one collector, optionally reloading task modules; keep learner and replay alive.",
        "remove": "Interrupt one collector and release its GPU claim; the worker stays loaded.",
        "status": "List the collectors the node's orchestrator tracks.",
        "operation": "Read the journaled outcome of an add/remove/replace by its operation id (a lost reply is not a failure).",
    }
    for action, help_text in rollout_actions.items():
        command = rollout_sub.add_parser(action, help=help_text)
        command.add_argument("name", help="Exact experiment or run name (no prefix matching)")
        command.add_argument(
            "--servers",
            nargs="+",
            action=_ServerSpecs,
            help="The node running the job; otherwise discover locally." + _SERVER_SPEC_HELP,
        )
        command.add_argument("--json", action="store_true", help="Print one machine-readable JSON result")
        if action == "operation":
            command.add_argument("--operation_id", required=True, help="The id printed by the collector mutation command")
        if action not in ("status", "operation"):
            command.add_argument("--timeout", type=_positive_seconds, default=120.0,
                                 help="Wait limit in seconds; timeout does not cancel the request")
            command.add_argument("--server", metavar="HOST:PORT", default=None,
                                 help="DexScaleServer of another node of the job that hosts the collector "
                                      "(default: the coordinator node named by --servers)")
        if action == "add":
            command.add_argument("--task", required=True, help="Task name; multi-node jobs require a task declared at launch")
            command.add_argument("--gpu", required=True, metavar="cuda:N", help="Worker GPU for the new collector")
            command.add_argument("--per_task_args", nargs="*", default=None, metavar="KEY=VALUE",
                                 help="Override tokens for this task (fixed per task for the run)")
            command.add_argument("--asset_trees", type=_asset_trees_json, default=None, metavar="JSON",
                                 help="Asset trees the task reads, as in ExperimentConfig.asset_trees "
                                      "('{\"tree\": \"hf://datasets/ORG/REPO@COMMIT/FOLDER\"}'); they join "
                                      "the run's trees, and a tree the run reads must keep its root. "
                                      "Single-node runs only for new trees")
            command.add_argument("--wait", type=float, default=90.0, metavar="SECONDS",
                                 help="Hold the request until the collector runs or fails at startup "
                                      "(0 = return right after submission)")
        if action == "replace":
            command.add_argument("--config", metavar="DEPS.py",
                                 help="DepsConfig for task checkouts on this worker; requires explicit --reload_modules")
            command.add_argument("--reload_modules", nargs="*", default=None, metavar="MODULE",
                                 help="Exact task modules to reload in dependency order (omission inherits current selection)")
            command.add_argument("--wait", type=float, default=90.0, metavar="SECONDS",
                                 help="Wait for replacement setup (0 returns after submission); timeout does not cancel")
        if action in ("remove", "replace"):
            selector = command.add_mutually_exclusive_group(required=True)
            selector.add_argument("--gpu", metavar="cuda:N", help="GPU of the collector (use worker_id if more than one matches)")
            selector.add_argument("--worker_id", type=int, help="Tracked worker_id from rollout status")

    # --- eval ---
    from dex_scale.runners import eval_ctl

    p = sub.add_parser(
        "eval",
        help="Evaluate a running experiment's newest checkpoint on an idle worker, or list evaluations (server host).",
    )
    eval_ctl.add_arguments(p)

    # --- reload_prefix ---
    #
    # Manage the hot-reload include list on every alive worker. The
    # ScriptExecutor calls ``importlib.reload()`` only on modules whose
    # dotted name starts with one of these prefixes. New packages
    # cloned at runtime (e.g. an experimental fork of ``fabrics_sim``)
    # need their top-level name appended here, otherwise edits to that
    # package only land after a worker-pool restart.
    p = sub.add_parser(
        "reload_prefix",
        help="List / add / remove hot-reload module prefixes on workers.",
    )
    rp_sub = p.add_subparsers(dest="reload_prefix_command", required=True, metavar="<action>")

    p_list = rp_sub.add_parser("list", help="Show current prefixes per worker.")
    _servers_arg(p_list, "Servers to target. Defaults to discovered servers.")

    p_add = rp_sub.add_parser("add", help="Append one or more prefixes.")
    p_add.add_argument("prefix", nargs="+", help="Module prefix(es), e.g. 'dextrah' 'fabrics_sim'.")
    _servers_arg(p_add, "Servers to target. Defaults to discovered servers.")

    p_remove = rp_sub.add_parser("remove", help="Remove one or more prefixes.")
    p_remove.add_argument("prefix", nargs="+", help="Module prefix(es) to drop.")
    _servers_arg(p_remove, "Servers to target. Defaults to discovered servers.")

    # --- osmo (transport plumbing) ---
    #
    # Wraps ``scripts/osmo/osmo_port_forward.py`` so users don't have
    # to remember the script path or the submit / refresh / forward
    # sequence. ``serve`` and ``connect`` are intentionally separate
    # because submission can take several minutes to actually bring a
    # server up — you submit once, wait, then connect when ready.
    p = sub.add_parser("osmo", help="OSMO: start remote servers, connect port forwards, pull datasets.")
    osmo_sub = p.add_subparsers(dest="osmo_command", required=True, metavar="<action>")

    p_serve = osmo_sub.add_parser(
        "serve",
        aliases=["submit"],
        help="Start headless DexScaleServers on OSMO (submit is an alias). "
        "Returns after submission; run 'osmo connect' once the workflow is running.",
    )
    p_serve.add_argument("--pool", type=str, required=True, help="OSMO pool name.")
    p_serve.add_argument(
        "--image",
        help="Your Isaac Lab/Sim, stage-reuse and RDMA runtime image. Required for bundled workflows; "
        "build with docker/build_rdma_image.sh --base BASE_IMAGE --tag IMAGE. A custom --workflow may supply its own default.",
    )
    p_serve.add_argument(
        "--num_gpus", type=int, help="Override GPUs per server, with one headless worker per GPU (workflow default: 4)."
    )
    p_serve.add_argument("--cpu", type=int, help="Override CPUs per server (workflow default: 60).")
    p_serve.add_argument("--memory", help="Override memory per server (single: 400Gi; grouped: 300Gi).")
    p_serve.add_argument("--storage", help="Override storage per server (workflow default: 256Gi).")
    p_serve.add_argument(
        "--name", default=None, help="Workflow name; must start with dex_server_run for automatic discovery."
    )
    cameras = p_serve.add_mutually_exclusive_group()
    cameras.add_argument(
        "--enable_cameras", action="store_true", default=None,
        help="Enable Kit camera capability; omission preserves the workflow YAML default. Workers remain headless."
    )
    cameras.add_argument(
        "--disable_cameras", action="store_false", dest="enable_cameras", default=None,
        help="Disable Kit camera capability, overriding the workflow YAML default."
    )
    p_serve.add_argument(
        "--hf_token", action="store_true",
        help="Mount the hf-token OSMO credential so the server can fetch an experiment's hf:// asset trees "
             "(the dex Kuka-Allegro/Rizon-Sharpa recipe configs); register it once with "
             "osmo credential set hf-token --type GENERIC --payload-file token=<file>.",
    )
    p_serve.add_argument(
        "--dex_scale_branch", metavar="BRANCH",
        help="Override the dex-scale server checkout branch; omitted preserves the workflow default.",
    )
    workflow = p_serve.add_mutually_exclusive_group()
    workflow.add_argument(
        "--multinode",
        action="store_true",
        help="Use the grouped workflow: eight servers, four GPUs each by default (32 GPUs total).",
    )
    workflow.add_argument(
        "--workflow",
        type=str,
        default=None,
        help="Use a custom workflow YAML instead of the bundled single-server or --multinode workflow.",
    )

    p_connect = osmo_sub.add_parser(
        "connect",
        help="Add running dex_server workflows to the registry and start their port forwards. "
        "Registered servers keep their local ports; only new workflows get ports.",
    )
    p_connect.add_argument(
        "--workflow",
        nargs="+",
        default=None,
        metavar="NAME",
        help="Only these OSMO workflow names (e.g. dex_server_run_multi-76); each must be running. "
        "Default: every running dex_server_run* workflow.",
    )
    p_connect.add_argument(
        "--no_start",
        action="store_true",
        help="Update the registry only; start the forwards later with 'osmo start'.",
    )
    p_start = osmo_sub.add_parser("start", help="Start port forwards for registered servers (no discovery).")
    p_start.add_argument(
        "--workflow",
        nargs="+",
        default=None,
        metavar="NAME",
        help="Only servers of these workflows. Default: every registered server.",
    )
    p_reconcile = osmo_sub.add_parser(
        "reconcile",
        help="Compare the server registry with the live port-forward tunnels and running workflows: "
        "MISMATCH (row points at another pod than its tunnel), UNREGISTERED (tunnel with no row), "
        "GHOST (row for a workflow that is not running), DOWN (running workflow, tunnel died). "
        "Exit 1 while disagreements remain.",
    )
    p_reconcile.add_argument("--fix", action="store_true", help="Rewrite MISMATCH rows to their tunnel and add UNREGISTERED tunnels.")
    p_reconcile.add_argument("--prune", action="store_true", help="Drop GHOST rows.")
    p_reconcile.add_argument("--force_drop", nargs="+", metavar="NAME",
                             help="Remove exact registry row names without stopping tunnels or workflows. Use separately from --fix/--prune.")
    osmo_sub.add_parser(
        "consolidate",
        help="Make the registry and tunnels match running OSMO workflows: prune rows of dead "
        "workflows, repair mismatched rows, register new workflows, start missing tunnels.",
    )
    osmo_sub.add_parser("disconnect", help="Stop all port forwards.")
    osmo_sub.add_parser("status", help="Show port-forward status.")

    p_dataset = osmo_sub.add_parser(
        "dataset",
        help="Download an OSMO dataset onto a running dex_server "
        "(uses 'osmo data download' with OSMO CLI 6.4.x over run_script). Useful when "
        "the dataset wasn't declared as a submit-time input.",
    )
    p_dataset.add_argument(
        "name",
        help="Local dataset directory name (e.g. my-dataset).",
    )
    p_dataset.add_argument("--uri", required=True, help="Storage URI (e.g. s3://bucket/data/); bare dataset names are unsupported.")
    p_dataset.add_argument(
        "--target",
        type=str,
        default=None,
        help="Absolute PARENT directory on the remote. The download runner "
        "creates a <name>/ wrapper inside, so the dataset itself "
        "lands at <target>/<name>/. Defaults to /workspace.",
    )
    p_dataset.add_argument(
        "--symlink_to",
        type=str,
        default=None,
        help="Optional absolute path on the remote where a symlink to the "
        "downloaded asset should be created, without '..' components "
        "(e.g. /dex_ws/my-project/data/my-dataset).",
    )
    p_dataset.add_argument(
        "--symlink_subpath",
        type=str,
        default=None,
        help="Relative sub-path without '..' inside the downloaded dataset that --symlink_to "
        "should point at (e.g. 'data'). Combined "
        "with <target>/<name> to form the link's target.",
    )
    p_dataset.add_argument(
        "--servers",
        nargs="+",
        help="Server address(es) to download to. Required — datasets "
        "must land on the specific server that will use them, so "
        "there's no sensible default. Use 'dex_scale status' to "
        "list available servers. Pass multiple to mirror the "
        "dataset onto each (e.g. multi-node training).",
    )
    p_dataset.add_argument(
        "--wait",
        type=float,
        default=None,
        help="Block this many seconds before returning. Default: "
        "return immediately after submitting (poll via "
        "'dex_scale status').",
    )

    # --- policy (local policy library: add/list/show/remove) ---
    p = sub.add_parser(
        "policy",
        help="Local policy library — record + browse policies from W&B runs. Entries live at "
        "$DEX_SCALE_POLICY_LIBRARY/<task>/<name>.yaml (default "
        "~/.cache/dex_scale/policy_library) and point to W&B checkpoint URIs "
        "(no bytes duplicated unless `add --snapshot` freezes one).",
    )
    pol_sub = p.add_subparsers(dest="policy_command", required=True, metavar="<action>")

    p_add = pol_sub.add_parser(
        "add",
        help="Promote a run or a --file checkpoint to the library. Run entries include "
        "W&B summary metrics; --file entries describe only the selected checkpoint.",
    )
    p_add.add_argument("name", help="Library entry name (e.g. tube_32768_v1).")
    p_add.add_argument(
        "--wandb_run",
        required=True,
        help="W&B run URL or wandb:<entity>/<project>/<id>. Records the "
        "trained-out (latest) checkpoint unless --best_group or --file is given.",
    )
    pick = p_add.add_mutually_exclusive_group()
    pick.add_argument(
        "--best_group",
        default=None,
        metavar="GROUP",
        help="Record the run's best checkpoint for one Best/<GROUP> bucket "
        "(e.g. adr50) instead of the trained-out checkpoint.",
    )
    pick.add_argument(
        "--file",
        dest="checkpoint_file",
        metavar="PATH",
        default=None,
        help="Freeze this exact .pth run file with --snapshot. Use its full W&B run-file path, "
        "or a unique filename. Cannot be combined with --best_group.",
    )
    p_add.add_argument(
        "--snapshot",
        action="store_true",
        help="Freeze the checkpoint: copy the trained-out (or --best_group / --file) .pth plus the run's "
        "configs/dex_rl_exp.yaml and dex_scale_launch_config.yaml into an immutable W&B model artifact "
        "named after the entry, record its md5 / size / update counter, and point the entry's checkpoint "
        "at wandb-artifact://<entity>/<project>/<name>:vN/nn/<file> instead of the run, whose latest_*.pth "
        "keeps changing while it trains. The source run stays recorded as source_run.",
    )
    p_add.add_argument(
        "--task",
        default=None,
        help="Override task ID (defaults to the run's task, task_id, or first tasks entry; "
        "required if none is available).",
    )
    p_add.add_argument("--parent", default=None, help="Optional: parent library entry this improved on.")
    p_add.add_argument("--notes", default=None, help="Optional free-form notes.")
    p_add.add_argument("--force", action="store_true", help="Overwrite an existing entry with the same name.")

    p_list = pol_sub.add_parser("list", help="List library entries.")
    p_list.add_argument("--task", default=None, help="Filter by task ID.")

    p_show = pol_sub.add_parser("show", help="Print one entry's yaml.")
    p_show.add_argument("name", help="Entry name.")

    p_rm = pol_sub.add_parser("remove", help="Delete an entry.")
    p_rm.add_argument("name", help="Entry name.")

    p_clear = pol_sub.add_parser("clear", help="Delete every entry (or one task's).")
    p_clear.add_argument("--task", default=None, help="Only clear this task's entries.")
    p_clear.add_argument("--force", action="store_true", help="Skip the confirmation prompt.")

    return parser


def _servers_or_exit(servers: list[str] | None, hint: str = "") -> list[str]:
    servers = servers or discover_servers()
    if not servers:
        print(f"Error: No servers found. {hint}".rstrip())
        sys.exit(1)
    return servers


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "serve":
        from dex_scale.runners.worker_pool import validate_startup_options

        try:
            validate_startup_options(argv[1:])
        except ValueError as exc:
            parser.error(str(exc))
    args = parser.parse_args(argv)
    if not args.command:
        parser.print_help()
        sys.exit(1)

    # ── Dispatch ──────────────────────────────────────────────

    if args.command == "journal":
        from dex_scale.cluster.commands.journal import run_journal
        if not 1 <= args.limit <= 10000:
            parser.error("journal --limit must be between 1 and 10000")
        sys.exit(run_journal(args.servers, args.name, args.limit, args.json))

    elif args.command == "serve":
        from dex_scale.runners.worker_pool import run as run_serve

        sys.exit(run_serve(args))

    elif args.command == "dashboard":
        if args.host is not None and not args.web:
            print("Error: --host applies to the web dashboard; add --web.")
            sys.exit(1)
        if (args.recorder or args.viewer) and not args.web:
            print("Error: --recorder/--viewer apply to the web dashboard; add --web.")
            sys.exit(1)
        servers = list(args.servers or []) if args.recorder else _servers_or_exit(args.servers)
        if args.web:
            from dex_scale.cluster.commands.web_dashboard import run_web_dashboard

            # Without --servers the list came from discovery; keep following it.
            run_web_dashboard(
                servers,
                port=args.port,
                host=args.host if args.host is not None else "127.0.0.1",
                recorder=args.recorder,
                viewer_url=args.viewer,
                discover=None if args.servers else discover_servers,
            )
        else:
            from dex_scale.cluster.commands.dashboard import run_dashboard

            run_dashboard(servers, refresh=args.refresh)

    elif args.command == "status":
        from dex_scale.cluster.commands.status import run_status

        job = args.config is not None and not args.config.endswith(".py")
        if args.json and not job:
            parser.error("status --json requires an experiment or run NAME")
        if job:
            from dex_scale.cluster.commands.learner import run_learner

            sys.exit(run_learner("status", args.config, args.servers or discover_servers(),
                                json_output=args.json, job_status=True))
        config = load_config(args.config) if args.config else None
        servers = args.servers
        if not servers and config:
            try:
                servers = config.get_servers()
            except ValueError:
                pass
        servers = _servers_or_exit(servers)
        run_status(servers, config)

    elif args.command == "setup":
        from dex_scale.cluster.commands.setup import run_setup

        config = load_config(args.config)
        servers = resolve_servers(config, args.servers)
        run_setup(config, servers, reload=args.reload)

    elif args.command == "sync":
        from dex_scale.cluster.commands.sync import (
            _AdHocDepsConfig,
            run_sync,
        )
        from dex_scale.cluster.config import Dep

        # Two modes: config-driven OR direct (--path / --branch).
        if args.path:
            # Direct mode — sync a single repo without a config file.
            if not args.branch:
                print("Error: --branch is required when using --path.")
                sys.exit(1)
            if not args.servers:
                print("Error: --servers is required in direct mode (no config to resolve them from).")
                sys.exit(1)
            import os as _os

            path = args.path
            parent = _os.path.dirname(path.rstrip("/")) or "/"
            name = _os.path.basename(path.rstrip("/"))
            config = _AdHocDepsConfig(
                deps=[Dep(path=name, branch=args.branch, repo=args.repo or "")],
                deps_root=parent,
                name=f"ad_hoc:{name}",
            )
            servers = args.servers
        else:
            if not args.config:
                print("Error: provide either a config positional or use --path PATH --branch NAME for direct mode.")
                sys.exit(1)
            config = load_config(args.config)
            servers = resolve_servers(config, args.servers)
        run_sync(
            config,
            servers,
            deps_filter=args.deps,
            branch_override=args.branch if not args.path else None,
            pull=not args.no_pull,
            require_idle=not args.no_idle_check,
        )

    elif args.command == "launch":
        from dex_scale.cluster.commands.launch import run_launch, validate_launch_placeholders

        config = load_config(args.config)
        if args.set:
            config = apply_overrides(config, args.set)
        from dex_scale.orchestration.rollout_manager import (
            parse_camera_renderer_spec,
            parse_physics_spec,
        )

        per_node_updates: dict[str, str | list[str] | dict[str, str]] = {}
        if args.reload_modules is not None:
            per_node_updates["reload_modules"] = args.reload_modules
        if args.rollout_stage is not None:
            per_node_updates["rollout_stage"] = args.rollout_stage
        try:
            # Reject placeholders before discovery; run_launch also guards direct API callers.
            validate_launch_placeholders(config)
            for name, tokens, parse in (
                ("physics", args.physics, parse_physics_spec),
                ("camera_renderer", args.camera_renderer, parse_camera_renderer_spec),
            ):
                if tokens is not None:
                    value, by_slot = parse(tokens)
                    per_node_updates[name] = value if value is not None else by_slot
            if per_node_updates:
                if isinstance(config.per_node, list):
                    per_node = [replace(node, **per_node_updates) for node in config.per_node]
                else:
                    per_node = replace(config.per_node, **per_node_updates)
                config = config.model_copy(update={"per_node": per_node})
        except ValueError as exc:
            parser.error(str(exc))
        if args.all:
            servers = _servers_or_exit(None, "--all needs at least one.")
        elif args.num_servers:
            idle = filter_idle_servers(discover_servers())
            if len(idle) < args.num_servers:
                print(f"Error: Need {args.num_servers} idle servers, only {len(idle)} available")
                sys.exit(1)
            servers = idle[: args.num_servers]
        else:
            # --servers wins; otherwise resolve_servers() falls through to
            # auto_select_servers() which uses ``--num_nodes`` (or
            # ``config.world_size`` when omitted) plus workflow / host
            # affinity + per-server capacity checks.
            servers = resolve_servers(config, args.servers, num_nodes=args.num_nodes)
        rc = run_launch(
            config,
            servers,
            skip_setup=args.skip_setup,
            server_launch=args.server_launch,
            submit_only=args.submit_only,
            wait=args.wait,
            shutdown_on_exit=args.shutdown_on_exit,
            boot_timeout=args.boot_timeout,
            profile_learner=args.profile_learner,
            profile_delay=args.profile_delay,
            profile_duration=args.profile_duration,
        )
        sys.exit(rc or 0)

    elif args.command == "wait_ready":
        from dex_scale.cluster.commands.wait_ready import run_wait_ready

        sys.exit(
            run_wait_ready(
                args.servers,
                timeout=args.timeout,
                min_workers=args.min_workers,
                poll_interval=args.poll_interval,
            )
        )

    elif args.command == "sweep":
        from dex_scale.cluster.commands.sweep import _load_sweep_config, run_sweep

        config = load_config(args.config)
        sweep_config = _load_sweep_config(args.sweep)
        if args.all:
            servers = discover_servers()
        elif args.num_servers:
            idle = filter_idle_servers(discover_servers())
            if len(idle) < args.num_servers:
                print(f"Error: Need {args.num_servers} idle servers, only {len(idle)} available")
                sys.exit(1)
            servers = idle[: args.num_servers]
        elif args.servers:
            servers = args.servers
        else:
            servers = _servers_or_exit(None)
        sys.exit(run_sweep(config, servers, sweep_config, count=args.count))

    elif args.command == "learner":
        if args.learner_command == "modify":
            from dex_scale.cluster.commands.modify import run_modify
            if args.restore_training_state and not args.checkpoint:
                parser.error("--restore_training_state requires --checkpoint")
            sys.exit(run_modify(args.name, args.config, args.servers or discover_servers(),
                                checkpoint=args.checkpoint, restore_training_state=args.restore_training_state,
                                timeout_seconds=args.timeout, json_output=args.json))
        from dex_scale.cluster.commands.learner import run_learner

        options = {"json_output": args.json}
        if args.learner_command != "status":
            options["timeout_seconds"] = args.timeout
        if args.learner_command in ("start", "restart"):
            options.update(checkpoint=args.checkpoint, fresh_start=args.fresh_start, learner_config=args.learner_config)
        if args.learner_command in ("abort", "complete"):
            options["operation_id"] = args.operation_id
        if args.learner_command == "resize":
            from dex_scale.elastic.topology import validate_learner_target

            try:
                validate_learner_target(args.server, args.gpus, args.shrink)
            except ValueError as error:
                parser.error(str(error))
            options.update(server=args.server, gpus=args.gpus, shrink=args.shrink,
                           collectors=args.collectors, task=args.task)
        sys.exit(run_learner(args.learner_command, args.name, args.servers or discover_servers(), **options))

    elif args.command == "stop":
        from dex_scale.cluster.commands.stop import run_stop

        name_or_config = args.name
        if name_or_config.endswith(".py"):
            config = load_config(name_or_config)
            name = config.name
        else:
            name = name_or_config
            config = None
        servers = resolve_servers(config, args.servers)
        sys.exit(run_stop(name, servers))

    elif args.command == "logs":
        from dex_scale.cluster.commands.logs import run_logs

        config = load_config(args.name) if args.name.endswith(".py") else None
        name = config.name if config is not None else args.name
        servers = resolve_servers(config, args.servers)
        sys.exit(run_logs(name, servers, tail=args.tail, stderr=args.stderr, workers=args.workers))

    elif args.command == "cleanup":
        from dex_scale.cluster.commands.cleanup import run_cleanup

        config = load_config(args.config)
        servers = resolve_servers(config, args.servers)
        run_cleanup(config, servers)

    elif args.command == "clean":
        from dex_scale.cluster.commands.clean import run_clean

        sys.exit(run_clean(dry_run=args.dry_run, force=args.force, include=args.include))

    elif args.command == "pool":
        from dex_scale.cluster.commands.pool import run_pool_action, run_pool_status

        servers = _servers_or_exit(args.servers_pos or args.servers, "Pass positional addresses or --servers.")
        if args.pool_command == "status":
            sys.exit(run_pool_status(servers, timeout=args.timeout))
        sys.exit(run_pool_action(servers, args.pool_command, timeout=args.timeout))

    elif args.command == "server":
        from dex_scale.cluster.commands.server import run as run_server

        sys.exit(run_server(args))

    elif args.command == "rollout":
        from dex_scale.cluster.commands.rollout import run_rollout

        options = {"json_output": args.json}
        if args.rollout_command not in ("status", "operation"):
            options["timeout_seconds"] = args.timeout
            options["server"] = args.server
        if args.rollout_command == "operation":
            options["operation_id"] = args.operation_id
        if args.rollout_command == "add":
            options.update(task=args.task, gpu=args.gpu, per_task_args=args.per_task_args,
                           asset_trees=args.asset_trees, wait_seconds=args.wait)
        if args.rollout_command == "replace":
            options.update(reload_modules=args.reload_modules, wait_seconds=args.wait, config_path=args.config)
        if args.rollout_command in ("remove", "replace"):
            options.update(gpu=args.gpu, worker_id=args.worker_id)
        sys.exit(run_rollout(args.rollout_command, args.name, args.servers or discover_servers(), **options))

    elif args.command == "eval":
        from dex_scale.runners.eval_ctl import run as run_eval_ctl

        sys.exit(run_eval_ctl(args))

    elif args.command == "reload_prefix":
        from dex_scale.cluster.commands.reload_prefix import run_reload_prefix

        servers = _servers_or_exit(args.servers)
        rc = run_reload_prefix(
            servers,
            action=args.reload_prefix_command,
            prefixes=getattr(args, "prefix", None),
        )
        sys.exit(rc or 0)

    elif args.command == "osmo":
        from pathlib import Path as _Path

        from dex_scale.cluster.commands.osmo import (
            run_osmo_connect,
            run_osmo_dataset_download,
            run_osmo_disconnect,
            run_osmo_reconcile,
            run_osmo_start,
            run_osmo_status,
            run_osmo_submit,
        )

        if args.osmo_command in ("serve", "submit"):
            try:
                run_osmo_submit(
                    pool=args.pool,
                    workflow=_Path(args.workflow) if args.workflow else None,
                    image=args.image,
                    num_gpus=args.num_gpus,
                    cpu=args.cpu,
                    memory=args.memory,
                    storage=args.storage,
                    name=args.name,
                    enable_cameras=args.enable_cameras,
                    multinode=args.multinode,
                    dex_scale_branch=args.dex_scale_branch,
                    hf_token=args.hf_token,
                )
            except ValueError as exc:
                parser.error(str(exc))
        elif args.osmo_command == "connect":
            run_osmo_connect(workflows=args.workflow, start=not args.no_start)
        elif args.osmo_command == "start":
            run_osmo_start(workflows=args.workflow)
        elif args.osmo_command == "reconcile":
            run_osmo_reconcile(fix=args.fix, prune=args.prune, force_drop=args.force_drop)
        elif args.osmo_command == "consolidate":
            from dex_scale.cluster.commands.osmo import run_osmo_consolidate

            result = run_osmo_consolidate()
            for step in result["steps"]:
                print(f"=== {step['name']} (rc={step['rc']})\n{step['output']}\n")
            s = result["summary"]
            print(f"[osmo] consolidate: pruned {s['pruned']}, fixed {s['fixed']}, added {s['added']}, "
                  f"restarted {s['restarted']} — {'ok' if result['ok'] else 'FAILED'}")
            sys.exit(0 if result["ok"] else 1)
        elif args.osmo_command == "disconnect":
            run_osmo_disconnect()
        elif args.osmo_command == "status":
            run_osmo_status()
        elif args.osmo_command == "dataset":
            # ``--servers`` is required for dataset downloads: a dataset
            # must land on the specific server that will use it, not
            # whichever server happens to be idle. Auto-picking the
            # first available is actively wrong here — if the user is
            # about to launch on server B but the dataset lands on
            # server A, the launch fails confusingly later. Make them
            # specify, and list the options when they forget.
            if not args.servers:
                print(
                    "Error: --servers is required for 'osmo dataset'. "
                    "Datasets are server-specific (they must land on "
                    "the server that will read them)."
                )
                discovered = discover_servers()
                if discovered:
                    print("\nAvailable servers (from 'dex_scale status'):")
                    for s in discovered:
                        print(f"  - {s}")
                    print("\nExample:")
                    print(f"  dex_scale osmo dataset {shlex.quote(args.name)} \\")
                    print(f"      --uri {shlex.quote(args.uri)} \\")
                    print(f"      --servers {discovered[0]} \\")
                    if args.symlink_to:
                        print(f"      --symlink_to {shlex.quote(args.symlink_to)} \\")
                    if args.symlink_subpath:
                        print(f"      --symlink_subpath {shlex.quote(args.symlink_subpath)}")
                else:
                    print("\nNo servers found. Run 'dex_scale osmo connect' first.")
                sys.exit(1)
            started = run_osmo_dataset_download(
                dataset_name=args.name,
                uri=args.uri,
                servers=args.servers,
                target_dir=args.target,
                symlink_link=args.symlink_to,
                symlink_subpath=args.symlink_subpath,
                wait_seconds=args.wait,
            )
            sys.exit(0 if started else 1)

    elif args.command == "policy":
        from dex_scale.cluster.commands.policy import (
            run_policy_add,
            run_policy_clear,
            run_policy_list,
            run_policy_remove,
            run_policy_show,
        )

        if args.policy_command == "add":
            sys.exit(
                run_policy_add(
                    name=args.name,
                    wandb_run=args.wandb_run,
                    task=args.task,
                    parent=args.parent,
                    notes=args.notes,
                    force=args.force,
                    best_group=args.best_group,
                    snapshot=args.snapshot,
                    checkpoint_file=args.checkpoint_file,
                )
            )
        elif args.policy_command == "list":
            sys.exit(run_policy_list(task=args.task))
        elif args.policy_command == "show":
            sys.exit(run_policy_show(name=args.name))
        elif args.policy_command == "remove":
            sys.exit(run_policy_remove(name=args.name))
        elif args.policy_command == "clear":
            sys.exit(run_policy_clear(task=args.task, force=args.force))


if __name__ == "__main__":
    main()
