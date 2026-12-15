"""
Learner process management for distributed training.

This module handles starting, monitoring, and managing the learner process.
"""

import glob
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Optional, List, Dict, Callable, Any, TYPE_CHECKING
from uuid import uuid4

import psutil

from dex_scale.lifecycle.learner_session import LearnerEndpoint, LearnerSession
from dex_scale.orchestration.types import ProcessStatus, LearnerInfo
from dex_scale.utils.env_info_sharing import EnvInfoSharing
from dex_scale.utils.startup_budgets import (LEARNER_READY_TIMEOUT_S, PG_TIMEOUT_S, RDZV_TIMEOUT_S,
                                             STARTUP_TIMEOUT_S, budget)

if TYPE_CHECKING:
    from dex_scale.utils.warm_broker import RemoteWarmProcess


class LearnerManager:
    """Manages the learner training process."""
    
    def __init__(
        self,
        task: str,
        envs_per_rollout: int,
        learner_gpus: List[str],
        logdir: str,
        buffer_name: str,
        experiment_name: str,
        learner: str | None = None,
        task_args: Optional[List[str]] = None,
        hooks_json: Optional[str] = None,
        asset_trees_json: str | None = None,
        config_file: Optional[str] = None,
        checkpoint: Optional[str] = None,
        seed: Optional[int] = None,
        setup_script: Optional[List[str]] = None,
        # Distributed training
        distributed: bool = False,
        rank: int = 0,
        world_size: int = 1,
        master_addr: str = 'localhost',
        master_port: int = 0,
        # Weights & Biases — name/notes/tags/group quartet.
        wandb_project: Optional[str] = None,
        wandb_entity: Optional[str] = None,
        wandb_name: Optional[str] = None,
        wandb_notes: Optional[str] = None,
        wandb_tags: Optional[list] = None,
        wandb_group: Optional[str] = None,
        wandb_run_id: Optional[str] = None,
        resume_own_run: bool = False,
        run_name: Optional[str] = None,
        startup_timeout: float = STARTUP_TIMEOUT_S,
        # nsys profiling
        profile: bool = False,
        profile_delay: int = 30,
        profile_duration: int = 30,
        # Async-PPO knobs (buffer capacity + inference-policy mode).
        capacity_slots: Optional[int] = None,
        learner_batch_slots: Optional[int] = None,
        stale_timeout: Optional[float] = None,
        metadata_lock_timeout_s: Optional[float] = None,
        replay_buffer: Optional[str] = None,
        learner_inference_policy: str = "shared",
        frozen_policy_publish: str = "best_effort",
        frozen_publish_drain_s: float = 5.0,
        p2p_queue_size: int = 100,
        p2p_backpressure_timeout: float = 0.001,
        # Startup budgets; see ExperimentConfig.learner_ready_timeout /
        # rdzv_timeout / pg_timeout. The orchestrator decides them (incl.
        # barrier off on one node); nothing is re-read from the environment here.
        learner_ready_timeout: float = LEARNER_READY_TIMEOUT_S,
        rdzv_timeout: float = RDZV_TIMEOUT_S,
        pg_timeout: float = PG_TIMEOUT_S,
        elastic_connection: dict | None = None,
        shard_layout: dict | None = None,
        task_index_map: dict[str, int] | None = None,
        max_num_tasks: int | None = None,
    ):
        """
        Initialize learner manager.
        
        Args:
            task: Task name (e.g., 'Isaac-Ant')
            envs_per_rollout: Environments per rollout worker (buffer divisibility unit)
            learner_gpus: List of GPU devices for the learner processes (one per DDP rank)
            logdir: Log directory
            buffer_name: Shared buffer name
            experiment_name: Experiment name for checkpoints
            learner: Registered learner implementation (default: "dex_rl")
            task_args: Additional task arguments (Hydra overrides)
            config_file: Optional config file path
            checkpoint: Optional checkpoint path
            seed: Random seed
            setup_script: Optional list of setup scripts to run before implementation initialization (executed in order)
            distributed: Enable distributed training
            rank: Node rank for distributed training
            world_size: Total nodes for distributed training
            master_addr: Master node address
            master_port: Master node port
        """
        if resume_own_run and not wandb_run_id:
            raise ValueError("--resume_own_run requires --wandb_run_id for both recovery and logging")
        self.task = task
        self.task_index_map = dict(task_index_map) if task_index_map is not None else None
        self.max_num_tasks = max_num_tasks
        self.envs_per_rollout = envs_per_rollout
        from dex_scale.utils.role_selection import resolve_roles
        self.learner_name = resolve_roles(learner=learner)[0]
        self.learner_gpus = learner_gpus
        self.logdir = logdir
        self.experiment_name = experiment_name
        self.task_args = task_args or []
        self.hooks_json = hooks_json
        self.asset_trees_json = asset_trees_json
        self.config_file = config_file
        self.learner_config: str | None = None
        self.learner_config_digest: str | None = None
        self.checkpoint = checkpoint
        self.seed = seed
        self.setup_script = setup_script
        
        # Distributed training
        self.distributed = distributed
        self.rank = rank
        self.world_size = world_size
        self.master_addr = master_addr
        self.master_port = master_port
        
        # Weights & Biases
        self.wandb_project = wandb_project
        self.wandb_entity = wandb_entity
        self.wandb_name = wandb_name
        self.wandb_notes = wandb_notes
        self.wandb_tags = wandb_tags or []
        self.wandb_group = wandb_group
        self.wandb_run_id = wandb_run_id
        self.resume_own_run = resume_own_run
        self.run_name = run_name

        # nsys profiling
        self.profile = profile
        self.profile_delay = profile_delay
        self.profile_duration = profile_duration

        # Async-PPO knobs forwarded to the learner runner.
        self.capacity_slots = capacity_slots
        self.learner_batch_slots = learner_batch_slots
        self.stale_timeout = stale_timeout
        self.metadata_lock_timeout_s = metadata_lock_timeout_s
        self.replay_buffer = replay_buffer
        self.learner_inference_policy = learner_inference_policy
        self.frozen_policy_publish = frozen_policy_publish
        self.frozen_publish_drain_s = frozen_publish_drain_s
        self.p2p_queue_size = p2p_queue_size
        self.p2p_backpressure_timeout = p2p_backpressure_timeout
        self.startup_timeout = budget("startup_timeout", startup_timeout)
        self.learner_ready_timeout = budget("learner_ready_timeout", learner_ready_timeout, zero_ok=True)
        self.rdzv_timeout = budget("rdzv_timeout", rdzv_timeout)
        self.pg_timeout = budget("pg_timeout", pg_timeout)
        self.elastic_connection = elastic_connection
        # Elastic owner's shard within its node allocation: {"index", "shards", "create"}.
        self.shard_layout = shard_layout

        # In DDP mode, each rank needs its own unique buffer name to avoid shared memory conflicts
        if distributed:
            self.buffer_name = f"{buffer_name}_rank{rank}"
            print(f"[LearnerManager] DDP mode: Using unique buffer name for rank {rank}: {self.buffer_name}")
        else:
            self.buffer_name = buffer_name
        
        # Learner state
        policy_name = f"{self.buffer_name}_policy"  # Policy name derived from buffer name
        self.learner_info = LearnerInfo(
            gpu=learner_gpus[0],
            buffer_name=self.buffer_name,
            policy_name=policy_name
        )
        self.process: subprocess.Popen | RemoteWarmProcess | None = None
        self.output_callback: Optional[Callable] = None
        self._session_generation: str | None = None
        self._launch_id: str | None = None
    
    def start(self, output_callback: Optional[Callable] = None, *, preserve_env_info: bool = False) -> bool:
        """
        Start the learner process.
        
        Args:
            output_callback: Optional callback for processing output lines
                Signature: callback(stream, name: str) where stream is stdout/stderr
            preserve_env_info: Keep the running simulators' environment schema
                and session state when replacing a stopped learner.
        
        Returns:
            True if started successfully, False otherwise
        """
        if self.process is not None and self.process.poll() is None:
            raise RuntimeError("learner is already running; restart it before starting another owner")

        print("[LearnerManager] Starting learner...")
        self.output_callback = output_callback
        if self.shard_layout is None or self.shard_layout["create"]:
            # A node's first learner admitted to a running elastic job creates a fresh allocation, but its
            # collectors may already have published under the job's seal: their records stay to be checked.
            joins_cohort = self.elastic_connection is not None and self.elastic_connection["generation"] > 1
            with LearnerSession(self.buffer_name).prepare(reset=not preserve_env_info):
                self._cleanup_stale_shm(preserve_env_info=preserve_env_info or joins_cohort)
        else:
            # Joining a live node allocation: its creator owns the session and
            # the shared memory; preparing or sweeping here would tear them down.
            print(f"[LearnerManager] Joining allocation {self.buffer_name} as shard {self.shard_layout['index']}")
        self._launch_id = uuid4().hex
        
        # Build command
        cmd = self._build_command()

        if self.profile:
            from dex_scale.utils.profiling_utils import wrap_with_nsys

            cmd, profile_output = wrap_with_nsys(
                cmd, output_prefix=f"learner_{self.experiment_name}_rank{self.rank}_profile",
                delay=self.profile_delay, duration=self.profile_duration, enable_kit_profiler=False,
            )
            print(f"[LearnerManager] nsys profiling uses cold startup → {profile_output}")
        env = self._prepare_environment()

        try:
            from dex_scale.utils.warm_process import COLD_ENV

            if env.get(COLD_ENV) not in (None, "1"):
                raise ValueError(f"{COLD_ENV} must be '1' when set")
            if self.profile or env.get(COLD_ENV) == "1":
                self.process = subprocess.Popen(
                    cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                    universal_newlines=True, bufsize=0, start_new_session=True,
                )
            else:
                from dex_scale.utils.warm_broker import RemoteWarmProcess, learner_broker_address

                address = learner_broker_address(env)
                if cmd[1:3] == ["-m", "torch.distributed.run"]:
                    module_index = cmd.index("-m", 3)
                    cmd[module_index + 1:module_index + 1] = ["dex_scale.runners.warm_python"]
                self.process = RemoteWarmProcess(cmd, env=env, address=address)

            self.learner_info.pid = self.process.pid
            self.learner_info.status = ProcessStatus.STARTING
            
            print(f"[LearnerManager] ✓ Learner started (PID: {self.process.pid})")
            print(f"[LearnerManager]   Command: {' '.join(cmd)}")
            
            # Start output threads if callback provided
            if output_callback:
                self._start_output_threads(output_callback)
            
            return True
            
        except Exception as e:
            print(f"[LearnerManager] ✗ Failed to start learner: {e}")
            return False
    
    def _cleanup_stale_shm(self, *, preserve_env_info: bool = False) -> None:
        """Clean up stale shared memory and env info files from previous runs.
        
        NOTE: In DDP mode, each rank cleans up ONLY its own files (buffer_name includes rank suffix).
        This prevents ranks from interfering with each other during startup.
        """
        try:
            # Use buffer_name (which includes rank suffix in DDP mode) for precise cleanup
            # Example: "isaac_ant_v0_experiences_rank0" vs "isaac_ant_v0_experiences_rank1"
            patterns = [
                f"/dev/shm/{self.buffer_name}_*",           # Buffer state arrays
                f"/dev/shm/{self.buffer_name}_policy*",     # Policy shared memory
                f"/tmp/{self.buffer_name}_policy*.pkl",     # Policy metadata
                f"/tmp/{self.buffer_name}_env_info.json",   # Environment info
                f"/tmp/{self.buffer_name}_cuda_handles.pkl", # CUDA IPC handles
                f"/tmp/{self.buffer_name}_config.json",     # Buffer config
            ]
            
            removed = 0
            for pattern in patterns:
                for path in glob.glob(pattern):
                    if preserve_env_info and Path(path).name == f"{self.buffer_name}_env_info.json":
                        continue
                    try:
                        os.remove(path)
                        removed += 1
                    except Exception:
                        pass
            
            # A replacement learner reseeds from the running collectors' records and the sealed result.
            if not preserve_env_info and EnvInfoSharing.cleanup(self.buffer_name):
                removed += 1

            if removed > 0:
                print(f"[LearnerManager] Cleaned {removed} stale file(s)")
                
        except Exception as e:
            print(f"[LearnerManager] ⚠️  Cleanup error: {e}")
    
    def _build_learner_args(self) -> List[str]:
        """Arguments shared by direct Python and torchrun launches."""
        learner_args = [
            "--task", self.task,
        ]
        task_index_map = self.task_index_map
        if task_index_map:
            import json as _json

            learner_args.extend(["--task_index_map", _json.dumps(task_index_map, sort_keys=True)])
        max_num_tasks = self.max_num_tasks
        if max_num_tasks:
            learner_args.extend(["--max_num_tasks", str(int(max_num_tasks))])
        learner_args += [
            "--envs_per_rollout", str(self.envs_per_rollout),
            "--logdir", self.logdir,
            "--buffer_name", self.buffer_name,
            "--experiment_name", self.experiment_name,
            "--learner", self.learner_name,
            "--learner_gpus", ",".join(self.learner_gpus),
            "--startup_timeout", str(self.startup_timeout),
        ]
        if self.elastic_connection is not None:
            import json
            learner_args.extend(["--elastic_connection", json.dumps(self.elastic_connection),
                                 "--rank", str(self.elastic_connection["rank"])])
        if self.shard_layout is not None:
            import json
            learner_args.extend(["--shard_layout", json.dumps(self.shard_layout, sort_keys=True)])

        # Async-PPO knobs — omit capacity_slots when unset so the
        # default (one horizon) command stays byte-identical to before.
        if self.capacity_slots is not None:
            learner_args.extend(["--capacity_slots", str(self.capacity_slots)])
        if self.learner_batch_slots is not None:
            learner_args.extend(["--learner_batch_slots", str(self.learner_batch_slots)])
        if self.stale_timeout is not None:
            learner_args.extend(["--stale_timeout", str(self.stale_timeout)])
        if self.metadata_lock_timeout_s is not None:
            learner_args.extend(["--metadata_lock_timeout_s", str(self.metadata_lock_timeout_s)])
        if self.replay_buffer is not None:
            learner_args.extend(["--replay_buffer", self.replay_buffer])
        learner_args.extend(["--learner_inference_policy", self.learner_inference_policy])
        learner_args.extend(["--frozen_policy_publish", self.frozen_policy_publish])
        learner_args.extend(["--frozen_publish_drain_s", str(self.frozen_publish_drain_s)])
        learner_args.extend(["--p2p_queue_size", str(self.p2p_queue_size)])
        learner_args.extend(["--p2p_backpressure_timeout", str(self.p2p_backpressure_timeout)])
        if self.learner_ready_timeout > 0:
            learner_args.extend(["--learner_ready_timeout", str(self.learner_ready_timeout)])

        if self.config_file:
            learner_args.extend(["--config", self.config_file])
        if self.learner_config:
            learner_args.extend(["--learner_config", self.learner_config])
        if self.learner_config_digest:
            learner_args.extend(["--learner_config_digest", self.learner_config_digest])
        if self.checkpoint:
            learner_args.extend(["--checkpoint", self.checkpoint])
        if self.seed is not None:
            learner_args.extend(["--seed", str(self.seed)])
        
        # Add Weights & Biases arguments — name/notes/tags/group quartet.
        if self.wandb_project:
            learner_args.extend(["--wandb_project", self.wandb_project])
        if self.wandb_entity:
            learner_args.extend(["--wandb_entity", self.wandb_entity])
        if self.wandb_name:
            learner_args.extend(["--wandb_name", self.wandb_name])
        if self.wandb_notes:
            learner_args.extend(["--wandb_notes", self.wandb_notes])
        for tag in self.wandb_tags:
            learner_args.extend(["--wandb_tag", tag])
        if self.wandb_group:
            learner_args.extend(["--wandb_group", self.wandb_group])
        if self.wandb_run_id:
            learner_args.extend(["--wandb_run_id", self.wandb_run_id])
        if self.resume_own_run:
            learner_args.append("--resume_own_run")
        if self.run_name:
            learner_args.extend(["--run_name", self.run_name])

        # Add setup scripts (can be multiple)
        if self.setup_script:
            for script in self.setup_script:
                learner_args.extend(["--setup_script", script])
        
        # Add task arguments (Hydra overrides)
        if self.task_args:
            learner_args.extend(self.task_args)

        # Lifecycle hooks (JSON-encoded HookSpec list). Forwarded as a
        # single --hooks arg; the runner parses it back into HookSpec
        # objects and passes them to the learner's config dict.
        if self.hooks_json:
            learner_args.extend(["--hooks", self.hooks_json])
        if self.asset_trees_json:
            learner_args.extend(["--asset_trees", self.asset_trees_json])
        
        # Build command
        return learner_args

    def _routable_local_ip(self) -> str | None:
        """This node's IP on the route toward the master (UDP connect, nothing sent).

        Rank 0 returns the master address itself (it IS the master); other ranks
        derive the interface IP a connection to the master would use.

        The family comes from ``getaddrinfo``, not a hard-coded ``AF_INET``: an IPv6
        master (``_prepare_environment`` treats ``::1`` as a supported loopback) or an
        address family this node reaches over v6 used to raise ``gaierror`` here, and
        this runs inside ``_build_command`` -> ``start()``, so it escaped
        ``BaseOrchestrator.start()`` / ``restart_learner()`` /
        ``start_replacement_learner()`` bare. On the restart path that is AFTER the old
        learner was stopped: the run is left with no learner and an exception type the
        control routes do not expect.

        An address that does not resolve at all, or that resolves but has no route
        (``ENETUNREACH`` / ``EHOSTUNREACH``), is a configuration error the launch cannot
        survive (the rendezvous a moment later fails the same way), so it fails loudly
        and names itself. Each resolved address is tried in turn - IPv4 first, the family
        the pod-to-pod network carries, so a dual-stack name whose AAAA sorts first does
        not advertise a v6 address peers cannot reach - and ``socket()`` is inside the
        try: on a kernel booted with ``ipv6.disable=1`` a ``::1`` master raises
        ``EAFNOSUPPORT`` there. A probe that fails for any other reason returns ``None``
        and the caller launches without ``--local_addr``, which is the pre-flag
        behaviour: torchrun then advertises this node's hostname, and only
        cross-workflow peers that cannot resolve it are affected.
        """
        if self.rank == 0:
            return self.master_addr
        import errno
        import socket
        try:
            infos = socket.getaddrinfo(self.master_addr, int(self.master_port), type=socket.SOCK_DGRAM)
        except socket.gaierror as e:
            raise RuntimeError(
                f"cannot resolve master_addr {self.master_addr!r} (port {self.master_port}): "
                f"{type(e).__name__}: {e}. It is used both for the rendezvous endpoint and to "
                f"derive torchrun --local_addr, this node's routable IP toward the master, which "
                f"multi-node launches need because the elastic agent otherwise advertises a "
                f"hostname that pods in other workflows cannot resolve") from e
        unroutable = (errno.ENETUNREACH, errno.EHOSTUNREACH)
        errors: list[OSError] = []
        for family, socktype, proto, _canon, sockaddr in sorted(infos, key=lambda i: i[0] != socket.AF_INET):
            try:
                s = socket.socket(family, socktype, proto)
            except OSError as e:
                errors.append(e)
                continue
            try:
                s.connect(sockaddr)
                return s.getsockname()[0]
            except OSError as e:
                errors.append(e)
            finally:
                s.close()
        fatal = next((e for e in errors if e.errno in unroutable), None)
        if fatal is not None:
            raise RuntimeError(
                f"no route to master_addr {self.master_addr!r} (port {self.master_port}): "
                f"{type(fatal).__name__}: {fatal}. The rendezvous at that address would fail the same "
                f"way; check that master_addr is the rank-0 node's routable address") from fatal
        detail = "; ".join(f"{type(e).__name__}: {e}" for e in errors) or "no addresses"
        print(f"[LearnerManager] could not derive a routable local IP toward "
              f"{self.master_addr}:{self.master_port} ({detail}); launching "
              f"without --local_addr, so torchrun advertises this node's hostname")
        return None

    def _local_addr_args(self) -> list[str]:
        """``--local_addr <ip>`` for a distributed launch, or nothing when it is not derivable."""
        if not self.distributed:
            return []
        ip = self._routable_local_ip()
        return ["--local_addr", ip] if ip else []

    def _build_command(self) -> List[str]:
        """Build the command to start the learner."""
        learner_args = self._build_learner_args()
        if self.distributed or len(self.learner_gpus) > 1:
            if self.world_size > 1 and self.master_port == 0:
                raise ValueError("master_port must be selected before multi-node dispatch; "
                                 "use dex_scale launch or pass the same explicit port on every node")
            # Distributed training with torchrun
            cmd = [
                sys.executable,
                "-m", "torch.distributed.run",
                "--nnodes", str(self.world_size),
                "--nproc_per_node", str(len(self.learner_gpus)),
                "--node_rank", str(self.rank),
                "--rdzv_backend", "c10d",
                "--rdzv_endpoint", f"{self.master_addr}:{self.master_port}",
                # Run-scoped: two launches of one experiment must never share
                # a rendezvous (with experiment_name, a retry joined the first
                # launch's store).
                "--rdzv_id", self.rdzv_id(),
                # Only this job's rank 0 may host. Do not let c10d turn an
                # occupied-port bind into a client of another job's store.
                "--rdzv_conf", (f"join_timeout={int(self.rdzv_timeout)},"
                                f"is_host={str(self.rank == 0).lower()}"),
                # Cross-pod multi-node: the elastic agent advertises the worker
                # store (MASTER_ADDR) by HOSTNAME by default. Pods in other OSMO
                # workflows cannot resolve each other's hostnames (a pod's own
                # may not even loop back), so the barrier and init_process_group
                # would time out connecting. Advertise this node's routable IP.
                *self._local_addr_args(),
                "--max_restarts", "0",
                "--redirects", "3",
                "--tee", "3",
                "-m", "dex_scale.runners.learner",
            ] + learner_args
            
            print(f"[LearnerManager] Distributed training (torchrun)")
            print(f"[LearnerManager]   Nodes:     {self.world_size}")
            print(f"[LearnerManager]   Node Rank: {self.rank}")
            print(f"[LearnerManager]   Endpoint:  {self.master_addr}:{self.master_port}")
            print(f"[LearnerManager]   rdzv_id:   {self.rdzv_id()} "
                  f"({'run_name' if self.run_name else 'experiment_name fallback'})")
            print(f"[LearnerManager]   Budgets:   rdzv join {int(self.rdzv_timeout)}s | "
                  f"fleet ready {int(self.learner_ready_timeout)}s"
                  f"{'' if self.learner_ready_timeout > 0 else ' (barrier off)'} | "
                  f"process group {int(self.pg_timeout)}s")
        else:
            # Single-node training
            cmd = [sys.executable, "-m", "dex_scale.runners.learner"] + learner_args
            print(f"[LearnerManager] Single-node training")
        
        return cmd

    def rdzv_id(self) -> str:
        """Run-scoped torchrun rendezvous id: run_name, else experiment_name."""
        return self.run_name or self.experiment_name
    
    def _prepare_environment(self) -> Dict[str, str]:
        """Prepare environment variables for learner process.

        NCCL config policy:
          - Production defaults are applied via ``env.setdefault(...)``
            so per-pool YAML env (e.g. ``scripts/osmo/dex_server_run_multi.yaml``)
            wins. The YAML sets RDMA-correct values like ``NCCL_IB_HCA``
            and ``NCCL_NET_GDR_LEVEL`` that this method must not clobber.
          - ``CUDA_DEVICE_ORDER`` is set for every distributed learner, not
            just camera runs: it is cheap, and a rank bound to the wrong GPU is
            expensive to diagnose. The ``NCCL_CUMEM_*`` pair lives in the OSMO
            workflow env instead — those work around an Isaac Lab 3 limitation
            and are meant to be dropped when it lifts, which is a deployment
            change rather than a code one.
          - Setting ``DEX_SCALE_DEV_NCCL=1`` opts into the legacy
            "dev box without IB / shared /dev/shm" fallback. This path
            disables InfiniBand and forces blocking NCCL, which kills
            DDP's backward/allreduce overlap — it MUST NOT run on real
            RDMA pools. Use only on hosts without IB hardware.
        """
        env = os.environ.copy()
        if self.elastic_connection is not None:
            for name in ("RANK", "WORLD_SIZE", "LOCAL_RANK", "LOCAL_WORLD_SIZE", "GROUP_RANK",
                         "TORCHELASTIC_RUN_ID", "MASTER_ADDR", "MASTER_PORT"):
                env.pop(name, None)
            env.setdefault('CUDA_DEVICE_ORDER', 'PCI_BUS_ID')
        if self._launch_id is not None:
            env['DEX_SCALE_LEARNER_LAUNCH_ID'] = self._launch_id
        env['PYTHONUNBUFFERED'] = '1'
        # Process-group timeout for init_process_group and the NCCL watchdog.
        # The base learner's init_process_group reads it; dex-rl's
        # DistributedContext.from_env does not read it yet, so for a
        # dex-rl learner today this is documentation until that lands.
        # setdefault: an operator-set value wins.
        env.setdefault('DEXRL_PG_TIMEOUT_S', str(int(self.pg_timeout)))
        if not self.distributed:
            return env

        if self.master_addr in ('localhost', '127.0.0.1', '::1'):
            env.setdefault('NCCL_SOCKET_IFNAME', 'lo')
        else:
            env.setdefault('NCCL_SOCKET_IFNAME', '^lo,docker')

        env.setdefault('NCCL_ASYNC_ERROR_HANDLING', '1')
        # No NCCL_TIMEOUT here: neither torch nor NCCL reads it; the
        # process-group timeout is DEXRL_PG_TIMEOUT_S above.
        env.setdefault('NCCL_BUFFSIZE', '8388608')
        env.setdefault('NCCL_NTHREADS', '256')

        # CUDA's default FASTEST_FIRST orders devices by a capability heuristic,
        # so on a host with unlike GPUs cuda:N can name a different card than
        # nvidia-smi, Kit's renderer and NCCL topology do — and a rank then
        # binds the wrong one. Set here rather than in-process because the
        # runtime latches the value at its first CUDA call.
        env.setdefault('CUDA_DEVICE_ORDER', 'PCI_BUS_ID')

        if os.environ.get('DEX_SCALE_DEV_NCCL') == '1':
            env['NCCL_SHM_DISABLE'] = '1'
            env['NCCL_IB_DISABLE'] = '1'
            env['NCCL_P2P_LEVEL'] = 'SYS'
            env['NCCL_BLOCKING_WAIT'] = '1'

        return env
    
    def _start_output_threads(self, callback: Callable) -> None:
        """Start threads to capture stdout and stderr."""
        if self.process:
            threading.Thread(
                target=callback,
                args=(self.process.stdout, "Learner"),
                daemon=True
            ).start()
            threading.Thread(
                target=callback,
                args=(self.process.stderr, "Learner-ERR"),
                daemon=True
            ).start()
    
    def is_alive(self) -> bool:
        """Check if learner process is still running."""
        if not self.process:
            return False
        
        exit_code = self.process.poll()
        if exit_code is None:
            return True
        
        # Process has exited - update status based on exit code
        if exit_code == 0:
            # Clean exit - mark as stopped (completed successfully)
            if self.learner_info.status != ProcessStatus.STOPPED:
                self.learner_info.status = ProcessStatus.STOPPED
        else:
            # Non-zero exit - mark as failed
            if self.learner_info.status != ProcessStatus.FAILED:
                self.learner_info.status = ProcessStatus.FAILED
        
        return False
    
    def get_exit_code(self) -> Optional[int]:
        """Get process exit code (None if still running)."""
        if not self.process:
            return None
        return self.process.poll()
    
    def wait_for_exit(self, timeout: float) -> bool:
        """Block up to ``timeout`` for the learner to exit on its own.
        Returns True iff it exited within the window."""
        if not self.process:
            return True
        try:
            self.process.wait(timeout=timeout)
            return True
        except (subprocess.TimeoutExpired, Exception):
            return False

    def stop(self, sigint_timeout: float = 8.0, sigterm_timeout: float = 4.0) -> bool:
        """Request an iteration-boundary stop, then escalate if ranks are stuck.

        Signals the launcher process group, isolated from the orchestrator by
        ``start_new_session=True``. Torchrun forwards the signal to each rank's
        separate process group and waits for its children to exit:

        1. **Session request** — ranks vote together at their next iteration
           boundary and leave the training loop without interrupting collectives.
        2. **SIGINT** — torchrun forwards to the DDP workers, which run their
           own ``on_shutdown`` paths (buffer.close, policy_manager.close, ...).
           This is the same signal as Ctrl+C in an interactive shell, which
           torchrun handles relatively gracefully (single traceback instead of
           the SIGTERM-during-SIGINT-handling double).
        3. **SIGTERM** if torchrun is still alive after ``sigint_timeout``.
        4. **SIGKILL** if it's still alive after ``sigterm_timeout``.

        Args:
            sigint_timeout: Seconds to wait for cooperative stop, then for SIGINT.
            sigterm_timeout: Seconds to wait after SIGTERM before SIGKILL.

        Returns:
            True if the process exited, False on internal error.
        """
        if not self.process:
            return True
        pid = self.process.pid
        try:
            children = psutil.Process(pid).children(recursive=True)
            pgid = os.getpgid(pid)
        except (ProcessLookupError, psutil.NoSuchProcess):
            self.learner_info.status = ProcessStatus.STOPPED
            return True

        print(f"[LearnerManager] Stopping learner (PID: {pid}, PGID: {pgid})...")

        def _killpg(sig: signal.Signals) -> bool:
            try:
                os.killpg(pgid, sig)
                return True
            except ProcessLookupError:
                return False  # Already gone — we're done.

        def _wait(timeout: float) -> bool:
            try:
                self.process.wait(timeout=timeout)
                return True
            except subprocess.TimeoutExpired:
                return False

        def _live_ranks(processes: list[psutil.Process]) -> list[psutil.Process]:
            alive = []
            for child in processes:
                try:
                    if child.status() != psutil.STATUS_ZOMBIE:
                        alive.append(child)
                except psutil.NoSuchProcess:
                    pass
            return alive

        try:
            session = LearnerSession(self.buffer_name)
            endpoint = session.read()
            requested = (endpoint is not None and self._owns_endpoint(endpoint)
                         and session.request_stop(expected_generation=endpoint.generation))
            exited = requested and _wait(sigint_timeout)
            if not exited and _killpg(signal.SIGINT) and not _wait(sigint_timeout):
                # SIGTERM — last chance to shut down cleanly.
                print(f"[LearnerManager] SIGINT timeout; escalating to SIGTERM")
                if _killpg(signal.SIGTERM) and not _wait(sigterm_timeout):
                    # SIGKILL — unconditional teardown.
                    print(f"[LearnerManager] SIGTERM timeout; force-killing with SIGKILL")
                    _killpg(signal.SIGKILL)
                    self.process.wait()

            # A force-killed torchrun cannot forward to ranks in their own
            # process groups. Reap the recorded descendants before reporting
            # that this node's learner group is down.
            _, remaining = psutil.wait_procs(_live_ranks(children), timeout=sigterm_timeout)
            remaining = _live_ranks(remaining)
            if remaining:
                for child in remaining:
                    try:
                        child.kill()
                    except psutil.NoSuchProcess:
                        pass
                _, remaining = psutil.wait_procs(remaining, timeout=sigterm_timeout)
                remaining = _live_ranks(remaining)
                if remaining:
                    print(f"[LearnerManager] ✗ Learner ranks did not exit: {[child.pid for child in remaining]}")
                    return False

            self.learner_info.status = ProcessStatus.STOPPED
            print(f"[LearnerManager] ✓ Learner stopped")
            return True
        except Exception as e:
            print(f"[LearnerManager] ✗ Error stopping learner: {e}")
            return False
    
    def validate_restart(self, *, checkpoint: str | None, fresh_start: bool = False,
                         learner_config: str | None = None,
                         **overrides: Any) -> str:
        """Reject invalid replacements before stopping the current learner.

        Loaded rollout scripts retain their environment and policy schema. A
        replacement therefore keeps the launch configuration. A learner-only
        YAML overlay may change training fields declared by the learner. Returns
        its content digest for the coordinator's cross-node agreement check.
        """
        allowed = {"wandb_name", "wandb_notes", "wandb_tags", "wandb_group", "run_name"}
        unknown = set(overrides) - allowed
        if unknown:
            raise ValueError(f"unsupported restart override(s): {sorted(unknown)}; allowed: {sorted(allowed)}")
        for key, value in overrides.items():
            if key == "wandb_tags":
                if not isinstance(value, list) or any(not isinstance(tag, str) for tag in value):
                    raise ValueError("restart override wandb_tags must be a list of strings")
            elif value is not None and not isinstance(value, str):
                raise ValueError(f"restart override {key} must be a string or None")
        from dex_scale.lifecycle.learner_config import overrides_digest
        learner_overrides = {}
        if learner_config is not None:
            if not isinstance(learner_config, str) or not learner_config:
                raise ValueError("learner_config must be a non-empty YAML path or None")
            from dex_scale.learners import get_learner
            learner_overrides = get_learner(self.learner_name).validate_learner_config(learner_config)
        if checkpoint is None:
            if not fresh_start:
                raise ValueError("restart requires a checkpoint or explicit fresh_start=True")
        elif fresh_start:
            raise ValueError("restart takes either a checkpoint or fresh_start=True, not both")
        elif not Path(checkpoint).is_file():
            raise FileNotFoundError(f"restart checkpoint does not exist: {checkpoint}")
        return overrides_digest(learner_overrides)

    def set_checkpoint_pruning_paused(self, paused: bool) -> bool:
        """Suspend retention through replacement startup, without copying checkpoints."""
        return LearnerSession(self.buffer_name).set_checkpoint_pruning_paused(paused)

    def restart(self, *, checkpoint: str | None = None, fresh_start: bool = False,
                learner_config: str | None = None,
                expected_learner_config_digest: str | None = None,
                **overrides: Any) -> bool:
        """Replace the learner subprocess after its writers have released IPC.

        The replay pool is recreated. Simulator scripts keep their environment
        and wait for the replacement learner's session to become ready.
        """
        was_paused = self.set_checkpoint_pruning_paused(True)
        try:
            digest = self.validate_restart(checkpoint=checkpoint, fresh_start=fresh_start,
                                           learner_config=learner_config, **overrides)
            if expected_learner_config_digest is not None and digest != expected_learner_config_digest:
                raise ValueError("learner_config changed after preparation; prepare the learner operation again")
        except BaseException:
            self.set_checkpoint_pruning_paused(was_paused)
            raise
        if not self.stop(sigint_timeout=60.0):
            return False
        return self.start_replacement(checkpoint=checkpoint, fresh_start=fresh_start,
                                      learner_config=learner_config,
                                      expected_learner_config_digest=digest, **overrides)

    def start_replacement(self, *, checkpoint: str | None = None, fresh_start: bool = False,
                          learner_config: str | None = None,
                          expected_learner_config_digest: str | None = None,
                          **overrides: Any) -> bool:
        """Start this node's replacement after the coordinator stopped all nodes.

        This phase never signals a process. Local ranks keep their original
        torchrun topology and attach to the replacement rendezvous together.
        Omitting learner_config uses the original experiment settings and task
        arguments; an earlier start's overlay is never inherited implicitly.
        """
        digest = self.validate_restart(checkpoint=checkpoint, fresh_start=fresh_start,
                                       learner_config=learner_config, **overrides)
        if expected_learner_config_digest is not None and digest != expected_learner_config_digest:
            raise ValueError("learner_config changed after preparation; prepare the learner operation again")
        if self.process is not None and self.process.poll() is None:
            return False
        endpoint = LearnerSession(self.buffer_name).read()
        if endpoint is None or endpoint.state != "waiting":
            raise RuntimeError("learner restart requires a clean IPC drain; the previous owner did not finish teardown")
        self.checkpoint = checkpoint
        self.learner_config = learner_config
        # Replacement has an explicit checkpoint-or-fresh choice, not launch recovery.
        self.resume_own_run = False
        self.learner_config_digest = digest
        self.wandb_name = overrides.get("wandb_name", self.wandb_name)
        self.wandb_notes = overrides.get("wandb_notes", self.wandb_notes)
        self.wandb_tags = overrides.get("wandb_tags", self.wandb_tags)
        self.wandb_group = overrides.get("wandb_group", self.wandb_group)
        self.run_name = overrides.get("run_name", self.run_name)
        return self.start(output_callback=self.output_callback, preserve_env_info=True)

    def _owns_endpoint(self, endpoint: LearnerEndpoint) -> bool:
        if self.process is None:
            return False
        # A rank may fail setup and exit before the first readiness poll. Its
        # launch token survives in discovery after ancestry can no longer be read.
        if self._launch_id is not None and endpoint.launch_id == self._launch_id:
            return True
        if endpoint.generation == self._session_generation or endpoint.owner_pid == self.process.pid:
            return True
        try:
            # torchrun starts each rank in its own session/process group.
            # Their ancestry, not their PGID, identifies this launcher.
            return any(parent.pid == self.process.pid for parent in psutil.Process(endpoint.owner_pid).parents())
        except psutil.NoSuchProcess:
            return False

    def lifecycle_status(self) -> dict[str, int | str | bool | None]:
        """Report this node's learner group and allocation generation."""
        endpoint = LearnerSession(self.buffer_name).read()
        shards = {self.shard_layout["index"]} if self.shard_layout else set(range(len(self.learner_gpus)))
        return {
            "pid": self.learner_info.pid,
            "alive": self.is_alive(),
            "state": endpoint.state if endpoint is not None else "starting",
            "generation": endpoint.generation if endpoint is not None else None,
            "restart_supported": True,
            "training_started": (endpoint is not None and self._launch_id is not None
                                 and all(endpoint.trained_shards.get(shard) == self._launch_id for shard in shards)),
        }

    def request_experiment_stop(self) -> bool:
        """Stop this experiment's waiting clients without affecting another owner."""
        session = LearnerSession(self.buffer_name)
        endpoint = session.read()
        if endpoint is None or not self._owns_endpoint(endpoint):
            return False
        return session.stop(expected_generation=endpoint.generation, env_info_name=self.buffer_name)

    def get_pid(self) -> Optional[int]:
        """Get learner process PID."""
        return self.learner_info.pid
    
    def get_status(self) -> ProcessStatus:
        """Get learner status."""
        return self.learner_info.status
    
    def set_status(self, status: ProcessStatus) -> None:
        """Set learner status."""
        self.learner_info.status = status
    
    def get_info(self) -> LearnerInfo:
        """Get learner information."""
        return self.learner_info
    
    def is_running(self) -> bool:
        """Check if learner is currently running."""
        return self.is_alive() and self.learner_info.status == ProcessStatus.RUNNING
    
    def wait_for_ready(self, timeout: float = 300.0, abort_check_fn=None) -> bool:
        """
        Wait for learner to be ready (buffer created).

        This waits for the learner to create the shared buffer and signal readiness.

        Args:
            timeout: Maximum time to wait in seconds
            abort_check_fn: Optional callable() -> bool. If it returns True the wait
                is aborted immediately (e.g. all rollouts have failed on disk).

        Returns:
            True if learner is ready, False if timeout or aborted
        """
        import time
        session = LearnerSession(self.buffer_name)
        print(f"[LearnerManager] Waiting for learner session: {self.buffer_name}")
        start_time = time.time()
        last_progress = start_time

        while time.time() - start_time < timeout:
            endpoint = session.read()
            if endpoint is not None and self._owns_endpoint(endpoint):
                self._session_generation = endpoint.generation
                if endpoint.state == "ready":
                    print(f"[LearnerManager] ✓ Learner ready")
                    self.learner_info.status = ProcessStatus.RUNNING
                    return True

            # Check if learner crashed
            if not self.is_alive():
                exit_code = self.get_exit_code()
                print(f"[LearnerManager] ✗ Learner process died while waiting (exit code: {exit_code})")
                self.learner_info.status = ProcessStatus.FAILED
                return False

            # Check external abort condition (e.g. all rollouts failed on disk)
            if abort_check_fn and abort_check_fn():
                print("[LearnerManager] ✗ Readiness wait cancelled")
                self.learner_info.status = ProcessStatus.FAILED
                return False

            # Print progress every 10 seconds
            now = time.time()
            elapsed = now - start_time
            if now - last_progress >= 10.0:
                print(f"[LearnerManager] Still waiting... ({int(elapsed)}s elapsed)")
                last_progress = now
            time.sleep(0.1)

        print(f"[LearnerManager] ⚠️  Timeout waiting for learner ready after {int(timeout)}s")
        print(f"[LearnerManager] Learner process is {'alive' if self.is_alive() else 'dead'}")
        return False
