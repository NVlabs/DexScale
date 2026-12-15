"""
Registry-based Learner Runner.

This script uses the learner registry to run any registered learner learner.
It provides a clean, framework-agnostic interface for training.

The base class (Learner) handles all infrastructure:
- Buffer creation and management
- Shared policy storage (IPC with rollouts)
- Config parsing and overrides  
- Environment info discovery
- Checkpointing (save/load)
- Weights & Biases logging
- Distributed training (DDP) setup
- Training loop

Usage:
    # Use dex-rl (default):
    python -m dex_scale.runners.learner --task Isaac-Ant --num_envs 4096
    
    # Use custom learner:
    python -m dex_scale.runners.learner --learner my_custom_ppo --task Isaac-Ant --num_envs 4096
    
    # With distributed training:
    torchrun --nnodes=2 --nproc_per_node=1 --node_rank=0 \
        -m dex_scale.runners.learner --task Isaac-Ant --num_envs 4096

Architecture:
    - Learner: Creates buffer, waits for data, trains, shares policy
    - Rollout processes: Fill buffer, compute values, mark complete
    - Base class handles all infrastructure
"""

import argparse
import json
import os
import sys
from pathlib import Path

# Disable W&B git access BEFORE any wandb imports
os.environ.setdefault('WANDB_DISABLE_GIT', 'true')

import torch
from dex_scale.learners import get_learner
from dex_scale.utils.startup_budgets import STARTUP_TIMEOUT_S
from dex_scale.utils import distributed


def _parse_hooks(hooks_json: str | None):
    """Decode the orchestrator's ``--hooks`` JSON arg into HookSpec
    objects. Returns an empty list when the arg wasn't passed.

    The wire payload is a JSON list of
    ``{module, qualname, args, phases}`` dicts (see
    :meth:`dex_scale.lifecycle.HookSpec.to_wire`). Failures during
    decode or class resolution are surfaced as an explicit error
    rather than silently dropping hooks — a missing hook is a
    misconfiguration the user should know about immediately.
    """
    if not hooks_json:
        return []
    from dex_scale.lifecycle import HookSpec
    return [HookSpec.from_wire(payload) for payload in json.loads(hooks_json)]


def _refuse_split_world(args) -> None:
    """Fail loud when dex-scale runs single-process but the env declares a larger world.

    ``is_torchrun_launched`` is the sole source of ``args.distributed / rank / world_size``, and
    any launcher can set RANK / WORLD_SIZE / LOCAL_RANK by hand without an elastic agent. Then
    dex-scale decides rank 0 of 1 while dex-rl's DistributedContext.from_env still reads the env
    and calls init_process_group(rank=1, world_size=2): two halves of one process disagreeing
    about the world. Launch under torchrun, or pass --distributed with --rank / --world_size."""
    world = int(os.environ.get("WORLD_SIZE", 1) or 1)
    if not args.distributed and world > 1:
        raise RuntimeError(
            f"WORLD_SIZE={world} (RANK={os.environ.get('RANK')!r}) is set but this learner was not "
            f"launched by torchrun (no elastic agent in the environment) and --distributed was not "
            f"passed, so it would run as rank 0 of 1 while dex-rl reads rank/world from the env. "
            f"Launch it with torchrun, or pass --distributed --rank/--world_size explicitly")

def main():
    """Main entry point - creates and runs learner using registry."""
    
    # Parse command line arguments
    parser = argparse.ArgumentParser(description='Registry-based Learner Runner')
    
    # Implementation selection
    parser.add_argument('--learner', type=str, default=None,
                        help='Registered learner name (default: dex_rl)')
    
    # Task configuration
    parser.add_argument('--task', type=str, required=True,
                        help='Isaac Lab task name (e.g., Isaac-Ant)')
    parser.add_argument('--max_num_tasks', type=int, default=None,
                        help='Multi-task: the one-hot width (reserved task slots); binds a recipe root num_tasks')
    parser.add_argument('--task_index_map', type=json.loads, default=None,
                        help='Multi-task: declared task -> one-hot slot map (JSON), stored in checkpoints and '
                             'checked on resume')
    parser.add_argument('--envs_per_rollout', type=int, required=True,
                        help='Environments per rollout worker (buffer/batch divisibility unit)')
    parser.add_argument('--config', type=str, default=None,
                        help='Path to RL algorithm config file (default: auto-discover from task registry)')
    parser.add_argument('--learner_config', type=str, default=None,
                        help='YAML overlay of learner-approved training settings for a replacement learner')
    parser.add_argument('--learner_config_digest', type=str, default=None,
                        help=argparse.SUPPRESS)
    
    # Buffer configuration
    parser.add_argument('--buffer_name', type=str, default=None,
                        help='Shared buffer name (default: auto-generated from task name)')
    parser.add_argument('--learner_gpus', type=str, required=True,
                        help='Comma-separated list of GPUs assigned to learner ranks on this node '
                             '(e.g. "cuda:0,cuda:1"). This rank\'s GPU is selected by LOCAL_RANK '
                             'index into this list. Passed by LearnerManager._build_command.')
    
    # Training configuration. Note: the training budget (max iterations)
    # is NOT a CLI knob — it comes from the experiment config's
    # ``num_updates`` field (overridable via ``task_args`` or the yaml).
    # The learner reads ``exp.num_updates`` directly so the loop cap
    # and the algo's linear-LR-schedule horizon can't drift apart.
    parser.add_argument('--seed', type=int, default=None,
                        help='Random seed override')
    parser.add_argument('--checkpoint', type=str, default=None,
                        help='Path to checkpoint to resume from')
    
    # Logging configuration
    parser.add_argument('--logdir', type=str, default=None,
                        help='Directory for training logs (default: logs/experiments)')
    parser.add_argument('--experiment_name', type=str, default=None,
                        help='Experiment name (default: extracted from task name)')
    
    # Distributed training (torch.distributed)
    parser.add_argument('--distributed', action='store_true',
                        help='Enable torch.distributed for multi-learner gradient sync')
    parser.add_argument('--elastic_connection', type=str, default=None,
                        help='Job-owned learner admission record (JSON; supplied by the orchestrator)')
    parser.add_argument('--shard_layout', type=str, default=None,
                        help='JSON {"index","shards","create"}: this elastic owner\'s shard of the node allocation')
    parser.add_argument('--master_addr', type=str, default='localhost',
                        help='Master address for torch.distributed (default: localhost)')
    parser.add_argument('--master_port', type=int, default=29500,
                        help='Master port for torch.distributed (default: 29500)')
    parser.add_argument('--rank', type=int, default=0,
                        help='Rank for torch.distributed (default: 0, master learner)')
    parser.add_argument('--world_size', type=int, default=1,
                        help='World size for torch.distributed (default: 1, single learner)')
    
    # Setup scripts
    parser.add_argument('--setup_script', type=str, action='append', default=None,
                        help='Optional Python script(s) to run before learner initialization (e.g., register networks). Can be specified multiple times.')

    # Startup timeout — read by load_algorithm_config / wait_for_env_info paths.
    parser.add_argument('--startup_timeout', type=float, default=STARTUP_TIMEOUT_S,
                        help=f'Node-local seconds to wait during startup for env info, '
                             f'learner buffer, policy sync (default: {STARTUP_TIMEOUT_S:.0f}s).')
    parser.add_argument('--learner_ready_timeout', type=float, default=0.0,
                        help='Fleet startup barrier deadline (s): env-info wait + TCPStore barrier '
                             'across ALL ranks before the first torch collective. Set by the '
                             'orchestrator (LearnerManager) when the barrier is on; absent = off.')

    # Unified dex_scale debug flag. When set, exports DEX_SCALE_DEBUG=1
    # into this process's env so dex_scale subsystems that check
    # ``dex_scale.utils.debug.is_debug_enabled()`` turn on. OFF by
    # default — zero per-iter cost in production.
    parser.add_argument('--debug', action='store_true',
                        help='Enable dex_scale debug paths '
                             '(alignment checks, fingerprints, traces). '
                             'Exported as DEX_SCALE_DEBUG=1. OFF in production.')
    
    # Learner and rollout lifecycle hooks (JSON list of HookSpec wire payloads).
    parser.add_argument('--hooks', type=str, default=None,
                        help='JSON-encoded list of HookSpec wire payloads '
                             '(see dex_scale.lifecycle). Empty / unset = no hooks.')
    parser.add_argument('--asset_trees', type=json.loads, default={},
                        help='JSON tree name -> pinned root (ExperimentConfig.asset_trees); '
                             'bound before the algorithm is built.')

    # Weights & Biases configuration — name/notes/tags/group, the
    # standard wandb.init quartet (matches dex_rl's WandbLogger and
    # PyTorch Lightning's WandbLogger).
    parser.add_argument('--wandb_project', type=str, default=None,
                        help='W&B project name (default: dex_scale)')
    parser.add_argument('--wandb_entity', type=str, default=None,
                        help='W&B entity (username/team)')
    parser.add_argument('--wandb_name', type=str, default=None,
                        help='W&B run name (default: auto-generated)')
    parser.add_argument('--wandb_notes', type=str, default=None,
                        help='W&B description / notes field for this run.')
    parser.add_argument('--wandb_tag', action='append', default=[],
                        help='W&B tag (repeatable).')
    parser.add_argument('--wandb_group', type=str, default=None,
                        help='W&B group (organises multi-rank / multi-seed runs).')
    parser.add_argument('--wandb_run_id', type=str, default=None,
                        help='Stable W&B run id; rejoins the run on relaunch.')
    parser.add_argument('--resume_own_run', action='store_true',
                        help="Resume this run's newest uploaded checkpoint; --checkpoint is a fallback on proven absence.")
    parser.add_argument('--run_name', type=str, default=None,
                        help='Run name for logs and wandb (default: experiment_name + timestamp)')

    # Async-PPO knobs (read by base_learner._resolve_buffer_capacity).
    parser.add_argument('--capacity_slots', type=int, default=None,
                        help='Buffer capacity in slots (required; must be a multiple of envs_per_rollout)')
    parser.add_argument('--learner_batch_slots', type=int, default=None,
                        help='Buffer slots consumed per training iteration (required; multiple of envs_per_rollout)')
    parser.add_argument('--stale_timeout', type=float, default=None,
                        help='Seconds without writer heartbeats before a FILLING slot is reclaimed (default: 60)')
    parser.add_argument('--metadata_lock_timeout_s', type=float, default=None,
                        help='Seconds a blocking acquire of the shared slot-table lock waits before failing loud '
                             '(default: 30)')
    parser.add_argument('--replay_buffer', type=str, default=None,
                        help='JSON dict of BufferConfig fields (Plane-1 buffer knobs); None = defaults')
    parser.add_argument('--learner_inference_policy', type=str, default='shared',
                        help="Inference policy: 'shared' (live weights) or 'frozen' (decoupled, async)")
    parser.add_argument('--p2p_queue_size', type=int, default=100,
                        help='Cross-GPU P2P copy-queue depth (NodeConfig.p2p_queue_size)')
    parser.add_argument('--p2p_backpressure_timeout', type=float, default=0.001,
                        help='Seconds a writer waits on a full P2P copy queue before the write fails '
                             '(NodeConfig.p2p_backpressure_timeout)')
    parser.add_argument('--frozen_policy_publish', type=str, default='best_effort',
                        choices=['best_effort', 'blocking'],
                        help="Frozen-snapshot publish: 'best_effort' (skip if a reader holds it) or 'blocking'")
    parser.add_argument('--frozen_publish_drain_s', type=float, default=5.0,
                        help='Seconds a blocking frozen publish waits for readers before skipping '
                             '(NodeConfig.frozen_publish_drain_s)')

    # Parse known args to allow Hydra-style overrides
    args, unknown_args = parser.parse_known_args()

    # Honor --debug for standalone launches (orchestrator sets the
    # env var itself before forking; this branch handles the
    # ``python -m dex_scale.runners.learner --debug ...`` case).
    if args.debug:
        os.environ["DEX_SCALE_DEBUG"] = "1"

    # Compute per-rank device binding from LOCAL_RANK and --learner_gpus
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    learner_gpus = args.learner_gpus.split(",")
    if local_rank >= len(learner_gpus):
        raise RuntimeError(
            f"LOCAL_RANK={local_rank} but only {len(learner_gpus)} learner GPUs "
            f"specified: {learner_gpus}. Check --nproc_per_node vs --learner_gpus.")
    device = learner_gpus[local_rank]                # this rank's compute + buffer-shard device
    buffer_device = device                           # each rank owns its OWN shard on its OWN GPU (sharded buffer)
    torch.cuda.set_device(device)
    print(f"[run_learner] LOCAL_RANK={local_rank} bound to device {device}")

    # Detect if launched via torchrun and override args with elastic configuration
    if distributed.is_torchrun_launched():
        print("[Learner] ✓ Detected torchrun launch (elastic training)")
        elastic_config = distributed.get_distributed_config_from_env()
        
        # Override command-line args with torchrun's environment variables
        args.distributed = elastic_config['distributed']
        args.rank = elastic_config['rank']
        args.world_size = elastic_config['world_size']
        args.master_addr = elastic_config['master_addr']
        args.master_port = elastic_config['master_port']
        
        print(f"[Learner] Elastic config:")
        print(f"  Global Rank:     {args.rank}/{args.world_size}")
        print(f"  Local Rank:      {elastic_config['local_rank']}/{elastic_config['local_world_size']}")
        print(f"  Node (Group):    {elastic_config['group_rank']}")
        print(f"  Master:          {args.master_addr}:{args.master_port}")
        print()
    _refuse_split_world(args)

    if args.distributed:
        os.environ['RANK'] = str(args.rank)
        os.environ['WORLD_SIZE'] = str(args.world_size)
        os.environ['MASTER_ADDR'] = args.master_addr
        os.environ['MASTER_PORT'] = str(args.master_port)
        print(f"[Learner] DDP Configuration:")
        print(f"  Rank: {args.rank}/{args.world_size}")
        print(f"  Local Rank: {local_rank}")
        print(f"  Master: {args.master_addr}:{args.master_port}")
        print()
    
    # Execute setup scripts if provided (e.g., register custom networks, import custom tasks)
    if args.setup_script:
        for i, script_path in enumerate(args.setup_script, 1):
            if os.path.exists(script_path):
                print(f"\n[Learner] Executing setup script {i}/{len(args.setup_script)}: {script_path}")
                try:
                    with open(script_path, 'r', encoding='utf-8') as f:
                        exec(f.read(), {'__name__': '__main__'})
                    print(f"[Learner] ✓ Setup script {i} executed successfully\n")
                except Exception as e:
                    print(f"[Learner] ✗ Setup script {i} failed: {e}")
                    import traceback
                    traceback.print_exc()
                    raise RuntimeError(f"Setup script execution failed: {e}")
            else:
                print(f"[Learner] ⚠️  Setup script {i} not found: {script_path}")
                raise FileNotFoundError(f"Setup script not found: {script_path}")
    
    # Generate buffer name if not provided
    if args.buffer_name:
        buffer_name = args.buffer_name
        print(f"\n[Learner] Using custom buffer name: {buffer_name}\n")
    else:
        # Default buffer name with unique PID for multi-node tests on same physical node
        learner_pid = os.getpid()
        task_name = args.task.lower().replace("-", "_")
        buffer_name = f'{task_name}_experiences_pid{learner_pid}'
        print(f"\n[Learner] Generated unique buffer name: {buffer_name}\n")
    
    from dex_scale.utils.role_selection import resolve_roles
    try:
        args.learner = resolve_roles(learner=args.learner)[0]
        learner_class = get_learner(args.learner)
    except ValueError as error:
        parser.error(str(error))
    print(f"[Learner] Selected learner: {learner_class.__name__}")

    # Config handling:
    # - If provided explicitly: use it
    # - If not provided: will be received from rollout via EnvInfoSharing
    config_path = args.config
    if config_path is None:
        print(f"[Learner] No config provided - will receive from rollout via EnvInfoSharing")
    
    # Parse lifecycle hooks from --hooks JSON payload. Empty list when
    # the experiment config didn't declare any; the learner skips
    # construction in that case.
    hook_specs = _parse_hooks(args.hooks)
    elastic_connection = json.loads(args.elastic_connection) if args.elastic_connection else None

    # Build config dict for learner
    config = {
        'task': args.task,
        'task_index_map': args.task_index_map,
        'max_num_tasks': args.max_num_tasks,
        'envs_per_rollout': args.envs_per_rollout,
        'capacity_slots': args.capacity_slots,
        'learner_batch_slots': args.learner_batch_slots,
        'stale_timeout': args.stale_timeout,
        'metadata_lock_timeout_s': args.metadata_lock_timeout_s,
        'replay_buffer': json.loads(args.replay_buffer) if args.replay_buffer else None,
        'learner_inference_policy': args.learner_inference_policy,
        'frozen_policy_publish': args.frozen_policy_publish,
        'frozen_publish_drain_s': args.frozen_publish_drain_s,
        'p2p_queue_size': args.p2p_queue_size,
        'p2p_backpressure_timeout': args.p2p_backpressure_timeout,
        'learner_gpus': args.learner_gpus,
        'config': config_path,  # Path to RL algorithm config (auto-discovered or explicit)
        'learner_config': args.learner_config,
        'learner_config_digest': args.learner_config_digest,
        'learner_launch_id': os.environ.get('DEX_SCALE_LEARNER_LAUNCH_ID', ''),
        'buffer_name': buffer_name,
        'buffer_device': buffer_device,             # owner's device: same on all ranks
        'policy_device': device,                    # per-rank: each rank runs its model on its own GPU
        'logdir': args.logdir or 'logs/experiments',
        'experiment_name': args.experiment_name,
        'seed': args.seed,
        'checkpoint': args.checkpoint,

        # Distributed training
        'distributed': args.distributed,
        'master_addr': args.master_addr,
        'master_port': args.master_port,
        'rank': args.rank,
        'elastic_connection': elastic_connection,
        'shard_layout': json.loads(args.shard_layout) if args.shard_layout else None,
        'env_info_name': None if elastic_connection is None else elastic_connection['env_info_name'],
        'world_size': args.world_size,

        # W&B — name/notes/tags/group quartet.
        'wandb_project': args.wandb_project,
        'wandb_entity': args.wandb_entity,
        'wandb_name': args.wandb_name,
        'wandb_notes': args.wandb_notes,
        'wandb_tags': args.wandb_tag,
        'wandb_group': args.wandb_group,
        'wandb_run_id': args.wandb_run_id,
        'resume_own_run': args.resume_own_run,
        'run_name': args.run_name,

        # Hydra-style overrides
        'config_overrides': unknown_args,

        # Startup grace period — used by load_algorithm_config (env-info
        # exchange) and any downstream sync waits.
        'startup_timeout': args.startup_timeout,
        'learner_ready_timeout': args.learner_ready_timeout,

        # Lifecycle hooks (parsed from --hooks JSON above; see
        # dex_scale.lifecycle).  Empty list = no hooks.
        'hooks': hook_specs,
        'asset_trees': args.asset_trees,
    }
    
    from dex_scale.lifecycle.learner_slot import learner_slot
    with learner_slot(str(torch.cuda.get_device_properties(device).uuid), buffer_name):
        print(f"\n[Learner] Creating learner: {learner_class.__name__}")
        learner = learner_class(config)
        try:
            print(f"[Learner] Setting up learner...")
            learner.setup()
            print(f"[Learner] ✓ Agent setup complete")
            print(f"[Learner] Starting training...")
            learner.run()
        except KeyboardInterrupt:
            print("\n[Learner] Training interrupted by user")
        except Exception as e:
            print(f"\n[Learner] ✗ Training failed: {e}")
            import traceback
            traceback.print_exc()
            raise
        finally:
            try:
                learner.on_shutdown()
            except Exception as e:
                print(f"[Learner] Warning: Error during cleanup: {e}")
                import traceback
                traceback.print_exc()

if __name__ == '__main__':
    main()
