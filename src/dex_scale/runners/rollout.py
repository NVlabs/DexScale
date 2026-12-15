"""
Registry-based Rollout Runner.

This script uses the rollout registry to run any registered rollout rollout.
It provides a clean, framework-agnostic interface for rollout collection.

The base class (Rollout) handles all infrastructure:
- Buffer connection
- Policy syncing (IPC with learner)
- Environment info sharing
- Config parsing and overrides
- Collection loop

Usage:
    # Use dex-rl (default):
    isaac-sim-python.sh -m dex_scale.runners.rollout --task Isaac-Ant --num_envs 4096 --worker_id 0
    
    # Use custom rollout:
    isaac-sim-python.sh -m dex_scale.runners.rollout --rollout my_custom_ppo --task Isaac-Ant --num_envs 4096 --worker_id 0

Architecture:
    - Rollout: Attaches to buffer, runs episodes, fills buffer
    - Learner: Waits for data, trains, shares updated policy
    - Base class handles all infrastructure
"""

import argparse
import json
import os
import sys
import traceback

from dex_scale.rollouts import get_rollout
from dex_scale.utils.startup_budgets import STARTUP_TIMEOUT_S


def _parse_hooks(hooks_json: str | None):
    """Decode the orchestrator's ``--hooks`` JSON arg into HookSpec
    objects (mirrors :func:`dex_scale.runners.learner._parse_hooks`)."""
    if not hooks_json:
        return []
    from dex_scale.lifecycle import HookSpec
    return [HookSpec.from_wire(payload) for payload in json.loads(hooks_json)]

def main():
    """Main entry point - creates and runs rollout using registry."""
    
    # Parse command line arguments
    parser = argparse.ArgumentParser(description='Registry-based Rollout Runner')
    
    # Implementation selection
    parser.add_argument('--rollout', type=str, default=None,
                        help='Registered rollout name (default: dex_rl)')
    
    parser.add_argument("--published_info_specs", type=json.loads, default=None, help=argparse.SUPPRESS)

    # Task configuration
    parser.add_argument('--task', type=str, required=True,
                        help='Isaac Lab task name (e.g., Isaac-Ant)')
    parser.add_argument('--envs_per_rollout', type=int, required=True,
                        help='Number of parallel environments for this worker')
    parser.add_argument('--worker_id', type=int, required=True,
                        help='Unique worker ID for this rollout process')
    parser.add_argument('--rollout_idx', type=int, default=0,
                        help='Sequential rollout index (0, 1, 2, ...) for multi-rollout coordination')
    parser.add_argument('--num_rollouts', type=int, default=1,
                        help='Total number of rollout workers')
    parser.add_argument('--node_rank', type=int, default=0,
                        help=('Distributed-training node rank (0 = master). '
                              'Combined with --rollout_idx by the rollout to '
                              'produce a globally-unique seed offset; without '
                              'it, cross-node rollouts at the same '
                              'rollout_idx would collide on seed.'))
    parser.add_argument('--task_index', type=int, default=-1,
                        help='Task index for multi-task one-hot encoding (-1 = disabled)')
    parser.add_argument('--max_num_tasks', type=int, default=0,
                        help='Max number of tasks for one-hot encoding (0 = disabled)')
    parser.add_argument('--task_index_map', type=json.loads, default=None,
                        help='JSON task-name to index mapping for named metric reports')
    parser.add_argument('--config', type=str, default=None,
                        help='Path to RL algorithm config file (default: auto-discover from task registry)')
    parser.add_argument('--hooks', type=str, default=None,
                        help='JSON-encoded list of HookSpec wire payloads '
                             '(see dex_scale.lifecycle). Empty / unset = no hooks.')
    parser.add_argument('--asset_trees', type=json.loads, default={},
                        help='JSON tree name -> pinned root (ExperimentConfig.asset_trees); '
                             'bound before the env and policy are built.')
    parser.add_argument('--logdir', type=str, default=None,
                        help='Run-output root directory (matches the '
                             'learner). Lifecycle hooks resolve '
                             '<logdir>/<run_name> as the artifact-drop '
                             'directory.')
    parser.add_argument('--run_name', type=str, default=None,
                        help='Run identifier; combined with --logdir.')
    
    # Buffer configuration
    parser.add_argument('--elastic', action='store_true', help='Route collection across the job replay shards')
    parser.add_argument('--metadata_connection', type=json.loads, default=None,
                        help='Existing elastic job Store for collector metadata agreement')
    parser.add_argument('--buffer_name', type=str, default=None,
                        help='Shared buffer name (default: auto-generated from task name)')
    parser.add_argument('--env_info_name', type=str, default=None,
                        help='Environment publication name (default: shared buffer name)')
    parser.add_argument('--metadata_seal', type=json.loads, default=None,
                        help='Reconciled metadata for admission to an existing job')
    parser.add_argument('--device', type=str, default='cuda:0',
                        help='Device for simulation and policy')
    
    # Training configuration
    parser.add_argument('--seed', type=int, default=None,
                        help='Random seed override')
    parser.add_argument('--max_epochs', type=int, default=None,
                        help='Maximum epochs (None = run indefinitely)')
    
    # Setup scripts
    parser.add_argument('--setup_script', type=str, action='append', default=None,
                        help='Optional Python script(s) to run before rollout initialization (e.g., register tasks, networks). Can be specified multiple times.')

    # Startup timeout — read by base_rollout policy-metadata wait.
    parser.add_argument('--startup_timeout', type=float, default=STARTUP_TIMEOUT_S,
                        help=f'Seconds to wait during startup for the learner to be ready and for policy '
                             f'metadata sync; the orchestrator passes its learner-ready wait (default: {STARTUP_TIMEOUT_S:.0f}s).')

    # Rollout policy transport (async PPO): consumed by base_rollout's
    # SharedPolicy construction. 'auto' preserves auto-detect.
    parser.add_argument('--rollout_policy_sync_strategy', type=str, default='auto',
                        help="Policy transport: 'auto' (auto-detect), 'alias', or 'copy'.")

    # Environment selections come from the experiment; omission keeps task defaults.
    parser.add_argument('--physics', type=str, default=None,
                        help="Physics preset the task cfg declares (e.g. newton_mjwarp); "
                             "omission keeps the task's physics configuration.")
    from dex_scale.utils.camera_presets import add_camera_arg
    add_camera_arg(parser)

    # Unified dex_scale debug flag. When set, exports DEX_SCALE_DEBUG=1
    # into this process's env so dex_scale subsystems that check
    # ``dex_scale.utils.debug.is_debug_enabled()`` turn on. OFF by
    # default — zero per-iter cost in production.
    # dex_rl_recorder only: a dormant clip recorder on a dedicated worker slot.
    parser.add_argument('--recorder_video_source', type=str, default=None,
                        help='Isaac Lab VideoRecorderCfg.source for the recorder rollout')
    parser.add_argument('--recorder_every_versions', type=int, default=100,
                        help='Recorder: clip every N policy versions')
    parser.add_argument('--recorder_video_length', type=int, default=300,
                        help='Recorder: env steps per clip')
    parser.add_argument('--recorder_no_wandb', action='store_true',
                        help='Recorder: do not log clips into the training W&B run')
    parser.add_argument('--debug', action='store_true',
                        help='Enable dex_scale debug paths. OFF in production.')

    # Parse known args to allow Hydra-style overrides
    args, unknown_args = parser.parse_known_args()

    # Honor --debug for standalone launches.
    if args.debug:
        os.environ["DEX_SCALE_DEBUG"] = "1"

    # Execute setup scripts if provided (e.g., register custom tasks, networks)
    if args.setup_script:
        for i, script_path in enumerate(args.setup_script, 1):
            if os.path.exists(script_path):
                print(f"\n[Rollout {args.worker_id}] Executing setup script {i}/{len(args.setup_script)}: {script_path}")
                try:
                    with open(script_path, 'r', encoding='utf-8') as f:
                        exec(f.read(), {'__name__': '__main__'})
                    print(f"[Rollout {args.worker_id}] ✓ Setup script {i} executed successfully\n")
                except Exception as e:
                    print(f"[Rollout {args.worker_id}] ✗ Setup script {i} failed: {e}")
                    traceback.print_exc()
                    raise RuntimeError(f"Setup script execution failed: {e}")
            else:
                print(f"[Rollout {args.worker_id}] ⚠️  Setup script {i} not found: {script_path}")
                raise FileNotFoundError(f"Setup script not found: {script_path}")
    
    # Generate buffer name if not provided (must match learner's buffer name)
    if args.buffer_name:
        buffer_name = args.buffer_name
        print(f"\n[Rollout {args.worker_id}] Using custom buffer name: {buffer_name}\n")
    else:
        # Try to infer from environment variable set by orchestrator
        learner_pid = os.getenv('LEARNER_PID')
        if learner_pid:
            task_name = args.task.lower().replace("-", "_")
            buffer_name = f'{task_name}_experiences_pid{learner_pid}'
            print(f"\n[Rollout {args.worker_id}] Inferred buffer name from LEARNER_PID: {buffer_name}\n")
        else:
            print(f"\n[Rollout {args.worker_id}] ⚠️  No buffer_name provided and LEARNER_PID not set")
            print(f"[Rollout {args.worker_id}]    Please provide --buffer_name or ensure orchestrator sets LEARNER_PID")
            sys.exit(1)
    
    from dex_scale.utils.role_selection import resolve_roles
    try:
        args.rollout = resolve_roles(rollout=args.rollout)[1]
        rollout_class = get_rollout(args.rollout)
    except ValueError as error:
        parser.error(str(error))
    print(f"[Rollout {args.worker_id}] Selected rollout: {rollout_class.__name__}")

    # Config discovery is now handled by the rollout's load_algorithm_config() method
    # The rollout will auto-discover from task registry if --config is not provided
    # This allows different rollouts to use different config entry points (e.g., 'teacher_cfg_entry_point' for Dextrah)
    config_path = args.config
    
    # Parse --hooks JSON into HookSpec objects. See dex_scale.runners.learner
    # _parse_hooks — identical decoder. Empty list when unset.
    hook_specs = _parse_hooks(args.hooks)

    # Build config dict for rollout
    config = {
        'task': args.task,
        'published_info_specs': args.published_info_specs,
        'envs_per_rollout': args.envs_per_rollout,
        'rollout_policy_sync_strategy': args.rollout_policy_sync_strategy,
        'physics': args.physics,
        'camera_renderer': args.camera_renderer,
        'worker_id': args.worker_id,
        'buffer_name': buffer_name,
        'env_info_name': args.env_info_name,
        'metadata_seal': args.metadata_seal,
        'metadata_connection': args.metadata_connection,
        'elastic': args.elastic,
        'config': config_path,  # Path to RL algorithm config (auto-discovered or explicit)
        'device': args.device,
        'seed': args.seed,
        'max_epochs': args.max_epochs,

        # Multi-task identification
        'task_index': args.task_index,
        'max_num_tasks': args.max_num_tasks,
        'task_index_map': args.task_index_map,

        # Cross-process run-dir resolution (for lifecycle hooks).
        'logdir': args.logdir,
        'run_name': args.run_name,

        # Hydra-style overrides
        'config_overrides': unknown_args,

        # Startup grace period — used by base_rollout's policy-metadata wait.
        'startup_timeout': args.startup_timeout,

        # Lifecycle hooks (see dex_scale.lifecycle); empty = no hooks.
        'hooks': hook_specs,
        'asset_trees': args.asset_trees,

        # Recorder agent knobs (ignored by collectors).
        'recorder_video_source': args.recorder_video_source,
        'recorder_every_versions': args.recorder_every_versions,
        'recorder_video_length': args.recorder_video_length,
        'recorder_wandb': not args.recorder_no_wandb,
    }

    # ``dex_scale_sim_worker`` is the ScriptExecutor a persistent worker injects as a
    # script global; standalone runs have no request and never reuse a sim.
    worker = globals().get('dex_scale_sim_worker')
    config['reuse_sim'] = worker.current_request.reuse_sim if worker is not None else False
    if worker is not None:
        request = worker.current_request
        config['simulation_decision_callback'] = lambda decision: setattr(request, 'simulation_decision', decision)
    
    # Set environment variables for NUM_ROLLOUTS / ROLLOUT_IDX /
    # NODE_RANK (used by the rollout for cross-node seed plumbing and by
    # some envs for multi-rollout coordination).
    os.environ['NUM_ROLLOUTS'] = str(args.num_rollouts)
    os.environ['ROLLOUT_IDX'] = str(args.rollout_idx)
    os.environ['NODE_RANK'] = str(args.node_rank)

    print(f"[Rollout {args.worker_id}] Environment variables set: "
          f"NUM_ROLLOUTS={args.num_rollouts} ROLLOUT_IDX={args.rollout_idx} "
          f"NODE_RANK={args.node_rank}")
    
    # Create rollout instance
    print(f"\n[Rollout {args.worker_id}] Creating rollout: {rollout_class.__name__}")
    rollout = rollout_class(config)
    if worker is not None:
        rollout.simulation_app = worker.simulation_app
        rollout.p2p_context = worker.p2p_context
        rollout.preserve_simulation = True
    
    try:
        # Setup rollout (creates environment, connects to buffer/policy, etc.)
        print(f"[Rollout {args.worker_id}] Setting up rollout...")
        rollout.setup()
        if worker is not None:
            worker.current_request.setup_complete = True
        print(f"[Rollout {args.worker_id}] ✓ Rollout setup complete")
        
        # Run collection loop
        print(f"[Rollout {args.worker_id}] Starting rollout collection...")
        rollout.run()
        
        # If we get here, training completed successfully
        print(f"[Rollout {args.worker_id}] ✓ Collection completed successfully")
        
    except KeyboardInterrupt:
        print(f"\n[Rollout {args.worker_id}] Rollout interrupted by user")
    except Exception as e:
        # Check if this is a graceful shutdown (handled by base class)
        # Base class catches "Shutdown requested" and exits normally from run()
        # Any exception here is a real failure
        print(f"\n[Rollout {args.worker_id}] ✗ Rollout failed: {e}")
        traceback.print_exc()
        raise
    finally:
        if worker is not None:
            try:
                worker.begin_cleanup()
            except KeyboardInterrupt:
                # An API interrupt submitted immediately before this boundary
                # may already be pending. Injection is once per request, so
                # retrying shields teardown from it and all duplicate kills.
                worker.begin_cleanup()
        # Finish independent cleanup steps before propagating a real failure.
        print(f"[Rollout {args.worker_id}] Cleaning up...")
        cleanup_error = None
        try:
            if rollout:
                rollout.on_shutdown()
                if config['elastic']:
                    rollout.report_collection_exit()
                del rollout
                print(f"[Rollout {args.worker_id}] Closed rollout")
        except BaseException as e:
            print(f"[Rollout {args.worker_id}] Warning: Error closing rollout: {e!r}")
            cleanup_error = e

        if worker is None:
            try:
                from isaaclab.sim import SimulationContext
                simulation_context = SimulationContext.instance()
                if simulation_context is not None:
                    simulation_context.stop()
                    print(f"[Rollout {args.worker_id}] Cleaned up environment")
            except BaseException as e:
                print(f"[Rollout {args.worker_id}] Warning: Error cleaning environment: {e!r}")
                if cleanup_error is None:
                    cleanup_error = e

        if cleanup_error is not None:
            raise cleanup_error

if __name__ == '__main__':
    main()
