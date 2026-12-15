# Glossary

| Term | Meaning |
| --- | --- |
| Agent adapter | dex-scale integration for a learning library; use `learner="dex_rl", rollout="dex_rl"` for DexRL |
| Algorithm | The learning implementation selected inside DexRL, such as PPO, DAgger, SAC or TD3 |
| Allocation generation | Identity of one learner-owned replay/policy lifetime; changes on replacement |
| Batch slots | Number of environment horizons acquired per learner rank in a whole-horizon update |
| Buffer | Algorithm-facing contract for stored training data |
| Capacity slots | Total number of physical environment-horizon slots on one node |
| Claim | A writer's reservation of a contiguous, aligned range of slots |
| Cohort | Every participating node and local rank belonging to one distributed learner |
| CUDA IPC | CUDA interprocess sharing used to map GPU storage inside a node |
| DexScaleServer | HTTP control service and worker-pool manager on a GPU node |
| DexScaleSimWorker | Persistent simulator process that executes incoming rollout scripts |
| DDP rank | A learner process participating in distributed training |
| Flow control | Rules that gate collection or learning, for example by replay ratio |
| Frozen policy | A separately published, guarded snapshot that rollouts copy for inference |
| Horizon | Nominal number of timesteps `T` collected into one slot |
| Incarnation | A writer attachment's identity; reusing a worker ID does not continue its old trajectory |
| Learner | Process that reads experience, updates training state and publishes policy weights |
| Lease | Protection keeping a source slot from being reused until the reader's GPU access completes |
| Logical window | A sequence gathered across linked resident trajectory fragments |
| Minibatch planner | Orders samples within an acquired training batch; separate from replay sampling |
| Orchestrator | Controller coordinating one experiment's learners and rollout scripts |
| Policy version | Published control-policy identity; it does not make a live shared tensor immutable |
| Publication | A completed writer claim made available to readers; distinct from claiming or sampling |
| Replay sampler | Selects resident slots or window anchors for training |
| Retention | Determines when completed data is freed or recycled |
| Rollout | Environment interaction that produces observations, actions and training fields |
| Round | Configured node collection volume, normally `envs_per_rollout × rollout worker count` slots |
| Shard | Replay allocation owned by one local learner rank on its GPU |
| Slot | One environment's nominal horizon, plus any declared extra fields/context |
| Stage reuse | Adoption of a compatible retained simulator by a new rollout script |
| TensorSpec | DexRL declaration of a stored field's shape, dtype and time layout |
| Trailing window | A window using selectively collected future rows in the same physical slot |
| Whole-horizon read | An acquisition of full slots, used by PPO/DAgger and raw-horizon adapters |

For units, see [sizing replay](../guides/configuration.md#size-replay-in-slots).
For counter meanings, see [metrics](../data_plane_metrics.md).
