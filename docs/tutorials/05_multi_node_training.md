# Train with distributed learners

Run two DexScaleServers as one fixed learner cohort. Each node owns its replay storage
and learners; PyTorch DDP synchronizes learner gradients. Start with a two-server
example on one machine, then adapt the same layout to separate hosts.

This walkthrough uses fixed membership. See [elastic learners](../elastic_learners.md)
for opt-in changes to learner placement and their validation limits.

## Prerequisites

- A working [custom Dextrah run](04_dextrah_local_training.md), including the
  patched runtime, task registration and assets.
- Two GPUs with room for a simulator, learner and replay on each GPU. This
  example collects 4,096 environments per GPU; it is larger than the Ant startup
  check.
- Compatible package builds and task assets in both server environments.
- An unused rendezvous port. For separate hosts, direct learner connectivity
  and resolvable bootstrap hostnames are required in addition to HTTP access.

Two servers on one physical host exercise distributed process coordination;
they do not validate multi-host networking or RDMA performance. Adding learner
ranks does not guarantee a proportional speedup or the same learned policy.

```{figure} /assets/diagrams/node-runtime.svg
:alt: Persistent simulation workers write into node-owned GPU replay storage; learners read local data and synchronize gradients across nodes.
:figclass: dex-diagram

Experience remains in each node's replay storage. Learners synchronize gradients;
the CLI controls the participating servers over HTTP.
```

## 1. Start two server pools

In **terminal 1**, start a worker on GPU 0:

```bash
python -m dex_scale serve --gpus 0:1 --http_port 9000
```

In **terminal 2**, start a worker on GPU 1:

```bash
python -m dex_scale serve --gpus 1:1 --http_port 9001
```

In **terminal 3**:

```bash
dex_scale wait_ready --servers localhost:9000 localhost:9001 --timeout 900
dex_scale status --servers localhost:9000 localhost:9001
```

**Check:** each server reports its one healthy idle worker. Learners are separate
subprocesses and will be placed on the corresponding GPUs at launch.

## 2. Declare one layout per server

Save this complete config as `experiments/configs/dextrah_tutorial_ddp.py`:

```python
from dex_scale.cluster.config import ExperimentConfig, NodeConfig
from dex_scale.integrations.dex import (
    fabrics_tree_roots, recipe_asset_roots, recipe_task_args,
)

TEACHER = "configs/train/lift/kuka_allegro_lift_teacher.yaml"

config = ExperimentConfig(
    name="dextrah_tutorial_ddp",
    tasks=["Dextrah-KukaAllegro-Pose-Lift-Program"],
    learner="dex_rl", rollout="dex_rl",
    seed=42,
    master_port=8910,
    rollout_setup_scripts=[
        "scripts/workflows/register_dex_tasks.py",
    ],
    per_node=[
        NodeConfig(
            rollout_gpus=[f"cuda:{gpu}"],
            learner_gpus=[f"cuda:{gpu}"],
            envs_per_rollout=4096,
            replay_buffer={"capacity_slots": 8192, "learner_read": "zero_copy"},
            learner_batch_slots=4096,
            rollout_policy_sync_strategy="copy",
            learner_inference_policy="frozen",
            frozen_policy_publish="blocking",
        )
        for gpu in (0, 1)
    ],
    asset_trees={
        **recipe_asset_roots(TEACHER),
        **fabrics_tree_roots("kuka_allegro", "fabrics_objects"),
    },
    task_args=recipe_task_args(TEACHER, {"algo_cfg.num_updates": 20}),
    wandb=None,
)
```

The first layout is assigned to the first `--servers` address. This local
example therefore maps GPU 0 to port 9000 and GPU 1 to port 9001. The config
assumes the task dependencies are already installed; it does not change source
branches through `deps`. Each server must be able to fetch the declared asset trees
(or have them cached); follow [custom-task setup](04_dextrah_local_training.md)
for the required credentials and asset support.

| Quantity | This example |
| --- | --- |
| Nodes / learner ranks | Two server nodes, one learner rank each |
| Active environments | 4,096 per node; 8,192 total |
| Physical replay capacity | 8,192 slots per node |
| Learner batch | 4,096 slots per rank; transition count uses the recipe's horizon |
| Algorithm, horizon and minibatches | Inherited from the lift teacher recipe |
| Training budget | 20 PPO updates |

For comparison, the shipped
[`dex_ddp.py`](../../experiments/configs/dex_ddp.py) currently
contains **eight** node layouts with four learner GPUs each. Its experiment name
is not its node-count contract. Automatic server selection uses the config's
`world_size`, but an explicit `--servers` list controls the launched node count:
fewer addresses use the first layouts; more addresses than layouts fail. Review
both the authored list and the chosen addresses, rather than treating a shorter
list of servers as an unchanged reproduction of the eight-node recipe.

## 3. Launch the complete cohort

```bash
dex_scale launch experiments/configs/dextrah_tutorial_ddp.py \
    --servers localhost:9000 localhost:9001 --skip_setup --wait
```

The launcher assigns node ranks in server order, discovers node zero's reachable
address, and submits the orchestrators with a shared run name and rendezvous
endpoint. Each node starts its configured local learner ranks through torchrun's
`c10d` rendezvous. Rollout registration still runs with `--skip_setup`.

**Check:** both nodes construct the task and join the learner cohort, then
advance through updates. Submission alone does not prove rendezvous succeeded.
`--wait` reports every submitted orchestrator's exit code. It does not read the
DexRL completion marker; verify that artifact to establish budget completion.

## 4. Verify both sides

While the run is active, inspect from another terminal:

```bash
dex_scale status --servers localhost:9000 localhost:9001
dex_scale logs dextrah_tutorial_ddp --servers localhost:9000 --tail 100
dex_scale logs dextrah_tutorial_ddp --servers localhost:9001 --tail 100
dex_scale learner status dextrah_tutorial_ddp \
    --servers localhost:9000 localhost:9001 --json
```

Confirm one shared run name, both node ranks, and progress on both nodes. A rank
waiting for peers is not a completed startup. Compare any throughput measurement
with a baseline that records environment count, batch size and training budget.

Rank zero owns checkpoint files and the completion marker. After the bounded
run finishes, inspect its `logs/experiments/<run_name>/nn/` on the rank-zero
server and [evaluate that checkpoint](03_playing_policies.md). Do not expect a
separate checkpoint writer on every rank.

Every orchestrator also writes its own `dex_scale_launch_config.yaml`. With
separate host filesystems, keep a copy from each node, labeled by node rank, to
preserve heterogeneous GPU or preset selections. In this same-host example,
both orchestrators use the same run-directory path, so that filename can be
overwritten by the other node; retain the authored experiment and server order
as well. A single launch YAML is not a complete multi-node manifest.

## 5. Stop the experiment as a cohort

For an early stop, copy the exact timestamped run name from launch or status and
address both servers. The command also matches that run's numeric `_rankN`
scripts; it does not match a bare experiment-name prefix.

```bash
RUN_NAME='dextrah_tutorial_ddp_ACTUAL_TIMESTAMP'
dex_scale stop "$RUN_NAME" --servers localhost:9000 localhost:9001
```

For learner replacement while leaving rollout scripts loaded, use the
[learner lifecycle guide](../guides/learner-lifecycle.md). Those commands require
an exact experiment or run name and the complete server cohort; they do not
resize DDP or implement dynamic membership. Multi-host GPU/NCCL restart remains
outside the completed validation scope.

## Move the example to separate hosts

On two separate machines, each host can use GPU 0 and HTTP port 9000. Change the
layout loop to `for gpu in (0, 0)` and use their reachable server addresses:

```bash
dex_scale launch experiments/configs/dextrah_tutorial_ddp.py \
    --servers node-a:9000 node-b:9000 --skip_setup --wait
```

Replace the hostnames with your servers. Confirm the same task assets, code
builds and effective environment settings are available on both. Set
`GLOO_SOCKET_IFNAME` to a reachable **exact interface name** in each server
parent's environment before starting it; NCCL's prefix/exclusion syntax is not
valid for this Gloo setting.

Keep one learner process on each physical GPU. Two local server ports do not
create separate GPU namespaces: reusing `cuda:0` for both learners on the same
host is rejected. Remote hosts can each use their own `cuda:0`; the local
two-server walkthrough deliberately assigns distinct GPU indices.

| Connection | Purpose |
| --- | --- |
| DexScaleServer HTTP ports | CLI control, discovery and status |
| `master_port` | Learner rendezvous/bootstrap; 8910 in this example |
| NCCL/Gloo transport | Direct communication between learners using the configured interfaces |

Opening only the rendezvous port is not a complete transport configuration.
HTTP tunnels do not carry learner collectives. For OSMO, use the
[grouped server workflow](06_starting_dex_servers_on_osmo.md#submit-multiple-peer-servers)
and [remote training guide](07_training_on_osmo.md#multi-node-learners).

## Troubleshooting

| Symptom | Check |
| --- | --- |
| Waiting for rendezvous | Every configured node started, node zero's address is reachable, and bootstrap hostnames resolve |
| Port already in use | Choose an unused endpoint with `--set master_port=8911` on the launch |
| One learner exits and peers wait | Inspect that node's original error; all ranks must use compatible task and replay geometry |
| Shared-buffer startup fails | Review [per-rank capacity and intake](../replay_buffer.md#configuration) |
| Remote collectives fail | Check direct NCCL/Gloo connectivity and workflow device capabilities, not only HTTP forwards |

## Next steps

Keep task compatibility separate from distribution: [multi-task training](08_multi_task_training.md)
combines experience sources, while this tutorial changes learner placement. Use
[OSMO training](07_training_on_osmo.md) to operate the same workflow remotely.
