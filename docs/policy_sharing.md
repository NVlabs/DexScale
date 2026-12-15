# Policy sharing: learner to rollout weight transport

`SharedPolicy` transports policy tensors through CUDA IPC and advertises
published versions through CPU shared memory. These `NodeConfig` settings choose
the rollout's weight source, transfer method and publication behavior. They do
not change the loss implementation, but they can change the collected data,
policy lag, throughput and learning results.

Policy transport is separate from replay storage. Learners expose networks
through the core algorithm API; host setup gives those networks to the policy
manager. Algorithms do not perform IPC or choose GPU placement themselves.

## Weight source: `learner_inference_policy`

- **`shared`** (default) exports the learner's live training storage. There is
  no additional published snapshot allocation. An aliased rollout can observe
  optimizer writes during inference; copying from this source can likewise
  overlap subsequent optimizer writes. A publication version does not freeze
  live tensors at that version.
- **`frozen`** allocates one separate snapshot of the published network state.
  The learner copies into it under a reader/writer protocol and completes its
  CUDA copies before exposing it. Rollouts hold a read guard until their copies
  into local inference tensors finish. This prevents a snapshot from being
  overwritten during a guarded copy. The implementation uses one snapshot,
  not double buffering, and forces `copy` transport.

Frozen snapshots give stable copied weights for rollout inference. They do not
make asynchronous collection, simulator execution or training deterministic.

Each local learner rank owns its snapshot's shared state and lock, named with
the same rank suffix as its policy metadata. Rollouts select the matching guard
after resolving their source rank from topology. Restart owners and rollout
clients together when upgrading from the former node-wide frozen-state names.

## Transfer method: `rollout_policy_sync_strategy`

- **`alias`** binds rollout tensors to the exported live storage on the same
  GPU. Routine version checks do not copy weights. Explicit cross-device alias
  requests are rejected. Network storage alignment checks may switch a client
  to copying if its modules can no longer preserve the aliases.
- **`copy`** retains local inference tensors and refreshes them from the shared
  source when the rollout observes a newer publication. The destination is
  synchronized before inference resumes. A frozen source is protected during
  that copy; a shared live source is not an immutable snapshot.
- **`auto`** (default) selects alias for colocated devices and copy otherwise.

`frozen` overrides this setting to `copy`, including on colocated devices.
Copy transport uses rollout-local weight memory in addition to the exported
source; frozen mode also needs the owner's snapshot allocation.

## Publication: `frozen_policy_publish`

This applies only to `learner_inference_policy="frozen"`:

- **`best_effort`** skips an attempted publication if snapshot readers are
  active. A skipped publication does not advance the advertised version. It
  avoids waiting for those readers to drain, but still acquires the metadata
  lock; a successful publication also performs and waits for the GPU copy.
- **`blocking`** waits for active snapshot readers to drain, then publishes.
  `publish()` runs in the learner loop, so this wait can increase iteration
  time and reduce training FPS. The wait is bounded by
  `NodeConfig.frozen_publish_drain_s` (default 5 s): the reader count is not robust
  to a rollout dying inside its guard, so a reader still present after the bound
  is treated as dead and the publish is skipped with a warning instead of
  stalling the learner forever. Skipped publishes of either mode are counted in
  `Perf/frozen_publish_skips`.
  `dex_scale launch` forwards `frozen_policy_publish` only since this series; configs that
  declared `blocking` before then ran `best_effort`. On the Ant lockstep benchmark the
  switch to a real `blocking` publish cost roughly a quarter of learner FPS (377k to 277k).

Neither setting guarantees that every rollout consumes every published version.
Clients poll for the latest version and can skip intermediate publications. A
blocking publisher waits, up to the drain bound, instead of skipping for
active readers; it is not an acknowledgement protocol from every rollout.
Missed publications or slower refresh can increase policy lag and may affect
learning.

## Configuration examples

| Intended behavior | `learner_inference_policy` | `rollout_policy_sync_strategy` | `frozen_policy_publish` |
| --- | --- | --- | --- |
| Live weights, alias when colocated | `shared` | `auto` | Ignored |
| Local inference tensors copied from live weights | `shared` | `copy` | Ignored |
| Guarded snapshots, skip publication while readers are active | `frozen` | Forced `copy` | `best_effort` |
| Guarded snapshots, wait for active readers before publication | `frozen` | Forced `copy` | `blocking` |

The default is `shared` / `auto` / `best_effort`; the last setting has no effect
until frozen mode is selected. Measure collection and learner throughput under
the intended topology. A transport choice alone does not establish sample
coverage, reward parity or a bound on replay staleness; those also depend on
the [replay rules and window mode](replay_buffer.md).
