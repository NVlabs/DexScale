# Replacing objects between retained PhysX environments

The native lifecycle patch supports an explicit USD edit callback between detached
environments. This is a programmatic boundary for headless PhysX rigid-object
replacement. Ordinary `rollout_stage="reuse"` still requires a compatible build:
changing an experiment's assets does **not** automatically invoke this callback or
bypass dex-scale's compatibility check.

```python
from dex_scale.utils.sim_lifecycle import adopt_live_sim_context

old_env.unwrapped.detach()
del old_env  # also release task graphs, policies and other environment references

with adopt_live_sim_context(scene_edit=replace_usd_objects):
    env = build_environment(new_cfg)
env.reset()
```

`replace_usd_objects` takes no arguments and authors the desired USD objects in the
retained stage. It must leave the stage matching `new_cfg`, including every clone.
When deleting and recreating the same paths, call
`omni.physx.get_physx_simulation_interface().flush_changes()` after removal and
before spawning the replacements.
It must not construct asset/environment wrappers, change physics settings, stop the
timeline, or replace the stage. The native equivalent is
`sim.reuse_stage(scene_edit=replace_usd_objects)`.

The full environment constructor still runs. It creates fresh wrappers, task graphs
and observation buffers around the edited stage. Normal spawners/cloners remain
suppressed inside the construction scope. The callback executes before that scope,
so its USD spawners remain active. Dextrah's clone helper must preserve the retained
native clone plan during reconstruction; the companion change does that through
Isaac Lab's public API and remains compatible with unpatched standalone construction.

## Why two physics steps?

The backend restores pristine properties of the outgoing bodies, then takes one
positive physics step before deleting them. The raw PhysX probe reproduced NaNs
when even unchanged COM values were written and their bodies removed before this
step. The precise internal PhysX defect is not established.

After the USD edits, the backend refreshes its registered tensor-view owner and
clears derived view caches. A second positive step initializes replacement bodies'
GPU transforms before any new wrapper reads them. Otherwise newly created bodies
can expose a zero quaternion even when the CPU pose is valid. Zero-duration steps
and the deprecated tensor-view `flush()` did not fix the probe.

These steps advance physics by `2 * dt` and can move existing bodies. They are not
rollout transitions and do not run an environment's reward/observation pipeline.
Use this boundary between jobs or episodes, followed by an environment reset. It
is not seamless mid-episode replacement and does not stop/restart the simulation.
Unchanged reuse takes neither step; there is no new per-collection-step work.

## Limits and failure behavior

- Headless PhysX only. Active rendering/visualizers are refused before the edit;
  Newton refuses the backend operation. Camera/renderer refresh is not implemented.
- Tested with replacing rigid objects under existing environment paths. Changing
  environment count, physics settings, articulation topology, sensors or clone
  routing is outside this contract; use a fresh simulation for those changes.
- The caller owns the edit and its configuration correspondence. This API does not
  infer replacement operations from arbitrary environment configuration changes.
- An edit or construction failure taints the context. Subsequent reuse refuses;
  create a fresh simulation instead of continuing with partially changed physics.
- Only the simulation process invokes the boundary after all environment wrappers
  detach. This does not provide concurrent learner/collector migration or IPC fencing.

## Validation (2026-10-02)

Isaac Lab base `1e520e9d5cb44f54b70190f704f9d3dd634fa60f` with the bundled
patch; Dextrah base `f985d8eec` plus its clone-reuse changes. Tests used isolated
checkouts, leaving the installed workspace unchanged.

A GPU smoke ran two Kuka–Allegro PhysX environments through six constructions,
cycling real object USDs `104738`, `110699`, `116867` twice. It checked unchanged
simulation/stage identity, the selected USD reference, finite states and unit
quaternions **before reset**, and finite observations/rewards over 60 steps per
cycle. Every old environment weak reference cleared. Post-detach PyTorch allocated
memory was 17,052,160 bytes for every cycle in the initial native-API run. This does
not measure all PhysX/native allocations or establish long-duration memory stability.

The smoke covered environment steps, not learner updates or distributed training.
CPU regression tests execute the shipped patch's lifecycle methods with controlled
backend doubles; Dextrah tests cover retained-plan dispatch and refusal without a
retained plan.
