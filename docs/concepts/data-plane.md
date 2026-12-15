# Explore the data plane

Change collection, replay and learner settings to see how data moves through a
node. The explorer uses the runtime's configuration vocabulary and models
whole-horizon reads and replay windows, including logical fragment continuity.

```{raw} html
<p><a href="../../explorer/index.html">Open the explorer in a full window →</a></p>
<iframe class="data-plane" src="../../explorer/index.html" title="Interactive dex-scale replay and collection schematic" loading="lazy"></iframe>
```

## Things to try

1. Select a whole-horizon example and switch between `zero_copy` and `copy_out`.
   Observe when a source lease ends relative to the learner update.
2. Select a window example and compare `default`, `logical` and `trailing`.
   Watch the difference between nominal collection and eligible window starts.
3. Drop and restart a writer. Inspect the new incarnation and why its new
   trajectory cannot continue the old writer's fragments.
4. Change writer width to one, two or four allocation blocks. A claim remains
   contiguous even when a learner's copy-out sources are noncontiguous.

This is a block-level schematic with illustrative timings. It does not run
training, predict GPU FPS or export a runnable config. It does not simulate
minibatch planning, normalizer values, DDP or policy transport. Read the
[model scope and controls](../../tools/dex_scale_data_viz/README.md) before using
it to reason about runtime behavior.
