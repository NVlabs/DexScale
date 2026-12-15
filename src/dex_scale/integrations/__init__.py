"""Bundled integrations for specific external packages.

Each subpackage here provides glue code for running a particular
external project's workflows through dex_scale — lifecycle hooks,
learner and rollout implementations, experiment-config helpers. Bundled here while the
integration surface is still evolving; mature integrations may
eventually migrate to their respective upstream packages.

Subpackages import their upstream package lazily inside handler
methods, so ``import dex_scale.integrations.dex`` doesn't
fail when dex isn't installed.
"""
