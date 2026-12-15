"""dex_scale ↔ dex integration glue.

``recipe_task_args`` turns a dex training recipe into an experiment's
``task_args``; ``recipe_asset_roots`` returns the asset trees it pins and
``fabrics_tree_roots`` the trees fabrics-sim pins (a robot's models, the fabric world's
primitives), together an experiment's ``asset_trees``. ``DeploymentArtifacts`` is an opt-in lifecycle hook; reference it from
:class:`ExperimentConfig.hooks` via :class:`dex_scale.lifecycle.HookSpec`.

Imports of ``dextrah`` itself are deferred to function and handler bodies so this
module can be imported safely even when dex isn't
installed (e.g. on a dex_scale-only machine).
"""

from dex_scale.integrations.dex.hooks import (
    DeploymentArtifacts,
)
from dex_scale.integrations.dex.recipes import fabrics_tree_roots, recipe_asset_roots, recipe_task_args

__all__ = ["DeploymentArtifacts", "fabrics_tree_roots", "recipe_asset_roots", "recipe_task_args"]
