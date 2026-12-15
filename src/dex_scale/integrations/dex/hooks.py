"""Lifecycle hooks for dex workflows under dex_scale.

Each class implements one :class:`dex_scale.lifecycle.Hook` lifecycle
extension. To use, add an entry to your experiment config's ``hooks``
list, referencing the class directly::

    from dex_scale.lifecycle import HookSpec
    from dex_scale.integrations.dex import DeploymentArtifacts
    from dex_scale.lifecycle.builtins import UploadArtifactsDir

    hooks = [
        HookSpec(DeploymentArtifacts, args={"include_workflow_yaml": True}),
        HookSpec(UploadArtifactsDir),  # picks the plan up + uploads
    ]

Imports of ``dextrah.*`` happen inside handler bodies — the module is
importable on dex_scale-only machines where dextrah isn't installed.
"""
from __future__ import annotations

import os
import shutil
from typing import Optional

from dex_scale.lifecycle import Hook, HookContext


class DeploymentArtifacts(Hook):
    """Export dextrah's deployment plan into ``<run_dir>/artifacts/``.

    Exports the plan of the program the rollout's ``DexProgramEnv`` built
    (``env.unwrapped.program``) as ``deployment_plan.json`` next to other run
    artifacts so the :class:`dex_scale.lifecycle.builtins.UploadArtifactsDir`
    hook can upload it on the learner side. A task marked ``NO_DEPLOY`` writes
    no plan. Optionally also copies the osmo-side workflow YAML so the run is
    reproducible from wandb.

    Pair with :class:`UploadArtifactsDir` on the learner. The rollout
    produces; the learner ships.

    Args:
        include_workflow_yaml: When True, copies ``workflow_yaml_path``
            into ``<run_dir>/artifacts/workflow.yaml`` for upload.
        workflow_yaml_path: Source path for the workflow YAML.
            Required when ``include_workflow_yaml`` is True.
        artifacts_subdir: Where to drop files under ``ctx.run_dir``.
            Must match the ``subdir`` of the
            :class:`UploadArtifactsDir` instance paired with this one.
    """

    def __init__(
        self,
        include_workflow_yaml: bool = False,
        workflow_yaml_path: Optional[str] = None,
        artifacts_subdir: str = "artifacts",
    ):
        self.include_workflow_yaml = include_workflow_yaml
        self.workflow_yaml_path = workflow_yaml_path
        self.artifacts_subdir = artifacts_subdir

    def on_rollout_setup_complete(self, ctx: HookContext) -> None:
        # Deferred import — dextrah only needed when this hook fires.
        from dextrah.training.dex_rl_artifacts import export_program_deployment_plan

        out_dir = os.path.join(ctx.run_dir, self.artifacts_subdir)
        os.makedirs(out_dir, exist_ok=True)
        export_program_deployment_plan(
            ctx.source.env.unwrapped.program, ctx.source.task, out_dir)

        if self.include_workflow_yaml and self.workflow_yaml_path:
            if os.path.isfile(self.workflow_yaml_path):
                dst = os.path.join(out_dir, "workflow.yaml")
                shutil.copy2(self.workflow_yaml_path, dst)
                print(f"[DeploymentArtifacts] Copied workflow YAML → {dst}")
            else:
                print(f"[DeploymentArtifacts] workflow_yaml_path="
                      f"{self.workflow_yaml_path!r} not found; skipping.")
