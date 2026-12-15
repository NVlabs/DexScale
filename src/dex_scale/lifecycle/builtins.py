"""Built-in lifecycle hooks shipped with dex_scale.

Generic hooks that don't depend on any task/algorithm specifics.
Anything package-specific (e.g. dex's deployment partition)
lives in that package's own integration module, not here.
"""
from __future__ import annotations

import os
from typing import Optional

from dex_scale.lifecycle.hook import Hook, HookContext


class UploadArtifactsDir(Hook):
    """Upload every file under ``<run_dir>/<subdir>`` via the learner's logger.

    The standard convention for shipping extra artifacts with a run:
    any process (rollout or learner) writes files into the run's
    ``artifacts/`` directory; this hook uploads them on the learner
    side, once, after its first update. Learner setup complete is too
    early: the loggers do not exist yet, and collectors write their
    artifacts only after the learner is ready. The upload covers the
    collectors that supplied the first batch; a file written later (by a
    collector still in setup, or one added or restarted afterwards) is
    not uploaded. Collectors that all write the same file, as
    ``DeploymentArtifacts`` does, are covered by the first of them.

    The wandb logger's ``save_file`` is the upload mechanism; loggers
    that don't support file upload silently no-op (see
    :class:`dex_rl.utils.logger.CompositeLogger`).

    Args:
        subdir: Directory under ``ctx.run_dir`` to scan. Defaults to
            ``"artifacts"``.
        recursive: If True, walks the subdir recursively. Default
            False — only top-level files are uploaded.
    """

    def __init__(self, subdir: str = "artifacts", recursive: bool = False):
        self.subdir = subdir
        self.recursive = recursive

    def on_learner_first_update(self, ctx: HookContext) -> None:
        root = os.path.join(ctx.run_dir, self.subdir)
        if not os.path.isdir(root):
            return
        logger = self._resolve_logger(ctx)
        if logger is None:
            print(f"[UploadArtifactsDir] No logger with save_file on "
                  f"{type(ctx.source).__name__}; skipping {root}")
            return

        for path in sorted(self._iter_files(root)):
            try:
                logger.save_file(path)
            except Exception as e:
                print(f"[UploadArtifactsDir] Failed to upload {path}: {e}")

    def _iter_files(self, root: str):
        if self.recursive:
            for dirpath, _, fnames in os.walk(root):
                for fn in sorted(fnames):
                    yield os.path.join(dirpath, fn)
        else:
            for fn in sorted(os.listdir(root)):
                p = os.path.join(root, fn)
                if os.path.isfile(p):
                    yield p

    @staticmethod
    def _resolve_logger(ctx: HookContext) -> Optional[object]:
        """Find the logger on the hook source — :class:`DexRLLearner` keeps
        a :class:`CompositeLogger` at ``self._composite`` (created in
        ``_setup_loggers``).  Future learners may use a different
        attribute; check the common alternatives.
        """
        for attr in ("logger", "_composite"):
            obj = getattr(ctx.source, attr, None)
            if obj is not None and hasattr(obj, "save_file"):
                return obj
        return None
