"""Camera-renderer preset names as a Kit worker needs to read them.

Isaac Lab selects a task's camera renderer through its own preset selector
(``renderer=NAME``); the task cfg declares the names and Isaac Lab validates them
at env creation. This host forwards the name and needs two facts about it to
start its worker: whether the renderer needs Kit's camera extensions, and whether
it can run inside a Kit process at all.
"""

from __future__ import annotations

import argparse

# Renders the Newton model; Kit's RTX camera extensions stay off.
KITLESS_RENDERERS = frozenset({"newton_renderer"})
# A kit-less OVRTX process; every dex_scale worker is a Kit process.
KIT_INCOMPATIBLE_RENDERERS = frozenset({"ovrtx"})


def renderer_needs_kit(name: str) -> bool:
    """Whether a Kit worker must start camera support for this renderer preset.

    Any name not known to be kit-less (``rtx``, ``isaacsim_rtx``, a task-declared one)
    enables Kit cameras; Isaac Lab judges the name itself at env creation.

    Raises:
        ValueError: the renderer cannot run in a Kit process, or the name is blank.
    """
    if not name or not name.strip():
        raise ValueError("camera renderer name is empty")
    if name in KIT_INCOMPATIBLE_RENDERERS:
        raise ValueError(
            f"camera renderer {name!r} needs a kit-less process; every dex_scale worker is a Kit process")
    return name not in KITLESS_RENDERERS


class _CameraAction(argparse.Action):
    """``--enable_cameras [RENDERER]``: bare enables Kit cameras and keeps the task's
    renderer; a name selects that renderer and enables Kit cameras only if it needs them."""

    def __call__(self, parser, namespace, values, option_string=None):
        if values is None:
            namespace.enable_cameras = True
            return
        try:
            needs_kit = renderer_needs_kit(values)
        except ValueError as exc:
            parser.error(f"{option_string}: {exc}")
        namespace.camera_renderer = values
        namespace.enable_cameras = needs_kit


def add_camera_arg(parser: argparse.ArgumentParser) -> None:
    """Add ``--enable_cameras [RENDERER]``; must run after ``add_app_launcher_args``.

    Isaac Lab 3 no longer offers the flag, but ``add_app_launcher_args`` still rejects a
    parser that already defines the name, so it is registered afterwards. ``AppLauncher``
    reads the boolean ``enable_cameras``; the rollouts read ``camera_renderer``.
    """
    parser.set_defaults(camera_renderer=None)
    parser.add_argument(
        "--enable_cameras", nargs="?", action=_CameraAction, default=False, metavar="RENDERER",
        help=("Enable Kit camera support; an optional Isaac Lab renderer preset name "
              "(rtx, isaacsim_rtx, newton_renderer, or one the task declares) selects the "
              "task's camera renderer. Newton cameras do not enable Kit RTX; ovrtx cannot "
              "run in a Kit worker. Isaac Lab validates the name at env creation."))
