"""Input rules for storage URIs and the local paths a download or transfer writes under.

Shared by the host-side CLI and config and by the server-side download runner, so it imports only
the standard library.
"""

import re
from pathlib import Path

# Control characters are refused: they cannot be part of a storage location, and a CR would be
# folded into the source record's newline when the record is read back.
_STORAGE_URI = re.compile(r"[a-z][a-z0-9+.-]*://[^\x00-\x1f\x7f]+")


def require_storage_uri(uri: str) -> None:
    """Refuse anything but a ``scheme://...`` storage URI before it reaches an OSMO command line.

    Raises:
        ValueError: ``uri`` has no scheme, so it could be a bare dataset name or an option, or it
            contains a control character.
    """
    if _STORAGE_URI.fullmatch(uri) is None:
        raise ValueError(f"Expected a storage URI such as s3://bucket/prefix/, got {uri!r}")


def require_single_dir_name(name: str, what: str) -> None:
    """Refuse anything but one directory name, so ``name`` cannot leave its parent directory.

    Args:
        name: The value to check.
        what: How the error names the value.

    Raises:
        ValueError: ``name`` is empty, ``.``, ``..``, contains a path separator, or
            starts with ``-`` and would be parsed as an OSMO runner option.
    """
    if name in {"", ".", ".."} or Path(name).name != name or name.startswith("-"):
        raise ValueError(f"{what} must be one directory name without a leading '-', got {name!r}")


def require_dataset_target(target: str) -> None:
    """Refuse a dataset target that is relative or names a parent directory.

    A relative target would resolve against the server process's working directory, and setup shares
    one download between declarations that spell one directory alike; a ``..`` component could alias
    another target's directory (or not, through a symlink), so it is refused instead of guessed.

    Raises:
        ValueError: ``target`` is relative or has a ``..`` component.
    """
    require_absolute_path(target, "dataset target")


def require_absolute_path(path: str, what: str) -> None:
    """Require an absolute server path whose spelling does not traverse a parent directory."""
    if not path.startswith("/") or ".." in path.split("/"):
        raise ValueError(f"{what} must be an absolute path without '..', got {path!r}")


def require_relative_path(path: str, what: str) -> None:
    """Require a nonempty subpath beneath a declared download or dependency directory."""
    if not path or path.startswith("/") or ".." in path.split("/"):
        raise ValueError(f"{what} must be a nonempty relative path without '..', got {path!r}")


def require_dataset_link(destination: str, downloaded: str, link: str) -> None:
    """Validate the absolute paths of a link to data inside one download directory."""
    require_absolute_path(downloaded, "downloaded path")
    require_absolute_path(link, "symlink_to")
    if not Path(downloaded).is_relative_to(destination):
        raise ValueError(f"downloaded path must be inside {destination!r}, got {downloaded!r}")
