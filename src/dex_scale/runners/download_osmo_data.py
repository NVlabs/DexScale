"""Download an explicitly located dataset on a DexScaleServer using OSMO 6.4."""

import argparse
import fcntl
import json
import subprocess
from pathlib import Path

from dex_scale.utils.storage_paths import (
    require_dataset_link,
    require_dataset_target,
    require_single_dir_name,
    require_storage_uri,
)

#: The only CLI release whose ``osmo data download URI DEST --resume`` this runner drives: 6.3 and
#: earlier resolve service-side dataset names instead, and a later release is unverified. OSMO
#: emits the version fields as strings.
SUPPORTED_OSMO_CLI = ("6", "4")
VERSION_TIMEOUT_S = 30


def _check_osmo_version() -> None:
    """Bound the CLI/service lookup and report failures before touching the destination."""
    command = ["osmo", "version", "--format-type", "json"]
    hint = "Run 'osmo version --format-type json' on this server and check its CLI installation and service access."
    try:
        result = subprocess.run(command, check=True, capture_output=True, text=True, timeout=VERSION_TIMEOUT_S)
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"OSMO CLI version lookup timed out after {VERSION_TIMEOUT_S}s. {hint}") from exc
    except (OSError, subprocess.CalledProcessError) as exc:
        raise RuntimeError(f"OSMO CLI version lookup failed: {exc}. {hint}") from exc
    try:
        version = json.loads(result.stdout)["client"]
        release = (version["major"], version["minor"])
    except (ValueError, KeyError, TypeError) as exc:
        raise RuntimeError(f"OSMO CLI version response has no valid client release. {hint}") from exc
    if release != SUPPORTED_OSMO_CLI:
        raise RuntimeError(f"Expected OSMO CLI {'.'.join(SUPPORTED_OSMO_CLI)}.x; got {version}. {hint}")


def download_dataset(name: str, uri: str, target: Path, *, links: list[tuple[Path, Path]]) -> None:
    """Resume or checksum an existing transfer from one recorded source on every invocation.

    The source is recorded before the first transfer, so a retry under another URI cannot resume
    into a directory partly filled from a different source. Runners started by separate commands for
    one destination hold its lock throughout the transfer. OSMO 6.4 can exit zero despite failed files;
    its transfer report remains authoritative, and no local marker can skip a retry.

    Args:
        name: Local directory name beneath target.
        uri: Storage URI passed directly to OSMO.
        target: Parent directory for the download.
        links: ``(downloaded path, consumer symlink)`` pairs to publish after the download.

    Raises:
        ValueError: The local name, URI, target or link paths are invalid.
        RuntimeError: The CLI cannot be verified or is unsupported, or the directory holds data
            from another or an unknown source.
        FileNotFoundError: A symlink's downloaded path does not exist.
        subprocess.CalledProcessError: The download or symlink command exits nonzero.
    """
    require_single_dir_name(name, "Dataset name")
    require_storage_uri(uri)
    require_dataset_target(str(target))
    destination = target / name
    for link_target, link in links:
        require_dataset_link(str(destination), str(link_target), str(link))
    _check_osmo_version()

    source = destination / ".dex_scale_download_source"
    lock_path = destination / ".dex_scale_download_lock"
    destination.mkdir(parents=True, exist_ok=True)
    with lock_path.open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if source.exists():
            # Compared exactly: a URI may legitimately end in whitespace, so stripping would let another
            # spelling resume into this data.
            recorded = source.read_text().removesuffix("\n")
            if recorded != uri:
                raise RuntimeError(f"{destination} holds data from {recorded!r}; choose a new name or remove it")
        elif any(path != lock_path for path in destination.iterdir()):
            raise RuntimeError(f"{destination} holds data from an unrecorded source; choose a new name or remove it")
        else:
            source.write_text(uri + "\n")

        subprocess.run(["osmo", "data", "download", uri, str(destination), "--resume"], check=True)

    for link_target, link in links:
        if not link_target.exists():
            raise FileNotFoundError(f"{link_target} is not in the download of {uri}")
        link.parent.mkdir(parents=True, exist_ok=True)
        # -n prevents descending into an existing symlink to a directory.
        subprocess.run(["ln", "-sfn", str(link_target), str(link)], check=True)
    print("OSMO download command finished; review its transfer report above for failed files.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("--uri", required=True)
    parser.add_argument("--target", type=Path, required=True)
    parser.add_argument(
        "--link",
        nargs=2,
        type=Path,
        action="append",
        default=[],
        metavar=("DOWNLOADED_PATH", "SYMLINK"),
        help="Publish SYMLINK pointing at DOWNLOADED_PATH after the download (repeatable).",
    )
    parser.add_argument("--dex_server_port", type=int, help="added by the DexScaleServer; unused")
    args = parser.parse_args()
    download_dataset(args.name, args.uri, args.target, links=[(downloaded, link) for downloaded, link in args.link])


if __name__ == "__main__":
    main()
