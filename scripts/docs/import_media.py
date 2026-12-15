#!/usr/bin/env python3
"""Copy selected, unmodified project footage into the standalone documentation."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
# Release 1.0.0 ships recordings of the robots it supports and the README's overview film and
# live-edit clip.
NAMES = (
    "film",
    "dashboard",
    "rizon-physx-v4",
    "rizon-newton",
)
PUBLISHED_NAMES = NAMES + ("live-edit",)
DESTINATION = ROOT / "docs/assets/media"


def sha256(path: Path) -> str:
    """Hash large videos without loading them into memory."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def source_file(source: Path, relative: str) -> Path:
    """Require a materialized file inside the supplied website directory."""
    path = source / relative
    if not path.resolve().is_relative_to(source.resolve()) or not path.is_file():
        raise ValueError(f"Missing or out-of-tree website asset: {relative}")
    with path.open("rb") as stream:
        if stream.read(100).startswith(b"version https://git-lfs.github.com/spec/v1"):
            raise ValueError(f"Git LFS pointer instead of media: {path}; run git lfs pull in the source checkout")
    return path


def published_labels(source: Path) -> dict[str, list[str]]:
    """Read the published site's static media labels without executing JavaScript."""
    script = source_file(source, "app.js").read_text()
    match = re.search(r"const media = (\{.*?\n\});", script, re.S)
    if match is None:
        raise ValueError("Published app.js has no static media catalog; review its format before importing")
    catalog = re.sub(r"(?m)^(\s*)([A-Za-z_]\w*):", r'\1"\2":', match[1])
    catalog = re.sub(r",\s*(?=[\]}])", "", catalog)
    labels = json.loads(catalog)
    for name in PUBLISHED_NAMES:
        if name == "hero":
            continue
        value = labels[name]
        if not isinstance(value, list) or len(value) != 2 or not all(isinstance(item, str) for item in value):
            raise ValueError(f"Invalid published media label: {name}")
    return labels


def git_provenance(source: Path, paths: list[str]) -> dict:
    """Record a Git baseline separately from the actual imported content hashes."""
    result = subprocess.run(
        ["git", "-C", str(source), "rev-parse", "--show-toplevel"],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode:
        return {"commit": None, "source_directory": None, "dirty": None}
    repository = Path(result.stdout.strip())
    commit = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
    status = subprocess.check_output(
        ["git", "-C", str(source), "status", "--porcelain", "--ignored", "--untracked-files=all", "--", *paths],
        text=True,
    )
    return {
        "commit": commit,
        "source_directory": source.resolve().relative_to(repository.resolve()).as_posix(),
        "dirty": bool(status.strip()),
    }


def media_manifest(source: Path) -> dict:
    """Describe either the published site or the original paper-site export."""
    source = source.resolve()
    source_file(source, "index.html")
    legacy_manifest = source / "media_sources.json"
    metadata = ["index.html"]
    records = []
    if legacy_manifest.is_file():
        source_format = "paper-site"
        metadata.append("media_sources.json")
        catalog = json.loads(legacy_manifest.read_text())
        by_name = {item["name"]: item for item in catalog["assets"]}
        selections = [(name, by_name[name]["notes"], by_name[name]) for name in NAMES]
    else:
        source_format = "published-site"
        metadata.append("app.js")
        labels = published_labels(source)
        selections = []
        for name in PUBLISHED_NAMES:
            if name == "hero":
                note = "Website hero montage; source playback timing and embedded labels preserved."
            else:
                note = ". ".join(part for part in labels[name] if part)
            selections.append((name, note, {"video": f"{name}.mp4", "poster": f"{name}.webp"}))
    for name, note, selection in selections:
        for field in ("video", "poster"):
            filename = selection[field]
            if Path(filename).name != filename:
                raise ValueError(f"Expected a media basename, received {filename!r}")
            records.append({"file": filename, "source": f"media/{filename}", "clip": name, "notes": note})
    if (source / "media/film.vtt").is_file():
        records.append(
            {"file": "film.vtt", "source": "media/film.vtt", "notes": "Source overview captions; timing unchanged."}
        )
    # Published films require the supplied music attribution. Older paper-site
    # exports can predate that soundtrack; retain a credit whenever one exists.
    if source_format == "published-site" or (source / "media/MUSIC_CREDIT.txt").is_file():
        records.append(
            {
                "file": "MUSIC_CREDIT.txt",
                "source": "media/MUSIC_CREDIT.txt",
                "notes": "Display the supplied attribution beside the overview player.",
            }
        )
    for record in records:
        path = source_file(source, record["source"])
        record.update(sha256=sha256(path), bytes=path.stat().st_size)
    metadata_hashes = {relative: sha256(source_file(source, relative)) for relative in metadata}
    all_hashes = metadata_hashes | {record["source"]: record["sha256"] for record in records}
    content_hash = hashlib.sha256(json.dumps(all_hashes, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return {
        "schema_version": 2,
        "description": "Selected project website media, copied byte-for-byte without editing or retiming.",
        "source": {
            "format": source_format,
            "attribution": "Media authored by NVIDIA for the DexScale paper",
            "git": git_provenance(source, list(all_hashes)),
            "metadata_files": metadata_hashes,
            "content_sha256": content_hash,
        },
        "assets": records,
    }


def verify_media(destination: Path = DESTINATION) -> dict:
    """Verify copied content offline, without requiring the website checkout."""
    manifest = json.loads((destination / "provenance.json").read_text())
    if manifest["schema_version"] != 2:
        raise ValueError("Unsupported media provenance version; refresh the media import")
    for record in manifest["assets"]:
        path = source_file(destination, record["file"])
        if path.stat().st_size != record["bytes"] or sha256(path) != record["sha256"]:
            raise ValueError(f"Imported media differs from provenance: {record['file']}")
    return manifest


def import_media(source: Path, *, check: bool = False, destination: Path = DESTINATION) -> dict:
    """Refresh the selected assets or check them against the current source."""
    manifest = media_manifest(source)
    if check:
        if verify_media(destination) != manifest:
            raise ValueError("Imported media or source provenance is stale; rerun import_media.py without --check")
        return manifest
    destination.mkdir(parents=True, exist_ok=True)
    for record in manifest["assets"]:
        target = destination / record["file"]
        if not target.is_file() or sha256(target) != record["sha256"]:
            shutil.copyfile(source / record["source"], target)
    (destination / "provenance.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    return verify_media(destination)


def main() -> None:
    """Import media and record hashes without depending on the source at build time."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "source", type=Path, help="Published dexscale-paper/public directory, or original paper-site export"
    )
    parser.add_argument(
        "--check", action="store_true", help="Check source provenance and copied hashes without writing files"
    )
    args = parser.parse_args()
    manifest = import_media(args.source, check=args.check)
    verb = "Checked" if args.check else "Imported"
    print(f"{verb} {len(manifest['assets'])} media files in {DESTINATION.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
