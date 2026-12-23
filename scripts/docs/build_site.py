#!/usr/bin/env python3
"""Stage repository-owned guides and build or preview the Sphinx website."""

from __future__ import annotations

import argparse
import html
import json
import os
import posixpath
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path
from typing import TypedDict, cast
from urllib.parse import quote, unquote, urlsplit, urlunsplit

import tomllib

ROOT = Path(__file__).resolve().parents[2]
DOCS = ROOT / "docs"
STAGING = ROOT / ".docs-build"
SOURCE = STAGING / "source"
SITE_CONFIG = DOCS / "site.toml"
MOUNTS = {
    "patches/README.md": "dex-scale/reference/runtime-patch.md",
    "docker/README.md": "dex-scale/reference/container-image.md",
    "src/dex_scale/replay_buffers/README.md": "dex-scale/reference/replay-package.md",
    "tools/dex_scale_data_viz/README.md": "dex-scale/reference/visualizer.md",
    "tools/dex_scale_data_viz/index.html": "dex-scale/explorer/index.html",
    "tools/dex_scale_data_viz/sim.js": "dex-scale/explorer/sim.js",
    "experiments/configs/ant_quickstart.py": "dex-scale/downloads/ant_quickstart.py",
}
EXCLUDED = {
    "data_plane_design.md",
}
OVERVIEW_PAGES = {
    "index.md": "index.md",
    "scale-index.md": "dex-scale/index.md",
    "concepts/architecture.md": "overview/architecture.md",
    "getting-started/workflows.md": "overview/workflows.md",
    "getting-started/learning-path.md": "overview/learning-path.md",
    "getting-started/stack-installation.md": "overview/installation.md",
    "reference/cheat-sheets.md": "overview/cheat-sheets.md",
}
LINK = re.compile(r"(\]\()(<[^>]+>|[^\s)]+)(?=[\s)])")
INLINE_LINK = re.compile(r'(?<!!)\[([^\]\n]+)\]\((<[^>]+>|[^\s)]+)(?:\s+"([^"]*)")?\)')
REFERENCE_LINK = re.compile(r"(^\s*\[[^\]]+\]:\s*)(<[^>]+>|\S+)", re.M)
ROLE_LINK = re.compile(r"(\{(?:doc|download)\}`)([^`]+)(`)")
FENCE = re.compile(r"^\s*(`{3,}|~{3,}|:{3,})(.*)$")
DIRECTIVE = re.compile(r"^(\s*(?:`{3,}|~{3,}|:{3,})\{(figure|image|include|literalinclude)\}\s+)(\S+)")
CARD_LINK = re.compile(r"^(\s*:link:\s*)(\S+)")


class RepositoryConfig(TypedDict):
    """Source repository hosting facts."""

    url: str
    provider: str


class CompanionConfig(TypedDict):
    """Companion website configuration."""
    env: str


class SiteConfig(TypedDict):
    """Hosting facts shared by source links and navigation."""

    repository: RepositoryConfig
    sites: dict[str, CompanionConfig]


def site_config() -> SiteConfig:
    """Read the repository and companion website configuration."""
    with SITE_CONFIG.open("rb") as file:
        return cast(SiteConfig, tomllib.load(file))


def http_base(value: str, name: str) -> str:
    """Validate an absolute HTTP(S) URL without query or fragment, without a trailing slash."""
    parsed = urlsplit(value)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc or parsed.query or parsed.fragment:
        raise ValueError(f"{name} must be an absolute HTTP(S) URL without query or fragment")
    return value.rstrip("/")


def internal_repository_url() -> str:
    """The repository URL used by manual source links."""
    return http_base(site_config()["repository"]["url"], f"{SITE_CONFIG.name} repository.url")


def repository_url() -> str:
    """Resolve the repository that owns this build's source links."""
    return site_url("DOCS_REPOSITORY_URL")


def site_url(variable: str) -> str:
    """Read a required absolute site root from the build environment."""
    if variable not in os.environ:
        raise ValueError(f"Set {variable} to the published site's absolute HTTP(S) root before building")
    return http_base(os.environ[variable], variable)


def repository_provider() -> str:
    """Select the source-host route and Sphinx repository button."""
    value = os.environ.get("DOCS_REPOSITORY_PROVIDER", site_config()["repository"]["provider"])
    if value not in {"github", "gitlab"}:
        raise ValueError("DOCS_REPOSITORY_PROVIDER must be github or gitlab")
    return value


def source_url(path: str, ref: str) -> str:
    """Build a source-file URL for the configured repository and revision."""
    route = "blob" if repository_provider() == "github" else "-/blob"
    return f"{repository_url()}/{route}/{quote(ref, safe='')}/{quote(path)}"


def site_urls() -> dict[str, str]:
    """Resolve each companion website's base URL, ending in a slash.

    Raises:
        ValueError: A companion URL is missing or malformed.
    """
    result = {}
    for name, site in site_config()["sites"].items():
        variable = site["env"]
        result[name] = site_url(variable) + "/"
    return result


def relocate(url: str) -> str | None:
    """Map a repository link to this build's repository; None if not one."""
    parsed = urlsplit(url)
    root = urlunsplit((parsed.scheme, parsed.netloc, parsed.path.rstrip("/"), "", ""))
    if root == internal_repository_url():
        target = repository_url() + ("/" if parsed.path.endswith("/") else "")
        return urlunsplit(("", "", target, parsed.query, parsed.fragment))
    return None


def dex_rl_docs_url(document: str = "") -> str:
    """Link to the independently published DexRL manual, including custom mounts."""
    base = site_url("DEX_RL_DOCS_URL")
    target = urlsplit(document)
    path = target.path.removesuffix(".md").strip("/")
    if path == "index":
        path = ""
    elif path.endswith("/index"):
        path = path.removesuffix("index")
    location = urlsplit(base.rstrip("/") + "/" + (path.rstrip("/") + "/" if path else ""))
    return urlunsplit((location.scheme, location.netloc, location.path, target.query, target.fragment))


def rewrite_links(
    markdown: str,
    source: Path,
    destination: str,
    pages: dict[Path, str],
) -> str:
    """Rebase source links and MyST navigation while preserving executable examples."""
    ref = os.environ.get("DOCS_SOURCE_REF", "release/1.1.0")
    canonical = {path: path for path in pages.values()}
    aliases = {path.relative_to(DOCS).as_posix(): target for path, target in pages.items() if path.is_relative_to(DOCS)}
    aliases.update({target.removeprefix("dex-scale/"): target for target in MOUNTS.values()})

    def find_document(path: str, mapping: dict[str, str]) -> str | None:
        for candidate in (path, f"{path}.md", f"{path.rstrip('/')}/index.md"):
            if candidate in mapping:
                return mapping[candidate]
        return None

    def relative_url(target: str, document: bool) -> str:
        path = posixpath.relpath(target, posixpath.dirname(destination) or ".")
        return path.removesuffix(".md") if document else path

    def resolve(value: str, *, document: bool = False) -> str:
        relocated = relocate(value)
        if relocated is not None:
            return relocated
        url = urlsplit(value)
        if url.scheme or url.netloc or not url.path:
            return value
        path = unquote(url.path)
        peer = path.lstrip("/")
        if not peer.startswith("dex-rl/"):
            local = (source.parent / path).resolve()
            if local.is_relative_to(DOCS / "dex-rl"):
                peer = local.relative_to(DOCS).as_posix()
        if peer.startswith("dex-rl/"):
            target = urlsplit(dex_rl_docs_url(peer.removeprefix("dex-rl/")))
            return urlunsplit((target.scheme, target.netloc, target.path, url.query, url.fragment))
        routed = find_document(path, canonical) if path.startswith(("dex-scale/", "overview/")) else None
        if routed is not None:
            resolved = relative_url(routed, document)
        elif path.startswith("/"):
            target = find_document(path.lstrip("/"), canonical) or find_document(path.lstrip("/"), aliases)
            if target is None:
                return value
            resolved = relative_url(target, document)
        else:
            local = (source.parent / path).resolve()
            target = None
            candidates = (local, local.with_suffix(".md"), local / "index.md") if document else (local,)
            for candidate in candidates:
                if candidate in pages:
                    target = pages[candidate]
                    break
            if target is not None:
                resolved = relative_url(target, document)
            elif local.is_relative_to(ROOT) and local.exists():
                resolved = source_url(local.relative_to(ROOT).as_posix(), ref)
            else:
                return value
        return urlunsplit(("", "", resolved, url.query, url.fragment))

    def rewrite(match: re.Match[str]) -> str:
        value = match[2]
        if value.startswith("<"):
            return match[1] + "<" + resolve(value[1:-1]) + ">"
        return match[1] + resolve(value)

    def rewrite_role(match: re.Match[str]) -> str:
        label = re.fullmatch(r"(.*<)([^>]+)(>)", match[2])
        document = match[1].startswith("{doc}")
        target = resolve(label[2] if label else match[2], document=document)
        if document and urlsplit(target).scheme:
            title = label[1].removesuffix("<").strip() if label else "DexRL manual"
            return f"[{title}]({target})"
        if label:
            body = label[1] + resolve(label[2], document=document) + label[3]
        else:
            body = resolve(match[2], document=document)
        return match[1] + body + match[3]

    def rewrite_html_link(match: re.Match[str]) -> str:
        # Sphinx treats links to source HTML files as isolated downloads. A
        # mounted app must instead retain its published URL and sibling assets.
        value = match[2].removeprefix("<").removesuffix(">")
        url = urlsplit(resolve(value))
        if url.scheme or url.netloc:
            return match[0]
        target = posixpath.normpath(posixpath.join(posixpath.dirname(destination), url.path))
        if target not in canonical or not target.endswith(".html"):
            return match[0]
        path = posixpath.relpath(target, posixpath.dirname(html_location(destination)) or ".")
        href = urlunsplit(("", "", path.removesuffix("index.html"), url.query, url.fragment))
        title = f' title="{html.escape(match[3], quote=True)}"' if match[3] else ""
        return f'<a href="{html.escape(href, quote=True)}"{title}>{match[1]}</a>'

    def rewrite_raw_link(match: re.Match[str]) -> str:
        target = resolve(match[3])
        if target != match[3] and urlsplit(target).scheme:
            return match[1] + match[2] + target + match[2]
        return match[0]

    output = []
    opaque_fence: tuple[str, int] | None = None
    toctree_fence: tuple[str, int] | None = None
    directive_fences: list[tuple[str, int]] = []
    raw_html = False
    external_card = False
    for line in markdown.splitlines(keepends=True):
        fence = FENCE.match(line)
        if opaque_fence is not None:
            if raw_html:
                line = re.sub(
                    r"(\bhref=)([\"\'])([^\"\']+)\2",
                    rewrite_raw_link,
                    line,
                )
            output.append(line)
            if fence and fence[1][0] == opaque_fence[0] and len(fence[1]) >= opaque_fence[1] and not fence[2].strip():
                opaque_fence = None
                raw_html = False
            continue
        if toctree_fence is not None:
            if fence and fence[1][0] == toctree_fence[0] and len(fence[1]) >= toctree_fence[1] and not fence[2].strip():
                toctree_fence = None
            elif line.strip() and not line.lstrip().startswith(":"):
                label = re.fullmatch(r"(\s*.*<)([^>]+)(>\s*)", line)
                if label:
                    line = label[1] + resolve(label[2], document=True) + label[3]
                else:
                    line = line.replace(line.strip(), resolve(line.strip(), document=True), 1)
            output.append(line)
            continue
        if fence:
            kind = fence[2].strip()
            if kind.startswith("{toctree}"):
                toctree_fence = (fence[1][0], len(fence[1]))
            elif kind and (not kind.startswith("{") or kind.startswith(("{raw}", "{code-block}", "{code}"))):
                opaque_fence = (fence[1][0], len(fence[1]))
                raw_html = kind.startswith("{raw} html")
                output.append(line)
                continue
            elif kind.startswith("{"):
                directive_fences.append((fence[1][0], len(fence[1])))
            elif (
                directive_fences and fence[1][0] == directive_fences[-1][0] and len(fence[1]) >= directive_fences[-1][1]
            ):
                directive_fences.pop()
            elif not kind and fence[1][0] != ":":
                opaque_fence = (fence[1][0], len(fence[1]))
                output.append(line)
                continue
        line = DIRECTIVE.sub(lambda match: match[1] + resolve(match[3]), line)
        card_link = CARD_LINK.match(line)
        if card_link:
            target = resolve(card_link[2], document=True)
            external_card = bool(urlsplit(target).scheme)
            line = card_link[1] + target + line[card_link.end() :]
        elif line.strip().startswith(":link-type:"):
            if external_card:
                line = line.replace(":link-type: doc", ":link-type: url")
            external_card = False
        line = ROLE_LINK.sub(rewrite_role, line)
        line = INLINE_LINK.sub(rewrite_html_link, line)
        line = LINK.sub(rewrite, line)
        line = REFERENCE_LINK.sub(rewrite, line)
        line = re.sub(r"(\bhref=)([\"\'])([^\"\']+)\2", rewrite_raw_link, line)
        output.append(line)
    return "".join(output)


def page_sources() -> dict[Path, str]:
    """Map repository-owned files to the runtime manual and overview routes."""
    pages = {}
    for path in DOCS.rglob("*.md"):
        relative = path.relative_to(DOCS).as_posix()
        if relative in EXCLUDED or relative.startswith(("_upstream/", "dex-rl/")):
            continue
        pages[path] = OVERVIEW_PAGES.get(relative, f"dex-scale/{relative}")
    pages.update({ROOT / source: destination for source, destination in MOUNTS.items()})
    pages.update({path: path.relative_to(DOCS).as_posix() for path in (DOCS / "assets/diagrams").glob("*.svg")})
    return pages


def html_location(document: str) -> str:
    """Match Sphinx's dirhtml URL layout for a staged Markdown page."""
    stem = document.removesuffix(".md")
    return f"{stem}.html" if stem == "index" or stem.endswith("/index") else f"{stem}/index.html"


def redirect_html(old: str, new: str) -> bytes:
    """Preserve query strings and fragments, including on subpath deployments."""
    relative = posixpath.relpath(new, posixpath.dirname(old) or ".")
    target = relative.removesuffix("index.html") or "./"
    escaped = html.escape(target, quote=True)
    script_target = json.dumps(target).replace("<", "\\u003c")
    return (
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        f'<meta http-equiv="refresh" content="0; url={escaped}">'
        f'<link rel="canonical" href="{escaped}"><title>Documentation moved</title>'
        "<script>const target=new URL("
        + script_target
        + ",location.href);target.search=location.search;target.hash=location.hash;location.replace(target.href);</script>"
        f'</head><body><p>This page moved to <a href="{escaped}">the package manual</a>.</p></body></html>\n'
    ).encode()


def legacy_redirects(pages: dict[Path, str]) -> dict[str, bytes]:
    """Retain bookmarks from the original single-manual documentation site."""
    redirects = {}
    canonical = {html_location(destination) for destination in pages.values() if destination.endswith(".md")}
    for source, destination in pages.items():
        if source.suffix != ".md":
            continue
        if source.is_relative_to(DOCS) and source.name != "scale-index.md":
            previous = source.relative_to(DOCS).as_posix()
        elif source.relative_to(ROOT).as_posix() in MOUNTS:
            previous = destination.removeprefix("dex-scale/")
        else:
            continue
        old = html_location(previous)
        new = html_location(destination)
        if old != new and old not in canonical:
            redirects[old] = redirect_html(old, new)
    return redirects


def rewrite_mounted_html(contents: str, source: Path, destination: str, pages: dict[Path, str]) -> str:
    """Resolve a standalone tool's local README and sibling assets for publication."""

    def rewrite(match: re.Match[str]) -> str:
        url = urlsplit(match[3])
        if url.scheme or url.netloc or not url.path or url.path.startswith("/"):
            return match[0]
        target = (source.parent / unquote(url.path)).resolve()
        if target not in pages:
            return match[0]
        route = html_location(pages[target]) if target.suffix == ".md" else pages[target]
        relative = posixpath.relpath(route, posixpath.dirname(destination) or ".")
        if target.suffix == ".md":
            relative = relative.removesuffix("index.html")
        return match[1] + match[2] + urlunsplit(("", "", relative, url.query, url.fragment)) + match[2]

    return re.sub(r"(\b(?:href|src)=)([\"'])([^\"']+)\2", rewrite, contents)


def write_staged(path: Path, contents: bytes) -> None:
    """Keep timestamps stable so Sphinx can rebuild only changed pages."""
    if not path.exists() or path.read_bytes() != contents:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(contents)


def prepare_sources() -> None:
    """Stage published pages and downloads without changing their source files."""
    for path in (DOCS / "assets").rglob("*"):
        if path.is_file():
            with path.open("rb") as stream:
                if stream.read(64).startswith(b"version https://git-lfs.github.com/spec/v1"):
                    raise ValueError(f"Unhydrated Git LFS asset: {path}; run git lfs pull before building docs")
    pages = page_sources()
    staged: set[Path] = set()
    for source, destination in pages.items():
        contents = source.read_bytes()
        if source.suffix == ".md":
            contents = rewrite_links(contents.decode(), source, destination, pages).encode()
        elif source.suffix == ".html":
            contents = rewrite_mounted_html(contents.decode(), source, destination, pages).encode()
        target = SOURCE / destination
        write_staged(target, contents)
        staged.add(target)
        if source.suffix != ".md" and not source.is_relative_to(DOCS / "assets"):
            extra = STAGING / "extra" / destination
            write_staged(extra, contents)
            staged.add(extra)

    for destination, contents in legacy_redirects(pages).items():
        target = STAGING / "extra" / destination
        write_staged(target, contents)
        staged.add(target)
    for source, destination in MOUNTS.items():
        if Path(source).suffix == ".md":
            continue
        previous = destination.removeprefix("dex-scale/")
        contents = redirect_html(previous, destination) if previous.endswith(".html") else (ROOT / source).read_bytes()
        target = STAGING / "extra" / previous
        write_staged(target, contents)
        staged.add(target)

    for directory in (SOURCE, STAGING / "extra"):
        for path in directory.rglob("*"):
            if path.is_file() and path not in staged:
                path.unlink()


def main() -> None:
    """Run the same strict Sphinx build for local previews and CI."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "build", "serve"))
    parser.add_argument("--port", type=int, default=8000, help="Local preview port (serve only)")
    args = parser.parse_args()
    prepare_sources()
    if args.action == "prepare":
        return

    command = [sys.executable, "-m", "sphinx_autobuild" if args.action == "serve" else "sphinx"]
    command.extend(["-b", "dirhtml", "-c", str(DOCS), "-d", str(STAGING / "doctrees"), "-W", "--keep-going"])
    if args.action == "serve":
        # Staging is regenerated before each build; watch its original inputs only.
        command.remove("--keep-going")
        command.extend(["--host", "127.0.0.1", "--port", str(args.port), "--ignore", str(STAGING / "**")])
        command.extend(["--pre-build", shlex.join([sys.executable, str(Path(__file__).resolve()), "prepare"])])
        for directory in (DOCS, ROOT / "scripts/docs", *(ROOT / path for path in MOUNTS)):
            command.extend(["--watch", str(directory)])
    else:
        # Release builds must not publish pages or assets left by an older build.
        output = ROOT / "site"
        if output.exists():
            shutil.rmtree(output)
        command.extend(["-E", "-a"])
    command.extend([str(SOURCE), str(ROOT / "site")])
    raise SystemExit(subprocess.call(command, cwd=ROOT))


if __name__ == "__main__":
    main()
