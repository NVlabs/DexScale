"""Offline checks for independent manuals, routing and preserved bookmarks."""

from __future__ import annotations

import os
import runpy
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/docs"))

import build_site
from check_links import check_links


def routing(tmp_path: Path) -> dict[Path, str]:
    """Use real author paths so nonexistent links remain visible to Sphinx."""
    docs = tmp_path / "docs"
    mapping = {
        docs / "index.md": "index.md",
        docs / "scale-index.md": "dex-scale/index.md",
        docs / "guides/example.md": "dex-scale/guides/example.md",
        docs / "concepts/architecture.md": "overview/architecture.md",
        docs / "getting-started/workflows.md": "overview/workflows.md",
        docs / "assets/diagrams/stack.svg": "assets/diagrams/stack.svg",
        tmp_path / "experiments/configs/ant_quickstart.py": "dex-scale/downloads/ant_quickstart.py",
        tmp_path / "tools/dex_scale_data_viz/README.md": "dex-scale/reference/visualizer.md",
        tmp_path / "tools/dex_scale_data_viz/index.html": "dex-scale/explorer/index.html",
        tmp_path / "tools/dex_scale_data_viz/sim.js": "dex-scale/explorer/sim.js",
    }
    for path in mapping:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("example\n")
    return mapping


def check_cross_manual_links_and_myst_navigation(routing: dict[Path, str]) -> None:
    source = build_site.DOCS / "guides/example.md"
    markdown = """[Architecture](../concepts/architecture.md#the-package-boundary)
[RL](../dex-rl/index.md)
{doc}`Read the overview <../concepts/architecture>`
::::{grid-item-card} Overview
:link: ../concepts/architecture
:link-type: doc
::::
```{toctree}
../concepts/architecture
Workflows <../getting-started/workflows>
```
"""
    actual = build_site.rewrite_links(markdown, source, routing[source], routing)
    assert "[Architecture](../../overview/architecture.md#the-package-boundary)" in actual
    assert f"[RL]({build_site.dex_rl_docs_url()})" in actual
    assert "{doc}`Read the overview <../../overview/architecture>`" in actual
    assert ":link: ../../overview/architecture" in actual
    assert "\n../../overview/architecture\n" in actual
    assert "Workflows <../../overview/workflows>" in actual


def check_directive_assets_and_code_examples(routing: dict[Path, str]) -> None:
    source = build_site.DOCS / "guides/example.md"
    markdown = """```{figure} /assets/diagrams/stack.svg
:alt: Stack

[Overview](../concepts/architecture.md)
```
```{literalinclude} /downloads/ant_quickstart.py
:language: python
```
```python
print("[Overview](../concepts/architecture.md)")
```
```
[Untyped example](../concepts/architecture.md)
```
```{raw} html
<a href="../runtime-path/">Runtime route</a>
```
"""
    actual = build_site.rewrite_links(markdown, source, routing[source], routing)
    assert "{figure} ../../assets/diagrams/stack.svg" in actual
    assert "[Overview](../../overview/architecture.md)" in actual
    assert "{literalinclude} ../downloads/ant_quickstart.py" in actual
    assert 'print("[Overview](../concepts/architecture.md)")' in actual
    assert "[Untyped example](../concepts/architecture.md)" in actual
    assert '<a href="../runtime-path/">' in actual


def check_canonical_docrefs_remain_inside_the_site(routing: dict[Path, str]) -> None:
    source = build_site.DOCS / "scale-index.md"
    markdown = """{doc}`/dex-rl/index`
[Overview](/overview/architecture.md)
```{toctree}
/dex-scale/guides/example
overview/workflows
```
"""
    actual = build_site.rewrite_links(markdown, source, routing[source], routing)
    assert build_site.dex_rl_docs_url() in actual
    assert "{doc}`/dex-rl/index`" not in actual
    assert "[Overview](../overview/architecture.md)" in actual
    assert "\nguides/example\n" in actual
    assert "\n../overview/workflows\n" in actual


def check_peer_links_use_configured_site(routing: dict[Path, str]) -> None:
    source = build_site.DOCS / "guides/example.md"
    markdown = """[Config](../dex-rl/configuration.md?view=compact#overrides)
[Quickstart](/dex-rl/quickstart.md)
{doc}`DexRL configuration </dex-rl/configuration>`
::::{grid-item-card} DexRL
:link: /dex-rl/quickstart
:link-type: doc
::::
```{raw} html
<a href="../dex-rl/configuration/?view=compact#overrides">DexRL</a>
<a href="../runtime-path/">Runtime route</a>
```
```html
<a href="../../dex-rl/configuration/">Example HTML</a>
```
```markdown
[Config](../dex-rl/configuration.md)
```
"""
    with patch.dict(os.environ, {"DEX_RL_DOCS_URL": "https://docs.example.org/releases/dexrl/"}):
        actual = build_site.rewrite_links(markdown, source, routing[source], routing)
    target = "https://docs.example.org/releases/dexrl/"
    assert f"[Config]({target}configuration/?view=compact#overrides)" in actual
    assert f"[Quickstart]({target}quickstart/)" in actual
    assert f"[DexRL configuration]({target}configuration/)" in actual
    assert f":link: {target}quickstart/" in actual
    assert ":link-type: url" in actual
    assert f'<a href="{target}configuration/?view=compact#overrides">' in actual
    assert '<a href="../runtime-path/">' in actual
    assert '<a href="../../dex-rl/configuration/">Example HTML</a>' in actual
    assert "```markdown\n[Config](../dex-rl/configuration.md)\n```" in actual


def check_mounted_tool_links_follow_the_manual(routing: dict[Path, str]) -> None:
    source = build_site.ROOT / "tools/dex_scale_data_viz/index.html"
    markup = '<a href="./README.md#scope">Scope</a><script src="sim.js"></script>'
    actual = build_site.rewrite_mounted_html(markup, source, routing[source], routing)
    assert 'href="../reference/visualizer/#scope"' in actual
    assert 'src="sim.js"' in actual


def check_mounted_apps_are_links_not_isolated_downloads(routing: dict[Path, str]) -> None:
    source = build_site.DOCS / "guides/example.md"
    markdown = """[Explorer](../../tools/dex_scale_data_viz/index.html?mode=logical#scope "Explore replay")
[Download](../../experiments/configs/ant_quickstart.py)
```markdown
[Explorer](../../tools/dex_scale_data_viz/index.html)
```
"""
    actual = build_site.rewrite_links(markdown, source, routing[source], routing)
    assert '<a href="../../explorer/?mode=logical#scope" title="Explore replay">Explorer</a>' in actual
    assert "[Download](../downloads/ant_quickstart.py)" in actual
    assert "[Explorer](../../tools/dex_scale_data_viz/index.html)" in actual
    source = build_site.ROOT / "tools/dex_scale_data_viz/README.md"
    actual = build_site.rewrite_links("[index.html](index.html)", source, routing[source], routing)
    assert actual == '<a href="../../explorer/">index.html</a>'


def check_redirects_keep_fragments_and_subpath_deployments(routing: dict[Path, str]) -> None:
    redirects = build_site.legacy_redirects(routing)
    actual = redirects["concepts/architecture/index.html"].decode()
    assert 'new URL("../../overview/architecture/",location.href)' in actual
    assert "target.search=location.search" in actual
    assert "target.hash=location.hash" in actual
    assert "index.html" not in redirects
    assert "dex-rl/index.html" not in redirects


class DocumentationBuildTests(unittest.TestCase):
    """Run documentation checks without installing runtime or test dependencies."""

    def setUp(self) -> None:
        environment = patch.dict(
            os.environ,
            {
                "DOCS_REPOSITORY_URL": "https://git.example.org/dex/dex_scale",
                "DEX_RL_DOCS_URL": "https://docs.example.org/dex-rl/",
                "DEX_DOCS_URL": "https://docs.example.org/dex/",
            },
        )
        environment.start()
        self.addCleanup(environment.stop)
        # Each test starts from docs/site.toml's provider and the default source ref.
        for name in ("DOCS_REPOSITORY_PROVIDER", "DOCS_SOURCE_REF"):
            os.environ.pop(name, None)

    def test_peer_site_requires_explicit_destination(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(ValueError, "DEX_RL_DOCS_URL"):
                build_site.dex_rl_docs_url()

    def test_repository_destination_is_required_and_validated(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(ValueError, "DOCS_REPOSITORY_URL"):
                build_site.site_url("DOCS_REPOSITORY_URL")
        for value in ("", "relative/path", "file:///tmp/repo", "https://git.example.org/repo?view=1"):
            with self.subTest(value=value), patch.dict(os.environ, {"DOCS_REPOSITORY_URL": value}):
                with self.assertRaisesRegex(ValueError, "DOCS_REPOSITORY_URL"):
                    build_site.site_url("DOCS_REPOSITORY_URL")

    def test_config_loads_for_a_published_site(self) -> None:
        with patch.dict(os.environ, {"DOCS_SITE_URL": "https://docs.example.org/dex"}):
            config = runpy.run_path(str(build_site.ROOT / "docs/conf.py"))
        self.assertEqual(config["html_baseurl"], "https://docs.example.org/dex/")
        self.assertEqual(config["html_theme_options"]["repository_url"], "https://git.example.org/dex/dex_scale")

    def test_source_links_use_configured_repository(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "docs/index.md"
            source.parent.mkdir()
            source.write_text("# Home\n")
            (root / "example.py").write_text("pass\n")
            with patch.multiple(build_site, ROOT=root, DOCS=source.parent):
                actual = build_site.rewrite_links("[Source](../example.py)", source, "index.md", {source: "index.md"})
            self.assertIn("https://git.example.org/dex/dex_scale/blob/release%2F1.0.0/example.py", actual)

    def test_external_build_requires_companion_urls(self) -> None:
        with patch.dict(os.environ, {"DOCS_REPOSITORY_URL": "https://github.com/example/dex-scale"}, clear=True):
            with self.assertRaisesRegex(ValueError, "DEX_DOCS_URL"):
                build_site.site_urls()

    def test_source_links_follow_the_deployment_repository(self) -> None:
        source = build_site.DOCS / "guides/example.md"
        internal_url = build_site.internal_repository_url()
        markdown = f'''[Implementation](../../scripts/docs/build_site.py?plain=1#L1)
[Repository]({internal_url}/)
```{{raw}} html
<a href="{internal_url}">Source</a>
```
```html
<a href="{internal_url}">Literal example</a>
```
'''
        for provider, base, segment in (
            ("github", "https://github.com/example/dex-scale/", "blob"),
            ("gitlab", internal_url, "-/blob"),
        ):
            with (
                self.subTest(provider=provider),
                patch.dict(
                    os.environ,
                    {
                        "DOCS_REPOSITORY_PROVIDER": provider,
                        "DOCS_REPOSITORY_URL": base,
                        "DOCS_SOURCE_REF": "release/test",
                    },
                ),
            ):
                actual = build_site.rewrite_links(markdown, source, "dex-scale/guides/example.md", {})
            self.assertIn(f"{base.rstrip('/')}/{segment}/release%2Ftest/scripts/docs/build_site.py?plain=1#L1", actual)
            self.assertIn(f"[Repository]({base.rstrip('/')}/)", actual)
            self.assertIn(f'<a href="{base.rstrip("/")}">Source</a>', actual)
            self.assertIn(f'<a href="{internal_url}">Literal example</a>', actual)

    def test_repository_settings_reject_invalid_values(self) -> None:
        for value in (
            "",
            "/relative",
            "https://github.com/example/repo?raw=1",
            "https://github.com/example/repo#source",
        ):
            with self.subTest(value=value), patch.dict(os.environ, {"DOCS_REPOSITORY_URL": value}):
                with self.assertRaisesRegex(ValueError, "DOCS_REPOSITORY_URL"):
                    build_site.repository_url()
        with patch.dict(os.environ, {"DOCS_REPOSITORY_PROVIDER": "unknown"}):
            with self.assertRaisesRegex(ValueError, "DOCS_REPOSITORY_PROVIDER"):
                build_site.repository_provider()

    def test_routing_cases(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            with patch.multiple(build_site, ROOT=root, DOCS=root / "docs"):
                paths = routing(root)
                for check in (
                    check_cross_manual_links_and_myst_navigation,
                    check_directive_assets_and_code_examples,
                    check_canonical_docrefs_remain_inside_the_site,
                    check_peer_links_use_configured_site,
                    check_mounted_tool_links_follow_the_manual,
                    check_mounted_apps_are_links_not_isolated_downloads,
                    check_redirects_keep_fragments_and_subpath_deployments,
                ):
                    with self.subTest(check=check.__name__):
                        check(paths)

    def test_site_sources_do_not_include_a_peer_manual(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            routing(root)
            docs = root / "docs"
            for relative in ("_upstream/dex-rl/index.md", "dex-rl/index.md"):
                source = docs / relative
                source.parent.mkdir(parents=True, exist_ok=True)
                source.write_text("# Stale peer documentation\n")
            with patch.multiple(build_site, ROOT=root, DOCS=docs):
                paths = build_site.page_sources()
            self.assertIn(docs / "index.md", paths)
            self.assertIn(docs / "scale-index.md", paths)
            self.assertFalse(any(destination.startswith("dex-rl/") for destination in paths.values()))
            self.assertFalse(any("_upstream" in str(source) for source in paths))

    def test_peer_site_url_accepts_subpath_without_trailing_slash(self) -> None:
        with patch.dict(os.environ, {"DEX_RL_DOCS_URL": "https://docs.example.org/releases/dexrl"}):
            self.assertEqual(build_site.dex_rl_docs_url(), "https://docs.example.org/releases/dexrl/")
            self.assertEqual(
                build_site.dex_rl_docs_url("configuration.md?view=compact#overrides"),
                "https://docs.example.org/releases/dexrl/configuration/?view=compact#overrides",
            )

    def test_published_links_reject_missing_media_and_anchors(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            site = Path(temporary)
            (site / "guide").mkdir()
            home = site / "index.html"
            home.write_text('<a href="guide/#install">Guide</a><video src="clip.mp4"></video>')
            guide = site / "guide/index.html"
            guide.write_text('<h1 id="install">Install</h1><a href="../">Home</a>')
            with self.assertRaisesRegex(ValueError, "missing clip.mp4"):
                check_links(site)
            (site / "clip.mp4").write_bytes(b"media")
            self.assertEqual(check_links(site), 2)
            guide.write_text('<h1 id="renamed">Install</h1>')
            with self.assertRaisesRegex(ValueError, "missing anchor"):
                check_links(site)


if __name__ == "__main__":
    unittest.main()
