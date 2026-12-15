"""Sphinx configuration for the independently published DexScale manual."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from urllib.parse import urljoin, urlsplit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts/docs"))

from build_site import STAGING, dex_rl_docs_url, repository_provider, repository_url, site_urls  # noqa: E402

project = "DexScale"
author = "The Dex Team"
copyright = "2026, NVIDIA Corporation"
language = "en"
root_doc = "index"
source_suffix = {".md": "markdown"}
extensions = ["myst_parser", "sphinx_copybutton", "sphinx_design"]
exclude_patterns = []
nitpicky = True

myst_enable_extensions = ["colon_fence", "deflist", "substitution", "dollarmath"]
myst_heading_anchors = 6

html_theme = "sphinx_book_theme"
html_title = "DexScale Documentation"
html_baseurl = os.environ.get("DOCS_SITE_URL", "")
if html_baseurl:
    base = urlsplit(html_baseurl)
    if base.scheme not in {"http", "https"} or not base.netloc or base.query or base.fragment:
        raise ValueError("DOCS_SITE_URL must be an absolute HTTP(S) base URL without query or fragment")
    html_baseurl = html_baseurl.rstrip("/") + "/"
html_logo = "assets/brand/dexscale-mark.svg"
html_favicon = "assets/brand/dexscale-mark.svg"
html_static_path = ["assets"]
html_extra_path = [str(STAGING / "extra")]
html_css_files = ["stylesheets/theme.css"]
html_js_files = ["scripts/docs.js"]
templates_path = ["_templates"]
html_show_sourcelink = False
html_copy_source = False
html_show_sphinx = False
html_domain_indices = False
html_use_index = False
html_context = {
    "default_mode": "light",
    "dex_tagline": "A Disaggregated, Live-Editable Framework for Continual Robot Learning at Scale",
    "dex_scale_summary": "Disaggregated, live-editable robot learning",
    "dex_rl_docs_url": dex_rl_docs_url(),
    "dex_docs_url": site_urls()["dex"],
    "dex_description": "A disaggregated, live-editable framework for continual robot learning at scale. Install the runtime, train with independent workers and learners, and iterate on experiments.",
}
myst_substitutions = {"tagline": html_context["dex_tagline"]}


html_theme_options = {
    "repository_url": repository_url(),
    "repository_provider": repository_provider(),
    "use_repository_button": True,
    "use_download_button": False,
    "use_fullscreen_button": True,
    "show_toc_level": 2,
    "show_navbar_depth": 1,
    "collapse_navigation": True,
    "secondary_sidebar_items": {"**": ["page-toc"], "index": []},
}
html_sidebars = {
    "**": ["navbar-logo.html", "search-button-field.html", "manual-nav.html", "related-documentation.html"]
}
copybutton_prompt_text = r"\$ "
copybutton_prompt_is_regexp = True


def manual_context(app, pagename, templatename, context, doctree):
    """Keep repository and sequential navigation inside the current manual."""
    context["dex_manual_orphan"] = bool(app.env.metadata.get(pagename, {}).get("orphan"))
    if pagename.startswith("dex-scale/"):
        prefix = "/" + pagename.split("/", 1)[0] + "/"
        current = "/" + app.builder.get_target_uri(pagename)
        for direction in ("prev", "next"):
            neighbor = context.get(direction)
            if neighbor and not urljoin(current, neighbor["link"]).startswith(prefix):
                context[direction] = None


def setup(app):
    app.connect("html-page-context", manual_context, priority=490)
