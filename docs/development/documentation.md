# Build and publish the documentation

The website uses Markdown in `docs/`, [MyST Parser](https://myst-parser.readthedocs.io/)
and [Sphinx Book Theme](https://sphinx-book-theme.readthedocs.io/), the theme used
by [Isaac Lab](https://isaac-sim.github.io/IsaacLab/main/index.html). Its PyData
foundation also underlies the [Isaac Sim documentation](https://docs.isaacsim.omniverse.nvidia.com/latest/index.html).

After cloning this repository and fetching its Git LFS assets, it builds on a
CPU-only machine without Isaac Sim, Torch or a DexRL checkout. Search,
light/dark themes, copyable examples and the
interactive replay visualizer are included. Site assets are served locally,
with system fonts and no repository-statistics API requests. The robot icon and
wordmark retain the dashboard identity; the title and visual story follow the
project website, overview video and paper.

## Install documentation tools

Install Python 3.11 or newer and Git LFS. From the repository root, create a separate environment:

```bash
python3 -m venv .venv-docs
. .venv-docs/bin/activate
python -m pip install -r docs/requirements.txt
git lfs pull --include="docs/assets/media/*.mp4"
```

On Debian/Ubuntu, install `python3-venv` (or the matching versioned venv package)
if `python3 -m venv` reports that `ensurepip` is unavailable.
If your system Python lacks `venv` support and you use `uv`, create the
environment with `uv venv --python 3.12 --seed .venv-docs`, then activate it and
install the same requirements.

The requirements file installs only site tooling and the lightweight imports
needed to inspect the real CLI parser. Do not install the training runtime
merely to build documentation. Contributors who already have a runtime can
also install the package's `docs` extra.

## Preview and check

Set the published destinations before building. `DOCS_REPOSITORY_URL` is the
repository URL used for source links; `DEX_RL_DOCS_URL` is the independently
published DexRL manual. Set the Dex manual destination too.
All three are required, including for local previews:

```bash
export DOCS_REPOSITORY_URL="https://github.com/NVlabs/DexScale"
export DEX_RL_DOCS_URL="https://nvlabs.github.io/DexRL/"
export DEX_DOCS_URL="https://nvlabs.github.io/Dex/"
```

```bash
make docs-serve DOCS_PYTHON=python
```

Open `http://127.0.0.1:8000`. Sphinx rebuilds when a page, theme asset or mounted
source changes. Set `DOCS_PORT=8002` to run alongside another documentation
preview. Before submitting:

```bash
make docs-check DOCS_PYTHON=python
```

This tests site routing and independent cross-site links, checks the CLI and configuration
references against source, validates the first-run config and the CLI examples
in onboarding, operational guides and every page in `docs/tutorials/`,
and builds the site in strict mode.
Missing pages, broken internal anchors and missing included snippets fail the
build. It does not run a simulator or check login-protected external URLs.

The output is `site/`; building it does not deploy it. Use `make docs-serve` for
the local preview, including video seeking. To preview the static artifact with
another server, enable HTTP
byte-range requests; Python's basic `http.server` does not support the overview
video's chapter seeking.

## Update generated references

After changing CLI arguments or configuration fields:

```bash
PYTHONPATH=src python scripts/docs/gen_cli_reference.py
python scripts/docs/gen_config_reference.py
```

The existing CLI generator owns both `docs/cli_reference.md` and the marked
README section. Do not edit either generated section directly. The configuration
generator reads Python annotations with `ast`; it does not import simulation
or training modules.

`scripts/docs/build_site.py` publishes the native patch guide, container guide,
replay package map, first-run download and visualizer directly from their
canonical repository files. It also resolves repository-relative Markdown
links to site pages or source links. The build stages those sources in the
ignored `.docs-build/` directory; edit the original files, not staged copies.
Sphinx uses `dirhtml` to retain directory URLs such as `/dex-scale/getting-started/first-run/`.

## Media, diagrams and browser checks

The homepage uses the finalized website's hero montage, captioned project
overview, skill recordings and SVG architecture figures. The runtime manual shows the
illustrated Box Carry live-edit workflow and a Carry policy recording. The
physics guide includes backend recordings. The dashboard guide includes an
expandable screenshot and an expandable section with the recorded walkthrough.
Videos have native controls and `preload="none"`; they do not autoplay.
The JavaScript enhancement adds chapter seeking, pauses other videos when one
starts, and opens diagrams and screenshots in a keyboard-accessible dialog.
Native video controls and image downloads also work without JavaScript.

Media lives in `docs/assets/media/`. The checked-in files build without access
to another checkout. Maintainers with access to the paper website's source, which
is not public, refresh them from its finalized `public/` directory after
materializing its Git LFS files:

```bash
git -C /path/to/dexscale-paper lfs pull
python scripts/docs/import_media.py /path/to/dexscale-paper/public
python scripts/docs/import_media.py /path/to/dexscale-paper/public --check
```

This copies the selected videos, posters, music credit and any source caption file byte-for-byte.
It rejects missing files and Git LFS pointers. `provenance.json` records the media's
attribution and the source's Git baseline, whether imported sources are dirty, hashes of the
website's labels and HTML, and every copied file's SHA256 and byte size. A Git
baseline does not claim that dirty content was committed; the content hashes
identify what was imported. `--check` compares source provenance and copied bytes
without modifying either checkout. The original `paper-site/` export format with
`media_sources.json` remains supported for its original eight-clip selection.

Release 1.0.0 ships recordings of the robots it supports (the Rizon–Sharpa lift
clips and the fleet dashboard) and the README's overview film and live-edit clip.
The film uses “Luminance” by Scott Buckley under CC BY 4.0. Keep `MUSIC_CREDIT.txt`
and show its attribution wherever the film is linked or played. Preserve the source
aspect ratios. The live-edit clip illustrates a workflow and shows a later policy
after further training; its recordings do not isolate one reward edit's effect.
Policy demonstrations are not matched quantitative results. A static host with
HTTP byte-range support makes seeking more efficient.

Author diagrams as SVG in `docs/assets/diagrams/`, with a descriptive title,
description and figure alt text. Use `:figclass: dex-diagram` on MyST figures
to enable the expand control; use `dex-screenshot` for screenshot figures.
Figures should explain ownership, state changes
and data movement, with the same terminology as the runtime contracts.

For browser validation, install the optional tooling in the docs environment:

```bash
python -m pip install playwright
python -m playwright install chromium
python scripts/docs/check_site.py --url http://127.0.0.1:8000/
```

An existing Chrome installation can be selected with `--browser /path/to/chrome`.
The check exercises video loading and chapters, diagram expansion, keyboard
navigation, search, themes and mobile layout. Review screenshots in
`.docs-build/review/`. This validates the documentation UI, not robot training.

## Independent documentation sites

This repository builds and publishes only the DexScale documentation:

| URL | Source of truth | Scope |
| --- | --- | --- |
| `/` and `/overview/` | This repository's `docs/index.md`, architecture and workflow pages | Framework introduction, positioning and migration |
| `/dex-scale/` | This repository's `docs/scale-index.md` and other published guides | Installation, distributed execution, worker and learner operations, deployment and runtime APIs |

Dex and DexRL each own their manual, theme, assets, build checks and Pages
pipeline. The DexRL site starts at `/`, with routes such as `/installation/` and
`/quickstart/`. Each build uses its own checkout. Search indexes only the
current site's pages. Related documentation and
explicit links connect the sites; old DexScale page URLs retain their redirects.

The [learning path](/overview/learning-path.md) connects installation,
local training, evaluation and distributed execution. Its [installation map](/overview/installation.md)
routes readers to the right package and machine role. Both manuals provide
tutorials, architecture material and a cheat sheet; the
[cheat-sheet index](/overview/cheat-sheets.md) links the package-owned recipes.
Keep commands in those manuals and link to them from the shared journey.

[`docs/site.toml`](../site.toml) identifies the public source repository URL/provider
and each companion website's environment variable. Set `DOCS_REPOSITORY_URL`,
`DEX_DOCS_URL` and `DEX_RL_DOCS_URL` to their destinations at build time, including
subpath deployments. Source links follow the repository configuration; executable
examples remain literal. Each site uses `DOCS_SITE_URL` for canonical links.
For local previews, set the companion variables to the other previews' addresses.
There is no combined search index.

### Add pages to the right manual

Both manuals separate **Get started**, **Tutorials**, **How-to guides**,
**Concepts** and **Reference**. DexScale adds **Deployment** for server and cloud
setup, and **Development** for extension and maintenance. Tutorials build a
working result in sequence; how-to guides answer a specific operational question.
Use the existing tutorial pages when updating a workflow, preserving their URLs
and useful material. A page can appear under How-to guides even when its source
file remains in `tutorials/`.

| Reader's need | DexScale source location |
| --- | --- |
| First successful distributed task | `getting-started/` |
| Guided practice after the first run | The existing `tutorials/` walkthrough |
| A procedure or configuration decision | `guides/` or an existing `tutorials/` page |
| Explanation of runtime behavior and ownership | `concepts/` or the current detailed design guide |
| Fields, commands, metrics and contracts | `reference/` and generated references |
| Maintainer workflow | `development/` |

Add a DexScale page to the appropriate hidden `toctree` in
`docs/scale-index.md`. Add DexRL pages and their navigation in the DexRL
repository. `docs/index.md` owns this site's landing page and framework
overview pages. The staging script maps existing source paths into the website's
manual URLs; keep repository-relative links in authored DexScale guides.
Explicit cross-manual links use `/dex-rl/page.md`, `/dex-scale/page.md` or
`/overview/page.md`. DexRL targets become external links under `DEX_RL_DOCS_URL`;
DexScale and overview targets remain relative to this site's deployment prefix.

Link to source files for implementation details, and keep runnable commands
explicit about their working directory, interpreter, hardware and required assets.
For a tutorial, include the result the reader will build, prerequisites, an
explanation of the relevant source/configuration, numbered steps, observable
completion checks and a next step. State whether an example is a setup check or
a learning experiment. Link to a shipped configuration instead of maintaining a
second copy that can drift; use a small excerpt only to explain a setting.

Configure the site in `docs/conf.py`. Keep visual adjustments in
`docs/assets/stylesheets/theme.css` and the sidebar templates in `docs/_templates/`.
Use native MyST admonitions, `literalinclude` for runnable source examples, and
`sphinx-design` cards or dropdowns when they help navigation.

Audit logs and historical proposals remain in the repository and are excluded
from publication. Current validation reports are included and labeled with their
scope. Do not turn a proposal or historical reward into a current guarantee.

## Release to GitHub Pages

The repository includes a [GitHub Pages workflow](../../.github/workflows/docs-pages.yml).
Once this repository is released on GitHub, it can host its own documentation at
`https://nvlabs.github.io/DexScale/`, or at the custom domain configured for
that repository. The workflow obtains the actual
site URL from GitHub Pages. DexRL publishes from its own repository and workflow.

### One-time repository setup

1. Copy the documentation sources, workflow and **Git LFS objects** to the public
   repository. A Git mirror alone does not transfer LFS payloads. Verify that a
   fresh GitHub checkout can download `docs/assets/media/*.mp4`.
2. In **Settings → Pages → Build and deployment**, select **GitHub Actions**.
3. In **Settings → Secrets and variables → Actions → Variables**, set
   `DEX_DOCS_URL` and `DEX_RL_DOCS_URL` to the final public
   roots of those websites, including their repository prefixes. The workflow
   requires both values before building.
4. Configure the **github-pages** environment's deployment branches and tags to
   allow your release tags, such as `v*`, and any branch used for manual
   publication. Release workflows run from tags; a default-branch-only rule
   would block them. Retain any reviewer requirements your repository uses.
5. Include the workflow on the default branch and in the release tag. Publish a
   stable GitHub release, or use **Actions → Publish documentation → Run workflow**
   and select the revision to publish.

The `release: released` event publishes the tagged revision when a stable release
is published or a prerelease is promoted to stable. Drafts and prereleases do not
publish automatically. A manual run publishes its selected
ref and can intentionally replace the current site. Each successful deployment
replaces this repository's website; the workflow does not create a version archive.
Deployment runs are serialized without canceling an active publication.

The build checks out its own LFS media, installs only documentation dependencies,
runs `make docs-check` and uploads `site/`. The deployment job publishes that
artifact through GitHub Pages, with write permissions restricted to deployment.
No personal access token, simulator or external hosting service is needed.
The workflow's deployment URL is the address to share and set as the repository's
website in **About**.

### URLs and source links

| Build setting | GitHub release value |
| --- | --- |
| `DOCS_SITE_URL` | Pages' reported base URL, including a project prefix or custom domain |
| `DOCS_REPOSITORY_URL` | The actual GitHub server and repository from the workflow context |
| `DOCS_REPOSITORY_PROVIDER` | `github`, selecting GitHub source links and the repository button |
| `DOCS_SOURCE_REF` | The checked-out release commit SHA |
| `DEX_RL_DOCS_URL` | The configured companion manual's public base URL |
| `DEX_DOCS_URL` | The Dex manual's public base URL |

Local builds require the explicit destinations above. Set the repository URL
and provider together when building for another source host; every companion
URL must also be explicit or the build fails naming the missing variable. Source links and
the homepage's repository actions follow these settings; runnable code examples
and media provenance remain literal.

For the platform setup, see GitHub's [publishing-source guide](https://docs.github.com/en/pages/getting-started-with-github-pages/configuring-a-publishing-source-for-your-github-pages-site)
and [custom Pages workflows](https://docs.github.com/en/pages/getting-started-with-github-pages/using-custom-workflows-with-github-pages).

## Use another static host

Build with the final URL, then upload the contents of `site/` to your chosen
static host:

```bash
DOCS_SITE_URL=https://docs.example.org/dex-scale/ make docs-check DOCS_PYTHON=python
```

The example domain is a placeholder. No application server, GPU or database is
needed for the generated HTML. Relative site links support a subpath deployment;
verify search, the first-run download and the explorer at the final prefix.
See [Sphinx configuration](https://www.sphinx-doc.org/en/master/usage/configuration.html#confval-html_baseurl)
for canonical URL behavior.
