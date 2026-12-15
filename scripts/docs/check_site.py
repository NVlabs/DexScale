#!/usr/bin/env python3
"""Exercise a served documentation build in Chrome, without external requests.

Requires Playwright in the invoking environment and its Chromium browser. Start
the docs server first; this check never starts simulation or training processes.
Screenshots and a machine-readable report are written to .docs-build/review/.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from urllib.parse import urljoin, urlparse

from build_site import dex_rl_docs_url, site_urls
from playwright.sync_api import BrowserContext, Page, Route, expect, sync_playwright

ROOT = Path(__file__).resolve().parents[2]
REVIEW = ROOT / ".docs-build/review"


def screenshot(page: Page, name: str, *, full_page: bool = True) -> None:
    page.screenshot(path=str(REVIEW / f"{name}.png"), full_page=full_page)


def no_overflow(page: Page) -> None:
    geometry = page.evaluate("""() => ({
        viewport: window.innerWidth,
        document: document.documentElement.scrollWidth,
        body: document.body.scrollWidth
    })""")
    assert max(geometry["document"], geometry["body"]) <= geometry["viewport"] + 1, (
        f"Horizontal page overflow at {page.url}: {geometry}"
    )


def go(page: Page, base: str, path: str = "") -> None:
    response = page.goto(urljoin(base, path), wait_until="networkidle")
    assert response is not None and response.ok, f"Page unavailable: {page.url}"
    expect(page.locator(".bd-article h1").first).to_be_visible()


def theme(page: Page, desired: str) -> None:
    for _ in range(3):
        if page.locator("html").get_attribute("data-theme") == desired:
            return
        page.get_by_role("button", name="light/dark", exact=True).click()
    expect(page.locator("html")).to_have_attribute("data-theme", desired)


def check_images(page: Page) -> None:
    missing = page.locator("img").evaluate_all("""images => images
        .filter(image => !image.complete || image.naturalWidth === 0)
        .map(image => image.src)""")
    assert not missing, f"Broken images: {missing}"
    assert page.locator(".bd-article img[alt]:not([alt=''])").count() > 0


def check_diagram(page: Page, name: str) -> None:
    expand = page.get_by_role("button", name="Expand diagram:").first
    expand.click()
    dialog = page.get_by_role("dialog")
    expect(dialog).to_be_visible()
    expect(dialog.locator("img")).to_be_visible()
    assert dialog.get_attribute("aria-label"), "Expanded diagram needs a descriptive label"
    expect(dialog.get_by_role("button", name="Close")).to_be_focused()
    screenshot(page, f"{name}-diagram", full_page=False)
    page.keyboard.press("Escape")
    expect(dialog).to_have_count(0)
    expect(expand).to_be_focused()
    expand.click()
    page.get_by_role("dialog").get_by_role("button", name="Close").click()
    expect(page.get_by_role("dialog")).to_have_count(0)
    expect(expand).to_be_focused()


def check_video(page: Page) -> dict[str, object]:
    overview = page.locator("#dex-overview")
    chapters = page.locator("[data-video-chapter]")
    assert chapters.count() >= 3, "Overview needs working chapter navigation"
    for index in range(chapters.count()):
        button = chapters.nth(index)
        target = float(button.get_attribute("data-video-chapter"))
        button.click()
        page.wait_for_function(
            """target => {
            const video = document.getElementById('dex-overview');
            return !video.paused && !video.seeking && video.readyState >= 2
                && video.currentTime >= target && video.currentTime < target + 5;
        }""",
            arg=target,
        )
    # The finalized film includes its own on-screen text. A second caption
    # overlay would duplicate those titles and obscure the footage.
    expect(overview.locator("track[default]")).to_have_count(0)
    expect(page.locator(".dex-transcript summary")).to_be_visible()
    details = overview.evaluate("""video => ({
        duration: video.duration,
        default_caption_tracks: video.querySelectorAll('track[default]').length,
        chapters: document.querySelectorAll('[data-video-chapter]').length
    })""")
    last_chapter = max(float(button.get_attribute("data-video-chapter")) for button in chapters.all())
    assert details["duration"] > last_chapter, "All chapter timestamps must fit the overview"
    screenshot(page, "overview-playing", full_page=False)

    hero = page.locator(".dex-hero video")
    hero.evaluate("video => video.play()")
    page.wait_for_function("""() => {
        const hero = document.querySelector('.dex-hero video');
        return !hero.paused && hero.readyState >= 2
            && document.getElementById('dex-overview').paused;
    }""")
    chapters.first.click()
    page.wait_for_function("""() => {
        const videos = Array.from(document.querySelectorAll('video'));
        return videos.filter(video => !video.paused).length === 1
            && !document.getElementById('dex-overview').paused;
    }""")
    page.locator("video").evaluate_all("videos => videos.forEach(video => video.pause())")
    return details


def check_mobile(context: BrowserContext, base: str, width: int) -> None:
    page = context.new_page()
    page.set_viewport_size({"width": width, "height": 844})
    try:
        for path, name in (
            ("", "home"),
            ("overview/architecture/", "architecture"),
            ("dex-scale/guides/agent-workflows/", "agent-workflows"),
            ("dex-scale/", "dex-scale-manual"),
            ("dex-scale/getting-started/first-run/", "first-run"),
            ("dex-scale/guides/physics-cameras/", "physics-media"),
            ("dex-scale/tutorials/11_dashboards/", "dashboard-media"),
            ("overview/learning-path/", "learning-path"),
            ("overview/installation/", "stack-installation"),
            ("overview/cheat-sheets/", "cheat-sheets"),
            ("dex-scale/reference/cheat-sheet/", "dex-scale-cheat-sheet"),
            ("dex-scale/tutorials/README/", "dex-scale-tutorials"),
            ("dex-scale/tutorials/02_first_training_ant/", "ant-tutorial"),
            ("dex-scale/tutorials/03_playing_policies/", "evaluation-tutorial"),
        ):
            go(page, base, path)
            no_overflow(page)
            screenshot(page, f"{name}-mobile-{width}")
            if name == "home":
                check_diagram(page, f"home-mobile-{width}")
                no_overflow(page)
        go(page, base)
        page.get_by_role("button", name="Toggle primary sidebar", exact=True).click()
        sidebar = page.locator(".bd-sidebar-primary")
        expect(sidebar).to_be_in_viewport()
        screenshot(page, f"navigation-mobile-{width}", full_page=False)
        related = sidebar.get_by_role("navigation", name="Related documentation")
        expect(related.get_by_role("link", name="DexRL documentation")).to_have_attribute("href", dex_rl_docs_url())
        sidebar.get_by_role("link", name="DexScale manual", exact=True).click()
        expect(page).to_have_url(urljoin(base, "dex-scale/"))
        expect(page.locator(".bd-article h1")).to_be_visible()
        no_overflow(page)
    finally:
        page.close()


def check_manuals(page: Page, base: str) -> dict[str, int]:
    """The local manual owns navigation; related documentation points to a separate site."""
    go(page, base, "dex-scale/")
    navigation = page.get_by_role("navigation", name="This manual", exact=True)
    expect(navigation).to_be_visible()
    for section in ("Get started", "Tutorials", "How-to guides", "Concepts", "Reference"):
        expect(navigation.get_by_text(section, exact=True)).to_be_visible()
    destinations = navigation.locator("a[href]").evaluate_all("links => links.map(link => link.href)")
    assert destinations and all(url.startswith(urljoin(base, "dex-scale/")) for url in destinations), destinations
    expect(page.locator(".dex-manuals")).to_have_count(0)
    related = page.get_by_role("navigation", name="Related documentation")
    for name, url in (("Dex documentation", site_urls()["dex"]), ("DexRL documentation", dex_rl_docs_url())):
        companion = related.get_by_role("link", name=name)
        expect(companion.get_by_text("Separate website", exact=True)).to_be_visible()
        expect(companion).to_have_attribute("href", url)
        assert not url.startswith(base), f"{name} must be hosted separately from this manual"

    go(page, base, "getting-started/first-run/#prerequisites")
    expect(page).to_have_url(urljoin(base, "dex-scale/getting-started/first-run/#prerequisites"))
    return {"dex-scale": len(destinations)}


def check_document_media(page: Page, base: str) -> dict[str, int]:
    """Media is visible in the manuals and plays from deployment-relative assets."""
    counts = {}
    for path, expected in (("dex-scale/", 2), ("dex-scale/guides/physics-cameras/", 2)):
        go(page, base, path)
        videos = page.locator(".dex-manual-showcase video")
        expect(videos).to_have_count(expected)
        videos.first.scroll_into_view_if_needed()
        expect(videos.first).to_be_in_viewport()
        assert page.locator("video[autoplay], video:not([preload='none'])").count() == 0
        assert videos.evaluate_all("nodes => nodes.every(video => video.readyState === 0)")
        sources = videos.evaluate_all(
            "nodes => nodes.flatMap(video => [video.poster, video.querySelector('source').src])"
        )
        assert all(url.startswith(base) for url in sources), sources
        counts[path] = expected
        screenshot(page, path.strip("/").replace("/", "-") + "-media-viewport", full_page=False)
        for index in range(expected):
            video = videos.nth(index)
            video.evaluate("video => video.play()")
            page.wait_for_function(
                "index => { const video = document.querySelectorAll('.dex-manual-showcase video')[index]; "
                "return video.readyState >= 2 && !video.paused && video.currentTime > 0; }",
                arg=index,
            )
            assert page.locator("video").evaluate_all("nodes => nodes.filter(video => !video.paused).length") == 1
        videos.last.evaluate("video => video.pause()")

    go(page, base, "dex-scale/tutorials/11_dashboards/")
    check_images(page)
    expand = page.get_by_role("button", name="Expand image:").first
    expand.click()
    expect(page.get_by_role("dialog")).to_be_visible()
    expect(page.get_by_role("dialog").get_by_role("button", name="Close")).to_be_focused()
    page.keyboard.press("Escape")
    expect(expand).to_be_focused()
    return counts


def check_manual_organization(page: Page, base: str) -> dict[str, list[str]]:
    """Manual roots, page contents and keyboard navigation share one organization."""
    original_viewport = page.viewport_size
    page.set_viewport_size({"width": 1440, "height": 1000})
    groups = {
        "dex-scale": [
            "Get started",
            "Tutorials",
            "How-to guides",
            "Concepts",
            "Deployment",
            "Reference",
            "Development",
        ],
    }
    try:
        for manual, expected in groups.items():
            go(page, base, f"{manual}/")
            sections = page.locator(".bd-article > section > section.dex-doc-section")
            headings = sections.locator("h2").evaluate_all(
                "nodes => nodes.map(node => node.firstChild.textContent.trim())"
            )
            assert headings == expected, (manual, headings)
            navigation = page.get_by_role("navigation", name="This manual", exact=True)
            summaries = navigation.locator(".dex-nav-summary")
            assert summaries.all_text_contents() == expected
            for summary in summaries.all():
                expect(summary).to_be_in_viewport()
            expect(navigation.locator("details[open] > summary")).to_have_text(["Get started"])
            page_toc = page.locator(".bd-sidebar-secondary .toc-entry > a")
            assert page_toc.all_text_contents()[: len(expected)] == expected
            assert page.locator(".dex-manual-media").bounding_box()["y"] < sections.first.bounding_box()["y"]
            expect(
                page.locator(".dex-manual-intro").get_by_role("link", name="Run your first experiment")
            ).to_be_in_viewport()
            tutorial = navigation.locator("details").filter(has=page.get_by_text("Tutorials", exact=True))
            summary = tutorial.locator("summary")
            summary.focus()
            page.keyboard.press("Enter")
            expect(tutorial).to_have_attribute("open", "")
            expect(tutorial.locator("a").first).to_be_visible()
            page.keyboard.press("Space")
            expect(tutorial).not_to_have_attribute("open", "")
            screenshot(page, f"{manual}-organization", full_page=False)
            no_overflow(page)

        for path, section in (
            ("dex-scale/tutorials/03_playing_policies/", "Tutorials"),
            ("dex-scale/tutorials/11_dashboards/", "How-to guides"),
            ("dex-scale/reference/cheat-sheet/", "Reference"),
        ):
            go(page, base, path)
            expect(page.locator(".bd-docs-nav details[open] > summary")).to_have_text([section])
    finally:
        if original_viewport:
            page.set_viewport_size(original_viewport)
    return groups


def check_learning_path(page: Page, base: str) -> None:
    """The learning path links local guides and the independently published DexRL manual."""
    for path in (
        "overview/learning-path/",
        "overview/installation/",
        "overview/cheat-sheets/",
        "dex-scale/tutorials/README/",
        "dex-scale/reference/cheat-sheet/",
    ):
        go(page, base, path)
        no_overflow(page)
        if path == "overview/learning-path/":
            check_images(page)
            check_diagram(page, path.strip("/").replace("/", "-"))
        screenshot(page, path.strip("/").replace("/", "-") + "-desktop")

    go(page, base, "overview/cheat-sheets/")
    for manual, target in (
        ("DexRL", dex_rl_docs_url("cheat-sheet/")),
        ("DexScale", urljoin(base, "dex-scale/reference/cheat-sheet/")),
    ):
        links = page.locator(".bd-article a[href]")
        matching = links.evaluate_all("(nodes, target) => nodes.filter(a => a.href === target).length", target)
        assert matching, f"Missing {manual} cheat-sheet card"
    for manual, routes in (("dex-scale", ("tutorials/README/", "reference/cheat-sheet/")),):
        go(page, base, f"{manual}/")
        links = page.get_by_role("navigation", name="This manual", exact=True).locator("a[href]")
        targets = links.evaluate_all("nodes => nodes.map(a => a.href)")
        for route in routes:
            assert urljoin(base, f"{manual}/{route}") in targets, (manual, route)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000/", help="Served docs root, including any path prefix.")
    parser.add_argument("--browser", help="Override Playwright's Chromium with an installed Chrome executable.")
    args = parser.parse_args()
    base = args.url.rstrip("/") + "/"
    origin = urlparse(base).netloc
    REVIEW.mkdir(parents=True, exist_ok=True)
    external: list[str] = []
    errors: list[str] = []
    bad_responses: list[str] = []
    media_requests: list[str] = []
    report: dict[str, object] = {"url": base, "browser": args.browser, "passed": False}

    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(
            executable_path=args.browser, headless=True, args=["--disable-background-networking"]
        )
        context = browser.new_context(
            viewport={"width": 1600, "height": 1100},
            color_scheme="light",
            reduced_motion="reduce",
            service_workers="block",
        )

        def route_request(route: Route) -> None:
            url = route.request.url
            if urlparse(url).scheme in {"http", "https"} and urlparse(url).netloc != origin:
                external.append(url)
                route.abort()
            else:
                if urlparse(url).path.endswith(".mp4"):
                    media_requests.append(url)
                route.continue_()

        context.route("**/*", route_request)
        context.on("page", lambda page: page.on("pageerror", lambda error: errors.append(str(error))))
        context.on(
            "response",
            lambda response: (
                bad_responses.append(f"{response.status}: {response.url}") if response.status >= 400 else None
            ),
        )
        page = context.new_page()
        try:
            go(page, base)
            check_images(page)
            no_overflow(page)
            assert page.locator("video").count() >= 4, "Home should include the overview and robot demonstrations"
            assert page.locator("video:not([preload='none']), video[autoplay]").count() == 0
            media = page.locator("video").evaluate_all("""videos => videos.flatMap(video => [
                video.poster, ...Array.from(video.querySelectorAll('source'), source => source.src)
            ])""")
            assert all(url.startswith(base) for url in media), f"Media must be served with the docs: {media}"
            assert not media_requests, f"Video fetched before user playback: {media_requests}"
            assert page.locator("video").evaluate_all("videos => videos.every(video => video.readyState === 0)")
            screenshot(page, "home-viewport", full_page=False)
            screenshot(page, "home-desktop")
            theme(page, "dark")
            screenshot(page, "home-dark")
            theme(page, "light")
            check_diagram(page, "home")
            report["overview"] = check_video(page)

            page.locator(".dex-hero").get_by_role("link", name="Start here", exact=True).click()
            expect(page).to_have_url(urljoin(base, "overview/learning-path/"))
            expect(page.locator(".bd-article h1")).to_be_visible()
            screenshot(page, "learning-path-desktop")
            report["manuals"] = check_manuals(page, base)
            report["manual_organization"] = check_manual_organization(page, base)
            report["document_media"] = check_document_media(page, base)
            check_learning_path(page, base)
            report["learning_path"] = "local guides and external DexRL manual links passed"
            for path, name in (
                ("overview/architecture/", "architecture"),
                ("dex-scale/guides/agent-workflows/", "agent-workflows"),
                ("dex-scale/", "dex-scale-manual"),
            ):
                go(page, base, path)
                no_overflow(page)
                screenshot(page, f"{name}-desktop")
                if name == "architecture":
                    check_images(page)
                    check_diagram(page, "architecture")

            page.keyboard.press("Control+k")
            search = page.locator("#search-input")
            expect(search).to_be_visible()
            search.fill("persistent")
            search.press("Enter")
            result = page.locator("#search-results li a").first
            expect(result).to_be_visible(timeout=20_000)
            screenshot(page, "search-desktop")
            result.click()
            expect(page.locator(".bd-article h1").first).to_be_visible()
            assert page.url.startswith(base)

            for width in (390, 320):
                check_mobile(context, base, width)

            assert not errors, f"Browser JavaScript errors: {errors}"
            assert not bad_responses, f"Unavailable resources: {bad_responses}"
            assert not external, f"Unexpected external requests (blocked): {external}"
            report["passed"] = True
        finally:
            report.update(
                {
                    "page_errors": errors,
                    "bad_responses": bad_responses,
                    "external_requests": external,
                    "media_requests_after_playback": sorted(set(media_requests)),
                }
            )
            (REVIEW / "report.json").write_text(json.dumps(report, indent=2) + "\n")
            browser.close()

    print(f"Docs browser checks passed; screenshots and report: {REVIEW}")


if __name__ == "__main__":
    main()
