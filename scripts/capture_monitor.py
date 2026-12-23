"""Capture paper Fig 4 from the live PILAR-2b Monitor (Brasil scope), for `bbp figures --only 4`.

    pip install playwright && playwright install chromium
    python scripts/capture_monitor.py --base-url https://<production host> [--locale en] [--area BR]

Writes data/<paper.out_dir>/monitor/{a_series,b_map,c_colophon}.png and capture.json. bbp.figures.fig_monitor
assembles them on the 132 mm canvas with panel letters.

It refuses to capture, and writes nothing, when:
* the base URL is a local host (fixtures are only ever served there);
* /map does not offer the Brasil scope (the Monitor is not in production yet);
* the release the Monitor shows is synthetic, or its commit is not the commit of data/release/manifest.json;
* either release was built from a tree with uncommitted changes (`-dirty`).

The selectors below follow the PILAR-2b frontend of feat/map-brazil (December 2026); check them against the
deployed build if a step fails.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import sys
from pathlib import Path
from urllib.parse import urlencode, urlsplit

VIEWPORT = {"width": 1600, "height": 1000}
DEVICE_SCALE = 2
LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1", "0.0.0.0"}

SEL = {
    "legend": "#bbp-legend-title",                         # BbpLegend: unit and rule of the map
    "map": ".leaflet-container",                           # react-leaflet MapContainer
    "series": 'aside:has(svg[role="img"])',                # SidePanel with SeriesChart
    "colophon": "#monitor-colophon",                       # ChecksColophon (on /monitor)
}


def fail(msg: str) -> None:
    print(f"capture_monitor: {msg}", file=sys.stderr)
    sys.exit(1)


def shown_commit(text: str, local_commit: str) -> str:
    """The commit the Monitor's colophon shows, when it is the clean commit of the local release; else stop."""
    from bbp.release import is_dirty, same_commit

    commits = re.findall(r"\b[0-9a-f]{7,40}(?:-dirty)?\b", text)
    dirty = [c for c in commits if is_dirty(c)]
    if dirty:
        fail(f"the Monitor shows a release built from uncommitted changes ({dirty[0]}): nothing captured")
    shown = next((c for c in commits if same_commit(local_commit, c)), None)
    if shown is None:
        fail(f"the Monitor's release ({commits or 'no commit shown'}) is not the local release "
             f"({local_commit}): nothing captured")
    return shown


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--base-url", required=True, help="production origin of PILAR-2b, e.g. https://example.org")
    ap.add_argument("--locale", default="en")
    ap.add_argument("--crop", default="soybean")
    ap.add_argument("--area", default=None, help="unit whose series the side panel shows (e.g. BR)")
    ap.add_argument("--year", type=int, default=None)
    ap.add_argument("--repo", default=Path(__file__).resolve().parents[1], type=Path)
    args = ap.parse_args()

    host = urlsplit(args.base_url).hostname or ""
    if host in LOCAL_HOSTS or host.endswith(".localhost") or host.endswith(".test"):
        fail(f"{host} is a local host: the paper figure is captured from production only (no fixtures)")

    sys.path.insert(0, str(args.repo / "src"))
    from bbp.config import load_config
    from bbp.paper import out_dir
    from bbp.release import current_manifest_path, is_dirty, read_current_manifest

    cfg = load_config(profile="paper")
    man = current_manifest_path(cfg.data_dir)
    manifest = read_current_manifest(cfg.data_dir)
    if manifest is None:
        fail(f"{man} not found: publish the release first (bbp run publish)")
    local_commit = manifest.get("git_commit") or ""
    if not local_commit:
        fail(f"no git_commit in {man}: publish again from a git checkout")
    if is_dirty(local_commit):
        fail(f"the local release was built from uncommitted changes ({local_commit}): commit, publish and load again")
    folder = out_dir(cfg) / "monitor"

    from playwright.sync_api import sync_playwright

    base = args.base_url.rstrip("/")
    q = {"scope": "br", "crop": args.crop, "qty": "area", "source": "pam", "level": "municipality"}
    if args.year:
        q["year"] = str(args.year)
    if args.area:
        q["area"] = args.area
    map_url = f"{base}/{args.locale}/map?{urlencode(q)}"
    shots: dict[str, bytes] = {}
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        page = browser.new_page(viewport=VIEWPORT, device_scale_factor=DEVICE_SCALE, locale=args.locale)
        page.goto(map_url, wait_until="networkidle")
        scope = page.evaluate("new URL(location.href).searchParams.get('scope')")
        has_legend = page.locator(SEL["legend"]).count() > 0
        if (scope or "").lower() != "br" or not has_legend:
            browser.close()
            fail(f"the Brasil scope is not in production at {base} (scope={scope!r}, Monitor legend "
                 f"{'present' if has_legend else 'absent'}): nothing captured")
        page.wait_for_timeout(1500)                                  # tiles and the choropleth settle

        # (b) the municipal map with its unit and rule label (the legend sits on the map)
        shots["b_map"] = page.locator(SEL["map"]).first.screenshot(animations="disabled")
        # (a) the series panel with both sources
        series = page.locator(SEL["series"]).first
        if series.count() == 0:
            browser.close()
            fail("no series panel on /map: pass --area (e.g. BR) so the side panel opens")
        shots["a_series"] = series.screenshot(animations="disabled")

        # (c) the checks colophon: /map if it carries it, else /monitor with the same view
        col = page.locator(SEL["colophon"])
        if col.count() == 0:
            mon = {k: v for k, v in q.items() if k != "scope"}
            page.goto(f"{base}/{args.locale}/monitor?{urlencode(mon)}", wait_until="networkidle")
            col = page.locator(SEL["colophon"])
            if col.count() == 0:
                browser.close()
                fail("no checks colophon on /map or /monitor")
        text = col.first.inner_text()
        if re.search(r"synthetic", text, re.I):
            browser.close()
            fail("the Monitor shows a SYNTHETIC release: nothing captured")
        shown = shown_commit(text, local_commit)
        label = next((ln.strip() for ln in text.splitlines() if "release" in ln.lower()), "")
        shots["c_colophon"] = col.first.screenshot(animations="disabled")
        browser.close()

    folder.mkdir(parents=True, exist_ok=True)
    for name, png in shots.items():
        (folder / f"{name}.png").write_bytes(png)
    meta = {"url": map_url, "release_label": label, "git_commit": shown, "local_git_commit": local_commit,
            "captured_at": dt.datetime.now().isoformat(timespec="seconds"), "viewport": VIEWPORT,
            "device_scale_factor": DEVICE_SCALE, "synthetic": False, "fixtures": False}
    (folder / "capture.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(f"capture_monitor: wrote {len(shots)} panels and capture.json to {folder}")


if __name__ == "__main__":
    main()
