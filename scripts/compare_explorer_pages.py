"""
Renders Creek Explorer from the test fixture and compares each page, pixel by pixel, with
the approved page images. Needs playwright and its Chromium:

    pip install playwright && playwright install chromium
    python scripts/compare_explorer_pages.py --images /path/to/approved/pages

The images folder holds light/ and dark/, each with today_full.png, water_chemistry_full.png,
about_full.png and the two *_details_open_full.png. Fonts render a little differently from
one Chromium build to the next, so --reference can also point at the approved pages as HTML
(light/today.html and so on). Those get rendered in the same browser and compared too.
Screenshots and diff images go to --out.
"""

from __future__ import annotations

import argparse
import logging
import sys
import tempfile
import threading
from pathlib import Path

import numpy as np
from PIL import Image

# Run from any directory. The fixture lives under tests/
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from strawberrywatch.creek_explorer import create_app  # noqa: E402
from tests.creek_explorer import fixture  # noqa: E402

# (image name, route, reference page, open every <details>)
PAGES = (
    ("today", "/", "today", False),
    ("water_chemistry", "/water-chemistry/", "water_chemistry", False),
    ("water_chemistry_details_open", "/water-chemistry/", "water_chemistry", True),
    ("about", "/about/", "about", False),
    ("about_details_open", "/about/", "about", True),
)
# A channel off by more than this counts as a different pixel. Anti-aliasing along text
# and lines stays under it
TOLERANCE = 48
# Share of pixels allowed to differ, for the anti-aliasing that goes over TOLERANCE
ALLOWED = 0.002


def serve(app):
    from werkzeug.serving import make_server

    logging.getLogger("werkzeug").setLevel(logging.WARNING)
    server = make_server("127.0.0.1", 0, app, threaded=True)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def shoot(browser, url, dark, details_open, path):
    page = browser.new_page(viewport={"width": 1280, "height": 800})
    page.add_init_script(f"localStorage.setItem('darkMode', '{str(dark).lower()}')")
    page.goto(url)
    page.evaluate("document.fonts.ready")
    if details_open:
        page.evaluate("document.querySelectorAll('details').forEach(d => d.open = true)")
    # The dark mode button floats at the bottom of the window. A window as tall as the
    # page puts it at the bottom of the footer, where the approved images have it
    height = page.evaluate("document.documentElement.scrollHeight")
    page.set_viewport_size({"width": 1280, "height": height})
    page.screenshot(path=str(path))
    page.close()


def compare(ours, theirs, out):
    """(share of pixels that differ, height difference in px). Writes a red-on-grey diff image."""
    a = np.asarray(Image.open(ours).convert("RGB")).astype(int)
    b = np.asarray(Image.open(theirs).convert("RGB")).astype(int)
    height = min(len(a), len(b))
    differs = (np.abs(a[:height] - b[:height]) > TOLERANCE).any(axis=2)
    grey = b[:height].mean(axis=2, keepdims=True).repeat(3, axis=2)
    picture = (grey * 0.3 + 160).astype(np.uint8)
    picture[differs] = (220, 30, 30)
    Image.fromarray(picture).save(out)
    return differs.mean(), len(a) - len(b)


def report(mode, name, against, share, taller):
    ok = share < ALLOWED and taller == 0
    verdict = "ok" if ok else "CHECK"
    print(f"{mode:5} {name:29} {against:9} {share:7.3%} differ, height {taller:+d} px  {verdict}")
    return ok


def main(images, out, reference=None, executable=None):
    from playwright.sync_api import sync_playwright

    images, out = Path(images), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    failed = 0
    with tempfile.TemporaryDirectory() as folder, sync_playwright() as p:
        app = create_app(
            store=fixture.build(folder), inventory=fixture.inventory(), clock=fixture.clock
        )
        server = serve(app)
        base = f"http://127.0.0.1:{server.port}"
        browser = p.chromium.launch(executable_path=executable)
        for mode in ("light", "dark"):
            for name, route, html, details_open in PAGES:
                ours = out / f"{mode}_{name}.png"
                shoot(browser, base + route, mode == "dark", details_open, ours)
                theirs = images / mode / f"{name}_full.png"
                result = compare(ours, theirs, out / f"{mode}_{name}_diff.png")
                failed += not report(mode, name, "image", *result)
                if reference:
                    rendered = out / f"{mode}_{name}_reference.png"
                    url = (Path(reference) / mode / f"{html}.html").resolve().as_uri()
                    shoot(browser, url, mode == "dark", details_open, rendered)
                    result = compare(ours, rendered, out / f"{mode}_{name}_reference_diff.png")
                    failed += not report(mode, name, "reference", *result)
        browser.close()
        server.shutdown()
    return 1 if failed else 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--images", required=True, help="the folder holding light/ and dark/")
    parser.add_argument("--reference", help="the approved pages as HTML, in light/ and dark/")
    parser.add_argument("--out", default="explorer_compare", help="where screenshots go")
    parser.add_argument("--chromium", help="a Chromium to use in place of playwright's own")
    args = parser.parse_args()
    sys.exit(main(args.images, args.out, args.reference, args.chromium))
