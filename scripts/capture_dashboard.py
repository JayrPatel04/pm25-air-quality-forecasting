"""Refresh the dashboard screenshots used in the README (docs/images/).

pip install -e ".[docs]" && playwright install chromium
streamlit run app/streamlit_app.py --server.port 8599 &
python scripts/capture_dashboard.py
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from PIL import Image, ImageChops
from playwright.sync_api import sync_playwright

TABS = [  # (tab index, file name, viewport height)
    (0, "dashboard_map", 1300),
    (1, "dashboard_station_explorer", 1500),
    (2, "dashboard_temporal_analysis", 1500),
    (3, "dashboard_regression", 2700),
    (4, "dashboard_forecast", 1400),
    (5, "dashboard_data_pipeline", 1800),
]


def finish(raw: Image.Image, path: Path, width: int = 1600, crop_to: int | None = None) -> None:
    im = raw.convert("RGB")
    if crop_to:
        im = im.crop((0, 0, im.width, crop_to))
    else:  # trim trailing white space
        box = ImageChops.difference(im, Image.new("RGB", im.size, (255, 255, 255))).getbbox()
        if box:
            im = im.crop((0, 0, im.width, min(im.height, box[3] + 60)))
    im = im.resize((width, int(im.height * width / im.width)), Image.LANCZOS)
    im.quantize(colors=256, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE).save(path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8599")
    ap.add_argument("--out", default="docs/images")
    ap.add_argument("--chrome", default=None, help="path to a Chrome binary (default: Playwright's Chromium)")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=args.chrome, args=["--no-sandbox"])
        for idx, name, height in TABS:
            page = browser.new_page(viewport={"width": 1440, "height": height}, device_scale_factor=1.5)
            page.goto(args.url, wait_until="networkidle")
            page.wait_for_selector(".kpi", timeout=120_000)
            time.sleep(5)
            page.locator("[role='tab']").nth(idx).click()
            time.sleep(8)  # let Plotly and map tiles finish drawing
            tmp = out / f"_{name}.png"
            page.screenshot(path=str(tmp))
            raw = Image.open(tmp)
            finish(raw, out / f"{name}.png")
            if idx == 0:
                finish(raw, out / "dashboard_hero.png", crop_to=1405)
            tmp.unlink()
            page.close()
            print("saved", name)
        browser.close()


if __name__ == "__main__":
    main()
