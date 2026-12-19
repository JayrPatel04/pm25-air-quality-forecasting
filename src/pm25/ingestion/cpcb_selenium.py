"""CPCB CCR portal collector (Selenium).

The CPCB Central Control Room dashboard has no public API: data is downloaded through an Angular
"advanced search" form (state, city, station, parameters, averaging period, date range) protected by a
captcha. This collector automates everything except the captcha:

1. opens the portal in a visible Chrome window and waits while you solve the captcha once
2. for every station and every date window (the portal caps the range per request) it fills the
   form, submits, clicks the Excel/CSV export and waits for the download to finish
3. moves each file into ``data/raw/<source_id>/`` and returns a manifest entry

Selectors live in ``configs/cpcb_selectors.yaml`` because the portal markup changes from time to time;
if a step times out, update the selector there rather than the code. Chunking and download detection
are pure functions with unit tests (tests/test_ingestion.py).
"""

from __future__ import annotations

import shutil
import time
from datetime import date, timedelta
from pathlib import Path

import yaml

from pm25.etl.schema import RawFile, SourceEntry, StationMeta
from pm25.utils.io import get_logger

log = get_logger("pm25.ingestion.cpcb")


def date_windows(start: date, end: date, max_days: int) -> list[tuple[date, date]]:
    """Split [start, end] into consecutive inclusive windows of at most ``max_days`` days."""
    out, cur = [], start
    while cur <= end:
        stop = min(cur + timedelta(days=max_days - 1), end)
        out.append((cur, stop))
        cur = stop + timedelta(days=1)
    return out


def wait_for_download(folder: Path, before: set[str], timeout_s: float = 180, poll_s: float = 1.0) -> Path:
    """Return the new completed file in ``folder`` (ignores Chrome's .crdownload / .tmp partials)."""
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        new = [
            p
            for p in folder.iterdir()
            if p.name not in before and not p.name.endswith((".crdownload", ".tmp"))
        ]
        partial = [p for p in folder.iterdir() if p.name.endswith(".crdownload")]
        if new and not partial:
            return max(new, key=lambda p: p.stat().st_mtime)
        time.sleep(poll_s)
    raise TimeoutError(f"no completed download in {folder} after {timeout_s}s")


class CPCBScraper:
    def __init__(self, selectors_path: Path, download_dir: Path, headless: bool = False):
        from selenium import webdriver

        self.sel = yaml.safe_load(Path(selectors_path).read_text())
        self.download_dir = Path(download_dir).resolve()
        self.download_dir.mkdir(parents=True, exist_ok=True)
        opts = webdriver.ChromeOptions()
        if headless:
            opts.add_argument("--headless=new")
        opts.add_experimental_option(
            "prefs",
            {"download.default_directory": str(self.download_dir), "download.prompt_for_download": False},
        )
        self.driver = webdriver.Chrome(options=opts)  # Selenium Manager fetches a matching chromedriver

    # ---------------------------------------------------------------- low-level helpers
    def _wait(self, css: str, timeout: float = 30, clickable: bool = False):
        from selenium.webdriver.common.by import By
        from selenium.webdriver.support import expected_conditions as EC
        from selenium.webdriver.support.ui import WebDriverWait

        cond = EC.element_to_be_clickable if clickable else EC.presence_of_element_located
        return WebDriverWait(self.driver, timeout).until(cond((By.CSS_SELECTOR, css)))

    def _choose(self, dropdown_css: str, text: str) -> None:
        """ng-select style dropdown: open, type, pick the first matching option."""
        from selenium.webdriver.common.keys import Keys

        box = self._wait(dropdown_css, clickable=True)
        box.click()
        field = box.find_element("css selector", "input")
        field.send_keys(text)
        time.sleep(0.6)
        field.send_keys(Keys.ENTER)

    def _set_date(self, css: str, d: date) -> None:
        el = self._wait(css)
        self.driver.execute_script(
            "arguments[0].value = arguments[1]; arguments[0].dispatchEvent(new Event('input')); "
            "arguments[0].dispatchEvent(new Event('change'));",
            el,
            d.strftime(self.sel["date_format"]),
        )

    # ---------------------------------------------------------------- workflow
    def open_and_wait_for_captcha(self) -> None:
        self.driver.get(self.sel["url"])
        input("Solve the captcha in the Chrome window, then press Enter here to continue... ")

    def download(self, state: str, city: str, station: str, start: date, end: date, averaging: str) -> Path:
        s = self.sel
        self._choose(s["state_dropdown"], state)
        self._choose(s["city_dropdown"], city)
        self._choose(s["station_dropdown"], station)
        self._wait(s["select_all_parameters"], clickable=True).click()
        self._choose(s["averaging_dropdown"], averaging)
        self._set_date(s["from_date"], start)
        self._set_date(s["to_date"], end)
        self._wait(s["submit_button"], clickable=True).click()
        before = {p.name for p in self.download_dir.iterdir()}
        self._wait(s["export_button"], timeout=120, clickable=True).click()
        return wait_for_download(self.download_dir, before)

    def close(self) -> None:
        self.driver.quit()


def collect_cpcb(
    source_id: str,
    params: dict,
    start: date,
    end: date,
    raw_dir: Path,
    selectors_path: Path = Path("configs/cpcb_selectors.yaml"),
    scraper: CPCBScraper | None = None,
) -> SourceEntry:
    out = raw_dir / source_id
    out.mkdir(parents=True, exist_ok=True)
    own = scraper is None
    scraper = scraper or CPCBScraper(selectors_path, raw_dir / "_downloads")
    files = []
    try:
        if own:
            scraper.open_and_wait_for_captcha()
        for a, b in date_windows(start, end, params.get("max_days_per_request", 90)):
            for attempt in range(3):
                try:
                    tmp = scraper.download(
                        params["state"],
                        params["city"],
                        params["station"],
                        a,
                        b,
                        params.get("averaging", "15 Minutes"),
                    )
                    dest = out / f"{a:%Y%m%d}_{b:%Y%m%d}{tmp.suffix}"
                    shutil.move(str(tmp), dest)
                    files.append(RawFile(str(dest.relative_to(raw_dir))))
                    log.info("%s %s..%s -> %s", source_id, a, b, dest.name)
                    break
                except Exception as exc:  # portal hiccups are common; retry the same window
                    log.warning("%s %s..%s attempt %d failed: %s", source_id, a, b, attempt + 1, exc)
                    scraper.driver.refresh()
                    time.sleep(5)
    finally:
        if own:
            scraper.close()
    station = StationMeta(
        f"{source_id}:{params.get('station_code', 'ST01')}",
        params["station"],
        params["lat"],
        params["lon"],
        "aq",
    )
    return SourceEntry(
        source_id=source_id,
        format="cpcb_export",
        kind="aq",
        provider="CPCB CCR",
        freq_minutes=params.get("freq_minutes", 15),
        timezone="Asia/Kolkata",
        files=files,
        stations=[station],
    )
