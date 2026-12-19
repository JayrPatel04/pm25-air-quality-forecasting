"""Runs every collector listed in configs/sources.yaml and maintains data/raw/manifest.json.

Collectors
----------
cpcb_selenium   CPCB CCR portal (Selenium, one captcha per session)
openaq          OpenAQ v3 REST API (API key)
openmeteo       Open-Meteo archive API (no key)
files           files you downloaded by hand (state boards, municipal portals, sensor exports):
                copied from a local folder and parsed with the ``format`` you name
"""

from __future__ import annotations

import shutil
from datetime import date
from pathlib import Path

import yaml

from pm25.config import Config
from pm25.etl.schema import Manifest, RawFile, SourceEntry, StationMeta
from pm25.utils.io import get_logger

log = get_logger("pm25.collect")


def collect_files(source_id: str, spec: dict, raw_dir: Path) -> SourceEntry:
    out = raw_dir / source_id
    out.mkdir(parents=True, exist_ok=True)
    files = []
    for src in sorted(Path(spec["params"]["folder"]).expanduser().glob(spec["params"].get("pattern", "*"))):
        dest = out / src.name
        shutil.copy2(src, dest)
        files.append(RawFile(str(dest.relative_to(raw_dir)), spec["params"].get("station_id")))
    stations = [
        StationMeta(
            f"{source_id}:{s['code']}", s.get("name", s["code"]), s["lat"], s["lon"], spec.get("kind", "aq")
        )
        for s in spec["stations"]
    ]
    return SourceEntry(
        source_id=source_id,
        format=spec["params"]["format"],
        kind=spec.get("kind", "aq"),
        provider=spec.get("provider", "manual"),
        freq_minutes=spec["params"].get("freq_minutes", 60),
        timezone=spec["params"].get("timezone", "Asia/Kolkata"),
        files=files,
        stations=stations,
        unit_overrides=spec["params"].get("unit_overrides", {}),
    )


def run_collection(sources_path: Path, cfg: Config, only: list[str] | None = None) -> Manifest:
    spec = yaml.safe_load(Path(sources_path).read_text())
    start = date.fromisoformat(str(spec["date_range"]["start"]))
    end = date.fromisoformat(str(spec["date_range"]["end"]))
    raw = cfg.paths.raw
    raw.mkdir(parents=True, exist_ok=True)
    mpath = raw / "manifest.json"
    manifest = Manifest.load(mpath) if mpath.exists() else Manifest(created_by="pm25.collect")
    if "synthetic" in manifest.created_by:
        raise RuntimeError("data/raw holds demo data. Move or delete it before collecting real data.")

    cpcb_scraper = None
    for s in spec["sources"]:
        if only and s["id"] not in only:
            continue
        kind = s["collector"]
        try:
            if kind == "openaq":
                from pm25.ingestion.openaq import collect_openaq

                entry = collect_openaq(s["id"], s["params"], start, end, raw)
            elif kind == "openmeteo":
                from pm25.ingestion.openmeteo import collect_openmeteo

                entry = collect_openmeteo(s["id"], s["params"], start, end, raw)
            elif kind == "cpcb_selenium":
                from pm25.ingestion.cpcb_selenium import CPCBScraper, collect_cpcb

                if cpcb_scraper is None:  # one browser + one captcha for all CPCB stations
                    cpcb_scraper = CPCBScraper(
                        Path(spec.get("cpcb_selectors", "configs/cpcb_selectors.yaml")), raw / "_downloads"
                    )
                    cpcb_scraper.open_and_wait_for_captcha()
                entry = collect_cpcb(s["id"], s["params"], start, end, raw, scraper=cpcb_scraper)
            elif kind == "files":
                entry = collect_files(s["id"], s, raw)
            else:
                raise ValueError(f"unknown collector {kind}")
        except Exception:
            log.exception("source %s failed; continuing with the rest", s["id"])
            continue
        manifest.upsert(entry)
        manifest.save(mpath)  # save after every source so an interrupted run keeps its progress
    if cpcb_scraper is not None:
        cpcb_scraper.close()
    log.info("manifest now lists %d sources", len(manifest.sources))
    return manifest
