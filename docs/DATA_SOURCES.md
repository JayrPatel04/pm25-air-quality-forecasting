# Data sources and raw formats

## Real collection

1. Copy the example list: `cp configs/sources.example.yaml configs/sources.yaml`
2. Edit `date_range` (two full years or more) and the sources. One CPCB station = one source.
3. OpenAQ needs a free key: register at https://explore.openaq.org/register, then `export OPENAQ_API_KEY=...`
4. CPCB needs Google Chrome installed. Selenium Manager downloads a matching driver automatically.
5. Run `pm25 collect`. A Chrome window opens on the CPCB portal; solve the captcha, press Enter in the
   terminal, and the collector downloads every CPCB station in 90-day windows. Progress is saved to the
   manifest after each source, so an interrupted run can be resumed with `pm25 collect --only <ids>`.
6. Run `pm25 run-all` (without `--demo`).

If a CPCB step times out, the portal markup has changed: update the selector in `configs/cpcb_selectors.yaml`
(right-click the control in Chrome, Inspect, copy a stable selector).

## Formats the parsers understand

| Format key | Typical origin | Time | Units | Missing markers | Notes |
|---|---|---|---|---|---|
| `cpcb_export` | CPCB CCR advanced search (CSV or XLSX) | `dd-mm-YYYY HH:MM`, IST | units row under the header | `NA`, `None` | metadata preamble before the `From Date` header; 15 min or hourly |
| `openaq_json` | OpenAQ v3 `/sensors/{id}/hours` | ISO UTC | per record (`µg/m³`) | absent hours | one file per page |
| `openmeteo_json` | Open-Meteo archive | local ISO + `utc_offset_seconds` | `hourly_units` (`km/h` wind) | `null` | meteorology only |
| `board_csv` | state pollution control board exports | `dd/mm/yyyy` + `HH:MM`, IST | in header brackets, PM in `mg/m3` | `-` | `;` separator, decimal comma, several stations per file |
| `long_csv` | municipal / research networks | ISO with `+05:30` | `unit` column | empty | tidy long layout |
| `lowcost_csv` | low-cost sensor platforms | epoch seconds | none in file (manifest `unit_overrides`, temperature in degF) | empty | 10 min, duplicate re-uploads |

## Adding a new format

1. Write a function in `src/pm25/etl/parsers.py` decorated with `@register("my_format")` that returns
   `source_id, station_id, ts_utc (UTC), parameter_raw, value (string), unit_raw`.
2. Add any new parameter names or units to `src/pm25/etl/schema.py`.
3. Add a fixture-based test in `tests/test_parsers.py`.

Nothing else changes: standardisation, cleaning, storage and modelling work on the shared layout.

## Demo data

`pm25 generate-demo` writes 50 sources in all six formats (14 CPCB-style, 10 OpenAQ, 12 Open-Meteo,
6 state-board, 4 long CSV, 4 low-cost) for 10 Indian cities over two years, with realistic defects: outages,
sentinels, spikes, stuck sensors, duplicates, mixed units and time zones. PM2.5 responds to humidity and wind
through causal kernels with hours of memory, plus seasonality, diurnal cycles and persistent noise. It exists
so the whole pipeline runs anywhere in a few minutes and so CI can test it; its numbers are not the
real-data results.
