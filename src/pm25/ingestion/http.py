"""HTTP session with retries, backoff and a polite rate limit, shared by the REST collectors."""

from __future__ import annotations

import time

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


class RateLimitedSession(requests.Session):
    def __init__(self, min_interval_s: float = 0.25, retries: int = 5, headers: dict | None = None):
        super().__init__()
        retry = Retry(
            total=retries,
            backoff_factor=1.0,
            status_forcelist=(429, 500, 502, 503, 504),
            allowed_methods=("GET",),
            respect_retry_after_header=True,
        )
        self.mount("https://", HTTPAdapter(max_retries=retry))
        self.mount("http://", HTTPAdapter(max_retries=retry))
        self.headers.update({"User-Agent": "pm25-research-pipeline/1.0", **(headers or {})})
        self.min_interval_s = min_interval_s
        self._last = 0.0

    def get_json(self, url: str, params: dict | None = None, timeout: float = 60) -> dict:
        wait = self.min_interval_s - (time.monotonic() - self._last)
        if wait > 0:
            time.sleep(wait)
        resp = self.get(url, params=params, timeout=timeout)
        self._last = time.monotonic()
        resp.raise_for_status()
        return resp.json()
