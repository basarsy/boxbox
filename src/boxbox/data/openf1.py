"""Small cached, rate-limited client for the OpenF1 API and MultiViewer circuit data."""
import hashlib
import json
import logging
import os
import time
from pathlib import Path

import httpx

from boxbox.data.store import RaceKey

log = logging.getLogger("boxbox")
BASE = "https://api.openf1.org/v1/"
MULTIVIEWER = "https://api.multiviewer.app/api/v1/circuits/"
DEFAULT_CACHE = Path("data/openf1_cache")


class OpenF1Client:
    # OpenF1's free tier allows ~30 requests/minute; pacing just under that avoids
    # bursting into 429s and their 60 s Retry-After penalties.
    def __init__(self, cache_dir: Path = DEFAULT_CACHE, min_interval_s: float = 2.1,
                 max_retries: int = 5, transport: httpx.BaseTransport | None = None,
                 sleep=time.sleep):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.min_interval_s = min_interval_s
        self.max_retries = max_retries
        self._sleep = sleep
        self._last = 0.0
        self._http = httpx.Client(headers={"User-Agent": "boxbox"}, timeout=120,
                                  transport=transport, follow_redirects=True)

    def _fetch(self, url: str):
        path = self.cache_dir / (hashlib.sha1(url.encode()).hexdigest() + ".json")
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
        for attempt in range(self.max_retries + 1):
            wait = self.min_interval_s - (time.monotonic() - self._last)
            if wait > 0:
                self._sleep(wait)
            self._last = time.monotonic()
            try:
                r = self._http.get(url)
            except httpx.TransportError as e:
                if attempt == self.max_retries:
                    raise
                log.warning("openf1 transport error %s, retrying", e)
                self._sleep(min(2 ** attempt, 30))
                continue
            if r.status_code == 404:
                data = []
            elif r.status_code == 429 or r.status_code >= 500:
                if attempt == self.max_retries:
                    r.raise_for_status()
                try:
                    delay = float(r.headers.get("Retry-After", ""))
                except ValueError:
                    delay = min(2 ** attempt, 30)
                log.info("openf1 %s, sleeping %.1fs", r.status_code, delay)
                self._sleep(delay)
                continue
            else:
                r.raise_for_status()
                data = r.json()
            if isinstance(data, dict) and data.get("detail") == "No results found.":
                data = []
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(data), encoding="utf-8")
            os.replace(tmp, path)
            return data
        raise RuntimeError("unreachable")

    def get(self, endpoint: str, params: dict[str, str | int]) -> list[dict]:
        url = str(httpx.URL(BASE + endpoint, params=params))
        return self._fetch(url)

    def circuit(self, circuit_key: int, year: int) -> dict:
        data = self._fetch(f"{MULTIVIEWER}{circuit_key}/{year}")
        return data if isinstance(data, dict) else {}


def find_session(client: OpenF1Client, key: RaceKey, session_name: str) -> dict | None:
    meetings = client.get("meetings", {"year": key.season})
    meetings = sorted((m for m in meetings if "testing" not in m["meeting_name"].lower()),
                      key=lambda m: m["date_start"])
    if not 1 <= key.round <= len(meetings):
        return None
    mk = meetings[key.round - 1]["meeting_key"]
    for s in client.get("sessions", {"meeting_key": mk, "session_name": session_name}):
        if s["session_name"] == session_name:
            return None if s.get("is_cancelled") else s
    return None
