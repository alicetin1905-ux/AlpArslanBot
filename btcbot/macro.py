"""Macro event filter: no new trades around high-impact US data (FOMC, CPI, NFP, ...).

Source: the free ForexFactory weekly calendar (cached on disk; it rate-limits
aggressively) plus any events you add manually in config.yaml.
"""
from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import requests

log = logging.getLogger(__name__)

FF_URL = "https://nfs.faireconomy.media/ff_calendar_thisweek.json"


@dataclass
class MacroEvent:
    title: str
    time_ms: int
    country: str = "USD"
    impact: str = "High"


def _parse_time(value: str) -> int:
    dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return int(dt.timestamp() * 1000)


class MacroCalendar:
    def __init__(self, cfg: dict | None = None, session: requests.Session | None = None):
        cfg = cfg or {}
        self.before_ms = float(cfg.get("block_before_minutes", 30)) * 60_000
        self.after_ms = float(cfg.get("block_after_minutes", 30)) * 60_000
        self.countries = set(cfg.get("countries", ["USD"]))
        self.impacts = set(cfg.get("impacts", ["High"]))
        self.use_feed = bool(cfg.get("use_forexfactory", True))
        self.cache_path = Path(cfg.get("cache_file", "state/macro_calendar.json"))
        self.refresh_s = float(cfg.get("refresh_hours", 6)) * 3600
        self.session = session or requests.Session()
        self.session.headers["User-Agent"] = "Mozilla/5.0 (compatible; btcbot/0.1)"
        self.manual = [MacroEvent(e["title"], _parse_time(e["time"]), e.get("country", "USD"),
                                  e.get("impact", "High")) for e in cfg.get("events", []) or []]
        self._events: list[MacroEvent] = []
        self._loaded_at = 0.0

    # ---------------------------------------------------------------- feed
    def _read_cache(self) -> tuple[float, list[dict]]:
        if self.cache_path.exists():
            try:
                d = json.loads(self.cache_path.read_text())
                return float(d.get("fetched_at", 0)), d.get("events", [])
            except (OSError, ValueError):
                pass
        return 0.0, []

    def _fetch_feed(self) -> list[dict]:
        fetched_at, cached = self._read_cache()
        if cached and time.time() - fetched_at < self.refresh_s:
            return cached
        try:
            resp = self.session.get(FF_URL, timeout=10)
            resp.raise_for_status()
            events = resp.json()
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            self.cache_path.write_text(json.dumps({"fetched_at": time.time(), "events": events}))
            return events
        except Exception as exc:
            log.warning("Macro-kalender ophalen mislukt (%s), cache gebruikt", exc)
            return cached

    def events(self) -> list[MacroEvent]:
        if time.monotonic() - self._loaded_at > 600 or not self._loaded_at:
            feed = []
            if self.use_feed:
                for e in self._fetch_feed():
                    try:
                        feed.append(MacroEvent(e["title"], _parse_time(e["date"]), e.get("country", ""),
                                               e.get("impact", "")))
                    except (KeyError, ValueError):
                        continue
            self._events = [e for e in feed if e.country in self.countries and e.impact in self.impacts]
            self._events += self.manual
            self._loaded_at = time.monotonic()
        return self._events

    # --------------------------------------------------------------- query
    def upcoming(self, now_ms: int, hours: float = 24) -> list[MacroEvent]:
        horizon = now_ms + hours * 3_600_000
        return sorted((e for e in self.events() if now_ms - self.after_ms <= e.time_ms <= horizon),
                      key=lambda e: e.time_ms)

    def entry_block(self, now_ms: int) -> str | None:
        for e in self.events():
            if e.time_ms - self.before_ms <= now_ms <= e.time_ms + self.after_ms:
                when = datetime.fromtimestamp(e.time_ms / 1000, tz=timezone.utc).strftime("%H:%M UTC")
                mins = (e.time_ms - now_ms) / 60_000
                rel = f"over {mins:.0f} min" if mins > 0 else f"{-mins:.0f} min geleden"
                return f"Macro-event: {e.title} ({e.country}) om {when}, {rel} - geen nieuwe trades"
        return None
