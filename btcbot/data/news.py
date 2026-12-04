"""Crypto news headlines from public RSS/Atom feeds (no API key needed)."""
from __future__ import annotations

import html
import logging
import re
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime

import requests

log = logging.getLogger(__name__)

DEFAULT_FEEDS = [
    "https://cointelegraph.com/rss",
    "https://www.coindesk.com/arc/outboundfeeds/rss/",
    "https://decrypt.co/feed",
    "https://bitcoinmagazine.com/feed",
    "https://www.theblock.co/rss.xml",
    "https://cryptoslate.com/feed/",
]
ATOM = "{http://www.w3.org/2005/Atom}"
TAG_RE = re.compile(r"<[^>]+>")


@dataclass
class NewsItem:
    title: str
    summary: str
    published_ms: int
    source: str
    link: str = ""


def _clean(text: str | None, limit: int = 500) -> str:
    text = html.unescape(TAG_RE.sub(" ", text or ""))
    return " ".join(text.split())[:limit]


def _parse_date(value: str | None) -> int | None:
    if not value:
        return None
    value = value.strip()
    try:
        dt = parsedate_to_datetime(value)          # RSS: "Thu, 03 Dec 2026 22:27:13 +0000"
    except (TypeError, ValueError):
        try:
            dt = datetime.fromisoformat(value.replace("Z", "+00:00"))   # Atom: ISO 8601
        except ValueError:
            return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return int(dt.timestamp() * 1000)


def parse_feed(xml_text: str | bytes, source: str) -> list[NewsItem]:
    root = ET.fromstring(xml_text)
    items: list[NewsItem] = []
    for it in root.iter("item"):                      # RSS 2.0
        ts = _parse_date(it.findtext("pubDate"))
        title = _clean(it.findtext("title"), 300)
        if ts and title:
            items.append(NewsItem(title, _clean(it.findtext("description")), ts, source,
                                  (it.findtext("link") or "").strip()))
    for it in root.iter(f"{ATOM}entry"):              # Atom
        ts = _parse_date(it.findtext(f"{ATOM}published") or it.findtext(f"{ATOM}updated"))
        title = _clean(it.findtext(f"{ATOM}title"), 300)
        link_el = it.find(f"{ATOM}link")
        if ts and title:
            items.append(NewsItem(title, _clean(it.findtext(f"{ATOM}summary")), ts, source,
                                  link_el.get("href", "") if link_el is not None else ""))
    return items


class NewsData:
    def __init__(self, feeds: list[str] | None = None, timeout: float = 10, cache_ttl: float = 300,
                 session: requests.Session | None = None):
        self.feeds = feeds or DEFAULT_FEEDS
        self.timeout = timeout
        self.cache_ttl = cache_ttl
        self.session = session or requests.Session()
        self.session.headers["User-Agent"] = "Mozilla/5.0 (compatible; btcbot/0.1)"
        self._cache: tuple[float, list[NewsItem]] | None = None

    def _fetch(self, url: str) -> list[NewsItem]:
        resp = self.session.get(url, timeout=self.timeout)
        resp.raise_for_status()
        source = re.sub(r"^https?://(www\.)?", "", url).split("/")[0]
        return parse_feed(resp.content, source)

    def headlines(self) -> list[NewsItem]:
        """All headlines from all feeds, newest first. Failing feeds are skipped."""
        now = time.monotonic()
        if self._cache and now - self._cache[0] < self.cache_ttl:
            return self._cache[1]
        items: list[NewsItem] = []
        errors = []
        with ThreadPoolExecutor(max_workers=min(8, len(self.feeds))) as pool:
            for url, fut in [(u, pool.submit(self._fetch, u)) for u in self.feeds]:
                try:
                    items.extend(fut.result())
                except Exception as exc:
                    errors.append(url)
                    log.warning("Nieuwsfeed %s mislukt: %s", url, exc)
        if not items and errors:
            raise RuntimeError(f"Alle nieuwsfeeds mislukt ({len(errors)})")
        items.sort(key=lambda n: n.published_ms, reverse=True)
        self._cache = (now, items)
        return items
