"""Agent 8 - Options positioning on Deribit (where professional traders hedge).

  * 25-delta skew = IV of a 25-delta put - IV of a 25-delta call (one expiry ~1-6 weeks out).
    Puts much richer than calls -> demand for crash protection -> bearish.
    Calls richer than puts      -> demand for upside             -> bullish.
  * Put/call ratio (24h volume): heavy put buying -> bearish.
  * DVOL (BTC implied-volatility index): a sharp rise = fear -> bearish tilt.

Deltas are computed with Black-Scholes from Deribit's mark IV (r = 0).
"""
from __future__ import annotations

import math
import re
from datetime import datetime, timezone

from ..indicators import clamp
from .base import Agent

_MONTHS = {m: i for i, m in enumerate(
    ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"], 1)}
_NAME = re.compile(r"^BTC-(\d{1,2})([A-Z]{3})(\d{2})-(\d+)-([CP])$")


def parse_instrument(name: str) -> tuple[int, float, str] | None:
    """'BTC-26MAR27-40000-C' -> (expiry_ms, strike, 'C'). Deribit expiries are at 08:00 UTC."""
    m = _NAME.match(name)
    if not m:
        return None
    day, mon, yy, strike, kind = m.groups()
    expiry = datetime(2000 + int(yy), _MONTHS[mon], int(day), 8, tzinfo=timezone.utc)
    return int(expiry.timestamp() * 1000), float(strike), kind


def _norm_cdf(x: float) -> float:
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def bs_delta(spot: float, strike: float, t_years: float, iv: float, kind: str) -> float:
    if t_years <= 0 or iv <= 0:
        return 0.0
    d1 = (math.log(spot / strike) + 0.5 * iv * iv * t_years) / (iv * math.sqrt(t_years))
    return _norm_cdf(d1) if kind == "C" else _norm_cdf(d1) - 1


def iv_at_delta(points: list[tuple[float, float]], target: float) -> float | None:
    """Linear interpolation of IV at `target` delta. points: [(delta, iv)]."""
    pts = sorted(points)
    for (d0, v0), (d1, v1) in zip(pts, pts[1:]):
        if d0 <= target <= d1 and d1 > d0:
            return v0 + (v1 - v0) * (target - d0) / (d1 - d0)
    return None


class OptionsAgent(Agent):
    name = "options"
    description = "Deribit 25-delta skew, put/call ratio, DVOL"

    def _skew(self, summaries: list[dict], now: int) -> tuple[float | None, dict]:
        min_d, max_d = float(self.params.get("min_days", 7)), float(self.params.get("max_days", 45))
        by_expiry: dict[int, list] = {}
        for s in summaries:
            p = parse_instrument(s.get("instrument_name", ""))
            if not p or not s.get("mark_iv") or not s.get("underlying_price"):
                continue
            days = (p[0] - now) / 86_400_000
            if min_d <= days <= max_d:
                by_expiry.setdefault(p[0], []).append((p, s))
        if not by_expiry:
            return None, {}
        # the expiry with the most open interest in the window (most representative)
        expiry = max(by_expiry, key=lambda e: sum(float(s.get("open_interest") or 0) for _, s in by_expiry[e]))
        t = (expiry - now) / (365 * 86_400_000)
        puts, calls = [], []
        for (exp, strike, kind), s in by_expiry[expiry]:
            iv = float(s["mark_iv"]) / 100
            delta = bs_delta(float(s["underlying_price"]), strike, t, iv, kind)
            (calls if kind == "C" else puts).append((delta, iv * 100))
        put25, call25 = iv_at_delta(puts, -0.25), iv_at_delta(calls, 0.25)
        if put25 is None or call25 is None:
            return None, {}
        return put25 - call25, {"skew_expiry_days": round(t * 365, 1), "put25_iv": round(put25, 1),
                                "call25_iv": round(call25, 1)}

    def analyze(self) -> tuple[float, dict]:
        if self.hub.options is None:
            raise RuntimeError("Deribit-bron niet geconfigureerd")
        now = self.now_ms()
        summaries = self.hub.options.book_summary()
        parts: dict[str, tuple[float, float]] = {}
        details: dict = {}

        skew, sd = self._skew(summaries, now)
        details.update(sd)
        if skew is not None:
            neutral, ref = float(self.params.get("skew_neutral", 1.5)), float(self.params.get("skew_ref", 6.0))
            parts["skew"] = (0.5, -clamp((skew - neutral) / ref))
            details["skew_25d"] = round(skew, 2)

        put_vol = sum(float(s.get("volume") or 0) for s in summaries if s.get("instrument_name", "").endswith("-P"))
        call_vol = sum(float(s.get("volume") or 0) for s in summaries if s.get("instrument_name", "").endswith("-C"))
        if put_vol + call_vol > 0 and call_vol > 0:
            pcr = put_vol / call_vol
            neutral, ref = float(self.params.get("pcr_neutral", 0.8)), float(self.params.get("pcr_ref", 0.6))
            parts["put_call"] = (0.25, -clamp((pcr - neutral) / ref))
            details["put_call_volume_ratio"] = round(pcr, 2)

        try:
            dv = self.hub.options.dvol(now - 2 * 86_400_000, now)
            if len(dv) >= 25:
                chg = float((dv["close"].iloc[-1] / dv["close"].iloc[-25] - 1) * 100)
                parts["dvol"] = (0.25, -clamp(chg / float(self.params.get("dvol_ref_pct", 15))))
                details.update({"dvol": round(float(dv["close"].iloc[-1]), 1), "dvol_24h_change_pct": round(chg, 1)})
        except Exception as exc:
            details["dvol_error"] = str(exc)[:80]

        if not parts:
            raise RuntimeError("geen bruikbare optiedata")
        total_w = sum(w for w, _ in parts.values())
        score = 100 * sum(w * v for w, v in parts.values()) / total_w
        details.update({f"{k}_part": round(100 * w * v / total_w, 1) for k, (w, v) in parts.items()})
        return score, details
