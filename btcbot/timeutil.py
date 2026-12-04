"""Candle interval helpers."""
from __future__ import annotations

_UNIT_MS = {"m": 60_000, "h": 3_600_000, "d": 86_400_000, "w": 604_800_000}


def interval_ms(interval: str) -> int:
    """'5m' -> 300000, '4h' -> 14400000, '1d' -> 86400000."""
    return int(interval[:-1]) * _UNIT_MS[interval[-1]]
