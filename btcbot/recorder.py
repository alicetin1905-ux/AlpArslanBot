"""Data recorder: keep history that exchanges only serve for a short time.

Binance keeps open interest and long/short ratios for 30 days, OKX serves only
the most recent liquidations. Recording them every hour builds your own archive,
so backtests can go back further than 30 days and can include realized liquidations.

Runs automatically inside `python -m btcbot run` (every recorder.interval_minutes),
or on its own with `python -m btcbot record`.
Files: <recorder.dir>/<series>.csv
"""
from __future__ import annotations

import logging
import time
from pathlib import Path

import pandas as pd

log = logging.getLogger(__name__)


def series_path(cfg_or_dir, name: str) -> Path:
    d = cfg_or_dir if isinstance(cfg_or_dir, (str, Path)) else \
        (cfg_or_dir.get("recorder") or {}).get("dir", "data/history")
    return Path(d) / f"{name}.csv"


def append_series(path: Path, df: pd.DataFrame, keys: list[str]) -> int:
    """Merge `df` into the CSV at `path` (dedupe on keys). Returns the number of new rows."""
    if df is None or df.empty:
        return 0
    path.parent.mkdir(parents=True, exist_ok=True)
    old = pd.read_csv(path) if path.exists() else None
    before = 0 if old is None else len(old)
    merged = df if old is None else pd.concat([old, df], ignore_index=True)
    merged = merged.drop_duplicates(keys, keep="last").sort_values(keys[0]).reset_index(drop=True)
    tmp = path.with_suffix(".tmp")
    merged.to_csv(tmp, index=False)
    tmp.replace(path)
    return len(merged) - before


def load_series(cfg_or_dir, name: str) -> pd.DataFrame | None:
    path = series_path(cfg_or_dir, name)
    if not path.exists():
        return None
    try:
        df = pd.read_csv(path)
    except (OSError, ValueError):
        return None
    return df if len(df) else None


def _numeric(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in out.columns:
        if col != "symbol":
            out[col] = pd.to_numeric(out[col], errors="coerce")
    if "symbol" in out.columns:
        out = out.drop(columns=["symbol"])
    return out


def record_once(cfg: dict, hub=None) -> dict[str, int]:
    """Fetch the latest windows and append them. Returns new rows per series."""
    from .data.exchanges import BybitPerp, OkxPerp
    from .data.binance import BinanceFuturesData

    sym = cfg["symbol"]
    market = getattr(hub, "market", None) or BinanceFuturesData(cfg["binance"]["base_url"],
                                                                 timeout=cfg["binance"]["timeout"])
    added: dict[str, int] = {}

    def save(name, fetch, keys):
        try:
            added[name] = append_series(series_path(cfg, name), fetch(), keys)
        except Exception as exc:
            log.warning("recorder %s mislukt: %s", name, exc)
            added[name] = -1

    for period in ("5m", "1h"):
        save(f"oi_{period}", lambda p=period: _numeric(market.open_interest_hist(sym, p, limit=500)), ["timestamp"])
    save("global_ls_1h", lambda: _numeric(market.global_long_short_ratio(sym, "1h", limit=500)), ["timestamp"])
    save("top_ls_1h", lambda: _numeric(market.top_trader_position_ratio(sym, "1h", limit=500)), ["timestamp"])

    src = cfg.get("sources", {}) or {}
    timeout = cfg["binance"]["timeout"]
    if (src.get("okx") or {}).get("enabled", True):
        okx = OkxPerp(timeout=timeout)
        save("okx_oi_1h", lambda: okx.open_interest_hist("1h", 100), ["timestamp"])
        last = load_series(cfg, "okx_liquidations")
        since = int(last["ts"].max()) - 60_000 if last is not None else int(time.time() * 1000) - 6 * 3_600_000
        save("okx_liquidations", lambda: pd.DataFrame(okx.liquidations(since, max_pages=10)),
             ["ts", "side", "price", "btc"])
    if (src.get("bybit") or {}).get("enabled", True):
        bybit = BybitPerp(symbol=sym, timeout=timeout)
        save("bybit_oi_1h", lambda: bybit.open_interest_hist("1h", 200), ["timestamp"])
    log.info("recorder: %s", ", ".join(f"{k} +{v}" if v >= 0 else f"{k} mislukt" for k, v in added.items()))
    return added


def coverage(cfg: dict) -> dict[str, dict]:
    """First/last timestamp and row count of every recorded series."""
    d = Path((cfg.get("recorder") or {}).get("dir", "data/history"))
    out = {}
    for path in sorted(d.glob("*.csv")):
        df = load_series(d, path.stem)
        if df is None:
            continue
        col = "timestamp" if "timestamp" in df.columns else "ts"
        out[path.stem] = {"rows": len(df), "from": int(df[col].min()), "to": int(df[col].max())}
    return out


def record_forever(cfg: dict, interval_minutes: float = 60) -> None:
    while True:
        try:
            record_once(cfg)
        except Exception:
            log.exception("recorder-ronde mislukt")
        time.sleep(interval_minutes * 60)
