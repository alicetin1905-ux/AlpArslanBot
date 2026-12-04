"""Configuration loading: YAML file merged over built-in defaults."""
from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any

import yaml

DEFAULTS: dict[str, Any] = {
    "mode": "paper",
    "symbol": "BTCUSDT",
    "loop_interval_seconds": 60,
    "binance": {"base_url": "https://fapi.binance.com", "timeout": 10},
    "decide_on_candle_close": "15m",   # beslissingen alleen op gesloten 15m-candle (None = elke ronde)
    "sync_interval": "1m",             # candles waarmee paper SL/TP-hits worden gecontroleerd
    "sources": {
        "binance_spot": {"enabled": True, "base_url": "https://data-api.binance.vision"},
        "okx": {"enabled": True},
        "bybit": {"enabled": True},
        "coinbase": {"enabled": True},
        "deribit": {"enabled": True},
    },
    "agents": {
        "trend": {"enabled": True, "threshold": 35, "weight": 1.5,
                  "timeframes": {"15m": 0.2, "1h": 0.4, "4h": 0.4}, "adx_weak": 15, "adx_strong": 30},
        "derivatives": {"enabled": True, "threshold": 30, "weight": 1.0, "period": "1h",
                        "funding_neutral": 0.0001, "funding_extreme": 0.0004, "funding_history": 90},
        "open_interest": {"enabled": True, "threshold": 30, "weight": 1.0, "period": "1h",
                          "lookback": 12, "history": 500, "price_ref_pct": 2.0, "oi_ref_pct": 3.0,
                          "flush_z": 2.0, "flush_strength": 0.7},
        "orderflow": {"enabled": True, "threshold": 30, "weight": 0.75, "interval": "5m",
                      "lookback": 24, "history": 600, "book_band_pct": 0.5, "book_ref": 0.30,
                      "book_snapshots": 5},
        "sentiment": {"enabled": True, "threshold": 30, "weight": 0.5, "mode": "contrarian",
                      "fear_greed_weight": 0.5, "fng_extremes_only": True,
                      "extreme_fear": 25, "extreme_greed": 75,
                      "news": {"enabled": True, "weight": 0.5, "lookback_hours": 24,
                               "half_life_hours": 6, "min_articles": 5, "score_ref": 0.35,
                               "cache_minutes": 5, "feeds": None,
                               "llm": {"enabled": "auto", "model": "claude-opus-5-5", "effort": "low",
                                       "batch_size": 40, "cache_file": "state/news_llm_cache.json"}}},
        "liquidations": {"enabled": True, "threshold": 30, "weight": 1.0, "period": "5m", "bars": 500,
                         "leverage_tiers": None,  # None = liquidation_map.DEFAULT_TIERS
                         "maintenance_margin": 0.004, "bin_pct": 0.25, "max_distance_pct": 6.0,
                         "decay_pct": 2.0, "imbalance_ref": 0.6, "report_clusters": 8,
                         "realized_weight": 0.35, "realized_window_min": 60, "cascade_btc": 150},
        "coinbase_premium": {"enabled": True, "threshold": 30, "weight": 0.75, "interval": "15m",
                             "trend_bars": 4},
        "options": {"enabled": True, "threshold": 30, "weight": 0.75, "min_days": 7, "max_days": 45,
                    "skew_neutral": 1.5, "skew_ref": 6.0, "pcr_neutral": 0.8, "pcr_ref": 0.6,
                    "dvol_ref_pct": 15},
    },
    "signal_filter": {"enabled": True, "smoothing_alpha": 0.4, "exit_ratio": 0.6, "confirm_cycles": 2},
    "regime": {
        "enabled": True, "adx_period": 14, "adx_trend": 25, "adx_range": 20,
        "weights": {
            "trend": {"trend": 1.3, "open_interest": 1.1, "orderflow": 1.1, "sentiment": 0.6,
                      "derivatives": 0.8, "options": 0.8},
            "range": {"trend": 0.6, "sentiment": 1.3, "derivatives": 1.2, "liquidations": 1.3,
                      "options": 1.1},
        },
        "ignore_opposing_in_trend": ["sentiment", "derivatives"],
    },
    "macro": {"enabled": True, "block_before_minutes": 30, "block_after_minutes": 30,
              "countries": ["USD"], "impacts": ["High"], "use_forexfactory": True,
              "cache_file": "state/macro_calendar.json", "refresh_hours": 6, "events": []},
    "trade_agent": {
        "min_agents_ok": 5,
        "long": {"min_votes": 3, "max_opposing": 1, "min_weighted_score": 25},
        "short": {"min_votes": 3, "max_opposing": 1, "min_weighted_score": 25},
        "veto_agents": ["trend"],
        "groups": {"momentum": ["trend", "open_interest", "orderflow", "coinbase_premium"],
                   "positioning": ["derivatives", "liquidations", "options"],
                   "sentiment": ["sentiment"]},
        "min_groups_agree": 2,
        "entry": {"mode": "limit_pullback", "pullback_atr": 0.25, "timeout_minutes": 45},
        "exit_on_opposite_votes": 3,
        "exit_weighted_score": 30,
        "cooldown_minutes": 30,
    },
    "backtest": {"days": 21, "step": "15m", "sync_interval": "5m", "oi_history": 168},
    "recorder": {"enabled": True, "interval_minutes": 60, "dir": "data/history"},
    "dashboard": {"host": "127.0.0.1", "port": 8080},
    "publish": {"enabled": False, "interval_minutes": 10, "branch": "gh-pages", "dir": ".publish", "remote": None},
    "risk": {
        "paper_starting_equity": 1000.0,
        "risk_per_trade_pct": 1.0,
        "max_leverage": 5,
        "atr_timeframe": "1h",
        "atr_period": 14,
        "stop_atr_mult": 1.5,
        "min_stop_pct": 0.4,
        "take_profit_rr": 2.0,
        "breakeven_at_r": 1.0,
        "max_daily_loss_pct": 3.0,
        "qty_step": 0.001,
        "min_qty": 0.001,
        "fee_rate": 0.0005,            # taker (market orders)
        "maker_fee_rate": 0.0002,      # limit orders (limit entry, take-profit)
        "slippage_bps": 1,             # basis-slippage
        "slippage_atr_frac": 0.03,     # + 3% van de ATR (in bps van de prijs)
        "slippage_per_million": 2,     # + 2 bps per 1 miljoen USDT positiegrootte
        "paper_funding": True,
        "max_weekly_loss_pct": 6.0,
        "partial_tp": {"enabled": True, "at_r": 1.0, "fraction": 0.5},
        "trailing_stop": {"enabled": True, "activate_at_r": 1.5, "atr_mult": 2.0, "min_step_atr": 0.1,
                          "runner_tp_rr": 4.0},
        "time_stop": {"enabled": True, "hours": 24, "min_r": 0.3},
        "sizing": {"conviction": {"enabled": True, "min_mult": 0.5, "max_mult": 1.5},
                   "loss_streak": {"after": 3, "mult": 0.5}},
        "liquidation_levels": {"enabled": True, "min_cluster_share": 0.10, "tp_front_run_pct": 0.15,
                               "tp_min_rr": 1.5, "tp_max_rr": 4.0, "sl_buffer_pct": 0.2,
                               "sl_cluster_zone_atr": 0.75, "max_stop_atr_mult": 3.0},
    },
    "live": {"demo": True, "margin_mode": "isolated"},
    "paths": {"state_file": "state/state.json", "journal_file": "logs/decisions.jsonl"},
}


def deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def load_dotenv(path: str | Path = ".env") -> None:
    """Minimal .env loader (KEY=VALUE lines); does not override existing env vars."""
    p = Path(path)
    if not p.exists():
        return
    for line in p.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def load_config(path: str | Path | None = "config.yaml") -> dict[str, Any]:
    user_cfg: dict = {}
    if path and Path(path).exists():
        user_cfg = yaml.safe_load(Path(path).read_text()) or {}
    cfg = deep_merge(DEFAULTS, user_cfg)
    if cfg["mode"] not in ("paper", "live"):
        raise ValueError(f"mode moet 'paper' of 'live' zijn, niet {cfg['mode']!r}")
    return cfg
