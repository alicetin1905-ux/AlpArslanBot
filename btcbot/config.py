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
    "agents": {
        "trend": {"enabled": True, "threshold": 35, "weight": 1.5,
                  "timeframes": {"15m": 0.2, "1h": 0.4, "4h": 0.4}},
        "derivatives": {"enabled": True, "threshold": 30, "weight": 1.0, "period": "1h",
                        "funding_neutral": 0.0001, "funding_extreme": 0.0004},
        "open_interest": {"enabled": True, "threshold": 30, "weight": 1.0, "period": "1h",
                          "lookback": 12, "price_ref_pct": 2.0, "oi_ref_pct": 3.0},
        "orderflow": {"enabled": True, "threshold": 30, "weight": 1.0, "interval": "5m",
                      "lookback": 24, "cvd_ref": 0.12, "book_band_pct": 0.5, "book_ref": 0.30},
        "sentiment": {"enabled": True, "threshold": 30, "weight": 0.75, "mode": "contrarian",
                      "fear_greed_weight": 0.5,
                      "news": {"enabled": True, "weight": 0.5, "lookback_hours": 24,
                               "half_life_hours": 6, "min_articles": 5, "score_ref": 0.35,
                               "cache_minutes": 5, "feeds": None}},
        "liquidations": {"enabled": True, "threshold": 30, "weight": 1.0, "period": "5m", "bars": 500,
                         "leverage_tiers": None,  # None = liquidation_map.DEFAULT_TIERS
                         "maintenance_margin": 0.004, "bin_pct": 0.25, "max_distance_pct": 6.0,
                         "decay_pct": 2.0, "imbalance_ref": 0.6, "report_clusters": 8},
    },
    "trade_agent": {
        "min_agents_ok": 4,
        "long": {"min_votes": 3, "max_opposing": 0, "min_weighted_score": 25},
        "short": {"min_votes": 3, "max_opposing": 0, "min_weighted_score": 25},
        "veto_agents": ["trend"],
        "exit_on_opposite_votes": 3,
        "exit_weighted_score": 30,
        "cooldown_minutes": 30,
    },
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
        "fee_rate": 0.0005,
        "slippage_bps": 2,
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
