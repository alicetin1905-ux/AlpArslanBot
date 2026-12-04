"""Builds the optional data sources configured in config.yaml."""
from __future__ import annotations

import logging
import os
from pathlib import Path

log = logging.getLogger(__name__)


def _anthropic_credentials_available() -> bool:
    if os.getenv("ANTHROPIC_API_KEY") or os.getenv("ANTHROPIC_AUTH_TOKEN"):
        return True
    # profile stored by `ant auth login`
    return (Path.home() / ".config" / "anthropic").exists()


def build_optional_sources(hub, cfg: dict) -> None:
    from .exchanges import BinanceSpot, BybitPerp, CoinbaseSpot, DeribitOptions, OkxPerp

    src = cfg.get("sources", {}) or {}
    timeout = cfg["binance"]["timeout"]

    def on(name: str) -> bool:
        return bool((src.get(name) or {}).get("enabled", True))

    if on("binance_spot"):
        hub.spot = BinanceSpot(base_url=src.get("binance_spot", {}).get("base_url",
                                                                         "https://data-api.binance.vision"),
                               symbol=cfg["symbol"], timeout=timeout)
    if on("okx"):
        hub.exchanges.append(OkxPerp(timeout=timeout))
    if on("bybit"):
        hub.exchanges.append(BybitPerp(symbol=cfg["symbol"], timeout=timeout))
    if on("coinbase"):
        hub.coinbase = CoinbaseSpot(timeout=timeout)
    if on("deribit"):
        hub.options = DeribitOptions(timeout=timeout)

    macro_cfg = cfg.get("macro", {}) or {}
    if macro_cfg.get("enabled", True):
        from ..macro import MacroCalendar
        hub.macro = MacroCalendar(macro_cfg)

    llm = (cfg["agents"].get("sentiment", {}).get("news", {}) or {}).get("llm", {}) or {}
    mode = str(llm.get("enabled", "auto")).lower()
    if mode == "true" or (mode == "auto" and _anthropic_credentials_available()):
        from ..llm_news import ClaudeHeadlineClassifier
        hub.news_classifier = ClaudeHeadlineClassifier(
            model=llm.get("model", "claude-opus-5-5"),
            effort=llm.get("effort", "low"),
            batch_size=int(llm.get("batch_size", 40)),
            cache_path=llm.get("cache_file", "state/news_llm_cache.json"),
        )
        log.info("AI-nieuwsclassificatie aan (%s); wordt bij het eerste nieuws geprobeerd",
                 hub.news_classifier.model)
