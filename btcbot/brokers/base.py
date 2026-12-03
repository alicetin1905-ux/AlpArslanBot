from __future__ import annotations

import json
from abc import ABC, abstractmethod
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from ..trader.models import AccountState, ClosedTrade, MarketContext, Position, TradePlan


class StateStore:
    """Persists equity (paper), the open position and closed trades as JSON."""

    def __init__(self, path: str | Path):
        self.path = Path(path)

    def load(self) -> dict:
        if self.path.exists():
            return json.loads(self.path.read_text())
        return {}

    def save(self, state: dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(state, indent=2))
        tmp.replace(self.path)


def utc_day_start_ms(now_ms: int) -> int:
    d = datetime.fromtimestamp(now_ms / 1000, tz=timezone.utc)
    return int(d.replace(hour=0, minute=0, second=0, microsecond=0).timestamp() * 1000)


class Broker(ABC):
    def __init__(self, store: StateStore):
        self.store = store
        state = store.load()
        self.position: Position | None = Position(**state["position"]) if state.get("position") else None
        self.trades: list[ClosedTrade] = [ClosedTrade(**t) for t in state.get("trades", [])]
        self._extra: dict = {k: v for k, v in state.items() if k not in ("position", "trades")}

    def persist(self) -> None:
        self.store.save({
            **self._extra,
            "position": self.position.to_dict() if self.position else None,
            "trades": [t.to_dict() for t in self.trades],
        })

    def account_state(self, now_ms: int) -> AccountState:
        day_start = utc_day_start_ms(now_ms)
        pnl_today = sum(t.pnl for t in self.trades if t.closed_at >= day_start)
        last_close = max((t.closed_at for t in self.trades), default=None)
        return AccountState(equity=self.equity(), pnl_today=pnl_today, last_close_ms=last_close)

    @abstractmethod
    def equity(self) -> float: ...

    @abstractmethod
    def sync(self, ctx: MarketContext, candles_1m: pd.DataFrame | None) -> list[ClosedTrade]:
        """Detect positions closed by SL/TP since the last cycle."""

    @abstractmethod
    def open(self, plan: TradePlan, ctx: MarketContext) -> Position: ...

    @abstractmethod
    def close(self, ctx: MarketContext, reason: str) -> ClosedTrade | None: ...

    @abstractmethod
    def move_stop(self, new_stop: float) -> None: ...
