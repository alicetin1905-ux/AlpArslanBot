from __future__ import annotations

from dataclasses import asdict, dataclass, field


@dataclass
class TradePlan:
    side: str               # "long" | "short"
    qty: float              # BTC
    entry_price: float
    stop_loss: float
    take_profit: float
    leverage: int
    risk_usdt: float
    notes: dict = field(default_factory=dict)   # where SL/TP came from (ATR / liq-cluster)
    partial_tp: float | None = None   # price where `partial_qty` is taken off (None = no partial)
    partial_qty: float = 0.0
    entry_type: str = "market"        # "market" | "limit"
    expires_at: int | None = None     # limit entries: cancel when not filled by then (ms)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Position:
    side: str
    qty: float
    entry_price: float
    stop_loss: float
    take_profit: float
    initial_stop: float
    leverage: int
    opened_at: int                   # ms timestamp
    breakeven_done: bool = False
    last_checked: int = 0            # ms timestamp of last SL/TP check (paper)
    meta: dict = field(default_factory=dict)
    initial_qty: float = 0.0         # qty at entry (qty shrinks after a partial take-profit)
    partial_tp: float | None = None
    partial_done: bool = False
    best_price: float = 0.0          # best price since entry (for the trailing stop)
    funding_paid: float = 0.0        # paper: funding paid (+) / received (-) so far
    last_funding_ms: int = 0
    realized_pnl: float = 0.0        # pnl already booked by partial closes

    @property
    def direction(self) -> int:
        return 1 if self.side == "long" else -1

    def unrealized_pnl(self, price: float) -> float:
        return (price - self.entry_price) * self.qty * self.direction

    def r_multiple(self, price: float) -> float:
        risk = abs(self.entry_price - self.initial_stop)
        return 0.0 if risk == 0 else (price - self.entry_price) * self.direction / risk

    def hours_open(self, now_ms: int) -> float:
        return (now_ms - self.opened_at) / 3_600_000

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class ClosedTrade:
    side: str
    qty: float
    entry_price: float
    exit_price: float
    pnl: float                # after fees
    fees: float
    reason: str
    opened_at: int
    closed_at: int
    funding: float = 0.0      # funding paid (+) / received (-), included in pnl
    partial: bool = False     # True = part of the position (partial take-profit)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class MarketContext:
    price: float
    atr: float
    now_ms: int
    signal_slot: bool = True          # False between candle closes: no signal-based entries/exits
    entry_block: str | None = None    # e.g. upcoming macro event -> no new entries
    regime: object | None = None      # btcbot.regime.Regime
    funding_rate: float = 0.0         # current/last funding rate (paper funding costs)


@dataclass
class AccountState:
    equity: float
    pnl_today: float = 0.0
    last_close_ms: int | None = None
    pnl_week: float = 0.0
    loss_streak: int = 0              # consecutive losing trades (most recent first)
    pending: object | None = None     # open limit entry (TradePlan) waiting for a fill
