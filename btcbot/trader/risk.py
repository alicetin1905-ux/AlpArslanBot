"""Position sizing and stop/target placement."""
from __future__ import annotations

import math

from .models import TradePlan


class RiskManager:
    def __init__(self, params: dict):
        self.p = params

    def daily_loss_hit(self, equity: float, pnl_today: float) -> bool:
        start_equity = equity - pnl_today
        if start_equity <= 0:
            return True
        loss_pct = -pnl_today / start_equity * 100
        return loss_pct >= float(self.p["max_daily_loss_pct"])

    def _round_qty(self, qty: float) -> float:
        step = float(self.p["qty_step"])
        return round(math.floor(qty / step + 1e-9) * step, 8)

    def build_plan(self, side: str, price: float, atr: float, equity: float) -> TradePlan | None:
        """Return a TradePlan, or None when the trade is too small to place."""
        direction = 1 if side == "long" else -1
        stop_dist = max(atr * float(self.p["stop_atr_mult"]),
                        price * float(self.p["min_stop_pct"]) / 100)
        stop = price - direction * stop_dist
        target = price + direction * stop_dist * float(self.p["take_profit_rr"])

        risk_usdt = equity * float(self.p["risk_per_trade_pct"]) / 100
        qty = risk_usdt / stop_dist
        max_notional = equity * float(self.p["max_leverage"])
        if qty * price > max_notional:
            qty = max_notional / price
        qty = self._round_qty(qty)
        if qty < float(self.p["min_qty"]):
            return None

        leverage = max(1, min(int(self.p["max_leverage"]), math.ceil(qty * price / equity)))
        return TradePlan(
            side=side,
            qty=qty,
            entry_price=round(price, 2),
            stop_loss=round(stop, 1),
            take_profit=round(target, 1),
            leverage=leverage,
            risk_usdt=round(qty * stop_dist, 2),
        )
