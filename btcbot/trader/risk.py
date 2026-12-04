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

    def weekly_loss_hit(self, equity: float, pnl_week: float) -> bool:
        limit = self.p.get("max_weekly_loss_pct")
        if not limit:
            return False
        start_equity = equity - pnl_week
        return start_equity <= 0 or -pnl_week / start_equity * 100 >= float(limit)

    def risk_multiplier(self, conviction: float | None, loss_streak: int) -> tuple[float, dict]:
        """Scale the risk per trade: more when many independent signals agree, less after losses."""
        sz = self.p.get("sizing") or {}
        mult, notes = 1.0, {}
        conv = sz.get("conviction") or {}
        if conv.get("enabled", False) and conviction is not None:
            lo, hi = float(conv.get("min_mult", 0.5)), float(conv.get("max_mult", 1.5))
            mult = lo + (hi - lo) * max(0.0, min(1.0, conviction))
            notes["conviction"] = round(conviction, 2)
        streak = sz.get("loss_streak") or {}
        after = int(streak.get("after", 0) or 0)
        if after and loss_streak >= after:
            mult *= float(streak.get("mult", 0.5))
            notes["loss_streak"] = loss_streak
        notes["risk_mult"] = round(mult, 2)
        return mult, notes

    def _round_qty(self, qty: float) -> float:
        step = float(self.p["qty_step"])
        return round(math.floor(qty / step + 1e-9) * step, 8)

    # ------------------------------------------------- liquidation clusters
    def _apply_clusters(self, side: str, price: float, atr: float, stop_dist: float,
                        target_dist: float, clusters: dict) -> tuple[float, float, dict]:
        """Adjust stop/target distances using estimated liquidation clusters.

        * Stop: a significant cluster BEHIND the trade close to the stop gets hunted by wicks,
          so the stop is moved just beyond that cluster (size shrinks, risk in USDT stays equal).
        * Target: the biggest significant cluster AHEAD of the trade acts as a magnet, so the
          take-profit is placed just in front of it, if the resulting R:R is acceptable.
        """
        lp = self.p.get("liquidation_levels") or {}
        notes: dict = {}
        above = [tuple(c) for c in clusters.get("clusters_above", [])]
        below = [tuple(c) for c in clusters.get("clusters_below", [])]
        total = float(clusters.get("total_above_btc", 0)) + float(clusters.get("total_below_btc", 0))
        if total <= 0:
            return stop_dist, target_dist, notes
        min_amt = float(lp.get("min_cluster_share", 0.10)) * total
        ahead = [c for c in (above if side == "long" else below) if c[1] >= min_amt]
        behind = [c for c in (below if side == "long" else above) if c[1] >= min_amt]

        # --- stop beyond a cluster near the stop
        zone = float(lp.get("sl_cluster_zone_atr", 0.75)) * atr
        cap = float(lp.get("max_stop_atr_mult", 3.0)) * atr
        buffer = price * float(lp.get("sl_buffer_pct", 0.2)) / 100
        near_stop = [c for c in behind if abs(abs(price - c[0]) - stop_dist) <= zone]
        if near_stop:
            cp, amt = max(near_stop, key=lambda c: abs(price - c[0]))   # furthest one in the zone
            new_dist = abs(price - cp) + buffer
            if stop_dist < new_dist <= cap:
                stop_dist = new_dist
                target_dist = stop_dist * float(self.p["take_profit_rr"])
                notes["sl_source"] = f"voorbij liq-cluster {cp:,.0f} ({amt:,.0f} BTC)"

        # --- take profit in front of the biggest cluster ahead
        front = price * float(lp.get("tp_front_run_pct", 0.15)) / 100
        lo, hi = float(lp.get("tp_min_rr", 1.5)) * stop_dist, float(lp.get("tp_max_rr", 4.0)) * stop_dist
        options = [c for c in ahead if lo <= abs(c[0] - price) - front <= hi]
        if options:
            cp, amt = max(options, key=lambda c: c[1])
            target_dist = abs(cp - price) - front
            notes["tp_source"] = f"voor liq-cluster {cp:,.0f} ({amt:,.0f} BTC)"
        return stop_dist, target_dist, notes

    # ----------------------------------------------------------------- plan
    def build_plan(self, side: str, price: float, atr: float, equity: float,
                   clusters: dict | None = None, risk_mult: float = 1.0) -> TradePlan | None:
        """Return a TradePlan, or None when the trade is too small to place."""
        direction = 1 if side == "long" else -1
        stop_dist = max(atr * float(self.p["stop_atr_mult"]),
                        price * float(self.p["min_stop_pct"]) / 100)
        target_dist = stop_dist * float(self.p["take_profit_rr"])
        notes = {"sl_source": "ATR", "tp_source": f"{self.p['take_profit_rr']}R (ATR)"}
        if clusters and (self.p.get("liquidation_levels") or {}).get("enabled", True):
            stop_dist, target_dist, extra = self._apply_clusters(side, price, atr, stop_dist,
                                                                 target_dist, clusters)
            notes.update(extra)

        trail = self.p.get("trailing_stop") or {}
        partial = self.p.get("partial_tp") or {}
        if trail.get("enabled", False) and partial.get("enabled", False) and trail.get("runner_tp_rr"):
            # part is taken off early, the rest runs with a trailing stop towards a far target
            runner = stop_dist * float(trail["runner_tp_rr"])
            if runner > target_dist:
                target_dist = runner
                notes["tp_source"] = f"runner {trail['runner_tp_rr']}R (trailing stop)"

        stop = price - direction * stop_dist
        target = price + direction * target_dist

        risk_usdt = equity * float(self.p["risk_per_trade_pct"]) / 100 * risk_mult
        qty = risk_usdt / stop_dist
        max_notional = equity * float(self.p["max_leverage"])
        if qty * price > max_notional:
            qty = max_notional / price
        qty = self._round_qty(qty)
        if qty < float(self.p["min_qty"]):
            return None

        leverage = max(1, min(int(self.p["max_leverage"]), math.ceil(qty * price / equity)))
        notes["rr"] = round(target_dist / stop_dist, 2)
        partial_tp, partial_qty = None, 0.0
        if partial.get("enabled", False):
            pq = self._round_qty(qty * float(partial.get("fraction", 0.5)))
            at = stop_dist * float(partial.get("at_r", 1.0))
            if pq >= float(self.p["min_qty"]) and qty - pq >= float(self.p["min_qty"]) and at < target_dist:
                partial_tp, partial_qty = round(price + direction * at, 1), pq
                notes["partial"] = f"{pq} BTC bij {partial.get('at_r', 1.0)}R"
        return TradePlan(
            side=side,
            qty=qty,
            entry_price=round(price, 2),
            stop_loss=round(stop, 1),
            take_profit=round(target, 1),
            leverage=leverage,
            risk_usdt=round(qty * stop_dist, 2),
            notes=notes,
            partial_tp=partial_tp,
            partial_qty=partial_qty,
        )
