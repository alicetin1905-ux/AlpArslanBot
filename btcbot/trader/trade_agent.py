"""The Trade agent: combines the 5 agent signals with its own rules.

It never collects market data itself; it only judges the agent results,
the open position and the account state, and returns a Decision.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

from ..agents.base import AgentResult
from .models import AccountState, MarketContext, Position, TradePlan
from .risk import RiskManager

OPEN_LONG = "OPEN_LONG"
OPEN_SHORT = "OPEN_SHORT"
CLOSE = "CLOSE"
MOVE_STOP = "MOVE_STOP"
CANCEL_ENTRY = "CANCEL_ENTRY"   # withdraw a resting limit entry
HOLD = "HOLD"          # keep the open position
WAIT = "WAIT"          # no position, no entry


@dataclass
class Decision:
    action: str
    reason: str
    votes_long: int = 0
    votes_short: int = 0
    weighted_score: float = 0.0
    agents_ok: int = 0
    plan: TradePlan | None = None
    new_stop: float | None = None
    checks: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["plan"] = self.plan.to_dict() if self.plan else None
        return d


class TradeAgent:
    def __init__(self, rules: dict, risk: RiskManager):
        self.r = rules
        self.risk = risk

    # ------------------------------------------------------------ helpers
    @staticmethod
    def tally(results: list[AgentResult]) -> tuple[int, int, float, list[AgentResult]]:
        ok = [r for r in results if r.ok]
        votes_long = sum(1 for r in ok if r.signal == 1)
        votes_short = sum(1 for r in ok if r.signal == -1)
        total_w = sum(r.weight for r in ok)
        weighted = sum(r.score * r.weight for r in ok) / total_w if total_w else 0.0
        return votes_long, votes_short, round(weighted, 2), ok

    @staticmethod
    def _liquidation_clusters(ok: list[AgentResult]) -> dict | None:
        for r in ok:
            if r.name == "liquidations" and r.details.get("clusters_above") is not None:
                return r.details
        return None

    def _group_votes(self, ok: list[AgentResult], direction: int) -> tuple[int, dict]:
        """Number of agent groups whose net signal points in `direction`."""
        groups: dict = self.r.get("groups") or {}
        net = {}
        for gname, members in groups.items():
            sigs = [r.signal for r in ok if r.name in members]
            if sigs:
                net[gname] = sum(sigs)
        return sum(1 for v in net.values() if v * direction > 0), net

    def _entry_checks(self, direction: int, votes_for: int, ok: list[AgentResult],
                      weighted: float, ignore_opposing: list[str]) -> dict[str, bool]:
        rules = self.r["long" if direction == 1 else "short"]
        opposing = [r for r in ok if r.signal == -direction and r.name not in ignore_opposing]
        vetoed = [r.name for r in ok if r.name in self.r.get("veto_agents", []) and r.signal == -direction]
        checks = {
            "enough_votes": votes_for >= int(rules["min_votes"]),
            "few_opposing": len(opposing) <= int(rules["max_opposing"]),
            "weighted_score": weighted * direction >= float(rules["min_weighted_score"]),
            "no_veto": not vetoed,
        }
        if self.r.get("groups"):
            agree, _ = self._group_votes(ok, direction)
            checks["groups_agree"] = agree >= int(self.r.get("min_groups_agree", 2))
        return checks

    def _conviction(self, direction: int, ok: list[AgentResult], weighted: float, side: str) -> float:
        """0..1: how far the weighted score is above the minimum and how many groups agree."""
        min_ws = float(self.r[side]["min_weighted_score"])
        score_part = max(0.0, min(1.0, (abs(weighted) - min_ws) / max(1.0, 60.0 - min_ws)))
        groups = self.r.get("groups") or {}
        if not groups:
            return score_part
        agree, _ = self._group_votes(ok, direction)
        need = int(self.r.get("min_groups_agree", 2))
        group_part = 1.0 if len(groups) <= need else max(0.0, min(1.0, (agree - need) / (len(groups) - need)))
        return 0.5 * score_part + 0.5 * group_part

    def _entry_plan(self, side: str, ok: list[AgentResult], weighted: float, ctx: MarketContext,
                    account: AccountState) -> TradePlan | None:
        direction = 1 if side == "long" else -1
        mult, risk_notes = self.risk.risk_multiplier(self._conviction(direction, ok, weighted, side),
                                                     account.loss_streak)
        entry = self.r.get("entry") or {}
        price, entry_type, expires = ctx.price, "market", None
        if entry.get("mode", "market") == "limit_pullback":
            price = ctx.price - direction * float(entry.get("pullback_atr", 0.25)) * ctx.atr
            entry_type = "limit"
            expires = ctx.now_ms + int(float(entry.get("timeout_minutes", 45)) * 60_000)
        plan = self.risk.build_plan(side, price, ctx.atr, account.equity,
                                    clusters=self._liquidation_clusters(ok), risk_mult=mult)
        if plan is not None:
            plan.entry_type, plan.expires_at = entry_type, expires
            plan.notes.update(risk_notes)
        return plan

    # ------------------------------------------------------------- decide
    def decide(self, results: list[AgentResult], position: Position | None,
               ctx: MarketContext, account: AccountState) -> Decision:
        vl, vs, weighted, ok = self.tally(results)
        base = dict(votes_long=vl, votes_short=vs, weighted_score=weighted, agents_ok=len(ok))

        if position is not None:
            return self._manage_position(position, ctx, vl, vs, weighted, len(ok), base)
        if account.pending is not None:
            return self._manage_pending(account.pending, results, ctx, vl, vs, weighted, ok, base)

        if ctx.entry_block:
            return Decision(WAIT, ctx.entry_block, **base)
        if not ctx.signal_slot:
            return Decision(WAIT, "Wacht op candle close", **base)
        if len(ok) < int(self.r["min_agents_ok"]):
            return Decision(WAIT, f"Te weinig agents met data ({len(ok)}/{len(results)})", **base)
        if self.risk.daily_loss_hit(account.equity, account.pnl_today):
            return Decision(WAIT, "Dagelijks verlieslimiet bereikt - geen nieuwe trades vandaag", **base)
        if self.risk.weekly_loss_hit(account.equity, account.pnl_week):
            return Decision(WAIT, "Wekelijks verlieslimiet bereikt - geen nieuwe trades deze week", **base)
        cooldown_ms = float(self.r["cooldown_minutes"]) * 60_000
        if account.last_close_ms and ctx.now_ms - account.last_close_ms < cooldown_ms:
            mins = (cooldown_ms - (ctx.now_ms - account.last_close_ms)) / 60_000
            return Decision(WAIT, f"Cooldown actief (nog {mins:.0f} min)", **base)

        long_checks, short_checks = self._both_checks(ctx, vl, vs, ok, weighted)

        for side, action, checks in (("long", OPEN_LONG, long_checks), ("short", OPEN_SHORT, short_checks)):
            if all(checks.values()):
                plan = self._entry_plan(side, ok, weighted, ctx, account)
                if plan is None:
                    return Decision(WAIT, f"{side} signaal, maar positie te klein voor min_qty",
                                    checks=checks, **base)
                how = f"limit @ {plan.entry_price:,.1f}" if plan.entry_type == "limit" else "market"
                return Decision(action, f"{side.upper()} ({how}): {vl if side == 'long' else vs} agents eens, "
                                        f"gewogen score {weighted:+.1f}", plan=plan, checks=checks, **base)

        best = long_checks if weighted >= 0 else short_checks
        failed = [k for k, v in best.items() if not v]
        return Decision(WAIT, "Geen setup: " + ", ".join(failed), checks=best, **base)

    def _both_checks(self, ctx: MarketContext, vl: int, vs: int, ok: list[AgentResult], weighted: float):
        regime = ctx.regime
        ignore = list(getattr(regime, "ignore_opposing", []) or [])
        trend_dir = getattr(regime, "direction", 0) if getattr(regime, "name", "") == "trend" else 0
        # contrarian agents are only ignored for trades WITH the trend
        return (self._entry_checks(1, vl, ok, weighted, ignore if trend_dir == 1 else []),
                self._entry_checks(-1, vs, ok, weighted, ignore if trend_dir == -1 else []))

    def _manage_pending(self, plan: TradePlan, results, ctx: MarketContext, vl: int, vs: int,
                        weighted: float, ok: list[AgentResult], base: dict) -> Decision:
        if ctx.entry_block:
            return Decision(CANCEL_ENTRY, f"Limit order ingetrokken: {ctx.entry_block}", **base)
        if ctx.signal_slot:
            long_checks, short_checks = self._both_checks(ctx, vl, vs, ok, weighted)
            checks = long_checks if plan.side == "long" else short_checks
            if len(ok) < int(self.r["min_agents_ok"]) or not all(checks.values()):
                failed = [k for k, v in checks.items() if not v] or ["te weinig agents"]
                return Decision(CANCEL_ENTRY, "Signaal vervallen, limit order ingetrokken: " + ", ".join(failed),
                                checks=checks, **base)
        return Decision(WAIT, f"Limit {plan.side} wacht op vulling @ {plan.entry_price:,.1f}", **base)

    def _trailing_stop(self, pos: Position, ctx: MarketContext) -> float | None:
        t = self.risk.p.get("trailing_stop") or {}
        if not t.get("enabled", False) or not pos.best_price:
            return None
        if pos.r_multiple(pos.best_price) < float(t.get("activate_at_r", 1.5)):
            return None
        new_stop = pos.best_price - pos.direction * float(t.get("atr_mult", 2.0)) * ctx.atr
        min_step = float(t.get("min_step_atr", 0.1)) * ctx.atr
        if (new_stop - pos.stop_loss) * pos.direction <= min_step:
            return None
        if (ctx.price - new_stop) * pos.direction <= 0:   # would be triggered immediately
            return None
        return round(new_stop, 1)

    def _manage_position(self, pos: Position, ctx: MarketContext, vl: int, vs: int,
                         weighted: float, n_ok: int, base: dict) -> Decision:
        against = vs if pos.direction == 1 else vl
        against_score = -weighted * pos.direction
        if ctx.signal_slot and n_ok >= int(self.r["min_agents_ok"]):
            if against >= int(self.r["exit_on_opposite_votes"]):
                return Decision(CLOSE, f"{against} agents wijzen tegen de positie in", **base)
            if against_score >= float(self.r["exit_weighted_score"]):
                return Decision(CLOSE, f"Gewogen score {weighted:+.1f} tegen de positie", **base)

        ts = self.risk.p.get("time_stop") or {}
        if ts.get("enabled", False) and pos.hours_open(ctx.now_ms) >= float(ts.get("hours", 24)) \
                and pos.r_multiple(ctx.price) < float(ts.get("min_r", 0.3)):
            return Decision(CLOSE, f"Tijdstop: {pos.hours_open(ctx.now_ms):.0f} uur open en pas "
                                   f"{pos.r_multiple(ctx.price):+.2f}R", **base)

        trail = self._trailing_stop(pos, ctx)
        if trail is not None:
            return Decision(MOVE_STOP, f"Trailing stop naar {trail:,.1f} (beste prijs {pos.best_price:,.1f})",
                            new_stop=trail, **base)

        be_r = float(self.risk.p.get("breakeven_at_r", 0) or 0)
        if be_r > 0 and not pos.breakeven_done and (pos.r_multiple(ctx.price) >= be_r or pos.partial_done):
            if (pos.entry_price - pos.stop_loss) * pos.direction > 0:   # stop still below entry
                return Decision(MOVE_STOP, f"+{be_r}R bereikt: stop naar break-even",
                                new_stop=round(pos.entry_price, 1), **base)

        return Decision(HOLD, f"Positie {pos.side} open ({pos.r_multiple(ctx.price):+.2f}R)", **base)
