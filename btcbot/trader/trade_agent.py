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

    # ------------------------------------------------------------- decide
    def decide(self, results: list[AgentResult], position: Position | None,
               ctx: MarketContext, account: AccountState) -> Decision:
        vl, vs, weighted, ok = self.tally(results)
        base = dict(votes_long=vl, votes_short=vs, weighted_score=weighted, agents_ok=len(ok))

        if position is not None:
            return self._manage_position(position, ctx, vl, vs, weighted, len(ok), base)

        if ctx.entry_block:
            return Decision(WAIT, ctx.entry_block, **base)
        if not ctx.signal_slot:
            return Decision(WAIT, "Wacht op candle close", **base)
        if len(ok) < int(self.r["min_agents_ok"]):
            return Decision(WAIT, f"Te weinig agents met data ({len(ok)}/{len(results)})", **base)
        if self.risk.daily_loss_hit(account.equity, account.pnl_today):
            return Decision(WAIT, "Dagelijks verlieslimiet bereikt - geen nieuwe trades vandaag", **base)
        cooldown_ms = float(self.r["cooldown_minutes"]) * 60_000
        if account.last_close_ms and ctx.now_ms - account.last_close_ms < cooldown_ms:
            mins = (cooldown_ms - (ctx.now_ms - account.last_close_ms)) / 60_000
            return Decision(WAIT, f"Cooldown actief (nog {mins:.0f} min)", **base)

        regime = ctx.regime
        ignore = list(getattr(regime, "ignore_opposing", []) or [])
        trend_dir = getattr(regime, "direction", 0) if getattr(regime, "name", "") == "trend" else 0
        # contrarian agents are only ignored for trades WITH the trend
        long_checks = self._entry_checks(1, vl, ok, weighted, ignore if trend_dir == 1 else [])
        short_checks = self._entry_checks(-1, vs, ok, weighted, ignore if trend_dir == -1 else [])

        for side, action, checks in (("long", OPEN_LONG, long_checks), ("short", OPEN_SHORT, short_checks)):
            if all(checks.values()):
                plan = self.risk.build_plan(side, ctx.price, ctx.atr, account.equity,
                                            clusters=self._liquidation_clusters(ok))
                if plan is None:
                    return Decision(WAIT, f"{side} signaal, maar positie te klein voor min_qty",
                                    checks=checks, **base)
                return Decision(action, f"{side.upper()}: {vl if side == 'long' else vs} agents eens, "
                                        f"gewogen score {weighted:+.1f}", plan=plan, checks=checks, **base)

        best = long_checks if weighted >= 0 else short_checks
        failed = [k for k, v in best.items() if not v]
        return Decision(WAIT, "Geen setup: " + ", ".join(failed), checks=best, **base)

    def _manage_position(self, pos: Position, ctx: MarketContext, vl: int, vs: int,
                         weighted: float, n_ok: int, base: dict) -> Decision:
        against = vs if pos.direction == 1 else vl
        against_score = -weighted * pos.direction
        if ctx.signal_slot and n_ok >= int(self.r["min_agents_ok"]):
            if against >= int(self.r["exit_on_opposite_votes"]):
                return Decision(CLOSE, f"{against} agents wijzen tegen de positie in", **base)
            if against_score >= float(self.r["exit_weighted_score"]):
                return Decision(CLOSE, f"Gewogen score {weighted:+.1f} tegen de positie", **base)

        be_r = float(self.risk.p.get("breakeven_at_r", 0) or 0)
        if be_r > 0 and not pos.breakeven_done and pos.r_multiple(ctx.price) >= be_r:
            return Decision(MOVE_STOP, f"+{be_r}R bereikt: stop naar break-even",
                            new_stop=round(pos.entry_price, 1), **base)

        return Decision(HOLD, f"Positie {pos.side} open ({pos.r_multiple(ctx.price):+.2f}R)", **base)
