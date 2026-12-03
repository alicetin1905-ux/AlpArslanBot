"""Signal filter: smoothing + hysteresis + confirmation for agent signals.

Raw agent scores jump around a threshold from cycle to cycle. This filter:

  * smooths each score with an EMA            (alpha = 1 -> off)
  * applies hysteresis: entering +1 needs score >= threshold, but the signal only
    drops back once the score falls below threshold * exit_ratio
  * requires a new signal to persist `confirm_cycles` cycles before it counts
"""
from __future__ import annotations

from dataclasses import dataclass, replace

from .agents.base import AgentResult


@dataclass
class _State:
    ema: float
    signal: int = 0
    candidate: int = 0
    count: int = 0


class SignalFilter:
    def __init__(self, cfg: dict | None = None):
        cfg = cfg or {}
        self.enabled = bool(cfg.get("enabled", True))
        self.alpha = float(cfg.get("smoothing_alpha", 0.4))
        self.exit_ratio = float(cfg.get("exit_ratio", 0.6))
        self.confirm = max(1, int(cfg.get("confirm_cycles", 2)))
        self.state: dict[str, _State] = {}

    def _target(self, score: float, current: int, threshold: float) -> int:
        exit_level = threshold * self.exit_ratio
        if current == 1:
            if score <= -threshold:
                return -1
            return 1 if score >= exit_level else 0
        if current == -1:
            if score >= threshold:
                return 1
            return -1 if score <= -exit_level else 0
        if score >= threshold:
            return 1
        if score <= -threshold:
            return -1
        return 0

    def apply(self, results: list[AgentResult], update: bool = True) -> list[AgentResult]:
        """update=False: show what the filter would give, without changing its state
        (used between decision moments so live and backtest behave the same)."""
        if not self.enabled:
            return results
        if not update:
            import copy
            saved = copy.deepcopy(self.state)
            try:
                return self.apply(results, update=True)
            finally:
                self.state = saved
        out = []
        for r in results:
            if not r.ok:
                out.append(r)
                continue
            st = self.state.get(r.name)
            if st is None:
                # first observation: start from the raw signal, no confirmation needed
                st = self.state[r.name] = _State(ema=r.score, signal=r.signal)
            else:
                st.ema = self.alpha * r.score + (1 - self.alpha) * st.ema
                target = self._target(st.ema, st.signal, r.threshold)
                if target == st.signal:
                    st.candidate, st.count = target, 0
                else:
                    st.count = st.count + 1 if target == st.candidate else 1
                    st.candidate = target
                    if st.count >= self.confirm:
                        st.signal, st.count = target, 0
            out.append(replace(r, score=round(st.ema, 2), signal=st.signal,
                               raw_score=r.raw_score if r.raw_score is not None else r.score))
        return out
