"""Robustness checks on a finished backtest (uses backtests/<dir>/cache.pkl).

* Sensitivity: change one setting at a time (+/-20%, features on/off) and replay.
  A robust strategy stays profitable when settings move a bit; a fragile one only
  works for exactly the chosen numbers (= fitted to noise).
* Walk-forward: split the period in parts. Pick the best settings on the past
  (train), then test them on the next part the choice never saw (test).
  If test results are much worse than train results, optimizing is overfitting.

Both only replay the decision layer (signal filter, Trade agent, paper broker) on
stored agent scores, so hundreds of variants take minutes instead of hours.
"""
from __future__ import annotations

import copy
import itertools
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from .backtest import Steps, load_cache, replay


def _scale_thresholds(f: float) -> Callable[[dict], None]:
    def apply(c: dict) -> None:
        for p in c["agents"].values():
            if "threshold" in p:
                p["threshold"] = round(float(p["threshold"]) * f, 1)
    return apply


def _set(path: str, value=None, factor: float | None = None) -> Callable[[dict], None]:
    keys = path.split(".")

    def apply(c: dict) -> None:
        d = c
        for k in keys[:-1]:
            d = d.setdefault(k, {})
        if factor is not None:
            d[keys[-1]] = round(float(d[keys[-1]]) * factor, 4)
        else:
            d[keys[-1]] = value
    return apply


def _both(*fns) -> Callable[[dict], None]:
    def apply(c: dict) -> None:
        for f in fns:
            f(c)
    return apply


def _votes(delta: int) -> Callable[[dict], None]:
    def apply(c: dict) -> None:
        for side in ("long", "short"):
            c["trade_agent"][side]["min_votes"] = max(1, int(c["trade_agent"][side]["min_votes"]) + delta)
    return apply


# (name, change, numeric?) - numeric +/-20% variants decide the robustness verdict
VARIANTS: list[tuple[str, Callable[[dict], None], bool]] = [
    ("thresholds -20%", _scale_thresholds(0.8), True),
    ("thresholds +20%", _scale_thresholds(1.2), True),
    ("min gewogen score -20%", _both(_set("trade_agent.long.min_weighted_score", factor=0.8),
                                     _set("trade_agent.short.min_weighted_score", factor=0.8)), True),
    ("min gewogen score +20%", _both(_set("trade_agent.long.min_weighted_score", factor=1.2),
                                     _set("trade_agent.short.min_weighted_score", factor=1.2)), True),
    ("stop afstand -20%", _set("risk.stop_atr_mult", factor=0.8), True),
    ("stop afstand +20%", _set("risk.stop_atr_mult", factor=1.2), True),
    ("take-profit R -20%", _both(_set("risk.take_profit_rr", factor=0.8),
                                 _set("risk.trailing_stop.runner_tp_rr", factor=0.8)), True),
    ("take-profit R +20%", _both(_set("risk.take_profit_rr", factor=1.2),
                                 _set("risk.trailing_stop.runner_tp_rr", factor=1.2)), True),
    ("trailing afstand -20%", _set("risk.trailing_stop.atr_mult", factor=0.8), True),
    ("trailing afstand +20%", _set("risk.trailing_stop.atr_mult", factor=1.2), True),
    ("min stemmen -1", _votes(-1), False),
    ("min stemmen +1", _votes(+1), False),
    ("bevestiging 1 ronde", _set("signal_filter.confirm_cycles", 1), False),
    ("bevestiging 3 rondes", _set("signal_filter.confirm_cycles", 3), False),
    ("market-entry i.p.v. limit", _set("trade_agent.entry.mode", "market"), False),
    ("zonder deels winst nemen", _set("risk.partial_tp.enabled", False), False),
    ("zonder trailing stop", _set("risk.trailing_stop.enabled", False), False),
    ("zonder tijdstop", _set("risk.time_stop.enabled", False), False),
    ("zonder overtuiging-sizing", _set("risk.sizing.conviction.enabled", False), False),
    ("zonder regime", _set("regime.enabled", False), False),
    ("zonder groepen-regel", _set("trade_agent.min_groups_agree", 0), False),
    ("zonder signaalfilter", _set("signal_filter.enabled", False), False),
]

KEYS = ("return_pct", "trades", "winrate_pct", "profit_factor", "max_drawdown_pct", "fees", "funding")


def _brief(rep: dict) -> dict:
    return {k: rep.get(k) for k in KEYS}


def sensitivity(cfg: dict, steps: Steps, sources, variants=VARIANTS, progress=None) -> dict:
    base, _ = replay(cfg, steps, sources)
    rows = [{"variant": "basis", **_brief(base)}]
    for name, change, numeric in variants:
        c = copy.deepcopy(cfg)
        change(c)
        rep, _ = replay(c, steps, sources)
        rows.append({"variant": name, "numeric": numeric, **_brief(rep)})
        if progress:
            progress(f"  {name:<28} {rep['return_pct']:+7.2f}%  ({rep['trades']} trades)")
    numeric = [r for r in rows[1:] if r.get("numeric")]
    b = base["return_pct"]
    if base["trades"] < 5:
        verdict = f"Te weinig trades ({base['trades']}) om iets te zeggen - neem een langere periode."
    elif b <= 0:
        verdict = "De basis verliest geld; eerst de strategie verbeteren, niet de instellingen fijnslijpen."
    else:
        share = sum(1 for r in numeric if r["return_pct"] > 0) / max(1, len(numeric))
        if share == 1.0:
            verdict = "Robuust: alle +/-20%-varianten blijven winstgevend."
        elif share >= 0.75:
            verdict = f"Redelijk robuust: {share:.0%} van de +/-20%-varianten blijft winstgevend."
        else:
            verdict = (f"Kwetsbaar: maar {share:.0%} van de +/-20%-varianten blijft winstgevend; "
                       "het resultaat hangt aan precies deze instellingen.")
    return {"base": _brief(base), "rows": rows, "verdict": verdict}


# ------------------------------------------------------------- walk-forward
GRID = {
    "threshold_scale": [0.8, 1.0, 1.2],
    "min_weighted_score": [15, 25, 35],
    "stop_atr_mult": [1.2, 1.5, 2.0],
}


def _apply_params(cfg: dict, params: dict) -> dict:
    c = copy.deepcopy(cfg)
    if "threshold_scale" in params:
        _scale_thresholds(params["threshold_scale"])(c)
    if "min_weighted_score" in params:
        for side in ("long", "short"):
            c["trade_agent"][side]["min_weighted_score"] = params["min_weighted_score"]
    if "stop_atr_mult" in params:
        c["risk"]["stop_atr_mult"] = params["stop_atr_mult"]
    return c


def objective(rep: dict, min_trades: int = 3) -> float:
    """Return penalized by drawdown; too few trades is no evidence."""
    if rep["trades"] < min_trades:
        return -math.inf
    return rep["return_pct"] - 0.5 * abs(rep["max_drawdown_pct"])


def _date(ms: int) -> str:
    return datetime.fromtimestamp(ms / 1000, tz=timezone.utc).strftime("%Y-%m-%d")


def walk_forward(cfg: dict, steps: Steps, sources, folds: int = 4, grid: dict = GRID,
                 progress=None) -> dict:
    n = len(steps.times)
    seg = n // (folds + 1)
    if seg < 50:
        raise ValueError(f"Te weinig stappen ({n}) voor {folds} folds - kies minder folds of een langere backtest")
    combos = [dict(zip(grid, vals)) for vals in itertools.product(*grid.values())]
    out_folds = []
    for k in range(1, folds + 1):
        train = (0, k * seg)                                   # anchored: all past data
        test = (k * seg, n if k == folds else (k + 1) * seg)
        best, best_score, best_train = None, -math.inf, None
        for params in combos:
            rep, _ = replay(_apply_params(cfg, params), steps, sources, i0=train[0], i1=train[1])
            score = objective(rep)
            if score > best_score:
                best, best_score, best_train = params, score, rep
        chosen_cfg = _apply_params(cfg, best) if best else cfg
        test_rep, _ = replay(chosen_cfg, steps, sources, i0=test[0], i1=test[1])
        base_rep, _ = replay(cfg, steps, sources, i0=test[0], i1=test[1])
        fold = {
            "fold": k,
            "train": f"{_date(steps.times[train[0]])} .. {_date(steps.times[train[1] - 1])}",
            "test": f"{_date(steps.times[test[0]])} .. {_date(steps.times[test[1] - 1])}",
            "best_params": best,
            "train_return_pct": None if best_train is None else best_train["return_pct"],
            "test_return_pct": test_rep["return_pct"],
            "test_trades": test_rep["trades"],
            "baseline_test_return_pct": base_rep["return_pct"],
        }
        out_folds.append(fold)
        if progress:
            progress(f"  fold {k}: train {fold['train_return_pct']}%  ->  test {fold['test_return_pct']:+.2f}% "
                     f"(huidige config {fold['baseline_test_return_pct']:+.2f}%)  {best}")

    def compound(xs):
        total = 1.0
        for x in xs:
            total *= 1 + x / 100
        return round((total - 1) * 100, 2)

    oos = compound(f["test_return_pct"] for f in out_folds)
    oos_base = compound(f["baseline_test_return_pct"] for f in out_folds)
    train_vals = [f["train_return_pct"] for f in out_folds if f["train_return_pct"] is not None]
    is_avg = round(sum(train_vals) / len(train_vals), 2) if train_vals else None
    if oos <= 0 < (is_avg or 0):
        verdict = "Overfitting: op de train-periodes winstgevend, op nieuwe data niet."
    elif oos < oos_base:
        verdict = "Optimaliseren helpt niet: de huidige instellingen deden het op nieuwe data beter. Niets aanpassen."
    elif oos > 0:
        verdict = "Geoptimaliseerde instellingen hielden stand op nieuwe data. Toch voorzichtig: korte periode."
    else:
        verdict = "Op nieuwe data verlieslatend, ook met optimalisatie."
    return {"folds": out_folds, "oos_return_pct": oos, "oos_baseline_return_pct": oos_base,
            "avg_train_return_pct": is_avg, "grid": grid, "verdict": verdict}


# ------------------------------------------------------------------- output
def format_sensitivity(rep: dict) -> str:
    lines = [f"{'variant':<28}{'rendement%':>11}{'trades':>8}{'winrate%':>10}{'PF':>7}{'max DD%':>9}"]
    lines.append("-" * len(lines[0]))
    for r in rep["rows"]:
        pf = "--" if r["profit_factor"] is None else f"{r['profit_factor']:.2f}"
        lines.append(f"{r['variant']:<28}{r['return_pct']:>+11.2f}{r['trades']:>8}{r['winrate_pct']:>10.1f}"
                     f"{pf:>7}{r['max_drawdown_pct']:>9.2f}")
    lines += ["", "Oordeel: " + rep["verdict"]]
    return "\n".join(lines)


def format_walk_forward(rep: dict) -> str:
    lines = [f"{'fold':<5}{'train':<25}{'test':<25}{'train%':>8}{'test%':>8}{'huidig%':>9}  gekozen"]
    for f in rep["folds"]:
        tr = "--" if f["train_return_pct"] is None else f"{f['train_return_pct']:+.2f}"
        lines.append(f"{f['fold']:<5}{f['train']:<25}{f['test']:<25}{tr:>8}{f['test_return_pct']:>+8.2f}"
                     f"{f['baseline_test_return_pct']:>+9.2f}  "
                     f"{f['best_params'] or '(te weinig trades in train: huidige config)'}")
    lines += ["", f"Op nieuwe data (test, samengesteld): geoptimaliseerd {rep['oos_return_pct']:+.2f}% "
                  f"vs huidige config {rep['oos_baseline_return_pct']:+.2f}%",
              f"Gemiddeld op train: {rep['avg_train_return_pct']}%", "Oordeel: " + rep["verdict"]]
    return "\n".join(lines)


def run_sensitivity(cfg: dict, out_dir: str | Path, progress=print) -> dict:
    steps, sources = load_cache(out_dir, cfg)
    rep = sensitivity(cfg, steps, sources, progress=progress)
    (Path(out_dir) / "sensitivity.json").write_text(json.dumps(rep, indent=2))
    return rep


def run_walk_forward(cfg: dict, out_dir: str | Path, folds: int = 4, progress=print) -> dict:
    steps, sources = load_cache(out_dir, cfg)
    rep = walk_forward(cfg, steps, sources, folds=folds, progress=progress)
    (Path(out_dir) / "walkforward.json").write_text(json.dumps(rep, indent=2, default=str))
    return rep
