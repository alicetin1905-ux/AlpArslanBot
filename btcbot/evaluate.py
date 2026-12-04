"""Evaluate agents against what the price did next.

Reads the decision journal (live, paper or backtest) and measures per agent:

  * IC        Spearman rank correlation between score and forward return
              (does a higher score really mean a better return?)
  * t         rough significance of the IC, corrected for overlapping horizons
  * hit rate  how often the sign of a non-zero signal matched the move
  * edge      average return in the signal's direction (in %)
  * best threshold: the threshold that would have given the best edge
  * redundancy: agents whose scores move together (correlation > 0.7)

and suggests weights (proportional to a positive IC). Treat the output as a hint:
with a few weeks of data the noise is large.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from .timeutil import interval_ms

THRESHOLDS = list(range(10, 85, 5))


def load_journal(path: str | Path) -> pd.DataFrame:
    """One row per journal record: ts, price, weighted, <agent>, <agent>__sig."""
    rows = []
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except ValueError:
                continue
            if "price" not in rec or "agents" not in rec:
                continue
            row = {"ts": int(rec["ts"]), "price": float(rec["price"]),
                   "weighted": float((rec.get("decision") or {}).get("weighted_score", np.nan))}
            for a in rec["agents"]:
                if not a.get("ok"):
                    continue
                raw = a.get("raw_score")
                row[a["name"]] = float(raw if raw is not None else a["score"])
                row[a["name"] + "__sig"] = int(a.get("signal", 0))
                row[a["name"] + "__thr"] = float(a.get("threshold", 30))
            rows.append(row)
    if not rows:
        return pd.DataFrame(columns=["ts", "price", "weighted"])
    return pd.DataFrame(rows).sort_values("ts").drop_duplicates("ts", keep="last").reset_index(drop=True)


def downsample(df: pd.DataFrame, sample: str) -> pd.DataFrame:
    step = interval_ms(sample)
    return df.groupby(df["ts"] // step, as_index=False).last().reset_index(drop=True)


def forward_returns(df: pd.DataFrame, horizon: str) -> pd.Series:
    """% return from each row to the first journal price at least `horizon` later."""
    h = interval_ms(horizon)
    ts, px = df["ts"].to_numpy(), df["price"].to_numpy()
    idx = np.searchsorted(ts, ts + h, side="left")
    out = np.full(len(df), np.nan)
    ok = idx < len(df)
    # only accept a future point within 1.5x the horizon (no gaps in the journal)
    ok[ok] &= (ts[idx[ok]] - ts[ok]) <= 1.5 * h
    out[ok] = (px[idx[ok]] / px[ok] - 1) * 100
    return pd.Series(out, index=df.index)


def _spearman(x: pd.Series, y: pd.Series) -> float | None:
    m = x.notna() & y.notna()
    if m.sum() < 10 or x[m].nunique() < 3:
        return None
    c = x[m].rank().corr(y[m].rank())
    return None if c != c else float(c)


def _signal_stats(sig: pd.Series, ret: pd.Series) -> dict:
    m = sig.ne(0) & ret.notna()
    n = int(m.sum())
    if n == 0:
        return {"n": 0, "hit_rate": None, "edge_pct": None}
    directional = sig[m] * ret[m]
    return {"n": n, "hit_rate": round(float((directional > 0).mean()), 3),
            "edge_pct": round(float(directional.mean()), 4)}


def best_threshold(score: pd.Series, ret: pd.Series, min_n: int, overlap: float) -> dict | None:
    """Threshold with the highest t-like edge (mean * sqrt(n_eff) / std)."""
    best = None
    for thr in THRESHOLDS:
        sig = np.sign(score.where(score.abs() >= thr, 0.0))
        m = sig.ne(0) & ret.notna()
        n = int(m.sum())
        if n < min_n:
            continue
        d = sig[m] * ret[m]
        sd = float(d.std()) or 1e-9
        t = float(d.mean()) / sd * math.sqrt(max(1.0, n * overlap))
        if best is None or t > best["t"]:
            best = {"threshold": thr, "t": round(t, 2), "n": n, "edge_pct": round(float(d.mean()), 4),
                    "hit_rate": round(float((d > 0).mean()), 3)}
    return best


def evaluate(df: pd.DataFrame, horizons=("1h", "4h", "12h"), main: str = "4h", sample: str = "15m",
             min_signals: int = 20) -> dict:
    if main not in horizons:
        horizons = tuple(horizons) + (main,)
    df = downsample(df, sample)
    agents = [c for c in df.columns if c not in ("ts", "price", "weighted") and "__" not in c]
    fwd = {h: forward_returns(df, h) for h in horizons}
    report: dict = {
        "records": int(len(df)), "sample": sample, "horizons": list(horizons), "main_horizon": main,
        "from_ts": int(df["ts"].iloc[0]) if len(df) else None,
        "to_ts": int(df["ts"].iloc[-1]) if len(df) else None,
        "agents": {}, "weighted_score": {}, "redundant_pairs": [], "suggested_weights": {}, "warnings": [],
    }
    if len(df) < 50:
        report["warnings"].append(f"Weinig data ({len(df)} punten): uitkomsten zijn vooral ruis.")

    for name in agents + ["weighted"]:
        score = df[name]
        per_h = {}
        for h in horizons:
            ret = fwd[h]
            overlap = min(1.0, interval_ms(sample) / interval_ms(h))   # overlapping windows -> fewer independent obs
            ic = _spearman(score, ret)
            n = int((score.notna() & ret.notna()).sum())
            entry = {"n": n, "ic": None if ic is None else round(ic, 3),
                     "t": None if ic is None else round(ic * math.sqrt(max(1.0, n * overlap)), 2)}
            if name != "weighted":
                entry.update({f"signal_{k}": v for k, v in _signal_stats(df[name + "__sig"].fillna(0), ret).items()})
                entry["best_threshold"] = best_threshold(score, ret, min_signals, overlap)
            per_h[h] = entry
        cov = float(score.notna().mean())
        if name == "weighted":
            report["weighted_score"] = per_h
        else:
            sig = df[name + "__sig"].fillna(0)
            report["agents"][name] = {
                "coverage": round(cov, 3),
                "active_pct": round(float(sig.ne(0).mean()) * 100, 1),
                "current_threshold": float(df[name + "__thr"].dropna().iloc[-1]) if df[name + "__thr"].notna().any() else None,
                "horizons": per_h,
            }

    # redundancy
    if len(agents) > 1:
        corr = df[agents].rank().corr()
        for i, a in enumerate(agents):
            for b in agents[i + 1:]:
                c = corr.loc[a, b]
                if c == c and abs(c) >= 0.7:
                    report["redundant_pairs"].append({"a": a, "b": b, "corr": round(float(c), 2)})

    # suggested weights from the main-horizon IC
    ics = {a: (report["agents"][a]["horizons"][main]["ic"] or 0.0) for a in agents}
    pos = {a: v for a, v in ics.items() if v > 0}
    mean_pos = sum(pos.values()) / len(pos) if pos else 0.0
    for a, v in ics.items():
        if v > 0 and mean_pos > 0:
            report["suggested_weights"][a] = round(min(2.0, max(0.25, v / mean_pos)), 2)
        else:
            report["suggested_weights"][a] = 0.25
            report["warnings"].append(f"{a}: geen positieve IC op {main} -> laag gewicht of uitzetten overwegen.")
    return report


def suggested_config(report: dict) -> str:
    """YAML snippet with suggested weights and thresholds."""
    main = report["main_horizon"]
    lines = ["agents:"]
    for name, a in report["agents"].items():
        lines.append(f"  {name}:")
        lines.append(f"    weight: {report['suggested_weights'].get(name, 1.0)}")
        bt = a["horizons"][main].get("best_threshold")
        if bt and bt["t"] > 2.0:
            lines.append(f"    threshold: {bt['threshold']}      # t={bt['t']}, n={bt['n']}")
    return "\n".join(lines)


def format_report(report: dict) -> str:
    main = report["main_horizon"]
    out = [f"Evaluatie: {report['records']} punten (elke {report['sample']}), hoofd-horizon {main}", ""]
    hs = report["horizons"]
    head = f"{'agent':<17}{'actief%':>8}" + "".join(f"{'IC ' + h:>9}" for h in hs) + \
        f"{'t ' + main:>8}{'hit ' + main:>9}{'edge% ' + main:>11}{'beste thr':>11}"
    out += [head, "-" * len(head)]

    def fmt(v, spec):
        return format(v, spec) if v is not None else "--".rjust(len(format(0, spec)))

    for name, a in report["agents"].items():
        m = a["horizons"][main]
        bt = m.get("best_threshold")
        out.append(f"{name:<17}{a['active_pct']:>8.1f}" + "".join(fmt(a["horizons"][h]["ic"], "9.3f") for h in hs)
                   + fmt(m["t"], "8.2f") + fmt(m.get("signal_hit_rate"), "9.2f") + fmt(m.get("signal_edge_pct"), "11.3f")
                   + (f"{bt['threshold']:>6} (t{bt['t']:+.1f})" if bt else "         --"))
    w = report["weighted_score"]
    out.append(f"{'gewogen totaal':<17}{'':>8}" + "".join(fmt(w[h]["ic"], "9.3f") for h in hs) + fmt(w[main]["t"], "8.2f"))
    if report["redundant_pairs"]:
        out += ["", "Overlappende agents (scores bewegen samen):"]
        out += [f"  {p['a']} ~ {p['b']}: {p['corr']:+.2f}" for p in report["redundant_pairs"]]
    out += ["", "Voorgestelde gewichten (op basis van IC " + main + "):",
            "  " + ", ".join(f"{k}={v}" for k, v in report["suggested_weights"].items())]
    if report["warnings"]:
        out += ["", "Let op:"] + [f"  - {w}" for w in report["warnings"]]
    out += ["", "IC > 0,05 met t > 2 is een bruikbaar signaal; |t| < 1 is niet te onderscheiden van toeval."]
    return "\n".join(out)


def run_evaluation(journal: str | Path, out: str | Path | None = None, **kw) -> dict:
    report = evaluate(load_journal(journal), **kw)
    report["suggested_config"] = suggested_config(report)
    if out:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_text(json.dumps(report, indent=2))
    return report
