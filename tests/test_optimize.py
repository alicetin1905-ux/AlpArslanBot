"""Recorder, replay of stored scores, sensitivity and walk-forward (synthetic data)."""
import numpy as np
import pandas as pd
import pytest

from btcbot.backtest import (HistoricalExchange, _Clock, apply_rules, compute_steps, load_cache,
                             recorded_exchanges, replay, run_backtest)
from btcbot.config import DEFAULTS, deep_merge
from btcbot.optimize import VARIANTS, sensitivity, walk_forward
from btcbot.recorder import append_series, coverage, load_series, record_once

from . import test_backtest as tb
from .conftest import FakeMarket

DAYS = 3


@pytest.fixture(scope="module")
def bt(tmp_path_factory):
    out = tmp_path_factory.mktemp("bt")
    cfg = deep_merge(DEFAULTS, {"agents": {"trend": {"timeframes": {"15m": 0.3, "1h": 0.7}}}})
    sources = tb.synthetic_sources(cfg, _Clock(tb.END - DAYS * tb.DAY))
    report = run_backtest(cfg, days=DAYS, end_ms=tb.END, out_dir=out, sources=sources, progress=None)
    steps, src = load_cache(out)
    return cfg, report, steps, src, out


# ---------------------------------------------------------------- recorder
def test_append_series_dedupes(tmp_path):
    p = tmp_path / "s.csv"
    assert append_series(p, pd.DataFrame({"timestamp": [1, 2], "v": [1.0, 2.0]}), ["timestamp"]) == 2
    assert append_series(p, pd.DataFrame({"timestamp": [2, 3], "v": [2.5, 3.0]}), ["timestamp"]) == 1
    df = load_series(tmp_path, "s")
    assert list(df["timestamp"]) == [1, 2, 3] and df["v"].iloc[1] == 2.5


def test_record_once_writes_series(tmp_path):
    cfg = deep_merge(DEFAULTS, {"recorder": {"dir": str(tmp_path)},
                                "sources": {"okx": {"enabled": False}, "bybit": {"enabled": False}}})
    hub = type("H", (), {"market": FakeMarket()})()
    added = record_once(cfg, hub=hub)
    assert added["oi_1h"] > 0 and added["global_ls_1h"] > 0
    assert record_once(cfg, hub=hub)["oi_1h"] == 0            # same window: nothing new
    cov = coverage(cfg)
    assert {"oi_1h", "oi_5m", "global_ls_1h", "top_ls_1h"} <= set(cov)


def test_recorded_exchange_replay_has_no_lookahead(tmp_path):
    cfg = deep_merge(DEFAULTS, {"recorder": {"dir": str(tmp_path)}})
    t0 = tb.END - 10 * tb.DAY
    append_series(tmp_path / "okx_liquidations.csv",
                  pd.DataFrame({"ts": [t0 + 1000, tb.END - 1000, tb.END + 5000], "side": ["long"] * 3,
                                "btc": [1.0, 2.0, 3.0], "price": [1.0] * 3}), ["ts", "side", "price", "btc"])
    clock = _Clock(tb.END)
    ex = recorded_exchanges(cfg, clock, start=tb.END - 5 * tb.DAY)
    assert [e.name for e in ex] == ["okx"]
    liq = ex[0].liquidations(tb.END - 3_600_000)
    assert [x["btc"] for x in liq] == [2.0]                    # the future one is not visible
    assert recorded_exchanges(cfg, clock, start=t0 - tb.DAY) == []   # does not cover the start


# ------------------------------------------------------------------ replay
def test_replay_reproduces_backtest(bt):
    cfg, report, steps, src, _ = bt
    again, _ = replay(cfg, steps, src)
    for k in ("return_pct", "trades", "fees", "max_drawdown_pct"):
        assert again[k] == report[k], k
    assert len(steps.times) == DAYS * 96 + 1


def test_apply_rules_uses_new_thresholds(bt):
    cfg, _, steps, _, _ = bt
    raw = steps.raw[-1]
    loose = deep_merge(cfg, {"agents": {n: {"threshold": 1} for n in cfg["agents"]}})
    strict = deep_merge(cfg, {"agents": {n: {"threshold": 99} for n in cfg["agents"]}})
    assert sum(abs(r.signal) for r in apply_rules(raw, loose)) > sum(abs(r.signal) for r in apply_rules(raw, strict))
    assert all(r.signal == 0 for r in apply_rules(raw, strict) if abs(r.score) < 99)
    assert "options" not in [r.name for r in raw]


def test_sensitivity_and_walk_forward(bt):
    cfg, _, steps, src, _ = bt
    rep = sensitivity(cfg, steps, src, variants=VARIANTS[:4])
    assert [r["variant"] for r in rep["rows"]][0] == "basis" and len(rep["rows"]) == 5
    assert rep["verdict"]
    wf = walk_forward(cfg, steps, src, folds=2, grid={"threshold_scale": [0.8, 1.0]})
    assert len(wf["folds"]) == 2 and "verdict" in wf
    assert wf["folds"][0]["test"] != wf["folds"][1]["test"]
