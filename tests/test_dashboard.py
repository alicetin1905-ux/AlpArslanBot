import json
import threading
import urllib.request
from http.server import ThreadingHTTPServer

import pytest

from btcbot.dashboard.server import Dashboard, JournalCache, make_handler


def record(ts, price=100_000.0, trend=50.0, sig=1, ok_oi=True):
    return {
        "ts": ts, "price": price, "atr": 500.0, "equity": 1000.0,
        "regime": {"name": "trend", "direction": 1, "multipliers": {"trend": 1.3}, "ignore_opposing": ["sentiment"]},
        "signal_slot": True, "entry_block": None,
        "decision": {"action": "WAIT", "reason": "Geen setup", "votes_long": 1, "votes_short": 0,
                     "weighted_score": 20.0, "agents_ok": 2, "checks": {"enough_votes": False}},
        "agents": [
            {"name": "trend", "score": trend, "raw_score": trend + 5, "signal": sig, "weight": 1.95, "ok": True,
             "threshold": 35, "details": {"1h": {"score": trend, "adx": 30.0}, "4h": {"score": 10.0, "adx": 20.0},
                                          "label": "x", "flag": True}},
            {"name": "open_interest", "score": -10.0, "raw_score": -12.0, "signal": 0, "weight": 1.0, "ok": ok_oi,
             "threshold": 30, "details": {"oi_z": 0.5}, "error": None if ok_oi else "timeout"},
        ],
    }


@pytest.fixture
def dash(tmp_path, monkeypatch):
    monkeypatch.delenv("DASHBOARD_TOKEN", raising=False)
    journal = tmp_path / "journal.jsonl"
    now = 1_800_000_000_000
    recs = [record(now + i * 60_000, trend=40.0 + i, sig=1 if i < 3 else 0) for i in range(5)]
    journal.write_text("".join(json.dumps(r) + "\n" for r in recs))
    (tmp_path / "state.json").write_text(json.dumps({"equity": 1010.0, "starting_equity": 1000.0, "trades": []}))
    (tmp_path / "evaluation.json").write_text(json.dumps({
        "main_horizon": "4h", "agents": {"trend": {"coverage": 1.0, "horizons": {"4h": {"ic": 0.1, "t": 2.5}}}},
        "suggested_weights": {"trend": 1.2}, "redundant_pairs": [{"a": "trend", "b": "open_interest", "corr": 0.8}]}))
    cfg = {
        "mode": "paper", "symbol": "BTCUSDT", "loop_interval_seconds": 60,
        "paths": {"state_file": str(tmp_path / "state.json"), "journal_file": str(journal),
                  "control_dir": str(tmp_path / "controls")},
        "dashboard": {"reports_dir": str(tmp_path)},
        "agents": {"trend": {"enabled": True, "weight": 1.5, "threshold": 35}},
        "trade_agent": {"long": {"min_weighted_score": 25}, "short": {"min_weighted_score": 25},
                        "veto_agents": ["trend"], "groups": {"momentum": ["trend", "open_interest"]}},
        "risk": {"risk_per_trade_pct": 1.0},
    }
    return Dashboard(cfg)


def test_journal_cache_reads_incrementally_and_waits_for_full_lines(tmp_path):
    p = tmp_path / "j.jsonl"
    p.write_text(json.dumps(record(1)) + "\n" + json.dumps(record(2))[:20])     # second line incomplete
    jc = JournalCache(p)
    jc.refresh()
    assert [r["ts"] for r in jc.rows] == [1]
    with p.open("w") as fh:
        fh.write(json.dumps(record(1)) + "\n" + json.dumps(record(2)) + "\n")
    jc.refresh()
    assert [r["ts"] for r in jc.rows] == [1, 2]
    assert jc.rows[-1]["raw"]["trend"] == 55.0 and jc.rows[-1]["sig"]["trend"] == 1
    assert jc.details[-1][1]["trend"]["1h.adx"] == 30.0
    assert "label" not in jc.details[-1][1]["trend"] and "flag" not in jc.details[-1][1]["trend"]
    p.write_text(json.dumps(record(9)) + "\n")                                    # truncated / rotated
    jc.refresh()
    assert [r["ts"] for r in jc.rows] == [9]


def test_state_contains_network_inputs(dash):
    s = dash.state()
    assert s["loop_interval"] == 60.0 and s["min_weighted"] == {"long": 25, "short": 25}
    assert [a["name"] for a in s["agents"]] == ["trend", "open_interest"]
    assert s["decision"]["action"] == "WAIT" and s["equity"] == 1010.0


def test_agent_page_data(dash):
    a = dash.agent("trend", 24 * 30)
    assert a["kind"] == "agent" and a["current"]["score"] == 44.0
    assert a["config"]["weight"] == 1.5 and a["group"] == "momentum" and a["veto"] is True
    assert a["regime"]["multiplier"] == 1.3 and a["regime"]["ignored_opposing"] is False
    assert len(a["history"]) == 5 and a["history"][-1]["raw"] == 49.0
    assert a["signal_changes"] == [{"ts": a["history"][3]["ts"], "from": 1, "to": 0, "score": 43.0,
                                    "price": 100_000.0}]
    assert [p[1] for p in a["detail_series"]["1h.score"]] == [40.0, 41.0, 42.0, 43.0, 44.0]
    assert a["evaluation"]["suggested_weight"] == 1.2
    assert a["evaluation"]["redundant_with"] == [{"agent": "open_interest", "corr": 0.8}]
    assert a["total_weight"] == pytest.approx(2.95)


def test_trade_agent_page_and_unknown_agent(dash):
    t = dash.agent("trade", 24)
    assert t["kind"] == "trade" and t["rules"]["veto_agents"] == ["trend"]
    assert len(t["history"]) == 5 and len(t["changes"]) == 1          # WAIT the whole time: one entry
    with pytest.raises(KeyError):
        dash.agent("bestaat_niet", 24)


def test_control_files(dash):
    dash.control_action("pause")
    assert (dash.control / "PAUSE").exists() and dash.state()["paused"]
    dash.control_action("resume")
    assert not (dash.control / "PAUSE").exists()
    dash.control_action("close")
    assert (dash.control / "CLOSE_NOW").exists()
    with pytest.raises(ValueError):
        dash.control_action("rm -rf")


def test_http_endpoints_and_token(dash):
    dash.token = "geheim"
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(dash))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        html = urllib.request.urlopen(base + "/").read().decode()       # the page itself needs no code
        assert "Agent-netwerk" in html
        with pytest.raises(urllib.error.HTTPError) as e:                 # its data does
            urllib.request.urlopen(base + "/api/state")
        assert e.value.code == 403
        with pytest.raises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(urllib.request.Request(base + "/api/state", headers={"X-Token": "fout"}))
        assert e.value.code == 403
        get = lambda path: urllib.request.urlopen(urllib.request.Request(base + path, headers={"X-Token": "geheim"}))
        a = json.loads(get("/api/agent?name=trend&hours=720").read())
        assert a["name"] == "trend"
        with pytest.raises(urllib.error.HTTPError) as e:
            get("/api/agent?name=onbekend")
        assert e.value.code == 404
        req = urllib.request.Request(base + "/api/control", data=b'{"action": "pause"}', method="POST")
        with pytest.raises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(req)
        assert e.value.code == 403
        req.add_header("X-Token", "geheim")
        assert json.loads(urllib.request.urlopen(req).read())["ok"] is True
        assert (dash.control / "PAUSE").exists()
    finally:
        server.shutdown()
        server.server_close()


def test_serve_falls_back_to_next_free_port(dash, monkeypatch, capsys):
    import socket
    from btcbot.dashboard import server as srv
    busy = socket.socket()
    busy.bind(("127.0.0.1", 0))
    busy.listen()
    port = busy.getsockname()[1]
    monkeypatch.setattr(srv.ThreadingHTTPServer, "serve_forever", lambda self: None)
    try:
        srv.serve(dash.cfg, "127.0.0.1", port)
    finally:
        busy.close()
    out = capsys.readouterr().out
    assert f"Poort {port} is bezet" in out and "Dashboard op http://127.0.0.1:" in out


def test_lan_mode_creates_and_reuses_access_code(tmp_path, monkeypatch, capsys, dash):
    from btcbot.dashboard import server as srv
    monkeypatch.delenv("DASHBOARD_TOKEN", raising=False)
    env = tmp_path / ".env"
    env.write_text("BINANCE_API_KEY=x")                       # no trailing newline
    token = srv.ensure_token(env)
    assert len(token) >= 12
    assert env.read_text().splitlines()[0] == "BINANCE_API_KEY=x"
    assert f"DASHBOARD_TOKEN={token}" in env.read_text().splitlines()
    assert srv.ensure_token(env) == token                       # now in the environment: not added twice
    assert env.read_text().count("DASHBOARD_TOKEN=") == 1
    monkeypatch.setattr(srv.ThreadingHTTPServer, "serve_forever", lambda self: None)
    monkeypatch.setattr(srv.ThreadingHTTPServer, "__init__", lambda self, addr, handler: setattr(self, "server_address", addr) or None)
    monkeypatch.setattr(srv.ThreadingHTTPServer, "server_close", lambda self: None)
    seen = {}
    real_dash = srv.Dashboard
    monkeypatch.setattr(srv, "Dashboard", lambda cfg: seen.setdefault("d", real_dash(cfg)))
    srv.serve(dash.cfg, "127.0.0.1", 8080, lan=True)
    assert seen["d"].token == token
    out = capsys.readouterr().out
    assert f"?token={token}" in out and "Deel dit adres met niemand" in out
