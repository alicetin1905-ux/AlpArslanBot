"""Local web dashboard: python -m btcbot dashboard  ->  http://127.0.0.1:8080

Reads the bot's own files (state, decision journal, backtest reports) and writes
only the control files PAUSE / CLOSE_NOW, which the running bot picks up on its
next cycle. Python standard library only.

Listens on 127.0.0.1 by default (only this computer). `--lan` listens on the
network too (phone on the same wifi, or anywhere via Tailscale); every API call
then needs DASHBOARD_TOKEN, which is created in .env on first use.
"""
from __future__ import annotations

import errno
import hmac
import json
import logging
import os
import secrets
import socket
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from ..brokers.base import trade_results, utc_day_start_ms, utc_week_start_ms

log = logging.getLogger(__name__)
INDEX = Path(__file__).with_name("index.html")
MAX_INITIAL_BYTES = 150 * 1024 * 1024          # read at most the last 150 MB of a long journal


def _light(rec: dict) -> dict | None:
    """The fields the dashboard needs from one journal record."""
    try:
        d = rec.get("decision") or {}
        return {
            "ts": int(rec["ts"]), "price": float(rec["price"]), "equity": float(rec.get("equity", 0)),
            "weighted": float(d.get("weighted_score", 0.0)), "action": d.get("action"),
            "reason": d.get("reason"), "votes_long": d.get("votes_long"), "votes_short": d.get("votes_short"),
            "scores": {a["name"]: (round(float(a["score"]), 1) if a.get("ok") else None)
                       for a in rec.get("agents", [])},
            "raw": {a["name"]: (round(float(a["raw_score"]), 1) if a.get("ok") and a.get("raw_score") is not None
                                else None) for a in rec.get("agents", [])},
            "sig": {a["name"]: (int(a.get("signal", 0)) if a.get("ok") else None) for a in rec.get("agents", [])},
        }
    except (KeyError, TypeError, ValueError):
        return None


def _flat_numbers(details: dict) -> dict[str, float]:
    """Numeric values of an agent's details, nested dicts one level deep ("1h.adx")."""
    out: dict[str, float] = {}
    for k, v in (details or {}).items():
        if isinstance(v, bool):
            continue
        if isinstance(v, (int, float)):
            out[k] = float(v)
        elif isinstance(v, dict):
            for k2, v2 in v.items():
                if isinstance(v2, (int, float)) and not isinstance(v2, bool):
                    out[f"{k}.{k2}"] = float(v2)
    return out


class JournalCache:
    """Incrementally parsed decision journal (only new lines are read on each request)."""

    def __init__(self, path: Path, keep: int = 20_000):
        self.path = path
        self.keep = keep
        self.offset = 0
        self.rows: list[dict] = []
        self.last_full: dict | None = None
        self.details: deque = deque(maxlen=2000)   # (ts, {agent: {key: number}}) for the agent pages
        self.lock = threading.Lock()

    def refresh(self) -> None:
        with self.lock:
            if not self.path.exists():
                return
            size = self.path.stat().st_size
            if size < self.offset:               # file was rotated / truncated
                self.offset, self.rows = 0, []
                self.details.clear()
            if size == self.offset:
                return
            with self.path.open("rb") as fh:
                start = self.offset
                fh.seek(start)
                if start == 0 and size > MAX_INITIAL_BYTES:
                    fh.seek(size - MAX_INITIAL_BYTES)
                    start = size - MAX_INITIAL_BYTES + len(fh.readline())   # skip the partial first line
                data = fh.read()
            cut = data.rfind(b"\n") + 1          # an incomplete last line is read next time
            self.offset = start + cut
            for line in data[:cut].splitlines():
                try:
                    rec = json.loads(line)
                except ValueError:
                    continue
                light = _light(rec)
                if light:
                    self.rows.append(light)
                    self.last_full = rec
                    self.details.append((light["ts"], {a["name"]: _flat_numbers(a.get("details"))
                                                       for a in rec.get("agents", []) if a.get("ok")}))
            if len(self.rows) > self.keep:
                self.rows = self.rows[-self.keep:]

    def since(self, ms: int, max_points: int = 1500) -> list[dict]:
        self.refresh()
        rows = [r for r in self.rows if r["ts"] >= ms]
        if len(rows) > max_points:
            step = len(rows) / max_points
            rows = [rows[int(i * step)] for i in range(max_points)] + [rows[-1]]
        return rows


class Dashboard:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.state_file = Path(cfg["paths"]["state_file"])
        self.journal = JournalCache(Path(cfg["paths"]["journal_file"]))
        self.control = Path(cfg["paths"].get("control_dir") or self.state_file.parent)
        self.reports = Path(cfg.get("dashboard", {}).get("reports_dir", "backtests/latest"))
        self.token = os.getenv("DASHBOARD_TOKEN") or None

    # ------------------------------------------------------------- data
    def _state(self) -> dict:
        try:
            return json.loads(self.state_file.read_text()) if self.state_file.exists() else {}
        except (OSError, ValueError):
            return {}

    def state(self) -> dict:
        from ..trader.models import ClosedTrade
        st = self._state()
        self.journal.refresh()
        last = self.journal.last_full or {}
        now = int(time.time() * 1000)
        trades = st.get("trades", [])
        objs = []
        for t in trades:
            try:
                objs.append(ClosedTrade(**t))
            except TypeError:
                continue
        per_pos = trade_results(objs)
        wins = [p for p in per_pos if p > 0]
        losses = [p for p in per_pos if p <= 0]
        pos = st.get("position")
        price = float(last.get("price") or 0)
        unreal = 0.0
        if pos and price:
            d = 1 if pos["side"] == "long" else -1
            unreal = (price - pos["entry_price"]) * pos["qty"] * d
        equity = st.get("equity", last.get("equity"))
        agents_err = [a["name"] for a in last.get("agents", []) if not a.get("ok")]
        age = (now - int(last["ts"])) / 1000 if last.get("ts") else None
        return {
            "mode": self.cfg.get("mode"), "demo": (self.cfg.get("live") or {}).get("demo", True),
            "symbol": self.cfg.get("symbol"), "now": now,
            "loop_interval": float(self.cfg.get("loop_interval_seconds", 60)),
            "min_weighted": {side: (self.cfg.get("trade_agent") or {}).get(side, {}).get("min_weighted_score")
                             for side in ("long", "short")},
            "paused": (self.control / "PAUSE").exists(),
            "closing": (self.control / "CLOSE_NOW").exists(),
            "equity": equity, "starting_equity": st.get("starting_equity"),
            "unrealized": round(unreal, 2),
            "pnl_total": round(sum(per_pos), 2),
            "pnl_today": round(sum(t.pnl for t in objs if t.closed_at >= utc_day_start_ms(now)), 2),
            "pnl_week": round(sum(t.pnl for t in objs if t.closed_at >= utc_week_start_ms(now)), 2),
            "trades_count": len(per_pos),
            "winrate": round(len(wins) / len(per_pos) * 100, 1) if per_pos else None,
            "profit_factor": round(sum(wins) / -sum(losses), 2) if losses and sum(losses) < 0 else None,
            "fees": round(sum(t.fees for t in objs), 2), "funding": round(sum(t.funding for t in objs), 2),
            "position": pos, "pending": st.get("pending"),
            "trades": list(reversed(trades[-100:])),
            "last": {k: last.get(k) for k in ("ts", "price", "atr", "regime", "entry_block", "signal_slot")},
            "decision": last.get("decision"),
            "agents": [{k: a.get(k) for k in ("name", "score", "raw_score", "signal", "weight", "ok", "error",
                                              "threshold")} for a in last.get("agents", [])],
            "health": {"last_cycle_age_s": age,
                       "stale": age is None or age > 5 * float(self.cfg.get("loop_interval_seconds", 60)),
                       "agents_failing": agents_err},
        }

    def series(self, hours: float) -> dict:
        now = int(time.time() * 1000)
        rows = self.journal.since(now - int(hours * 3_600_000))
        if not rows and self.journal.rows:            # e.g. an old backtest journal: show its last window
            last = self.journal.rows[-1]["ts"]
            rows = self.journal.since(last - int(hours * 3_600_000))
        start = rows[0]["ts"] if rows else now
        trades = [t for t in self._state().get("trades", []) if t.get("closed_at", 0) >= start]
        return {"rows": rows, "trades": trades}

    def _window(self, hours: float) -> list[dict]:
        now = int(time.time() * 1000)
        rows = self.journal.since(now - int(hours * 3_600_000), max_points=2000)
        if not rows and self.journal.rows:
            rows = self.journal.since(self.journal.rows[-1]["ts"] - int(hours * 3_600_000), max_points=2000)
        return rows

    def _evaluation(self) -> dict | None:
        p = self.reports / "evaluation.json"
        try:
            return json.loads(p.read_text()) if p.exists() else None
        except (OSError, ValueError):
            return None

    def agent(self, name: str, hours: float) -> dict:
        """Everything the dashboard can show about one agent (or name == "trade": the trade agent)."""
        self.journal.refresh()
        last = self.journal.last_full or {}
        rows = self._window(hours)
        start = rows[0]["ts"] if rows else 0
        ta = self.cfg.get("trade_agent") or {}
        regime = last.get("regime") or {}
        if name == "trade":
            changes, prev = [], None
            for r in rows:
                key = r["action"]
                if key != prev or key not in ("HOLD", "WAIT"):
                    changes.append({k: r.get(k) for k in ("ts", "price", "action", "reason", "weighted",
                                                          "votes_long", "votes_short")})
                prev = key
            return {
                "kind": "trade", "name": "trade", "rules": ta,
                "risk": self.cfg.get("risk") or {}, "signal_filter": self.cfg.get("signal_filter") or {},
                "regime_cfg": self.cfg.get("regime") or {},
                "decision": last.get("decision"), "regime": regime, "entry_block": last.get("entry_block"),
                "signal_slot": last.get("signal_slot"), "price": last.get("price"), "atr": last.get("atr"),
                "agents": last.get("agents", []), "ts": last.get("ts"),
                "history": [{k: r.get(k) for k in ("ts", "price", "weighted", "action", "votes_long", "votes_short")}
                            for r in rows],
                "changes": changes[-200:][::-1],
            }
        current = next((a for a in last.get("agents", []) if a.get("name") == name), None)
        acfg = (self.cfg.get("agents") or {}).get(name)
        if current is None and acfg is None:
            raise KeyError(name)
        history = [{"ts": r["ts"], "price": r["price"], "score": r["scores"].get(name),
                    "raw": (r.get("raw") or {}).get(name), "signal": (r.get("sig") or {}).get(name)} for r in rows]
        series: dict[str, list] = {}
        for ts, per_agent in list(self.journal.details):
            if ts < start:
                continue
            for k, v in (per_agent.get(name) or {}).items():
                series.setdefault(k, []).append([ts, v])
        changes, prev = [], None
        for h in history:
            if h["signal"] is not None and h["signal"] != prev and prev is not None:
                changes.append({"ts": h["ts"], "from": prev, "to": h["signal"], "score": h["score"], "price": h["price"]})
            if h["signal"] is not None:
                prev = h["signal"]
        ev = self._evaluation()
        evaluation = None
        if ev and name in (ev.get("agents") or {}):
            evaluation = {"main_horizon": ev.get("main_horizon"), **ev["agents"][name],
                          "suggested_weight": (ev.get("suggested_weights") or {}).get(name),
                          "redundant_with": [{"agent": p["b"] if p.get("a") == name else p.get("a"),
                                              "corr": p.get("corr")}
                                             for p in ev.get("redundant_pairs") or []
                                             if name in (p.get("a"), p.get("b"))]}
        groups = [g for g, members in (ta.get("groups") or {}).items() if name in members]
        ok_agents = [a for a in last.get("agents", []) if a.get("ok")]
        return {
            "kind": "agent", "name": name, "current": current, "config": acfg or {},
            "group": groups[0] if groups else None, "veto": name in (ta.get("veto_agents") or []),
            "regime": {"name": regime.get("name"),
                       "multiplier": (regime.get("multipliers") or {}).get(name, 1.0),
                       "ignored_opposing": name in (regime.get("ignore_opposing") or [])},
            "total_weight": sum(float(a.get("weight") or 0) for a in ok_agents),
            "decision": last.get("decision"), "ts": last.get("ts"),
            "history": history, "detail_series": series, "signal_changes": changes[-100:][::-1],
            "evaluation": evaluation,
        }

    def report_files(self) -> dict:
        out = {}
        for name in ("report", "evaluation", "sensitivity", "walkforward"):
            p = self.reports / f"{name}.json"
            if p.exists():
                try:
                    out[name] = json.loads(p.read_text())
                    out[name + "_mtime"] = int(p.stat().st_mtime * 1000)
                except (OSError, ValueError):
                    pass
        return out

    def control_action(self, action: str) -> dict:
        self.control.mkdir(parents=True, exist_ok=True)
        if action == "pause":
            (self.control / "PAUSE").touch()
        elif action == "resume":
            (self.control / "PAUSE").unlink(missing_ok=True)
        elif action == "close":
            (self.control / "CLOSE_NOW").touch()
        else:
            raise ValueError(f"onbekende actie {action!r}")
        return {"ok": True, "action": action}


def make_handler(dash: Dashboard):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):          # quiet
            log.debug("%s - %s", self.address_string(), fmt % args)

        def _send(self, code: int, body: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, obj, code: int = 200) -> None:
            self._send(code, json.dumps(obj, default=str).encode(), "application/json")

        def _authorized(self) -> bool:
            if not dash.token:
                return True
            given = self.headers.get("X-Token") or ""
            return hmac.compare_digest(given.encode(), dash.token.encode())

        def do_GET(self):
            url = urlparse(self.path)
            if url.path.startswith("/api/") and not self._authorized():
                return self._json({"error": "token ontbreekt of is fout"}, 403)
            try:
                if url.path in ("/", "/index.html"):
                    self._send(200, INDEX.read_bytes(), "text/html; charset=utf-8")
                elif url.path == "/api/state":
                    self._json(dash.state())
                elif url.path == "/api/series":
                    hours = float(parse_qs(url.query).get("hours", ["24"])[0])
                    self._json(dash.series(max(1.0, min(hours, 24 * 90))))
                elif url.path == "/api/agent":
                    q = parse_qs(url.query)
                    hours = float(q.get("hours", ["24"])[0])
                    try:
                        self._json(dash.agent(q.get("name", [""])[0], max(1.0, min(hours, 24 * 90))))
                    except KeyError:
                        self._json({"error": "onbekende agent"}, 404)
                elif url.path == "/api/reports":
                    self._json(dash.report_files())
                else:
                    self._json({"error": "niet gevonden"}, 404)
            except Exception as exc:
                log.exception("dashboard GET %s", url.path)
                self._json({"error": str(exc)}, 500)

        def do_POST(self):
            if urlparse(self.path).path != "/api/control":
                return self._json({"error": "niet gevonden"}, 404)
            if not self._authorized():
                return self._json({"error": "token ontbreekt of is fout"}, 403)
            try:
                length = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(length) or b"{}")
                self._json(dash.control_action(str(body.get("action"))))
            except (ValueError, TypeError) as exc:
                self._json({"error": str(exc)}, 400)

    return Handler


def _local_ip(probe: str) -> str | None:
    """The address this computer uses to reach `probe` (no packet is sent)."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect((probe, 80))
            ip = s.getsockname()[0]
        return None if ip.startswith("127.") or ip == "0.0.0.0" else ip
    except OSError:
        return None


def ensure_token(env_file: Path = Path(".env")) -> str:
    """DASHBOARD_TOKEN from the environment, or a new one appended to .env."""
    token = os.getenv("DASHBOARD_TOKEN")
    if token:
        return token
    token = secrets.token_urlsafe(9)
    prefix = "" if not env_file.exists() or env_file.read_text().endswith("\n") or not env_file.read_text() else "\n"
    with env_file.open("a") as fh:
        fh.write(f"{prefix}# Toegangscode voor het dashboard op je telefoon (python -m btcbot dashboard --lan)\n"
                 f"DASHBOARD_TOKEN={token}\n")
    os.environ["DASHBOARD_TOKEN"] = token
    print(f"Nieuwe toegangscode aangemaakt en bewaard in {env_file}.")
    return token


def serve(cfg: dict, host: str = "127.0.0.1", port: int = 8080, lan: bool = False) -> None:
    if lan:
        host = "0.0.0.0"
        ensure_token()
    dash = Dashboard(cfg)
    server = None
    for p in range(port, port + 20):                 # port taken (e.g. by another app): try the next ones
        try:
            server = ThreadingHTTPServer((host, p), make_handler(dash))
            break
        except OSError as exc:
            if exc.errno not in (errno.EADDRINUSE, errno.EACCES):
                raise
            print(f"Poort {p} is bezet, probeer {p + 1}...")
    if server is None:
        raise SystemExit(f"Poorten {port}-{port + 19} zijn bezet. Kies er zelf een met --port.")
    port = server.server_address[1]
    q = f"/?token={dash.token}" if dash.token else ""
    print(f"Dashboard op http://127.0.0.1:{port}{q}  (Ctrl+C om te stoppen)")
    if host not in ("127.0.0.1", "localhost"):
        if not dash.token:
            print("LET OP: bereikbaar vanaf het netwerk zonder DASHBOARD_TOKEN - zet er een in .env")
        wifi, tail = _local_ip("192.168.0.1"), _local_ip("100.100.100.100")
        if wifi and not wifi.startswith("100."):
            print(f"Op je telefoon (zelfde wifi):   http://{wifi}:{port}{q}")
        if tail and tail.startswith("100."):
            print(f"Op je telefoon (via Tailscale): http://{tail}:{port}{q}")
        else:
            print("Overal bereikbaar? Installeer Tailscale op deze computer en je telefoon (zie README).")
        print("Deel dit adres met niemand: met de code kun je ook pauzeren en de noodstop gebruiken.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
