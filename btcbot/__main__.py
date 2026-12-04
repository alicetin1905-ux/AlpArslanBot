"""CLI:
    python -m btcbot once     # 1 analyse-ronde, geen orders
    python -m btcbot run      # bot laten draaien (paper of live volgens config)
    python -m btcbot status   # equity, open positie en trade-historie
    python -m btcbot reset [--balance 1000]      # paper-account opnieuw beginnen
    python -m btcbot backtest --days 21          # replay van Binance-historie + evaluatie
    python -m btcbot evaluate [--journal FILE]   # agents toetsen aan wat de prijs daarna deed
    python -m btcbot sensitivity                 # +/-20% per instelling op de laatste backtest
    python -m btcbot walkforward --folds 4       # optimaliseren op verleden, testen op nieuwe data
    python -m btcbot record [--loop]             # OI / long-short / liquidaties archiveren
    python -m btcbot dashboard                   # webdashboard op http://127.0.0.1:8080
    python -m btcbot dashboard --lan             # ook op je telefoon (wifi of Tailscale), met toegangscode
    python -m btcbot publish [--loop]            # openbare momentopname op GitHub Pages
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path
from datetime import datetime, timezone

from .config import load_config, load_dotenv


def fmt_ts(ms: int) -> str:
    return datetime.fromtimestamp(ms / 1000, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


def print_cycle(rec: dict) -> None:
    sig = {1: "+1 LONG ", 0: " 0  --  ", -1: "-1 SHORT"}
    print(f"\n=== {fmt_ts(rec['ts'])} | BTC {rec['price']:,.1f} | ATR {rec['atr']:,.1f} "
          f"| equity {rec['equity']:,.2f} USDT ===")
    print(f"{'agent':<15}{'score':>8}  {'signaal':<9} details")
    for a in rec["agents"]:
        if not a["ok"]:
            print(f"{a['name']:<15}{'--':>8}  {'FOUT':<9} {a['error']}")
            continue
        brief = ", ".join(f"{k}={v}" for k, v in list(a["details"].items())[:4]
                          if not isinstance(v, dict))
        if not brief:  # trend agent: per timeframe
            brief = ", ".join(f"{tf}={v['score']}" for tf, v in a["details"].items())
        print(f"{a['name']:<15}{a['score']:>+8.1f}  {sig[a['signal']]:<9} {brief}")
        for key, label in (("top_bullish", "bullish"), ("top_bearish", "bearish"),
                           ("news_error", "nieuws"), ("fng_error", "F&G")):
            val = a["details"].get(key)
            if val:
                print(f"{'':<34}{label}: {val[0] if isinstance(val, list) else val}")
    d = rec["decision"]
    print(f"--> stemmen long {d['votes_long']} / short {d['votes_short']} | "
          f"gewogen score {d['weighted_score']:+.1f} | agents ok {d['agents_ok']}")
    print(f"--> TRADE AGENT: {d['action']} - {d['reason']}")
    if d["plan"]:
        p = d["plan"]
        print(f"    plan: {p['side']} {p['qty']} BTC @ {p['entry_price']:,.1f} | SL {p['stop_loss']:,.1f} "
              f"| TP {p['take_profit']:,.1f} | {p['leverage']}x | risico {p['risk_usdt']} USDT")
        n = p.get("notes") or {}
        if n:
            print(f"    SL: {n.get('sl_source')} | TP: {n.get('tp_source')} | R:R 1:{n.get('rr')}")
    for t in rec.get("closed_by_sl_tp", []):
        print(f"    gesloten door {t['reason']}: PnL {t['pnl']:+.2f} USDT")
    ex = rec.get("executed") or {}
    if "opened" in ex:
        o = ex["opened"]
        print(f"    >> GEOPEND: {o['side']} {o['qty']} BTC @ {o['entry_price']:,.1f}")
    elif ex.get("closed"):
        c = ex["closed"]
        print(f"    >> GESLOTEN @ {c['exit_price']:,.1f}: PnL {c['pnl']:+.2f} USDT")
    elif "moved_stop" in ex:
        print(f"    >> STOP VERPLAATST naar {ex['moved_stop']:,.1f}")
    elif "error" in ex:
        print(f"    !! FOUT bij uitvoeren: {ex['error']}")


def cmd_status(cfg: dict) -> None:
    from .brokers.base import StateStore
    state = StateStore(cfg["paths"]["state_file"]).load()
    if not state:
        print("Nog geen state - start eerst de bot.")
        return
    trades = state.get("trades", [])
    wins = [t for t in trades if t["pnl"] > 0]
    total = sum(t["pnl"] for t in trades)
    if "equity" in state:
        print(f"Equity: {state['equity']:,.2f} USDT (start {state.get('starting_equity', 0):,.2f})")
    print(f"Trades: {len(trades)} | winrate {len(wins) / len(trades) * 100 if trades else 0:.0f}% "
          f"| totaal PnL {total:+.2f} USDT")
    if state.get("position"):
        p = state["position"]
        print(f"Open: {p['side']} {p['qty']} BTC @ {p['entry_price']:,.1f} SL {p['stop_loss']:,.1f} "
              f"TP {p['take_profit']:,.1f}")
    for t in trades[-10:]:
        print(f"  {fmt_ts(t['closed_at'])} {t['side']:<5} {t['entry_price']:>10,.1f} -> "
              f"{t['exit_price']:>10,.1f}  {t['pnl']:+8.2f}  {t['reason']}")


def cmd_backtest(cfg: dict, args) -> None:
    from .backtest import run_backtest
    from .evaluate import format_report, run_evaluation
    bt = cfg.get("backtest", {})
    days = args.days or float(bt.get("days", 21))
    step = args.step or bt.get("step", "15m")
    try:
        rep = run_backtest(cfg, days=days, step=step, out_dir=args.out or "backtests/latest")
    except RuntimeError as exc:
        raise SystemExit(f"Backtest mislukt: {exc}") from None
    print(f"\n=== Backtest {days:g} dagen (stap {step}) ===")
    for key, label in (("return_pct", "rendement %"), ("buy_and_hold_pct", "buy & hold %"),
                       ("trades", "trades"), ("winrate_pct", "winrate %"), ("profit_factor", "profit factor"),
                       ("avg_win", "gem. winst"), ("avg_loss", "gem. verlies"),
                       ("max_drawdown_pct", "max drawdown %"), ("sharpe", "sharpe"), ("fees", "fees"),
                       ("funding", "funding"), ("partials", "deels winst"), ("exit_reasons", "exits")):
        print(f"  {label:<16} {rep[key]}")
    print(f"  niet in backtest: {', '.join(rep['not_in_backtest'])}")
    print(f"  journal: {rep['journal']}")
    if not args.no_eval:
        ev = run_evaluation(rep["journal"], out=Path(rep["out_dir"]) / "evaluation.json")
        print("\n" + format_report(ev))
        print("\nVoorstel config (NIET automatisch toegepast):\n" + ev["suggested_config"])


def cmd_reset(cfg: dict, args) -> None:
    """Start the paper account over with paper_starting_equity (or --balance)."""
    import time
    from .brokers.base import StateStore
    if cfg["mode"] != "paper":
        raise SystemExit("reset werkt alleen in paper mode (live gebruikt het echte Binance-saldo).")
    path = Path(cfg["paths"]["state_file"])
    balance = float(args.balance if args.balance is not None else cfg["risk"]["paper_starting_equity"])
    if path.exists():
        backup = path.with_name(f"{path.stem}.{time.strftime('%Y%m%d-%H%M%S')}.bak.json")
        path.replace(backup)
        print(f"Oude state bewaard als {backup}")
    StateStore(path).save({"equity": balance, "starting_equity": balance, "position": None,
                           "pending": None, "trades": []})
    print(f"Paper-account gereset: saldo {balance:,.2f} USDT, geen open positie, geen trades.")


def cmd_sensitivity(cfg: dict, args) -> None:
    from .optimize import format_sensitivity, run_sensitivity
    out = args.out or "backtests/latest"
    try:
        rep = run_sensitivity(cfg, out)
    except FileNotFoundError as exc:
        raise SystemExit(str(exc)) from None
    print("\n" + format_sensitivity(rep))


def cmd_walkforward(cfg: dict, args) -> None:
    from .optimize import format_walk_forward, run_walk_forward
    out = args.out or "backtests/latest"
    try:
        rep = run_walk_forward(cfg, out, folds=args.folds)
    except (FileNotFoundError, ValueError) as exc:
        raise SystemExit(str(exc)) from None
    print("\n" + format_walk_forward(rep))


def cmd_record(cfg: dict, args) -> None:
    from .recorder import coverage, record_forever, record_once
    if args.loop:
        record_forever(cfg, float((cfg.get("recorder") or {}).get("interval_minutes", 60)))
        return
    added = record_once(cfg)
    print("Nieuw opgeslagen:", ", ".join(f"{k} +{v}" if v >= 0 else f"{k} MISLUKT" for k, v in added.items()))
    for name, c in coverage(cfg).items():
        print(f"  {name:<18} {c['rows']:>7} rijen  {fmt_ts(c['from'])} .. {fmt_ts(c['to'])}")


def cmd_evaluate(cfg: dict, args) -> None:
    from .evaluate import format_report, run_evaluation
    journal = args.journal or cfg["paths"]["journal_file"]
    if not Path(journal).exists():
        raise SystemExit(f"Journal {journal} niet gevonden - laat de bot eerst draaien of doe een backtest.")
    ev = run_evaluation(journal, out=args.out, sample=args.sample,
                        horizons=tuple(args.horizons.split(",")), main=args.main)
    print(format_report(ev))
    print("\nVoorstel config (NIET automatisch toegepast):\n" + ev["suggested_config"])


def main() -> None:
    parser = argparse.ArgumentParser(prog="btcbot", description="Multi-agent BTC futures bot")
    parser.add_argument("command", choices=["once", "run", "status", "reset", "backtest", "evaluate",
                                            "sensitivity", "walkforward", "record", "dashboard",
                                            "publish"])
    parser.add_argument("-c", "--config", default="config.yaml")
    parser.add_argument("-v", "--verbose", action="store_true")
    parser.add_argument("--days", type=float, help="backtest: aantal dagen (max ~29, Binance OI-limiet)")
    parser.add_argument("--step", help="backtest: beslisinterval, bv. 15m")
    parser.add_argument("--out", help="backtest: map / evaluate: JSON-bestand voor het rapport")
    parser.add_argument("--no-eval", action="store_true", help="backtest: geen evaluatie na afloop")
    parser.add_argument("--journal", help="evaluate: journal-bestand (standaard paths.journal_file)")
    parser.add_argument("--sample", default="15m", help="evaluate: 1 meetpunt per interval")
    parser.add_argument("--horizons", default="1h,4h,12h", help="evaluate: forward-horizons")
    parser.add_argument("--main", default="4h", help="evaluate: horizon voor gewichtsvoorstel")
    parser.add_argument("--balance", type=float, help="reset: startsaldo in USDT (standaard uit config)")
    parser.add_argument("--folds", type=int, default=4, help="walkforward: aantal test-periodes")
    parser.add_argument("--loop", action="store_true", help="record: blijven draaien (elk interval)")
    parser.add_argument("--host", help="dashboard: adres (standaard 127.0.0.1)")
    parser.add_argument("--port", type=int, help="dashboard: poort (standaard 8080)")
    parser.add_argument("--lan", action="store_true",
                        help="dashboard: ook bereikbaar op je telefoon (wifi/Tailscale), met toegangscode")
    args = parser.parse_args()

    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    load_dotenv()
    cfg = load_config(args.config)

    if args.command == "status":
        cmd_status(cfg)
        return
    if args.command == "backtest":
        cmd_backtest(cfg, args)
        return
    if args.command == "evaluate":
        cmd_evaluate(cfg, args)
        return
    simple = {"reset": cmd_reset, "sensitivity": cmd_sensitivity, "walkforward": cmd_walkforward, "record": cmd_record}
    if args.command in simple:
        simple[args.command](cfg, args)
        return
    if args.command == "publish":
        from .publish import publish_forever, publish_once
        url = publish_once(cfg, interactive=True)
        print("Gepubliceerd" + (f": {url}  (GitHub heeft ~1 minuut nodig, daarna tot 10 min cache)" if url else "."))
        if args.loop:
            print(f"Elke {cfg['publish']['interval_minutes']} minuten opnieuw. Ctrl+C om te stoppen.")
            publish_forever(cfg, skip_first=True)
        return
    if args.command == "dashboard":
        from .dashboard.server import serve
        d = cfg.get("dashboard") or {}
        serve(cfg, host=args.host or d.get("host", "127.0.0.1"), port=args.port or int(d.get("port", 8080)),
              lan=args.lan or bool(d.get("lan", False)))
        return

    from .engine import Engine
    if args.command == "once":
        cfg = {**cfg, "mode": "paper"}  # analysis only: never touch a live account
        try:
            print_cycle(Engine(cfg).cycle(execute=False))
        except Exception as exc:
            raise SystemExit(f"Analyse mislukt: {exc}") from None
        return

    if cfg["mode"] == "live" and not cfg["live"]["demo"]:
        print("!!! LIVE MODE MET ECHT GELD !!!")
    Engine(cfg).run_forever(on_cycle=print_cycle)


if __name__ == "__main__":
    main()
