# AlpArslanBot – Multi-agent BTC Futures bot

Een bot voor Binance USDT-M Futures (BTCUSDT): **6 data-agents** verzamelen elk hun eigen data en geven een
score. Een aparte **Trade agent** beslist met eigen regels of er een trade geopend, beheerd of gesloten wordt.

> ⚠️ Standaard draait de bot in **paper mode** (nep-geld). Futures met leverage zijn zeer risicovol.
> Test lang in paper/demo voordat je echt geld gebruikt. Dit is geen financieel advies.

## Architectuur

```
            ┌─────────────┐ ┌─────────────┐ ┌─────────────┐ ┌─────────────┐ ┌─────────────┐ ┌─────────────┐
 data  ───► │ 1. Trend    │ │ 2. Derivat. │ │ 3. Open Int.│ │ 4. Orderflow│ │ 5. Sentiment│ │ 6. Liquid.  │
            │ candles/EMA │ │ funding+L/S │ │ OI vs prijs │ │ CVD+orderb. │ │ F&G+nieuws  │ │ clusters    │
            └──────┬──────┘ └──────┬──────┘ └──────┬──────┘ └──────┬──────┘ └──────┬──────┘ └──────┬──────┘
                   │      score -100..+100  →  signaal +1 / 0 / -1 (via threshold)               │
                   └──────────────┬──────────────┴───────────────┴───────────────┴───────────────┘
                                  ▼                                    (+ cluster-niveaus voor SL/TP)
                       ┌─────────────────────┐   eigen regels: stemmen, gewogen score,
                       │     TRADE AGENT     │   veto, cooldown, dagverlies-limiet,
                       └──────────┬──────────┘   ATR/liq-cluster stop-loss & take-profit, sizing
                                  ▼
                       ┌─────────────────────┐
                       │ Broker: paper / live│  (live = Binance via ccxt, SL/TP op de exchange)
                       └─────────────────────┘
```

### De 6 agents

| # | Agent | Data (Binance / alternative.me) | Logica |
|---|-------|------|--------|
| 1 | `trend` | Candles 15m / 1h / 4h | Prijs vs EMA200, EMA20 vs EMA50, MACD-histogram, helling EMA50 |
| 2 | `derivatives` | Funding rate, global L/S-ratio, top-trader L/S-ratio | Contrarian: hoge funding / retail massaal long = bearish; smart money longer dan retail = bullish |
| 3 | `open_interest` | Open interest historie + prijs | Prijs ↑ + OI ↑ = sterke bull, prijs ↓ + OI ↑ = sterke bear, OI ↓ = zwakke beweging |
| 4 | `orderflow` | Taker buy/sell volume (CVD) 5m, orderboek-diepte | Netto agressieve kopers/verkopers + bid/ask-onbalans rond de prijs |
| 5 | `sentiment` | Crypto Fear & Greed index + nieuws (6 RSS-feeds) | F&G contrarian (extreme angst = bullish) + bullish/bearish nieuws-headlines |
| 6 | `liquidations` | Geschatte liquidation clusters (uit OI 5m + prijs + taker volume) | Magneet: grotere/dichterbije short-liquidaties boven = bullish, long-liquidaties onder = bearish |

### Nieuws in de Sentiment-agent

De Sentiment-agent combineert twee bronnen (elk 50%, instelbaar met `fear_greed_weight` en `news.weight`):

1. **Fear & Greed index** – contrarian: extreme angst = bullish, extreme hebzucht = bearish.
2. **Crypto nieuws** – headlines van Cointelegraph, CoinDesk, Decrypt, Bitcoin Magazine, The Block en CryptoSlate
   (gratis RSS, geen API-key). Bullish nieuws = bullish, bearish nieuws = bearish.
   - Elke headline krijgt een score -1..+1 via een woordenlijst (`btcbot/news_scoring.py`), bv.
     *surge, record high, ETF inflows, buys bitcoin, short covering* (bullish) tegenover
     *crash, plunge, hack, outflows, lawsuit, liquidations* (bearish).
   - Ontkenningen dempen/draaien de score om ("*no need to panic*", "*despite fears*").
   - Alleen relevant nieuws telt: Bitcoin-nieuws volledig, algemeen crypto-nieuws half, overig niet.
   - Dubbele headlines (zelfde nieuws op meerdere sites) tellen één keer.
   - Recent nieuws weegt zwaarder: na `half_life_hours` (6 u) telt een artikel nog half, ouder dan 24 u telt niet.
   - Minder dan `min_articles` relevante artikelen → nieuws telt niet mee.

Valt één bron weg (bv. feeds offline), dan gebruikt de agent de andere; de reden staat in de details/log.
In de console zie je onder de sentiment-regel de sterkste bullish en bearish headline.

> De woordenlijst is een eenvoudige, transparante methode en mist soms nuance (sarcasme, bedrijfsnamen
> zoals "Bullish", nieuws over altcoins). Woorden toevoegen of wegen aanpassen kan in `btcbot/news_scoring.py`.

### Liquidation clusters (agent 6)

Binance publiceert niet waar posities geliquideerd worden, dus de bot **schat** dat zelf
(`btcbot/liquidation_map.py`), vergelijkbaar met de heatmaps van Coinglass/Hyblock maar met een eigen, eenvoudig model:

1. Stijgt het open interest in een 5m-candle, dan zijn daar nieuwe posities geopend (rond de gemiddelde prijs).
   Die worden verdeeld over longs/shorts via het aandeel taker-kopers in die candle.
2. Elke positie wordt verdeeld over hefboom-tiers (10x/25x/50x/100x, instelbaar) met liquidatieprijs
   `long = entry × (1 − 1/L + mmr)` en `short = entry × (1 + 1/L − mmr)`.
3. Gaat de prijs later door zo'n niveau heen, dan zijn die posities al geliquideerd en verdwijnen ze.
4. Daalt het open interest, dan zijn posities gesloten: alles krimpt naar verhouding.

Wat overblijft wordt gegroepeerd per 0,25% prijs. Grote clusters dichtbij werken als **magneet**:
meer/dichterbij short-liquidaties boven de prijs → bullish, meer long-liquidaties eronder → bearish.

**De Trade agent gebruikt de clusters ook voor SL/TP** (`risk.liquidation_levels`):
- **Take-profit** net vóór de grootste cluster in de trade-richting (bv. long → short-liquidaties erboven),
  als de R:R tussen `tp_min_rr` (1,5) en `tp_max_rr` (4) ligt. Anders gewoon 2R op ATR-basis.
- **Stop-loss**: ligt er een cluster vlak bij je stop (binnen 0,75 ATR), dan wordt die daar vaak "weggejaagd".
  De stop gaat dan net vóórbij die cluster (max. 3× ATR). De positie wordt kleiner, zodat het risico 1% blijft.
- Alleen clusters met ≥ 10% van alle geschatte liquidaties tellen mee. In de console zie je waar SL en TP vandaan komen.

> Dit blijft een schatting: de echte hefboomverdeling is onbekend en het model ziet alleen Binance.
> De agent wijst ook vaak *tegen* de trend in (na een rally liggen veel long-liquidaties eronder).
> Met `max_opposing: 0` kan hij dus trend-trades tegenhouden; zet die op `1` als je dat te streng vindt.

Elke agent geeft een **score van -100 tot +100**. Is de score ≥ `threshold` → **+1**, ≤ `-threshold` → **-1**, anders **0**.
Valt de data van een agent weg, dan telt die agent als "niet ok" (signaal 0) en crasht de bot niet.

### Regels van de Trade agent (alles instelbaar in `config.yaml`)

**Openen LONG** (SHORT is gespiegeld) – *alle* voorwaarden moeten waar zijn:
1. minimaal `min_agents_ok` agents hebben geldige data (standaard 4)
2. minimaal `min_votes` agents geven **+1** (standaard 3 van de 6)
3. maximaal `max_opposing` agents geven **-1** (standaard 0)
4. gewogen totaalscore ≥ `min_weighted_score` (standaard +25)
5. geen `veto_agents` tegen de richting in (standaard: `trend`)
6. geen cooldown actief na de vorige trade en dagelijks verlieslimiet niet bereikt

**Risk management**
- Stop-loss = `stop_atr_mult` × ATR(14, 1h), minimaal `min_stop_pct` van de prijs (of voorbij een liq-cluster, zie hierboven)
- Take-profit = `take_profit_rr` × risico (standaard 1:2), of net vóór een liq-cluster
- Positiegrootte zo dat je bij de stop max. `risk_per_trade_pct` (1%) van je equity verliest, met `max_leverage` als plafond
- Stop naar break-even bij +`breakeven_at_r` R
- Na `max_daily_loss_pct` verlies op een dag: geen nieuwe trades meer tot 00:00 UTC

**Sluiten**
- SL of TP geraakt, of
- `exit_on_opposite_votes` agents wijzen tegen de positie in, of de gewogen score is `exit_weighted_score` tegen je.

## Installatie

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Gebruik

```bash
python -m btcbot once     # 1 analyse-ronde: toont alle agent-scores + beslissing, plaatst GEEN orders
python -m btcbot run      # bot draait elke loop_interval_seconds (paper of live volgens config)
python -m btcbot status   # equity, open positie, laatste trades
```

Voorbeeld-uitvoer:

```
=== 2026-12-03 00:00 UTC | BTC 90,000.0 | ATR 499.5 | equity 999.41 USDT ===
agent             score  signaal   details
trend             +68.3  +1 LONG   15m=68.3, 1h=68.3, 4h=68.3
derivatives       +67.2  +1 LONG   funding_rate=-0.0002, avg_funding=-0.0002, global_ls_ratio=0.7, ...
open_interest    +100.0  +1 LONG   oi_change_pct=5.0, price_change_pct=2.26, conviction=1.0, regime=nieuwe longs
orderflow        +100.0  +1 LONG   delta_ratio=0.2, recent_delta_ratio=0.2, book_imbalance=0.3, ...
sentiment         +87.5  +1 LONG   fear_greed=15, week_avg=50.0, mode=contrarian
--> stemmen long 5 / short 0 | gewogen score +82.9 | agents ok 5
--> TRADE AGENT: OPEN_LONG - LONG: 5 agents eens, gewogen score +82.9
    plan: long 0.013 BTC @ 90,000.0 | SL 89,250.7 | TP 91,498.5 | 2x | risico 9.74 USDT
```

Elke ronde wordt volledig gelogd in `logs/decisions.jsonl` (alle scores, details en beslissingen) –
handig om achteraf te analyseren welke agents goed voorspellen. De paper-state staat in `state/state.json`.

### Live trading (op eigen risico)

1. Maak API keys aan (alleen *Futures* rechten, **geen** opname-rechten, IP-whitelist aanzetten).
2. `cp .env.example .env` en vul de keys in.
3. In `config.yaml`: `mode: live` en eerst `live.demo: true` (Binance demo trading).
4. Pas na langdurig testen: `live.demo: false`.

In live mode plaatst de bot direct na de entry een reduce-only **stop-loss en take-profit op de exchange**,
zodat je positie beschermd is als de bot crasht. Lukt het plaatsen van SL/TP niet, dan sluit de bot de positie meteen.
Gebruik **one-way mode** (geen hedge mode) op Binance.

## Tests

```bash
python -m pytest -q
```

De tests gebruiken synthetische marktdata, dus er is geen internet nodig.

## Projectstructuur

```
btcbot/
  agents/        trend, derivatives, open_interest, orderflow, sentiment, liquidations (+ base)
  liquidation_map.py   schatting van liquidation clusters
  news_scoring.py      bullish/bearish scoring van nieuws-headlines
  data/          Binance futures client, Fear & Greed client
  trader/        trade_agent (regels), risk (sizing/SL/TP), models
  brokers/       paper (simulatie), binance_live (ccxt)
  engine.py      orchestratie van 1 ronde + loop
  __main__.py    CLI
config.yaml      alle drempels, gewichten en regels
```

## Een eigen agent toevoegen

Maak een klasse die `Agent` uitbreidt, implementeer `analyze()` → `(score, details)`, voeg hem toe aan
`AGENT_CLASSES` in `btcbot/agents/__init__.py` en zet een blok onder `agents:` in `config.yaml`.
