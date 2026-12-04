# AlpArslanBot – Multi-agent BTC Futures bot

Een bot voor Binance USDT-M Futures (BTCUSDT): **8 data-agents** verzamelen elk hun eigen data en geven een
score. Een aparte **Trade agent** beslist met eigen regels of er een trade geopend, beheerd of gesloten wordt.
Met de **backtest** en de **evaluatietool** meet je welke agents echt iets voorspellen.

> ⚠️ Standaard draait de bot in **paper mode** (nep-geld). Futures met leverage zijn zeer risicovol.
> Test lang in paper/demo voordat je echt geld gebruikt. Dit is geen financieel advies.

## Architectuur

```
 data ──► 8 agents ──► score -100..+100 ──► signaalfilter ──► regime-gewichten ──► TRADE AGENT ──► broker
          (elk eigen      (genormaliseerd     (smoothing,        (trend / range)       (stemmen,      (paper /
           bron)           t.o.v. historie)    hysterese,                               groepen,       live)
                                               bevestiging)                             veto, macro,
                                                                                        SL/TP, sizing)
```

Elke agent geeft een **score van -100 tot +100**. Score ≥ `threshold` → **+1**, ≤ `-threshold` → **-1**, anders **0**.
Valt de data van een agent weg, dan telt die als "niet ok" (signaal 0) en crasht de bot niet.

### De 8 agents

| # | Agent | Data (gratis, publiek) | Logica |
|---|-------|------|--------|
| 1 | `trend` | Binance candles 15m/1h/4h | Afstand tot EMA50/EMA200 **in ATR**, EMA20 vs EMA50, MACD, EMA-helling; gedempt bij lage **ADX** (geen trend) |
| 2 | `derivatives` | Funding Binance + OKX + Bybit, premium index, L/S-ratio's | Contrarian: funding/premium **t.o.v. eigen historie** (z-score) hoog = bearish; retail long / smart money short = bearish |
| 3 | `open_interest` | OI Binance + OKX + Bybit, prijs | Prijs ↑ + OI ↑ = sterk, OI ↓ = zwak; **flush-detectie**: OI stort in na een dump = capitulatie (bullish) |
| 4 | `orderflow` | Perp- én spot-CVD (taker volume), orderboek | Spot-gedreven koopdruk weegt mee; **CVD-divergentie** (hogere high zonder kopers = bearish); orderboek laag gewicht en gemiddeld (spoofing) |
| 5 | `sentiment` | Fear & Greed + nieuws (6 RSS-feeds, optioneel Claude) | F&G alleen bij **extremen** (<25 / >75), contrarian; bullish/bearish nieuws |
| 6 | `liquidations` | Geschatte clusters (OI + prijs) + **echte liquidaties** (OKX) | Magneet-effect van clusters; liquidatie-cascade = uitputting |
| 7 | `coinbase_premium` | Coinbase BTC-USD vs Binance BTC-USDT | Coinbase duurder dan normaal = Amerikaanse (institutionele) vraag = bullish |
| 8 | `options` | Deribit opties | 25-delta skew (puts duur = angst), put/call-volume, DVOL-stijging = bearish |

**Normalisatie**: richtingsmaten (prijs-, OI- en flowveranderingen) worden gedeeld door hun typische grootte
(volatiliteit), niveaus die terugkeren naar het gemiddelde (funding, premium) worden als z-score gemeten.
Zo betekent een threshold van 30 in rustige en wilde markten ongeveer hetzelfde.

### Signaalfilter (`signal_filter`)

Tegen heen-en-weer springen rond de threshold:
- **Smoothing**: EMA over de scores (`smoothing_alpha: 0.4`).
- **Hysterese**: een +1 blijft staan tot de score onder 60% van de threshold zakt (`exit_ratio`).
- **Bevestiging**: een nieuw signaal moet `confirm_cycles` (2) beslismomenten aanhouden.

De bot **beslist op gesloten candles** (`decide_on_candle_close: 15m`): agents draaien elke minuut voor
het overzicht, maar de Trade agent opent/sluit alleen direct na een 15m-close. Daardoor gedraagt live
zich hetzelfde als de backtest. Alle agents gebruiken alleen gesloten candles.

### Marktregime (`regime`)

Op basis van ADX (1h): **trend** (ADX ≥ 25 met richting), **range** (ADX ≤ 20) of neutraal.
- In een trend wegen trend-agents zwaarder en contrarian agents lichter; in een range andersom (`regime.weights`).
- Bij een trade **mét** de trend tellen tegenstemmen van `ignore_opposing_in_trend` (sentiment, derivatives) niet mee.
  Tegen de trend in blijven ze gewoon tellen.

### Nieuws in de Sentiment-agent

Headlines van Cointelegraph, CoinDesk, Decrypt, Bitcoin Magazine, The Block en CryptoSlate (gratis RSS).
- **Met Claude** (optioneel, `news.llm`): elke headline wordt beoordeeld op betekenis (ontkenningen,
  sarcasme, bedrijfsnamen als "Bullish", altcoin-nieuws). Resultaten worden per headline gecachet, dus elke
  headline kost maar één keer. Staat standaard op `auto`: aan als er Anthropic-credentials zijn
  (`ant auth login` of `ANTHROPIC_API_KEY` in `.env`). Goedkoper model: zet `model: claude-haiku-5-5`.
- **Zonder Claude** (of als een call mislukt): woordenlijst in `btcbot/news_scoring.py` met ontkenningen,
  relevantie (BTC 1×, crypto ½×), dedupe en tijdsverval (`half_life_hours: 6`).

### Liquidation clusters (agent 6)

Binance publiceert niet waar posities geliquideerd worden, dus de bot **schat** dat (`btcbot/liquidation_map.py`):
OI-stijgingen per 5m-candle = nieuwe posities, verdeeld over long/short (taker-aandeel) en hefboom-tiers
(10x/25x/50x/100x). Gaat de prijs door een niveau, dan is dat geliquideerd en verdwijnt het; daalt OI, dan krimpt alles.
Daarnaast tellen **echte liquidaties van OKX** van het afgelopen uur mee (`realized_weight`): een grote
long-liquidatiecascade wijst vaak op een bodem (bullish), een short-squeeze-cascade op een top.

**De Trade agent gebruikt de clusters voor SL/TP** (`risk.liquidation_levels`):
- **Take-profit** net vóór de grootste cluster in de trade-richting (als R:R tussen 1,5 en 4 ligt), anders 2R.
- **Stop-loss** net vóórbij een cluster die vlak bij je stop ligt (max. 3× ATR); positie wordt kleiner zodat het risico 1% blijft.

### Macro-kalender (`macro`)

Geen nieuwe trades van 30 min vóór tot 30 min na high-impact US-data (FOMC, CPI, NFP, ...), via de gratis
ForexFactory-weekkalender (gecachet). Eigen events toevoegen kan onder `macro.events`. Open posities worden niet gesloten.

### Regels van de Trade agent (alles instelbaar in `config.yaml`)

**Openen LONG** (SHORT is gespiegeld) – *alle* voorwaarden moeten waar zijn:
1. minimaal `min_agents_ok` agents hebben geldige data (standaard 5)
2. minimaal `min_votes` agents geven **+1** (standaard 3)
3. maximaal `max_opposing` agents geven **-1** (standaard 1; contrarian agents in een trend uitgezonderd)
4. gewogen totaalscore ≥ `min_weighted_score` (standaard +25)
5. minimaal `min_groups_agree` (2) **groepen** zijn netto bullish. Agents die hetzelfde meten tellen samen als één groep:
   `momentum` (trend, OI, orderflow, coinbase), `positioning` (derivatives, liquidations, options), `sentiment`.
   Zo kunnen drie momentum-agents samen niet in hun eentje een trade openen.
6. geen `veto_agents` tegen de richting in (standaard: `trend`)
7. geen macro-event, geen cooldown, dagelijks verlieslimiet niet bereikt, en het is een beslismoment (candle close)

**Entry** (`trade_agent.entry`): standaard een **limit order op een pullback** (`pullback_atr` 0,25 × ATR onder/boven
de prijs, post-only, `timeout_minutes` 45 geldig). Valt het signaal weg of komt er een blokkade, dan trekt de bot de
order in (`CANCEL_ENTRY`). Met `mode: market` koopt hij direct.

**Risk management** (`risk`)
- Stop-loss = `stop_atr_mult` × ATR(14, 1h), minimaal `min_stop_pct` van de prijs (of voorbij een liq-cluster)
- Take-profit = `take_profit_rr` × risico (1:2), of net vóór een liq-cluster
- Positiegrootte zo dat je bij de stop max. `risk_per_trade_pct` (1%) verliest, met `max_leverage` als plafond
- **Sizing** (`risk.sizing`): sterke setups (hoge score, veel groepen eens) krijgen tot 1,5× risico, zwakke 0,5×;
  na 3 verliezende posities op rij halveert het risico tot er weer een winnaar is
- Na `max_daily_loss_pct` (3%) verlies op een dag of `max_weekly_loss_pct` (6%) in een week: geen nieuwe trades

**Exits**
- **Deels winst nemen** (`partial_tp`): 50% dicht bij +1R, daarna stop naar break-even
- **Trailing stop** (`trailing_stop`): vanaf +1,5R volgt de stop op 2 × ATR van de beste prijs; de rest loopt door
  tot maximaal 4R (`runner_tp_rr`)
- **Tijdstop** (`time_stop`): na 24 uur nog niet +0,3R → sluiten
- Of: `exit_on_opposite_votes` agents tegen de positie, of de gewogen score `exit_weighted_score` tegen je

**Kosten** (paper en backtest rekenen ze mee): taker fee + slippage (basis + deel van de ATR + groter bij grote orders)
voor market orders en stops; maker fee zonder slippage voor limit entries en take-profits; funding elke 8 uur
(00/08/16 UTC) over de open positie.

## Installatie

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Voor AI-nieuws (optioneel): `ant auth login`, of zet `ANTHROPIC_API_KEY=...` in `.env`.

## Gebruik

**Op een Mac, het makkelijkst:** dubbelklik `start.command` in Finder. Dat maakt de eerste keer de omgeving aan,
start de bot en het dashboard, en houdt de Mac wakker zolang het venster open is. Stoppen: Ctrl+C of het venster sluiten.

Met de hand gaat het zo. Doe in een nieuw terminalvenster eerst `cd ~/AlpArslanBot` en `source .venv/bin/activate`;
dan staat `(.venv)` vooraan en werkt `python`:

```bash
python -m btcbot once                 # 1 analyse-ronde: alle agent-scores + beslissing, GEEN orders
python -m btcbot run                  # bot draait elke loop_interval_seconds (paper of live volgens config)
python -m btcbot status               # equity, open positie, laatste trades
python -m btcbot reset                # paper-account opnieuw beginnen met 1000 USDT (--balance 5000 voor een ander bedrag)
python -m btcbot dashboard            # web-dashboard op http://127.0.0.1:8080 (--lan: ook op je telefoon)
python -m btcbot backtest --days 21   # replay van de afgelopen 21 dagen + evaluatie
python -m btcbot evaluate             # agents toetsen op logs/decisions.jsonl (live/paper)
python -m btcbot sensitivity          # hoe gevoelig is het resultaat voor elke instelling (±20%)
python -m btcbot walkforward          # optimaliseren op het verleden, testen op de periode erna
python -m btcbot record [--loop]      # eigen archief van OI, long/short en liquidaties opbouwen
python -m btcbot publish [--loop]     # openbare momentopname van het dashboard op GitHub Pages
```

Het paper-account start met **1000 USDT** (`risk.paper_starting_equity`). `reset` bewaart de oude state als
`state/state.<tijd>.bak.json`.

### Dashboard

`python -m btcbot dashboard` (in een tweede terminal naast `run`) toont live:

- **Agent-netwerk**: de Trade agent in het midden, verbonden met alle scoring agents. Datapulsen lopen elke ronde
  van de agents naar de Trade agent (blauw = bullish, rood = bearish, grijs = neutraal; sterkere score = meer pulsen),
  en van de Trade agent naar de uitvoering als er een order of positie is. Met aftelring tot de volgende ronde.
  Een agent zonder data krijgt een rode stippellijn.
- **Per agent een eigen pagina** (klik op een tegel): score en ruwe score over tijd met signaalwissels, gewicht
  (basis × regime), bijdrage aan de totaalscore, alle details van deze ronde (bv. de liquidatiekaart of de
  trend per tijdframe), elk getal als grafiek over tijd, de instellingen en de betrouwbaarheid uit de evaluatie.
- **Trade agent-pagina**: waarom deze beslissing (checks), bijdrage per agent, groepen, alle beslissingen en regels.
- Saldo, gewogen score, prijs met trades, trade-tabel, backtest/evaluatie/gevoeligheid/walk-forward.
- Knoppen **Pauze** (geen nieuwe trades, open posities worden nog beheerd) en **Noodstop** (sluit positie en
  order bij de volgende ronde en pauzeert). Dat werkt via de bestanden `state/PAUSE` en `state/CLOSE_NOW`;
  die kun je ook zelf aanmaken.

Het dashboard luistert standaard alleen op deze computer (127.0.0.1).

### Dashboard op je telefoon

```bash
python -m btcbot dashboard --lan
```

De eerste keer maakt dit een toegangscode aan (`DASHBOARD_TOKEN` in `.env`) en print het adres voor je telefoon,
bijvoorbeeld `http://192.168.1.23:8080/?token=...`. Open dat adres op je telefoon; de code wordt daarna onthouden
(via Safari → Deel → *Zet op beginscherm* krijg je er een app-icoon voor). Zonder code toont het dashboard geen
data en werken de knoppen niet. Deel het adres met niemand.

- **Thuis (zelfde wifi)**: werkt direct. macOS vraagt de eerste keer of Python inkomende verbindingen mag
  accepteren: kies *Sta toe*.
- **Overal (4G/5G, onderweg)**: installeer de gratis app [Tailscale](https://tailscale.com/download) op je Mac
  én je telefoon en log op beide in met hetzelfde account. Start het dashboard opnieuw met `--lan`: het print dan
  ook een `100.x.x.x`-adres dat overal werkt, zonder poorten open te zetten in je router.
- Je Mac moet aan blijven en mag niet slapen (Systeeminstellingen → Energie), anders stopt ook de bot.

Altijd met `--lan` starten? Zet `lan: true` onder `dashboard:` in `config.yaml`.

### Openbaar meekijken via GitHub Pages

GitHub Pages kan alleen bestanden tonen; de bot blijft op je eigen computer draaien. `publish` zet elke
10 minuten een momentopname van het dashboard (alleen lezen, zonder knoppen) op de branch `gh-pages`.

1. Eenmalig, op GitHub: repository → *Settings* → *Pages* → *Build and deployment*: Source *Deploy from a branch*,
   branch **gh-pages**, map **/ (root)** → *Save*. (Bestaat de branch nog niet, doe dan eerst stap 2.)
2. Eenmalig, op je computer: `python -m btcbot publish`. Vraagt git om in te loggen, gebruik dan je GitHub-naam en
   als wachtwoord een *personal access token* (GitHub → Settings → Developer settings → Fine-grained tokens,
   alleen deze repository, *Contents: Read and write*). macOS onthoudt het daarna.
3. Daarna automatisch: zet `enabled: true` onder `publish:` in `config.yaml`, dan publiceert `run` het zelf.
   Of draai `python -m btcbot publish --loop` in een apart tabblad.

Het adres is `https://<gebruikersnaam>.github.io/AlpArslanBot/`. De pagina loopt 10 tot 20 minuten achter
(publicatie-interval plus de cache van GitHub). **Alles erop is openbaar**: saldo, trades, scores en instellingen.
API-sleutels en `.env` worden nooit gepubliceerd. De branch bevat steeds maar één commit, dus de repository groeit niet.

Elke ronde wordt volledig gelogd in `logs/decisions.jsonl` (alle scores, details, regime en beslissingen).
De paper-state staat in `state/state.json`.

### Backtest

`python -m btcbot backtest --days 21 --step 15m` downloadt de Binance-historie (plus opwarmperiode) en speelt
die af door precies dezelfde agents, signaalfilter, Trade agent en paper-broker. Op elk moment ziet de bot
alleen wat toen bekend was (gesloten candles, eerdere funding/OI): **geen look-ahead**. SL/TP-hits worden op
5m-candles gecontroleerd. Je krijgt rendement vs buy & hold, aantal trades, winrate, profit factor,
max drawdown, Sharpe en exit-redenen; daarna volgt automatisch de evaluatie. Resultaten in `backtests/latest/`.

Beperkingen:
- **Max ~29 dagen**: Binance bewaart open interest en long/short-ratio's maar 30 dagen.
- Niet in de backtest (geen gratis historie): orderboek, nieuws, Deribit-opties, OKX/Bybit, echte liquidaties, macro-kalender.
  Fear & Greed en Coinbase-premium zitten er wel in.
- 21 dagen is kort: gebruik het om grove fouten te vinden, niet om parameters fijn af te stellen (overfitting).
- Draai `record` (gebeurt ook automatisch binnen `run`, elk uur): dan bouw je een eigen archief op in `data/history/`
  en kan de backtest later verder terug dan 30 dagen, inclusief echte OKX-liquidaties.

De agents worden één keer per stap berekend en bewaard in `backtests/latest/cache.pkl`; `sensitivity` en
`walkforward` spelen daarna alleen de beslislaag opnieuw af en zijn dus snel.

### Gevoeligheid en walk-forward

- `sensitivity`: draait de backtest opnieuw met elke belangrijke instelling 20% lager en hoger (thresholds, minimale
  score, stopafstand, take-profit, trailing) en met functies uit (partial TP, trailing, tijdstop, limit entry).
  Blijven alle varianten ongeveer even goed, dan is het resultaat robuust; valt het om bij een kleine wijziging,
  dan is het waarschijnlijk toeval.
- `walkforward --folds 3`: zoekt per periode de beste instellingen en test die op de periode erna (die hij niet
  gezien heeft). Alleen wat daar standhoudt is echt.

### Evaluatie

`python -m btcbot evaluate [--journal FILE] [--horizons 1h,4h,12h] [--main 4h]` meet per agent:

| Kolom | Betekenis |
|---|---|
| IC | Spearman-correlatie tussen score en het rendement daarna. > 0 = hogere score → beter rendement |
| t | Significantie van de IC (gecorrigeerd voor overlappende horizons). \|t\| < 1 = toeval, t > 2 = bruikbaar |
| hit | Hoe vaak een +1/-1 signaal de goede kant op wees |
| edge% | Gemiddeld rendement in de richting van het signaal |
| beste thr | Threshold die achteraf de beste edge gaf |

Plus: welke agents **overlappen** (scores bewegen samen > 0,7 → horen in dezelfde groep of één kan weg),
de IC van de gewogen totaalscore, **voorgestelde gewichten** (naar verhouding van de IC) en een config-voorstel.
Niets wordt automatisch aangepast. Tip: laat de bot een paar weken in paper draaien en evalueer dan het journal;
dat bevat ook nieuws, opties en orderboek, die de backtest mist.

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

De tests gebruiken synthetische data en nagebootste API-antwoorden, dus er is geen internet nodig.

## Projectstructuur

```
btcbot/
  agents/            trend, derivatives, open_interest, orderflow, sentiment, liquidations,
                     coinbase_premium, options (+ base)
  data/              Binance futures, OKX/Bybit/Binance spot/Coinbase/Deribit, Fear & Greed, nieuws, hub
  signals.py         signaalfilter (smoothing, hysterese, bevestiging)
  regime.py          trend/range-detectie en gewichten
  macro.py           macro-kalender (FOMC/CPI/NFP)
  llm_news.py        optionele nieuwsbeoordeling met Claude
  news_scoring.py    woordenlijst-scoring van headlines
  liquidation_map.py schatting van liquidation clusters
  trader/            trade_agent (regels), risk (sizing/SL/TP), models
  brokers/           paper (simulatie met kosten en funding), binance_live (ccxt)
  backtest.py        historische replay zonder look-ahead
  optimize.py        gevoeligheid en walk-forward
  recorder.py        eigen data-archief
  publish.py         momentopname van het dashboard naar GitHub Pages
  evaluate.py        IC / hit rate / overlap / gewichtsvoorstel
  dashboard/         web-dashboard (server.py + index.html, alleen standaardbibliotheek)
  engine.py          orchestratie van 1 ronde + loop
  __main__.py        CLI
config.yaml          alle drempels, gewichten en regels
```

## Een eigen agent toevoegen

Maak een klasse die `Agent` uitbreidt, implementeer `analyze()` → `(score, details)`, voeg hem toe aan
`AGENT_CLASSES` in `btcbot/agents/__init__.py`, zet een blok onder `agents:` in `config.yaml` en
(optioneel) voeg hem toe aan een groep onder `trade_agent.groups`.
