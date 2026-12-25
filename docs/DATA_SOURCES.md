# Data Sources

_Catalogue (machine-readable): [config/datasources.yaml](../config/datasources.yaml). This page explains why each source is there and its point-in-time (PIT) risks. Status as of 2026-11-07; connectivity is verified with `atx check`._

## How to read the PIT column

- **native**: stamped at publication and never revised. Safe for historical validation.
- **vintage**: the source keeps its revision history (ALFRED, Glassnode PIT). Each vintage is stored as its own row, which makes it truly point-in-time.
- **revisable**: values can change silently after the fact (back-fills, re-normalisation, entity re-labelling). History from the vendor is **not** point-in-time. Only our own live archive, starting from the day we begin ingesting, is trustworthy. Tools built on these sources must be validated on self-archived data only, or treated as forward-only.

## P0: build now (free)

| Source | What | PIT | Status | Why it matters |
|---|---|---|---|---|
| **Bybit klines** (last/mark/index/premium) | OHLCV since listing | native | ✅ | price, vol, structure; mark/index for stops and basis |
| **Bybit funding** | realised funding | native | ✅ | positioning / crowding (`flow.derivs`) |
| **Bybit open interest** | OI 5 min–1 d | native | ✅ | leverage build-up, squeeze risk |
| **Bybit long/short ratio** | account ratio | native | ✅ | retail positioning. Short vendor history, so self-archive |
| **Bybit trade archive** | every trade, daily files since ~2019 | native | ✅ | **exact aggressor-side flow** (CVD, imbalance, VPIN) without paying for tick data |
| **Bybit instruments** | contract specs | revisable | ✅ | delisted symbols disappear from the API. **Our daily snapshots prevent survivorship bias** |
| **Bybit WebSocket** | kline, trades, book, tickers, liquidations | native | ✅ client | live state. Liquidations exist only here |
| **Binance Data Vision** | bulk klines, aggTrades, funding, OI, top-trader L/S | native | planned | largest venue: cross-venue confirmation of flow and positioning |
| **Deribit DVOL** | BTC/ETH implied vol index | native | ✅ | implied vs realised vol, risk appetite |
| **Fear & Greed** | daily sentiment composite since 2018 | native | ✅ | slow sentiment regime |
| **DefiLlama stablecoins** | total stablecoin supply | revisable | ✅ | crypto liquidity proxy |
| **FRED / ALFRED** | rates, dollar, Fed balance sheet, RRP, TGA, HY spreads | **vintage** | ✅ (needs free key) | macro liquidity regime; ALFRED makes it truly PIT |
| **GDELT** | global news volume/tone at 15-min resolution since 2017 | native | planned | attention shocks. Rate-limited (~1 req / 5 s) |
| **CryptoPanic** | crypto news, tagged by coin, with votes | native | planned (free key) | coin-level news flow (`sent.news`) |
| **Own RSS archive** | CoinDesk, The Block, Decrypt, Cointelegraph | native by construction | planned | headlines we timestamp ourselves |

## P1: next

| Source | What | PIT | Note |
|---|---|---|---|
| Deribit options book | skew, put/call OI, quotes, trades | native | ✅ self-archived from 2026-12-25 (see "Deribit options recorder" below) |
| DefiLlama TVL / fees | chain & protocol fundamentals | revisable | self-archive |
| Coin Metrics community | active addresses, tx counts, MVRV | revisable | free, partial coverage |
| Token unlocks (Tokenomist / DefiLlama emissions) | supply events | revisable | `known_ts` = first seen; schedules change |
| Bybit announcements | listings, delistings, maintenance | native | `/v5/announcements/index` |
| Macro calendar | FOMC, CPI, NFP times | native | official calendars |
| Polymarket | event probabilities (macro, regulation) | native | prediction-market priors for event risk |
| Spot ETF flows | BTC/ETH ETF net flows | revisable | published after the US close, so `known_ts` = next day |
| TradFi prices | SPX, NDX, DXY, VIX, gold, US10Y | native | cross-asset regime (also available as Bybit TradFi perps) |
| CoinDesk Data | news + social stats | native | the claude.ai CoinDesk connector needs authorising in claude.ai settings |

## P2: paid, only if a free proxy proves the signal

| Source | What | Why wait |
|---|---|---|
| Tardis.dev | tick + L2 history, all venues | needed only for order-book tools (OFI history); the free first-of-month samples are in use (see "Tardis.dev free samples" below) |
| Coinglass | aggregated OI / liquidations / funding | free single-venue data first |
| Glassnode | on-chain, **with PIT variants** | the only on-chain vendor with explicit PIT |
| Santiment / LunarCrush | social volume, dev activity | revisable; validate a free proxy first |
| Kaiko / Amberdata | institutional market data | redundant at our frequency |

## Deribit options recorder (own forward archive)

_Added 2026-12-25. Code: `crates/at-deribit` (`atx deribit-rec`); reader: `src/ai_trader/research/deribit_rec.py`; tests: `cargo test -p at-deribit`, `tests/test_deribit_rec.py`._

**Why.** Deribit keeps no free quote history and the Tardis free quota is used up, so we record our own. It feeds the markout / passive-execution work (OPTW2) and any later options study that needs real bid / ask.

**What is recorded** (BTC and ETH options, public data, no keys):

| Dataset | Source | Row |
|---|---|---|
| `trades` | websocket `trades.option.{CUR}.100ms` (the `raw` channel needs auth; `100ms` batches messages but drops no prints) | every print: `event_ts` (exchange), `recv_ts` (local), `trade_id`, `trade_seq`, `direction` (taker side), `price` (coin), `amount`, `contracts`, `iv` (%), `mark_price`, `index_price`, `tick_direction`, `liquidation`, `block_trade_id`, `block_trade_leg_count`, `block_rfq_id`, `combo_id`, `combo_trade_id`, `source` (`ws` or `rest`) |
| `tob` | websocket `quote.{instrument}` (bid / ask price and size), `markprice.options.{cur}_usd` (mark, mark IV), `deribit_price_index.{cur}_usd`; REST `public/get_book_summary_by_currency` at hh:mm:50 (OI, 24 h volume, underlying price and index) | one row per live instrument per minute (`snap_ts`), with each component's exchange and local receive time, and `quote_updates` (quote messages since the previous snapshot) |
| `fwd` | from the same state | one row per expiry per minute: `underlying_index` (the future, or `SYN.<expiry>`), median `underlying_price` (the forward), `estimated_delivery_price`, index, OI, instrument and two-sided counts, `clock_offset_ms` |

`ticker.{instrument}.agg2` would add bid / ask IV and greeks, but it costs about 450 KB/s for the BTC options alone (measured), so it is not used. Recompute bid / ask IV from the prices and the per-expiry forward if you need them.

**Layout and lifecycle.** `data/research/deribit_rec/{trades,tob,fwd}/YYYY-MM-DD/<CUR>_<HH>.parquet` (zstd, UTC hours; git-ignored; **not** the lake and not `config/schema.yaml`).

- Each flush (every minute, and just after each hour) rewrites the hour file from memory via temp file + rename.
- A restart inside an hour reads the file back first. If the schema changed, the old file is kept as `<CUR>_<HH>.pre<ms>.parquet`.
- `gaps.jsonl` logs start / down / up (with gap length) / trade backfill / instrument rollover / disk guard / prune / stop.
- `status.json` holds counters, MB by day and the MB/day estimate.
- Retention: date directories older than 60 days are pruned. Only `.parquet` / `.tmp` files under this root are ever deleted.
- Writing stops while the disk has less than 20 GB free.

**Robustness.**

- Instruments are refreshed every 10 min: new listings are subscribed, expired ones unsubscribed.
- Heartbeat: `public/set_heartbeat` every 30 s, answered with `public/test`. A connection silent for 90 s is reconnected, with backoff from 1 s up to 60 s.
- After any reconnect, and at start-up from the last trade on disk, missed trades are backfilled from `public/get_last_trades_by_currency_and_time`, deduplicated by `trade_id`, with `source = rest`.
- Quote state is cleared on disconnect. No snapshot is written while a currency is down: missed minutes are skipped, never filled in.

**Point in time.** Every component of a `tob` / `fwd` row was received (local clock) at or before `snap_ts`. A trade is known at `max(event_ts, recv_ts)`: the local clock was measured about 1 s **behind** Deribit on 2026-12-25 (see `fwd.clock_offset_ms`, estimated from `usOut` and biased low by the one-way latency). Backfilled trades are known only at their fetch time. `read_trades` / `read_tob` / `read_fwd` / `gaps` all take `as_of`.

**Operations.** `bash scripts/ops/desk_start.sh deribit_rec` runs `bin/atx-deribit-rec.exe deribit-rec` in a restart loop, logging to `logs/deribit_rec_YYYYMMDD.log`. The binary is a copy, so builds never lock it; refresh the copy after changing `crates/at-deribit`. There is no OS auto-start.

## Tardis.dev free samples (first day of each month)

**What we use.** Deribit option `quotes` (top-of-book bid / ask / sizes) for every first-of-month from 2019-04-01, and `options_chain` (bid / ask / mark IV, underlying) for 2020-01-01, 2022-01-01 and 2024-01-01. Downloaded without an API key from `https://datasets.tardis.dev/v1/deribit/{quotes,options_chain}/YYYY/MM/01/OPTIONS.csv.gz` (added 2026-12-24, block TCAL).

**Licence summary** (Tardis.dev Terms of Service, docs.tardis.dev/legal/terms-of-service, read 2026-12-24):

- **9.1** internal research and personal use, including trading analysis, is allowed;
- **9.2** no redistribution of the Data;
- **9.3** derived data may be shared only in research / reports or as aggregates of ≥ 10-minute candles;
- **9.4** the licence for sample data is perpetual;
- **9.5** no training of foundation models.

**Rules in this repo (it is public).**

- Tardis files and anything row-level derived from them stay under `data/` (git-ignored): `data/research/tardis_deribit/` (hourly aggregates and manifest) and `data/research/tcal/`. They are **never committed**.
- Reports carry aggregate statistics only.
- The raw `.csv.gz` is streamed from `data/raw/tardis_tmp/` and deleted after each day (`ai_trader.research.tcal.download`).
- **Scope.** First-of-month days only, so this is about 93 days of quotes. Full history needs a paid plan.

## IBKR historical data (TWS API, read-only)

_Added 2026-12-09 (agent IBKRDATA). Code: `src/ai_trader/data/ibkr/`; tests: `tests/test_ibkr_adapter.py`. Library: `ib_async` (maintained fork of ib_insync), installed into `.venv` with `uv pip install ib_async`; it is not in `pyproject.toml` yet._

**What it is for.** Longer, intraday and **bid/ask** history for the spread program (SPREADS3): MIDPOINT and BID_ASK bars let thin-leg trades (gold ETFs, BTC ETFs) be re-priced at quotes instead of stale last prices. The PAXG/IBIT edge measured on last prices is only an upper bound.

**Read-only guarantees.**
- Connects only to `127.0.0.1` with clientId **77**, `readonly=True` and `fetchFields=StartupFetchNONE`. No positions, orders, executions or account updates are requested at startup or later.
- `ReadOnlyIB` is an allowlist facade. Only `qualifyContracts`, `reqContractDetails`, `reqMatchingSymbols`, `reqHeadTimeStamp`, `reqHistoricalData`, `reqHistoricalSchedule`, `reqCurrentTime`, `isConnected`, `disconnect` and `sleep` pass. Everything else raises `ReadOnlyViolation`.
- After connecting, every order, account, position, PnL, execution, exercise or FA method on the `IB` object and on its low-level `Client` is replaced with a stub that raises. Tests cover this on a real `ib_async.IB` object.
- ib_async logs are kept at WARNING and pass through a filter that redacts account-like ids and non-loopback IPs. The same redaction runs on everything written to `data/ibkr/`.
- The SPY family is refused at the contract-builder level.
- Second, independent lock: turn on TWS **Read-Only API**.

**Enabling it in TWS.** File (or Edit) → Global Configuration → API → Settings:
- "Enable ActiveX and Socket Clients" ON
- "Read-Only API" ON
- Socket port: 7497 for paper, 7496 for live
- "Allow connections from localhost only" ON

IB Gateway uses 4002 (paper) and 4001 (live). `uv run python -m ai_trader.data.ibkr ports` shows which ports are open.

**Pacing** (`pacer.py`). IBKR's rules are kept with a margin:
- at most 55 weighted requests per 10 minutes, where BID_ASK counts double;
- no identical request within 15.5 s;
- at most 5 requests per contract and tick type in 2 s;
- a pacing-violation error blocks all requests for 10 minutes and then retries once.

**Cache and point in time** (`cache.py`).
- Raw chunks are stored as `data/ibkr/raw/<sid>/<WHAT>/<bar>/<end>_<duration>.parquet`. `<sid>` is the conid, or `CONTFUT_<sym>_<exch>` for continuous futures. Grid-aligned chunk ends (Monday 00:00 UTC for 5-min bars) keep older chunks stable, so re-runs only re-request the open window.
- `data/ibkr/contracts.json` maps keys to conids.
- `data/ibkr/permissions.json` holds the probe matrix.
- `data/ibkr/runs.jsonl` logs adapter, ib_async and server versions per session, never account data.
- Requests use UTC (`formatDate=2`, end `yyyymmdd-hh:mm:ss`).
- Bars are indexed by UTC start. `available_at` is the start plus the bar length for intraday bars, and the bar date + 1 day at 00:00 UTC for daily bars, which is conservative for every venue here.
- `read(key, what, bar, as_of=T)` returns only bars completed by T, drops bars that were still forming when fetched, and de-duplicates overlapping chunks (the newest fetch wins).
- **ADJUSTED_LAST is not point-in-time**: it is back-adjusted with factors known at fetch time (`df.attrs["pit"] = False`). Use TRADES for PIT work.
- BID_ASK columns are renamed to IBKR's semantics: `bid_avg` (time-averaged bid), `ask_avg`, `bid_min`, `ask_max`, plus the derived `mid_avg` and `spread_avg`.

**Request limits.**
- ADJUSTED_LAST and continuous futures can only be requested ending "now". They are fetched as one covering request.
- Continuous futures are IBKR-rolled and unadjusted, so roll gaps stay in the series.

```python
from ai_trader.data.ibkr import read
q = read("IBIT", "BID_ASK", "5 mins", as_of="2026-12-09T21:00:00Z")   # bid_avg, ask_avg, mid_avg, spread_avg
m = read("GLD", "MIDPOINT", "5 mins", as_of="2026-12-09T21:00:00Z", start="2026-11-01")
d = read("GLD", "TRADES", "1 day", as_of="2026-12-09")
```

```
uv run python -m ai_trader.data.ibkr probe            # permission matrix -> data/ibkr/permissions.json (resumable)
uv run python -m ai_trader.data.ibkr summary          # matrix as Markdown
uv run python -m ai_trader.data.ibkr pull --months 6  # SPREADS3 plan, only what the probe marked OK, < 3 GB
uv run python -m ai_trader.data.ibkr fetch IBIT BID_ASK "5 mins" --start 2026-06-01
uv run python -m ai_trader.data.ibkr wait --hours 3 --then probe,pull
```

### Permissions without market-data subscriptions

<!-- IBKR_MATRIX -->
_Probe not run yet: no TWS/Gateway API port was open on 2026-12-09 22:10–01:10 UTC. Run `probe` once the API is enabled._

## Known traps

1. **Survivorship.** `atx universe` uses *today's* listings and turnover. A historical universe must be rebuilt as of each date from our instrument snapshots plus historical turnover from bars. It must never come from today's list.
2. **TradFi perps.** Bybit lists stock, ETF and commodity perpetuals (`symbolType` = stock / ETF / commodity). They're excluded by `universe.symbol_types: [""]` and can be added back as cross-asset context.
3. **LLM-scored text in backtests.** Any modern-LLM sentiment score is contaminated for historical validation (ARCHITECTURE §3.7). Use lexicon or pre-cutoff models historically. LLM scoring is forward-only.
4. **Google Trends** re-normalises every query window. It's only usable if self-archived with identical queries.
5. **Rate limits.** Keep `rest_rate_limit_per_s` well under venue limits. GDELT returns 429 quickly.
