# DATAOPS 2026-12-29: flow_3s archive, cloud options, data refreshes, GX recorder

User approvals (main session, 2026-12-29):
1. archive the November-December flow_3s outside the lake before pruning starts, with no data loss;
2. restart the GX recorder;
3. download the listed data refreshes, keeping to the data rules.

Nothing was uploaded anywhere. `config/schema.yaml` was not touched, and nothing was written into `data/lake` except the
move of six stale `.tmp` files out of it (section 1.3). No data was deleted. The only deletions were this job's own
temporary trade-dump downloads, each removed after its aggregate was written and read back.

## 1. flow_3s archive

### 1.1 What is in the lake

- flow_3s holds 2026-11-07 .. today, linear and spot. There is no 2026-11-22 partition.
- Every cold day is one compacted zstd-6 file.
  - Linear: 8-138 MB a day in November; 280-770 MB a day since the 12-04 stream expansion; about 480-540 MB now.
  - Spot: 2-72 MB a day.
- Today (12-29) is still flush files (931 linear + 266 spot), and 12-28 was compacted this morning. Neither was touched.
- **Six stale `*.parquet.tmp` files (4.03 GB)** sat in linear 12-10..12-13. They were left by `flow maintain` runs that
  raced on 12-11..12-15 (LAKE-DUP §2).
- Lake total after the move: **20.76 GB of 50 GB** (`flow status`). Before: about 24.8 GB, because the .tmp files counted
  against the budget.

### 1.2 Copy (2026-11-07 .. 2026-12-27, i.e. through two days ago)

- `scripts/ops/archive_flow3s.py copy` copied **100 files (50 linear + 50 spot days), 17.87 GB**, byte for byte, to
  `data/archive/flow_3s/` with the same `venue=/category=/date=` layout.
- Per file:
  - sha256 of the source;
  - copy to `<dest>.part`;
  - sha256 of the copy;
  - the parquet footer row count of both;
  - a size check;
  - only then a rename into place and a line in `MANIFEST.jsonl` (path, bytes, rows, sha256, source mtime) and `SHA256SUMS`.
- **Result: 100/100 identical.** A second, independent pass (`archive_flow3s.py verify`) re-hashed every archived file
  against the manifest: 100/100.
- **No recompression.** The files are already sorted zstd-6, so zstd-9 would save little. A rewrite would add a lossless
  check for little gain, so the files were copied as they are.

### 1.3 Stale `.tmp` files

Duplicate check (DuckDB, row-content hash of every column; read-only; the files were not read as live data):

| file (linear) | rows | readable | vs the final partition file |
|---|---|---|---|
| 12-10, run 20261211T083232 | 11,809,555 | yes | identical multiset (0 rows either way, 0 keys missing) |
| 12-10, run 20261211T083243 | 11,809,555 | yes | identical multiset |
| 12-11, run 20261212T082133 | n/a | **no** (corrupt footer) | see below |
| 12-12, run 20261213T082918 | 16,461,461 | yes | identical multiset |
| 12-13, run 20261214T082809 | 17,930,504 | yes | identical multiset |
| 12-13, run 20261215T082215 | n/a | **no** (corrupt footer) | see below |

- **The two corrupt files** have `PAR1` at both ends, but the footer will not deserialise in pyarrow or DuckDB. They come
  from the *losing* copy of a race: runs 082133 and 082215 left only an empty `duckdb_tmp/` in `data/lake_backup/`.
- The *winning* runs (20261212T082132, 20261215T082216) moved the same input flush files to `data/lake_backup/<run>/` and
  verified their output by hash checksum (`manifest.jsonl` there).
- So no unique data can be inside the corrupt files, and they are kept anyway.
- **Move:** `archive_flow3s.py move-tmp` did sha256, then a same-volume rename, then sha256 again. All 6 files (4.03 GB)
  are now in `data/archive/flow_3s_tmp/`, with `MANIFEST.jsonl` (including the original lake path) and `SHA256SUMS`.
  `verify` passes 6/6. No `.tmp` remains in the lake.
- **Reader check:** `Lake.read_asof("flow_3s", as_of=2026-12-29T00:00Z)` was run for 8 symbols (BTC, ETH, SOL, XRP, DOGE,
  HYPE, GRAM, MAVIA) on each of 12-10..12-13, before and after the move. The sha256 of each Arrow IPC result was compared.
  **32/32 identical (921,600 rows).** That was expected: every reader globs `*.parquet` only.
- `flow maintain` was not running (its lock is free, and daily_ops runs at 08:20 UTC).

### 1.4 Restore procedure

1. Check the archive: `.venv/Scripts/python.exe scripts/ops/archive_flow3s.py verify` (or, from Git Bash,
   `cd data/archive/flow_3s && sha256sum -c SHA256SUMS`).
2. **A day that was pruned from the lake:** copy its directory back, e.g.
   `cp -r data/archive/flow_3s/venue=bybit/category=linear/date=2026-11-14 data/lake/flow_3s/venue=bybit/category=linear/`.
   - Do this only while no `flow maintain` runs (it starts at 08:20 UTC).
   - Note the budget: maintain prunes the oldest rolled-up days again as soon as the lake is above `storage.budget_gb`.
3. **To read without restoring:** point DuckDB at
   `read_parquet('data/archive/flow_3s/**/*.parquet', hive_partitioning = true)`, with the same per-key latest-revision
   rule as `Lake.read_asof` (storage.pit_order).
4. **The .tmp files:** `archive_flow3s.py move-tmp-back` renames them back, hash-checked. They are never needed for reads.
5. Archived file names keep the compaction run id. If maintain ever rewrites a cold day (e.g. LAKE-DUP proposal A), the
   next `copy` archives the new file next to the old one, and both stay.

### 1.5 Cadence (proposal, not built)

- **Weekly**, e.g. Mondays after daily_ops:
  `PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/ops/governor.py run --mb 400 --slots light --threads 1 --name archive_flow3s -- .venv/Scripts/python.exe scripts/ops/archive_flow3s.py copy`
  - It copies the new complete days (default `--through` = today - 2), skips archived files by manifest, and refuses
    below 20 GB free. Growth is about 3.5-4 GB a week.
  - As a desk loop, it would be one `start archive_flow3s '...'` line on the daily_ops pattern, gated to day-of-week 1.
- **Hard constraint before the next copy: disk.**
  - C: had 34.3 GB free after the archive, the Binance backup and all of today's downloads.
  - The lake can still grow from 20.8 to 50 GB (about +0.6 GB a day), and the GX recorder adds about 0.1 GB a day.
  - At that rate, C: reaches the 20 GB floor in about **2.5-3 weeks (around 2027-01-15..20)**, long before the lake
    starts pruning (around 2027-02-10).
  - The local archive brought that date forward by about a month. Before the lake grows into the floor, one of these is
    needed (the user's decision):
    - (a) move the archive off C: (cloud, section 2, or an external drive), then remove the local copy after a verified
      download test;
    - (b) lower `storage.budget_gb` to about 35 GB so pruning starts earlier (the archive keeps those days);
    - (c) free other space on C:.
  - deribit_rec and gx_rec stop writing below 20-21 GB free. The flow collector has no such guard.

## 2. Free cloud storage (research only; nothing uploaded)

Checked 2026-12-29 on the providers' pages.

| provider | free tier | egress | Windows tooling | private by default | fit for 18 GB + 3.5-4 GB a week |
|---|---|---|---|---|---|
| **Hugging Face** private dataset repo | **100 GB private storage** on a free account (hub docs, "Storage limits"); files < 200 GB recommended, < 10k files per folder | free downloads | `hf` CLI / `huggingface_hub` (pip, in .venv); resumable, chunked (Xet) uploads | a repo is private if created private (`--private`); public if not set | **all of it**, plus about 20 weeks of growth |
| Cloudflare R2 | 10 GB-month, 1M class-A / 10M class-B operations a month | **free** egress | S3 API: `rclone`, `aws s3`; Windows binaries | buckets are private; no public access unless enabled | about half (10 of 17.9 GB); then $0.0185 / GB-month (the price from 2027-01-01) |
| Backblaze B2 | first 10 GB free | free up to 3x the average stored, then $0.01/GB | `b2` CLI, `rclone`, S3 API | private bucket by default | about half; then $6.95 / TB / month (about $0.06/month for 8 GB more) |
| Google Drive | 15 GB, **shared with Gmail and Photos** | free (API quotas) | `rclone` (drive backend), desktop sync client | private unless shared | at most 15 GB, minus what the account already uses |

**Terms on exchange data.**
- Bybit's API terms say you must not commercially exploit the APIs (Bybit API Terms & Conditions). Our flow_3s is
  derived from Bybit's public websocket.
- A **private** bucket used only by the user is storage, not redistribution.
- A **public** repo or bucket would be redistribution of a derived exchange dataset. That must not happen. The repo is
  public, so keys, bucket names and repo URLs stay out of commits.
- Hugging Face's own terms make the uploader responsible for having the rights to the content. Private use is fine.
- Tardis files (`data/research/tardis_deribit`, `tcal`) must never go to any cloud store (Tardis ToS 9.2 forbids
  redistribution). Keep them out of any sync set.

**Recommendation.**
- Use a **private Hugging Face dataset repo** as the off-site archive. It is the only free tier that holds the whole
  archive and months of growth.
- It is parquet-native, free to download, and the CLI works on Windows from the existing .venv.
- Optional: a second copy of only the most valuable subset (spot + the 20 Tier-A linear symbols) on **Cloudflare R2**
  (10 GB, free egress), so no single provider holds the only copy.
- R2 and B2 alone cannot hold the archive inside their free tier.
- Risk: free tiers change. The archive must stay verifiable (SHA256SUMS goes up with the data), and the local copy goes
  only after a full download-and-verify test.

**Steps for the user (Hugging Face).** The user already has an account.
1. huggingface.co → Settings → Access Tokens → "New token", type **Fine-grained**. Give it write access to one repo only
   (create the repo first in step 2). Copy the token.
2. Create the repo as **private**:
   `.venv/Scripts/hf.exe repo create ai-trader-flow3s --repo-type dataset --private`
   (or on the website: New → Dataset → Private).
3. Put the token in `.env` only: `HF_TOKEN=hf_...`. Never commit it, never paste it in a chat or a report.
4. Upload when the user decides (not done here):
   `.venv/Scripts/hf.exe upload <user>/ai-trader-flow3s data/archive/flow_3s . --repo-type dataset --private`
   - `upload` resumes and splits into commits automatically.
   - Then download into a scratch folder and run `sha256sum -c SHA256SUMS` there before removing anything local.

**Steps for R2 (optional second copy).**
1. Create a Cloudflare account → R2 → enable (a card is required even for the free tier) → create the bucket.
2. R2 → Manage API tokens → "Object Read & Write" for that bucket only.
3. In `.env`: `R2_ACCESS_KEY_ID`, `R2_SECRET_ACCESS_KEY`, `R2_ENDPOINT=https://<account_id>.r2.cloudflarestorage.com`.
4. `rclone config` → type `s3`, provider `Cloudflare`, keys from `.env`.
   Then `rclone copy data/archive/flow_3s r2:<bucket>/flow_3s --checksum`.

## 3. Data refreshes

All public endpoints, no keys. Rate limits were kept: Bybit at 8 requests/s per process (IP limit 600 per 5 s), Binance
funding at 1 request/s, data.binance.vision through relx_data's shared throttle, and public.bybit.com one file per worker.

| # | item | status | path | size |
|---|---|---|---|---|
| C1 | Bybit / OKX / KuCoin announcements, 2026-11-27 → 2026-12-29 10:50 UTC | done | `data/research/wmn/events_refresh.parquet` (+ `wmn/feed/`) | 1.5 MB (+ 0.15 MB vintage) |
| C2 | All-perp Bybit: daily klines, funding, 4h OI, every USDT perp incl. closed, from 2024-12-01 | done | `data/research/allperp/` | 56 MB |
| C3 | Bybit 1m mark-price klines, 25 coins, 2026-11-01 → 2026-12-29 11:19 | done | `data/research/markk/` | 22.1 MB |
| C4 | Binance: funding 12-01 → now; 1m klines 12-20 → now; metrics; 1h panel | done (7 bn1h files held back, section 3.4) | relx + casclong (section 3.4) | 72 MB klines + 16 MB metrics downloaded; 0.8 MB funding |
| C5 | Bybit trade dumps → per-stop-event tape aggregates, mid + illiquid, 11-07..12-28 | done | `data/research/mstape/` | 83 MB kept (17.2 GB streamed and deleted) |

### 3.1 Announcements (`src/ai_trader/research/annfeed.py`)

- It reuses the WMN scraper's endpoints, parsers and event builder (`wmn_data.fetch_kucoin_ann`, `build_events`).
- Bybit and OKX pages are read until a whole page is older than the cutoff minus 10 days.
- **`events.parquet` (read by WMN, LIFE, LEADS-2) is not modified.**
- The refreshed feed is `events_refresh.parquet`: all 17,464 old rows, byte-equal (checked by frame equality), plus 188
  new announcement rows with `known_ts` after the WMN build (2026-11-27 22:40:19 UTC):
  - 154 Bybit, 29 KuCoin, 5 OKX;
  - 37 of them delistings.
- Rows published before the cutoff that the old scrape lacked would go to `feed/late_seen.parquet`, never into history.
  There were 0.
- Each fetch keeps its raw items (`feed/raw/ann_<stamp>.json.gz`) and the instrument list used for tagging, as its vintage.
- **OKX** returns little: the newest item is 12-15, and the 11-27 scrape already ended at 11-10.
- **LIFE later read (2027-08-02):** `life/data.py` reads `wmn/events.parquet`. At the read, either point `WMN` at
  `events_refresh.parquet` or copy it over after a backup. That is a one-line change for the reader. It was left alone
  here so the registered H-LIFE-1 inputs stay frozen.
- **Proposed daily loop** (not added): 01:50 UTC,
  `PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/ops/governor.py run --mb 600 --slots light --threads 1 --name annfeed -- .venv/Scripts/python.exe -W ignore -m ai_trader.research.annfeed refresh`
  (idempotent; the cutoff is the previous fetch time).

### 3.2 All-perp collector (`src/ai_trader/research/allperp.py`)

- Universe: every Bybit USDT LinearPerpetual whose life overlaps 2024-12-01 → now, Trading and Closed, crypto and TradFi
  (`type` kept so filters are applied downstream). Pre-listing perps and SPYUSDT are excluded.
- **Universe:** 1,127 perps: 839 Trading, 288 Closed. By type: 581 crypto, 205 innovation, 259 stock, 70 ETF,
  8 commodity, 4 forex.
- **Daily klines:** 446,546 bars (20.1 MB), through the 2026-12-28 bar. 3 short-lived closed perps have no bars.
- **Funding:** 2,385,886 settlements (13.4 MB), through 2026-12-29 11:00 UTC.
- **4h OI:** 2,174,079 rows (16.1 MB) on 1,124 perps. Three tiny closed perps answer retCode 10001 (no OI): DATAOLD01,
  LITENTRY, MONPRO.
- **Check:** BTCUSDT funding matches altwk's 2,244 overlapping settlements exactly.
- Run time 52 min, 0 throttles.
- It writes nothing into `altwk/raw` or `casclong/by1h`, which registered studies read. The files use the altwk column
  layout (`funding`: ts, rate; `oi_4h`: ts, oi), so FIX's later read (`fix/common.py ALTF`) and LIFE's (`life/data.py
  ALTF`, `BY1H`) can be pointed at `data/research/allperp/` with a path change.
- `instruments/<YYYYMMDD>.json.gz` keeps the daily raw instrument list. This is the survivorship record, since delisted
  perps vanish from the API.
- 1h klines were not downloaded (about 300 MB for this universe). Daily bars cover LIFE's daily features.
- **Proposed daily loop** (not added): 00:40 UTC,
  `PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/ops/governor.py run --mb 700 --slots light --threads 1 --name allperp -- .venv/Scripts/python.exe -W ignore -m ai_trader.research.allperp update`
  (incremental: a few requests per live symbol; closed perps are skipped once complete).

### 3.3 Mark-price klines (`src/ai_trader/research/markk.py`)

- 25 symbols: the 23 long-history research perps in `settings.yaml live.symbols`, plus XAUUSDT and TSLAUSDT (TradFi names
  whose stops the desk has used).
- Coverage: 84,200 closed minutes each, 2026-11-01 00:00 → 2026-12-29 11:19 UTC, no gaps.
- Proposed loop: none needed for X01. To keep it current: `-m ai_trader.research.markk update`, daily.

### 3.4 Binance (`relx_data` + `src/ai_trader/research/bnrefresh.py`)

- **Backup first:** every file the refresh rewrites was copied, sha256-verified, to `data/archive/bn_pre_refresh_20261229/`
  (1,440 files, 1.94 GB): 2026 kline year files, metrics, bn1h, relx manifests, plans and universe. Manifest:
  `data/archive/bn_pre_refresh_20261229.MANIFEST.jsonl`.
- **Funding 12-01 → now:**
  - Binance publishes funding only as monthly archives, so December comes from REST `fapi/v1/fundingRate`.
  - Output: `data/research/relx/binance_funding_rest/<SYM>.parquet`. Same columns and dtypes as `binance_funding`; ts on
    the minute grid; interval_h inferred from the settlement gap.
  - 167 perps, 26,257 settlements, 0.56 MB.
  - 13 perps returned nothing (delisted or renamed on Binance): AI16Z, B3, BNX, FTM, IP, MEMEFI, OM, PROMPT, PTB, TON,
    UXLINK, VINE, XCN.
  - Kept apart from the checksummed archive files. `relx_data funding` brings the archive copy when the December monthly
    file appears.
- **1m klines and metrics:** `relx_data plan`, `klines`, `metrics` and `funding` (the existing checksummed pipeline,
  data.binance.vision daily zips, keyed by manifest).
  - Klines: 180/180 ok, 3,176 requests, 72 MB, 0 throttles. 164 perps now end 2026-12-28 23:59 UTC and 14 end 12-27
    23:59 (their 12-28 daily zip is not out yet); one stopped in July (delisted).
  - Metrics: 180/180 ok, 16 MB.
  - Funding archive: no new monthly file yet.
  - **Old-row check against the backup:** all 179 kline year files are identical on every old timestamp. 173 of 180
    metrics files are identical too.
  - The other 7 (EOS, NEAR, XMR: 2023-12-18; SAND, SUI, XLM, ZEC: 2023-12-13) each gained 279 rows: a 2023 daily metrics
    file that was missing before (a failed or mid-revision download in the 12-20 run) is now in. No old row changed or
    disappeared.
- **1h panel:** `bnrefresh bn1h` rebuilt `casclong/bn1h` with `casclong.data.bn_hourly`. A file was replaced only if
  every hour already on disk came out identical.
  - 157 files were extended to 2026-12-28 23:00 UTC; 16 were already complete (delisted).
  - The 7 perps above were **not replaced**, because their gap-filled 2023 metrics day adds OI on 23 old hours. Their
    refreshed frames are in `casclong/bn1h_refresh/<SYM>.parquet` (11 MB). The old `bn1h` files stay as they were, so
    registered studies see unchanged inputs. Adopting them is the desk's call. The 4h panels (`bn4h`) are study outputs and were not
  touched.
- **Proposed daily loop** (not added): 03:10 UTC,
  `for c in plan klines metrics funding; do ... -m ai_trader.research.relx_data $c --workers 4; done; ... -m ai_trader.research.bnrefresh funding; ... -m ai_trader.research.bnrefresh bn1h`
  (each under `governor.py run --mb 1200 --slots light --threads 1`).

### 3.5 Millisecond tape for COSTAUD's stop events (`src/ai_trader/research/mstape.py`)

**Data preparation only. No pooled number, quantile, test or verdict was computed.**

- Events: 699,405 stop triggers in COSTAUD's `meas/full/stop` whose decision is mid tier (210,266) or illiquid tier
  (489,139), on 170 symbols and 3,062 symbol-days.
  - SPYUSDT is refused, as everywhere in the repo. COSTAUD's tiers include it, and the first run processed part of it
    before the refusal was added. That partial file was moved out of the dataset to `data/archive/mstape_refused/`
    (kept, not deleted).
- Per event, from `public.bybit.com/trading` day files:
  - the first print at or through the level in [trigger candle - 6 s, + 13 s);
  - its time, price, taker side, RPI flag and gap;
  - the last print 0 / 100 / 300 / 1,000 / 3,000 ms later;
  - exit-side VWAP, notional, count and worst price over 1 s and 3 s;
  - the VWAP and time to fill the tier notional (USD 100 mid, USD 50 illiquid).
- Streaming: one day-file per worker (3 workers) is downloaded to `data/raw/mstape_tmp/` and its size checked against
  Content-Length. It is parsed in 16 MB chunks, keeping only window prints. The day's rows are appended to
  `events/<SYM>.parquet` (atomic rewrite, read back by row count). Then the raw file is deleted.
- A download that would leave less than 20 GB free is refused, and the run stops.
- **Result:**
  - 699,405 event rows on 699,405 planned: no duplicates, none missing.
  - 170 per-symbol files, `events/<SYM>.parquet`, 76 MB, plus `events_index.parquet` (9 MB).
  - 3,062 day-files streamed (17.2 GB), every one deleted after its rows were read back. `data/raw/mstape_tmp/` is empty.
  - Free disk never went below 34.3 GB.
  - The first run hit 6 transient download failures (5 symbols plus SPY). The resume run completed the 5 symbols.
- Data-quality facts only, not a statistic of any target:
  - A through-print was found for 99.87 % of events.
  - On the GRAMUSDT test, the trigger print fell 27-2,980 ms after the 3 s candle start (1st-99th percentile), so candle
    and tape timing agree.
- **Proposed loop:** none. This is a one-off prep for a registered read. A forward version would run `plan` + `run` after
  a COSTAUD-style event refresh.
- `data/research/mstape/events/GRAMUSDT/` holds the per-day files of the first test run (944 KB). They are folded into
  `GRAMUSDT.parquet` and kept.

## 4. GX recorder

- `start gx_rec '...'` was added to `scripts/ops/desk_start.sh` on the deribit_rec pattern:
  - restart loop;
  - loop log `logs/gx_rec_YYYYMMDD.log`; heartbeat `logs/gx_rec.log`;
  - ends 2027-03-01, after the 2027-02-15 forward-test read.
- at-gx has no disk guard, so a side loop writes `STOP_gx` (the binary's clean stop) while C: has less than 21 GB free.
  The loop only restarts above about 22 GB.
- Started 2026-12-29 11:08:55 UTC (`bash scripts/ops/desk_start.sh gx_rec`).
  - It recovered and merged the parts of the run that died on 2026-12-18 01:30 UTC.
  - It writes `data/research/gx/raw/<table>/date=2026-12-29/`: 0 errors, about 30 chain polls a minute, 322 live symbols.
- Public REST only, no keys, no orders.
- The gap 2026-12-18 01:30 → 2026-12-29 11:09 is lost (it cannot be backfilled).

## 5. Problems and notes

- **Disk** (section 1.5) is the one open risk. It needs a user decision before mid-January.
- No permission refusals.
- The corrupt `.tmp` footers (section 1.3) were kept, not repaired.
- `research/hypotheses.yaml`, `research/PIPELINE.md` and the registered study inputs (`wmn/events.parquet`,
  `altwk/raw`, `casclong/by1h`, `bn4h`) were not modified.
