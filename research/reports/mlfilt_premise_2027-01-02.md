# MLFILT premise D-MLFILT-P: point-in-time entry features, a purged monthly walk-forward and calibrated null lines on the frozen Bybit-only spec A stream (RB-1, PS-1(d), IP-1)

**Status.** Premise only (IDEATION-23 2027-01-02b, commit 47a6c07, programme 7 MLFILT; section 6 id 13 and section 7 row 8; charter v4). It is committed alone, before registration and before any MLFILT statistic. Not computed: the real filter (no learner was fitted on the real labels), its kept set, D = mean net R (kept) - mean net R (all), any hedged-R or liquid-tercile version of D, and any group mean of net R. Nothing was downloaded or installed. There were no writes to the lake, config, crates, desk code, scripts/ops, frozen code, the engine, gates or desk loops. No process was started or stopped.

**Inputs (read only).** BYSTREAM's frozen stream (data/research/bystream/stream.parquet, sha256 cc24e2850ee84d56; `bystream.common.gate` passes). casclong/by1h bars for the stream's 552 coins and BTCUSDT (`specliq.common.read_bars`); none missing. `captrue.data.coin_stream` (frozen) for spec A's zoo_ew signal at each entry close, BTC's included. SPECLIQ's features.npz (liquidity tercile, basket-hedged R) and CLUSBR's features.npz (cluster breadth B), both sha-gated by their premises. `ws12_meta.trades()` for the H-WS12-6 code check. Code: src/ai_trader/research/mlfilt/ (common, premise; run.py and later.py are frozen at this commit). Outputs: data/research/mlfilt/ (1.8 MB). Governor light slot, `--mb 1200`, 1 thread.

## 1. RB-1 reproductions (all exact)

| stored number | source | reproduced |
|---|---|---|
| trades 9,371 / 2,375; closed 9,253 / 2,140; open at the end 118 / 235; coins 531 / 350 | D-BYSTREAM-P premise.json | equal |
| liquidity terciles IS 3,114 / 3,155 / 3,102, HO 774 / 801 / 800, and every trade's label (11,746) | SPECLIQ features.json / features.npz | equal (labels identical) |
| SPECLIQ's young count IS 2,794 / HO 86 | SPECLIQ features.json | equal |
| the entry rule: \|s\| >= 0.30 at the entry close with sign = side, and sigma at entry | frozen stream vs `captrue.data.coin_stream` | 11,746 / 11,746; sigma relative difference 0 |
| H-WS12-6's fold-covered trades on bn: IS 4,172, HO 293 | results row 2026-11-27 (ws12_meta, quarterly folds from 2023Q1, training >= 200) | equal |

H-WS12-6's accepted / rejected split (1,521 / 2,651 IS; 121 / 172 HO) was not re-fitted. Its feature table (data/research/ws12/meta_features.parquet) is not on disk, and rebuilding it writes outside data/research/mlfilt. The trade counts are the code check the ideation asked for.

## 2. Features, origins and coverage (conditioners only; no outcome read)

- **Features (registered, eight).** All are known at the entry's 4h close:
  - `sig`, spec A's \|s\|;
  - `lsig`, log sigma;
  - `liq`, the percentile rank of the trailing 30-day quote volume (days D-30 .. D-1) among the stream coins valid that day;
  - `young`;
  - `side`;
  - `brd`, CLUSBR's B, with 0.5 where the trade does not qualify (IS 1,327 and HO 314 qualify);
  - `btc`, side x BTC's zoo_ew signal at the same close;
  - `beta`, the OLS beta of the coin's hourly log returns on BTC's over the 720 hours before the close, needing at least 240 paired hours.

  Every feature is finite for every trade. Beta coverage is 100 %, because spec A's warm-up means every traded coin has at least 80 days of bars. VIF is at most 1.23.
- **Walk-forward (registered).** There is one origin per month start. The training set for an origin is the closed trades that entered before origin - 30 days and exited before the origin: no label ends inside the test month, and there is a 30-day embargo. The first origin is the first month start with at least 1,000 such trades, which is 2025-06-01 (1,384). That gives 19 origins. IS has 13 origins (2025-06 .. 2026-06) and 6,957 closed test trades. HO has 6 origins (2026-07 .. 12) and 2,140 closed test trades, with the training window still expanding. Entries from 2025-02 to 2025-05 are used for training only. Features are imputed with training-fold medians and standardised inside each fold. The primary learner is an L2 logistic regression (C 1) on 1{net R > 0}. A test trade is kept if its score is above the median of the training fold's scores.
- **Per-origin coverage.** Shorts make up 29-74 % of test trades from month to month, which is why side mix is reported with every result. Young test trades number 7-84 per origin.

## 3. PS-1(d): fixes made before registration

| fix | evidence (real design) |
|---|---|
| **(1) The stop distance is not a feature.** | \|entry - stop\| / entry equals 1 - exp(-3.96 sigma) for longs and exp(3.96 sigma) - 1 for shorts (max abs difference 2.2e-16). With it, VIF reaches 371 for log sigma and 373 for the stop distance. It was dropped, leaving eight features instead of the ideation's nine. |
| **(2) The age proxy is censored at the by1h start.** | SPECLIQ's flag (first bar less than 180 days before entry) marks every coin as young for entries before 2025-05-30, because all files start on 2024-12-01. That is IS 2,794. The registered `young` requires a listing inside the window (first bar after 2024-12-02), which gives IS 763 and HO 86. |
| **(3) The ideation's null rule is miscalibrated: raw D against the q95 / q05 of the pipeline re-run on labels permuted within entry months.** | On permuted outcomes that null's D has a spread of only 0.019 R (IS). Learners with no signal (trained on shuffled labels) read on real R spread 0.040 R when the shuffle is within months and 0.12 R when it is global; the whole-block bootstrap spreads 0.093 R. The features carry large outcome-relevant structure, so a random direction in feature space already moves D by about a tenth of an R. The ideation rule therefore falsely passes 35-41 % and falsely contradicts 32-40 % of those worlds in IS, and 27-37 % / 23-63 % in HO. It is replaced by studentized t lines (below). The permuted-label family stays as one family, **centred at its own mean**. This is SPECLIQ's fix (2): a within-month permutation keeps the between-month part. **Seen (disclosed):** the sign of that centre is negative for net and hedged R and positive for the liquid tercile, in both segments; no number was printed. |
| **(4) A bare CR1 t is miscalibrated.** | At 1.645 it falsely passes 11.5 % (IS net, global-shuffle learners), 16 % (HO net, block bootstrap) and 29 % (HO hedged R, global shuffle), and falsely contradicts up to 16 % (HO net). The lines are the widest over five families. |
| **(5) The HO rule is stricter than 'sign agreeing'.** | HO supports only if IS supports and HO passes its own calibrated line (the house rule: SPECLIQ, CLUSBR). HO sign agreement is reported beside it, without verdict weight. |

**The statistic (registered).** D = mean net R (kept) - mean net R (all test trades, closed), per segment. The se is the linearised CR1 over 30-day entry blocks from the segment start (IS 18 blocks, HO 6). t = D / se.

**Null families (registered; lines = widest q95 / smallest q05 of t\*).**
1. `perm_month`: 1,000 worlds. The whole logistic pipeline is re-run on outcomes permuted within entry months, and D is read on the permuted R. The family is centred.
2. `shufm_real`: the same fits, read on real R. This is a no-signal learner.
3. `shufg_real`: 1,000 worlds. Labels are shuffled over the whole stream and D is read on real R.
4. and 5. `blockboot+` / `blockboot-`: a whole-block bootstrap of the CR1 unit on kept / not-kept-centred R, both skews. In the premise it uses 2,000 worlds per skew on 20 placebo kept sets. **At run time the same bootstrap is re-drawn on the real kept set (2,000 per skew), and the final lines are the wider of the two.**

Every family's size under the lines is at most 5 %.

| cell | IS hi / lo | HO hi / lo |
|---|---|---|
| **net R (verdict)** | **2.130 / -1.995** | **3.797 / -3.812** |
| hedged R (arm) | 3.026 / -2.992 | 3.722 / -4.810 |
| liquid tercile, net R (arm) | 2.366 / -2.312 | 3.007 / -3.480 |

## 4. IP-1 power (premise; planted on each family's centred worlds)

Each cell gives the minimum over families, then the block-bootstrap families (+ / -), then DCHK22's 0.5 haircut of the minimum.

| cell | +0.05 R per trade | +0.10 R (the kept book's break-even against the stream's loss) |
|---|---|---|
| IS net | 0.00 / 0.10-0.12 / 0.00 | **0.16** / 0.25-0.27 / 0.08 |
| HO net | 0.01 / 0.08-0.09 / 0.01 | **0.05** / 0.11-0.13 / 0.02 |
| IS hedged | 0.00 / 0.09-0.13 | 0.12 / 0.34-0.39 |
| IS liquid tercile | 0.01 / 0.09 | 0.19 / 0.22-0.23 |
| HO liquid tercile | 0.15 / 0.16-0.20 | 0.25 / 0.29-0.38 |

The ideation's placeholder was 0.25. IS power at the break-even effect is 0.16 (0.25-0.27 on the block families), or 0.08 after the haircut. **HO power is below 0.5, so IP-1 registers a later read** (2027 H1 entries, read on or after 2027-09-14, blocked on a by1h refresh, the user's decision).

## 5. Light slot (runtime and RAM)

Timing was measured on shuffled labels only. One 19-origin pipeline takes 2.4 s with logistic (including imports), 0.07 s with ridge, 2.9 s with LightGBM (depth 3, 200 trees, one seed) and 4.0 s with the MLP (16 units, early stopping). Peak RSS was 197 MB. The 1,000-world nulls (2,000 pipelines) took 272 s at a peak of 195 MB. The run's arms (5 seeds each, plus 100 / 100 / 1,000 shuffled-label worlds for LightGBM / MLP / ridge) fit well inside `--mb 1200`.

## 6. Checks (11 / 11)

The checks are:
- the BYSTREAM gate and counts;
- SPECLIQ's terciles and young count reproduced;
- the entry rule and sigma re-derived;
- no by1h file or coin stream missing;
- every feature finite except beta;
- beta coverage at least 90 %;
- at least 12 IS origins;
- VIF at most 5;
- the lines calibrated (every family at most 5.5 %);
- the light slot.

premise.json records the sha256 of the stream, BYSTREAM's premise, SPECLIQ's and CLUSBR's features.npz, MLFILT's features.npz and the stored null t samples. run.py refuses to start if any of them changed.

## 7. Caveats and mistakes

- **One regime.** Test entries run 2025-06 .. 2026-06, with HO in 2026H2. There is one cost model, and one frozen stream shared with SPECLIQ, CLUSBR and CLUSEXIT, so the ids are not independent. Trades still open at the data end are excluded from training and evaluation (118 IS / 235 HO).
- **Capacity (DCHK22).** The Bybit-only stream is capacity-bound: the median entry hour has 48k USD of quote volume. A filter result on the whole stream is therefore information. Money questions apply only to the liquid-tercile arm or to a larger-venue replay.
- **Family.** The registry label is `ml_models`, H-WS12-6's label, which `ledger.family_of` maps to FORECAST (1,760 trials; PROGRAM 14,114 at 2027-01-02). The ideation also allowed TRISK -> TREND_OVERLAY for overlays; the spec's choice is kept.
- **Mistakes (disclosed).**
  - One bare `python3 -` with an empty heredoc ran outside the governor. It was a fallback chain in a shell command and did nothing (no input, no output).
  - Two smoke tests ran under the governor with every save redirected to print, so nothing was written:
    - the null pipeline with 4 worlds;
    - run.py on a scrambled stream, with net R and hedged R replaced by t(3) noise.
