# SPECLIQ premise D-SPECLIQ-P: liquidity terciles, side and basket-hedged R on the frozen Bybit-only spec A stream (RB-1, PS-1(d), IP-1)

**Status.** Premise only (IDEATION-23 2027-01-02b, commit 47a6c07, programme 2 SPECLIQ; section 7 row 2; charter v4). It is committed alone, before registration and before any SPECLIQ statistic. Not computed: the top-minus-bottom difference in net R, the short-minus-long difference in hedged R, the floor book's R per day, and any group mean of net R, hedged R or gross R. Nothing was downloaded. There were no writes to the lake, config, crates, desk code, scripts/ops, frozen code, the engine, gates or desk loops. No process was started or stopped.

**Inputs (read only).** BYSTREAM's frozen stream (data/research/bystream/stream.parquet, sha256 cc24e2850ee84d56; `bystream.common.gate` passes). casclong/by1h bars (ts, close, qv) for CAPTRUE's 595 coins, including the stream's 552 coins; no file is missing. The frozen book: `bybook.common.candidates / run_book / replay_world / diff_stat` on `edge20.book.run_book`. `edge20.common.t_stat / boot_worlds`, `stresscorr.data.valid_bars`, and `trend_sleeves.net_r`'s cost model (config read, never written). DCHK22's `dchk22.notional.by_rows / summarise`. Code: src/ai_trader/research/specliq/ (common, premise; run.py and later.py are frozen at this commit). Outputs: data/research/specliq/ (1.3 MB). Governor light slot, `--mb 1000`, 1 thread.

## 1. RB-1 reproductions (all exact)

| stored number | source | reproduced |
|---|---|---|
| trades 9,371 / 2,375; closed 9,253 / 2,140; open at the end 118 / 235; coins 531 / 350 | D-BYSTREAM-P premise.json | equal |
| 3-slot first-come book: refused mean -0.1116 / admitted +0.0844 R, IS (nF 9,146, nA 107); HO -0.136 / +1.571 (2,119 / 21); D and CR1 se | BYBOOK res.json (seen, printed in BYBOOK's report) | max abs difference 0.0 |
| D-SPECA-NOTIONAL (by): 11,746 trades, 11,745 used, median entry-hour quote volume 48,475 USD; capacity lines; risk-sized share at equity 10k | DCHK22 d_speca_notional.json | equal |

## 2. Features and census (conditioners only; no outcome read)

- **Liquidity tercile (registered).** For each stream coin and entry day D, T is the sum of daily by1h quote volume over days D-30 .. D-1, so it is known before the entry day. A coin is valid on D if its first bar is on or before D-30 and its last bar on or after D-1. The tercile is floor(3 rank / n) among the valid stream coins that day. Every trade gets a tercile.

| segment | low / mid / top (trades) | closed | short / long by tercile | median T30 (USD, 30 days) low / mid / top |
|---|---|---|---|---|
| IS (entries 2025-02 .. 2026-06) | 3,114 / 3,155 / 3,102 | 3,051 / 3,131 / 3,071 | 1,782 / 1,332; 1,826 / 1,329; 1,876 / 1,226 | 14.3M / 47.4M / 187M |
| HO (2026-07 .. 12-18) | 774 / 801 / 800 | 721 / 722 / 697 | 363 / 411; 419 / 382; 484 / 316 | 7.2M / 19.5M / 81.3M |

  The top tercile's median is 187M USD per 30 days in IS, about 260k USD an hour, against 48k for the whole stream's entry hour (DCHK22). So even the top tercile is thin at fund size.
- **Pilot counts (IDEATION-23 section 2: IS 3,096 / 3,185 / 3,090, HO 769 / 804 / 802).** They are reproduced only to within 0.9 % per cell. The pilot script is not on disk. I tried three variants (no validity rule; first bar only; a traded-that-day cross-section) and none matches. The 595-coin cross-section gives 3,115 / 3,157 / 3,099. **Disclosed.** The registered definition is the one above.
- **Listing age.** A trade counts as young if its coin's first by1h bar is less than 180 days before the entry, counted in days. This gives IS 2,794 and HO 86, exactly the pilot's numbers. A millisecond count gives 2,799 and was replaced.
- **Label persistence.** 62 % of trades' coins have the same tercile 30 days later and 54 % 90 days later.
- **Basket and hedged R.** The basket is the equal weight of the 552 stream coins' hourly log returns. It uses consecutive valid bars only, drops each coin's first 24 returns and any |r| > 1, and needs at least 10 coins in an hour. For a trade, hR = net R - side x (basket log move from entry to exit) / (|entry - stop| / entry). Every closed trade has hR. Gross R inverts `net_r` (peg entry) for the exit price; a unit test checks the round trip. The hour-before-entry quote volume is found for every trade.

## 3. PS-1(d): the ideation's rules are miscalibrated; fixes made before registration

The reading for every id is the studentized t = D / se, with the linearised CR1 se over 30-day entry blocks (IS 18 blocks, HO 6). It is read against null t* samples from several families, and the registered lines are the largest q95 and the smallest q05 over the families. Each family has 1,000 worlds (the book's have 500).

- **LIQ families:** labels permuted within 30-day blocks; labels from circularly shifted days (shift of at least 30 days); renamed coins (each coin takes a random coin's tercile on the same day); coin-block bootstrap; entry-day bootstrap; whole-block bootstrap. The three bootstraps resample group-centred R with both skews.
- **SIDE families:** labels permuted within weeks and within 30-day blocks; coin, day and whole-block bootstraps, both skews.
- **Book families:** placebo floors (the top third replaced by permuted, day-shifted or renamed-coin labels); within-day arrival replay (centred); whole-block bootstrap of the centred daily difference, both skews.

| fix | evidence (real design, true D = 0) |
|---|---|
| **(1) The ideation's liquidity null, 'the coin's own tercile on circularly shifted days', is not a null.** | Coin liquidity is persistent: the shifted labels agree with the real ones for 52 % of trades (IS; HO 50 %) against 33 % by chance, so the coin-to-outcome link survives. Replaced by renamed coins and day-shifted trade labels. |
| **(2) A within-block label permutation is a null of 'no within-block difference', centred at the between-block (time-composition) part of the real D, not at 0.** | On zero-centred worlds, the ideation's label-swap rule (raw D against the permutation's q95 / q05) gives: **LIQ** IS false contradiction 27-44 %, false pass 0.2-9 %; HO false pass 11-30 %. **SIDE** (week swap) false pass 98-100 % on every zero-centred family, IS and HO. Fix: permutation families enter the lines centred at their own mean (shape and tails only). **Seen (disclosed):** these rates reveal the sign of the between-block component. It is positive for top-minus-bottom net R in IS (months with more top-tercile trades earn more) and strongly negative for short-minus-long hR (weeks heavy in shorts have low hedged R). Neither number was printed; the sign is stated here. The within-block / within-week differences are arms in run.py, with no weight. |
| **(3) The coin and entry-day bootstraps condition on the calendar and understate the sampling spread of a 30-day-block CR1 t.** | Their t* q95 is 0.6-1.2. A whole-block bootstrap of the CR1 unit (duplicates as separate clusters) has q95 / q05 of +2.31 / -2.30 (LIQ IS), +2.78 / -2.80 (SIDE IS), +11.3 / -10.8 (LIQ HO) and +4.4 / -4.6 (SIDE HO). **A bare CR1 t at 1.645 falsely passes 9.6 % (LIQ IS), 17.4 % (SIDE IS), 32 % (LIQ HO) and 16 % (SIDE HO) on those worlds, and falsely contradicts up to 31 %.** The whole-block family, both skews, is added to every id; it sets every line. |
| **(4) OVL: the admission-order (replay) null alone** | The replay spread is narrower than the block bootstrap's: a bare t falsely passes 6.8 % (IS) / 11 % (HO) on replay worlds and 38 % on HO block worlds. The lines are the widest over the six book families. |

**Registered lines (t).** Every family's size under them is at most 5 % by construction; the assemble check allows up to 5.5 %.

| id | IS hi / lo | HO hi / lo |
|---|---|---|
| MEC-SPECA-LIQ-BY | 2.314 / -2.298 | 11.262 / -10.773 |
| MEC-SPECA-SIDE-BY | 2.776 / -2.795 | 4.449 / -4.596 |
| OVL-SPECA-LIQBOOK-BY (3 slots) | 1.738 / -2.040 | 6.491 / -6.212 |

## 4. IP-1 power (premise; planted on each family's null worlds)

The first number in each cell is the minimum over families; the number after the slash is the whole-block family, + skew / - skew. DCHK22's 0.5 haircut for dependence-heavy by-stream rules is stated beside.

| id | effect | IS | HO |
|---|---|---|---|
| LIQ (top - bottom net R) | +0.2 R (slope +0.1 per tercile step) | 0.36 / 0.61-0.71 (haircut 0.18) | 0.00 / 0.16 |
| LIQ | +0.4 R (slope +0.2) | 0.97 / 0.98-1.00 (haircut 0.48) | 0.00 / 0.27 |
| SIDE (short - long hR) | +0.1 R | 0.00 / 0.24 | 0.00 / 0.07 |
| SIDE | +0.2 R | 0.00 / 0.37 (perm30 0.83) | 0.00 / 0.09 |
| BOOK (3 slots; 96 floor / 107 unrestricted admits IS, 9 / 24 HO) | +0.5 R per floor trade | 0.22 / 0.60-0.66 | 0.00 / 0.07 |

The ideation's placeholders were 0.35 (LIQ), 0.50 (SIDE) and 0.15 (book). LIQ is better at the pre-stated slope; SIDE is worse. The zero-centred coin and day worlds give almost no power because the CR1 se is conservative against them. **Every holdout power is below 0.5, so IP-1 later reads are registered for all three ids** (2027 H1 entries, read on or after 2027-09-14, blocked on a by1h refresh, the user's decision).

**Slot arms (counts and nominal lines only).** 5 slots: 194 / 169 unrestricted / floor admits IS, 49 / 28 HO. 10 slots: 404 / 325 IS, 97 / 76 HO. In HO, random-third floors lose to the unrestricted book (the placebo t* centre is negative at 5 slots). That is a property of the placebo, not of the liquidity floor; seen, disclosed.

## 5. Checks (12 / 12)

The checks are: the BYSTREAM gate; the three RB-1 reproductions; every trade has a tercile; every closed trade has hR; no by1h file is missing; IS groups of at least 100; LIQ, SIDE and book lines calibrated; at least 30 floor-book admissions in IS. premise.json records the sha256 of the stream, BYSTREAM's premise, features.npz, BYBOOK's res.json and DCHK22's JSON. run.py refuses to start if any of them changed.

## 6. Caveats and mistakes

- **One regime** (entries 2025-02 .. 2026-06, HO 2026H2), one cost model, one frozen stream shared with CLUSBR, CLUSEXIT and MLFILT. The ids are not independent.
- **Capacity:** DCHK22 shows the Bybit-only stream is capacity-bound at any real size. The top tercile's median hourly volume is about 260k USD, so a 'liquid subset' here is liquid relative to the thin tail only.
- **Mistakes (disclosed).**
  - Five bare interpreter calls ran outside the governor.
    - Three small reads printed stored JSON numbers (BYSTREAM's counts and book census, BYBOOK's printed refused / admitted means, DCHK22's capacity summary; all previously printed) and the schemas of the stream and one by1h file. The row print failed on an encoding error.
    - Two were no-ops (an empty heredoc, stopped; a `python3` probe).
    - Every other call, and every computation in this report, ran under the governor.
  - A first null run mixed uncentred permutation families with zero-centred bootstraps, which gave lopsided SIDE lines (hi 1.05 / lo -3.56). That run exposed fix (2); it was re-run with centring and then with the whole-block family (fix 3). The first-run lines were never used.
  - A smoke test of run.py ran on a scrambled stream (net R, marks, hR and gross R replaced by t(3) noise; nothing saved; only key names printed).
