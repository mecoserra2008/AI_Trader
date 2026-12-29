# SENTAUD premise D-SENTAUD-P (charter v3 PS-1, before registration; counts and mechanics only)

**Provenance.** Programme SENTAUD (IDEATION-9 2026-12-29i section 6 items 5 and 18). The exact checks were registered in 06fe4d8 and recorded in 05fcb15. This step reproduces the comparators, sets the units and re-specifies what the counts showed could not work as the ideation wrote it. Code `src/ai_trader/research/sentaud/` (`premise`, `events`, `run`, `record`, `later`; frozen with the registration that follows); tests `tests/test_sentaud.py` (11, offline, pass). Every job ran through the governor (`--mb 400 --slots light --threads 1`). Outputs `data/research/sentaud/premise_*.json`, `units_clock.parquet`, `units_tone.parquet` (git-ignored). Nothing live changed.

**Seen before registering (disclosed).** The counts below, the D-check results of 05fcb15 and the marginals of the two tone labelings. **Not seen:** any hit share of 'rising' events, any joint table or kappa of lexicon against LLM labels. The pilot computes placebo differences among flat controls only; their hit share is not printed.

## (a) Comparators

| item | value |
|---|---|
| sentiment.py:46 | `RECENT_H, BASE_H, MIN_BASE_H = 6, 168, 24` |
| sentiment.py:236 / :266 | `trend`, `build_sentiment` |
| trend and hourly_panel | unchanged since 353079d (f64fa1c changed only the sources label) |
| text.py:72 `tone` | the stored item tone equals `text.tone(title)` on 3,555 / 3,555 RSS items |
| challenge.py:83, :399 | `NEWS_MIN, NEWS_AGAINST = 3, -0.25`, `news_features` |
| sha256[:16] | sentiment.py 91844a4556d0bfe5 (ideation 0aa59e5b5f00261d, label-only change), text.py afcfd5a229d63449 (= ideation), news.py 54ef15be8797df04 (= ideation), challenge.py 6f4a62772453969f (changed since the ideation: LQ3 age line) |

**Label replay.** The live `trend`, fed with the store's items as `all_items` converts them, reproduces every archived card: 44,940 / 44,940 ticker rows on 749 snapshots, on all seven printed fields (trend, z_mentions, z_tone, mentions_24h, tone_24h, mentions_recent_per_h, baseline_hours).

## (b) Proxy rule

Replayed labels stand in for printed labels at times the archive does not cover, and only if label agreement on every archived card is at least 0.999. Otherwise the sample falls back to archived cards only. **It passes (1.000).**

Collector coverage comes from three sources: desk_collect.log passes (667 hours; the log is block-buffered and lost lines on restarts), item seen times (682 hours) and the cards' last_collect (387 hours). Together they cover 762 of the 1,040 hours since collection began (73.3 %). Every hour with an archived card has evidence.

## (c) Mechanics and units

**AUD-SENT-CLOCK, re-specified.**
- **The ideation's sample does not exist.** It specified archived cards with Part A 11-15 .. 12-06 and about 300-400 deduplicated rising events. The archive has 6 cards on 11-15, then 12-06 onwards. It holds 72 deduplicated rising events (D-SENT-2).
- **Grid.** The desk cadence (hh:09, hh:39 UTC) from 11-15 17:09 to 12-28 12:39, at times whose hour has collector evidence: 1,500 times.
- **Tickers.** 186, the union over the archived cards.
- **Labels.** 270,816 rows: flat 269,625, rising 1,110 (0.41 %), falling 81.
- **Rising labels follow the clock** (label counts only, no outcome). The rising share of rows runs from 0.12 % at 04 UTC to 0.67 % at 13 UTC.
- **Units.** One event per ticker per 6 h for each label group. Controls are flat rows with a non-constant baseline (z_mentions not null). An event is known iff all 6 hours of its outcome window have evidence and at least 3 of its 7 baseline windows do.
- **Known units:**

  | group | Part A (E < 12-17) | Part B (E from 12-17) |
  |---|---|---|
  | rising | 43 on 20 days | 49 on 10 days |
  | flat controls | 914 | 809 |
  | falling | 6 | 6 |

  71 of the 92 known rising events rest on 2 or fewer items.
- **The split moved from 12-07 to 12-17**, the median day of the known rising events. Before 12-07 only 17 events are known, because November coverage is poor.
- **The gate moved from 100 to 40** known rising events on at least 5 days per part. Both parts pass it.
- **Timing.** seen_ts minus pub_ts has median 0.24 h, p90 10.8 h; 39 % of items arrive more than 1 h after publication, mostly backlogs after lid sleep. Of the items created in covered hours, 110 / 2,151 (5.1 %) arrive more than 1 h later and are lost to the outcome counts by the 1 h grace. The rule is the same for both groups.

**AUD-TONE-LLM, re-specified.**
- **Matching.** 301 RSS headlines are matched to SENT tuples, all through doc_id `desk:<feed>:<h>`. Title matching to the news_stories and live_news tuples adds none. The headlines span 12-06 .. 12-21 (16 days). The ideation's void rule (fewer than 300) does not bind.
- **Marginals.** Lexicon: neutral 156, positive 51, negative 94. LLM: neutral 11, positive 142, negative 148.
- **The 3-class kappa is capped by these marginals at kappa_max 0.356, below the ideation's H0 boundary of 0.40.** So "kappa < 0.4" would hold whatever the agreement: a broken metric (PS-1 d).
- **Registered metric: the 2-class sign kappa on headlines where both labelings are non-neutral.** 143 such headlines. Split at the median matched day 12-12: Part A 64 on 5 days, Part B 79 on 10 days. Gate: at least 50 on at least 4 days per part.
- The 3-class kappa, kappa_max and the lexicon's neutral share where the LLM is polar are reported beside it.

## (d) Metric sanity

12 synthetic checks pass:
- the hour-matched difference matches a hand computation;
- no common hour gives NaN;
- TOST with SE 0 gives no p;
- kappa is 1 when perfect, NaN for one class or an empty sample, negative when reversed, and near 0 for independent labels;
- tiny samples fail both gates without a pass or a fail.

## (e) Pilot and power (IP-1)

**AUD-SENT-CLOCK placebo.** Pseudo-rising events are drawn from the known flat controls with the rising events' per-hour counts (5 draws, B 200).
- Day-bootstrap SD of d: Part A 0.055, Part B 0.045. The CR1 SEs are similar.
- TOST power at the 0.10 margin if d = 0: **A 0.14, B 0.44**. At d = 0.05: 0.09 / 0.25.
- Support is unlikely on this sample. Contradiction (lb95 > 0.10) needs d of about 0.2 or more.
- **IP-1:** later read H-AUD-SENT-CLOCK-L on January-February 2027, read on 2027-03-08.

**AUD-TONE-LLM.** Null SE of kappa from the marginals of the registered subset: A 0.122 (n 64), B 0.112 (n 79). Approximate pass power is 0.40 / 0.45 at kappa 0.20 and 0.75 / 0.82 at 0.10.
- **IP-1:** later read H-AUD-TONE-LLM-L on new pinned-extractor tuples. It is blocked: extraction stopped on 2026-12-21, and nothing here calls a model.

## PIT

- Labels use items with seen_ts <= t. 25 random grid times give identical labels from pre-filtered items.
- Outcome counts use seen_ts <= window end + 1 h. The last limit is 12-28 19:00, inside the 12-29 00:00 cut.
- AUD-TONE-LLM measures agreement between two labels of the same headline. It is not a forecast.

**RB-1.** `run.require()` refuses unless every `premise_<step>.json` exists with all checks passed and the ids are in the registry.
