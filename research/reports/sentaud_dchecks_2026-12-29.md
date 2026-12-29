# SENTAUD exact checks: the sentiment and news cards (2026-12-29)

**Provenance.** Block SENTAUD-D registered in 06fe4d8 before any check (IDEATION-9 2026-12-29i section 7.2; D-SENT-3 belongs to DCHK9, 2db2dec, fixed in f64fa1c). Code `src/ai_trader/research/sentaud/` (`dchecks.py`, `data.py`, `common.py`, `record_d.py`); tests `tests/test_sentaud.py`. Every job ran through the governor (`--mb 400 --slots light --threads 1`). Data cut 2026-12-29 00:00 UTC. Outputs `data/research/sentaud/D-*.json` (git-ignored). One `pooled` row per id, verdict `inconclusive` as the D-id placeholder; the outcome is `metrics.result`. Nothing was fixed and nothing live changed.

**Archive actually on disk.** 749 snapshots before the cut: 6 on 2026-11-15, then 2026-12-06 .. 12-28. Nothing is archived for 11-16 .. 12-05, although the ideation's pilot described the archive as "11-15..12-29".

| id | result | rate | what was counted |
|---|---|---|---|
| D-SENT-1 | descriptive | 0.910 | The live `trend` replays the printed label on 44,940 / 44,940 rows. An hour-of-week baseline (the same 6 hours, 1-4 weeks back) changes 564 / 620 printed 'rising' labels and 44 / 46 'falling' labels, all to flat, and creates 49 rising and 40 falling labels from flat. The hour-of-day companion (1-7 days back) changes 506 / 620 (81.6 %) |
| D-SENT-2 | descriptive | 0.860 | 533 / 620 rising rows rest on 2 or fewer items in the 6 recent hours (422 on one item). BTC 0 / 35, ETH 0 / 33, other tickers 533 / 552. Only 19 tickers were ever rising. Deduplicated to one event per ticker per 6 h, the archive holds 72 rising events, 57 of them on 2 or fewer items |
| D-SENT-4 | descriptive | 0.015 | Forward tuples (knowledge_ts from 12-09, 1,392 docs): knowledge_ts minus publication, median 1.65 h, p90 7.9 h; 13.3 % over 6 h, 1.5 % over 24 h. All 1,652 docs: median 1.69 h, p90 15.4 h. In replayed cards, 11.5 % of the 0-24 h bucket weight (mean) is news published more than 24 h before. The tuple store ends 2026-12-21 17:09: extraction stopped |
| D-NEWS-1 | **mismatch** | 0.930 | 171 / 749 news cards say 'stale'; 159 of them had a poll within 20 min, and 166 had a logged pass with at least one feed OK in the 45 min. 12 were real collector stops. When stale while polling, the last new item was a median 77 min old (p90 260) |
| D-NEWS-2 | match | 0.000 | No N_net point changes when macro-scope tuples that name neither the asset nor its drivers are dropped (0 / 879). Printed N_net fired on 0 / 948 cards. Those tuples still carry a median 23.5 % of the 0-24 h weight (p90 50.2 %, max 70.6 %); all scope-only tuples, a median 42.3 % |
| D-NEWS-3 | **mismatch** | 0.568 | Over 1,140 snapshot-expiries (12-25 .. 12-28, BTC and ETH), the printed underlying differs from each expiry's own underlying by a median 16.1 bp (p90 30.3, max 44.5). The printed OI in coins equals the recorder's |

**One disclosed deviation (D-NEWS-2).** The replay as registered reproduces the printed n and net on 945 / 1,314 cards. Reading only tuples extracted by the card's as_of (`extracted_ts <= as_of`, the store's availability rule) raises that to 89.4 %; the rest differ by 1-2 tuples. The card filters on `knowledge_ts <= as_of`, which a later replay can satisfy with tuples extracted after the card. That is a replay hazard, not a live one: the live card cannot see unextracted tuples. The PIT variant was added after the first run and changes nothing (0 flips; macro scope-only median 21.9 %).

**What the desk can decide (display only; sentiment and N_net carry no live weight):**
- D-NEWS-1: set stale from the last successful poll (`last_collect`), not from item arrival (news.py:382).
- D-NEWS-3: price each expiry's OI with its own `underlying_price` (news.py:315, :331).
- D-SENT-2: a minimum item count for 'rising' (for example 3 or more items in 6 h) would remove most labels. AUD-SENT-CLOCK decides whether the label is worth keeping at all.
- D-NEWS-2: a target-aware sign for macro tuples changes no point today, because N_net never fires. It only matters if NEWS_AGAINST is ever loosened.

**Consequence for AUD-SENT-CLOCK.** Its ideation sample (Part A 11-15 .. 12-06 from the archive, about 300-400 deduplicated rising events) does not exist. The premise step D-SENTAUD-P re-specifies it before registration: the label replays exactly, so it can be replayed on the desk's cadence over the whole store.
