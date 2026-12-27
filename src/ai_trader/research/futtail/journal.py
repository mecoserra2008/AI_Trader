"""FUTTAIL diary entries (block FUTTAIL) through ai_trader.research.diary.entry. The exact bytes appended to each diary
file are copied to data/research/futtail/diary_append/<file> so the commit appends exactly them to the HEAD blobs.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -W ignore -m ai_trader.research.futtail.journal
"""

from __future__ import annotations

from pathlib import Path

from ai_trader.research import diary as DI
from ai_trader.research.futtail import common as C

HYP = ("D-FUTTAIL-0", "D-FUTTAIL-1", "D-FUTTAIL-2", "D-FUTTAIL-3", "D-FUTTAIL-4", "D-FUTTAIL-5", "D-FUTTAIL-G", "H-FUTTAIL-P1", "H-FUTTAIL-P2", "D-FUTTAIL-R")
TAGS = ("futtail", "book-v1c", "trend", "tail")

ENTRIES = (
    ("test", "FUTTAIL Stage 0 run (reproductions, anatomy, ex-ante AUCs, walk-forward model)",
     "Block FUTTAIL (11dea6d, committed alone before any statistic). Reproductions all pass before any other number: V11 by "
     "v11u.fastv11 = trendsr V11_trendonly (max diff 0; IS Sharpe 0.5663); my engine copy with no hook = fastv11 exactly; v1c "
     "compose = book_daily_v1c (0) and with my FUT stream (0); SQZH's 1.396 / 1.428 Sharpe, 117.6 / 119.5 bp ES5, 9.00 / 5.54 % "
     "MDD, 29 / 3 bad weeks, 70 / 82 % futures share and 22 futures-led weeks; per-market decompositions sum to the sleeve and to "
     "contrib_FUT (< 1e-16). Labels: L-SLV 112 IS / 6 HO sleeve bad weeks (threshold -1.90 %/week, 1,120 IS weeks 2005-2026H1), "
     "L-SLVZ (vol-standardised) 112 / 1, L-V1C 29 / 3. Governor light pool, 1 thread, 1.4 GB cap, 24 s."),
    ("result", "FUTTAIL anatomy: the sleeve's bad weeks are broad late-trend reversals; equity indices and FX over-represented",
     "IS (2005-2026H1, 112 bad weeks): equity indices 31 % of the bad-week loss on 22-24 % of ex-ante risk; FX 23 % on 21 % "
     "(but 6 % of all sleeve P&L); ags 14 %, metals 12 %, bonds 11 %, energy 9 %. About 4.8 of 7 classes lose in a bad week, "
     "loss Herfindahl 0.08: broad, not one market. Typology: 83 REVERSAL / 29 MIXED / 0 WHIPSAW; 68 % of the loss from positions "
     "aged >= 60 sessions, 85 % from positions in profit at the start. Ordinary losing weeks look the same (rev share 0.58 vs "
     "0.61), so age does not mark bad weeks; ex-post alignment does (74 % of bad weeks above the all-week 90th percentile of A). "
     "In v1c's 29 bad weeks the futures part is equity 31 % and energy 18 % (vs 12 % of risk). SVB week 2023-03-13: sleeve "
     "-3.0 %, long European / UK equity indices and a short CME BTC, bonds only -0.3 %, while 2y yields fell 79 bp. "
     "Scheduled events: v1c P(bad | FOMC week) 20 % vs 8 % (2017+, Fisher p 0.026), sleeve 15 % vs 9 % (p 0.14); outside any "
     "BH family, four Fisher tests: a lead, not a finding (calendar rules are LOW-YIELD 1/48)."),
    ("result", "FUTTAIL ex ante: the structure ranks raw sleeve bad weeks only through the sleeve's vol; nothing ranks v1c's",
     "Fixed-direction AUC on L-SLV (IS): exvol 0.71 [0.67, 0.74], sigext 0.66, pcr 0.66, kcr 0.65, r4w 0.64, xcc 0.61, ccr "
     "0.61; 10 of 16 pass BH q 0.10, the alignment ones in all four sub-periods. On the vol-standardised label L-SLVZ every "
     "structure feature is 0.47-0.49. Walk-forward logistic (H-FUTTAIL-P1): 0.665 [0.613, 0.716] 2010-2026H1, HO 0.648 (6 bad, "
     "p 0.16) -> inconclusive, classification DISTINGUISHES; post hoc the same scores on L-SLVZ give 0.454 [0.393, 0.516]. "
     "H-FUTTAIL-P2: the sleeve model on v1c's bad weeks 0.509 [0.444, 0.584] (HO 0.683, 3 bad) -> inconclusive. Every feature "
     "on L-V1C is 0.42-0.59, none p < 0.05; exvol 0.498. Reading: v1c's FUT vol scaling already absorbs the predictable (vol) "
     "part; what is left in v1c is the vol-standardised reversal, with no ex-ante handle here (exploratory: 18 of v1c's 29 bad "
     "weeks are L-SLVZ weeks, 15 are L-SLV weeks)."),
    ("decision", "FUTTAIL Stage 1 not run: D-FUTTAIL-G closed for S1, S2 and S3; no change, no paper shadow",
     "Each trigger passed (i) AUC >= 0.55, (ii) BH q < 0.10, (iii) >= 3/4 sub-periods, but failed (iv) AUC > 0.5 on L-SLVZ: "
     "ccr 0.481, xcc 0.465, kcr 0.491. A cap fired by them would be sleeve vol targeting under another name, which VOLMON and "
     "META2 E6 (0/21) exhausted. Rows recorded as inconclusive with tested = false (12 rows, tier3a false). D-FUTTAIL-R branch "
     "(b): nothing changes in v1c, V11, the TRENDSR engine, the desk, risk engine or loops. Implementation choices the block left "
     "open: typology attributes each market's week P&L to its week-start position (a market flat at the start counts as age < "
     "20); sleeve weeks need >= 3 sessions; age of a flat market is counted but never used (|u| = 0)."),
    ("mistake", "FUTTAIL: two wrong test expectations, no research-code bug found",
     "tests/test_futtail.py first expected half-sized positions in contracts, but NAV paths differ, so the check now compares "
     "contracts per unit of NAV (ratio 0.5); and it expected age 0 for a market flat since the start, whereas the code counts "
     "sessions since the sign last changed (unused for flat markets). Both were test errors, not code errors; no statistic "
     "depended on them. A dead conditional in common.book_with_fut was removed before the first run."),
)


def run() -> list[Path]:
    d = DI._dir()
    before = {p.name: p.stat().st_size for p in d.iterdir() if p.is_file()}
    for kind, title, body in ENTRIES:
        DI.entry(kind, title, body, tags=TAGS, hypotheses=HYP)
    out_dir = C.guard(C.OUT / "diary_append")
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for p in d.iterdir():
        if not p.is_file():
            continue
        b0 = before.get(p.name, 0)
        if p.stat().st_size > b0:
            data = p.read_bytes()[b0:]
            (out_dir / p.name).write_bytes(data)
            written.append(out_dir / p.name)
    print([str(w) for w in written])
    return written


if __name__ == "__main__":
    run()
