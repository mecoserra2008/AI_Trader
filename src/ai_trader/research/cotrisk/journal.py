"""COTRISK diary entries (block COTR) through ai_trader.research.diary.entry. The exact bytes appended to each diary file
are copied to data/research/cotrisk/diary_append/<file> so the commit appends exactly them (CRLF -> LF) to the HEAD blobs.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -W ignore -m ai_trader.research.cotrisk.journal
"""

from __future__ import annotations

from pathlib import Path

from ai_trader.research import diary as DI
from ai_trader.research.cotrisk import common as C

HYP = ("H-COTR-1", "H-COTR-1o", "H-COTR-1a", "H-COTR-2", "H-COTR-3", "H-COTR-4", "H-COTR-5", "H-COTR-5s", "D-COTR-R", "H-COTR-1L")
TAGS = ("cotrisk", "cot", "positioning", "futures", "book-v1c")

ENTRIES = (
    ("test", "COTRISK run: reproductions pass, then COTR-1 panel, COTR-2/3 on V11 states, COTR-4 on FUT-TAIL weeks, gated COTR-5",
     "Block COTR registered alone in f54827f before any statistic. D-COTR-0: cotx y21 recomputed from daily_r exactly (36,210 rows, "
     "max diff 0.0); 0 origins at or before their COT release date (7,555 holiday-shifted reports handled by cotx release_date); "
     "V11 = trendsr V11_trendonly; v1c compose reconciles; FUT-TAIL's walk-forward AUC re-run by my copy 0.6647 with scores "
     "identical to wf_scores.parquet. COTR-1 panel: 28 COT futures, release-date weekly origins 2000-01 .. 2026-06 (34,250 IS rows, "
     "1,346 dates; HO 586 rows, 21 dates). Implementation choice: origins from 2000-01-01 (the registration's sub-periods and the "
     "stated 2000+ coverage; DX alone reaches back to 1993). Governor light pool, 1 thread: panel 54 s, V11 45 s, bad weeks "
     "seconds, book 558 s (200 random-date engine runs)."),
    ("mistake", "COTRISK: a 6J price glitch made the first walk-forward QLIKE read look strongly negative; data-validity rule added",
     "First panel run: H-COTR-1o mean QLIKE gain -0.0086 (t -29.9), worse in every year. Cause: 6J=F 2001-12-17/18 has a one-day "
     "price-scale error (log returns -2.31 then +2.31); COTX's roll-gap cleaner needs the ETF proxy, which did not exist in 2001, "
     "so it stayed in daily_r. Four origins then carry RSa = 5.3, residuals of +10 on the log scale, and the training smearing "
     "factor (mean exp residual) jumped to 4-7, mis-levelling every forecast. Fix (post hoc, disclosed, applied to all COTR-1 "
     "stages): returns spanning a > 7-day price gap (34, mostly PL before 2007) and glitch pairs (max |r| > 0.4 reversing within "
     "a session: 6J 2001-12-17/18, PL 2000-04-25/26) set to missing; EWMA sigma recomputed on the cleaned returns. Real moves "
     "kept (CL/BZ March-April 2020, SI 2026-01-30). After the fix: 1o gain +0.00016 (t 0.62); H-COTR-1 t 2.69 -> 2.80 (same "
     "verdict). The uncleaned numbers are kept in data/research/cotrisk/panel_uncleaned.json and in the H-COTR-1 / 1o rows. "
     "Also fixed before any use: the invalid-return counter read the array after masking (counts only, not the data)."),
    ("result", "H-COTR-1: crowding predicts slightly more next-month volatility, on both sides, not risk against the crowd",
     "IS: beta 0.0288 per unit |z156| on log next-20 against-crowd semivariance beyond HAR-RS and market x side FE (DK t 2.80, "
     "p 0.0026; double-clustered t 3.55; Huber t 4.57; partial r 0.026: about +6 % semivariance at |z| = 2, +3 % vol). HO "
     "per-date slope -0.020 (t -0.50, 21 dates): inconclusive, so the verdict is inconclusive, as the block expected. D-COTR-1R "
     "ROBUST: positive in all three sub-periods (t 1.07 / 1.16 / 2.17), random-date placebo p 0.006 (500 draws), report-date "
     "look-ahead alignment t 3.00 vs 2.80, legacy-only 1.82, side = sign(net) 1.97, z52 2.56, z260 1.49. But the with-crowd "
     "semivariance rises as much (t 2.61) and total RV more (t 3.65); the asymmetry H-COTR-1a is 0.0018 (t 0.14) IS (HO +0.17, "
     "t 2.30, unconfirmed). This is the dispersion COTX's quantile regression saw, now net of HAR-RS: a small vol effect."),
    ("result", "H-COTR-1o and class reads: no out-of-sample value; FX is the only class with an in-sample slope after Holm",
     "Walk-forward 2010-2026H1 (824 dates): QLIKE gain +0.00016 (t 0.62), OOS R^2 on log +0.0006; HO -0.0004 (t -0.69). DSR of the "
     "per-date gain series 0.017 (Sharpe 0.24, N 1,163 = ledger FORECAST 1,133 + K_COTR 30). Class IS (Holm over 7): currencies "
     "beta 0.060 (t 3.31, Holm p 0.003; HO +0.03, t 0.70); metals 0.040 (raw p 0.065) and grains 0.035 (p 0.125) class_p015 only; "
     "energy, softs/livestock and equity about 0; rates 0.024 (p 0.16). HO segments flip around (equity -0.31, t -3.46; softs "
     "+0.83, t 3.23; energy +0.72, t 1.85), as 21 weekly dates with 3-7 markets would. All class verdicts inconclusive."),
    ("result", "COTR-2/3/4: trend stretch predicts left skew in-sample; crowding on V11's side does not raise adverse moves or rank bad weeks",
     "H-COTR-2 (46 markets, 45,321 position-weeks): stretch from the 200-session mean -> more negative skew of position-signed "
     "next-20-bar returns, slope -0.0104 (DK t -8.85, 2-way -8.10), Holm-5 p ~ 0; age -0.0096 (t -2.03). HO: stretch -0.0002 "
     "(t -0.02) -> inconclusive (age HO -0.055, t -2.50, not the registered best regressor). H-COTR-3 (27 COT markets, 1,655 "
     "adverse 1.5-sigma events): aligned-crowding logit coefficient -0.027 (z -0.57), walk-forward AUC 0.510 vs 0.514 without; HO "
     "log-score gain t 1.33 -> inconclusive. H-COTR-4: adding the aligned-crowding PC1 to FUT-TAIL's 16 features moves the "
     "walk-forward AUC on L-SLV from 0.6647 to 0.6594 (DeLong z -1.15); the factor alone 0.474; no gain on the vol-standardised "
     "label (+0.001); the |u|-weighted alternative -0.001. CORR-4 scores did not exist on the test date (no control)."),
    ("result", "COTR-5: the crowding cap trims sleeve tail risk like a 6 % vol cut, but costs v1c Sharpe in-sample",
     "D-COTR-G opened on H-COTR-1's IS segment. Cap: halve V11 targets on the speculators' stretched side (|z| >= 1.5): 15.7 % of "
     "held COT positions flagged, ~3.9 markets per session, ex-ante risk ratio phi 0.944 IS. Sleeve (H-COTR-5s): tail route "
     "SUPPORTS (strict): IS dES5 -13 bp [90 % -15, -11], dMDD -3.1 pp, dSR +0.018 [-0.022, +0.058]; HO dES5 -3 bp (p 0.045), dSR "
     "+0.145; beats P-UNI (ES5 1.87 vs 1.89 %, MDD 22.8 vs 24.0 %) and the plain cut; P-RAND p_es 0.000, p_sr 0.135. Book "
     "(H-COTR-5, section-3a walk-forward, active 2021-2026): IS dSR -0.057 [90 % -0.114, -0.003] (p(dSR <= 0) 0.96), dES5 +1 bp; "
     "HO dSR +0.120 [+0.004, +0.269]; no route -> inconclusive (IS contradicts, HO supports); P-RAND p_sr 0.99; DSR of the "
     "increment 0.001 at N 168 (TREND_OVERLAY 138 + 30). Reading: v1c's BOOKX vol scaling re-levels the futures stream, so the "
     "uniform part of the cut is undone and the targeted part costs Sharpe. Neighbourhood thr 1.0 / 2.0: book IS dSR -0.043 / -0.015."),
    ("decision", "COTRISK: D-COTR-R branch (b); no change to v1c, V11 or sizing; H-COTR-1L registered (passive, read on or after 2028-02-15)",
     "No book route holds (H-COTR-5 inconclusive), so no paper shadow. H-COTR-1 IS supports and is ROBUST, so by the declared "
     "rule: COT crowding may be shown as desk risk context only (a small, symmetric vol tilt, not a direction or a size input), and "
     "a later read of H-COTR-1 on the first 52 weekly origins after 2026-12-22 is registered (c7203c3; frozen baseline committed). "
     "Feed passive: public CFTC and yfinance data re-downloaded at the read with the user's approval; no loop. Its power at the "
     "IS effect is only about 0.13. The sleeve-level tail result (H-COTR-5s) is a vol cut under another name (FUT-TAIL's lesson) "
     "and does not survive v1c's vol scaling. Recommendation only; nothing in the desk, risk engine or loops changed."),
)


def run() -> list[Path]:
    d = DI._dir()
    before = {p.name: p.stat().st_size for p in d.iterdir() if p.is_file()}
    for kind, title, body in ENTRIES:
        DI.entry(kind, title, body, tags=TAGS, hypotheses=HYP)
    out_dir = C.out("diary_append")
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
