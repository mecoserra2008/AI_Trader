"""Record the TFRISK exact checks (block TFRISK-D): one `pooled` row per D-id, verdict `inconclusive` (the D-id
placeholder, as DCHK9 / INFRAUD-D); the outcome is metrics.result / bug / premise / rate / fix_class.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.tfrisk.record_d <registration commit>
"""

from __future__ import annotations

import sys

from . import common as C

IDS = ("D-TF-SIGFN", "D-TF-FALLBACK", "D-TF-CORR", "D-TF-D2", "D-V1C-STOP", "D-PLY-LIQ", "D-PLY-2", "D-XS3-PIN", "D-XV-CONS",
       "D-LQPX-MMR", "D-LQ2-CACHE")

# Readings and fix classes written here after reading the outputs (see the report); the registered result fields are kept.
OVERRIDE = {
    "D-TF-SIGFN": {"bug": True, "fix_class": "user-decision",
                   "reading": "The in-force TradFi stop sigma is robust_bc (close-to-close robust EWMA on the frame's own LAST bars; no range "
                              "term, no session term) and reproduces exactly on NVDA 1h and XAU 1h. The mismatch is the TSLA 4h case: the lake "
                              "holds TSLA 4h bars only from 2026-11-04 20:00, and the 30-day listing burn-in empties the 4h frame until "
                              "2026-12-04 20:00, so sigma_risk('TSLAUSDT', '4h', 12-04 08:43) is NaN ('no bars'). The live intent's 0.0096 "
                              "was therefore not produced by the in-force path (4h without burn-in gives 0.00936). The 23 TradFi perps whose "
                              "lake bars start 2026-11-05 had no 4h sigma before 12-05."},
    "D-PLY-LIQ": {"reading": "Literal result gap: the replay of pattern() equals the archived line on 19,584 / 19,585 lines (one differs), and "
                             "the rule needs the replay to hold. Substance: duplicates change no words (0 / 30; both readers partition by the "
                             "primary key; the archived sums equal the pk-distinct sums on 25 / 30 and the raw sums on 22 / 30, the rest "
                             "differ by late rows); a USD 5k floor changes 3,488 / 19,585 lines (17.8 %) and a 24h window with any "
                             "collector-down minute holds a liquidation word on 2,729 / 19,585 (13.9 %). Premise label by the registered "
                             "rule: 'confirmed' (pk sums equal the archive on 25 / 30, not all 30), though the duplicate mechanism itself "
                             "is absent.", "fix_class": "safe-to-fix-now"},
    "D-PLY-2": {"reading": "The missing return is a regime status 'not in lake' (5,653) or 'short history' (310) for tokens outside the "
                           "lake universe; the same regimes dict feeds the players read, so the card printed these words."},
    "D-XS3-PIN": {"reading": "One version (xs_v3-2026Q4, one spec hash, one weights set) on every printed line; 108 / 789 snapshots print a "
                             "line older than 120 min (age p90 1,032 min, max 3,096 min) and 100 have no v3 block: stale lines after "
                             "journal gaps (11-22, 12-21..24).", "fix_class": "safe-to-fix-now"},
    "D-LQPX-MMR": {"reading": "Per leverage group the median offset tracks the proxy (150x 37 vs 33 bp, 100x 48 vs 50, 50x 120 vs 100, "
                              "25x 188 vs 200, 20x 238 vs 250); 75x sits at 86 bp vs 67, as the risk-limit MMR (0.75-1.0 %) says. Per cell "
                              "only 96 / 290 lie within 10 bp, so the proxy is a level, not a per-symbol margin; geometry's flat 0.5 % fits "
                              "25 / 290."},
    "D-LQ2-CACHE": {"reading": "BTC: cache oi[t] / lake oi[t + 1 h] = 0.5000000 (sd 4e-9, 2,154 hours); ETH / SOL have no lake 1h OI. "
                               "Consumers: scripts/lq2_build.py (fits and site; k absorbs the factor), research/liqmap (corrects), the "
                               "challenge LQ3 card (site levels k m). No consumer reads cache OI levels as lake units."},
}


def record(registered: str) -> list[dict]:
    C.registry_patch()
    rows = []
    for hid in IDS:
        r = C.load(f"{hid}.json")
        r.update(OVERRIDE.get(hid, {}))
        r.pop("cells_table", None)                       # kept in data/research/tfrisk/<id>.json
        if isinstance(r.get("bad"), list):
            r["bad"] = r["bad"][:20]
        m = {"registered": registered, "descriptive": True, "family": "DESKAUD", **r}
        rows.append(C.record(hid, "pooled", "inconclusive", m,
                             note=f"TFRISK {hid}: {r.get('result')} ({r.get('rate_text')}); premise {r.get('premise')}"))
    return rows


if __name__ == "__main__":
    for row in record(sys.argv[1]):
        print(row["id"], row["metrics"]["result"])
