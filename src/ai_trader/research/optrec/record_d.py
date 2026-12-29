"""OPTREC exact-check row (block OPTREC-D, registered a5ea326): one `pooled` row for D-OPT-2, verdict `inconclusive` as the
D-id placeholder (as DCHK9), plus one diary result entry. record() checks ids against origin's registry (OPTREC_REGISTRY, in
memory). Appended bytes are captured under data/research/optrec/append/.

    OPTREC_REGISTRY=<origin hypotheses.yaml> PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.optrec.record_d <registered>
"""

from __future__ import annotations

import sys

from . import common as C
from .dchecks import PROJ_FIRST, PROJ_LAST


def note_d_opt_2(r: dict) -> tuple[str, str]:
    fb, fe = r["windows"]["forward"]["BTC"], r["windows"]["forward"]["ETH"]
    cb = r["windows"]["companion"]["BTC"]
    p = r["projection_btc_valid_by_read"]
    need_rate = (p["need"] - fb["valid"]) / ((PROJ_LAST - PROJ_FIRST).days + 1)
    gaps = ", ".join(u["expiry"][5:10] for u in cb["uncovered"])
    note = (f"{r['result']}: forward expiries 12-25..12-29 covered {fb['covered']} / {fb['expiries']} (BTC) and {fe['covered']} / {fe['expiries']} (ETH), "
            f"valid {fb['valid']} / {fe['valid']}; the one covered-not-valid forward expiry (12-29) is a one-day lag, not a loss: the logger runs at "
            f"E 08:35 but lake flow_1m for day E is rolled up at E+1 08:20 (daily_ops), and the logger rebuilds every row daily, so E resolves at E+1 "
            f"(12-28 did). Companion window 12-07..12-29: covered {cb['covered']} / {cb['expiries']}, valid {cb['valid']}; all {cb['uncovered_archive_gap']} "
            f"uncovered expiries ({gaps}) are archive gaps (no snapshot at all in [E-25h, E-23h]: desk off / lid shut), none is an expiry missing from "
            f"the options block; 12-18 and 12-19 were covered but had no 1m closes in [E-30m, E) (collector down). Projected valid BTC expiries by "
            f"2027-06-24: {p['companion_rate']:.0f} at the companion rate {cb['valid_rate']:.3f} per day, {p['forward_rate']:.0f} at the forward rate, vs "
            f"NEED {p['need']}; break-even rate {need_rate:.3f} per day. Lid sleep at the December pattern does not threaten H-GEOM-7's 60")
    impact = "H-GEOM-7 (read 2027-06-24 at 60 valid BTC expiries): reachable at the observed archive coverage; nothing live"
    return note, impact


def record(registered: str) -> list[dict]:
    C.registry_patch()
    r = C.load("D-OPT-2.json")
    note, impact = note_d_opt_2(r)
    m = {"registered": registered, "result": r["result"], "bug": bool(r["bug"]), "premise": "confirmed", "fix_class": None, "impact": impact,
         "rate": r["rate"], "descriptive": True, "snapshots": r["snapshots"], "archive_days": r["archive_days"],
         "forward": {c: {k: r["windows"]["forward"][c][k] for k in ("expiries", "covered", "valid")} for c in ("BTC", "ETH")},
         "companion": {c: {k: r["windows"]["companion"][c][k] for k in ("expiries", "covered", "valid", "uncovered_archive_gap", "uncovered_block")}
                       for c in ("BTC", "ETH")},
         "projection_btc_valid_by_read": r["projection_btc_valid_by_read"], "covered_without_logger_row": r["covered_without_logger_row"]}
    row = C.record("D-OPT-2", "pooled", "inconclusive", m, note=note, data="data/research/optrec/D-OPT-2.json")
    return [row]


def diary_entry(registered: str) -> dict:
    r = C.load("D-OPT-2.json")
    note, _ = note_d_opt_2(r)
    return C.diary("result", "OPTREC D-OPT-2: H-GEOM-7's archive coverage is enough for 60 valid BTC expiries",
                   f"Exact check D-OPT-2 (registered {registered}; descriptive, no prior). {note}. D-OPT-1 and D-GX-2 are DCHK9's (f0428aa; "
                   "gap / match), not re-run as rows. Report research/reports/optrec_dchecks_2026-12-29.md. Nothing fixed, nothing live changed.",
                   hyps=("D-OPT-2", "H-GEOM-7"), tags=("OPTREC", "exact-check"))


if __name__ == "__main__":
    reg = sys.argv[1]
    for row in record(reg):
        print(row["id"], row["metrics"]["result"], row["metrics"]["rate"])
    print(diary_entry(reg).get("title"))
