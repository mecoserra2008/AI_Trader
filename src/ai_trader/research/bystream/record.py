"""D-BYSTREAM-P bookkeeping: one pooled descriptive row via hypotheses.record and one diary entry (captured for the commit).

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -m ai_trader.research.bystream.record
"""

from __future__ import annotations

from . import common as C


def main() -> dict:
    pr = C.load("premise.json")
    c = pr["counts"]
    bk = pr["book"]
    m = {"result": "descriptive", "descriptive": True, "checks": pr["checks"], "all_pass": pr["all_pass"], "n_pass": pr["n_pass"],
         "n_checks": pr["n_checks"], "stream_sha256": pr["stream_sha256"], "stream_rows": pr["stream_rows"], "rb1": pr["rb1"], "counts": c, "book": bk,
         "registered": "46da24d", "family": "DESKAUD"}
    note = (f"D-BYSTREAM-P {pr['n_pass']} / {pr['n_checks']} checks: TSTOP's by cells exact (winners 2,402 / 669), CAPTRUE's trades equal on 553 "
            f"warm coins (6-sigma 2,660 / 528), CLUSX by1h 2025-06-01 partitions and btc_beta exact; stream {pr['stream_rows']} trades frozen "
            f"(sha {pr['stream_sha256'][:16]}); IS / HO trades {c['IS']['trades']} / {c['HO']['trades']}, unlab same-cluster same-direction pairs "
            f"{c['IS']['unlab']['same_cluster_same_dir']} / {c['HO']['unlab']['same_cluster_same_dir']}, 3-slot admitted {bk['3']['IS']['admitted']} / "
            f"{bk['3']['HO']['admitted']} of {bk['3']['IS']['candidates']} / {bk['3']['HO']['candidates']}. Counts only; no R, exit type or joint stop.")
    row = C.record("D-BYSTREAM-P", "pooled", "inconclusive", m, note=note, data="data/research/bystream/ (stream.parquet, premise.json)")
    body = (note + " The 'by4h' stream is built from by1h by the frozen code (casclong/by4h is read only by CAPTRUE's close check); CLUSX's by1h "
            "file has partitions 'all' and 'unlab' (no 'lab'), so BYBOOK's primary partition is 'unlab'. Budget-matched persistent relabels give a "
            "median of about 10,800 same-placebo-cluster concurrent pairs against 14,222 real ones in IS: the real clusters sit on coins that trade "
            "at the same time, which a relabel spreads out (CLUSRISK's amendment-1 lesson) - the BYBOOK premise must take the renamed-coin structure. "
            "The 3-slot book is full almost always on ~550 coins (admitted 107 of 9,371 IS candidates), which bounds MEC-REFUSED-BY's power.")
    C.diary("result", "D-BYSTREAM-P: spec A's Bybit-only stream rebuilt from frozen code and frozen (11 / 11 checks)", body, hyps=["D-BYSTREAM-P"],
            tags=("BYSTREAM", "BYBOOK", "TSTOPBY"))
    return row


if __name__ == "__main__":
    print(main())
