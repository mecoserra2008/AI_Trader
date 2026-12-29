"""Run the V1CFWD checks (D-V1C-1 .. D-V1C-10) and optionally record them.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/ops/governor.py run --mb 900 --slots light --threads 1 --name v1cfwd_run -- \
        .venv/Scripts/python.exe -W ignore -m ai_trader.research.v1cfwd.run [--record]

Writes data/research/v1cfwd/results.json (and k1_closed.json). --record appends one row per D-id to
research/hypotheses_results.jsonl with hypotheses.record (verdict 'inconclusive' as the placeholder for descriptive ids).
"""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime

from ai_trader.research.v1cfwd import checks as CK
from ai_trader.research.v1cfwd import common as CM
from ai_trader.research.v1cfwd import k1 as K1

REGISTERED = "337f7c5"
CHANGED = ["src/ai_trader/research/v1cfwd/__init__.py", "src/ai_trader/research/v1cfwd/common.py", "src/ai_trader/research/v1cfwd/k1.py",
           "src/ai_trader/research/v1cfwd/checks.py", "src/ai_trader/research/v1cfwd/later.py", "src/ai_trader/research/v1cfwd/run.py",
           "tests/test_v1cfwd.py", "research/reports/v1cfwd_2026-12-29.md", "research/hypotheses_pending/V1CFWD.yaml"]


def run_all() -> dict:
    as_of = datetime(2026, 12, 29, tzinfo=UTC)            # the as_of of the 2026-12-29 BOOKX cycle (complete days to 12-28)
    k1 = K1.run(as_of=as_of)
    extra = {c: K1.walk_trades(c, as_of) for c in ("XRPUSDT", "HYPEUSDT")}
    open_all = {r["sym"] for r in k1["open_positions"]} | {c for c, t in extra.items() if (t["why"] == "end").any()}
    res = {"ts": datetime.now(UTC).isoformat(timespec="seconds"), "registered": REGISTERED, "as_of_rewalk": as_of.isoformat(),
           "D-V1C-1": {k: v for k, v in k1.items()},
           "D-V1C-2": CK.flat_vs_missing_now(),
           "D-V1C-3": CK.zec_lake_now(),
           "D-V1C-4": CK.finalisation_now(open_all) | {"open_at_rewalk": sorted(open_all)},
           "D-V1C-5": CK.replay_now(),
           "D-V1C-6": CK.power_now(),
           "D-V1C-7": CK.prime_entries_now() | {"rewalk_positions": {c: [{"entry": str(r.entry_ts), "exit": str(r.exit_ts), "why": r.why} for r in t.itertuples()][-2:] for c, t in extra.items()}},
           "D-V1C-8": CK.k2_units_now(),
           "D-V1C-9": CK.coverage_now(),
           "D-V1C-10": CK.hashes_now(CHANGED)}
    CK.write("results", res)
    return res


def summary(res: dict) -> dict:
    k1, f2, z, f4 = res["D-V1C-1"], res["D-V1C-2"], res["D-V1C-3"], res["D-V1C-4"]
    w = res["D-V1C-9"]
    return {
        "D-V1C-1": {"exits_rows": k1["exits_rows"], "closed": k1["closed"], "closed_revised": k1["closed_revised"], "phantom": k1["phantom"],
                    "k1_logged": {k: k1["k1_logged"].get(k) for k in ("trades", "mean_R", "fires")},
                    "k1_closed_only": {k: k1["k1_closed_only"].get(k) for k in ("trades", "mean_R", "fires")},
                    "open_positions": [p["sym"] for p in k1["open_positions"]], "book_marks_affected": False,
                    "registered_verdicts_affected": False},
        "D-V1C-2": {c: {k: v[k] for k in ("cache_max_day", "last_exit", "last_bookx_mark", "first_day_without_mark", "n_days_without_mark", "causes")}
                    for c, v in f2["coins"].items()} | {"any_producer_failure": f2["any_producer_failure"]},
        "D-V1C-3": {"zec_rows_total": z["zec_rows_total"], "first_bybit_daily_bar": z["first_bybit_daily_bar"],
                    "est_mb_rewalk_minimum": z["est_bytes_rewalk_minimum"] / 1e6, "est_mb_all": z["est_bytes_all_bar_tables_funding_oi"] / 1e6,
                    "producer_source": z["fcp_cycles_producer_source"]},
        "D-V1C-4": {"v1c_first_row_cycle": f4["v1c_first_row_cycle"], "schedule": f4["schedule_from_12-29"]},
        "D-V1C-5": {c: {"cum_diff": v["cum_diff"], "max_abs_day_diff": v["max_abs_day_diff"]} for c, v in res["D-V1C-5"]["coins"].items()},
        "D-V1C-6": res["D-V1C-6"]["power"],
        "D-V1C-7": {d: {k: v[k] for k in ("new_entries", "entries_open", "marks_written")} for d, v in res["D-V1C-7"]["replay_with_cache_of_12-28_cycle"].items()},
        "D-V1C-8": {b: res["D-V1C-8"][b]["threshold"] for b in ("v1", "v1b", "v1c", "v1cP")},
        "D-V1C-9": {f"w{n}": {k: w[f"w{n}"][k]["pass_share"] for k in w[f"w{n}"]} for n in (182, 364)} | {"position_day_share": w["position_day_share"]},
        "D-V1C-10": {"all_match": res["D-V1C-10"]["all_match"], "block_touches_frozen": res["D-V1C-10"]["block_touches_frozen"]},
    }


def record(res: dict) -> list[dict]:
    from ai_trader.research import hypotheses as H

    s = summary(res)
    notes = {
        "D-V1C-1": "K1 input counts the open position of each coin as an exit at every daily re-walk (compare_build.py:116-119 counts why='end' trades; bookv1/forward.py:210-237 appends a new (coin, day) row each cycle). Frozen code (forward.py 511bf60e, compare_build.py 079f5889): not edited; v1cfwd.k1 recomputes K1 on closed trades. Book marks use the MTM column r, not n_exit / r_exit: unaffected. K1 is report-only and no read's verdict uses it.",
        "D-V1C-2": "Not a feed failure: WS16-SPEC ran ok in every BOOKX cycle. bookx.forward.a_ws16 cuts a coin's series at its last position day, so record_marks writes no mark while a coin is flat (ETH flat since its 12-19 08:00 exit; BTC / SOL since 12-25; AVAX since its 12-24 stop). Book values are right (missing = 0 = the true flat return); finalisation waits the full 3 days; coverage counts flat days as unmarked; K3 flags stale coins. Nothing to backfill: the frozen code writes no mark for a flat coin.",
        "D-V1C-3": "ZECUSDT has 0 rows in every lake table; the v1c' ZEC slot stays empty (counts as unmarked, 1/12 of the coverage budget). Adding it is the user's data decision.",
        "D-V1C-4": "The 3-day lag comes from flat coins without marks (spec.finalisable waits 3 days). v1c's first row (2026-12-27) is written at the 2026-12-30 23:50 UTC cycle unless BTC / ETH / SOL / AVAX re-enter, which the 12-29 00:00 re-walk rules out for 12-27.",
        "D-V1C-5": "Crypto only; FUT not replayed (needs a yfinance download).",
        "D-V1C-6": "Normal approximation t = S sqrt(n/365); Sharpe clause only.",
        "D-V1C-7": "The v1c' entry gate is the intended wait: entries open at the 2026-12-29 cycle. A flat ledger coin (XRP) then gets no mark, as in D-V1C-2.",
        "D-V1C-8": "K2 unit: max drawdown of the compounded book (fraction of capital). v1's 1.112 is vacuous; Fc uses 2 x 0.07584 = 0.15168.",
        "D-V1C-9": "Windows overlap (descriptive). Flat days count as unmarked, as implemented.",
        "D-V1C-10": "No frozen file changed by this block.",
    }
    out = []
    for hid in notes:
        m = {"registered": REGISTERED, "answer": s[hid]}
        out.append(H.record(hid, "pooled", "inconclusive", m, note=notes[hid], data="data/research/v1cfwd/results.json"))
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="v1cfwd.run")
    ap.add_argument("--record", action="store_true")
    ap.add_argument("--from-file", action="store_true", help="use data/research/v1cfwd/results.json instead of re-running")
    a = ap.parse_args(argv)
    res = json.loads((CM.OUT / "results.json").read_text(encoding="utf-8")) if a.from_file else run_all()
    print(json.dumps(summary(res), indent=1, default=float))
    if a.record:
        rows = record(res)
        print(json.dumps({"recorded": [r["id"] for r in rows]}))


if __name__ == "__main__":
    main()
