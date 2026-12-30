"""TFSESSX later read MEC-TFOPEN-SPAN-L (IP-1: the premise's clean-holdout power of MEC-TFOPEN-SPAN is below 0.5).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/ops/governor.py run --mb 1000 --slots light --threads 1 \
        --name tfsessx -- .venv/Scripts/python.exe -W ignore -m ai_trader.research.tfsessx.later [--record <reg commit>]

The frozen MEC-TFOPEN-SPAN statistic (tfsessx.build.fut_span_rows / etf_span_rows, tfsessx.stats.span_test, seeds 20261456 /
20261457) on the ext 1h files of ES_F, NQ_F, IVV and QQQ, origins with bar opens in W2 = [2027-01-04, 2027-06-26), through the
D-EXT1H-QA rules with the NYSE calendar extended to 2027 H1 (closures 2027-01-01, 01-18, 02-15, 03-26, 05-31, 06-18; no early
close in January-June 2027; expiry weeks 2027-03-15 .. 19 and 06-14 .. 18) and the partial-bar cut at each file's manifest
'fetched' time. A read needs a refresh of data/raw/ext that the user approves (no download is made by this code; yfinance keeps
about 730 days of 1h bars, so a refresh made between 2027-07-06 and 2028 covers W2 and the house sigma's history).
Refusals: before 2027-07-06 00:00 UTC; without the premise's all_pass (RB-1). Data-failed (inconclusive, run false) when any of
the four files has no bar opening on or after 2027-06-25. One clean_holdout row: supports iff both arms pass (ratio >= 3, lb95 >
1.5, p < 0.05), contradicts iff either arm's ub95 < 1.5, else inconclusive.
"""

from __future__ import annotations

import json
import sys
from datetime import UTC, datetime
from functools import partial

import polars as pl

from . import build as BU
from . import common as C
from . import data as DA
from . import stats as ST

HID = "MEC-TFOPEN-SPAN-L"
W2 = (C.ms(2027, 1, 4), C.ms(2027, 6, 26))
READ_FROM = C.ms(2027, 7, 6)
LAST_NEEDED = C.ms(2027, 6, 25)
HOLIDAYS_2027H1 = frozenset({"2027-01-01", "2027-01-18", "2027-02-15", "2027-03-26", "2027-05-31", "2027-06-18"})
NAMES = ("ES_F", "NQ_F", "IVV", "QQQ")
KEYS = {"ES_F": "ES=F|1h", "NQ_F": "NQ=F|1h", "IVV": "IVV|1h", "QQQ": "QQQ|1h"}


def _patch_calendar() -> None:
    C.HOLIDAYS = frozenset(C.HOLIDAYS | HOLIDAYS_2027H1)
    C.expiry_weeks = partial(C.expiry_weeks.func if isinstance(C.expiry_weeks, partial) else C.expiry_weeks, years=(2024, 2025, 2026, 2027))
    man = json.loads((C.EXT / "manifest.json").read_text(encoding="utf-8"))
    for n in NAMES:
        C.FETCHED[n] = man[KEYS[n]]["fetched"][:19]


def read(now_ms: int | None = None) -> dict:
    now_ms = now_ms if now_ms is not None else int(datetime.now(UTC).timestamp() * 1000)
    if now_ms < READ_FROM:
        raise SystemExit(f"{HID}: refuses to read before 2027-07-06 00:00 UTC")
    C.gate()
    _patch_calendar()
    last = {n: int(DA.raw(n)["t"].max()) for n in NAMES}
    if min(last.values()) < LAST_NEEDED:
        return {"verdict": "inconclusive", "run": False, "reason": "data-failed: ext 1h not refreshed through 2027-06-25", "last_bar": {k: C.iso(v) for k, v in last.items()}}

    def w2(df: pl.DataFrame, col: str) -> pl.DataFrame:
        return df.with_columns(pl.when((pl.col(col) >= W2[0]) & (pl.col(col) < W2[1])).then(pl.lit("W2")).otherwise(pl.lit("out")).alias("seg"))

    frows = []
    for n in ("ES_F", "NQ_F"):
        p = w2(DA.futures_panel(n), "t")
        frows.append(BU.fut_span_rows(p))
    erows = []
    for n in ("IVV", "QQQ"):
        g = DA.etf_slots(DA.etf_panel(n))
        erows.append(BU.etf_span_rows(w2(g.with_columns(pl.col("t").fill_null(-1)), "t")))
    a = ST.span_test(BU.span_totals(frows, "W2"), seed=C.SEED + 41)
    b = ST.span_test(BU.span_totals(erows, "W2"), seed=C.SEED + 42)
    v = "supports" if (a.get("pass") and b.get("pass")) else "contradicts" if (a.get("fail") or b.get("fail")) else "inconclusive"
    return {"verdict": v, "run": True, "futures": a, "etf": b, "last_bar": {k: C.iso(t) for k, t in last.items()}}


def main(argv: list[str]) -> None:
    out = read()
    C.save("later_span.json", out)
    if len(argv) >= 2 and argv[0] == "--record":
        C.record(HID, "clean_holdout", out["verdict"], {"registered": argv[1], "run": out["run"], "result": out},
                 note=f"TFSESSX {HID}: {out['verdict']} (2027 H1 later read)", data="data/research/tfsessx/later_span.json")
    print(json.dumps(C.jsonable(out), indent=1))


if __name__ == "__main__":
    main(sys.argv[1:])
