"""AUD-PAPERFILL / AUD-PAPERSLIP: the paper book's pegged-entry cost model (at-exec paper.rs: fill = the first 1h open after
submission moved 1.3 bp against the trade) against a REPEG-at-the-touch entry simulated on COSTAUD's 3 s cache at the
session's decision timestamp, both measured from the decision mid.

    G=".venv/Scripts/python.exe scripts/ops/governor.py run --mb 900 --slots light --threads 1 --name pktaud_pf --"
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.pktaud.paperfill units
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.pktaud.paperfill sim
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.pktaud.paperfill test

`units` (premise: counts only) lists the units and their exclusions. `sim` (after registration; RB-1) simulates each unit
and writes data/research/pktaud/pf_units.parquet. `test` computes the registered statistics.

Unit = a distinct (session, symbol, side) among the trend-sleeve candidates (trend_zoo_ew, trend_tsmom30, trend_4h,
bookv1_specA) of a non-test session whose as_of lies in [2026-11-08, 2026-12-28 23:30) UTC (c3 coverage, a tier needs the
previous day), with entry_type pegged_limit. Candidates of different sleeves on the same symbol and side in one session share the entry and timestamp,
so they are one unit.
"""

from __future__ import annotations

import gc
import json
import sys
from datetime import UTC, datetime, timedelta

import numpy as np
import polars as pl

from ai_trader.research.pktaud import common as C

TREND = ("trend_zoo_ew", "trend_tsmom30", "trend_4h", "bookv1_specA")
T0 = datetime(2026, 11, 8, tzinfo=UTC)
T1 = datetime(2026, 12, 28, 23, 30, tzinfo=UTC)
FEE_GAP = 3.5                     # taker - maker (crypto), as COSTAUD's chase


def _as_of(s: str) -> datetime:
    return datetime.fromisoformat(s.replace("Z", "+00:00"))


def units() -> dict:
    """Units and exclusion counts (no price is read)."""
    rows, excl = [], {"sessions_total": 0, "no_session_json": 0, "pipeline_test": 0, "outside_window": 0, "no_candidates": 0,
                      "non_trend_candidates": 0, "not_pegged_limit": 0, "duplicate_sleeve_same_side": 0}
    for d in sorted(C.SESS.iterdir()):
        if not d.is_dir():
            continue
        excl["sessions_total"] += 1
        sj = d / "session.json"
        if not sj.exists():
            excl["no_session_json"] += 1
            continue
        s = json.loads(sj.read_text(encoding="utf-8"))
        if s.get("pipeline_test"):
            excl["pipeline_test"] += 1
            continue
        t = _as_of(s["as_of"])
        if not (T0 <= t < T1):
            excl["outside_window"] += 1
            continue
        cj = d / "candidates.json"
        cs = json.loads(cj.read_text(encoding="utf-8")) if cj.exists() else []
        if not cs:
            excl["no_candidates"] += 1
            continue
        seen = set()
        for c in cs:
            if c["sleeve"] not in TREND:
                excl["non_trend_candidates"] += 1
                continue
            if c.get("entry_type") != "pegged_limit":       # the paper peg model (paper.rs:513-529) applies to pegged entries only
                excl["not_pegged_limit"] += 1
                continue
            side = 1 if c["side"] == "long" else -1
            k = (d.name, c["symbol"], side)
            if k in seen:
                excl["duplicate_sleeve_same_side"] += 1
                continue
            seen.add(k)
            rows.append({"session": d.name, "as_of_ms": C.ms(t), "symbol": c["symbol"], "side": side, "sleeve": c["sleeve"], "entry_ref": float(c["entry"]),
                         "entry_type": c.get("entry_type"), "blocked": bool(c.get("blocked"))})
    u = pl.DataFrame(rows)
    u = u.with_columns((pl.col("as_of_ms") // C.DAY).alias("day"),
                       pl.when(pl.col("as_of_ms") < C.ms(C.MONTH_SPLIT)).then(pl.lit("A")).otherwise(pl.lit("B")).alias("part"))
    # tier from COSTAUD's turnover table (previous UTC day; rank among the collected linear perps)
    tv = pl.read_parquet(C.ROOT / "data" / "research" / "costaud" / "turnover.parquet").select("symbol", "day", "rank", "turnover_ok")
    tv = tv.with_columns((pl.col("day").str.to_date().cast(pl.Datetime("ms")).dt.epoch("ms") // C.DAY + 1).alias("dnext")).drop("day")
    u = u.join(tv, left_on=["symbol", "day"], right_on=["symbol", "dnext"], how="left")
    u = u.with_columns(pl.Series("tier", [C.tier_from(r, t) for r, t in zip(u["rank"].to_list(), u["turnover_ok"].to_list(), strict=True)], dtype=pl.String))
    u.write_parquet(C.guard(C.OUT / "pf_units_list.parquet"))
    out = {"exclusions": excl, "units": int(u.height), "units_no_tier": int(u["tier"].is_null().sum()),
           "by_part": {p: int(u.filter(pl.col("part") == p).height) for p in ("A", "B")},
           "days_by_part": {p: int(u.filter(pl.col("part") == p)["day"].n_unique()) for p in ("A", "B")},
           "sessions_with_units": int(u["session"].n_unique()), "symbols": sorted(u["symbol"].unique().to_list()),
           "by_tier": {str(k): int(v) for k, v in u.group_by("tier").len().iter_rows()},
           "entry_types": {str(k): int(v) for k, v in u.group_by("entry_type").len().iter_rows()},
           "minutes_after_slot": _lag_stats(u)}
    return out


def _lag_stats(u: pl.DataFrame) -> dict:
    """Mechanics (PS-1c): minutes from the 4h close to as_of, and from as_of to the next 1h open (the paper fill time)."""
    a = u["as_of_ms"].to_numpy()
    since_4h = (a % (4 * C.H1)) / 60_000
    to_open = (C.H1 - a % C.H1) / 60_000
    return {"since_4h_close_median": float(np.median(since_4h)), "since_4h_close_p90": float(np.percentile(since_4h, 90)),
            "to_next_1h_open_median": float(np.median(to_open)), "to_next_1h_open_min": float(to_open.min()), "to_next_1h_open_max": float(to_open.max())}


def sim() -> pl.DataFrame:
    """Per unit: decision mid (the last usable 3 s candle closing at or before as_of, at most 10 candles back), the REPEG
    simulation (costaud.measure.peg_rows, 15 min, chase + fee gap), the next 1h open (lake 1h bar opening at the first full
    hour after as_of) and the paper fill px = open x (1 + side x 1.3e-4)."""
    from ai_trader.research.costaud import measure as M
    from ai_trader.storage.lake import Lake

    pr = C.load("premise.json")
    if not pr.get("all_pass"):
        raise SystemExit("RB-1: premise.json all_pass is not true; AUD-PAPERFILL refuses to run")
    u = pl.read_parquet(C.OUT / "pf_units_list.parquet")
    if int(u.height) != pr["counts"]["pf"]["units"]:
        raise SystemExit("RB-1: unit count differs from the premise")
    inst = M.instruments()
    lake = Lake()
    out = []
    caps = {"liquid": 200.0, "mid": 100.0, "illiquid": 50.0}
    for sym in sorted(u["symbol"].unique().to_list()):
        us = u.filter(pl.col("symbol") == sym)
        d = M.load_sym(sym)
        if d.height == 0:
            for r in us.iter_rows(named=True):
                out.append({**r, "excl": "no_c3"})
            continue
        a = M.arrays(d)
        del d
        gc.collect()
        _stype, tick = M.sym_meta(inst, sym, a["ms"])
        b = lake.bars(sym, "1h", C.AS_OF).select("event_ts", "open")
        opens = dict(zip(b["event_ts"].dt.epoch("ms").to_list(), b["open"].to_list(), strict=True))
        n = len(a["mid"])
        for r in us.iter_rows(named=True):
            k = (r["as_of_ms"] - C.ms(C.C3_DAY0)) // 3000 - 1
            i = -1
            for j in range(k, max(k - 10, -1), -1):
                if 0 <= j < n and a["usable"][j]:
                    i = j
                    break
            nxt = (r["as_of_ms"] // C.H1 + 1) * C.H1
            op = opens.get(nxt)
            rec = {**r, "dec_i": i, "next_open_ms": nxt, "next_open": op, "excl": None}
            if i < 0:
                rec["excl"] = "no_usable_decision_candle"
            elif op is None or not np.isfinite(op):
                rec["excl"] = "no_next_1h_open"
            if rec["excl"] is None:
                q = np.array([caps.get(r["tier"], 100.0)])     # no tier (previous day < 50 % covered): the mid notional
                P = M.peg_rows(a, np.array([i]), np.array([tick[i]]), q, False, FEE_GAP)
                P = P.filter(pl.col("side") == r["side"])
                if P.height == 0:
                    rec["excl"] = "peg_window_coverage"
                else:
                    m0 = float(a["mid"][i])
                    s = r["side"]
                    px = op * (1 + s * C.ENGINE["peg_slip"] / 1e4)
                    rec.update({"mid0": m0, "sim_cost": float(P["cost"][0]), "sim_filled": bool(P["filled"][0]), "sim_w": int(P["w"][0]),
                                "paper_px": px, "paper_cost": s * 1e4 * float(np.log(px / m0)), "stale": s * 1e4 * float(np.log(op / m0))})
                    if not np.isfinite(rec["sim_cost"]):
                        rec["excl"] = "sim_cost_nan"
            out.append(rec)
        del a
        gc.collect()
        C.log(sym, len(out))
    df = pl.DataFrame(out, infer_schema_length=None)
    df.write_parquet(C.guard(C.OUT / "pf_units.parquet"))
    return df


def actual_fills() -> list[dict]:
    """The AI paper book's real entry fills (descriptive): fill price against the decision mid at the session's as_of."""
    from ai_trader.research.costaud import measure as M

    ids = {}
    for ln in (C.ROOT / "data" / "exec" / "paper_book" / "ids.jsonl").read_text(encoding="utf-8").splitlines():
        x = json.loads(ln)
        if x.get("book_run") == "ai" and x.get("kind") == "take":
            ids[x["intent_id"]] = x
    out = []
    for ln in (C.ROOT / "data" / "exec" / "paper_book" / "paper" / "ai" / "fills.jsonl").read_text(encoding="utf-8").splitlines():
        f = json.loads(ln)
        if f.get("kind") != "entry" or f["id"] not in ids:
            continue
        sid = ids[f["id"]]["session"]
        s = json.loads((C.SESS / sid / "session.json").read_text(encoding="utf-8"))
        t = C.ms(_as_of(s["as_of"]))
        side = 1 if f["side"] == "buy" else -1
        rec = {"session": sid, "symbol": f["symbol"], "strategy": f["strategy"], "side": side, "as_of": s["as_of"], "fill_ms": f["ts"], "fill_px": f["price"],
               "lag_min": (f["ts"] - t) / 60_000}
        if C.ms(C.C3_DAY0) <= t < C.ms(C.C3_END):
            d = M.load_sym(f["symbol"], files=[C.ROOT / "data" / "research" / "costaud" / "c3" / f"{datetime.fromtimestamp(t / 1000, UTC):%Y-%m-%d}.parquet"],
                           start=datetime.fromtimestamp(t / 1000, UTC).replace(hour=0, minute=0, second=0, microsecond=0),
                           end=datetime.fromtimestamp(t / 1000, UTC).replace(hour=0, minute=0, second=0, microsecond=0) + timedelta(days=1))
            if d.height:
                a = M.arrays(d)
                k = (t - int(a["ms"][0])) // 3000 - 1
                ok = [j for j in range(k, max(k - 10, -1), -1) if 0 <= j < len(a["mid"]) and a["usable"][j]]
                if ok:
                    m0 = float(a["mid"][ok[0]])
                    rec.update({"mid0": m0, "fill_cost_bp": side * 1e4 * float(np.log(f["price"] / m0))})
        out.append(rec)
    return out


def test() -> dict:
    pr = C.load("premise.json")
    if not pr.get("all_pass"):
        raise SystemExit("RB-1")
    d = pl.read_parquet(C.OUT / "pf_units.parquet")
    x = d.filter(pl.col("excl").is_null())
    res: dict = {"n_units": int(d.height), "n_used": int(x.height), "exclusions": {str(k): int(v) for k, v in d.group_by("excl").len().iter_rows()},
                 "margin": C.PF_MARGIN, "parts": {}}
    for p, seed in (("A", 0), ("B", 1)):
        xp = x.filter(pl.col("part") == p)
        g = xp["day"].to_numpy()
        paired = (xp["sim_cost"] - xp["paper_cost"]).to_numpy()
        slip = (xp["sim_cost"] - C.ENGINE["peg_slip"]).to_numpy()
        res["parts"][p] = {
            "paperfill": C.one_sided_gt(paired, g, C.PF_MARGIN, seed=C.SEED + 100 + seed),
            "paperslip": C.one_sided_gt(slip, g, C.PF_MARGIN, seed=C.SEED + 200 + seed),
            "stale": C.cr1_mean(xp["stale"].to_numpy(), g), "stale_abs_median": float(np.median(np.abs(xp["stale"].to_numpy()))) if xp.height else None,
            "sim_cost": C.cr1_mean(xp["sim_cost"].to_numpy(), g), "paper_cost": C.cr1_mean(xp["paper_cost"].to_numpy(), g),
            "fill_rate_15min": float(xp["sim_filled"].mean()) if xp.height else None,
            "by_tier": {str(k): {"n": int(v.height), "sim_cost": float(v["sim_cost"].mean()), "paper_cost": float(v["paper_cost"].mean()),
                                 "stale": float(v["stale"].mean())} for (k,), v in xp.group_by("tier")}}
    for h, key in (("AUD-PAPERFILL", "paperfill"), ("AUD-PAPERSLIP", "paperslip")):
        pa, pb = res["parts"]["A"][key], res["parts"]["B"][key]
        ok = pa["p_gt"] < 0.05 and pb["p_gt"] < 0.05
        bad = pa["p_lt"] < 0.05 or pb["p_lt"] < 0.05
        res[h] = {"pass": ok, "fail": bad, "decisive_p": max(pa["p_gt"], pb["p_gt"]), "decisive_p_analytic": max(pa["p_gt_analytic"], pb["p_gt_analytic"]),
                  "parts": {p: ("supports" if res["parts"][p][key]["p_gt"] < 0.05 else "contradicts" if res["parts"][p][key]["p_lt"] < 0.05 else "inconclusive")
                            for p in ("A", "B")}}
    res["actual_fills"] = actual_fills()
    C.save("res_pf.json", res)
    return res


def main(argv: list[str]) -> None:
    if argv[0] == "units":
        print(json.dumps(C.jsonable(units()), indent=1))
    elif argv[0] == "sim":
        sim()
    elif argv[0] == "test":
        print(json.dumps(C.jsonable(test()), indent=1)[:5000])


if __name__ == "__main__":
    main(sys.argv[1:])
