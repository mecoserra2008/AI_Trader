"""D-COSTAUD-0 (block COSTAUD): reproduce before reuse, spot checks, point in time. Run after the registration and before any
target statistic (RB-1: stats refuses to start unless every item here passed).

    (a) as1        H-AS1 on UNTESTED-2's own cache (published pooling, outputs redirected) = A h30 +0.436 / B +0.441,
                   1,095,926 events; and with MICRO's corrected pooling (missing markouts dropped per event) from the MICRO
                   cache = A +0.444 / B +0.433 (MICRO report section 5)
    (b) scale      SCALE's impact coefficient Y = 4.38 (M1, square root through the origin) from SCALE's own bin cache
    (c) spot       >= 10 whole-glob Lake.read_asof spot checks per source (c3 cache rows, instruments snapshots); the c3 cache
                   against the MICRO cache on shared columns (mid, spread_bps, book_cov, notional) for 12 symbol-days
    (d) pit        max known_ts of every c3 read <= AS_OF; the PIT unit tests (tests/test_costaud.py) pass

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -W ignore -m ai_trader.research.costaud.repro as1|scale|spot|pit|all
"""

from __future__ import annotations

import json
import random
import subprocess
import sys
from datetime import datetime, timedelta

import numpy as np
import polars as pl
import pyarrow.parquet as pq

from ai_trader.research.costaud import common as C

AS1_REF = {"A_h30": 0.436, "B_h30": 0.441, "n_events": 1_095_926}
AS1_FIX_REF = {"A_h30": 0.444, "B_h30": 0.433}
SCALE_Y = 4.38


def as1() -> dict:
    from ai_trader.research.micro import common as MC
    from ai_trader.research.micro import events as E
    from ai_trader.research.micro import repro as MR
    from ai_trader.research.untested2 import flow3s as U
    from ai_trader.research.untested2.common import nw_t

    cap = {}
    U.save_json = lambda name, obj: cap.setdefault(name, obj)             # never write UNTESTED-2's outputs
    r = U.as1()
    pub = {"A_h30": r["A"]["h30"]["mean"], "A_t30": r["A"]["h30"]["t"], "B_h30": r["B"]["h30"]["mean"], "B_t30": r["B"]["h30"]["t"],
           "n_events": r["all"]["n_events"]}
    ok_pub = abs(pub["A_h30"] - AS1_REF["A_h30"]) <= 1e-3 and abs(pub["B_h30"] - AS1_REF["B_h30"]) <= 1e-3 and pub["n_events"] == AS1_REF["n_events"]
    # corrected pooling (MICRO): markouts with a missing endpoint dropped per event, not per hour
    hourly = []
    for p in MC.TIER_A:
        d = E.load_book("linear", p)
        if d.height == 0:
            continue
        t = d["ms"].to_numpy()
        mid = E.usable_mid(d)
        ofi_v, z, sd = E.ofi_z(d)
        ev = E.event_index(ofi_v, z, sd, mid)
        sign = np.sign(ofi_v[ev])
        lm = np.log(mid)
        e = pl.DataFrame({"hour": t[ev] // MC.MS_H, "m30": E.markouts(lm, ev, sign, 10)}).with_columns(pl.col("m30").fill_nan(None))
        hourly.append(e.group_by("hour").agg(pl.col("m30").mean()).with_columns(pl.lit(p).alias("symbol")))
        del d
    H = pl.concat(hourly)
    H = H.with_columns(pl.Series("part", np.where(H["hour"].to_numpy() * MC.MS_H < MC.ms(MR.U2_SPLIT), "A", "B")))
    fix = {}
    for part in ("A", "B"):
        pooled = H.filter(pl.col("part") == part).group_by("hour").agg(pl.col("m30").mean()).sort("hour").drop_nulls()
        rr = nw_t(pooled["m30"].to_numpy(), 2)
        fix[f"{part}_h30"], fix[f"{part}_t30"] = rr["mean"], rr["t"]
    ok_fix = abs(fix["A_h30"] - AS1_FIX_REF["A_h30"]) <= 2e-3 and abs(fix["B_h30"] - AS1_FIX_REF["B_h30"]) <= 2e-3
    out = {"published": {"ref": AS1_REF, "got": pub, "pass": bool(ok_pub)}, "corrected": {"ref": AS1_FIX_REF, "got": fix, "pass": bool(ok_fix)},
           "pass": bool(ok_pub and ok_fix)}
    C.save("repro_as1.json", out)
    return out


def scale() -> dict:
    from ai_trader.research.scale import impact as I

    d = I.load_bins()
    f = I.fit(I.curve(I.sel(d)))
    parts = {p: I.fit(I.curve(I.sel(d)[lambda x: x["part"] == p]))["Y"] for p in ("A", "B")}
    pub = json.loads((C.ROOT / "data" / "research" / "scale" / "impact_results.json").read_text(encoding="utf-8"))
    out = {"Y": f["Y"], "Y_published_file": pub["primary"]["Y"], "Y_by_part": parts, "ref": SCALE_Y,
           "pass": bool(abs(f["Y"] - SCALE_Y) <= 0.005 and abs(f["Y"] - pub["primary"]["Y"]) <= 1e-12)}
    C.save("repro_scale.json", out)
    return out


def spot(n: int = 12) -> dict:
    from ai_trader.storage.lake import Lake

    rng = random.Random(C.SEED)
    lake = Lake()
    lake.con.execute("SET memory_limit = '512MB'")
    lake.con.execute("SET threads = 1")
    out = {}
    chk = []
    fs = sorted(C.C3.glob("2026-*.parquet"))
    for _ in range(2 * n):
        f = rng.choice(fs)
        pf = pq.ParquetFile(f)
        df = pl.from_arrow(pf.read_row_group(rng.randrange(pf.num_row_groups)))
        row = df.row(rng.randrange(df.height), named=True)
        del df, pf
        t = datetime.fromtimestamp(row["ms"] / 1000, tz=C.UTC)
        g = lake.read_asof("flow_3s", C.AS_OF, symbols=[row["symbol"]], start=t, end=t + timedelta(seconds=3),
                           filters={"venue": "bybit", "category": "linear"})
        gr = g.row(0, named=True) if g.height == 1 else None
        ok = gr is not None
        if ok:
            pairs = {"mid": ("mid", False), "low": ("low", False), "high": ("high", False), "spread_bps": ("spread_bps", True),
                     "db25": ("depth_bid_25", True), "da25": ("depth_ask_25", True), "span": ("book_span_bps", True),
                     "book_cov": ("book_cov", True), "bn": ("buy_notional", True), "sn": ("sell_notional", True)}
            for c, (lc, f32) in pairs.items():
                a, v = row[c], gr[lc]
                if (a is None) != (v is None):
                    ok = False
                elif a is not None and abs(float(a) - float(np.float32(v) if f32 else v)) > 1e-9:
                    ok = False
        chk.append({"symbol": row["symbol"], "ms": row["ms"], "rows": g.height, "ok": bool(ok)})
    out["c3"] = chk
    inst = pl.read_parquet(C.ROOT / "data" / "research" / "micro" / "instruments.parquet").filter(pl.col("category") == "linear")
    chk = []
    for _ in range(n):
        row = inst.row(rng.randrange(inst.height), named=True)
        g = lake.read_asof("instruments", row["known_ts"], symbols=[row["symbol"]], filters={"venue": "bybit", "category": "linear"})
        g = g.filter((pl.col("category") == "linear") & (pl.col("event_ts") == row["event_ts"]))
        ok = g.height == 1 and g["tick_size"][0] == row["tick_size"] and g["symbol_type"][0] == row["symbol_type"]
        chk.append({"symbol": row["symbol"], "event_ts": str(row["event_ts"]), "ok": bool(ok)})
    out["instruments"] = chk
    # c3 vs the MICRO cache on shared columns (same reader, same AS_OF family): 12 symbol-days
    chk = []
    mf = C.ROOT / "data" / "research" / "micro" / "f3" / "linear"
    for _ in range(n):
        f = rng.choice(fs)
        syms = pl.scan_parquet(f).select("symbol").unique().collect()["symbol"].to_list()
        s = rng.choice(sorted(syms))
        a = pl.scan_parquet(f).filter(pl.col("symbol") == s).select("ms", "mid", "spread_bps", "book_cov", "bn", "sn").collect()
        b = pl.scan_parquet(mf / f.name).filter(pl.col("symbol") == s).select("ms", "mid", "spread_bps", "book_cov", "bn", "sn").collect()
        j = a.join(b, on="ms", how="full", suffix="_m", coalesce=True)
        same_keys = a.height == b.height == j.height
        md = max(float((j[c] - j[f"{c}_m"]).abs().max() or 0.0) for c in ("mid", "spread_bps", "book_cov", "bn", "sn")) if same_keys else None
        chk.append({"day": f.stem, "symbol": s, "rows": a.height, "rows_micro": b.height, "same_keys": bool(same_keys), "max_abs_diff": md,
                    "ok": bool(same_keys and md is not None and md <= 1e-9)})
    out["c3_vs_micro"] = chk
    out["pass"] = all(c["ok"] for v in out.values() if isinstance(v, list) for c in v)
    C.save("repro_spot.json", out)
    return out


def pit() -> dict:
    log = [json.loads(x) for x in (C.OUT / "build_log.jsonl").read_text(encoding="utf-8").splitlines()]
    ks = [r["kmax"] for r in log if r.get("kmax")]
    kmax = max(datetime.fromisoformat(k) for k in ks) if ks else None
    inst = pl.read_parquet(C.ROOT / "data" / "research" / "micro" / "instruments.parquet")["known_ts"].max()
    t = subprocess.run([sys.executable, "-m", "pytest", "-q", "tests/test_costaud.py"], cwd=C.ROOT, capture_output=True, text=True)
    out = {"c3_kmax": kmax, "instruments_kmax": inst, "as_of": C.AS_OF, "unit_tests_rc": t.returncode,
           "unit_tests_tail": t.stdout.strip().splitlines()[-1:],
           "pass": bool(kmax is not None and kmax <= C.AS_OF and inst <= C.AS_OF and t.returncode == 0)}
    C.save("repro_pit.json", out)
    return out


def all_() -> dict:
    r = {k: f() for k, f in (("as1", as1), ("scale", scale), ("spot", spot), ("pit", pit))}
    r["pass"] = all(v["pass"] for v in r.values())
    C.save("repro_all.json", {k: (v["pass"] if isinstance(v, dict) else v) for k, v in r.items()})
    return r


if __name__ == "__main__":
    cmd = sys.argv[1]
    fn = all_ if cmd == "all" else globals()[cmd]
    print(json.dumps(C.jsonable(fn()), indent=1)[:5000])
