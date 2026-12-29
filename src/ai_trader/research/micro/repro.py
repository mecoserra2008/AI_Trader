"""D-MICRO-0 (registered 82a5790): reproduce before reuse, spot checks, point in time.

    (a) as1_u2   H-AS1 re-run on UNTESTED-2's own 3 s cache (output redirected; nothing written to data/research/untested2)
        as1_micro  the same statistic from the MICRO cache (UNTESTED-2's split 2026-12-03, Tier-A perps)
    (b) liqpit   LIQPIT minute cache == liqpit.build.read_day + rollup_minutes (3 symbols x 3 days, every column)
    (c) spot     >= 10 whole-glob Lake.read_asof spot checks per source
    (d) pit      max known_ts of every MICRO read <= AS_OF

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -W ignore -m ai_trader.research.micro.repro as1_u2|as1_micro|liqpit|spot|pit
"""

from __future__ import annotations

import json
import random
import sys
from datetime import datetime, timedelta

import numpy as np
import polars as pl
import pyarrow.parquet as pq

from ai_trader.research.micro import common as C

AS1_REF = {"A_h30": 0.436, "A_t30": 13.27, "B_h30": 0.441, "B_t30": 10.08, "n_events": 1_095_926}
U2_SPLIT = datetime(2026, 12, 3, tzinfo=C.UTC)


def as1_u2() -> dict:
    from ai_trader.research.untested2 import flow3s as U

    captured = {}
    U.save_json = lambda name, obj: captured.setdefault(name, obj)      # redirect: never write UNTESTED-2's outputs
    r = U.as1()
    got = {"A_h30": r["A"]["h30"]["mean"], "A_t30": r["A"]["h30"]["t"], "B_h30": r["B"]["h30"]["mean"],
           "B_t30": r["B"]["h30"]["t"], "A_h60": r["A"]["h60"]["mean"], "B_h60": r["B"]["h60"]["mean"],
           "n_events": r["all"]["n_events"]}
    ok = (abs(got["A_h30"] - AS1_REF["A_h30"]) <= 1e-3 and abs(got["B_h30"] - AS1_REF["B_h30"]) <= 1e-3
          and got["n_events"] == AS1_REF["n_events"])
    out = {"ref": AS1_REF, "got": got, "pass": bool(ok)}
    C.save("repro_as1_u2.json", out)
    return out


def as1_micro() -> dict:
    """H-AS1's pooled statistic (hourly clusters, NW lag 2, horizons 30 s / 60 s) on the MICRO cache, UNTESTED-2 split."""
    from ai_trader.research.micro import events as E
    from ai_trader.research.untested2.common import nw_t

    hourly = []
    for p in C.TIER_A:
        d = E.load_book("linear", p)
        if d.height == 0:
            continue
        t = d["ms"].to_numpy()
        mid = E.usable_mid(d)
        ofi_v, z, sd = E.ofi_z(d)
        ev = E.event_index(ofi_v, z, sd, mid)
        sign = np.sign(ofi_v[ev])
        lm = np.log(mid)
        e = pl.DataFrame({"hour": t[ev] // C.MS_H, "m30": E.markouts(lm, ev, sign, 10), "m60": E.markouts(lm, ev, sign, 20)})
        hourly.append(e.group_by("hour").agg(pl.col("m30").mean(), pl.col("m60").mean(), pl.len().alias("n"))
                      .with_columns(pl.lit(p).alias("symbol")))
        del d
    H = pl.concat(hourly)
    H = H.with_columns(pl.Series("part", np.where(H["hour"].to_numpy() * C.MS_H < C.ms(U2_SPLIT), "A", "B")))
    got = {"n_events": int(H["n"].sum())}
    for part in ("A", "B"):
        pooled = H.filter(pl.col("part") == part).group_by("hour").agg(pl.col("m30").mean(), pl.col("m60").mean()).sort("hour")
        for h in ("m30", "m60"):
            r = nw_t(pooled[h].to_numpy(), 2)
            got[f"{part}_{h}"] = r["mean"]
            got[f"{part}_{h}_t"] = r["t"]
    u2 = C.load("repro_as1_u2.json")["got"]
    diffs = {"A_h30": abs(got["A_m30"] - u2["A_h30"]), "B_h30": abs(got["B_m30"] - u2["B_h30"]),
             "A_h60": abs(got["A_m60"] - u2["A_h60"]), "B_h60": abs(got["B_m60"] - u2["B_h60"]),
             "n_rel": abs(got["n_events"] / u2["n_events"] - 1)}
    ok = max(diffs["A_h30"], diffs["B_h30"], diffs["A_h60"], diffs["B_h60"]) <= 0.01 and diffs["n_rel"] <= 0.01
    out = {"got": got, "u2": u2, "diffs": diffs, "pass": bool(ok)}
    C.save("repro_as1_micro.json", out)
    return out


def liqpit() -> dict:
    from ai_trader.research.forward_tests import _flow_lake
    from ai_trader.research.liqpit import build as LB
    from ai_trader.research.liqpit import common as LC

    lake = _flow_lake(None, "192MB")
    lake.con.execute("SET threads = 1")
    res = []
    syms = ["BTCUSDT", "ETHUSDT", "MAVIAUSDT"]
    for ds in ("2026-11-15", "2026-12-13", "2026-12-27"):
        day = datetime.fromisoformat(ds).replace(tzinfo=C.UTC)
        mine = LB.rollup_minutes(LB.read_day(lake, day, syms)).sort("symbol", "ts")
        cache = pl.read_parquet(LC.MIN_DIR / f"{ds}.parquet").filter(pl.col("symbol").is_in(syms)).sort("symbol", "ts")
        cols = [c for c in cache.columns if c not in ("symbol", "ts")]
        same_keys = mine.height == cache.height and (mine["ts"] == cache["ts"]).all() and (mine["symbol"] == cache["symbol"]).all()
        maxd, nullsame = 0.0, True
        if same_keys:
            for c in cols:
                a, b = mine[c], cache[c]
                nullsame &= bool((a.is_null() == b.is_null()).all())
                if a.dtype.is_numeric():
                    x = (a.cast(pl.Float64) - b.cast(pl.Float64)).abs().max()
                    maxd = max(maxd, float(x) if x is not None else 0.0)
                else:
                    nullsame &= bool((a == b).fill_null(True).all())
        res.append({"day": ds, "rows": mine.height, "same_keys": bool(same_keys), "max_abs_diff": maxd, "null_pattern_same": nullsame})
    ok = all(r["same_keys"] and r["max_abs_diff"] == 0.0 and r["null_pattern_same"] for r in res)
    out = {"checks": res, "pass": bool(ok)}
    C.save("repro_liqpit.json", out)
    return out


def spot(n: int = 10) -> dict:
    """Whole-glob Lake.read_asof spot checks of every source MICRO reads."""
    from ai_trader.research.liqpit import build as LB
    from ai_trader.research.liqpit import common as LC
    from ai_trader.storage.lake import Lake

    rng = random.Random(C.SEED)
    lake = Lake()
    lake.con.execute("SET memory_limit = '512MB'")
    lake.con.execute("SET threads = 1")
    out = {}
    # 3 s cache (linear and spot)
    chk = []
    for cat, k in (("linear", n), ("spot", n)):
        fs = sorted((C.F3 / cat).glob("*.parquet"))
        for _ in range(k):
            f = rng.choice(fs)
            pf = pq.ParquetFile(f)                       # one row group only (memory)
            df = pl.from_arrow(pf.read_row_group(rng.randrange(pf.num_row_groups)))
            row = df.row(rng.randrange(df.height), named=True)
            del df, pf
            t = datetime.fromtimestamp(row["ms"] / 1000, tz=C.UTC)
            g = lake.read_asof("flow_3s", C.AS_OF, symbols=[row["symbol"]], start=t, end=t + timedelta(seconds=3),
                               filters={"venue": "bybit", "category": cat})
            gr = g.row(0, named=True) if g.height == 1 else None
            ok = gr is not None
            if ok:
                pairs = {"mid": gr["mid"], "ofi": gr["ofi"], "book_cov": gr["book_cov"], "spread_bps": gr["spread_bps"],
                         "bn": gr["buy_notional"], "sn": gr["sell_notional"], "n_trades": gr["n_buy"] + gr["n_sell"],
                         "bu": gr["book_updates"]}
                for c, v in pairs.items():
                    a = row[c]
                    if (a is None) != (v is None):
                        ok = False
                    elif a is not None and abs(float(a) - float(np.float32(v) if c not in ("mid", "n_trades", "bu") else v)) > 1e-9:
                        ok = False
            chk.append({"cat": cat, "symbol": row["symbol"], "ms": row["ms"], "rows": g.height, "ok": bool(ok)})
    out["f3"] = chk
    # LIQPIT minute cache vs whole-glob 3 s rows rolled up
    chk = []
    fs = sorted(LC.MIN_DIR.glob("*.parquet"))
    for _ in range(n):
        f = rng.choice(fs)
        pf = pq.ParquetFile(f)
        m = pl.from_arrow(pf.read_row_group(rng.randrange(pf.num_row_groups)))
        row = m.row(rng.randrange(m.height), named=True)
        del m, pf
        t = row["ts"]
        g = lake.read_asof("flow_3s", LC.AS_OF, symbols=[row["symbol"]], start=t, end=t + timedelta(minutes=1),
                           filters={"venue": "bybit", "category": "linear"}, columns=LB.COLS3)
        r = LB.rollup_minutes(g)
        ok = r.height == 1
        if ok:
            rr = r.row(0, named=True)
            for c in ("sp_w", "sp_c", "d25_w", "d25_c", "mid", "bn", "sn", "ofi", "n3s"):
                a, b = row[c], rr[c]
                if (a is None) != (b is None) or (a is not None and abs(float(a) - float(b)) > 1e-9):
                    ok = False
        chk.append({"symbol": row["symbol"], "ts": str(t), "ok": bool(ok)})
    out["liqpit_min"] = chk
    # liquidations: candle aggregates vs per-symbol read_asof
    liq = pl.read_parquet(C.DATA / "liq.parquet")
    chk = []
    for _ in range(n):
        row = liq.row(rng.randrange(liq.height), named=True)
        t = datetime.fromtimestamp(row["ms"] / 1000, tz=C.UTC)
        g = lake.read_asof("liquidations", C.AS_OF, symbols=[row["symbol"]], start=t, end=t + timedelta(seconds=3),
                           filters={"venue": "bybit"})
        nb = float((g.filter(pl.col("side") == "short")["price"] * g.filter(pl.col("side") == "short")["size"]).sum())
        ns = float((g.filter(pl.col("side") == "long")["price"] * g.filter(pl.col("side") == "long")["size"]).sum())
        ok = abs(nb - row["liq_buy"]) < 1e-6 and abs(ns - row["liq_sell"]) < 1e-6 and g.height == row["n_liq"]
        chk.append({"symbol": row["symbol"], "ms": row["ms"], "ok": bool(ok)})
    out["liquidations"] = chk
    # funding and instruments (the MIN-4 settlement table and the tick / interval table)
    fund = pl.read_parquet(C.DATA / "funding.parquet")
    chk = []
    for _ in range(n):
        row = fund.row(rng.randrange(fund.height), named=True)
        g = lake.read_asof("funding", C.AS_OF, symbols=[row["symbol"]], start=row["T"], end=row["T"] + timedelta(seconds=1))
        ok = g.height == 1 and abs(g["rate"][0] - row["rate"]) < 1e-15
        chk.append({"symbol": row["symbol"], "T": str(row["T"]), "ok": bool(ok)})
    out["funding"] = chk
    inst = pl.read_parquet(C.DATA / "instruments.parquet")
    chk = []
    for _ in range(n):
        row = inst.row(rng.randrange(inst.height), named=True)
        g = lake.read_asof("instruments", row["known_ts"], symbols=[row["symbol"]], filters={"venue": "bybit", "category": "linear"})
        g = g.filter((pl.col("category") == "linear") & (pl.col("event_ts") == row["event_ts"]))
        ok = g.height == 1 and g["tick_size"][0] == row["tick_size"] and g["funding_interval_min"][0] == row["funding_interval_min"]
        chk.append({"symbol": row["symbol"], "event_ts": str(row["event_ts"]), "ok": bool(ok)})
    out["instruments"] = chk
    out["pass"] = all(c["ok"] for v in out.values() if isinstance(v, list) for c in v)
    C.save("repro_spot.json", out)
    return out


def pit() -> dict:
    log = [json.loads(x) for x in (C.OUT / "build_log.jsonl").read_text(encoding="utf-8").splitlines()]
    ks = [r["kmax"] for r in log if r.get("kmax")]
    kmax = max(ks) if ks else None
    liq = pl.read_parquet(C.DATA / "liq_raw.parquet")["known_ts"].max()
    out = {"f3_kmax": kmax, "liq_kmax": str(liq), "as_of": C.AS_OF.isoformat(),
           "pass": bool(kmax is not None and datetime.fromisoformat(kmax) <= C.AS_OF and liq <= C.AS_OF)}
    C.save("repro_pit.json", out)
    return out


def tables() -> dict:
    """Small lake tables MICRO uses (read_asof at AS_OF): funding settlements of the MIN-4 perps and linear instruments
    snapshots -> data/research/micro/funding.parquet, instruments.parquet."""
    from ai_trader.storage.lake import Lake

    lake = Lake()
    lake.con.execute("SET memory_limit = '600MB'")
    lake.con.execute("SET threads = 1")
    f = lake.read_asof("funding", C.AS_OF, symbols=list(C.MIN4_PAIRS), start=C.DAY0 - timedelta(days=2), end=C.END,
                       filters={"venue": "bybit"})
    f = f.select("symbol", pl.col("event_ts").alias("T"), "rate", "known_ts").sort("symbol", "T")
    f.write_parquet(C.guard(C.DATA / "funding.parquet"))
    i = lake.read_asof("instruments", C.AS_OF, filters={"venue": "bybit"})
    # instruments has primary key (venue, symbol): read_asof keeps the latest snapshot only, so read the history directly
    hist = pl.from_arrow(lake.con.sql(
        f"SELECT category, symbol, symbol_type, tick_size, funding_interval_min, event_ts, known_ts FROM "
        f"read_parquet('{lake._glob('instruments')}', hive_partitioning = true, union_by_name = true) "
        f"WHERE category = 'linear' AND known_ts <= TIMESTAMPTZ '{C.AS_OF.isoformat()}'").to_arrow_table())
    hist = hist.unique(["symbol", "event_ts"], keep="first").sort("symbol", "event_ts")
    hist.write_parquet(C.guard(C.DATA / "instruments.parquet"))
    return {"funding_rows": f.height, "funding_kmax": str(f["known_ts"].max()), "instr_rows": hist.height,
            "instr_latest": i.height}


if __name__ == "__main__":
    cmd = sys.argv[1]
    print(json.dumps(C.jsonable(globals()[cmd]()), indent=1)[:4000])
