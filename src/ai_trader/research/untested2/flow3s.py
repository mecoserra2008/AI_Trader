"""UNTESTED-2 batch 2 on flow_3s: H-AS1, H-RV4, H-F5 and the D-UNT2-1 checks (registered f10b33d, UNTESTED2b.yaml).

Pass 1 (heavy, governor heavy slot): one UTC day partition at a time, point in time, Tier-A perps and spots only, written
to data/research/untested2/f3/<category>/<day>.parquet. Pass 2: per symbol from those files.

    G=".venv/Scripts/python.exe scripts/ops/governor.py run --mb 900 --slots heavy --threads 1 --name unt2_flow --"
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.untested2.flow3s extract
    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.untested2.flow3s d1|as1|rv4|f5
"""

from __future__ import annotations

import json
import math
import sys
import time
from datetime import UTC, datetime, timedelta

import numpy as np
import polars as pl
from scipy import stats

from ai_trader.research.untested2.common import OUT, SEED, guard, nw_t, save_json

AS_OF = datetime(2026, 12, 29, 3, 0, tzinfo=UTC)
START = datetime(2026, 11, 7, tzinfo=UTC)
END = datetime(2026, 12, 29, tzinfo=UTC)
PART_B = datetime(2026, 12, 3, tzinfo=UTC)
SPOT = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "HYPEUSDT", "NEARUSDT", "PEPEUSDT", "ENAUSDT", "DOGEUSDT", "SUIUSDT",
        "TRUMPUSDT", "WLDUSDT", "UNIUSDT", "LINKUSDT", "BNBUSDT", "AAVEUSDT", "LITUSDT", "XAUTUSDT", "BEAMUSDT", "PUMPUSDT"]
PERP_OF = {s: s for s in SPOT} | {"PEPEUSDT": "1000PEPEUSDT", "PUMPUSDT": "PUMPFUNUSDT"}
PERPS = [PERP_OF[s] for s in SPOT]
COLS = {"linear": ["symbol", "event_ts", "mid", "ofi", "obi_l1", "low", "high", "spread_bps", "book_cov", "known_ts"],
        "spot": ["symbol", "event_ts", "mid", "book_cov", "known_ts"]}
S3 = 3_000
F3 = OUT / "f3"


class DayPart:
    """forward_tests._DayPartition for any category: Lake.read_asof over one hive day directory of flow_3s."""

    def __init__(self, lake, day: datetime, category: str):
        self._lake = lake
        self._dir = lake.root / "flow_3s" / "venue=bybit" / f"category={category}" / f"date={day.date().isoformat()}"

    def __getattr__(self, name):
        return getattr(self._lake, name)

    def exists(self) -> bool:
        return self._dir.is_dir() and any(self._dir.glob("*.parquet"))

    def _glob(self, table: str) -> str:
        assert table == "flow_3s", table
        return self._dir.as_posix() + "/*.parquet"

    def read_asof(self, table, as_of, **kw):
        from ai_trader.storage.lake import Lake

        return Lake.read_asof(self, table, as_of, **kw)


def days() -> list[datetime]:
    out, d = [], START
    while d < END:
        out.append(d)
        d += timedelta(days=1)
    return out


def extract() -> dict:
    from ai_trader.storage.lake import Lake

    lake = Lake()
    log = []
    t0 = time.time()
    for cat, syms in (("linear", PERPS), ("spot", SPOT)):
        od = F3 / cat
        od.mkdir(parents=True, exist_ok=True)
        for day in days():
            p = od / f"{day.date().isoformat()}.parquet"
            if p.is_file():
                continue
            part = DayPart(lake, day, cat)
            if not part.exists():
                log.append({"cat": cat, "day": str(day.date()), "rows": 0})
                continue
            parts, kmax = [], None
            for i in range(0, len(syms), 8):
                df = part.read_asof("flow_3s", AS_OF, symbols=syms[i:i + 8], start=day, end=day + timedelta(days=1),
                                    filters={"venue": "bybit", "category": cat}, columns=COLS[cat])
                if df.height:
                    k = df["known_ts"].max()
                    kmax = k if kmax is None or k > kmax else kmax
                    parts.append(df.drop("known_ts"))
                del df
            d = pl.concat(parts, how="vertical_relaxed") if parts else pl.DataFrame()
            tmp = guard(od / f"{day.date().isoformat()}.parquet.tmp")
            d.write_parquet(tmp)
            tmp.replace(p)
            log.append({"cat": cat, "day": str(day.date()), "rows": d.height, "max_known_ts": str(kmax)})
            print(json.dumps(log[-1]), f"{time.time() - t0:.0f}s", flush=True)
            del d, parts
    save_json("f3_extract_log.json", log)
    return {"days": len(log)}


def load(cat: str, sym: str) -> pl.DataFrame:
    """One symbol's candles on a full 3 s grid over [START, END) (missing candles = nulls)."""
    fs = sorted((F3 / cat).glob("*.parquet"))
    d = pl.concat([pl.scan_parquet(f).filter(pl.col("symbol") == sym).collect() for f in fs], how="vertical_relaxed").drop("symbol")
    d = d.with_columns(pl.col("event_ts").dt.epoch("ms").alias("ms")).sort("ms").unique("ms", keep="last", maintain_order=True)
    s0, s1 = int(START.timestamp() * 1000), int(END.timestamp() * 1000)
    g = pl.DataFrame({"ms": np.arange(s0, s1, S3, dtype=np.int64)})
    return g.join(d.drop("event_ts"), on="ms", how="left").sort("ms")


def usable_mid(d: pl.DataFrame) -> np.ndarray:
    m = d["mid"].cast(pl.Float64).fill_null(np.nan).to_numpy()
    c = d["book_cov"].cast(pl.Float64).fill_null(0.0).to_numpy()
    return np.where(np.isfinite(m) & (m > 0) & (c >= 0.5), m, np.nan)


def part_of(ms: np.ndarray) -> np.ndarray:
    return np.where(ms < int(PART_B.timestamp() * 1000), "A", "B")


def roll_stats(x: np.ndarray, w: int, min_n: int) -> tuple[np.ndarray, np.ndarray]:
    """Trailing mean / sd over x[t-w .. t-1] (NaN ignored), NaN when fewer than min_n valid."""
    ok = np.isfinite(x)
    v = np.where(ok, x, 0.0)
    c1 = np.r_[0.0, np.cumsum(v)]
    c2 = np.r_[0.0, np.cumsum(v * v)]
    cn = np.r_[0, np.cumsum(ok)]
    n = len(x)
    i = np.arange(n)
    a = np.maximum(i - w, 0)
    k = cn[i] - cn[a]
    s1 = c1[i] - c1[a]
    s2 = c2[i] - c2[a]
    with np.errstate(all="ignore"):
        mu = s1 / k
        var = (s2 - k * mu * mu) / (k - 1)
    sd = np.sqrt(np.maximum(var, 0))
    bad = k < min_n
    return np.where(bad, np.nan, mu), np.where(bad, np.nan, sd)


# ====================================================================== H-AS1
AS_H = {3: 1, 30: 10, 60: 20, 300: 100}


def as1() -> dict:
    per_sym, hourly = {}, []
    for p in PERPS:
        d = load("linear", p)
        if d.height == 0:
            continue
        ms = d["ms"].to_numpy()
        mid = usable_mid(d)
        cov = d["book_cov"].cast(pl.Float64).fill_null(0.0).to_numpy()
        ofi = d["ofi"].cast(pl.Float64).fill_null(np.nan).to_numpy()
        ofi_v = np.where(cov >= 0.5, ofi, np.nan)
        mu, sd = roll_stats(ofi_v, 1200, 600)
        with np.errstate(all="ignore"):
            z = (ofi_v - mu) / sd
        ev = np.flatnonzero(np.isfinite(z) & (np.abs(z) >= 2) & (sd > 0) & np.isfinite(mid) & (ofi_v != 0))
        lm = np.log(mid)
        rec = {"ms": ms[ev], "sign": np.sign(ofi_v[ev])}
        for h, k in AS_H.items():
            j = ev + k
            okj = j < len(lm)
            m = np.full(len(ev), np.nan)
            m[okj] = rec["sign"][okj] * 1e4 * (lm[j[okj]] - lm[ev[okj]])
            rec[f"m{h}"] = m
        e = pl.DataFrame(rec).with_columns((pl.col("ms") // 3_600_000).alias("hour"), pl.lit(p).alias("symbol"))
        hourly.append(e.group_by(["symbol", "hour"]).agg([pl.col(f"m{h}").mean() for h in AS_H] + [pl.len().alias("n")]))
        per_sym[p] = {"n_events": int(len(ev)), "share_events": float(len(ev) / max(np.isfinite(z).sum(), 1))}
        del d, e
    H = pl.concat(hourly).sort(["symbol", "hour"])
    H = H.with_columns(pl.Series("part", part_of((H["hour"] * 3_600_000).to_numpy())))
    out = {"per_symbol": per_sym}
    for part in ("A", "B", "all"):
        sub = H if part == "all" else H.filter(pl.col("part") == part)
        pooled = sub.group_by("hour").agg([pl.col(f"m{h}").mean() for h in AS_H]).sort("hour")
        res = {f"h{h}": nw_t(pooled[f"m{h}"].to_numpy(), 2) for h in AS_H}
        ps = {}
        for p in PERPS:
            q = sub.filter(pl.col("symbol") == p)
            if q.height:
                ps[p] = {f"h{h}": nw_t(q[f"m{h}"].to_numpy(), 2) for h in (30, 60)}
        res["n_perps_t_gt2_both"] = sum(1 for v in ps.values() if v["h30"]["t"] > 2 and v["h60"]["t"] > 2)
        res["n_perps_t_lt_m2_both"] = sum(1 for v in ps.values() if v["h30"]["t"] < -2 and v["h60"]["t"] < -2)
        res["per_perp"] = ps
        res["n_events"] = int(sub["n"].sum())
        out[part] = res
    A, B = out["A"], out["B"]
    if A["h30"]["mean"] > 0 and A["h30"]["t"] > 2 and A["h60"]["mean"] > 0 and A["h60"]["t"] > 2 and \
            B["h30"]["mean"] > 0 and B["h30"]["p_gt"] < 0.05 and B["h60"]["mean"] > 0 and B["h60"]["p_gt"] < 0.05:
        v = "supports"
    elif A["h30"]["mean"] < 0 and A["h30"]["t"] < -2 and A["h60"]["mean"] < 0 and A["h60"]["t"] < -2:
        v = "contradicts"
    else:
        v = "inconclusive"
    prof = {h: out["all"][f"h{h}"]["mean"] for h in AS_H}
    out.update(verdict=v, decisive_p=max(A["h30"]["p_gt"], A["h60"]["p_gt"]), decisive_p_contra=max(A["h30"]["p_lt"], A["h60"]["p_lt"]),
               profile_bp=prof, ratio_300_60=prof[300] / prof[60] if prof[60] else float("nan"),
               peak_h=max(prof, key=lambda h: prof[h]))
    save_json("as1_results.json", out)
    return out


# ====================================================================== H-RV4
def rv4() -> dict:
    events = []
    for s in SPOT:
        p = PERP_OF[s]
        a, b = load("linear", p), load("spot", s)
        if a.height == 0 or b.height == 0:
            continue
        ms = a["ms"].to_numpy()
        bs = np.log(usable_mid(a)) - np.log(usable_mid(b))
        mu, sd = roll_stats(bs, 28800, 14400)
        with np.errstate(all="ignore"):
            z = (bs - mu) / sd
        flag = np.flatnonzero(np.isfinite(z) & (np.abs(z) >= 3) & (sd > 0))
        last = -10**9
        n = len(bs)
        for i in flag:
            if i - last <= 1200:
                continue
            last = i
            j = i + 1200
            if j >= n or not np.isfinite(bs[j]):
                continue
            exc = bs[i] - mu[i]
            path = bs[i + 1:j + 1]
            best = np.nanmax((bs[i] - path) / exc) if np.isfinite(path).any() else np.nan
            events.append({"pair": s, "ms": int(ms[i]), "z": float(z[i]), "R": float((bs[i] - bs[j]) / exc), "R_best": float(best),
                           "exc_bp": float(1e4 * exc)})
        del a, b
    E = pl.DataFrame(events).with_columns(pl.Series("part", part_of(np.array([e["ms"] for e in events]))))
    out = {"n_events": E.height}
    for part in ("A", "B", "all"):
        sub = E if part == "all" else E.filter(pl.col("part") == part)
        g = sub.group_by("pair").agg(pl.col("R").median().alias("med"), pl.col("R").mean().alias("mean"), pl.len().alias("n"),
                                     pl.col("R_best").median().alias("med_best"))
        g = g.filter(pl.col("n") >= 10).sort("pair")
        meds = g["med"].to_numpy()
        if len(meds) >= 2:
            tt = stats.ttest_1samp(meds - 0.5, 0.0)
            t, df = float(tt.statistic), len(meds) - 1
            p_gt, p_lt = float(stats.t.sf(t, df)), float(stats.t.cdf(t, df))
        else:
            t, p_gt, p_lt = float("nan"), float("nan"), float("nan")
        hr = sub.with_columns((pl.col("ms") // 3_600_000).alias("h")).group_by("h").agg(pl.col("R").mean()).sort("h")
        out[part] = {"n_pairs": int(len(meds)), "median_over_pairs": float(np.median(meds)) if len(meds) else float("nan"),
                     "t": t, "p_gt": p_gt, "p_lt": p_lt, "pooled_median_R": float(sub["R"].median()) if sub.height else float("nan"),
                     "hourly_mean_R": nw_t(hr["R"].to_numpy(), 2) if hr.height else None, "n_events": sub.height,
                     "median_best_over_pairs": float(np.median(g["med_best"].to_numpy())) if len(meds) else float("nan"),
                     "per_pair": {r["pair"]: {"n": r["n"], "median": r["med"], "mean": r["mean"]} for r in g.iter_rows(named=True)}}
    A, B = out["A"], out["B"]
    if A["median_over_pairs"] > 0.5 and A["t"] > 2 and B["median_over_pairs"] > 0.5 and B["p_gt"] < 0.05:
        v = "supports"
    elif A["median_over_pairs"] < 0.5 and A["t"] < -2:
        v = "contradicts"
    else:
        v = "inconclusive"
    out.update(verdict=v, decisive_p=A["p_gt"], decisive_p_contra=A["p_lt"])
    E.write_parquet(guard(OUT / "rv4_events.parquet"))
    save_json("rv4_results.json", out)
    return out


# ====================================================================== H-F5
def ticks() -> dict:
    from ai_trader.storage.lake import Lake

    df = Lake().read_asof("instruments", AS_OF, filters={"venue": "bybit", "category": "linear"}, columns=["symbol", "tick_size", "known_ts"])
    return dict(zip(df["symbol"].to_list(), df["tick_size"].to_list(), strict=True))


def f5() -> dict:
    from ai_trader.research.execv1c.common import f3_repeg, touch

    dec = pl.read_parquet(OUT / "f5_entries.parquet")
    tk = ticks()
    rows = []
    for sym in dec["symbol"].unique().sort().to_list():
        d = load("linear", sym)
        ms = d["ms"].to_numpy()
        mid = usable_mid(d)
        sp = d["spread_bps"].cast(pl.Float64).fill_null(np.nan).to_numpy()
        lo = d["low"].cast(pl.Float64).fill_null(np.nan).to_numpy()
        hi = d["high"].cast(pl.Float64).fill_null(np.nan).to_numpy()
        obi = d["obi_l1"].cast(pl.Float64).fill_null(np.nan).to_numpy()
        cov = d["book_cov"].cast(pl.Float64).fill_null(0.0).to_numpy()
        tick = float(tk[sym])
        for r in dec.filter(pl.col("symbol") == sym).iter_rows(named=True):
            t = int(r["entry_ts"].timestamp() * 1000)
            i0 = int(np.searchsorted(ms, t))           # candle starting at t
            side = int(r["side"])
            buy = side > 0
            base = {"symbol": sym, "t": t, "side": side, "unit": r["unit"]}
            if i0 < 1 or i0 + 300 > len(ms) or not (np.isfinite(mid[i0 - 1]) and np.isfinite(sp[i0 - 1])):
                rows.append({**base, "ok": False})
                continue
            m0 = float(mid[i0 - 1])
            bid0, ask0 = touch(m0, float(sp[i0 - 1]), tick)
            w = slice(i0, i0 + 300)
            lw, hw, mw, sw = lo[w], hi[w], mid[w], sp[w]

            def chase() -> float:
                for k in range(299, -1, -1):
                    if np.isfinite(mw[k]) and np.isfinite(sw[k]):
                        b, a = touch(float(mw[k]), float(sw[k]), tick)
                        return a if buy else b
                return float("nan")

            j, px = f3_repeg(lw, hw, mw, sw, buy, tick, bid0, ask0)
            imm_fill = j >= 0
            imm_px = px if imm_fill else chase()
            arm = np.flatnonzero((cov[w] >= 0.5) & np.isfinite(obi[w]) & (side * obi[w] >= 0.2))
            del_fill, del_px, arm_j = False, float("nan"), int(arm[0]) if len(arm) else -1
            if arm_j >= 0 and arm_j + 1 < 300 and np.isfinite(mw[arm_j]) and np.isfinite(sw[arm_j]):
                b1, a1 = touch(float(mw[arm_j]), float(sw[arm_j]), tick)
                j2, px2 = f3_repeg(lw[arm_j + 1:], hw[arm_j + 1:], mw[arm_j + 1:], sw[arm_j + 1:], buy, tick, b1, a1)
                del_fill, del_px = j2 >= 0, px2
            if not del_fill:
                del_px = chase()
            s_imm = side * 1e4 * (imm_px - m0) / m0
            s_del = side * 1e4 * (del_px - m0) / m0
            rows.append({**base, "ok": bool(np.isfinite(s_imm) and np.isfinite(s_del)), "m0": m0, "s_imm": s_imm, "s_del": s_del,
                         "imm_fill": imm_fill, "del_fill": del_fill, "armed": arm_j >= 0, "arm_s": 3 * arm_j if arm_j >= 0 else None,
                         "s_imm_fee": s_imm + (2.0 if imm_fill else 5.5), "s_del_fee": s_del + (2.0 if del_fill else 5.5)})
        del d
    T = pl.DataFrame(rows, infer_schema_length=None)
    T.write_parquet(guard(OUT / "f5_sim.parquet"))
    T = T.filter(pl.col("ok")).with_columns(pl.Series("part", part_of(T.filter(pl.col("ok"))["t"].to_numpy())))
    out = {"n_decisions": dec.height, "n_ok": T.height}
    for part in ("A", "B", "all"):
        sub = T if part == "all" else T.filter(pl.col("part") == part)
        si, sd_ = sub["s_imm"].to_numpy(), sub["s_del"].to_numpy()
        D = si - sd_
        npos, nneg = int((D > 0).sum()), int((D < 0).sum())
        mi, md = float(np.median(si)), float(np.median(sd_))
        I = (mi - md) / abs(mi) if mi != 0 else float("nan")
        k, n = int(sub["del_fill"].sum()), sub.height
        cp_hi = float(stats.beta.ppf(0.975, k + 1, n - k)) if k < n else 1.0
        out[part] = {"n": n, "median_imm": mi, "median_del": md, "improvement": I, "fill_imm": float(sub["imm_fill"].mean()),
                     "fill_del": k / n if n else float("nan"), "fill_del_cp_hi": cp_hi, "armed_share": float(sub["armed"].mean()),
                     "d_pos": npos, "d_neg": nneg,
                     "sign_p_gt": float(stats.binomtest(npos, npos + nneg, 0.5, alternative="greater").pvalue) if npos + nneg else float("nan"),
                     "sign_p_lt": float(stats.binomtest(npos, npos + nneg, 0.5, alternative="less").pvalue) if npos + nneg else float("nan"),
                     "median_imm_fee": float(np.median(sub["s_imm_fee"].to_numpy())), "median_del_fee": float(np.median(sub["s_del_fee"].to_numpy())),
                     "mean_imm": float(si.mean()), "mean_del": float(sd_.mean())}
    A, B = out["A"], out["B"]
    if A["improvement"] >= 0.30 and A["fill_del"] >= 0.80 and A["sign_p_gt"] < 0.05 and B["improvement"] > 0 and B["sign_p_gt"] < 0.05 \
            and B["fill_del"] >= 0.80:
        v = "supports"
    elif (A["improvement"] < 0 and A["sign_p_lt"] < 0.05) or A["fill_del_cp_hi"] < 0.80:
        v = "contradicts"
    else:
        v = "inconclusive"
    out.update(verdict=v, decisive_p=A["sign_p_gt"])
    save_json("f5_results.json", out)
    return out


# ====================================================================== D-UNT2-1
def d1() -> dict:
    from ai_trader.storage.lake import Lake

    lake = Lake()
    rng = np.random.default_rng(SEED)
    res = {"values": [], "rollup": []}
    for cat, syms, cols in (("linear", PERPS, ("mid", "ofi", "obi_l1")), ("spot", SPOT, ("mid",))):
        fs = sorted((F3 / cat).glob("*.parquet"))
        for _ in range(4 if cat == "linear" else 10):
            f = fs[int(rng.integers(len(fs)))]
            day = pl.read_parquet(f)
            r = day.row(int(rng.integers(day.height)), named=True)
            t = r["event_ts"]
            q = lake.read_asof("flow_3s", AS_OF, symbols=[r["symbol"]], start=t, end=t + timedelta(seconds=3),
                               filters={"venue": "bybit", "category": cat}, columns=["event_ts", *cols, "known_ts"])
            for c in cols:
                a, b = r[c], (q[c][0] if q.height else None)
                ok = (a is None and b is None) or (a is not None and b is not None and math.isclose(float(a), float(b), rel_tol=1e-6, abs_tol=1e-9))
                res["values"].append({"cat": cat, "symbol": r["symbol"], "ts": str(t), "col": c, "file": a, "lake": b, "ok": bool(ok),
                                      "known_ts_le_asof": bool(q.height == 0 or q["known_ts"].max() <= AS_OF)})
    # flow_1m rollup: 10 (symbol, minute) pairs from the linear day files
    fs = sorted((F3 / "linear").glob("*.parquet"))
    for _ in range(10):
        f = fs[int(rng.integers(len(fs)))]
        day = pl.read_parquet(f)
        r = day.row(int(rng.integers(day.height)), named=True)
        m0 = r["event_ts"].replace(second=0, microsecond=0)
        g = day.filter((pl.col("symbol") == r["symbol"]) & (pl.col("event_ts") >= m0) & (pl.col("event_ts") < m0 + timedelta(minutes=1))).sort("event_ts")
        o = lake.read_asof("flow_1m", AS_OF, symbols=[r["symbol"]], start=m0, end=m0 + timedelta(minutes=1), filters={"category": "linear"},
                           columns=["event_ts", "mid", "ofi", "known_ts"])
        mine_ofi = float(g["ofi"].drop_nulls().sum()) if g["ofi"].drop_nulls().len() else None
        mine_mid = g["mid"].drop_nulls()[-1] if g["mid"].drop_nulls().len() else None
        lofi = float(o["ofi"][0]) if o.height and o["ofi"][0] is not None else None
        lmid = float(o["mid"][0]) if o.height and o["mid"][0] is not None else None
        ok = (lofi is not None and mine_ofi is not None and math.isclose(mine_ofi, lofi, rel_tol=1e-5, abs_tol=1e-3)) and \
             (lmid is not None and mine_mid is not None and math.isclose(mine_mid, lmid, rel_tol=1e-9))
        res["rollup"].append({"symbol": r["symbol"], "minute": str(m0), "ofi_3s_sum": mine_ofi, "ofi_1m": lofi, "mid_3s_last": mine_mid,
                              "mid_1m": lmid, "n3": g.height, "ok": bool(ok)})
    tk = ticks()
    res["ticks"] = {s: tk.get(s) for s in pl.read_parquet(OUT / "f5_entries.parquet")["symbol"].unique().sort().to_list()}
    res["pass"] = all(x["ok"] and x["known_ts_le_asof"] for x in res["values"]) and all(x["ok"] for x in res["rollup"])
    save_json("d1_flow.json", res)
    return res


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "extract"
    fn = {"extract": extract, "as1": as1, "rv4": rv4, "f5": f5, "d1": d1}[cmd]
    r = fn()
    print(json.dumps({k: v for k, v in r.items() if k not in ("per_symbol", "values", "rollup")}, indent=1, default=str)[:6000])
