"""D-FIX-0 (descriptive, allowed before registration): count interval-shortening onsets on the 778 altwk funding files by
year, segment, from/to interval, liquidity tier and lake membership; same-day clustering; check snapshot interval changes
against settlement spacing; spot-check altwk rates against Lake.read_asof for the lake overlap perps.

No funding outcome after a switch is computed here. Rates are read only for the source agreement check (lake overlap) and
for the rate AT the onset print and the print before it (conditioners known at t, used to describe the cap).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/ops/governor.py run --mb 1000 --slots light --threads 1 \
        --name fix_d0 -- .venv/Scripts/python.exe -W ignore -m ai_trader.research.fix.d0
"""

from __future__ import annotations

import collections
from datetime import UTC, datetime, timedelta

import numpy as np
import polars as pl

from ai_trader.research.fix import common as C


def _lake():
    from ai_trader.storage.lake import Lake

    lk = Lake()
    lk.con.execute("SET memory_limit = '300MB'")
    lk.con.execute("SET threads = 1")
    return lk


def lake_symbols(lk) -> list[str]:
    q = (f"SELECT DISTINCT symbol FROM read_parquet('{lk._glob('funding')}', hive_partitioning = true) "
         "WHERE CAST(venue AS VARCHAR) = 'bybit'")
    return sorted(r[0] for r in lk.con.execute(q).fetchall())


def turnover_30d(sym: str, t: int) -> float | None:
    """Median daily quote turnover (by1h qv) over the 30 days before t; None with < 7 days of bars."""
    p = C.BY1H / f"{sym}.parquet"
    if not p.exists():
        return None
    h = pl.read_parquet(p, columns=["ts", "qv"]).filter((pl.col("ts") < t) & (pl.col("ts") >= t - 30 * C.DAY))
    if h.height < 24 * 7:
        return None
    d = h.with_columns((pl.col("ts") // C.DAY).alias("d")).group_by("d").agg(pl.col("qv").sum())
    return float(d["qv"].median())


def tier(tv: float | None) -> str:
    if tv is None:
        return "no_by1h"
    return "T1 >=50M" if tv >= 5e7 else "T2 5-50M" if tv >= 5e6 else "T3 <5M"


def events(lake_syms: set[str]) -> pl.DataFrame:
    rows = []
    for p in sorted(C.ALTF.glob("*.parquet")):
        f = pl.read_parquet(p).sort("ts").unique("ts", keep="last").sort("ts")
        ts, r = f["ts"].to_numpy().astype(np.int64), f["rate"].to_numpy().astype(float)
        for e in C.detect(ts):
            rows.append({"sym": p.stem, **{k: e[k] for k in ("t_on", "tau", "m_prev", "m_new")},
                         "r_prev": float(r[e["i"] - 1]), "r_on": float(r[e["i"]]), "lake": p.stem in lake_syms})
    E = pl.DataFrame(rows, schema_overrides={"tau": pl.Int64})
    E = E.with_columns(pl.Series("tv30", [turnover_30d(s, t) for s, t in zip(E["sym"], E["t_on"])], dtype=pl.Float64))
    E = E.with_columns(pl.Series("tier", [tier(v) for v in E["tv30"].to_list()]),
                       pl.Series("seg", C.segment(E["t_on"].to_numpy()).tolist()),
                       (pl.col("t_on") // C.DAY).alias("day"),
                       pl.from_epoch("t_on", time_unit="ms").dt.year().alias("year"),
                       pl.col("tau").is_not_null().alias("confirmed"))
    return E


def _tab(df: pl.DataFrame, by: list[str]) -> dict:
    return {" | ".join(str(x) for x in row[:-1]): int(row[-1]) for row in df.group_by(by).len().sort(by).iter_rows()}


def counts(E: pl.DataFrame) -> dict:
    C1 = E.filter(pl.col("confirmed"))
    out = {"n_onsets": E.height, "n_confirmed": C1.height, "n_symbols": E["sym"].n_unique(), "n_symbols_confirmed": C1["sym"].n_unique()}
    for name, df in (("all", E), ("confirmed", C1)):
        out[name] = {"by_year": _tab(df, ["year"]), "by_seg": _tab(df, ["seg"]), "by_transition": _tab(df, ["m_prev", "m_new"]),
                     "by_seg_transition": _tab(df, ["seg", "m_prev", "m_new"]),
                     "by_tier": _tab(df, ["tier"]), "by_seg_tier": _tab(df, ["seg", "tier"]), "by_lake": _tab(df, ["lake"]),
                     "by_seg_lake": _tab(df, ["seg", "lake"])}
    for seg in ("IS", "HO"):
        d = C1.filter(pl.col("seg") == seg)
        per_day = d.group_by("day").len()["len"].to_numpy() if d.height else np.array([0])
        out[f"days_{seg}"] = {"distinct_days": int(d["day"].n_unique()), "max_per_day": int(per_day.max()),
                              "days_ge_10": int((per_day >= 10).sum()), "onsets_on_days_ge_10": int(per_day[per_day >= 10].sum()),
                              "distinct_symbols": int(d["sym"].n_unique())}
    top = C1.group_by("day", "m_prev", "m_new").len().sort("len", descending=True).head(12)
    out["top_day_transitions"] = [f"{datetime.fromtimestamp(int(dd) * 86400, UTC).date()} {a}->{b}: {n}" for dd, a, b, n in top.iter_rows()]
    # rate at the onset and the print before it (conditioners known at t)
    a_on = np.abs(C1["r_on"].to_numpy())
    a_prev = np.abs(C1["r_prev"].to_numpy())
    q = (0.1, 0.25, 0.5, 0.75, 0.9)
    out["abs_rate_on_q"] = {str(k): float(v) for k, v in zip(q, np.quantile(a_on, q))}
    out["abs_rate_prev_q"] = {str(k): float(v) for k, v in zip(q, np.quantile(a_prev, q))}
    out["share_abs_prev_ge"] = {str(x): float((a_prev >= x).mean()) for x in (0.0005, 0.001, 0.002, 0.003, 0.005, 0.01, 0.02)}
    out["share_abs_prev_ge_by_transition"] = {
        f"{a}->{b}": {"n": int(g.height), "ge_0.002": float((g["r_prev"].abs() >= 0.002).mean()), "ge_0.005": float((g["r_prev"].abs() >= 0.005).mean()),
                      "median_abs_prev": float(g["r_prev"].abs().median())}
        for (a, b), g in C1.group_by(["m_prev", "m_new"])}
    out["sign_prev_pos_share"] = float((C1["r_prev"].to_numpy() > 0).mean())
    return out


def sensitivity_nstand() -> dict:
    res = {}
    for k in (1, 2, 3, 6):
        n = collections.Counter()
        for p in sorted(C.ALTF.glob("*.parquet")):
            ts = pl.read_parquet(p, columns=["ts"]).unique("ts").sort("ts")["ts"].to_numpy().astype(np.int64)
            for e in C.detect(ts, n_stand=k):
                if e["tau"] is not None:
                    n[str(C.segment(np.array([e["t_on"]]))[0])] += 1
        res[str(k)] = dict(n)
    return res


def snapshot_agreement(lk) -> dict:
    q = f"""SELECT symbol, known_ts, funding_interval_min FROM read_parquet('{lk._glob('instruments')}', hive_partitioning = true)
            WHERE CAST(venue AS VARCHAR) = 'bybit' AND category = 'linear' ORDER BY symbol, known_ts"""
    s = pl.from_arrow(lk.con.execute(q).to_arrow_table()).with_columns(pl.col("known_ts").dt.epoch("ms").alias("k"))
    s = s.with_columns(pl.col("funding_interval_min").shift(1).over("symbol").alias("prev"), pl.col("k").shift(1).over("symbol").alias("kprev"))
    ch = s.filter(pl.col("prev").is_not_null() & (pl.col("prev") != pl.col("funding_interval_min")) & (pl.col("k") <= C.DATA_END))
    n_ok = n_short_ok = n_short = n_nofile = 0
    rows = []
    for sym, k, iv, prev, kprev in ch.select("symbol", "k", "funding_interval_min", "prev", "kprev").iter_rows():
        p = C.ALTF / f"{sym}.parquet"
        if not p.exists():
            n_nofile += 1
            continue
        ts = pl.read_parquet(p, columns=["ts"]).unique("ts").sort("ts")["ts"].to_numpy().astype(np.int64)
        sp = C.spacings(ts)
        a = np.searchsorted(ts, kprev, side="right") - 1      # last print known at the earlier snapshot
        b = np.searchsorted(ts, k, side="right")              # first print after the later snapshot
        s_before = float(sp[a]) if a >= 1 else float("nan")
        s_after = float(sp[b + 1]) if b + 1 < len(ts) else float("nan")
        ok = (s_before == prev) and (s_after == iv)
        n_ok += int(ok)
        if iv < prev:
            n_short += 1
            ev = [e for e in C.detect(ts, n_stand=1) if kprev - 2 * C.DAY <= e["t_on"] <= k + C.DAY]
            n_short_ok += int(len(ev) > 0)
        rows.append({"sym": sym, "k": int(k), "prev": int(prev), "new": int(iv), "s_before": s_before, "s_after": s_after, "ok": bool(ok)})
    return {"n_changes_to_data_end": ch.height, "n_no_altwk_file": n_nofile, "n_spacing_agrees": n_ok, "n_shortening": n_short,
            "n_shortening_with_detected_onset_n1": n_short_ok, "disagreements": [r for r in rows if not r["ok"]][:15]}


def lake_spot_checks(lk, syms: list[str], n: int = 12, seed: int = C.SEED) -> dict:
    """altwk rate vs the lake for every overlap print, plus >= 10 PIT spot checks: Lake.read_asof at ts + 60 s must return
    exactly that print as the latest, with the altwk rate."""
    rng = np.random.default_rng(seed)
    bulk = {"n": 0, "n_rate_diff_gt_1e-9": 0, "n_altwk_only": 0}
    lags: list[int] = []
    checks = []
    pick = set(rng.choice(syms, size=min(n, len(syms)), replace=False).tolist())
    for s in syms:
        a = pl.read_parquet(C.ALTF / f"{s}.parquet").sort("ts").unique("ts", keep="last")
        f = lk.read_asof("funding", datetime(2026, 12, 18, 21, tzinfo=UTC), symbols=[s], start=datetime(2024, 12, 1, tzinfo=UTC),
                         filters={"venue": "bybit"})
        f = f.with_columns(pl.col("event_ts").dt.epoch("ms").alias("ts"), pl.col("known_ts").dt.epoch("ms").alias("kn"))
        j = a.join(f.select("ts", pl.col("rate").cast(pl.Float64).alias("lr"), "kn"), on="ts", how="left")
        jj = j.drop_nulls("lr")
        bulk["n"] += jj.height
        bulk["n_rate_diff_gt_1e-9"] += int(((jj["rate"] - jj["lr"]).abs() > 1e-9).sum())
        bulk["n_altwk_only"] += j.height - jj.height
        lags += (jj["kn"] - jj["ts"]).to_list()
        if s in pick and jj.height:
            t = int(jj["ts"][int(rng.integers(0, jj.height))])
            at = datetime.fromtimestamp((t + 60_000) / 1000, UTC)
            g = lk.read_asof("funding", at, symbols=[s], start=at - timedelta(days=2), filters={"venue": "bybit"}).sort("event_ts")
            last_ts = int(g["event_ts"].dt.epoch("ms")[-1]) if g.height else None
            lv = float(g["rate"][-1]) if g.height else None
            av = float(a.filter(pl.col("ts") == t)["rate"][0])
            checks.append({"sym": s, "ts": t, "altwk": av, "lake_asof": lv, "latest_is_ts": last_ts == t,
                           "equal": lv is not None and abs(lv - av) < 1e-12})
    L = np.array(lags, float)
    return {"bulk": bulk, "known_lag_ms_q": {str(q): float(np.quantile(L, q)) for q in (0.01, 0.5, 0.99)} if len(L) else None,
            "spot": checks, "n_spot_equal": sum(bool(c["equal"] and c["latest_is_ts"]) for c in checks)}


def run() -> dict:
    lk = _lake()
    ls = lake_symbols(lk)
    E = events(set(ls))
    E.write_parquet(C.out("d0_onsets.parquet"))      # times and the rates at/just before the onset only; no outcomes
    res = {"as_of": datetime.now(UTC).isoformat(timespec="seconds"), "n_files": len(list(C.ALTF.glob("*.parquet"))),
           "n_lake_funding_symbols": len(ls), "counts": counts(E), "sensitivity_n_stand_confirmed": sensitivity_nstand(),
           "snapshot_agreement": snapshot_agreement(lk),
           "lake_checks": lake_spot_checks(lk, [s for s in ls if (C.ALTF / f"{s}.parquet").exists()])}
    C.save("d0.json", res)
    return res



# ------------------------------------------------------------------------------------- D-FIX-0 (a)-(d), after registration
def repro(seed: int = C.SEED) -> dict:
    """REPRODUCE BEFORE REUSE (block FIX header, 8f5ec88): (a) house sigma vs risk.sigma robust_bc, (b) TRENDX half-spread
    by hand, (c) carryx tbill vs FRED TB3MS, (d) by1h closes vs lake 1h and by1h OI vs lake 4h OI (read_asof)."""
    import math

    from ai_trader.research.carryx.basis import tbill
    from ai_trader.research.tailx import repro as TR
    from ai_trader.research.trendx.common import exit_cost, half_spread

    rng = np.random.default_rng(seed)
    lk = _lake()
    out: dict = {}
    pts = TR.sigma_points(rng, "1h", 4, lk)
    out["a_sigma"] = {"points": pts, "max_rel_diff": max(p["rel_diff"] for p in pts)}
    hand = {T: 0.5 * math.exp(6.21 - 0.309 * math.log(T)) * 1e-4 for T in (1e6, 1e8)}
    out["b_cost"] = {str(T): {"half_spread": float(half_spread(np.array([T]))[0]), "hand": h,
                              "exit_cost": float(exit_cost(np.array([T]))[0]), "hand_exit": 0.00055 + max(0.0002, h)} for T, h in hand.items()}
    tb = tbill()
    f = lk.read_asof("alt_series", datetime(2026, 12, 26, tzinfo=UTC), filters={"source": "fred", "series_id": "TB3MS"})
    m = {(r[0].year, r[0].month): float(r[1]) / 100 for r in f.select(pl.col("event_ts").dt.date(), pl.col("value").cast(pl.Float64)).iter_rows()}
    chk = []
    for d in (datetime(2025, 3, 15, tzinfo=UTC), datetime(2025, 11, 2, tzinfo=UTC), datetime(2026, 8, 20, tzinfo=UTC)):
        di = int(d.timestamp() // 86400)
        pm = (d.year - (d.month == 1), 12 if d.month == 1 else d.month - 1)
        chk.append({"date": str(d.date()), "tbill": tb[di], "fred_prev_month": m.get(pm), "equal": abs(tb[di] - m.get(pm, -1)) < 1e-12})
    out["c_tbill"] = chk
    # (d) by1h vs lake: closes (1h bars) and OI (4h), lake perps with by1h files
    from ai_trader.research.fcap.common import LAKE23        # the lake perps with bars / OI history before 2026-11

    syms = [s for s in LAKE23 if (C.BY1H / f"{s}.parquet").exists()]
    cl, oi = [], []
    for s in rng.choice(syms, 12, replace=False):
        h = pl.read_parquet(C.BY1H / f"{s}.parquet", columns=["ts", "close", "oi"])
        r = h.row(int(rng.integers(0, h.height)), named=True)
        st = datetime.fromtimestamp(r["ts"] / 1000, UTC)
        x = lk.read_asof("bars", st + timedelta(hours=1, minutes=1), symbols=[str(s)], start=st, end=st + timedelta(seconds=1),
                         filters={"venue": "bybit", "price_type": "last", "freq": "1h"})
        cl.append({"sym": str(s), "ts": int(r["ts"]), "by1h": r["close"], "lake": float(x["close"][0]) if x.height else None,
                   "equal": bool(x.height and abs(float(x["close"][0]) - r["close"]) <= 1e-9 * max(1.0, abs(r["close"])))})
        ho = h.drop_nulls("oi")
        if ho.height:
            r2 = ho.row(int(rng.integers(0, ho.height)), named=True)
            st2 = datetime.fromtimestamp(r2["ts"] / 1000, UTC)
            y = lk.read_asof("open_interest", st2 + timedelta(hours=4, minutes=1), symbols=[str(s)], start=st2, end=st2 + timedelta(seconds=1),
                             filters={"venue": "bybit", "interval": "4h"})
            oi.append({"sym": str(s), "ts": int(r2["ts"]), "by1h": r2["oi"], "lake": float(y["open_interest"][0]) if y.height else None,
                       "equal": bool(y.height and abs(float(y["open_interest"][0]) - r2["oi"]) <= 1e-6 * max(1.0, abs(r2["oi"])))})
    out["d_close"] = {"n": len(cl), "n_equal": sum(c["equal"] for c in cl), "n_lake_missing": sum(c["lake"] is None for c in cl), "points": cl}
    out["d_oi"] = {"n": len(oi), "n_equal": sum(c["equal"] for c in oi), "n_lake_missing": sum(c["lake"] is None for c in oi), "points": oi}
    C.save("d0_repro.json", out)
    return out


if __name__ == "__main__":
    import json
    import sys

    print(json.dumps(C.jsonable(repro() if "repro" in sys.argv[1:] else run()), indent=1, default=str))
