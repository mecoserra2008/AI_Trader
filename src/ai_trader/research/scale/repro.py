"""D-SCALE-0: reproduce before reuse and point-in-time checks (block SCALE header, items a-e).

    .venv/Scripts/python.exe scripts/ops/governor.py run --mb 1200 --slots light --threads 1 --name scale_repro -- \
        .venv/Scripts/python.exe -W ignore -m ai_trader.research.scale.repro [v1c|liqpit|as1|pit|mapping|all]

Writes data/research/scale/d0_<item>.json.
"""

from __future__ import annotations

import sys
from datetime import UTC, datetime, timedelta

import numpy as np
import pandas as pd
import polars as pl

from ai_trader.research.scale import common as C

SQZH_HO_END = pd.Timestamp("2026-12-18")


# ====================================================================== (a) Book v1c
def v1c() -> dict:
    import json

    from ai_trader.research.execv1c import book as EB

    bd = EB.Builder()
    S = EB.coin_streams("r")["OFFICIAL"]
    stream_diff = {s: float((bd.W[EB.sid(s)].fillna(0) - S[s].reindex(bd.W.index).fillna(0)).abs().max()) for s in C.COINS6}
    off = bd.v1c(S)
    pub = pd.read_parquet(bd.BT.OUT / "book_daily_v1c.parquet")["v1c"]
    common = pub.index.intersection(off.index)
    pubstats = json.loads((bd.BT.OUT / "v1c_backtest.json").read_text(encoding="utf-8"))["variants"]["v1c"]
    sh_is = bd.BT.stats(off.loc[bd.BT.IS0:bd.BT.CUT - pd.Timedelta(days=1)])["sharpe"]
    sh_ho = bd.BT.stats(off.loc[bd.BT.CUT:bd.BT.END])["sharpe"]
    sh_sq = bd.BT.stats(off.loc[bd.BT.CUT:SQZH_HO_END])["sharpe"]
    out = {"stream_max_abs_diff": stream_diff, "book_vs_parquet_max_abs_diff": float((off.loc[common] - pub.loc[common]).abs().max()),
           "sharpe_IS": sh_is, "sharpe_HO": sh_ho, "sharpe_HO_sqzh_window": sh_sq,
           "published": {"IS": pubstats["IS"]["sharpe"], "HO": pubstats["HO"]["sharpe"], "sqzh_HO": 1.428}}
    out["pass"] = bool(max(stream_diff.values()) < 1e-10 and out["book_vs_parquet_max_abs_diff"] < 1e-10
                       and round(sh_is, 3) == 1.396 and round(sh_ho, 3) == 1.427 and round(sh_sq, 3) == 1.428)
    C.save("d0_v1c.json", out)
    return out


# ====================================================================== (b) LIQPIT cache
def liqpit() -> dict:
    h = pl.read_parquet(C.ROOT / "data" / "research" / "liqpit" / "hourly.parquet")
    split = C.SPLIT
    a = h.filter(pl.col("hour") < split)
    b = h.filter(pl.col("hour") >= split)
    counts = {"A_symbols": a["symbol"].n_unique(), "A_symbol_hours": a.height, "A_valid_s": int(a["valid_s"].sum()),
              "B_symbols": b["symbol"].n_unique(), "B_symbol_hours": b.height, "B_valid_s": int(b["valid_s"].sum())}
    published = {"A_symbols": 104, "A_symbol_hours": 33359, "A_valid_s": 27228, "B_symbols": 239, "B_symbol_hours": 134003, "B_valid_s": 129517}
    # values: >= 10 symbol-hours, LIQPIT minute-cache hourly turnover and spread vs lake flow_1m through this block's reader
    rng = np.random.default_rng(C.SEED)
    hp = pl.read_parquet(C.OUT / "hour_panel.parquet")
    cand = h.filter(pl.col("valid_s") & (pl.col("hour") < C.END)).join(hp.select("symbol", "hour", "n_rows"), on=["symbol", "hour"], how="inner")
    cand = cand.filter(pl.col("n_rows") == 60)
    pick = cand[rng.choice(cand.height, size=12, replace=False).tolist()]
    rows = []
    for r in pick.iter_rows(named=True):
        day = r["hour"].date()
        df = C.read_flow1m_day(day, [r["symbol"]])
        df = df.filter((pl.col("event_ts") >= r["hour"]) & (pl.col("event_ts") < r["hour"] + timedelta(hours=1)))
        turn = float((df["buy_notional"].cast(pl.Float64) + df["sell_notional"].cast(pl.Float64)).sum())
        cov = df["book_cov"].cast(pl.Float64)
        sp = df["spread_bps"].cast(pl.Float64)
        ok = sp.is_not_null() & (cov > 0)
        s1m = float((sp.filter(ok) * cov.filter(ok)).sum() / cov.filter(ok).sum())
        rows.append({"symbol": r["symbol"], "hour": str(r["hour"]), "turn_liqpit": r["turn"], "turn_flow1m": turn,
                     "turn_rel_diff": abs(turn / r["turn"] - 1) if r["turn"] else None,
                     "S_liqpit": r["S"], "S_flow1m": s1m, "S_rel_diff": abs(s1m / r["S"] - 1) if r["S"] else None})
    out = {"counts": counts, "published": published, "counts_pass": counts == published, "values": rows,
           "max_turn_rel_diff": max(x["turn_rel_diff"] for x in rows), "max_S_rel_diff": max(x["S_rel_diff"] for x in rows),
           "note": "LIQPIT's cache drops 3 s candles finalised > 60 s late (MAX_LAG_S) and weights the spread per 3 s candle; "
                   "flow_1m keeps every candle and weights per minute, so small differences are definitional."}
    out["values_pass"] = bool(out["max_turn_rel_diff"] < 1e-6)
    C.save("d0_liqpit.json", out)
    return out


# ====================================================================== (c) H-AS1
def as1() -> dict:
    from ai_trader.research.untested2 import flow3s as F

    captured = {}

    def _save(name, obj):            # redirect UNTESTED-2's writer: never overwrite its outputs
        captured[name] = obj

    F.save_json = _save
    res = F.as1()
    A, B = res["A"], res["B"]
    out = {"A_h30": A["h30"], "A_h60": A["h60"], "B_h30": B["h30"], "B_h60": B["h60"], "n_events_all": res["all"]["n_events"],
           "profile_bp": res["profile_bp"], "verdict": res["verdict"],
           "published": {"A_h30_mean": 0.44, "A_h30_t": 13.3, "B_h30_mean": 0.44, "B_h30_t": 10.1, "n_events": 1.10e6}}
    out["pass"] = bool(round(A["h30"]["mean"], 2) == 0.44 and round(A["h30"]["t"], 1) == 13.3 and round(B["h30"]["mean"], 2) == 0.44
                       and round(B["h30"]["t"], 1) == 10.1 and round(res["all"]["n_events"] / 1e6, 2) == 1.10)
    C.save("d0_as1.json", out)
    return out


# ====================================================================== (d) PIT spot checks
def pit() -> dict:
    from ai_trader.storage.lake import Lake

    lk = Lake()
    rng = np.random.default_rng(C.SEED + 1)
    hp = pl.read_parquet(C.OUT / "hour_panel.parquet").filter(pl.col("n_rows") > 0)
    pick = hp[rng.choice(hp.height, size=12, replace=False).tolist()]
    f1 = []
    cols = [c for c in C.FLOW1M_COLS if c != "known_ts"]
    for r in pick.iter_rows(named=True):
        day = r["hour"].date()
        dd = C.read_flow1m_day(day, [r["symbol"]]).filter(pl.col("event_ts") >= r["hour"]).sort("event_ts")
        m = dd.row(0, named=True)
        w = lk.read_asof("flow_1m", C.AS_OF, symbols=[r["symbol"]], start=m["event_ts"], end=m["event_ts"] + timedelta(minutes=1),
                         filters={"venue": "bybit", "category": "linear"}, columns=cols)
        wr = w.row(0, named=True)
        eq = all((m[c] == wr[c]) or (m[c] is None and wr[c] is None) or
                 (isinstance(m[c], float) and isinstance(wr[c], float) and np.isnan(m[c]) and np.isnan(wr[c])) for c in cols)
        f1.append({"symbol": r["symbol"], "ts": str(m["event_ts"]), "equal": bool(eq)})
    # bars 1d / 1h: read_asof rows vs the raw files (latest known_ts per key), 10 keys each
    import duckdb

    bres = []
    for freq in ("1d", "1h"):
        b = C.bars(list(C.COINS6), freq)
        idx = rng.choice(b.height, size=10, replace=False).tolist()
        for i in idx:
            r = b.row(i, named=True)
            q = f"""SELECT close, turnover, known_ts FROM read_parquet('{(lk.root / 'bars').as_posix()}/venue=bybit/price_type=last/freq={freq}/*/*.parquet', hive_partitioning=true)
                    WHERE symbol = ? AND event_ts = ? AND known_ts <= ? ORDER BY known_ts DESC LIMIT 1"""
            raw = duckdb.connect().execute(q, [r["symbol"], r["event_ts"], C.AS_OF]).fetchone()
            bres.append({"freq": freq, "symbol": r["symbol"], "ts": str(r["event_ts"]), "equal": bool(raw is not None and raw[0] == r["close"] and raw[1] == r["turnover"])})
    inst = C.instruments()
    ires = []
    for s in rng.choice(inst["symbol"].to_list(), size=10, replace=False).tolist():
        q = f"""SELECT tick_size, launch_ts FROM read_parquet('{(lk.root / 'instruments').as_posix()}/**/*.parquet', hive_partitioning=true)
                WHERE symbol = ? AND CAST(category AS VARCHAR) = 'linear' AND known_ts <= ? ORDER BY event_ts DESC, known_ts DESC LIMIT 1"""
        raw = duckdb.connect().execute(q, [s, C.AS_OF]).fetchone()
        r = inst.filter(pl.col("symbol") == s).row(0, named=True)
        ires.append({"symbol": s, "equal": bool(raw is not None and raw[0] == r["tick_size"])})
    plog = C.load("panel_log.json")
    kmax = max(datetime.fromisoformat(x["kmax"]) for x in plog["days"] if x.get("kmax"))
    out = {"flow_1m": f1, "bars": bres, "instruments": ires, "panel_max_known_ts": str(kmax), "as_of": str(C.AS_OF)}
    out["pass"] = bool(all(x["equal"] for x in f1 + bres + ires) and kmax <= C.AS_OF)
    C.save("d0_pit.json", out)
    return out


# ====================================================================== (e) mapping flow_1m -> bars
def bar_daily(symbols: list[str], start: datetime | None = None) -> pd.DataFrame:
    """Per coin and UTC day from Bybit bars: turnover (1d bar), RV_day from 1h close-to-close log returns within the day
    (sqrt(24 / n sum r^2), n >= 20), daily close."""
    d1 = C.bars(symbols, "1d", start=start).to_pandas()
    h1 = C.bars(symbols, "1h", start=start).to_pandas()
    d1["day"] = pd.to_datetime(d1["event_ts"]).dt.tz_convert("UTC").dt.tz_localize(None).dt.normalize()
    h1["ts"] = pd.to_datetime(h1["event_ts"]).dt.tz_convert("UTC").dt.tz_localize(None)
    h1 = h1.sort_values(["symbol", "ts"])
    h1["lr"] = np.log(h1["close"]).groupby(h1["symbol"]).diff()
    h1.loc[h1.groupby("symbol")["ts"].diff() != pd.Timedelta(hours=1), "lr"] = np.nan
    h1["day"] = h1["ts"].dt.normalize()
    g = h1.dropna(subset=["lr"]).groupby(["symbol", "day"])["lr"].agg(n="count", s2=lambda x: float((x ** 2).sum())).reset_index()
    g["RV_day"] = np.where(g["n"] >= 20, np.sqrt(24 / g["n"].clip(lower=1) * g["s2"]), np.nan)
    out = d1[["symbol", "day", "close", "turnover"]].merge(g[["symbol", "day", "RV_day"]], on=["symbol", "day"], how="left")
    return out.sort_values(["symbol", "day"]).reset_index(drop=True)


def mapping() -> dict:
    dp = pl.read_parquet(C.OUT / "day_panel.parquet").filter(pl.col("symbol").is_in(list(C.COINS6)) & (pl.col("n_rows") == 1440)).to_pandas()
    dp["day"] = pd.to_datetime(dp["day"])
    bd = bar_daily(list(C.COINS6), start=datetime(2026, 11, 1, tzinfo=UTC))
    m = dp.merge(bd, on=["symbol", "day"], how="inner")
    m["lt"] = np.log(m["T_d"] / m["turnover"])
    m["lrv"] = np.log(m["RV_d"] / m["RV_day"])
    per = {}
    for s, g in m.groupby("symbol"):
        per[s] = {"days": int(len(g)), "turn_log_ratio_median": float(g["lt"].median()), "turn_log_ratio_max_abs": float(g["lt"].abs().max()),
                  "rv_log_ratio_median": float(g["lrv"].median()), "rv_log_ratio_sd": float(g["lrv"].std())}
    out = {"per_coin": per, "turn_log_ratio_median": float(m["lt"].median()), "rv_log_ratio_median": float(m["lrv"].median()),
           "rv_log_ratio_sd": float(m["lrv"].std()), "n_days": int(len(m))}
    C.save("d0_mapping.json", out)
    return out


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    fns = {"v1c": v1c, "liqpit": liqpit, "pit": pit, "mapping": mapping, "as1": as1}
    for k, fn in fns.items():
        if what in (k, "all"):
            r = fn()
            print(k, {kk: vv for kk, vv in r.items() if kk not in ("values", "flow_1m", "bars", "instruments", "per_coin")}, flush=True)
