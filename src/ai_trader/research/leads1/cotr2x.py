"""H-LEADS1-TS1: COTR-2 (trend stretch -> left skew of position-signed next-20-day returns) on new assets, the 21 alt perps
of the WS16 universe L held by WS16 spec A (block LEADS1, registered 390f270).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/ops/governor.py run --mb 900 --slots light --threads 1 \
        --name leads1_ts1 -- .venv/Scripts/python.exe -W ignore -m ai_trader.research.leads1.cotr2x

State t = Monday 00:00 UTC (stamp Monday 00:05). sgn = spec A side after the 4h bar closing at Monday 00:00 (signal layer
of the WS16 trade layer: enter |s| >= 0.30, exit at s x side <= 0, re-enter on the same close; no stop). age = whole days
since the current side's entry close. stretch = sgn x (C_t - mean C over 200 daily closes) / sd(100 daily close changes).
y = bias-corrected skewness of sgn x the next 20 daily simple returns (>= 15). Test as cotrisk.v11.cotr2 (DK lag 4 within
coin; HO per-Monday slope of y minus the coin's IS mean).
"""

from __future__ import annotations

import json
import random
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import polars as pl
from scipy import stats

from ai_trader.research.leads1 import common as L

THETA = 0.30
MON0, MON1 = pd.Timestamp("2021-01-04", tz="UTC"), pd.Timestamp("2026-12-07", tz="UTC")
DATA_END = pd.Timestamp("2026-12-28", tz="UTC")
STAMP = pd.Timedelta(minutes=5)
DAY_MS = 86_400_000
H4_MS = 4 * 3_600_000


def universe(include_majors: bool = False) -> list[str]:
    from ai_trader.agent.trend_sleeves import UNIVERSE_L

    return [s for s in UNIVERSE_L if include_majors or s not in ("BTCUSDT", "ETHUSDT")]


def positions(s: np.ndarray, theta: float = THETA) -> tuple[np.ndarray, np.ndarray]:
    """Signal-layer side and the index of the current side's entry bar (-1 when flat). NaN signal counts as 0."""
    n = len(s)
    side = np.zeros(n, dtype=int)
    entry = np.full(n, -1, dtype=int)
    cur, ent = 0, -1
    for i in range(n):
        v = float(s[i]) if np.isfinite(s[i]) else 0.0
        if cur != 0 and v * cur <= 0:
            cur, ent = 0, -1
        if cur == 0 and abs(v) >= theta:
            cur, ent = (1 if v > 0 else -1), i
        side[i], entry[i] = cur, ent
    return side, entry


def stretch_at(close: np.ndarray, b: int) -> float:
    """(C_b - mean of C[b-199 .. b]) / sd(diff C over the 100 changes ending b), sd with ddof 1 (pandas rolling)."""
    if b < 199 or b < 100:
        return float("nan")
    w = close[b - 199: b + 1]
    dc = np.diff(close[b - 100: b + 1])
    if not (np.isfinite(w).all() and np.isfinite(dc).all()):
        return float("nan")
    sd = float(np.std(dc, ddof=1))
    return float((close[b] - w.mean()) / sd) if sd > 0 else float("nan")


def signed_skew(close: np.ndarray, b: int, sgn: int, h: int = 20, min_n: int = 15, log: bool = False) -> float:
    if b + h >= len(close):
        return float("nan")
    c = close[b: b + h + 1]
    r = np.log(c[1:] / c[:-1]) if log else c[1:] / c[:-1] - 1.0
    r = sgn * r[np.isfinite(r)]
    return float(stats.skew(r, bias=False)) if len(r) >= min_n else float("nan")


def _bars(lk, syms: list[str], freq: str) -> pl.DataFrame:
    b = lk.read_asof("bars", L.AS_OF, symbols=syms, filters={"venue": "bybit", "price_type": "last", "freq": freq})
    return b.filter((pl.col("open") > 0) & (pl.col("low") > 0) & (pl.col("high") >= pl.max_horizontal("open", "close"))
                    & (pl.col("low") <= pl.min_horizontal("open", "close")))


def spec_a_signals(syms: list[str], lk) -> dict[str, dict]:
    """Full-history spec A signal per symbol (market_frame at AS_OF, burn-in as in market_frame; signals are causal)."""
    from ai_trader.agent.trend_sleeves import _Prefetched, compute_signals, lookback_bars
    from ai_trader.research.frame import market_frame

    pf = _Prefetched(_bars(lk, syms, "4h"))
    out = {}
    for s in syms:
        f4 = market_frame(s, "4h", L.AS_OF, funding=False, oi=False, lake=pf)
        if f4.height == 0:
            continue
        sig = compute_signals(f4)["zoo_ew"]
        cm = f4["close_ts"].dt.epoch("ms").to_numpy().astype(np.int64)
        km = f4["known_ts"].dt.epoch("ms").to_numpy().astype(np.int64)
        side, entry = positions(sig)
        out[s] = {"close_ms": cm, "known_ms": km, "s": sig, "side": side, "entry": entry, "warm_from": int(lookback_bars())}
    return out


def daily_closes(syms: list[str], lk) -> dict[str, dict]:
    d = _bars(lk, syms, "1d").sort(["symbol", "event_ts"])
    out = {}
    for (s,), g in d.group_by("symbol"):
        ev = g["event_ts"].dt.epoch("ms").to_numpy().astype(np.int64)
        # complete daily grid (missing days -> NaN close) so index arithmetic equals calendar days
        e0 = int(ev.min())
        n = int((ev.max() - e0) // DAY_MS) + 1
        close = np.full(n, np.nan)
        known = np.full(n, np.nan)
        close[(ev - e0) // DAY_MS] = g["close"].to_numpy().astype(float)
        known[(ev - e0) // DAY_MS] = g["known_ts"].dt.epoch("ms").to_numpy().astype(float)
        out[s] = {"e0": e0, "close": close, "known": known}
    return out


def state_panel(sig: dict, day: dict, mondays: pd.DatetimeIndex) -> pd.DataFrame:
    rows = []
    for s in sig:
        if s not in day:
            continue
        a, dd = sig[s], day[s]
        for M in mondays:
            mm = int(M.value // 1_000_000)
            stamp = mm + int(STAMP.value // 1_000_000)
            k = int(np.searchsorted(a["close_ms"], mm, side="right")) - 1
            if k < a["warm_from"] or a["close_ms"][k] != mm or a["known_ms"][k] > stamp:
                continue
            sgn = int(a["side"][k])
            if sgn == 0:
                continue
            age = int((mm - a["close_ms"][a["entry"][k]]) // DAY_MS)
            b = int((mm - DAY_MS - dd["e0"]) // DAY_MS)          # the daily bar whose close is Monday 00:00
            if b < 0 or b >= len(dd["close"]) or not np.isfinite(dd["close"][b]) or dd["known"][b] > stamp:
                continue
            st = stretch_at(dd["close"], b)
            sk = signed_skew(dd["close"], b, sgn)
            end = M + pd.Timedelta(days=20)
            rows.append({"mon": M, "mkt": s, "sgn": sgn, "age": age, "stretch": sgn * st if np.isfinite(st) else np.nan,
                         "skew": sk, "skew_log": signed_skew(dd["close"], b, sgn, log=True),
                         "skew28": signed_skew(dd["close"], b, sgn, h=28, min_n=21), "end": end, "s": float(a["s"][k])})
    P = pd.DataFrame(rows)
    if P.empty:
        return P
    P["lage"] = np.log1p(P["age"])
    P["seg"] = np.where(P["mon"] >= L.CUT, np.where(P["end"] <= DATA_END, "HO", ""), np.where(P["end"] <= L.CUT, "IS", ""))
    return P


def test(P: pd.DataFrame, y: str = "skew") -> dict:
    from ai_trader.research.cotrisk import v11

    Q = P.copy()
    Q["skew"] = Q[y]
    r = v11.cotr2(Q)
    IS, HO = r["IS"], r["HO"]["stretch"]
    v_is = L.seg_verdict(IS["beta"]["stretch"], IS["p_lt0"]["stretch"], IS["p_gt0"]["stretch"], sign=-1)
    v_ho = L.seg_verdict(HO["mean_slope"], HO["p_lt0"], HO["p_gt0"], sign=-1)
    return {"IS": {"beta_stretch": IS["beta"]["stretch"], "t_dk_stretch": IS["t_dk"]["stretch"], "t_2c_stretch": IS["t_2c"]["stretch"],
                   "p_lt0_stretch": IS["p_lt0"]["stretch"], "p_gt0_stretch": IS["p_gt0"]["stretch"],
                   "beta_lage": IS["beta"]["lage"], "t_dk_lage": IS["t_dk"]["lage"], "p_lt0_lage": IS["p_lt0"]["lage"],
                   "n": IS["n"], "T": IS["T"], "coins": IS["markets"]},
            "HO": {"stretch": HO, "lage": r["HO"]["lage"]},
            "verdict": {"llm_in_sample": v_is, "clean_holdout": v_ho, "overall": L.combine(v_is, v_ho)}}


def pit_check(sig: dict, P: pd.DataFrame, lk, n: int = 12, seed: int = 20261229) -> dict:
    """D-LEADS1-0 (v)/(vi): spec A at random states equals trend_sleeves.symbol_signals at the stamp; daily and 4h closes
    equal Lake.read_asof at the stamp."""
    from ai_trader.agent.trend_sleeves import symbol_signals

    rng = random.Random(seed)
    idx = rng.sample(range(len(P)), min(n, len(P)))
    sig_rows, bar_rows = [], []
    for i in idx:
        r = P.iloc[i]
        stamp = (r["mon"] + STAMP).to_pydatetime()
        ss = symbol_signals(r["mkt"], stamp)
        live = float(ss.s["zoo_ew"][-1]) if len(ss) else float("nan")
        lc = ss.last_close()
        sig_rows.append({"sym": r["mkt"], "mon": str(r["mon"]), "panel_s": float(r["s"]), "pit_s": live,
                         "abs_diff": abs(float(r["s"]) - live), "last_close": str(lc)})
        for fq, back in (("1d", timedelta(days=1)), ("4h", timedelta(hours=4))):
            ev = (r["mon"].to_pydatetime() - back)
            x = lk.read_asof("bars", stamp, symbols=[r["mkt"]], start=ev, end=ev + timedelta(seconds=1),
                             filters={"venue": "bybit", "price_type": "last", "freq": fq})
            y = lk.read_asof("bars", L.AS_OF, symbols=[r["mkt"]], start=ev, end=ev + timedelta(seconds=1),
                             filters={"venue": "bybit", "price_type": "last", "freq": fq})
            ok = x.height == 1 and y.height == 1
            bar_rows.append({"sym": r["mkt"], "freq": fq, "event_ts": str(ev), "close_at_stamp": float(x["close"][0]) if ok else None,
                             "close_at_as_of": float(y["close"][0]) if ok else None,
                             "known_le_stamp": bool(ok and x["known_ts"][0] <= stamp.replace(tzinfo=timezone.utc)),
                             "equal": bool(ok and float(x["close"][0]) == float(y["close"][0]))})
    sig_pass = all(r["abs_diff"] <= 1e-9 for r in sig_rows)
    bar_pass = all(r["equal"] and r["known_le_stamp"] for r in bar_rows)
    return {"spec_a": sig_rows, "bars": bar_rows, "spec_a_pass": bool(sig_pass), "bars_pass": bool(bar_pass)}


def run() -> dict:
    from ai_trader.storage.lake import Lake

    lk = Lake()
    t0 = datetime.now(timezone.utc)
    syms = universe()
    mondays = pd.date_range(MON0, MON1, freq="W-MON")
    sig = spec_a_signals(syms, lk)
    day = daily_closes(syms, lk)
    P = state_panel(sig, day, mondays)
    res = {"ts": t0.isoformat(timespec="seconds"), "universe": syms, "coins_with_states": int(P["mkt"].nunique())}
    res["pit"] = pit_check(sig, P, lk)
    print("pit", res["pit"]["spec_a_pass"], res["pit"]["bars_pass"], flush=True)
    if not (res["pit"]["spec_a_pass"] and res["pit"]["bars_pass"]):
        res["stopped"] = "D-LEADS1-0 (v)/(vi) failed: TS1 not tested"
        L.write_json("ts1.json", res)
        return res
    P.to_parquet(L.guard(L.OUT / "ts1_states.parquet"))
    d = P[(P.seg != "") & np.isfinite(P["skew"]) & np.isfinite(P["stretch"])]
    res["sample"] = {"states": int(len(P)), "IS": int((d.seg == "IS").sum()), "HO": int((d.seg == "HO").sum()),
                     "HO_mondays": int(d.loc[d.seg == "HO", "mon"].nunique()), "long_share_IS": float((d.loc[d.seg == "IS", "sgn"] > 0).mean()),
                     "first_mon": str(d["mon"].min()), "last_mon": str(d["mon"].max()),
                     "stretch_IS_mean": float(d.loc[d.seg == "IS", "stretch"].mean()), "stretch_IS_sd": float(d.loc[d.seg == "IS", "stretch"].std()),
                     "skew_IS_mean": float(d.loc[d.seg == "IS", "skew"].mean())}
    res["H-LEADS1-TS1"] = test(P)
    print("TS1", json.dumps(L.jsonable(res["H-LEADS1-TS1"]))[:900], flush=True)
    # information (no verdict)
    res["info"] = {"log_returns": test(P, "skew_log"), "window_28d": test(P.assign(skew28=P["skew28"]), "skew28")}
    # BTC / ETH re-read (not new data: their CME futures are V11 markets)
    maj = ["BTCUSDT", "ETHUSDT"]
    Pm = state_panel(spec_a_signals(maj, lk), daily_closes(maj, lk), mondays)
    if len(Pm) and Pm["mkt"].nunique() >= 2:
        dm = Pm[(Pm.seg == "IS") & np.isfinite(Pm["skew"]) & np.isfinite(Pm["stretch"])].copy()
        dm["cell"] = dm["mkt"]
        from ai_trader.research.cotrisk import common as CC
        rr = CC.ols_within(dm, "skew", ["lage", "stretch"], "cell", "mon", unit="mkt")
        res["info"]["btc_eth_reread_IS"] = {"beta_stretch": rr["beta"]["stretch"], "t_dk_stretch": rr["t_dk"]["stretch"], "n": rr["n"]}
    per = []
    for s, g in d[d.seg == "IS"].groupby("mkt"):
        if len(g) >= 30:
            X = np.column_stack([np.ones(len(g)), g["lage"], g["stretch"]])
            b = np.linalg.lstsq(X, g["skew"].to_numpy(float), rcond=None)[0]
            per.append({"coin": s, "n": int(len(g)), "beta_stretch": float(b[2])})
    res["info"]["per_coin_IS_ols"] = per
    res["info"]["per_coin_negative_share"] = float(np.mean([p["beta_stretch"] < 0 for p in per])) if per else None
    res["elapsed_s"] = (datetime.now(timezone.utc) - t0).total_seconds()
    L.write_json("ts1.json", res)
    return res


if __name__ == "__main__":
    out = run()
    print(json.dumps(L.jsonable({k: out.get(k) for k in ("sample", "H-LEADS1-TS1", "stopped", "elapsed_s")}), indent=1, default=str))
