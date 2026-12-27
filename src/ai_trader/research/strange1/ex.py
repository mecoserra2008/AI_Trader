"""STRANGE1 EX / RB: Deribit monthly expiry (C13 max-pain drift, C14 vol release), CME BTC final settlement (C15 drift
conditional on the leveraged-funds short, C16 BRR-window vol), spot-ETF-era month-end rebalance (C17), monetisations M4-M6.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/ops/governor.py run --mb 900 --slots light --threads 1 --name strange1_ex -- \
        .venv/Scripts/python.exe -W ignore -m ai_trader.research.strange1.ex
      -> data/research/strange1/ex/{d1,d2,c,rb}_<COIN>.parquet
"""

from __future__ import annotations

import math
from datetime import UTC, date, datetime, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import polars as pl

from ai_trader.research.optw2 import surface as SF
from ai_trader.research.optw3.expiry import max_pain
from ai_trader.research.strange1.common import BFUND, DAY, H, M, OUT, TAKER_RT, Grid, binance_grid, cme_last_trading_day, last_friday, to_ms

EX = OUT / "ex"
LON, NY = ZoneInfo("Europe/London"), ZoneInfo("America/New_York")
OPT_FIRST = {"BTC": (2020, 1), "ETH": (2024, 11)}
LAST_DAY = date(2026, 12, 18)          # last full Binance kline day used for Friday events


def months(y0: int, m0: int, y1: int, m1: int):
    y, m = y0, m0
    while (y, m) <= (y1, m1):
        yield y, m
        m += 1
        if m == 13:
            y, m = y + 1, 1


def monthly_expiries(first: date) -> list[date]:
    out = []
    for y, m in months(first.year, first.month, 2026, 12):
        d = last_friday(y, m)
        if first <= d <= LAST_DAY:
            out.append(d)
    return out


def exp_ms(d: date) -> int:
    return to_ms(datetime(d.year, d.month, d.day, 8, 0, tzinfo=UTC))


# ====================================================================== C13 / M5 / C14-info: Deribit monthly expiry
def option_volumes(coin: str, exps: list[date]) -> dict[date, dict]:
    """Per monthly expiry: cumulative call / put volume by strike before T - 72h and before T - 10d, and all-option volume in
    the 30 days before T - 72h."""
    eset = set(exps)
    agg72, agg10, tot30 = [], [], {e: 0.0 for e in exps}
    y0, m0 = OPT_FIRST[coin]
    for y, m in months(y0, m0, 2026, 12):
        raw = SF.month_rows(coin, y, m)
        if not raw.height:
            continue
        hr = raw["hour"].dt.epoch("ms").to_numpy()
        vol = raw["volume"].to_numpy()
        for e in exps:
            t72 = exp_ms(e) - 72 * H
            mk = (hr < t72) & (hr >= t72 - 30 * DAY)
            if mk.any():
                tot30[e] += float(vol[mk].sum())
        r = raw.filter(pl.col("expiry").is_in(list(eset)))
        if not r.height:
            continue
        r = r.with_columns(pl.col("hour").dt.epoch("ms").alias("hms"),
                           (pl.col("expiry").cast(pl.Datetime("ms", "UTC")).dt.epoch("ms") + 8 * H).alias("ems"))
        agg72.append(r.filter(pl.col("hms") < pl.col("ems") - 72 * H).group_by("expiry", "strike", "cp").agg(pl.col("volume").sum()))
        agg10.append(r.filter(pl.col("hms") < pl.col("ems") - 240 * H).group_by("expiry", "strike", "cp").agg(pl.col("volume").sum()))
        del raw, r
    out = {}
    for lab, parts in (("72", agg72), ("10", agg10)):
        if not parts:
            continue
        a = pl.concat(parts).group_by("expiry", "strike", "cp").agg(pl.col("volume").sum())
        for (e,), g in a.group_by(["expiry"]):
            out.setdefault(e, {})[lab] = g
    for e in exps:
        out.setdefault(e, {})["tot30"] = tot30[e]
    return out


def mp_of(g: pl.DataFrame | None, S: float) -> tuple[float, float]:
    """(volume max pain within +/- 30 % of S, expiring volume within the band)."""
    if g is None or not np.isfinite(S):
        return float("nan"), float("nan")
    g = g.filter((pl.col("strike") / S).log().abs() <= math.log(1.3))
    if not g.height:
        return float("nan"), float("nan")
    ks = np.sort(g["strike"].unique().to_numpy())
    c = dict(g.filter(pl.col("cp") == "C").group_by("strike").agg(pl.col("volume").sum()).iter_rows())
    p = dict(g.filter(pl.col("cp") == "P").group_by("strike").agg(pl.col("volume").sum()).iter_rows())
    vc = np.array([c.get(k, 0.0) for k in ks])
    vp = np.array([p.get(k, 0.0) for k in ks])
    if vc.sum() + vp.sum() <= 0:
        return float("nan"), float("nan")
    return max_pain(ks, vc, vp), float(vc.sum() + vp.sum())


def funding_sum(coin: str) -> tuple[np.ndarray, np.ndarray]:
    fd = pl.read_parquet(BFUND / f"{coin}USDT.parquet").sort("ts")
    return fd["ts"].to_numpy().astype(np.int64), fd["rate"].to_numpy().astype(float)


def build_d1(coin: str, g: Grid) -> pl.DataFrame:
    first = date(2021, 1, 1) if coin == "BTC" else date(2024, 12, 1)
    exps = monthly_expiries(first)
    vols = option_volumes(coin, exps)
    fts, fr = funding_sum(coin)
    rows = []
    for e in exps:
        T = exp_ms(e)
        rec = {"coin": coin, "expiry": e, "T": T, "quarterly": e.month in (3, 6, 9, 12)}
        for lab, Tend, vk in (("", T, "72"), ("_p", T - 7 * DAY, "10")):
            t0 = Tend - 72 * H
            S0 = float(g.price_open(np.array([t0]))[0])
            ST = float(g.mean_close(np.array([Tend - 30 * M]), np.array([Tend]))[0])
            sig = float(g.sigma1h(np.array([t0]))[0])
            mp, v = mp_of(vols.get(e, {}).get(vk), S0)
            s72 = sig * math.sqrt(72) if np.isfinite(sig) else float("nan")
            dist = math.log(mp / S0) if np.isfinite(mp) and np.isfinite(S0) else float("nan")
            x = float("nan")
            if np.isfinite(dist) and np.isfinite(s72) and abs(dist) >= 0.25 * s72 and np.isfinite(ST):
                x = math.copysign(1.0, dist) * math.log(ST / S0) / s72
            rec.update({f"S0{lab}": S0, f"ST{lab}": ST, f"sig{lab}": sig, f"mp{lab}": mp, f"vol_exp{lab}": v, f"dist{lab}": dist, f"x{lab}": x})
        # M5 trade (event window only): side toward MP, entry open at T - 72h, exit close at T - 1m, funding over (T - 72h, T)
        side = math.copysign(1.0, rec["dist"]) if np.isfinite(rec["x"]) else float("nan")
        r = float(g.ret(np.array([T - 72 * H]), np.array([T]))[0])
        fsum = float(fr[(fts > T - 72 * H) & (fts < T)].sum())
        rec.update({"side": side, "r_trade": r, "fund_sum": fsum,
                    "m5_net": side * r - side * fsum - TAKER_RT if np.isfinite(side) else float("nan"),
                    "share30": rec["vol_exp"] / vols[e]["tot30"] if vols.get(e, {}).get("tot30") else float("nan")})
        rows.append(rec)
    return pl.DataFrame(rows, infer_schema_length=None)


def build_d2(coin: str, d1: pl.DataFrame) -> pl.DataFrame:
    dt = pl.read_parquet(OUT.parent / "optw3" / f"o7_{coin}_days.parquet")
    dm = {r["day"]: r for r in dt.iter_rows(named=True)}
    share = dict(zip(d1["expiry"].to_list(), d1["share30"].to_list(), strict=True))
    rows = []
    d = date(2021, 1, 8)
    while d <= LAST_DAY:
        f, t = dm.get(d), dm.get(d - timedelta(days=1))
        v = float("nan")
        if f and t and (f["n_min"] or 0) > 1200 and (t["n_min"] or 0) > 1200:
            post = sum(f[f"rv{h:02d}"] or 0.0 for h in range(8, 20))
            pre = sum(t[f"rv{h:02d}"] or 0.0 for h in range(20, 24)) + sum(f[f"rv{h:02d}"] or 0.0 for h in range(0, 8))
            if post > 0 and pre > 0:
                v = math.log(post) - math.log(pre)
        mon = (d + timedelta(days=7)).month != d.month
        rows.append({"coin": coin, "day": d, "T": exp_ms(d), "monthly": mon, "quarterly": mon and d.month in (3, 6, 9, 12), "v": v,
                     "share30": share.get(d, float("nan"))})
        d += timedelta(days=7)
    return pl.DataFrame(rows, infer_schema_length=None)


# ====================================================================== C15 / C16 / M4: CME BTC final settlement window
def lm_table() -> pd.DataFrame:
    p = pd.read_parquet(OUT.parent / "cotx" / "panel.parquet", columns=["ticker", "report", "release", "S_noi"])
    p = p[p.ticker == "BTC=F"].dropna(subset=["S_noi"]).sort_values("release")
    p["release"] = pd.to_datetime(p["release"]).dt.date
    return p


def lm_high(p: pd.DataFrame, d: date) -> tuple[float, float, bool | None]:
    q = p[p["release"] < d]
    if len(q) < 10:
        return float("nan"), float("nan"), None
    s, med = float(q["S_noi"].iloc[-1]), float(q["S_noi"].median())
    return s, med, bool(s < med)


def build_c(coin: str, g: Grid) -> pl.DataFrame:
    exp = {cme_last_trading_day(y, m) for y, m in months(2021, 1, 2026, 12)}
    exp = {d for d in exp if d <= LAST_DAY}
    lm = lm_table()
    rows = []
    days = sorted(exp | {date(2021, 1, 1) + timedelta(days=k) for k in range((LAST_DAY - date(2021, 1, 1)).days + 1)
                         if (date(2021, 1, 1) + timedelta(days=k)).weekday() == 4})
    for d in days:
        a = to_ms(datetime(d.year, d.month, d.day, 15, 0, tzinfo=LON))
        sig = float(g.sigma1h(np.array([a]))[0])
        r = float(g.ret(np.array([a]), np.array([a + H]))[0])
        rv = float(g.rv(np.array([a]), np.array([a + H]))[0])
        rv0 = float(g.rv(np.array([a - H]), np.array([a]))[0])
        s, med, hi = lm_high(lm, d)
        rows.append({"coin": coin, "day": d, "T": a, "expiry": d in exp, "friday": d.weekday() == 4, "r": r, "sig": sig,
                     "w": r / sig if np.isfinite(sig) and sig > 0 else float("nan"),
                     "lrv": math.log(rv) - math.log(rv0) if np.isfinite(rv) and np.isfinite(rv0) and rv > 0 and rv0 > 0 else float("nan"),
                     "S_noi": s, "S_med": med, "lm_high": hi, "m4_net": -r - TAKER_RT})
    return pl.DataFrame(rows, infer_schema_length=None)


# ====================================================================== C17 / M6: spot-ETF-era month-end rebalance window
def build_rb(coin: str, g: Grid) -> pl.DataFrame:
    from ai_trader.research.xvb import data as X

    us = sorted(d for d in X.us_trading_days() if date(2023, 12, 1) <= d <= LAST_DAY)
    ivv = X.yf_daily("IVV")
    ic = dict(zip(ivv["day"].to_list(), ivv["close"].to_numpy(), strict=True))
    month_end = {}
    for d in us:
        month_end[(d.year, d.month)] = d          # last trading day per month (sorted ascending)
    month_end.pop((LAST_DAY.year, LAST_DAY.month), None)     # the data end is not a month-end
    me_set = set(month_end.values())
    start = date(2024, 1, 11) if coin == "BTC" else date(2024, 8, 1)
    rows = []
    prev_day = {us[i]: us[i - 1] for i in range(1, len(us))}
    for d in us:
        if d < start:
            continue
        pm = month_end.get((d.year - (d.month == 1), (d.month - 2) % 12 + 1))
        if pm is None or d not in prev_day:
            continue
        a = to_ms(datetime(d.year, d.month, d.day, 15, 0, tzinfo=NY))
        pm16 = to_ms(datetime(pm.year, pm.month, pm.day, 16, 0, tzinfo=NY))
        b_now = float(g.price_open(np.array([a]))[0])
        b_pm = float(g.price_open(np.array([pm16]))[0])
        i_d1, i_pm = ic.get(prev_day[d]), ic.get(pm)
        if not all(np.isfinite([b_now, b_pm])) or i_d1 is None or i_pm is None:
            continue
        ex = math.log(b_now / b_pm) - (math.log(i_d1 / i_pm) if prev_day[d] != pm else 0.0)
        gsig = -math.copysign(1.0, ex) if ex != 0 else 0.0
        sig = float(g.sigma1h(np.array([a]))[0])
        r = float(g.ret(np.array([a]), np.array([a + H]))[0])
        rows.append({"coin": coin, "day": d, "T": a, "month_end": d in me_set, "excess": ex, "g": gsig, "r": r, "sig": sig,
                     "s": gsig * r / sig if np.isfinite(sig) and sig > 0 else float("nan"), "m6_net": gsig * r - TAKER_RT})
    return pl.DataFrame(rows, infer_schema_length=None)


def main() -> None:
    EX.mkdir(parents=True, exist_ok=True)
    for coin in ("BTC", "ETH"):
        t0, A = binance_grid(f"{coin}USDT")
        g = Grid(t0, A)
        d1 = build_d1(coin, g)
        d1.write_parquet(EX / f"d1_{coin}.parquet")
        print(coin, "d1", d1.height, flush=True)
        build_d2(coin, d1).write_parquet(EX / f"d2_{coin}.parquet")
        c = build_c(coin, g)
        c.write_parquet(EX / f"c_{coin}.parquet")
        print(coin, "c", c.height, int(c["expiry"].sum()), flush=True)
        rb = build_rb(coin, g)
        rb.write_parquet(EX / f"rb_{coin}.parquet")
        print(coin, "rb", rb.height, int(rb["month_end"].sum()), flush=True)
        del g, A


def rb_only() -> None:
    for coin in ("BTC", "ETH"):
        t0, A = binance_grid(f"{coin}USDT")
        rb = build_rb(coin, Grid(t0, A))
        rb.write_parquet(EX / f"rb_{coin}.parquet")
        print(coin, "rb", rb.height, int(rb["month_end"].sum()), flush=True)


if __name__ == "__main__":
    import sys

    rb_only() if sys.argv[1:] == ["rb"] else main()
