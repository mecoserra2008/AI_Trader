"""OPTW3 O7 expiry microstructure (family OPTW3-O7): pin to the volume-heaviest expiring strike (volume = labelled OI proxy),
expiry-hour vol suppression / release, and the 8 h short-straddle monetisation into the Friday 08:00 settlement.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/ops/governor.py run --mb 600 --slots light --threads 1 --name optw3_o7 -- \
        .venv/Scripts/python.exe -W ignore -m ai_trader.research.optw3.expiry BTC|ETH
      -> data/research/optw3/o7_<coin>_days.parquet  (daily Binance 1m prices / hourly RV)
         data/research/optw3/o7_<coin>_pin.parquet   (one row per Friday: K*, K', max-pain proxy, round strike, x values)
         data/research/optw3/o7_<coin>_mon.parquet   (7m trades: Friday / Thursday, cells, execution modes)
H-GEOM-7 (real-OI max pain, forward) is not read or duplicated.
"""

from __future__ import annotations

import math
import sys
import time
from datetime import UTC, date, datetime, timedelta

import numpy as np
import polars as pl

from ai_trader.research import optx_core as C
from ai_trader.research.optw1 import core as K1
from ai_trader.research.optw2 import books as B
from ai_trader.research.optw2 import cost as CO
from ai_trader.research.optw2 import surface as SF
from ai_trader.research.optw3 import common as CM

KL = CM.ROOT / "data" / "research" / "relx" / "binance_klines_1m"
FIRST = {"BTC": date(2020, 1, 3), "ETH": date(2024, 11, 22)}
ROUND = {"BTC": 1000.0, "ETH": 50.0}


# ====================================================================== daily price / RV table (Binance USD-M 1m)
def days_table(coin: str) -> pl.DataFrame:
    parts = []
    for f in sorted((KL / f"{coin}USDT").glob("*.parquet")):
        d = pl.read_parquet(f, columns=["ts", "px_exp", "open", "close"])
        sc = 10.0 ** -d["px_exp"].cast(pl.Float64)
        d = d.select("ts", (d["open"] * sc).alias("o"), (d["close"] * sc).alias("c")).sort("ts").unique("ts", keep="last").sort("ts")
        d = d.with_columns(pl.col("c").log().diff().alias("r"), (pl.col("ts").diff() == 60_000).alias("ok"),
                           (pl.col("ts") // CM.DAY_MS).alias("dn"), ((pl.col("ts") % CM.DAY_MS) // CM.H_MS).alias("hh"),
                           ((pl.col("ts") % CM.DAY_MS) // 60_000).alias("mn"))
        g = d.group_by("dn").agg(
            pl.col("o").filter(pl.col("mn") == 0).first().alias("S00"),
            pl.col("o").filter(pl.col("mn") == 240).first().alias("S04"),
            pl.col("o").filter(pl.col("mn") == 480).first().alias("S08"),
            pl.col("c").filter((pl.col("mn") >= 450) & (pl.col("mn") < 480)).mean().alias("Sset_bn"),
            (pl.col("r").filter(pl.col("ok")) ** 2).sum().alias("rv_day"),
            pl.col("r").filter(pl.col("ok")).len().alias("n_min"),
            *[(pl.col("r").filter(pl.col("ok") & (pl.col("hh") == h)) ** 2).sum().alias(f"rv{h:02d}") for h in range(24)],
            *[pl.col("r").filter(pl.col("ok") & (pl.col("hh") == h)).len().alias(f"n{h:02d}") for h in (0, 1, 2, 3, 4, 5, 6, 7, 8)],
        )
        parts.append(g)
        del d
    t = pl.concat(parts).group_by("dn").agg(pl.all().first()).sort("dn")
    return t.with_columns(pl.from_epoch(pl.col("dn") * CM.DAY_MS, time_unit="ms").dt.date().alias("day"))


# ====================================================================== expiring-series volume (OI proxy) and pre-entry marks
def series_tables(coin: str) -> tuple[pl.DataFrame, pl.DataFrame]:
    """(vol: expiry, strike, cp, volume before expiry-day 00:00, for Friday and Thursday expiries;
        pre: rows of the expiring series in the hours 23 (day before) and 03 (expiry day): instrument, expiry, strike, cp, hour,
        last_mark, last_iv, last_index)."""
    vol_parts, pre_parts = [], []
    y, m = (2020, 1) if coin == "BTC" else (2024, 11)
    while (y, m) <= (2026, 12):
        raw = SF.month_rows(coin, y, m)
        if raw.height:
            raw = raw.filter(pl.col("expiry").dt.weekday().is_in([4, 5]))       # Thursday 4, Friday 5 (ISO)
            e0 = pl.col("expiry").cast(pl.Datetime("ms", "UTC"))
            v = raw.filter(pl.col("hour") < e0).group_by("expiry", "strike", "cp").agg(pl.col("volume").sum())
            vol_parts.append(v)
            hh = pl.col("hour").dt.hour()
            p = raw.filter(((pl.col("hour") >= e0 - pl.duration(hours=1)) & (pl.col("hour") < e0)) |
                           ((pl.col("hour") >= e0 + pl.duration(hours=3)) & (pl.col("hour") < e0 + pl.duration(hours=4))))
            pre_parts.append(p.select("instrument", "expiry", "strike", "cp", "hour", "last_mark", "last_iv", "last_index", "last_ts").with_columns(hh.alias("hh")))
        m += 1
        if m == 13:
            y, m = y + 1, 1
    vol = pl.concat(vol_parts).group_by("expiry", "strike", "cp").agg(pl.col("volume").sum())
    pre = pl.concat(pre_parts, how="diagonal_relaxed")
    return vol, pre


def max_pain(ks: np.ndarray, vc: np.ndarray, vp: np.ndarray) -> float:
    best, bv = float("nan"), float("inf")
    for P in ks:
        pay = float(np.sum(vc * np.maximum(P - ks, 0.0)) + np.sum(vp * np.maximum(ks - P, 0.0)))
        if pay < bv:
            best, bv = float(P), pay
    return best


def xstat(S00: float, Sset: float, K: float, s8: float) -> float:
    if not all(np.isfinite([S00, Sset, K, s8])) or s8 <= 0 or K <= 0:
        return float("nan")
    return (abs(math.log(Sset / K)) - abs(math.log(S00 / K))) / s8


# ====================================================================== build
def build(coin: str) -> None:
    t_start = time.time()
    days = days_table(coin)
    CM.save(days, f"o7_{coin}_days.parquet")
    dmap = {r["day"]: r for r in days.iter_rows(named=True)}
    print(f"{coin} days {days.height} {time.time() - t_start:.0f}s", flush=True)
    vol, pre = series_tables(coin)
    print(f"{coin} series vol {vol.height} pre {pre.height} {time.time() - t_start:.0f}s", flush=True)
    ctx = CM.Ctx3(coin)
    ticks = CM.Ticks(coin)
    vby = {}
    for (e,), g in vol.group_by(["expiry"]):
        vby[e] = g
    pin_rows, mon_rows = [], []
    d = FIRST[coin]
    while d <= CM.LAST_EXPIRY:
        th = d - timedelta(days=1)
        rec = {"coin": coin, "day": d, "monthly": (d + timedelta(days=7)).month != d.month}
        g = vby.get(d)
        r_f, r_t, r_w = dmap.get(d), dmap.get(th), dmap.get(th - timedelta(days=1))
        if g is None or r_f is None or r_t is None or r_w is None:
            pin_rows.append(rec)
            d += timedelta(days=7)
            continue
        S00f, S00t = _s00(ctx, ticks, d, r_f), _s00(ctx, ticks, th, r_t)
        Ssf, Sst = _sset(ctx, d, r_f), _sset(ctx, th, r_t)
        s8f = math.sqrt(8 / 24) * math.sqrt(r_t["rv_day"]) if r_t["n_min"] and r_t["n_min"] > 1200 else float("nan")
        s8t = math.sqrt(8 / 24) * math.sqrt(r_w["rv_day"]) if r_w["n_min"] and r_w["n_min"] > 1200 else float("nan")
        a = g.group_by("strike").agg(pl.col("volume").sum()).sort("strike")
        ks, vv = a["strike"].to_numpy(), a["volume"].to_numpy()
        near = np.abs(np.log(ks / S00f)) <= 0.10 if np.isfinite(S00f) else np.zeros(len(ks), bool)
        if near.any():
            j = int(np.argmax(np.where(near, vv, -1.0)))
            Ks = float(ks[j])
            jj = j - 1 if S00f >= Ks else j + 1
            Kp = float(ks[jj]) if 0 <= jj < len(ks) else float("nan")
            cg = g.filter(pl.col("cp") == "C").group_by("strike").agg(pl.col("volume").sum())
            pg = g.filter(pl.col("cp") == "P").group_by("strike").agg(pl.col("volume").sum())
            vc = np.array([dict(cg.iter_rows()).get(k, 0.0) for k in ks])
            vp = np.array([dict(pg.iter_rows()).get(k, 0.0) for k in ks])
            Kmp = max_pain(ks, vc, vp)
            Kr = round(S00f / ROUND[coin]) * ROUND[coin]
            rec.update(Kstar=Ks, Kprime=Kp, Kmp=Kmp, Kround=Kr, vol_star=float(vv[j]), vol_share=float(vv[j] / vv.sum()), n_strikes=len(ks),
                       S00_f=S00f, S00_t=S00t, Sset_f=Ssf, Sset_t=Sst, S08_f=r_f["S08"], S08_t=r_t["S08"], s8_f=s8f, s8_t=s8t)
            for nm, K in (("star", Ks), ("prime", Kp), ("mp", Kmp), ("round", Kr)):
                rec[f"xf_{nm}"] = xstat(S00f, Ssf, K, s8f)
                rec[f"xt_{nm}"] = xstat(S00t, Sst, K, s8t)
                rec[f"xf08_{nm}"] = xstat(S00f, r_f["S08"], K, s8f)
                rec[f"xt08_{nm}"] = xstat(S00t, r_t["S08"], K, s8t)
            for t_name, dd, K_choice, ser in (("fri", d, Ks, d), ("thu", th, None, th)):
                for H in (0, 4):
                    for kmode in ("star", "atm"):
                        if t_name == "thu" and kmode == "star":
                            continue
                        mr = straddle(ctx, ticks, pre, coin, ser, H, K_choice if kmode == "star" else None, S00f if t_name == "fri" else S00t)
                        if mr is not None:
                            mon_rows.extend({**x, "kind": t_name, "H": H, "kmode": kmode, "day": d} for x in mr)
        pin_rows.append(rec)
        if d.day <= 7 and d.month in (1, 7):
            print(f"{coin} {d} {time.time() - t_start:.0f}s", flush=True)
        d += timedelta(days=7)
    CM.save(pl.DataFrame(pin_rows, infer_schema_length=None), f"o7_{coin}_pin.parquet")
    CM.save(pl.DataFrame(mon_rows, infer_schema_length=None), f"o7_{coin}_mon.parquet")
    print(f"{coin} O7 done {time.time() - t_start:.0f}s", flush=True)


def _s00(ctx: CM.Ctx3, ticks: CM.Ticks, d: date, r: dict) -> float:
    if d >= CM.TICK0:
        v = ticks.index_at(CM.ms_of(d, 0))
        if v is not None:
            return v
    return float(r["S00"]) if r["S00"] is not None else float("nan")


def _sset(ctx: CM.Ctx3, d: date, r: dict) -> float:
    if d >= CM.TICK0 and d in ctx.deliv and np.isfinite(ctx.deliv[d]):
        return float(ctx.deliv[d])
    return float(r["Sset_bn"]) if r["Sset_bn"] is not None else float("nan")


# ====================================================================== 7m: short straddle into the settlement
def straddle(ctx: CM.Ctx3, ticks: CM.Ticks, pre: pl.DataFrame, coin: str, e: date, H: int, K_pin: float | None, S00: float) -> list[dict] | None:
    """Sell the straddle of expiry e (08:00) at D H:00 (D = e); strike K_pin if |ln K_pin / S| <= 2 %, else the strike nearest S
    among the series' strikes with a pre-entry mark. Marks: the instrument's last mark / IV in the hour before entry (hourly
    aggregates). Returns one row per hedge variant {BAND10 MCHASE, none} with net P&L (% of CAP) per execution mode."""
    t0 = CM.ms_of(e, H)
    S = ctx.S_at(t0)
    if S is None:
        return None
    hb = pl.lit(datetime.fromtimestamp((t0 - CM.H_MS) / 1000, UTC)).cast(pl.Datetime("ms", "UTC"))
    rows = pre.filter((pl.col("expiry") == e) & (pl.col("hour") == hb))
    if rows.height == 0:
        return None
    have = {}
    for r in rows.iter_rows(named=True):
        have.setdefault(r["strike"], {})[r["cp"]] = r
    both = sorted(k for k, v in have.items() if "C" in v and "P" in v)
    if not both:
        return None
    if K_pin is not None and abs(math.log(K_pin / S)) <= 0.02 and K_pin in have and len(have[K_pin]) == 2:
        K = K_pin
    else:
        K = min(both, key=lambda k: abs(k - S))
    tau = (CM.ms_of(e, 8) - t0) / CM.YR_MS
    q = CM.CAP / S
    legs = []
    for cp in ("C", "P"):
        r = have[K][cp]
        iv = (r["last_iv"] or float("nan")) / 100.0
        if not (np.isfinite(iv) and iv > 0):
            return None
        Fm = r["last_index"]
        dl = C.b76_delta(Fm, K, iv, tau + (t0 - r["last_ts"]) / CM.YR_MS, cp)
        mid = r["last_mark"] * Fm - dl * (Fm - S)                       # delta-adjusted to the entry time
        mid = max(mid, 0.0)
        intr = max(S - K, 0.0) if cp == "C" else max(K - S, 0.0)          # ITM leg quoted like its OTM parity twin (common.fills)
        half = CO.half(coin, min(e, date(2026, 12, 31)), max(mid - intr, 1e-9), S, K, S, max(tau * 365, 0.25), iv, H)
        inst = CM.instrument(coin, e, K, cp)
        px = {"model": C.round_px(mid - half, S, "sell"), "model14": C.round_px(mid - 1.4 * half, S, "sell")}
        kind = "model"
        px["hier"] = px["model"]
        if e >= CM.TICK0:
            p = ticks.first(inst, -1, t0 + 5_000, t0 + 3_600_000)
            if p is not None:
                Fp = p["index"]
                px["hier"] = p["price"] * Fp - C.b76_delta(S, K, iv, tau, cp) * (Fp - S)
                kind = "print"
        legs.append({"cp": cp, "K": K, "iv": iv, "mid": mid, "px": px, "kind": kind})
    ST = ctx.settle(e)
    nh = 8 - H
    path = ctx.path(t0, nh)
    if ST is None or path is None:
        return None
    payoff = q * (max(ST - K, 0.0) + max(K - ST, 0.0))
    dfee = q * (C.delivery_fee(ST, max(ST - K, 0.0)) + C.delivery_fee(ST, max(K - ST, 0.0)))
    dl_ = np.zeros(nh)
    gm = np.zeros(nh)
    for lg in legs:
        a, b_ = K1.leg_greeks(path[:nh], K, lg["iv"], nh, lg["cp"])
        dl_ += -q * a
        gm += -q * b_
    out = []
    for hedge in ("BAND10", None):
        hp = hc = fu = 0.0
        if hedge:
            fb, fs = ctx.flags(t0, nh + 1)
            hd = B.hedge_arrays(path, dl_, gm, float(np.mean([lg["iv"] for lg in legs])), q, coin, "BAND10", "MCHASE", fb, fs)
            f_ = B.funding_hourly(hd["pos"], path, t0, ctx.f_ms, ctx.f_rate, nh)
            hp, hc, fu = float(hd["pnl"].sum()), float(hd["cost"].sum()), float(f_.sum())
        rec = {"coin": coin, "expiry": e, "K": K, "S0": S, "ST": ST, "hedge": hedge or "none", "kinds": "".join(lg["kind"][0] for lg in legs),
               "mid_prem": q * sum(lg["mid"] for lg in legs), "gross_mid": q * sum(lg["mid"] for lg in legs) - payoff + hp}
        for m in ("hier", "model", "model14"):
            prem = q * sum(lg["px"][m] for lg in legs)
            fees = q * sum(C.option_fee(S, lg["px"][m]) for lg in legs)
            rec[f"net_{m}"] = (prem - fees - payoff - dfee + hp - hc - fu) / CM.CAP * 100
        out.append(rec)
    return out


if __name__ == "__main__":
    build(sys.argv[1])
