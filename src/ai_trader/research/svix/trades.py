"""SVIX trade engine on real prints (block SVIX, H-SVIX-1 rules) from the signals and the extract tables.

Entry: first own-side aggressor print of the instrument in [D 08:00 + off, D 08:00 + off + W). Exit: first opposite-side
print from D+1 08:00 + off (regular if inside W, else late, up to D+2 08:00); none -> settlement at the deliv proxy when the
option expires by D+2 08:00, else the last mark with 2 modelled half-spreads against us (penalised). P&L in USD per contract
(V = price x index), static Black-76 delta hedge at the entry print IV, fees min(0.03 % S, 12.5 % P S) per option leg,
delivery fee min(0.015 % S, 12.5 % value) on ITM settlement, hedge cost hc x |Delta0| x (S0 + S1).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta

import numpy as np
import polars as pl

from ai_trader.research.optw2 import cost as CO
from ai_trader.research.optw2 import surface as SF
from ai_trader.research.svix import signals as SG
from ai_trader.research.svix.extract import b76_delta

YEAR_MS = 365.0 * SG.DAY_MS


@dataclass(frozen=True)
class Var:
    sel: str = "pit"          # pit | rep
    k: float = 1.0            # PIT threshold multiplier (z >= k)
    W: int = 60               # minutes
    off: int = 5_000          # ms after 08:00
    hc: float = 2.0           # hedge cost, bp per hedge leg
    shift: int = 0            # stale-signal placebo: signal of D executed on D + shift
    flip: bool = False        # trade the opposite direction (sign placebo input)

    def name(self) -> str:
        s = f"{self.sel}" + (f"_k{self.k:g}" if self.sel == "pit" else "") + f"_W{self.W}"
        if self.off != 5_000:
            s += f"_lat{self.off // 1000}s"
        if self.hc != 2.0:
            s += f"_hc{self.hc:g}"
        if self.shift:
            s += f"_L{self.shift}"
        if self.flip:
            s += "_flip"
        return s


class Book:
    """Per-coin cached inputs."""

    def __init__(self, coin: str):
        self.coin = coin
        self.sig = SG.load_signals(coin).filter(pl.col("day") >= SG.T0 - timedelta(days=SG.SHIFT_MAX + 1))
        self.ex = pl.read_parquet(SG.OUT / f"exec_{coin}.parquet")
        self.last = pl.read_parquet(SG.OUT / f"last_{coin}.parquet")
        dl = pl.read_parquet(SG.OUT / f"deliv_{coin}.parquet")
        self.deliv = dict(zip(dl["day"].to_list(), dl["deliv"].to_list(), strict=True))
        sm = SG.smiles(coin)
        self.sm = {(r["day"], r["expiry"]): r for r in sm.iter_rows(named=True)}

    def picks(self, v: Var) -> pl.DataFrame:
        s = self.sig
        if v.shift == 0:
            s = s.filter((pl.col("day") >= SG.T0) & (pl.col("day") <= SG.SIG_END))
        if v.sel == "rep":
            s = s.filter(pl.col("rep"))
        else:
            s = s.filter(pl.col("z") >= v.k)
        s = s.with_columns((pl.col("day") + pl.duration(days=v.shift)).alias("eday"),
                           (pl.col("q") * (-1 if v.flip else 1)).cast(pl.Int8).alias("qq"))
        s = s.filter((pl.col("eday") >= SG.T0) & (pl.col("eday") <= SG.SIG_END))
        a8 = (pl.col("eday").cast(pl.Datetime("ms")).dt.epoch("ms") + 8 * SG.H_MS)
        return s.with_columns(a8.alias("a8")).filter(pl.col("exp_ms") > pl.col("a8") + v.off)

    def run(self, v: Var) -> pl.DataFrame:
        """One row per signal with entry / exit, net bp (NaN when unfilled) and the decomposition columns."""
        p = self.picks(v)
        if p.height == 0:
            return pl.DataFrame()
        ex = self.ex.filter(pl.col("off") == v.off)
        en = ex.select(pl.col("day").alias("eday"), "instrument", pl.col("side").alias("qq"), pl.col("ts").alias("ts0"), pl.col("price").alias("P0"),
                       pl.col("mark").alias("mk0"), pl.col("iv").alias("iv0"), pl.col("index").alias("S0"), pl.col("amount").alias("amt0"))
        xt = ex.select((pl.col("day") - pl.duration(days=1)).alias("eday"), "instrument", (-pl.col("side")).cast(pl.Int8).alias("qq"),
                       pl.col("ts").alias("ts1"), pl.col("price").alias("P1"), pl.col("mark").alias("mk1x"), pl.col("index").alias("S1x"))
        t = p.join(en, on=["eday", "instrument", "qq"], how="left").join(xt, on=["eday", "instrument", "qq"], how="left")
        W = v.W * 60_000
        t = t.with_columns((pl.col("ts0").is_not_null() & (pl.col("ts0") < pl.col("a8") + v.off + W)).alias("filled"))
        rows = []
        for r in t.iter_rows(named=True):
            rows.append(self._pnl(r, v, W))
        return t.with_columns(pl.DataFrame(rows, schema={"exit": pl.String, "S1": pl.Float64, "P1u": pl.Float64, "net_bp": pl.Float64,
                                                        "gross_bp": pl.Float64, "cost_bp": pl.Float64, "cross0_bp": pl.Float64,
                                                        "cross1_bp": pl.Float64, "h0_bp": pl.Float64, "lvl_bp": pl.Float64,
                                                        "delta0": pl.Float64, "hold_h": pl.Float64}, orient="row"))

    def _pnl(self, r: dict, v: Var, W: int) -> tuple:
        nan = float("nan")
        if not r["filled"]:
            return (None, nan, nan, nan, nan, nan, nan, nan, nan, nan, nan, nan)
        q, K, cp, e_ms = float(r["qq"]), float(r["strike"]), (1.0 if r["cp"] == "C" else -1.0), int(r["exp_ms"])
        S0, P0, ts0 = float(r["S0"]), float(r["P0"]), int(r["ts0"])
        iv0 = float(r["iv0"]) / 100.0 if r["iv0"] and np.isfinite(r["iv0"]) and r["iv0"] > 0 else float(r["iv_mark"])
        F0 = S0 * float(np.exp(r["basis"]))
        d0 = float(b76_delta(np.array([F0]), np.array([K]), np.array([(e_ms - ts0) / YEAR_MS]), np.array([iv0]), np.array([cp]))[0])
        a8n = int(r["a8"]) + SG.DAY_MS
        dly_fee1 = False
        if r["ts1"] is not None:
            P1, S1, ts1 = float(r["P1"]), float(r["S1x"]), int(r["ts1"])
            kind = "regular" if ts1 < a8n + v.off + W else "late"
            mk1 = float(r["mk1x"])
        elif e_ms <= a8n + SG.DAY_MS:
            ed = (np.datetime64(e_ms, "ms").astype("datetime64[D]")).astype(object)
            S1 = self.deliv.get(ed, nan)
            if not np.isfinite(S1):
                return ("nodeliv", nan, nan, nan, nan, nan, nan, nan, nan, nan, d0, nan)
            P1 = max(0.0, cp * (S1 - K)) / S1
            ts1, kind, mk1, dly_fee1 = e_ms, "settle", P1, True
        else:
            lst = self.last.filter((pl.col("instrument") == r["instrument"]) & (pl.col("day") == r["eday"] + timedelta(days=1)))
            if lst.height == 0:
                lst = self.last.filter((pl.col("instrument") == r["instrument"]) & (pl.col("day") == r["eday"]))
            if lst.height == 0:
                return ("nomark", nan, nan, nan, nan, nan, nan, nan, nan, nan, d0, nan)
            mk1, S1, ts1 = float(lst["mark"][0]), float(lst["index"][0]), int(lst["ts"][0])
            dd = r["eday"] + timedelta(days=1)
            tau1 = max((e_ms - ts1) / YEAR_MS, 1e-6)
            h = CO.half(self.coin, min(dd, date(2026, 12, 31)), mk1 * S1, S1, K, S1 * float(np.exp(r["basis"])), tau1 * 365, float(r["iv_mark"]), 8)
            P1 = max(mk1 - q * 2.0 * h / S1, 0.0)          # long sells 2 halves below the mark, short buys back 2 above
            kind = "penalised"
        opt = q * (P1 * S1 - P0 * S0)
        hedge = -q * d0 * (S1 - S0)
        fee0 = min(3e-4 * S0, 0.125 * P0 * S0)
        fee1 = (min(1.5e-4 * S1, 0.125 * P1 * S1) if P1 > 0 else 0.0) if dly_fee1 else min(3e-4 * S1, 0.125 * P1 * S1)
        hcost = v.hc * 1e-4 * abs(d0) * (S0 + S1)
        gross = opt + hedge
        cost = fee0 + fee1 + hcost
        cross0 = q * (P0 - float(r["mk0"])) * 1e4
        cross1 = (-q * (P1 - mk1) * S1 / S0 * 1e4) if kind in ("regular", "late", "penalised") else 0.0
        h0 = float(r["h0"]) / float(r["last_index"]) * 1e4
        lvl = self._level(r, q)
        return (kind, S1, P1 * S1, (gross - cost) / S0 * 1e4, gross / S0 * 1e4, cost / S0 * 1e4, cross0, cross1, h0, lvl, d0, (ts1 - ts0) / 3.6e6)

    def _level(self, r: dict, q: float) -> float:
        """q x Vega x (SVI level move of the expiry at the instrument's moneyness, D 07 -> D+1 07) in bp of S (H-SVIX-4)."""
        if r.get("shift_flag"):
            return float("nan")
        d1 = r["day"] + timedelta(days=1)
        s1 = self.sm.get((d1, r["expiry"]))
        if s1 is None or not np.isfinite(r["iv_svi"]):
            return float("nan")
        F1 = s1["S"] * float(np.exp(s1["basis"]))
        lv1 = float(SF.smile_iv(s1, np.log(float(r["strike"]) / F1)))
        return q * float(r["vega"]) * (lv1 - float(r["iv_svi"])) / float(r["last_index"]) * 1e4


def daily(trades: list[pl.DataFrame], col: str = "net_bp") -> tuple[np.ndarray, list[date]]:
    """Pooled daily series: per coin the mean of the day's filled trades, pooled = mean over coins with a trade that day (trade
    days only), dated by the entry day."""
    parts = [t.filter(pl.col(col).is_finite()).group_by("eday").agg(pl.col(col).mean().alias(t["coin"][0])) for t in trades if t.height]
    parts = [p for p in parts if p.height]
    if not parts:
        return np.array([]), []
    j = parts[0]
    for p in parts[1:]:
        j = j.join(p, on="eday", how="full", coalesce=True)
    j = j.sort("eday")
    M = j.drop("eday").to_numpy().astype(float)
    with np.errstate(all="ignore"):
        return np.nanmean(M, axis=1), j["eday"].to_list()


def clustered(trades: list[pl.DataFrame], col: str = "net_bp") -> dict:
    """Trade-level mean with a day-clustered SE, per segment."""
    t = pl.concat([x.filter(pl.col(col).is_finite()).select("eday", pl.col(col).alias("x")) for x in trades if x.height])
    out = {}
    for s in ("IS", "HO"):
        g = t.filter((pl.col("eday") < SG.CUT) if s == "IS" else (pl.col("eday") >= SG.CUT))
        n = g.height
        if n < 5:
            out[s] = {"n": n}
            continue
        m = float(g["x"].mean())
        u = g.with_columns((pl.col("x") - m).alias("u")).group_by("eday").agg(pl.col("u").sum())["u"].to_numpy()
        G = len(u)
        se = float(np.sqrt((u @ u) * G / max(G - 1, 1)) / n)
        out[s] = {"n": n, "days": G, "mean": m, "t": m / se if se > 0 else float("nan"), "median": float(g["x"].median())}
    return out
