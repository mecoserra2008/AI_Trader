"""XBWB arms: Deribit BTC on print smiles (a), BTC with the SPX-form model calibrated to the print smile's moments (trust
check), Deribit ETH on extended SVI 3-point smiles (a'), SPX on the VIX / SKEW model surface (b)."""

from __future__ import annotations

import json
import math
from datetime import UTC, date, datetime, timedelta

import numpy as np
import polars as pl

from ai_trader.research import optx_core as OC
from ai_trader.research import optx_data as OD
from ai_trader.research.xbwb import surface as S
from ai_trader.research.xbwb.build_btc import OUT

H_MS = 3_600_000
YEAR = 365.0


def _ms(d: date, h: int = 8) -> int:
    return int(datetime(d.year, d.month, d.day, h, tzinfo=UTC).timestamp() * 1000)


class DeribitArm:
    ann = 365

    def __init__(self, coin: str, mode: str = "print", wings: str = "extrap"):
        self.coin = coin
        self.mode = mode                  # print | model (BTC) ; svi (ETH)
        self.wings = wings
        h = OD.perp_hourly(coin)
        self.h_ms = h["ms"].to_numpy()
        self.h_open = h["open"].to_numpy().astype(float)
        sm = pl.read_parquet(OUT / "btc_smiles.parquet")
        self.btc = {}
        for r in sm.iter_rows(named=True):
            self.btc.setdefault(r["day"], {})[r["expiry"]] = r
        first = date(2020, 1, 2)
        last = date(2026, 12, 4) if coin == "BTC" else date(2026, 12, 4)
        days = []
        d = first
        while d <= last:
            if d in self.btc:
                days.append(d)
            d += timedelta(days=1)
        self.dates = days
        self.n = len(days)
        self.ms = np.array([_ms(d) for d in days])
        idx = np.searchsorted(self.h_ms, self.ms)
        idx = np.clip(idx, 0, len(self.h_ms) - 1)
        ok = self.h_ms[idx] == self.ms
        self.spot = np.where(ok, self.h_open[idx], np.nan)
        # forward-fill missing 08:00 opens with the latest hourly open before
        for i in np.flatnonzero(~ok):
            j = np.searchsorted(self.h_ms, self.ms[i], side="right") - 1
            self.spot[i] = self.h_open[j] if j >= 0 else np.nan
        if coin == "ETH":
            kms, fits = OD.svi_fits("ETH")
            self.svi_k, self.svi_f = kms, fits
        hb = json.loads((OUT / "btc_half_buckets.json").read_text())
        self.hb_edges = np.array([0.0, 0.08, 0.15, 0.25, 0.40])
        self.hb = np.array([hb[k]["median_share"] for k in ("0.0-0.08", "0.08-0.15", "0.15-0.25", "0.25-0.4")])
        self._cache = {}
        self.vol = None
        if coin == "BTC":
            v = pl.read_parquet(OUT / "btc_vol.parquet")
            self.vol = {(r[0], r[1], float(r[2])): float(r[3]) for r in v.select("day", "expiry", "strike", "volume").iter_rows()}

    # ---- calendar
    def T_to(self, k: int, e: date) -> float:
        return max((_ms(e) - self.ms[k]) / (YEAR * 86_400_000), 1e-4)

    def dte(self, k, e) -> int:
        return (e - self.dates[k]).days

    def held(self, k0: int, k: int) -> int:
        return (self.dates[k] - self.dates[k0]).days

    def after_exit_ok(self, last_exit_k, k) -> bool:
        return True

    def is_weekly(self, k: int) -> bool:
        return self.dates[k].weekday() == 4

    def entry_expiry(self, k: int):
        rows = self.btc.get(self.dates[k], {})
        c = sorted(e for e, r in rows.items() if r["dte"] >= 100 and r["ok"])
        return c[0] if c else None

    # ---- smiles
    def smile(self, k: int, e: date):
        key = (k, e)
        if key in self._cache:
            return self._cache[key]
        out = None
        d = self.dates[k]
        T = self.T_to(k, e)
        if self.coin == "BTC":
            r = self.btc.get(d, {}).get(e)
            if r is not None and r["ok"]:
                sm = {"kind": "svi", "T": r["T"], "p": [r["a"], r["b"], r["rho"], r["m"], r["sig"]]}
                F = self.spot[k] * r["ratio"]
                if self.mode == "model":
                    vs, sk = S.moments(sm, r["T"])
                    sm = S.calib_to_moments(vs, sk, r["T"], "half")
                out = (sm, F) if sm is not None else None
        else:
            f = OD.fit_at(self.svi_k, self.svi_f, int(self.ms[k]))
            if f is not None:
                sm = S.q3_smile(f, T * YEAR, flat=(self.wings == "flat"))
                out = (sm, float(self.spot[k]))
        if len(self._cache) > 20000:
            self._cache.clear()
        self._cache[key] = out
        return out

    # ---- intraday points between decision k-1 and k (hourly perp opens)
    def intraday(self, k: int, check: str):
        if check != "default":
            return []
        a, b = self.ms[k - 1], self.ms[k]
        i0 = np.searchsorted(self.h_ms, a, side="right")
        i1 = np.searchsorted(self.h_ms, b, side="left")
        return [(float(self.h_open[i]), (self.h_ms[i] - a) / (YEAR * 86_400_000), "h") for i in range(i0, i1)
                if np.isfinite(self.h_open[i])]

    # ---- contract rules and costs
    def round_strike(self, F: float, K: float) -> float:
        if not np.isfinite(K):
            return float("nan")
        return OC.listed_strike(self.coin, F, K)

    def round_units(self, u: float) -> float:
        return OC.contracts(u, self.coin)

    def half(self, mid, ad, Spot):
        b = np.clip(np.searchsorted(self.hb_edges, ad, side="right") - 1, 0, 3)
        share = self.hb[b]
        pc = np.asarray(mid, float) / Spot
        tick = np.where(pc >= 0.005, 0.0005, 0.0001)
        return np.maximum(share * mid, 0.5 * tick * Spot)

    def fee(self, mid, Spot):
        return np.minimum(0.0003 * Spot, 0.125 * np.asarray(mid, float))

    def margin(self, p, Spot) -> float:
        im = 0.0
        mid, _ = S.price(p.sm, p.F, p.K, p.T, p.cp)
        for K, q, m in zip(p.K, p.q, mid, strict=True):
            if q < 0:
                im += abs(q) * OC.im_short("P", Spot, float(K), float(m))
        return im

    def capacity(self, k, e, K, aq):
        if self.vol is None:
            return None
        r = []
        for Kk, qq in zip(K, aq, strict=True):
            v = self.vol.get((self.dates[k], e, float(Kk)), 0.0)
            r.append(qq / v if v > 0 else np.inf)
        return float(max(r))


class SPXArm:
    ann = 252

    def __init__(self, c_mode: str = "half"):
        x = pl.read_parquet(OUT / f"spx_surface_{c_mode}.parquet").filter(pl.col("ok").fill_null(False)).sort("day")
        self.rows = x.to_dicts()
        self.dates = [r["day"] for r in self.rows]
        self.n = len(self.rows)
        self.spot = np.array([r["spx"] for r in self.rows], float)
        self.c_mode = c_mode
        self._cache = {}

    def T_to(self, k: int, e: date) -> float:
        return max((e - self.dates[k]).days / YEAR, 1e-4)

    def dte(self, k, e) -> int:
        return (e - self.dates[k]).days

    def held(self, k0, k) -> int:
        return k - k0

    def after_exit_ok(self, last_exit_k, k) -> bool:
        return True

    def is_weekly(self, k: int) -> bool:
        return k == self.n - 1 or self.dates[k + 1].isocalendar()[1] != self.dates[k].isocalendar()[1]

    def entry_expiry(self, k: int):
        d = self.dates[k]
        y, m = d.year, d.month
        for _ in range(12):
            e = _third_friday(y, m)
            if (e - d).days >= 100:
                return e
            m += 1
            if m > 12:
                y, m = y + 1, 1
        return None

    def smile(self, k: int, e: date):
        key = (k, e)
        if key not in self._cache:
            r = self.rows[k]
            dte = (e - self.dates[k]).days
            T = dte / YEAR
            s0 = S.spx_s0_at(r, dte)
            self._cache[key] = (S.spx_smile(s0, r["b"], T, self.c_mode), float(r["spx"]))
            if len(self._cache) > 20000:
                self._cache.clear()
        return self._cache[key]

    def intraday(self, k: int, check: str):
        if check == "default":
            return []
        r = self.rows[k]
        dt = (self.dates[k] - self.dates[k - 1]).days / YEAR
        out = []
        if r["spx_l"] is not None:
            out.append((float(r["spx_l"]), dt, "low"))
        if r["spx_h"] is not None:
            out.append((float(r["spx_h"]), dt, "high"))
        return out

    def round_strike(self, F: float, K: float) -> float:
        return float(round(K / 5.0) * 5.0) if np.isfinite(K) else float("nan")

    def round_units(self, u: float) -> float:
        return math.floor(u / 100.0) * 100.0

    def half(self, mid, ad, Spot):
        return 0.10 + 0.005 * np.asarray(mid, float)

    def fee(self, mid, Spot):
        return np.full(np.shape(mid), 1.30 / 100.0)

    def margin(self, p, Spot) -> float:
        return p.maxloss

    def capacity(self, k, e, K, aq):
        return None


def _third_friday(y: int, m: int) -> date:
    d = date(y, m, 15)
    return d + timedelta(days=(4 - d.weekday()) % 7)
