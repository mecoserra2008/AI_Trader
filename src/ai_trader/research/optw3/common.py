"""OPTW3 common layer (block OPTW3 COMMON DEFINITIONS): point-in-time surfaces (OPTW2 fits + SVIX tick-built extension), the
registered execution hierarchy (real own-side aggressor prints in the tick window, else the OPTW2 calibrated quoted-spread
model, labelled), fees, settlement, a generic held-to-expiry option tranche engine with an optional BAND10 maker perp hedge,
daily / weekly aggregation and the section-3a Book v1c test.

Research / paper only; no network; data/research/options* and data/lake are only read.
"""

from __future__ import annotations

import math
from collections import OrderedDict
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl

from ai_trader.research import optx_core as C
from ai_trader.research.optw1 import core as K1
from ai_trader.research.optw2 import books as B
from ai_trader.research.optw2 import cost as CO
from ai_trader.research.optw2 import surface as SF

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "data" / "research" / "optw3"
CAP = 250_000.0
CUT = date(2026, 7, 1)
TICK0 = date(2024, 11, 21)
LAST_EXPIRY = date(2026, 12, 18)            # perp hourly data end 2026-12-21 17:00: every structure settles by this Friday
H_MS, DAY_MS = 3_600_000, 86_400_000
YR_MS = 365.0 * DAY_MS
FIRST_FRI = {"BTC": date(2021, 1, 8), "ETH": date(2024, 11, 29)}
MON = ("JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC")
N_PRIOR = 1059                              # SVIX 1,020 (all OPTX / OPTW1 / TCAL / OPTW2 + SVIX) + 39 MKOUT ids and cells
MODES = ("hier", "hier240", "model", "model14")


def ms_of(d: date, h: int = 8) -> int:
    return int(datetime(d.year, d.month, d.day, tzinfo=UTC).timestamp() * 1000) + h * H_MS


def day_of(t: int, off_h: int = 8) -> date:
    """Book day of the window [D off_h:00, D+1 off_h:00) containing t."""
    return datetime.fromtimestamp((t - off_h * H_MS) / 1000, UTC).date()


def seg(d: date) -> str:
    return "IS" if d < CUT else "HO"


def instrument(coin: str, e: date, K: float, cp: str) -> str:
    return f"{coin}-{e.day}{MON[e.month - 1]}{e.year % 100:02d}-{int(round(K))}-{cp}"


def fridays(coin: str, last_entry: date | None = None) -> list[date]:
    d, out = FIRST_FRI[coin], []
    while d <= (last_entry or LAST_EXPIRY):
        out.append(d)
        d += timedelta(days=7)
    return out


def _guard(p: Path) -> None:
    s = str(p.resolve()).replace("\\", "/")
    if "/data/lake" in s or "/data/research/options" in s or "/deribit_ticks" in s or "/opx/raw" in s:
        raise PermissionError(f"refusing to write {p}")


def save(df: pl.DataFrame, name: str) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / name
    _guard(p)
    df.write_parquet(p, compression="zstd")
    return p


# ====================================================================== context
class LeanCoin:
    """optw1.build.Coin without the SVI fit tables: perp hourly opens (Binance / Bybit splice), funding, maker fill flags."""

    def __init__(self, coin: str):
        self.coin = coin
        f = OUT / "cache" / f"{coin}_perp.npz"
        if not f.exists():
            prep(coin)
        z = np.load(f)
        self.ms, self.op, self.f_ms, self.f_rate = z["ms"], z["op"], z["f_ms"], z["f_rate"]
        self.fb_ms, self.fb, self.fs = z["fb_ms"], z["fb"], z["fs"]

    def flags(self, t0: int, n: int):
        if len(self.fb_ms) == 0 or t0 < self.fb_ms[0]:
            return None, None
        want = t0 + np.arange(n, dtype=np.int64) * H_MS
        j = np.minimum(np.searchsorted(self.fb_ms, want), len(self.fb_ms) - 1)
        ok = self.fb_ms[j] == want
        return np.where(ok, self.fb[j], False), np.where(ok, self.fs[j], False)


def prep(coin: str) -> None:
    """One-time cache (run in its own process): perp hourly opens, funding, maker fill flags, listed strikes per (day, expiry)."""
    from ai_trader.research import optx_data as D
    from ai_trader.research.optw1.build import fill_flags

    (OUT / "cache").mkdir(parents=True, exist_ok=True)
    h = D.perp_hourly(coin, None)
    t_split = int(h.filter(pl.col("venue") == "bybit")["ms"].min())
    f_ms, f_rate = D.funding(coin, t_split, None)
    fb_ms, fb, fs = fill_flags(coin)
    np.savez(OUT / "cache" / f"{coin}_perp.npz", ms=h["ms"].to_numpy().astype(np.int64), op=h["open"].to_numpy().astype(float),
             f_ms=np.asarray(f_ms), f_rate=np.asarray(f_rate), fb_ms=fb_ms, fb=fb, fs=fs)
    fl = sorted((SF.OUT / "surface" / coin).glob("rows_*.parquet"))
    g = (pl.scan_parquet([str(x) for x in fl]).filter(pl.col("hh") == 7).select("day", "expiry", "strike")
         .group_by("day", "expiry").agg(pl.col("strike").unique().sort()).collect())
    g.write_parquet(OUT / "cache" / f"{coin}_strikes.parquet")


class Ctx3(B.Ctx):
    """optw2.books.Ctx (perp, funding, maker flags, OPTW2 smiles, listed strikes, own marks) + the SVIX tick-built hour-07 fits
    and rows after the OPTW2 surface end, + the settlement proxy."""

    def __init__(self, coin: str):
        # lean version of optw2.books.Ctx.__init__ (no RV / forecast / own-mark tables, strikes from a lazy scan)
        self.coin = coin
        c = LeanCoin(coin)
        self.ms, self.op = c.ms, c.op
        self.f_ms, self.f_rate = c.f_ms, c.f_rate
        self._c = c
        self.surf: dict = {}
        for r in SF.load_smiles(coin).iter_rows(named=True):
            self.surf.setdefault((r["day"], r["hh"]), {})[r["expiry"]] = r
        self._keys_by_day: dict = {}
        for k in self.surf:
            self._keys_by_day.setdefault(k[0], []).append(k)
        self._sf_cache: dict = {}
        fsk = OUT / "cache" / f"{coin}_strikes.parquet"
        if not fsk.exists():
            prep(coin)
        g = pl.read_parquet(fsk)
        self.strikes: dict = {(d, e): np.asarray(k, float) for d, e, k in g.iter_rows()}
        del g
        self.own: dict = {}
        ext = SF.OUT.parent / "svix" / f"ext_{coin}_smiles.parquet"
        if ext.exists():
            # OPTW3-FIX 2026-12-27: test the key against the OPTW2 snapshots only (not per row against the growing dict), so
            # every expiry of an ext snapshot is kept; OPTW2 snapshots stay untouched
            base = set(self.surf)
            for r in pl.read_parquet(ext).iter_rows(named=True):
                key = (r["day"], int(r["hh"]))
                if key not in base:
                    if key not in self.surf:
                        self._keys_by_day.setdefault(r["day"], []).append(key)
                    self.surf.setdefault(key, {})[r["expiry"]] = r
        er = SF.OUT.parent / "svix" / f"ext_{coin}_rows.parquet"
        if er.exists():
            rw = pl.read_parquet(er, columns=["day", "expiry", "strike", "cp", "iv_mark", "hh"]).filter(pl.col("hh") == 7)
            for (d, e), g in rw.group_by(["day", "expiry"]):
                if (d, e) not in self.strikes:
                    self.strikes[(d, e)] = np.sort(g["strike"].unique().to_numpy())
        dl = pl.read_parquet(SF.OUT.parent / "svix" / f"deliv_{coin}.parquet")
        self.deliv = dict(zip(dl["day"].to_list(), dl["deliv"].to_list(), strict=True))
        self._sf_cache.clear()

    def settle(self, e: date) -> float | None:
        """Settlement proxy of expiry e (08:00): deliv (tick window) else the perp open at 08:00."""
        if e >= TICK0 and e in self.deliv and np.isfinite(self.deliv[e]):
            return float(self.deliv[e])
        return self.S_at(ms_of(e, 8))

    def latest_surface(self, t: int) -> tuple[dict, int] | None:
        """Smiles of the latest stored fit snapshot ending <= t (within 3 days): ({expiry: row}, end ms)."""
        d = datetime.fromtimestamp(t / 1000, UTC).date()
        for back in range(0, 4):
            dd = d - timedelta(days=back)
            hs = sorted((h for (x, h) in self._keys_by_day.get(dd, ()) if x == dd), reverse=True)
            for hh in hs:
                end = ms_of(dd, hh + 1)
                if end <= t:
                    return self.surf[(dd, hh)], end
        return None


# ====================================================================== tick prints
class Ticks:
    """First own-side aggressor print lookups on the tick files (non-block, non-combo). Each day is indexed once into numpy
    arrays sorted by (instrument, side, ts) with a {(instrument, side): (lo, hi)} map; LRU over days."""

    def __init__(self, coin: str, cache_days: int = 3):
        self.coin = coin
        self.dir = ROOT / "data" / "research" / "deribit_ticks" / coin.lower()
        self.cache: OrderedDict = OrderedDict()
        self.n = cache_days

    def day(self, d: date):
        if d in self.cache:
            self.cache.move_to_end(d)
            return self.cache[d]
        f = self.dir / f"{d:%Y-%m-%d}.parquet"
        x = None
        if f.exists():
            t = (pl.read_parquet(f, columns=["ts", "instrument", "side", "price", "mark", "index", "block", "combo"])
                 .filter(~pl.col("block") & ~pl.col("combo")).sort("instrument", "side", "ts"))
            inst = t["instrument"].to_list()
            side = t["side"].to_numpy()
            idx: dict = {}
            for i, (a, b) in enumerate(zip(inst, side, strict=True)):
                k = (a, int(b))
                if k not in idx:
                    idx[k] = [i, i + 1]
                else:
                    idx[k][1] = i + 1
            ordr = np.argsort(t["ts"].to_numpy(), kind="stable")
            x = {"idx": idx, "ts": t["ts"].to_numpy(), "price": t["price"].to_numpy(), "mark": t["mark"].to_numpy(),
                 "index": t["index"].to_numpy(), "ts_sorted": t["ts"].to_numpy()[ordr], "index_sorted": t["index"].to_numpy()[ordr]}
            del t, inst, side
        self.cache[d] = x
        if len(self.cache) > self.n:
            self.cache.popitem(last=False)
        return x

    def first(self, inst: str, side: int, t0: int, t1: int) -> dict | None:
        d0 = datetime.fromtimestamp(t0 / 1000, UTC).date()
        d1 = datetime.fromtimestamp((t1 - 1) / 1000, UTC).date()
        d = d0
        while d <= d1:
            x = self.day(d)
            if x is not None and (inst, side) in x["idx"]:
                lo, hi = x["idx"][(inst, side)]
                ts = x["ts"][lo:hi]
                j = int(np.searchsorted(ts, t0))
                if j < len(ts) and ts[j] < t1:
                    k = lo + j
                    return {"ts": int(ts[j]), "price": float(x["price"][k]), "mark": float(x["mark"][k]), "index": float(x["index"][k])}
            d += timedelta(days=1)
        return None

    def index_at(self, t: int) -> float | None:
        """Last print index at or before t within 10 min (tick window)."""
        x = self.day(datetime.fromtimestamp(t / 1000, UTC).date())
        if x is None:
            return None
        j = int(np.searchsorted(x["ts_sorted"], t, side="right")) - 1
        if j >= 0 and x["ts_sorted"][j] > t - 600_000:
            return float(x["index_sorted"][j])
        return None


# ====================================================================== own marks (hourly aggregates)
class Marks:
    """Deribit last mark per (instrument, hour) from the hourly aggregates (OPX every-print files after 2026-11-13 for BTC)."""

    def __init__(self, coin: str, hours: tuple[int, ...] | None = None):
        self.coin = coin
        self.hours = hours                      # hours of day to keep (the hour BEFORE the decision hours); None = all
        self.cache: OrderedDict = OrderedDict()

    def _month(self, y: int, m: int) -> dict:
        k = (y, m)
        if k in self.cache:
            self.cache.move_to_end(k)
            return self.cache[k]
        raw = SF.month_rows(self.coin, y, m)
        if raw.height and self.hours is not None:
            raw = raw.filter(pl.col("hour").dt.hour().is_in(list(self.hours)))
        raw = raw.select("instrument", "hour", "last_mark", "last_index") if raw.height else raw
        out = {}
        if raw.height:
            hms = raw["hour"].dt.epoch("ms").to_numpy()
            for inst, h, mk, ix in zip(raw["instrument"].to_list(), hms, raw["last_mark"].to_list(), raw["last_index"].to_list(), strict=True):
                if mk is not None and ix is not None:
                    out[(inst, int(h))] = (float(mk), float(ix))
        self.cache[k] = out
        if len(self.cache) > 2:
            self.cache.popitem(last=False)
        return out

    def prev_hour(self, inst: str, t: int) -> tuple[float, float] | None:
        """(mark coin, index) of the instrument's last print in the hour [t - 1 h, t) (t on an hour boundary)."""
        h = (t // H_MS - 1) * H_MS
        dt = datetime.fromtimestamp(h / 1000, UTC)
        return self._month(dt.year, dt.month).get((inst, h))


# ====================================================================== leg pricing and fills
def leg_state(sr: dict, S: float, K: float, t: int, e: date, cp: str) -> dict:
    sig, F, tau = B.leg_iv(sr, S, K, t, e)
    sgn = 1.0 if cp == "C" else -1.0
    from ai_trader.research.opx_surface import b76

    px, dl, gm, vg = (float(np.asarray(x)) for x in b76(F, K, tau, sig, sgn))
    return {"sig": sig, "F": F, "tau": tau, "mid": px, "delta": dl, "gamma": gm, "vega": vg}


def fills(ctx: Ctx3, ticks: Ticks | None, marks: Marks | None, e: date, K: float, cp: str, side: int, t: int, st: dict, S: float,
          use_own_mark: bool = True) -> dict:
    """Fill prices (USD per unit, time-t equivalent) for one leg under every execution mode. side +1 buy / -1 sell.
    mid: the instrument's own mark of the previous hour (x F) when it traded, else the PIT smile mid st['mid']."""
    inst = instrument(ctx.coin, e, K, cp)
    mid, msrc = st["mid"], "svi"
    if use_own_mark and marks is not None and t % H_MS == 0:
        om = marks.prev_hour(inst, t)
        if om is not None and om[0] > 0:
            Fm = om[1] * st["F"] / S
            mid, msrc = om[0] * Fm - st["delta"] * (Fm - st["F"]), "own"
    d = datetime.fromtimestamp(t / 1000, UTC).date()
    hour = datetime.fromtimestamp(t / 1000, UTC).hour
    # the quote model is fitted on OTM options (half as a share of mid): an ITM leg is quoted like its OTM parity twin
    # (ITM = OTM + forward), so its half-spread is the model's half on the OTM-equivalent premium
    intr = max(st["F"] - K, 0.0) if cp == "C" else max(K - st["F"], 0.0)
    mid_q = max(mid - intr, 1e-9) if intr > 0 else mid
    half = CO.half(ctx.coin, min(d, date(2026, 12, 31)), mid_q, S, K, st["F"], max(st["tau"] * 365, 0.25), st["sig"], hour)
    sd = "buy" if side > 0 else "sell"
    out = {"inst": inst, "mid": mid, "msrc": msrc, "half": half,
           "model": C.round_px(mid + side * half, S, sd), "model14": C.round_px(mid + side * 1.4 * half, S, sd)}
    for name, W in (("hier", 60), ("hier240", 240)):
        px, kind, lag, cross = out["model"], "model", None, None
        if ticks is not None and d >= TICK0:
            p = ticks.first(inst, side, t + 5_000, t + W * 60_000)
            if p is not None:
                Fp = p["index"] * st["F"] / S
                usd = p["price"] * Fp
                px = usd - st["delta"] * (Fp - st["F"])          # delta-adjusted to the decision time
                kind, lag, cross = "print", (p["ts"] - t) / 60_000, side * (p["price"] - p["mark"]) * p["index"] / S * 1e4
        out[name], out[name + "_kind"] = px, kind
        if name == "hier":
            out["lag_min"], out["cross_bp"] = lag, cross
    return out


def fee(S: float, px: float) -> float:
    return C.option_fee(S, px)


# ====================================================================== held-to-expiry tranche engine
def tranche(ctx: Ctx3, ticks: Ticks | None, marks: Marks | None, legs: list[dict], d: date, H: int, sizing, hedge: str | None = None,
            exe: str = "MCHASE", mark_off: int = 8, t0: int | None = None) -> dict | None:
    """legs: [{cp, K, e, w}] (w relative quantity, + long; all legs share one expiry e). sizing(legs_with_state, S0) -> scale
    (multiplies w into quantities q in coins). hedge: None or 'BAND10' / 'D24' (hourly perp hedge at entry IVs, exe 'MCHASE' /
    'TAKER'). Daily P&L booked to day_of(t, mark_off) windows; option marks on the PIT smile at each mark_off boundary.
    Returns totals per execution mode, components, daily dicts {date: USD} for the common part and the entry-day costs per mode."""
    t0 = ms_of(d, H) if t0 is None else t0
    S0 = ctx.S_at(t0)
    if S0 is None:
        return None
    surf = ctx.surface_for(d, H) if t0 == ms_of(d, H) else (ctx.latest_surface(t0) or ({}, 0))[0]
    if not surf:
        return None
    e = legs[0]["e"]
    if e not in surf or e > LAST_EXPIRY:
        return None
    t_exit = ms_of(e, 8)
    nh = int((t_exit - t0) // H_MS)
    if nh < 1:
        return None
    for lg in legs:
        st = leg_state(surf[lg["e"]], S0, lg["K"], t0, lg["e"], lg["cp"])
        if not (np.isfinite(st["sig"]) and st["mid"] > 0):
            return None
        lg.update(sig0=st["sig"], F0=st["F"], tau0=st["tau"], mid0=st["mid"], delta0=st["delta"], gamma0=st["gamma"], vega0=st["vega"], st=st)
    scale = sizing(legs, S0)
    if not (scale is not None and np.isfinite(scale) and scale > 0):
        return None
    ST = ctx.settle(e)
    S = ctx.path(t0, nh) if hedge else None
    if ST is None or (hedge and S is None):
        return None
    cost = dict.fromkeys(MODES, 0.0)
    kinds, crosses, lags, msrc = [], [], [], []
    payoff = dfee = mid_cash = 0.0
    for lg in legs:
        q = lg["w"] * scale
        lg["q"] = q
        side = 1 if q > 0 else -1
        f = fills(ctx, ticks, marks, lg["e"], lg["K"], lg["cp"], side, t0, lg["st"], S0)
        lg["fill"] = f
        mid_cash += q * f["mid"]
        for m in MODES:
            px = f[m]
            cost[m] += q * (px - f["mid"]) + abs(q) * fee(S0, px)
        kinds.append(f["hier_kind"])
        msrc.append(f["msrc"])
        if f["cross_bp"] is not None:
            crosses.append(f["cross_bp"])
            lags.append(f["lag_min"])
        iv_ = max(ST - lg["K"], 0.0) if lg["cp"] == "C" else max(lg["K"] - ST, 0.0)
        payoff += q * iv_
        dfee += abs(q) * C.delivery_fee(ST, iv_)
    # daily marks of the option book (mid, PIT smile at each boundary)
    first_b = ms_of(day_of(t0, mark_off) + timedelta(days=1), mark_off)
    bounds = list(range(first_b, t_exit, DAY_MS))
    vals, sig_prev = [], [lg["sig0"] for lg in legs]
    for tb in bounds:
        Sb = ctx.S_at(tb)
        if Sb is None:
            Sb = ticks.index_at(tb) if ticks is not None else None
        if Sb is None:
            vals.append(vals[-1] if vals else mid_cash)
            continue
        v = 0.0
        for i, lg in enumerate(legs):
            sg = _mark_sig(ctx, lg, tb, Sb, sig_prev[i], mark_off)
            sig_prev[i] = sg
            tau = (ms_of(lg["e"], 8) - tb) / YR_MS
            b_ann = math.log(lg["F0"] / S0) / lg["tau0"] if lg["tau0"] > 0 else 0.0
            v += lg["q"] * C.b76(Sb * math.exp(b_ann * tau), lg["K"], sg, tau, lg["cp"])
        vals.append(v)
    path_v = [mid_cash] + vals + [payoff]
    path_t = [t0] + bounds + [t_exit]
    daily: dict = {}
    for j in range(len(path_t) - 1):
        dd = day_of(path_t[j], mark_off)
        daily[dd] = daily.get(dd, 0.0) + (path_v[j + 1] - path_v[j])
    d_last = day_of(t_exit - 1, mark_off)
    daily[d_last] = daily.get(d_last, 0.0) - dfee
    hpnl = hcost = fund = 0.0
    if hedge:
        dl = np.zeros(nh)
        gm = np.zeros(nh)
        for lg in legs:
            a, b_ = K1.leg_greeks(S[:nh], lg["K"], lg["sig0"], (ms_of(lg["e"], 8) - t0) / H_MS, lg["cp"])
            dl += lg["q"] * a
            gm += lg["q"] * b_
        q_ref = max(abs(lg["q"]) for lg in legs)
        iv_ref = float(np.mean([lg["sig0"] for lg in legs]))
        fb, fs = ctx.flags(t0, nh + 1) if exe != "TAKER" else (None, None)
        hd = B.hedge_arrays(S, dl, gm, iv_ref, q_ref, ctx.coin, hedge, exe, fb, fs)
        fu = B.funding_hourly(hd["pos"], S, t0, ctx.f_ms, ctx.f_rate, nh)
        hrs = t0 + np.arange(nh, dtype=np.int64) * H_MS
        net_h = hd["pnl"] - hd["cost"] - fu
        for tt, v in zip(hrs, net_h, strict=True):
            dd = day_of(int(tt), mark_off)
            daily[dd] = daily.get(dd, 0.0) + float(v)
        hpnl, hcost, fund = float(hd["pnl"].sum()), float(hd["cost"].sum()), float(fu.sum())
    gross_mid = payoff - mid_cash + hpnl
    common = gross_mid - dfee - hcost - fund
    d_in = day_of(t0, mark_off)
    return {"entry": d, "t0": t0, "exit_ms": t_exit, "expiry": e, "S0": S0, "ST": ST, "scale": scale, "nh": nh,
            "gross_mid": gross_mid, "opt_mid": payoff - mid_cash, "hedge_pnl": hpnl, "hedge_cost": hcost, "funding": fund, "dfee": dfee,
            **{f"net_{m}": common - cost[m] for m in MODES}, **{f"cost_{m}": cost[m] for m in MODES},
            "n_legs": len(legs), "n_print": sum(k == "print" for k in kinds), "n_own_mark": sum(s == "own" for s in msrc),
            "cross_bp_med": float(np.median(crosses)) if crosses else None, "lag_med": float(np.median(lags)) if lags else None,
            "vega_book": float(sum(abs(lg["q"]) * lg["vega0"] for lg in legs)), "debit_mid": mid_cash,
            "long_mid": float(sum(lg["q"] * lg["fill"]["mid"] for lg in legs if lg["q"] > 0)),
            "legs": [(lg["cp"], lg["K"], lg["e"], lg["q"], lg["sig0"], lg["fill"]["hier_kind"]) for lg in legs],
            "_daily": daily, "_d_in": d_in}


def _mark_sig(ctx: Ctx3, lg: dict, tb: int, Sb: float, prev: float, mark_off: int) -> float:
    if mark_off == 8:
        db = datetime.fromtimestamp(tb / 1000, UTC).date()
        sm = ctx.surface_for(db, 8) or {}
    else:
        ls = ctx.latest_surface(tb)
        sm = ls[0] if ls else {}
    if lg["e"] in sm:
        v = float(B.leg_iv(sm[lg["e"]], Sb, lg["K"], tb, lg["e"])[0])
        if np.isfinite(v) and v > 0:
            return v
    return prev


def daily_frame(rows: list[dict], mode: str, key: str = "book") -> dict:
    """Sum of tranche daily USD by day for one execution mode: common daily + the mode's entry cost on the entry day."""
    out: dict = {}
    for r in rows:
        for dd, v in r["_daily"].items():
            out[dd] = out.get(dd, 0.0) + v
        out[r["_d_in"]] = out.get(r["_d_in"], 0.0) - r[f"cost_{mode}"]
    return out


def to_weekly(daily: dict, start: date, end: date) -> tuple[np.ndarray, list[date]]:
    """Weekly sums (weeks ending Friday 08:00 windows: Fri..Thu book days) of a {date: value} map over [start, end]."""
    from ai_trader.research.optw2.stats import week_of

    wk: dict = {}
    d = start
    while d <= end:
        w = week_of(d)
        wk[w] = wk.get(w, 0.0) + daily.get(d, 0.0)
        d += timedelta(days=1)
    ws = sorted(wk)
    return np.array([wk[w] for w in ws]), ws


# ====================================================================== section-3a book test vs Book v1c
def v1c_series() -> dict:
    import pandas as pd

    v = pd.read_parquet(ROOT / "data" / "research" / "bookv1" / "book_daily_v1c.parquet")
    return {d.date(): float(x) for d, x in v["v1c"].items()}


def book_test(stream: dict, start: date, end: date | None = None, volscale: bool = False, wf: bool = True) -> dict:
    """v1c + gate x stream (stream: {date: fraction of capital}); half-yearly walk-forward 3a gate on the stream's own weekly NW
    test (data before the half-year, >= 26 weeks, mean > 0 and p < 0.15). Correlations overall / v1c drawdown days / lower tail."""
    from ai_trader.research.optw2 import stats as ST

    bmap = v1c_series()
    end = min(end or max(bmap), max(bmap))
    days = [start + timedelta(days=i) for i in range((end - start).days + 1)]
    days = [d for d in days if d in bmap]
    r = np.array([stream.get(d, 0.0) for d in days])
    b = np.array([bmap[d] for d in days])
    z = ST.vol_scale(r) / 3.0 if volscale else r
    wk: dict = {}
    for d, x in zip(days, r, strict=True):
        wk[ST.week_of(d)] = wk.get(ST.week_of(d), 0.0) + x
    weeks = sorted(wk)
    wv = np.array([wk[w] for w in weeks])
    gates, gate = {}, np.zeros(len(days), bool)
    for i, d in enumerate(days):
        g0 = date(d.year, 1 if d.month < 7 else 7, 1)
        if g0 not in gates:
            x = wv[np.array([w < g0 for w in weeks])]
            if len(x) >= 26 and np.std(x) > 0:
                rr = ST.nw_mean(x, 4)
                gates[g0] = bool(rr["mean"] > 0 and ST.p_one(rr["t"]) < 0.15)
            else:
                gates[g0] = False
        gate[i] = gates[g0] if wf else True
    bp = b + np.where(gate, z, 0.0)
    bs = b + z
    eq = np.cumprod(1 + b)
    ddn = eq / np.maximum.accumulate(eq) - 1 < -0.02
    lo = b <= np.quantile(b, 0.10)

    def cc(m):
        return float(np.corrcoef(r[m], b[m])[0, 1]) if m.sum() > 30 and np.std(r[m]) > 0 else None

    rec = {"n_days": len(days), "gates": {str(k): v for k, v in gates.items()}, "corr": cc(np.ones(len(r), bool)), "corr_dd_days": cc(ddn),
           "corr_lower_tail": cc(lo), "share_dd_days": float(ddn.mean()), "stream_ann_ret": float(r.mean() * 365)}
    for s, m in (("IS", np.array([d < CUT for d in days])), ("HO", np.array([d >= CUT for d in days]))):
        if m.sum() < 60:
            continue
        rec[s] = {"wf": ST.boot_delta(b[m], bp[m]), "static": ST.boot_delta(b[m], bs[m]), "sharpe_v1c": ST.sharpe_d(b[m]),
                  "sharpe_wf": ST.sharpe_d(bp[m]), "sharpe_static": ST.sharpe_d(bs[m]), "maxdd_v1c": max_dd_comp(b[m]),
                  "maxdd_static": max_dd_comp(bs[m]), "on_share": float(gate[m].mean()), "stream_ret": float(r[m].mean() * 365),
                  "corr": float(np.corrcoef(r[m], b[m])[0, 1]) if np.std(r[m]) > 0 else None}
    return rec


def max_dd_comp(x: np.ndarray) -> float:
    eq = np.cumprod(1 + np.nan_to_num(np.asarray(x, float)))
    return float(np.min(eq / np.maximum.accumulate(eq) - 1)) if len(eq) else float("nan")
