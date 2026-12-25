"""OPTW2 section C: greek-isolated, delta-hedged option books (block OPTW2; families G, V, R, W).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.optw2.books COIN [FAMILY ...]
      -> data/research/optw2/books/<coin>_<family>_tranches.parquet  (one row per simulated tranche x hedge variant)
         data/research/optw2/books/<coin>_<family>_daily.parquet     (tranche daily contributions, USD)

Every tranche: legs chosen on the H:00 surface (svi_v2 per expiry fit on S(D, H-1)), mid from the smile, entry at mid +/- the
rolling cost-model half-spread (tick-rounded against us) plus fees, stress-sized (worst of 12 gap x IV scenarios = 2 % of CAP),
continuous quantities (diary 2026-12-25 clarification), delta-hedged hourly on the perp at the legs' entry IVs, funding paid on
the hedge, legs marked daily at 08:00 on that day's surface, settled at expiry vs the perp open or closed at mark +/- half.
Daily window [D 08:00, D+1 08:00) -> date D. Research / paper only; no network.
"""

from __future__ import annotations

import math
import sys
import time
from datetime import UTC, date, datetime, timedelta
from statistics import NormalDist

import numpy as np
import polars as pl

from ai_trader.research import optx_core as C
from ai_trader.research.optw1 import core as K1
from ai_trader.research.optw2 import cost as CO
from ai_trader.research.optw2 import data as DA
from ai_trader.research.optw2 import surface as SF

OUT = SF.OUT / "books"
CAP = 250_000.0
H_MS, DAY_MS = 3_600_000, 86_400_000
YR_MS = 365.0 * DAY_MS
STRESS_BUDGET = 0.02
GAPS = (-0.30, -0.15, 0.15, 0.30)
IVM = (0.7, 1.0, 1.5)
HEDGES = [(s, e) for s in ("D24", "BAND10", "BAND25", "GAM2") for e in ("TAKER", "MCHASE")]
HEAD_HEDGE = ("BAND10", "MCHASE")
FIRST_FRI = {"BTC": date(2021, 1, 8), "ETH": date(2024, 11, 29)}
LAST_FRI = {"BTC": date(2026, 11, 27), "ETH": date(2026, 12, 11)}
ND = NormalDist()


def ms_of(d: date, h: int = 8) -> int:
    return int(datetime(d.year, d.month, d.day, tzinfo=UTC).timestamp() * 1000) + h * H_MS


def day_of(t: int) -> date:
    """Date of the P&L window containing t (windows start at 08:00 UTC)."""
    return datetime.fromtimestamp((t - 8 * H_MS) / 1000, UTC).date()


def fridays(c: str) -> list[date]:
    d, out = FIRST_FRI[c], []
    while d <= LAST_FRI[c]:
        out.append(d)
        d += timedelta(days=7)
    return out


# ====================================================================== context
class Ctx:
    def __init__(self, coin: str):
        from ai_trader.research.optw1.build import Coin

        self.coin = coin
        c = Coin(coin, None, [0.0, 0.0, 0.0, 0.0])
        self.ms, self.op = c.ms, c.op
        self.f_ms, self.f_rate = c.f_ms, c.f_rate
        self._c = c
        self.rv = DA.RV(coin)
        self.fc = DA.Forecast(coin)
        sm = SF.load_smiles(coin)
        self.surf: dict = {}
        for r in sm.iter_rows(named=True):
            self.surf.setdefault((r["day"], r["hh"]), {})[r["expiry"]] = r
        self._keys_by_day: dict = {}
        for k in self.surf:
            self._keys_by_day.setdefault(k[0], []).append(k)
        self._sf_cache: dict = {}
        rw = SF.load_rows(coin, hours=(7,), usable_only=False, columns=["day", "expiry", "strike", "cp", "iv_mark", "usable"])
        self.strikes: dict = {}
        for (d, e), g in rw.group_by(["day", "expiry"]):
            self.strikes[(d, e)] = np.sort(g["strike"].unique().to_numpy())
        u = rw.filter(pl.col("usable"))
        self.own: dict = {}
        for r in u.select("day", "expiry", "strike", "cp", "iv_mark").iter_rows():
            self.own[(r[0], r[1], r[2], r[3])] = r[4]

    def S_at(self, t: int) -> float | None:
        j = int(np.searchsorted(self.ms, t))
        return float(self.op[j]) if j < len(self.ms) and self.ms[j] == t else None

    def path(self, t0: int, nh: int) -> np.ndarray | None:
        j0 = int(np.searchsorted(self.ms, t0))
        j1 = j0 + nh + 1
        if j1 >= len(self.ms) or self.ms[j0] != t0 or self.ms[j1] != t0 + (nh + 1) * H_MS:
            return None
        return self.op[j0: j1 + 1].astype(float)

    def flags(self, t0: int, n: int):
        return self._c.flags(t0, n)

    def surface_for(self, d: date, H: int) -> dict | None:
        """Smiles usable at D H:00: the fit on S(D, H-1) (H = 0 -> the previous day's hour 23) per expiry, and for expiries
        without a fit there, the latest earlier stored fit of that expiry whose snapshot ended within the previous 24 h
        (point in time; operational clarification 3, diary 2026-12-25)."""
        t = ms_of(d, H)
        if (d, H) not in self._sf_cache:
            out: dict = {}
            for back in (1, 0):
                dd = d - timedelta(days=back)
                for hh in sorted(h for (x, h) in self._keys_by_day.get(dd, ()) if x == dd):
                    end = ms_of(dd, hh + 1)
                    if t - 24 * H_MS <= end <= t:
                        out.update(self.surf[(dd, hh)])
            self._sf_cache[(d, H)] = out or None
        return self._sf_cache[(d, H)]


# ====================================================================== leg pricing
def exp_ms(e: date) -> int:
    return ms_of(e, 8)


def leg_iv(sr: dict, S: float, K: float, t: int, e: date) -> tuple[float, float, float]:
    """(sigma, F, tau) for strike K of expiry e at time t on smile row sr (sticky moneyness; basis scaled with tau)."""
    tau = (exp_ms(e) - t) / YR_MS
    b_ann = sr["basis"] / max(sr["tau"], 1e-6)
    F = S * math.exp(b_ann * tau)
    sig = float(SF.smile_iv(sr, math.log(K / F)))
    return sig, F, tau


def listed(ctx: Ctx, d: date, e: date, S: float) -> np.ndarray:
    k = ctx.strikes.get((d, e))
    if k is None or len(k) < 3:
        k = ctx.strikes.get((d - timedelta(days=1), e))
    if k is None or len(k) < 3:
        st = C.strike_step(ctx.coin, S)
        k = np.arange(max(st, (S * 0.5) // st * st), S * 1.6, st)
    return k


def strike_delta(ctx: Ctx, sr: dict, d: date, e: date, S: float, t: int, delta: float, cp: str) -> float:
    """Listed strike nearest the forward-delta target (call delta > 0, put delta < 0) at the smile IV (fixed point)."""
    sig, F, tau = leg_iv(sr, S, S, t, e)
    Kt = F
    for _ in range(6):
        d1 = ND.inv_cdf(delta if cp == "C" else delta + 1.0)
        Kt = F * math.exp(-d1 * sig * math.sqrt(tau) + 0.5 * sig * sig * tau)
        sig, F, tau = leg_iv(sr, S, Kt, t, e)
    ks = listed(ctx, d, e, S)
    ks = ks[ks > F] if cp == "C" else ks[ks < F]
    if len(ks) == 0:                       # no traded strike on that side in the snapshot: the standard strike grid
        st = C.strike_step(ctx.coin, S)
        g = np.arange(max(st, (S * 0.3) // st * st), S * 2.0, st)
        ks = g[g > F] if cp == "C" else g[g < F]
    return float(ks[np.argmin(np.abs(ks - Kt))])


def strike_atm(ctx: Ctx, sr: dict, d: date, e: date, S: float, t: int) -> float:
    _, F, _ = leg_iv(sr, S, S, t, e)
    ks = listed(ctx, d, e, S)
    return float(ks[np.argmin(np.abs(ks - F))])


def pick_expiry(surf: dict, t: int, target: float, lo: float, hi: float) -> date | None:
    best, bd = None, 1e9
    for e in surf:
        dd = (exp_ms(e) - t) / DAY_MS
        if lo <= dd <= hi and abs(dd - target) < bd:
            best, bd = e, abs(dd - target)
    return best


def tenor_metric(surf: dict, S: float, t: int, T: float) -> tuple[float, float, float]:
    """(sigma_p25, sigma_atm, sigma_c25) at tenor T days by total-variance interpolation between the bracketing fitted
    expiries (flat outside); delta strikes by fixed point on each expiry's smile."""
    pts = []
    for e, sr in surf.items():
        dd = (exp_ms(e) - t) / DAY_MS
        if dd < 0.9:
            continue
        sa, F, tau = leg_iv(sr, S, S, t, e)
        sa = float(SF.smile_iv(sr, 0.0))
        out = [sa]
        for dl, cp in ((-0.25, "P"), (0.25, "C")):
            sig = sa
            for _ in range(5):
                d1 = ND.inv_cdf(dl if cp == "C" else dl + 1.0)
                k = -d1 * sig * math.sqrt(tau) + 0.5 * sig * sig * tau
                sig = float(SF.smile_iv(sr, k))
            out.append(sig)
        pts.append((dd, out[1], out[0], out[2]))
    if not pts:
        return (float("nan"),) * 3
    pts.sort()
    ds = np.array([p[0] for p in pts])
    v = np.array([p[1:] for p in pts])
    if T <= ds[0]:
        return tuple(float(x) for x in v[0])
    if T >= ds[-1]:
        return tuple(float(x) for x in v[-1])
    j = int(np.searchsorted(ds, T))
    w = (T - ds[j - 1]) / (ds[j] - ds[j - 1])
    tv = (1 - w) * v[j - 1] ** 2 * ds[j - 1] + w * v[j] ** 2 * ds[j]
    return tuple(float(x) for x in np.sqrt(tv / T))


# ====================================================================== specs
def spec_legs(ctx: Ctx, fam: str, spec: str, d: date, H: int, S: float, t: int) -> list[dict] | None:
    """Unit legs {cp, K, e, w} (w = relative quantity before the greek ratio rules; sign = +1 long) for a spec."""
    surf = ctx.surface_for(d, H)
    if not surf:
        return None
    if fam == "S35" or (fam in ("R", "W") and spec.startswith("35")):
        e = pick_expiry(surf, t, 35, 28, 49)
    elif fam in ("R", "W") and spec.startswith("7"):
        e = pick_expiry(surf, t, 7, 5, 9)
    else:
        e = None
    if fam == "S35":
        if e is None:
            return None
        sr = surf[e]
        if spec == "straddle":
            k = strike_atm(ctx, sr, d, e, S, t)
            return [{"cp": "C", "K": k, "e": e, "w": -1.0}, {"cp": "P", "K": k, "e": e, "w": -1.0}]
        if spec in ("strangle25", "strangle10"):
            dl = 0.25 if spec == "strangle25" else 0.10
            return [{"cp": "C", "K": strike_delta(ctx, sr, d, e, S, t, dl, "C"), "e": e, "w": -1.0},
                    {"cp": "P", "K": strike_delta(ctx, sr, d, e, S, t, -dl, "P"), "e": e, "w": -1.0}]
        if spec == "ladder":
            legs = []
            for dl in (0.10, 0.15, 0.20, 0.25):
                legs.append({"cp": "C", "K": strike_delta(ctx, sr, d, e, S, t, dl, "C"), "e": e, "w": -1.0, "eqvega": True})
                legs.append({"cp": "P", "K": strike_delta(ctx, sr, d, e, S, t, -dl, "P"), "e": e, "w": -1.0, "eqvega": True})
            return legs
    if fam in ("G", "V"):
        ef = pick_expiry(surf, t, 7, 5, 9)
        eb = pick_expiry(surf, t, 30, 21, 45) if spec == "b30" else pick_expiry(surf, t, 60, 45, 90)
        if ef is None or eb is None or ef == eb:
            return None
        kf, kb = strike_atm(ctx, surf[ef], d, ef, S, t), strike_atm(ctx, surf[eb], d, eb, S, t)
        return [{"cp": "C", "K": kf, "e": ef, "w": 1.0, "role": "front"}, {"cp": "P", "K": kf, "e": ef, "w": 1.0, "role": "front"},
                {"cp": "C", "K": kb, "e": eb, "w": 1.0, "role": "back"}, {"cp": "P", "K": kb, "e": eb, "w": 1.0, "role": "back"}]
    if fam in ("R", "W"):
        if e is None:
            return None
        sr = surf[e]
        kc = strike_delta(ctx, sr, d, e, S, t, 0.25, "C")
        kp = strike_delta(ctx, sr, d, e, S, t, -0.25, "P")
        if fam == "R":
            return [{"cp": "C", "K": kc, "e": e, "w": 1.0, "role": "call"}, {"cp": "P", "K": kp, "e": e, "w": -1.0, "role": "put"}]
        ka = strike_atm(ctx, sr, d, e, S, t)
        return [{"cp": "C", "K": kc, "e": e, "w": 1.0, "role": "wing"}, {"cp": "P", "K": kp, "e": e, "w": 1.0, "role": "wing"},
                {"cp": "C", "K": ka, "e": e, "w": -1.0, "role": "body"}, {"cp": "P", "K": ka, "e": e, "w": -1.0, "role": "body"}]
    return None


def price_entry(ctx: Ctx, legs: list[dict], d: date, H: int, S: float, t: int, fam: str) -> list[dict] | None:
    surf = ctx.surface_for(d, H)
    for lg in legs:
        if not np.isfinite(lg["K"]):
            return None
        sr = surf[lg["e"]]
        sig, F, tau = leg_iv(sr, S, lg["K"], t, lg["e"])
        if not (np.isfinite(sig) and tau > 0):
            return None
        sgn = 1.0 if lg["cp"] == "C" else -1.0
        from ai_trader.research.opx_surface import b76

        px, dl, gm, vg = (float(np.asarray(x)) for x in b76(F, lg["K"], tau, sig, sgn))
        lg.update(sig0=sig, F0=F, tau0=tau, mid0=px, delta0=dl, gamma0=gm, vega0=vg,
                  half0=CO.half(ctx.coin, d, px, S, lg["K"], F, tau * 365, sig, H))
    # greek ratio rules
    if fam == "S35" and any(lg.get("eqvega") for lg in legs):
        for lg in legs:
            lg["w"] = -1.0 / max(lg["vega0"], 1e-9) * legs[0]["vega0"]
    if fam == "G":       # back vega-neutralises the front: q_b = -q_f Vega_f / Vega_b  (w: front +1 = long gamma)
        vf = sum(lg["vega0"] for lg in legs if lg["role"] == "front")
        vb = sum(lg["vega0"] for lg in legs if lg["role"] == "back")
        for lg in legs:
            lg["w"] = 1.0 if lg["role"] == "front" else -vf / vb
    if fam == "V":       # front gamma-neutralises the back: q_f = -q_b Gamma_b / Gamma_f  (w: back +1 = long vega)
        gf = sum(lg["gamma0"] for lg in legs if lg["role"] == "front")
        gb = sum(lg["gamma0"] for lg in legs if lg["role"] == "back")
        for lg in legs:
            lg["w"] = 1.0 if lg["role"] == "back" else -gb / gf
    if fam == "R":
        vc = [lg for lg in legs if lg["role"] == "call"][0]["vega0"]
        vp = [lg for lg in legs if lg["role"] == "put"][0]["vega0"]
        for lg in legs:
            lg["w"] = 1.0 if lg["role"] == "call" else -vc / vp
    if fam == "W":
        vw = sum(lg["vega0"] for lg in legs if lg["role"] == "wing")
        vb = sum(lg["vega0"] for lg in legs if lg["role"] == "body")
        for lg in legs:
            lg["w"] = 1.0 if lg["role"] == "wing" else -vw / vb
    return legs


def stress_unit_loss(legs: list[dict], S: float) -> float:
    """Worst instantaneous loss (USD, per unit w) over the 12 scenarios with the entry hedge."""
    v0 = sum(lg["w"] * lg["mid0"] for lg in legs)
    h0 = -sum(lg["w"] * lg["delta0"] for lg in legs)
    worst = 0.0
    for g in GAPS:
        for m in IVM:
            v1 = 0.0
            for lg in legs:
                v1 += lg["w"] * C.b76(lg["F0"] * (1 + g), lg["K"], lg["sig0"] * m, max(lg["tau0"] - 1 / 8760, 1e-6), lg["cp"])
            worst = min(worst, v1 - v0 + h0 * S * g)
    return -worst


# ====================================================================== hedge (per-hour arrays)
def hedge_arrays(S: np.ndarray, dl: np.ndarray, gm: np.ndarray, iv_ref: float, q_ref: float, coin: str, scheme: str, exe: str,
                 fb, fs) -> dict:
    """As optw1.core.hedge (same schemes / executions) but returning per-hour hedge P&L and cost arrays (length nh + 1: the
    last slot holds a chased final unwind)."""
    nh = len(dl)
    pnl = np.zeros(nh + 1)
    cost = np.zeros(nh + 1)
    pos = np.zeros(nh + 1)
    h, pend = 0.0, None
    n_tr = n_mk = n_ch = 0
    step = C.HEDGE_STEP[coin]
    tk, mk = K1.TAKER, K1.MAKER
    band_c = int(scheme[4:]) / 100.0 * q_ref if scheme.startswith("BAND") else 0.0
    kg = float(scheme[3:]) if scheme.startswith("GAM") else 0.0
    for k in range(nh):
        Sk = S[k]
        if pend is not None:
            cost[k] += tk * Sk * abs(pend - h)
            h, pend = pend, None
            n_ch += 1
        tgt = C.hedge_round(-dl[k], coin)
        if scheme == "D24":
            check = k % 24 == 0
        else:
            band = band_c if scheme.startswith("BAND") else kg * abs(gm[k]) * Sk * iv_ref * math.sqrt(1.0 / 8760)
            check = (k == 0) or abs(-dl[k] - h) > max(band, step)
        if check and abs(tgt - h) >= step / 2:
            dq = tgt - h
            if exe == "TAKER":
                cost[k] += tk * Sk * abs(dq)
                h = tgt
                n_tr += 1
            else:
                fill = (fb is not None and bool(fb[k])) if dq > 0 else (fs is not None and bool(fs[k]))
                if fill:
                    cost[k] += mk * Sk * abs(dq)
                    h = tgt
                    n_tr += 1
                    n_mk += 1
                else:
                    pend = tgt
                    n_tr += 1
        pos[k] = h
        pnl[k] = h * (S[k + 1] - S[k])
    if pend is not None:
        cost[nh - 1] += tk * S[nh] * abs(pend - h)
        h = pend
        n_ch += 1
    if abs(h) > 0:
        if exe == "TAKER":
            cost[nh - 1] += tk * S[nh] * abs(h)
        else:
            fill = (fb is not None and bool(fb[nh])) if -h > 0 else (fs is not None and bool(fs[nh]))
            if fill:
                cost[nh - 1] += mk * S[nh] * abs(h)
                n_mk += 1
            else:
                pos[nh] = h
                pnl[nh - 1] += h * (S[nh + 1] - S[nh])
                cost[nh - 1] += tk * S[nh + 1] * abs(h)
                n_ch += 1
    return {"pnl": pnl[:nh], "cost": cost[:nh], "pos": pos, "n_trades": n_tr, "n_maker": n_mk, "n_chase": n_ch}


def funding_hourly(pos: np.ndarray, S: np.ndarray, t0: int, f_ms: np.ndarray, f_rate: np.ndarray, nh: int) -> np.ndarray:
    out = np.zeros(nh)
    lo, hi = np.searchsorted(f_ms, [t0 + 1, t0 + nh * H_MS + 1])
    for tm, rt in zip(f_ms[lo:hi], f_rate[lo:hi], strict=True):
        j = int((tm - t0) // H_MS)
        k = max(min(j - (1 if (tm - t0) % H_MS == 0 else 0), nh - 1), 0)
        out[k] += pos[k] * S[min(k + 1, len(S) - 1)] * rt
    return out


# ====================================================================== one tranche
def mark_leg(ctx: Ctx, lg: dict, tb: int, Sb: float, prev_sig: float) -> float:
    db = datetime.fromtimestamp(tb / 1000, UTC).date()
    sm = ctx.surface_for(db, 8) or {}
    if lg["e"] in sm:
        return float(leg_iv(sm[lg["e"]], Sb, lg["K"], tb, lg["e"])[0])
    v = ctx.own.get((db, lg["e"], lg["K"], lg["cp"]))
    return float(v) if v is not None and np.isfinite(v) else prev_sig


def tranche(ctx: Ctx, fam: str, spec: str, d: date, H: int, exit_kind: str, hedges: list[tuple[str, str]],
            dirs: tuple[int, ...]) -> list[dict] | None:
    """Simulate one tranche for each direction x hedge variant. exit_kind: 'expiry' (all legs held to the latest expiry;
    used where every leg shares one expiry), 'front' (exit at the shortest expiry; later legs closed), 'week' (exit at
    entry + 7 d, legs closed)."""
    t0 = ms_of(d, H)
    S0 = ctx.S_at(t0)
    if S0 is None:
        return None
    legs = spec_legs(ctx, fam, spec, d, H, S0, t0)
    if not legs:
        return None
    legs = price_entry(ctx, legs, d, H, S0, t0, fam)
    if not legs:
        return None
    if exit_kind == "expiry":
        t_exit = max(exp_ms(lg["e"]) for lg in legs)
    elif exit_kind == "front":
        t_exit = min(exp_ms(lg["e"]) for lg in legs)
    else:
        t_exit = ms_of(d + timedelta(days=7), 8)
    nh = int((t_exit - t0) // H_MS)
    S = ctx.path(t0, nh)
    if S is None or nh < 12:
        return None
    L1 = max(stress_unit_loss(legs, S0), stress_unit_loss([{**lg, "w": -lg["w"]} for lg in legs], S0))   # direction-symmetric
    if not (np.isfinite(L1) and L1 > 0):
        return None
    scale = STRESS_BUDGET * CAP / L1
    for lg in legs:
        lg["q1"] = lg["w"] * scale                     # direction +1 quantities
        lg["exp_h"] = (exp_ms(lg["e"]) - t0) / H_MS
    # option marks at the daily 08:00 boundaries and the exit
    bounds = [b for b in range(ms_of(day_of(t0) + timedelta(days=1), 8), t_exit, DAY_MS)]
    vals = []                                          # per boundary: per-leg mid value per unit
    sig_prev = [lg["sig0"] for lg in legs]
    for tb in bounds:
        Sb = ctx.S_at(tb)
        if Sb is None:
            return None
        row = []
        for i, lg in enumerate(legs):
            sg = mark_leg(ctx, lg, tb, Sb, sig_prev[i])
            sig_prev[i] = sg
            tau = (exp_ms(lg["e"]) - tb) / YR_MS
            b_ann = math.log(lg["F0"] / S0) / lg["tau0"] if lg["tau0"] > 0 else 0.0
            row.append(C.b76(Sb * math.exp(b_ann * tau), lg["K"], sg, tau, lg["cp"]))
        vals.append(row)
    ST = float(S[nh])
    exit_vals, exit_half, exit_sig, settle = [], [], [], []
    for i, lg in enumerate(legs):
        if exp_ms(lg["e"]) <= t_exit:
            iv_ = max(ST - lg["K"], 0.0) if lg["cp"] == "C" else max(lg["K"] - ST, 0.0)
            exit_vals.append(iv_)
            exit_half.append(0.0)
            exit_sig.append(float("nan"))
            settle.append(True)
        else:
            sg = mark_leg(ctx, lg, t_exit, ST, sig_prev[i])
            tau = (exp_ms(lg["e"]) - t_exit) / YR_MS
            b_ann = math.log(lg["F0"] / S0) / lg["tau0"]
            F = ST * math.exp(b_ann * tau)
            mid = C.b76(F, lg["K"], sg, tau, lg["cp"])
            exit_vals.append(mid)
            exit_half.append(CO.half(ctx.coin, day_of(t_exit) + timedelta(days=1), mid, ST, lg["K"], F, tau * 365, sg, 8))
            exit_sig.append(sg)
            settle.append(False)
    rvp = ctx.rv.path(t0, nh)
    lr2 = np.diff(np.log(S[: nh + 1])) ** 2
    n_rv_missing = int(np.sum(~np.isfinite(rvp)))
    rvp = np.where(np.isfinite(rvp), rvp, lr2)
    dt = 1.0 / 8760.0
    # greeks over the path at entry IV (unit q1 = direction +1)
    dl1 = np.zeros(nh)
    gm1 = np.zeros(nh)
    gv1 = np.zeros(nh)
    for lg in legs:
        dlt, gmm = K1.leg_greeks(S[:nh], lg["K"], lg["sig0"], lg["exp_h"], lg["cp"])
        dl1 += lg["q1"] * dlt
        gm1 += lg["q1"] * gmm
        gv1 += -lg["q1"] * 0.5 * gmm * S[:nh] ** 2 * (lg["sig0"] ** 2 * dt - rvp)
    # vega P&L of legs closed before expiry
    vg1 = 0.0
    for i, lg in enumerate(legs):
        if not settle[i]:
            tau = (exp_ms(lg["e"]) - t_exit) / YR_MS
            vg1 += lg["q1"] * C.b76_vega(ST, lg["K"], lg["sig0"], tau) * (exit_sig[i] - lg["sig0"])
    # option value path per unit q1 (mid): entry, boundaries, exit
    v_entry = sum(lg["q1"] * lg["mid0"] for lg in legs)
    v_b = [sum(lg["q1"] * r[i] for i, lg in enumerate(legs)) for r in vals]
    v_exit = sum(lg["q1"] * exit_vals[i] for i, lg in enumerate(legs))
    path_v = [v_entry] + v_b + [v_exit]
    path_t = [t0] + bounds + [t_exit]
    q_ref = max(abs(lg["q1"]) for lg in legs)
    iv_ref = float(np.mean([lg["sig0"] for lg in legs]))
    vega_book = sum(abs(lg["q1"]) * lg["vega0"] for lg in legs)
    out = []
    for sd in dirs:
        # option costs for this direction
        opt_tk, opt_mk, fees = 0.0, 0.0, 0.0
        for i, lg in enumerate(legs):
            q = sd * lg["q1"]
            side = 1 if q > 0 else -1                             # +1 buy at entry
            px = C.round_px(lg["mid0"] + side * lg["half0"], S0, "buy" if side > 0 else "sell")
            opt_tk += abs(q) * abs(px - lg["mid0"])
            p = fill_p(lg["tau0"] * 365, abs(lg["delta0"]), "buy" if side > 0 else "sell")
            opt_mk += abs(q) * (1 - 2 * p) * lg["half0"]
            fees += abs(q) * C.option_fee(S0, px)
            if settle[i]:
                fees += abs(q) * C.delivery_fee(ST, exit_vals[i])
            else:
                s2 = -side
                pxe = C.round_px(exit_vals[i] + s2 * exit_half[i], ST, "buy" if s2 > 0 else "sell")
                ex_c = abs(q) * abs(pxe - exit_vals[i])
                opt_tk += ex_c
                opt_mk += ex_c
                fees += abs(q) * C.option_fee(ST, pxe)
        for sch, exe in hedges:
            fb, fs = ctx.flags(t0, nh + 1) if exe != "TAKER" else (None, None)
            hd = hedge_arrays(S, sd * dl1, sd * gm1, iv_ref, q_ref, ctx.coin, sch, exe, fb, fs)
            fund = funding_hourly(hd["pos"], S, t0, ctx.f_ms, ctx.f_rate, nh)
            # daily allocation (date ordinal -> components)
            hours_t = t0 + np.arange(nh, dtype=np.int64) * H_MS
            days = np.array([day_of(int(x)).toordinal() for x in hours_t[:: 1]])
            comp = {}
            for name, arr in (("hedge_pnl", hd["pnl"]), ("hedge_cost", hd["cost"]), ("funding", fund), ("gv", sd * gv1)):
                for dd, v in zip(*_group(days, arr), strict=True):
                    comp.setdefault(dd, dict.fromkeys(("opt", "hedge_pnl", "hedge_cost", "funding", "gv", "vg", "cost_tk", "cost_mk"), 0.0))[name] += v
            for j in range(len(path_t) - 1):
                dd = day_of(path_t[j]).toordinal()
                comp.setdefault(dd, dict.fromkeys(("opt", "hedge_pnl", "hedge_cost", "funding", "gv", "vg", "cost_tk", "cost_mk"), 0.0))["opt"] += sd * (path_v[j + 1] - path_v[j])
            d_in, d_out = day_of(t0).toordinal(), day_of(t_exit - 1).toordinal()
            comp[d_in]["cost_tk"] += opt_tk + fees
            comp[d_in]["cost_mk"] += opt_mk + fees
            comp.setdefault(d_out, dict.fromkeys(("opt", "hedge_pnl", "hedge_cost", "funding", "gv", "vg", "cost_tk", "cost_mk"), 0.0))["vg"] += sd * vg1
            gross = sd * (v_exit - v_entry) + float(hd["pnl"].sum())
            out.append({"fam": fam, "spec": spec, "H": H, "dir": sd, "hedge": sch, "exe": exe, "entry": d, "exit_ms": t_exit,
                        "S0": S0, "nh": nh, "scale": scale, "q_ref": q_ref, "vega_book": vega_book, "iv_ref": iv_ref,
                        "gross": gross, "gv": float(sd * gv1.sum()), "vg": sd * vg1, "eps": gross - float(sd * gv1.sum()) - sd * vg1,
                        "opt_cost_tk": opt_tk + fees, "opt_cost_mk": opt_mk + fees, "hedge_cost": float(hd["cost"].sum()),
                        "funding": float(fund.sum()), "n_trades": hd["n_trades"], "n_maker": hd["n_maker"], "n_chase": hd["n_chase"],
                        "n_rv_missing": n_rv_missing, "legs": len(legs), "min_size_dev": min_size_dev(legs, ctx.coin),
                        "vrp_v": vw_vrp(legs), "c_v": vw_cost(legs), "_daily": comp})
    return out


def _group(days: np.ndarray, arr: np.ndarray):
    u, inv = np.unique(days, return_inverse=True)
    return u.tolist(), np.bincount(inv, weights=arr).tolist()


def vw_vrp(legs: list[dict]) -> float:
    w = np.array([abs(lg["q1"]) * lg["vega0"] for lg in legs])
    return float(np.sum(w * np.array([lg["sig0"] for lg in legs])) / np.sum(w))


def vw_cost(legs: list[dict]) -> float:
    """Vega-weighted half-spread in vol units: sum |q| half / sum |q| vega."""
    return float(sum(abs(lg["q1"]) * lg["half0"] for lg in legs) / sum(abs(lg["q1"]) * lg["vega0"] for lg in legs))


def min_size_dev(legs: list[dict], coin: str) -> float:
    m = C.MIN_SIZE[coin]
    dev = 0.0
    for lg in legs:
        q = abs(lg["q1"])
        fq = math.floor(q / m + 1e-9) * m
        dev = max(dev, abs(fq - q) / q if q > 0 else 0.0)
    return dev


_FILL: dict = {}


def fill_p(dte: float, absdelta: float, side: str) -> float:
    """TCAL-2 BTC fill rate of the bucket (sell at ask: f_ask; buy at bid: f_bid)."""
    if not _FILL:
        import json

        _FILL.update(json.loads((SF.ROOT / "data" / "research" / "tcal" / "calib.json").read_text())["H-TCAL-2"])
    tb = "t<=2d" if dte <= 2 else ("t3-10d" if dte <= 10 else ("t11-45d" if dte <= 45 else "t>45d"))
    db = "d40-60" if absdelta >= 0.40 else ("d25-40" if absdelta >= 0.25 else ("d10-25" if absdelta >= 0.10 else "d<10"))
    r = _FILL.get(f"{tb}|{db}") or _FILL["all"]
    return float(r["f_bid"] if side == "buy" else r["f_ask"])


# ====================================================================== families
def plan(fam: str) -> list[tuple]:
    """(spec, H, exit_kind, hedges, dirs) per Friday."""
    if fam == "S35":
        p = [("strangle25", 8, "expiry", HEDGES, (1,))]
        p += [(s, 8, "expiry", [HEAD_HEDGE], (1,)) for s in ("straddle", "strangle10", "ladder")]
        p += [("strangle25", h, "expiry", [HEAD_HEDGE], (1,)) for h in (0, 4, 12, 16, 20)]
        return p
    if fam in ("G", "V"):
        return [(b, 8, "front", HEDGES, (1, -1)) for b in ("b30", "b60")]
    if fam in ("R", "W"):
        return [("35", 8, "expiry", HEDGES, (1, -1)), ("35w", 8, "week", [HEAD_HEDGE], (1, -1)), ("7", 8, "expiry", [HEAD_HEDGE], (1, -1))]
    raise ValueError(fam)


def run(coin: str, fams: list[str]) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    ctx = Ctx(coin)
    for fam in fams:
        t_start = time.time()
        rows, daily = [], []
        sid = 0
        for d in fridays(coin):
            for spec, H, ek, hedges, dirs in plan(fam):
                try:
                    res = tranche(ctx, fam, spec, d, H, ek, hedges, dirs)
                except (ValueError, ZeroDivisionError, KeyError, IndexError) as e:   # data holes: skip, counted
                    res = None
                    print(f"skip {fam} {spec} {d} {type(e).__name__}: {e}", flush=True)
                if not res:
                    rows.append({"fam": fam, "spec": spec, "H": H, "entry": d, "missing": True})
                    continue
                for r in res:
                    comp = r.pop("_daily")
                    r["sid"] = sid
                    r["missing"] = False
                    rows.append(r)
                    for dd, c in comp.items():
                        daily.append((sid, dd, c["opt"], c["hedge_pnl"], c["hedge_cost"], c["funding"], c["gv"], c["vg"], c["cost_tk"], c["cost_mk"]))
                    sid += 1
        tr = pl.DataFrame(rows, infer_schema_length=None)
        tr.write_parquet(OUT / f"{coin}_{fam}_tranches.parquet")
        dl = pl.DataFrame(daily, schema=["sid", "dord", "opt", "hedge_pnl", "hedge_cost", "funding", "gv", "vg", "cost_tk", "cost_mk"], orient="row")
        dl.write_parquet(OUT / f"{coin}_{fam}_daily.parquet", compression="zstd")
        print(f"{coin} {fam}: {sid} sims, {tr.filter(pl.col('missing')).height} missing, {time.time() - t_start:.0f}s", flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]
    run(a[0], a[1:] or ["S35", "G", "V", "R", "W"])
