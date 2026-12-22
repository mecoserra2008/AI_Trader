"""XVB simulation engine (vectorised across days). Registered rule: research/hypotheses_pending/XVB.yaml (1124aba).

simulate(tier, v) runs one variant on one tier and returns per-day R (sum over that day's trades) plus a trade table.
Worst-case intrabar ordering by default; all fills and costs as registered.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from ai_trader.research.xvb.data import scale_cost, side_cost


@dataclass(frozen=True)
class V:
    name: str
    x: float = 0.5
    s: float | None = 0.2          # None = EOD only (unit = 1 ATR)
    n: int = 14
    filt: str = "none"             # none | gap | vixmed | vix20 | hivol
    win: str = "all"               # all | 2h
    one: bool = False              # one trade per day (first trigger)
    entry: str = "level"           # level | next
    detect: str = "native"         # native | 5m
    order: str = "worst"           # worst | ohlc
    cost_mult: float = 1.0
    maker: bool = False            # crypto maker upper bound: 2 bp per fill, no spread, no slippage
    cfd: bool = False              # N1 CFD cost model (DCXT-C hour-of-week half-spread + 0.5 bp)


DEFAULT = V("default")


def variants(tier: dict) -> list[V]:
    out = []
    for x in (0.25, 0.5, 0.75, 1.0):
        for s in (0.1, 0.2, 0.3, 0.5, None):
            out.append(V(f"core_x{x}_s{'eod' if s is None else s}", x=x, s=s))
    out += [V("atr5", n=5), V("atr20", n=20), V("gap", filt="gap"), V("hivol", filt="hivol"), V("win2h", win="2h"),
            V("one", one=True), V("next", entry="next")]
    if tier["kind"] in ("us", "tf"):
        out += [V("vixmed", filt="vixmed"), V("vix20", filt="vix20")]
    if tier["bar_len"] == 1:
        out.append(V("det5", detect="5m"))
    if tier["bar_len"] == 60:
        out.append(V("ohlc", order="ohlc"))
    return out


# ====================================================================== helpers
def last_close(C: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    fin = np.isfinite(C)
    idx = C.shape[1] - 1 - np.argmax(fin[:, ::-1], axis=1)
    return C[np.arange(len(C)), idx], idx


def to_5m(t: dict) -> dict:
    """Aggregate a 1-minute tier to 5-minute bars."""
    D, B = t["O"].shape
    k = 5
    B5 = B // k
    r = lambda a: a[:, : B5 * k].reshape(D, B5, k)
    with np.errstate(all="ignore"):
        O = r(t["O"])[:, :, 0]
        H = np.nanmax(r(t["H"]), axis=2)
        L = np.nanmin(r(t["L"]), axis=2)
        Cr = r(t["C"])
        fin = np.isfinite(Cr)
        li = k - 1 - np.argmax(fin[:, :, ::-1], axis=2)
        C = np.take_along_axis(Cr, li[:, :, None], axis=2)[:, :, 0]
        C[~fin.any(axis=2)] = np.nan
        Vv = np.nansum(r(t["V"]), axis=2)
    O = np.where(np.isfinite(O), O, np.nan)
    u = dict(t)
    u.update(O=O, H=H, L=L, C=C, V=Vv, bar_len=t["bar_len"] * k, bar_min=t["bar_min"][::k][:B5],
             cut=int(np.ceil(t["cut"] / k)), first2h=int(np.ceil(t["first2h"] / k)))
    if "how" in t:
        u["how"] = t["how"][:, ::k][:, :B5]
    return u


def _how(t: dict, rows: np.ndarray, cols: np.ndarray):
    return t["how"][rows, cols] if "how" in t else None


def _cost(t: dict, v: V) -> dict:
    c = t["cost"]
    if v.maker:
        c = {"type": "bps", "fee": 2e-4, "half": 0.0, "slip": 0.0, "how_half": None}
    elif v.cfd:
        c = t["cost_cfd"]
    if v.cost_mult != 1.0:
        c = scale_cost(c, v.cost_mult)
    return c


def day_filter(t: dict, v: V) -> tuple[np.ndarray, np.ndarray]:
    """(long_ok, short_ok) per day."""
    D = len(t["dates"])
    lo = np.ones(D, bool)
    so = np.ones(D, bool)
    O0 = t["O"][:, 0]
    if v.filt == "gap":
        ref = t["prev_open"] if t["kind"] == "crypto" else t["prev_close"]
        lo, so = O0 > ref, O0 < ref
    elif v.filt == "vixmed":
        ok = np.isfinite(t["vix_open"]) & np.isfinite(t["vix_med"]) & (t["vix_open"] >= t["vix_med"])
        lo, so = ok, ok.copy()
    elif v.filt == "vix20":
        ok = np.isfinite(t["vix_open"]) & (t["vix_open"] >= 20)
        lo, so = ok, ok.copy()
    elif v.filt == "hivol":
        ok = t["atr_hi"].astype(bool)
        lo, so = ok, ok.copy()
    return lo, so


# ====================================================================== one side
def _side(t: dict, v: V, sign: int, lvl: np.ndarray, a: np.ndarray, ok: np.ndarray, cost: dict) -> dict:
    O, H, L, C = t["O"], t["H"], t["L"], t["C"]
    D, B = O.shape
    cut = t["first2h"] if v.win == "2h" else t["cut"]
    cut = min(cut, B)
    Cl, li = last_close(C)
    with np.errstate(invalid="ignore"):
        trig = (H[:, :cut] >= lvl[:, None]) if sign > 0 else (L[:, :cut] <= lvl[:, None])
    trig &= ok[:, None]
    has = trig.any(axis=1)
    ie = np.argmax(trig, axis=1)
    rows = np.arange(D)
    Oe = O[rows, ie]
    gap_through = (Oe >= lvl) if sign > 0 else (Oe <= lvl)
    gap_through &= np.isfinite(Oe)
    if v.entry == "level":
        fill = np.where(gap_through, Oe, lvl)
        e_bar = ie
        e_at_open = gap_through
    else:                                      # next bar open
        e_bar = ie + 1
        valid = e_bar < B
        e_bar = np.minimum(e_bar, B - 1)
        fill = O[rows, e_bar]
        has &= valid & np.isfinite(fill) & (e_bar <= li)
        e_at_open = np.ones(D, bool)
    unit = a * (v.s if v.s is not None else 1.0)
    stopped = np.zeros(D, bool)
    x_px = Cl.copy()
    x_bar = li.copy()
    if v.s is not None:
        stop = lvl - sign * v.s * a * t["O"][:, 0] if v.entry == "level" else fill - sign * v.s * a * t["O"][:, 0]
        Le, He, Ce, Ob = L[rows, e_bar], H[rows, e_bar], C[rows, e_bar], O[rows, e_bar]
        hit_e = (Le <= stop) if sign > 0 else (He >= stop)
        if v.order == "ohlc":
            up_bar = Ce >= Ob
            if sign > 0:   # O-L-H-C when up bar: after the high only C remains
                hit_e_path = np.where(up_bar, Ce <= stop, Le <= stop)
            else:          # O-H-L-C when down bar: after the low only C remains; up bar: O-L-H-C, high after low
                hit_e_path = np.where(~up_bar, Ce >= stop, He >= stop)
            hit_e = np.where(e_at_open, hit_e, hit_e_path)
        hit_e &= np.isfinite(stop)
        cols = np.arange(B)[None, :]
        with np.errstate(invalid="ignore"):
            later = ((L <= stop[:, None]) if sign > 0 else (H >= stop[:, None])) & (cols > e_bar[:, None]) & (cols <= li[:, None])
        has_l = later.any(axis=1)
        jl = np.argmax(later, axis=1)
        Oj = O[rows, jl]
        px_l = np.where(np.isfinite(Oj), np.minimum(stop, Oj) if sign > 0 else np.maximum(stop, Oj), stop)
        stopped = hit_e | has_l
        x_px = np.where(hit_e, stop, np.where(has_l, px_l, Cl))
        x_bar = np.where(hit_e, e_bar, np.where(has_l, jl, li))
    gross = sign * np.log(x_px / fill)
    c_in = side_cost(cost, fill, True, _how(t, rows, e_bar))
    c_out = side_cost(cost, x_px, stopped, _how(t, rows, x_bar))
    net = gross - c_in - c_out
    R = net / unit
    good = has & np.isfinite(R)
    return {"has": good, "R": np.where(good, R, 0.0), "gross_R": np.where(good, gross / unit, 0.0), "e_bar": e_bar,
            "stopped": stopped & good, "net": np.where(good, net, 0.0), "fill": fill}


def simulate(t: dict, v: V, *, need_trades: bool = False) -> dict:
    if v.detect == "5m" and t["bar_len"] == 1:
        t = to_5m(t)
    a = t["atr"][v.n]
    O0 = t["O"][:, 0]
    cost = _cost(t, v)
    lo, so = day_filter(t, v)
    fin = np.isfinite(a) & np.isfinite(O0)
    lo &= fin
    so &= fin
    U = O0 * (1 + v.x * a)
    Dn = O0 * (1 - v.x * a)
    Ls = _side(t, v, +1, U, a, lo, cost)
    Ss = _side(t, v, -1, Dn, a, so, cost)
    if v.one:
        both = Ls["has"] & Ss["has"]
        # earlier entry wins; tie -> the worse of the two (worst case)
        take_long = np.where(both, np.where(Ls["e_bar"] == Ss["e_bar"], Ls["R"] <= Ss["R"], Ls["e_bar"] < Ss["e_bar"]), Ls["has"])
        Lh = Ls["has"] & take_long
        Sh = Ss["has"] & ~take_long
    else:
        Lh, Sh = Ls["has"], Ss["has"]
    R = np.where(Lh, Ls["R"], 0.0) + np.where(Sh, Ss["R"], 0.0)
    n = Lh.astype(int) + Sh.astype(int)
    out = {"R": R, "n": n, "valid": fin}
    if need_trades:
        rows = []
        for side, S, h in ((1, Ls, Lh), (-1, Ss, Sh)):
            idx = np.flatnonzero(h)
            rows.append(np.c_[idx, np.full(len(idx), side), S["R"][idx], S["gross_R"][idx], S["stopped"][idx], S["e_bar"][idx],
                              S["net"][idx]])
        out["trades"] = np.vstack(rows) if rows else np.zeros((0, 7))
    return out


# ====================================================================== benchmarks and nulls
def buy_hold(t: dict) -> np.ndarray:
    """Long open -> close every valid day, unit = 1 ATR, market at the open (no slip) and at the close."""
    a = t["atr"][14]
    O0 = t["O"][:, 0]
    Cl, li = last_close(t["C"])
    rows = np.arange(len(O0))
    how0 = _how(t, rows, np.zeros(len(O0), int))
    howc = _how(t, rows, li)
    net = np.log(Cl / O0) - side_cost(t["cost"], O0, False, how0) - side_cost(t["cost"], Cl, False, howc)
    r = net / a
    return np.where(np.isfinite(r), r, 0.0)


def random_null(t: dict, v: V, n_per_day: np.ndarray, draws: int = 500, seed: int = 20261222) -> np.ndarray:
    """Daily R (draws, D) of `draws` random-entry same-stop books (same number of entries per day as the rule)."""
    rng = np.random.default_rng(seed)
    O, H, L, C = t["O"], t["H"], t["L"], t["C"]
    D, B = O.shape
    a = t["atr"][v.n]
    O0 = O[:, 0]
    Cl, li = last_close(C)
    cost = t["cost"]
    cols = np.arange(B)[None, :]
    res = np.zeros((draws, D))
    days = [np.flatnonzero(n_per_day > k) for k in range(int(n_per_day.max()) if len(n_per_day) else 0)]
    for b in range(draws):
        for dk in days:
            if len(dk) == 0:
                continue
            cut = np.minimum(t["cut"], li[dk] + 1)
            i = (rng.random(len(dk)) * cut).astype(int)
            sg = np.where(rng.random(len(dk)) < 0.5, 1, -1)
            fill = O[dk, i]
            okf = np.isfinite(fill)
            fill = np.where(okf, fill, C[dk, np.maximum(i - 1, 0)])
            stop = fill - sg * v.s * a[dk] * O0[dk]
            Ld, Hd = L[dk], H[dk]
            with np.errstate(invalid="ignore"):
                hit = np.where(sg[:, None] > 0, Ld <= stop[:, None], Hd >= stop[:, None]) & (cols >= i[:, None]) & (cols <= li[dk][:, None])
            hh = hit.any(axis=1)
            j = np.argmax(hit, axis=1)
            Oj = O[dk, j]
            px = np.where(j == i, stop, np.where(sg > 0, np.minimum(stop, np.where(np.isfinite(Oj), Oj, stop)),
                                                np.maximum(stop, np.where(np.isfinite(Oj), Oj, stop))))
            x = np.where(hh, px, Cl[dk])
            rows = dk
            net = sg * np.log(x / fill) - side_cost(cost, fill, True, _how(t, rows, i)) - side_cost(cost, x, hh, _how(t, rows, np.where(hh, j, li[dk])))
            r = net / (v.s * a[dk])
            res[b, dk] += np.where(np.isfinite(r), r, 0.0)
    return res


def zab(t: dict, cost_mult: float = 1.0) -> np.ndarray:
    """Zarattini-Aziz-Barbon noise-area benchmark: daily net R (unit = 1 ATR). Checkpoints every 30 min (hourly on 1h
    bars), bands from max/min(open, prev close) x (1 +/- mean of the prior 14 days' |close_tau / open - 1|), trailing stop
    max(UB, VWAP) / min(LB, VWAP) where volume exists, exit at the close; market fills at checkpoint closes."""
    O, H, L, C, Vv = t["O"], t["H"], t["L"], t["C"], t["V"]
    D, B = O.shape
    bl = t["bar_len"]
    step = max(1, 30 // bl)
    ck = np.arange(step - 1, min(t["cut"], B), step)
    O0 = O[:, 0]
    a = t["atr"][14]
    cost = scale_cost(t["cost"], cost_mult) if cost_mult != 1 else t["cost"]
    Cl, li = last_close(C)
    Cc = C[:, ck]
    # forward-fill missing checkpoint closes within the day
    for k in range(1, Cc.shape[1]):
        m = ~np.isfinite(Cc[:, k])
        Cc[m, k] = Cc[m, k - 1]
    move = np.abs(Cc / O0[:, None] - 1)
    sig = np.full_like(move, np.nan)
    for d in range(14, D):
        sig[d] = np.nanmean(move[d - 14:d], axis=0)
    pc = t["prev_close"] if t["kind"] != "crypto" else t["prev_close"]
    UB = np.fmax(O0, pc)[:, None] * (1 + sig)
    LB = np.fmin(O0, pc)[:, None] * (1 - sig)
    typ = (H + L + C) / 3
    vv = np.where(np.isfinite(Vv) & np.isfinite(typ), Vv, 0.0)
    cpv = np.cumsum(np.where(np.isfinite(typ), typ, 0.0) * vv, axis=1)
    cv = np.cumsum(vv, axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        vwap = (cpv / cv)[:, ck]
    has_v = np.isfinite(vwap) & (cv[:, ck] > 0)
    pos = np.zeros(D)
    entry = np.full(D, np.nan)
    pnl = np.zeros(D)
    how = t.get("how")
    rows = np.arange(D)
    for k in range(len(ck)):
        p = Cc[:, k]
        ub, lb = UB[:, k], LB[:, k]
        ts_l = np.where(has_v[:, k], np.fmax(ub, vwap[:, k]), ub)
        ts_s = np.where(has_v[:, k], np.fmin(lb, vwap[:, k]), lb)
        hw = how[rows, ck[k]] if how is not None else None
        ex = ((pos > 0) & (p < ts_l)) | ((pos < 0) & (p > ts_s))
        ex &= np.isfinite(p)
        c = side_cost(cost, p, False, hw)
        pnl += np.where(ex, pos * np.log(p / entry) - c, 0.0)
        pos = np.where(ex, 0.0, pos)
        en_l = (pos == 0) & (p > ub) & np.isfinite(ub)
        en_s = (pos == 0) & (p < lb) & np.isfinite(lb)
        pnl -= np.where(en_l | en_s, c, 0.0)
        entry = np.where(en_l | en_s, p, entry)
        pos = np.where(en_l, 1.0, np.where(en_s, -1.0, pos))
    hwc = how[rows, li] if how is not None else None
    c = side_cost(cost, Cl, False, hwc)
    pnl += np.where(pos != 0, pos * np.log(Cl / entry) - c, 0.0)
    r = pnl / a
    r[:14] = 0.0
    return np.where(np.isfinite(r), r, 0.0)


def with_cost(v: V, **kw) -> V:
    return replace(v, **kw)
