"""SRZ zones: the desk's level chain (desk/geometry.py) rebuilt hour by hour, point in time, and clustered into zones.

One implementation serves the history (research rows at every hourly origin) and the desk-facing card (one as_of): `iterate`
walks a regular hourly grid of Bybit last 1h bars and, after the close of every hour g listed in `emit`, yields the levels
known at the open of hour g + 1 (bars <= g only). Registration: research/hypotheses_pending/SRZ.yaml (H-SRZ-1..8).

Levels (desk geometry mirror; 4h / 1d bars = UTC-aligned aggregates of complete hours):
  sw1h / sw4h / sw1d  unswept fractal swings (k = 3 / 3 / 2; strict on the left, >= on the right; known when bar i + k
                      closes; swept = a later HOURLY bar traded beyond); the 4 most recent unswept per side (SWING_KEEP);
                      window 400 h for 1h (the desk passes 400 1h bars) and 200 days for 4h / 1d (the desk's lake window)
  pdh..pml            prior UTC day / ISO week / calendar month high and low (bars available in that period)
  dopen/wopen/mopen   current day / week / month open (open of the period's first bar; at the period's first hour the
                      forming open is proxied by the last close, as geometry's forming_open)
  leg1h/4h/1d         untouched vecopen leg origins (frozen vecopen config, read-only import), band +- kappa x ATR; touched =
                      a later hourly bar intersects the band; expired after a_max_bars bars of the leg's timeframe; last 3
  poc/vah/val 24/7d   volume profile (features.profile.session_profile) of the last 24 / 168 hourly bars (the desk uses 1m /
                      15m bars: deviation, coarser bins in effect)
  rnd_major/minor     round numbers around the price (geometry.round_levels: major 10^e / 2, minor 10^(e-1))
Estimated liquidation clusters need hourly OI history and a model; not built here (forward only).

Zones. Per side the levels are chained in log price while the gap to the chain is <= GAP x sig_1 and the chain width stays <=
MAX_W x sig_1. Confluence = number of distinct kind GROUPS. Distances are in sig_1 = the desk's 1-hour sigma.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

KINDS = ("sw1h", "sw4h", "sw1d", "pdh", "pdl", "pwh", "pwl", "pmh", "pml", "dopen", "wopen", "mopen", "leg1h", "leg4h", "leg1d",
         "poc24", "vah24", "val24", "poc7d", "vah7d", "val7d", "rnd_major", "rnd_minor")
GROUPS = ("swing", "pext", "popen", "leg", "profile", "round")
KIND_GROUP = {"sw1h": 0, "sw4h": 0, "sw1d": 0, "pdh": 1, "pdl": 1, "pwh": 1, "pwl": 1, "pmh": 1, "pml": 1, "dopen": 2, "wopen": 2,
              "mopen": 2, "leg1h": 3, "leg4h": 3, "leg1d": 3, "poc24": 4, "vah24": 4, "val24": 4, "poc7d": 4, "vah7d": 4, "val7d": 4,
              "rnd_major": 5, "rnd_minor": 5}
KIND_BIT = {k: i for i, k in enumerate(KINDS)}
GAP = 0.25  # chain gap, sig_1 units (registered)
MAX_W = 1.0  # max zone width, sig_1 units (registered)
AGE_CAP = 720  # hours (prior-test lookback cap; age of levels without a birth, e.g. round numbers)
SWING_K = {"1h": 3, "4h": 3, "1d": 2}
SWING_WIN_H = {"1h": 400, "4h": 200 * 24, "1d": 200 * 24}
SWING_KEEP = 4
LEG_KEEP = 3
TF_HOURS = {"1h": 1, "4h": 4, "1d": 24}


@dataclass
class Level:
    lo: float  # log price
    hi: float
    kind: str
    known_g: int | None  # hour index from which the level is known (None: no birth, age = AGE_CAP)


@dataclass
class Zone:
    side: int  # +1 above (resistance), -1 below (support)
    lo: float  # log price
    hi: float
    members: list[Level] = field(default_factory=list)

    @property
    def near(self) -> float:
        return self.lo if self.side > 0 else self.hi

    @property
    def far(self) -> float:
        return self.hi if self.side > 0 else self.lo

    def kinds(self) -> list[str]:
        return sorted({m.kind for m in self.members}, key=KINDS.index)

    def groups(self) -> list[str]:
        return [GROUPS[i] for i in sorted({KIND_GROUP[m.kind] for m in self.members})]

    @property
    def confluence(self) -> int:
        return len({KIND_GROUP[m.kind] for m in self.members})

    def kind_mask(self) -> int:
        return sum(1 << KIND_BIT[k] for k in {m.kind for m in self.members})

    def group_mask(self) -> int:
        return sum(1 << i for i in {KIND_GROUP[m.kind] for m in self.members})

    def age(self, g: int) -> float:
        ks = [g - m.known_g for m in self.members if m.known_g is not None]
        return float(min(max(ks), AGE_CAP)) if ks else float(AGE_CAP)


# ------------------------------------------------------------------ clustering


def cluster(levels: list[Level], c0: float, sig1: float, gap: float = GAP, max_w: float = MAX_W) -> dict[int, list[Zone]]:
    """Zones per side (+1 above, -1 below), nearest first. A level belongs to the side of its mid-price."""
    out: dict[int, list[Zone]] = {1: [], -1: []}
    if not (sig1 > 0 and math.isfinite(c0)):
        return out
    for side in (1, -1):
        lv = [lv_ for lv_ in levels if math.isfinite(lv_.lo) and math.isfinite(lv_.hi) and side * (0.5 * (lv_.lo + lv_.hi) - c0) > 0]
        # work in x = side * log price so that "nearer" = smaller x on both sides
        lv.sort(key=lambda z: side * (z.lo if side > 0 else z.hi))
        zones: list[Zone] = []
        cur: Zone | None = None
        for z in lv:
            x0 = side * (z.lo if side > 0 else z.hi)  # near end in x
            x1 = side * (z.hi if side > 0 else z.lo)  # far end in x
            if cur is not None:
                cx0, cx1 = side * cur.near, side * cur.far
                if x0 - cx1 <= gap * sig1 and max(x1, cx1) - cx0 <= max_w * sig1:
                    cur.members.append(z)
                    cur.lo, cur.hi = min(cur.lo, z.lo), max(cur.hi, z.hi)
                    continue
            cur = Zone(side=side, lo=z.lo, hi=z.hi, members=[z])
            zones.append(cur)
        out[side] = zones
    return out


def prior_tests(H: np.ndarray, L: np.ndarray, g: int, lo_p: float, hi_p: float, window: int) -> int:
    """Separate episodes (runs of consecutive hourly bars whose [low, high] intersects [lo_p, hi_p], prices not logs) in
    hours g - window + 1 .. g."""
    a = max(0, g - int(window) + 1)
    h, low = H[a:g + 1], L[a:g + 1]
    hit = (low <= hi_p) & (h >= lo_p)
    hit &= np.isfinite(h) & np.isfinite(low)
    if not len(hit):
        return 0
    return int(hit[0]) + int((hit[1:] & ~hit[:-1]).sum())


# ------------------------------------------------------------------ helpers


def round_levels(price: float) -> list[tuple[str, float]]:
    """geometry.round_levels: major 10^e / 2 and minor 10^(e-1) steps, one below and one above."""
    if not price or price <= 0 or not math.isfinite(price):
        return []
    e = math.floor(math.log10(price))
    out = []
    for name, st in (("rnd_major", 10 ** e / 2), ("rnd_minor", 10 ** (e - 1))):
        lo = math.floor(price / st) * st
        hi = lo + st if lo < price else lo
        lo = lo if lo < price else lo - st
        if lo > 0:
            out.append((name, lo))
        out.append((name, hi))
    return out


def _profile(L: np.ndarray, H: np.ndarray, V: np.ndarray) -> tuple[float, float, float] | None:
    from ai_trader.features.profile import session_profile

    ok = np.isfinite(L) & np.isfinite(H) & np.isfinite(V)
    if ok.sum() < 10:
        return None
    p = session_profile(L[ok], H[ok], V[ok])
    return None if p is None else (p.poc, p.vah, p.val)


def _pivot(x: np.ndarray, i: int, k: int, high: bool) -> bool:
    w = x[i - k:i + k + 1]
    if len(w) != 2 * k + 1 or not np.isfinite(w).all():
        return False
    if high:
        return bool(x[i] > w[:k].max() and x[i] >= w[k + 1:].max())
    return bool(x[i] < w[:k].min() and x[i] <= w[k + 1:].min())


def _vecopen():
    try:
        from ai_trader.desk.geometry import _vecopen_cfg
        from vecopen.legs import Bar, LegOriginDetector

        cfg = _vecopen_cfg()
        lv = cfg.data["levels"]
        return Bar, LegOriginDetector, cfg, float(lv["kappa_atr"]), int(lv["a_max_bars"])
    except Exception:  # noqa: BLE001
        return None


# ------------------------------------------------------------------ the walk


def iterate(t0_us: int, O, H, L, C, V, emit, *, legs: bool = True):
    """Walk a regular hourly grid (hour g opens at t0_us + g h; NaN = missing bar) and yield (g, levels) after the close of
    every g in `emit` (sorted ints). Only bars <= g are used for the levels yielded at g."""
    HOUR = 3_600_000_000
    n = len(C)
    emit = np.asarray(sorted(set(int(x) for x in emit)), dtype=np.int64)
    if not len(emit):
        return
    hour0 = t0_us // HOUR
    hours = hour0 + np.arange(n + 1, dtype=np.int64)  # absolute hour index (n + 1: the origin hour after the last bar)
    day = hours // 24
    week = (day + 3) // 7  # Monday-based (1970-01-01 is a Thursday)
    dts = (hours * 3600).astype("datetime64[s]")
    month = dts.astype("datetime64[M]").astype(np.int64)
    # period aggregates (bars available in the period)
    per = {}
    for name, idx in (("d", day[:n]), ("w", week[:n]), ("m", month[:n])):
        u0 = int(idx.min())
        j = idx - u0
        m = int(j.max()) + 2
        ph, pl_ = np.full(m, np.nan), np.full(m, np.nan)
        okh, okl = np.isfinite(H), np.isfinite(L)
        np.fmax.at(ph, j[okh], H[okh])
        np.fmin.at(pl_, j[okl], L[okl])
        first_open = np.full(m, np.nan)
        first_oi = np.full(m, -1, dtype=np.int64)  # grid index of the first available open (checked <= g at use)
        oko = np.flatnonzero(np.isfinite(O))
        jj, first_i = np.unique(j[oko], return_index=True)
        first_open[jj] = O[oko[first_i]]
        first_oi[jj] = oko[first_i]
        first_g = np.full(m, -1, dtype=np.int64)
        jj2, fg = np.unique(j, return_index=True)
        first_g[jj2] = fg
        per[name] = (u0, ph, pl_, first_open, first_g, first_oi)
    idx_of = {"d": day, "w": week, "m": month}

    vo = _vecopen() if legs else None
    dets, legs_live = {}, {"1h": [], "4h": [], "1d": []}
    if vo:
        Bar, Det, cfg, kappa, amax = vo
        dets = {tf: Det(tf, cfg) for tf in ("1h", "4h", "1d")}
        tf_count = {"1h": 0, "4h": 0, "1d": 0}
    sw = {tf: {"hi": [], "lo": []} for tf in SWING_K}  # lists of (price, known_g, pivot_end_g)
    agg = {"4h": ([], [], [], [], [], []), "1d": ([], [], [], [], [], [])}  # O H L C V end_g of complete blocks
    ei = 0
    for g in range(n):
        h, low = H[g], L[g]
        # 1. sweep swings and touch legs with bar g
        if math.isfinite(h) and math.isfinite(low):
            for tf in SWING_K:
                s = sw[tf]
                s["hi"] = [p for p in s["hi"] if not h > p[0]]
                s["lo"] = [p for p in s["lo"] if not low < p[0]]
            for tf in legs_live:
                legs_live[tf] = [x for x in legs_live[tf] if not (low <= x["zhi"] and h >= x["zlo"])]
        # 2. new 1h pivots (candidate i = g - k)
        k = SWING_K["1h"]
        i = g - k
        if i - k >= 0:
            if _pivot(H, i, k, True):
                sw["1h"]["hi"].append((float(H[i]), g, i))
            if _pivot(L, i, k, False):
                sw["1h"]["lo"].append((float(L[i]), g, i))
        # 3. complete 4h / 1d blocks
        hr = int(hours[g] % 24)
        for tf, per_h in (("4h", 4), ("1d", 24)):
            if (hr + 1) % per_h == 0 and g - per_h + 1 >= 0:
                a = g - per_h + 1
                bh, bl, bo, bc, bv = H[a:g + 1], L[a:g + 1], O[a:g + 1], C[a:g + 1], V[a:g + 1]
                full = np.isfinite(bh).all() and np.isfinite(bl).all()
                Ob, Hb, Lb, Cb, Vb, Eb = agg[tf]
                Ob.append(bo[0] if full else np.nan)
                Hb.append(bh.max() if full else np.nan)
                Lb.append(bl.min() if full else np.nan)
                Cb.append(bc[-1] if full else np.nan)
                Vb.append(np.nansum(bv) if full else np.nan)
                Eb.append(g)
                kk = SWING_K[tf]
                if len(Hb) >= 2 * kk + 1:
                    hh, ll = np.asarray(Hb[-(2 * kk + 1):]), np.asarray(Lb[-(2 * kk + 1):])
                    if _pivot(hh, kk, kk, True):
                        sw[tf]["hi"].append((float(hh[kk]), g, Eb[-kk - 1]))
                    if _pivot(ll, kk, kk, False):
                        sw[tf]["lo"].append((float(ll[kk]), g, Eb[-kk - 1]))
                if vo and full:
                    tf_count[tf] += 1
                    _feed(dets[tf], Bar, tf, legs_live[tf], tf_count[tf], g, hours[a], Ob[-1], Hb[-1], Lb[-1], Cb[-1], Vb[-1], kappa)
                if len(Hb) > 4 * kk + 8:  # keep the block lists short
                    for lst in agg[tf]:
                        del lst[0]
        if vo and math.isfinite(h) and math.isfinite(low) and math.isfinite(O[g]) and math.isfinite(C[g]):
            tf_count["1h"] += 1
            _feed(dets["1h"], Bar, "1h", legs_live["1h"], tf_count["1h"], g, hours[g], O[g], h, low, C[g], V[g], kappa)
        # expire
        for tf in SWING_K:
            for side in ("hi", "lo"):
                lst = [p for p in sw[tf][side] if p[2] >= g - SWING_WIN_H[tf]]
                sw[tf][side] = lst[-64:]
        if vo:
            for tf in legs_live:
                legs_live[tf] = [x for x in legs_live[tf] if tf_count[tf] - x["birth_n"] < amax]
        if ei >= len(emit) or emit[ei] != g:
            continue
        ei += 1
        yield g, _levels_at(g, hours, idx_of, per, sw, legs_live, H, L, C, V)
        if ei >= len(emit):
            return


def _feed(det, Bar, tf, live, n_tf, g, hour_open, o, h, low, c, v, kappa):
    HOUR_MS = 3_600_000
    ev = int(hour_open) * HOUR_MS
    ct = ev + TF_HOURS[tf] * HOUR_MS
    for leg in det.update(Bar(tf, ct, float(o), float(h), float(low), float(c), float(v) if math.isfinite(v) else None, ev)):
        p, a = float(leg.price), float(leg.atr)
        if p > 0 and a > 0 and p - kappa * a > 0:
            live.append({"price": p, "zlo": p - kappa * a, "zhi": p + kappa * a, "birth_g": g, "birth_n": n_tf})


def _levels_at(g, hours, idx_of, per, sw, legs_live, H, L, C, V) -> list[Level]:
    out: list[Level] = []
    for tf in SWING_K:
        for side, kind in (("hi", f"sw{tf}"), ("lo", f"sw{tf}")):
            for p, kg, _pi in sw[tf][side][-SWING_KEEP:]:
                lp = math.log(p)
                out.append(Level(lp, lp, kind, kg))
    t = g + 1  # origin hour index
    for name, (hk, lk, ok_) in (("d", ("pdh", "pdl", "dopen")), ("w", ("pwh", "pwl", "wopen")), ("m", ("pmh", "pml", "mopen"))):
        u0, ph, pl_, fo, fg, foi = per[name]
        cur = int(idx_of[name][t]) - u0
        prv = cur - 1
        if 0 <= prv < len(ph):
            end_g = int(fg[cur]) - 1 if 0 <= cur < len(fg) and fg[cur] >= 0 else g  # last hour of the prior period
            for val, kd in ((ph[prv], hk), (pl_[prv], lk)):
                if math.isfinite(val) and val > 0:
                    out.append(Level(math.log(val), math.log(val), kd, end_g))
        if 0 <= cur < len(fo):
            start = int(fg[cur]) if fg[cur] >= 0 else t
            op = fo[cur] if (start <= g and 0 <= foi[cur] <= g and math.isfinite(fo[cur])) else C[g]
            if math.isfinite(op) and op > 0:
                out.append(Level(math.log(op), math.log(op), ok_, min(start, g)))
    for tf, lst in legs_live.items():
        for x in lst[-LEG_KEEP:]:
            out.append(Level(math.log(x["zlo"]), math.log(x["zhi"]), f"leg{tf}", x["birth_g"]))
    for w, tag in ((24, "24"), (168, "7d")):
        a = max(0, g - w + 1)
        pr = _profile(L[a:g + 1], H[a:g + 1], V[a:g + 1])
        if pr:
            for val, kd in zip(pr, (f"poc{tag}", f"vah{tag}", f"val{tag}"), strict=True):
                if val > 0:
                    out.append(Level(math.log(val), math.log(val), kd, a))
    if math.isfinite(C[g]) and C[g] > 0:
        for kd, val in round_levels(float(C[g])):
            out.append(Level(math.log(val), math.log(val), kd, None))
    return out


# ------------------------------------------------------------------ zone rows


def zone_features(z: Zone, g: int, c0: float, sig1: float, H: np.ndarray, L: np.ndarray) -> dict:
    age = z.age(g)
    return {
        "side": z.side, "d_near": z.side * (z.near - c0) / sig1, "d_far": z.side * (z.far - c0) / sig1,
        "width": (z.hi - z.lo) / sig1, "near_log": z.near, "far_log": z.far, "n_mem": len(z.members), "conf": z.confluence,
        "groups": z.group_mask(), "kinds": z.kind_mask(), "age_h": age,
        "ptests": prior_tests(H, L, g, math.exp(z.lo), math.exp(z.hi), max(1, int(age))),
        "major": any(m.kind == "rnd_major" for m in z.members),
    }


def nearest(zones: dict[int, list[Zone]], c0: float, side: int, n: int = 2, min_d: float = 0.0, sig1: float = 1.0) -> list[Zone]:
    return [z for z in zones[side] if side * (z.near - c0) / sig1 > min_d][:n]


__all__ = ["GAP", "GROUPS", "KINDS", "KIND_GROUP", "Level", "MAX_W", "Zone", "cluster", "iterate", "nearest", "prior_tests",
           "round_levels", "zone_features"]
