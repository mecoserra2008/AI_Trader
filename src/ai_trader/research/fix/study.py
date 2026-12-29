"""FIX study (block FIX, registered 8f5ec88): events, H-FIX-1 / H-FIX-5 (realised 24 h funding vs the fixed-interval and the
desk run-rate estimates), H-FIX-2 (OI vs matched extreme-funding controls), H-FIX-3 (price against the payer), H-FIX-4
(gated receive-side carry vs the T-bill) and the descriptives. Definitions: research/hypotheses_pending/FIX.yaml.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/ops/governor.py run --mb 1000 --slots light --threads 1 \
        --name fix_study -- .venv/Scripts/python.exe -W ignore -m ai_trader.research.fix.study

Outputs data/research/fix/{events.parquet, controls.parquet, pairs.parquet, fix4.parquet, study.json}.
"""

from __future__ import annotations

import gc
import json
import math
from datetime import UTC, datetime

import numpy as np
import polars as pl

from ai_trader.research.fix import common as C

T_END = C.ms(2026, 12, 18, 16)
CAP = 0.002
BATCH = 10
E24_THR = 0.0030
PIN8 = 0.0001
B = 10_000
H24 = 24 * C.H1
LN2 = math.log(2.0)
CLIP = (0.01, 100.0)
TIER_EDGES = (5e6, 5e7)
UNIV = C.ROOT / "data" / "research" / "altwk" / "universe.json"


# ------------------------------------------------------------------------------------------------------------ helpers
def universe() -> dict:
    return json.loads(UNIV.read_text(encoding="utf-8"))["symbols"]


def funding(sym: str) -> tuple[np.ndarray, np.ndarray]:
    f = pl.read_parquet(C.ALTF / f"{sym}.parquet").sort("ts").unique("ts", keep="last").sort("ts")
    return f["ts"].to_numpy().astype(np.int64), f["rate"].to_numpy().astype(float)


def by1h(sym: str) -> pl.DataFrame | None:
    p = C.BY1H / f"{sym}.parquet"
    if not p.exists():
        return None
    return pl.read_parquet(p, columns=["ts", "open", "high", "low", "close", "qv", "oi"]).sort("ts").unique("ts", keep="last").sort("ts")


def band(tv: float | None) -> int:
    """Turnover band: 0 = >= 50M, 1 = 5-50M, 2 = < 5M, -1 = unknown."""
    if tv is None or not np.isfinite(tv):
        return -1
    return 0 if tv >= TIER_EDGES[1] else 1 if tv >= TIER_EDGES[0] else 2


def clip_log(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, float)
    return np.log(np.clip(np.where(np.isfinite(x) & (x > 0), x, CLIP[0]), *CLIP))


def window_sum(ts: np.ndarray, r: np.ndarray, t0: int, t1: int) -> tuple[float, int]:
    """Sum of rates over settlements with t0 < ts <= t1, and their count."""
    a = int(np.searchsorted(ts, t0, side="right"))
    b = int(np.searchsorted(ts, t1, side="right"))
    return float(r[a:b].sum()), b - a


class Bars:
    """by1h access: close at a bar-close time, turnover, OI known at x (row ts + 4 h <= x), house sigma."""

    def __init__(self, h: pl.DataFrame):
        self.ts = h["ts"].to_numpy().astype(np.int64)
        self.c = h["close"].to_numpy().astype(float)
        self.qv = np.nan_to_num(h["qv"].to_numpy().astype(float))
        self.cqv = np.r_[0.0, np.cumsum(self.qv)]
        o = h.drop_nulls("oi").filter(pl.col("oi").is_not_nan() & (pl.col("oi") > 0))
        self.oi_kn = o["ts"].to_numpy().astype(np.int64) + 4 * C.H1
        self.oi = o["oi"].to_numpy().astype(float)
        self.last_close = int(self.ts[-1]) + C.H1 if len(self.ts) else 0
        self._h = h
        self._sig: dict[int, float] | None = None

    def close_at(self, T: int) -> float | None:
        """Close of the last bar closing at or before T (bar at ts closes at ts + 1 h)."""
        k = int(np.searchsorted(self.ts, T - C.H1, side="right")) - 1
        return float(self.c[k]) if k >= 0 else None

    def has_bar_closing(self, T: int) -> bool:
        k = int(np.searchsorted(self.ts, T - C.H1))
        return k < len(self.ts) and int(self.ts[k]) == T - C.H1

    def turnover(self, t0: int, t1: int) -> float:
        a, b = int(np.searchsorted(self.ts, t0)), int(np.searchsorted(self.ts, t1))
        return float(self.cqv[b] - self.cqv[a])

    def tv30(self, t: int) -> float | None:
        """Median daily quote turnover over the 30 days before t (>= 7 days of bars)."""
        a, b = int(np.searchsorted(self.ts, t - 30 * C.DAY)), int(np.searchsorted(self.ts, t))
        if b - a < 24 * 7:
            return None
        d = self.ts[a:b] // C.DAY
        s = np.bincount(d - d.min(), weights=self.qv[a:b])
        return float(np.median(s[np.unique(d - d.min())]))

    def oi_known(self, x: int) -> float | None:
        k = int(np.searchsorted(self.oi_kn, x, side="right")) - 1
        return float(self.oi[k]) if k >= 0 else None

    def doi(self, x: int, h: int) -> float:
        """ln OI(latest row known at x + h) - ln OI(latest row known at x); NaN if either is missing, the window passes the
        last bar, or no new OI row became known inside the window."""
        ka = int(np.searchsorted(self.oi_kn, x, side="right")) - 1
        kb = int(np.searchsorted(self.oi_kn, x + h, side="right")) - 1
        if ka < 0 or kb <= ka or x + h > self.last_close:
            return float("nan")
        return math.log(self.oi[kb] / self.oi[ka])

    def sigma_next(self, bar_ts: int) -> float:
        """House robust_bc 1h sigma for the bar after the bar starting at bar_ts (sigma_rbc_next of that row)."""
        if self._sig is None:
            from ai_trader.research.tailx.data import house_frame

            h = self._h.with_columns(pl.from_epoch("ts", time_unit="ms").dt.replace_time_zone("UTC").alias("event_ts"),
                                     pl.from_epoch(pl.col("ts") + C.H1, time_unit="ms").dt.replace_time_zone("UTC").alias("close_ts"))
            f = house_frame(h.select("event_ts", "close_ts", "open", "high", "low", "close"))
            if f.height and "sigma_rbc_next" in f.columns:
                ev = f["event_ts"].dt.epoch("ms").to_numpy().astype(np.int64)
                sg = f["sigma_rbc_next"].to_numpy().astype(float)
                self._sig = dict(zip(ev.tolist(), sg.tolist()))
            else:
                self._sig = {}
        v = self._sig.get(int(bar_ts), float("nan"))
        return float(v) if v is not None and np.isfinite(v) and v > 0 else float("nan")


# ------------------------------------------------------------------------------------------------------------ events
def raw_events(sym: str, ts: np.ndarray, r: np.ndarray) -> list[dict]:
    out = []
    for e in C.detect(ts):
        out.append({"sym": sym, "t_on": e["t_on"], "tau": e["tau"], "j": e["j"], "i": e["i"], "m_prev": e["m_prev"], "m_new": e["m_new"],
                    "r_prev": float(r[e["i"] - 1]), "r_on": float(r[e["i"]]), "r_tau": float(r[e["j"]]) if e["j"] is not None else float("nan")})
    return out


def back_switch(ts: np.ndarray, j: int, m_new: int) -> int | None:
    """ts of the first settlement after print j whose spacing exceeds m_new."""
    s = C.spacings(ts)
    k = np.where(s[j + 1:] > m_new)[0]
    return int(ts[j + 1 + k[0]]) if len(k) else None


def event_metrics(ev: dict, ts: np.ndarray, r: np.ndarray, bars: Bars | None, status: dict) -> dict:
    tau, j, s_pay = ev["tau"], ev["j"], float(np.sign(ev["r_tau"]))
    m_prev, m_new = ev["m_prev"], ev["m_new"]
    out = {"s": s_pay, "last_fund_ts": int(ts[-1]), "closed": status.get("status") != "Trading", "end_ms": int(status.get("end_ms") or 0)}
    a = abs(ev["r_tau"])
    out["F"] = a * 1440 / m_prev
    out["D"] = a * 1440 / m_new
    out["F_prev"] = abs(ev["r_prev"]) * 1440 / m_prev
    for h in (8, 24, 72):
        t1 = tau + h * C.H1
        ok = t1 <= T_END
        sm, n = window_sum(ts, r, tau, t1)
        out[f"P{h}"] = s_pay * sm if ok else float("nan")
        out[f"n{h}"] = n
        out[f"trunc{h}"] = bool(ok and int(ts[-1]) < t1)         # perp closed inside the window
    # cap persistence (descriptive): share of 24 h settlements with |r| >= 0.9 |r_prev|
    a0, b0 = int(np.searchsorted(ts, tau, side="right")), int(np.searchsorted(ts, tau + H24, side="right"))
    out["cap_share24"] = float(np.mean(np.abs(r[a0:b0]) >= 0.9 * abs(ev["r_prev"]))) if b0 > a0 else float("nan")
    bs = back_switch(ts, j, m_new)
    out["back_ts"] = bs if bs is not None else -1
    out["hours_to_back"] = (bs - tau) / C.H1 if bs is not None else float("nan")
    # bars-based
    out.update({"tv30": float("nan"), "band": -1, "doi8": float("nan"), "doi24": float("nan"), "doi72": float("nan"),
                "sig_e": float("nan"), "u24": float("nan"), "u72": float("nan"), "ret24": float("nan")})
    if bars is not None and len(bars.ts):
        tv = bars.tv30(tau)
        out["tv30"] = tv if tv is not None else float("nan")
        out["band"] = band(tv)
        for h in (8, 24, 72):
            out[f"doi{h}"] = bars.doi(tau, h * C.H1)
        e = tau + C.H1
        if bars.has_bar_closing(e):
            sg = bars.sigma_next(tau)
            out["sig_e"] = sg
            c0 = bars.close_at(e)
            for h in (24, 72):
                T = e + h * C.H1
                trading = not out["closed"]
                if (trading and T > bars.last_close) or c0 is None:
                    continue
                c1 = bars.close_at(T)
                if c1 is None or not np.isfinite(sg):
                    continue
                lr = math.log(c1 / c0)
                out[f"u{h}"] = -s_pay * lr / (sg * math.sqrt(h))
                if h == 24:
                    out["ret24"] = lr
    return out


# ------------------------------------------------------------------------------------------------------------ controls
def onset_times_any(ts: np.ndarray) -> np.ndarray:
    return np.array([e["t_on"] for e in C.detect(ts)], np.int64)


def control_rows(sym: str, ts: np.ndarray, r: np.ndarray, bars: Bars | None) -> list[dict]:
    """H-FIX-2 control pool for one perp: standing settlements with |trailing 24 h excess| >= 0.30 % and no onset nearby."""
    if len(ts) < 8:
        return []
    s = C.spacings(ts)
    sp = np.where(np.isfinite(s), s, 480.0)
    pin = PIN8 * sp / 480.0
    x = r - pin
    cx = np.r_[0.0, np.cumsum(x)]
    lo = np.searchsorted(ts, ts - H24, side="right")       # first index with ts > c - 24 h
    e24 = cx[np.arange(1, len(ts) + 1)] - cx[lo]
    stand = np.zeros(len(ts), bool)
    stand[4:] = (s[4:] == s[3:-1]) & (s[3:-1] == s[2:-2]) & (s[2:-2] == s[1:-3]) & np.isin(s[4:], C.GRID)
    ons = onset_times_any(ts)
    near = np.zeros(len(ts), bool)
    for t in ons:
        near |= (ts >= t - 2 * C.DAY) & (ts <= t + 3 * C.DAY)    # onset in [c - 3 d, c + 2 d]  <=>  c in [t - 2 d, t + 3 d]
    ok = stand & ~near & (np.abs(e24) >= E24_THR) & (ts + H24 <= T_END)
    out = []
    for i in np.where(ok)[0]:
        c = int(ts[i])
        row = {"sym": sym, "c": c, "s": float(np.sign(e24[i])), "e24": float(e24[i]), "m": int(s[i]), "r_c": float(r[i]),
               "tv30": float("nan"), "band": -1, "doi8": float("nan"), "doi24": float("nan"), "doi72": float("nan"),
               "u24": float("nan"), "u72": float("nan")}
        if bars is not None and len(bars.ts):
            tv = bars.tv30(c)
            row["tv30"] = tv if tv is not None else float("nan")
            row["band"] = band(tv)
            for h in (8, 24, 72):
                row[f"doi{h}"] = bars.doi(c, h * C.H1)
        out.append(row)
    return out


def control_returns(ctrl: pl.DataFrame, bars_of) -> pl.DataFrame:
    """u24 / u72 at the matched controls only (placebo for H-FIX-3): entry c + 1 h, signed against the control's payer."""
    u24, u72 = [], []
    for sym, c, s in ctrl.select("sym", "c", "s").iter_rows():
        b = bars_of(sym)
        res = [float("nan"), float("nan")]
        if b is not None and len(b.ts) and b.has_bar_closing(c + C.H1):
            sg = b.sigma_next(c)
            c0 = b.close_at(c + C.H1)
            for k, h in enumerate((24, 72)):
                T = c + C.H1 + h * C.H1
                if T <= b.last_close and np.isfinite(sg) and c0:
                    c1 = b.close_at(T)
                    res[k] = -s * math.log(c1 / c0) / (sg * math.sqrt(h))
        u24.append(res[0])
        u72.append(res[1])
    return ctrl.with_columns(pl.Series("cu24", u24), pl.Series("cu72", u72))


def match(E: pl.DataFrame, Ctl: pl.DataFrame) -> pl.DataFrame:
    """Nearest control per event (with replacement): same perp within 30 d, else same turnover band; same payer sign; the
    control needs OI at both ends (24 h)."""
    Cv = Ctl.filter(pl.col("doi24").is_finite())
    by_sym = {k[0]: g.sort("c") for k, g in Cv.group_by(["sym"])}
    by_band = {(int(k[0]), float(k[1])): g.sort("c") for k, g in Cv.group_by(["band", "s"])}
    rows = []
    for ev in E.iter_rows(named=True):
        pick, how = None, None
        g = by_sym.get(ev["sym"])
        if g is not None:
            gg = g.filter((pl.col("s") == ev["s"]) & ((pl.col("c") - ev["tau"]).abs() <= 30 * C.DAY))
            if gg.height:
                pick, how = gg.row(int(np.argmin(np.abs(gg["c"].to_numpy() - ev["tau"]))), named=True), "same_perp"
        if pick is None and ev["band"] >= 0:
            gb = by_band.get((int(ev["band"]), float(ev["s"])))
            if gb is not None and gb.height:
                pick, how = gb.row(int(np.argmin(np.abs(gb["c"].to_numpy() - ev["tau"]))), named=True), "same_band"
        if pick is None:
            continue
        rows.append({"sym": ev["sym"], "tau": ev["tau"], "seg": ev["seg"], "day": ev["day"], "how": how, "c_sym": pick["sym"], "c": pick["c"],
                     "c_s": pick["s"], **{f"e_doi{h}": ev[f"doi{h}"] for h in (8, 24, 72)}, **{f"c_doi{h}": pick[f"doi{h}"] for h in (8, 24, 72)}})
    return pl.DataFrame(rows)


# ------------------------------------------------------------------------------------------------------------ inference
def _groups(g: np.ndarray) -> list[np.ndarray]:
    _, inv = np.unique(g, return_inverse=True)
    order = np.argsort(inv, kind="stable")
    cuts = np.cumsum(np.bincount(inv))[:-1]
    return np.split(order, cuts)


def boot(y: np.ndarray, g: np.ndarray, stat: str, theta: float, seed: int = C.SEED, reps: int = B) -> dict:
    """Day-cluster bootstrap of the median / mean, centred: p_gt (H1 stat > theta), p_lt (H1 stat < theta)."""
    ok = np.isfinite(y)
    y, g = np.asarray(y, float)[ok], np.asarray(g)[ok]
    n = len(y)
    if n < 5:
        return {"n": n, "stat": None, "p_gt": None, "p_lt": None}
    f = np.median if stat == "median" else np.mean
    est = float(f(y))
    groups = _groups(g)
    G = len(groups)
    rng = np.random.default_rng(seed)
    st = np.empty(reps)
    for b in range(reps):
        idx = np.concatenate([groups[k] for k in rng.integers(0, G, G)])
        st[b] = f(y[idx])
    d = st - est
    gap = est - theta
    return {"n": n, "G": G, "stat": est, "theta": theta, "p_gt": float((1 + np.sum(d >= gap)) / (reps + 1)),
            "p_lt": float((1 + np.sum(d <= gap)) / (reps + 1)), "ci90": [float(np.quantile(st, 0.05)), float(np.quantile(st, 0.95))],
            "sd_y": float(np.std(y, ddof=1))}


def verdicts(is_r: dict, ho_r: dict, pos_key: str, p_is_adj=None, p_ho_adj=None) -> dict:
    """STD rule. pos_key 'p_gt' or 'p_lt' is the registered direction; adjusted p (Holm) used for support when given."""
    opp = "p_lt" if pos_key == "p_gt" else "p_gt"
    est_pos = lambda r: r.get("stat") is not None and ((r["stat"] - r.get("theta", 0.0) > 0) if pos_key == "p_gt" else (r["stat"] - r.get("theta", 0.0) < 0))  # noqa: E731
    v_is = C.seg_is(est_pos(is_r), p_is_adj if p_is_adj is not None else is_r.get(pos_key), is_r.get(opp))
    v_ho = C.seg_ho(v_is, est_pos(ho_r), p_ho_adj if p_ho_adj is not None else ho_r.get(pos_key), ho_r.get(opp))
    return {"IS": v_is, "HO": v_ho, "overall": C.overall(v_is, v_ho)}


def cm(x: np.ndarray, g: np.ndarray) -> dict:
    r = C.cluster_mean(np.asarray(x, float), np.asarray(g))
    r["theta"] = 0.0
    r["stat"] = r.get("mean")
    return r


# ------------------------------------------------------------------------------------------------------------ H-FIX-4
def fix4_episode(row: dict, fu: tuple[np.ndarray, np.ndarray], bars: Bars, btc: Bars, bfu: tuple[np.ndarray, np.ndarray], tb: dict,
                 entry: int, side_payer: float, back_ts: int | None) -> dict | None:
    from ai_trader.research.trendx.common import exit_cost

    ts, r = fu
    e = entry
    x = e + H24
    if back_ts is not None and back_ts > 0:
        x = min(x, back_ts + C.H1)
    closed = row.get("closed", False)
    if not bars.has_bar_closing(e) or not btc.has_bar_closing(e):
        return None
    if x > bars.last_close:
        if not closed:
            return None
        x = bars.last_close
    if x > btc.last_close or x > T_END:
        return None
    q = -side_payer
    ce, cx_ = bars.close_at(e), bars.close_at(x)
    be, bx = btc.close_at(e), btc.close_at(x)
    # beta: 1h log returns over the 30 days before e
    a0, a1 = np.searchsorted(bars.ts, e - 30 * C.DAY), np.searchsorted(bars.ts, e - C.H1, side="right")
    at, ac = bars.ts[a0:a1], bars.c[a0:a1]
    bi = np.searchsorted(btc.ts, at)
    okb = (bi < len(btc.ts)) & (btc.ts[np.minimum(bi, len(btc.ts) - 1)] == at)
    beta = 1.0
    if okb.sum() > 24 * 7:
        la, lb = np.log(ac[okb]), np.log(btc.c[bi[okb]])
        cont = np.diff(at[okb]) == C.H1
        ra, rb = np.diff(la)[cont], np.diff(lb)[cont]
        if len(ra) > 24 * 7 and np.var(rb) > 0:
            beta = float(np.cov(ra, rb, ddof=1)[0, 1] / np.var(rb, ddof=1))
    beta = float(np.clip(beta, 0.0, 3.0))
    f_alt, _ = window_sum(ts, r, e, x)
    f_btc, _ = window_sum(bfu[0], bfu[1], e, x)
    t24a, t24b = bars.turnover(e - H24, e), btc.turnover(e - H24, e)
    ca, cb = float(exit_cost(np.array([t24a]))[0]), float(exit_cost(np.array([t24b]))[0])
    price = q * math.log(cx_ / ce)
    hedge = -q * beta * math.log(bx / be)
    fund = side_payer * f_alt
    fund_h = q * beta * f_btc
    cost = 2 * ca + 2 * beta * cb
    net = price + hedge + fund + fund_h - cost
    hold = (x - e) / C.DAY
    rf = tb.get(int(e // C.DAY), 0.0) * hold / 365.0
    return {"entry": e, "exit": x, "hold_d": hold, "beta": beta, "price": price, "hedge": hedge, "fund": fund, "fund_hedge": fund_h,
            "cost": cost, "net": net, "tbill": rf, "X": net - rf, "gross_excess": net + cost - rf}


# ------------------------------------------------------------------------------------------------------------ run
def build() -> tuple[pl.DataFrame, pl.DataFrame]:
    U = universe()
    files = sorted(C.ALTF.glob("*.parquet"))
    evs, ctl = [], []
    for k, p in enumerate(files):
        sym = p.stem
        ts, r = funding(sym)
        h = by1h(sym)
        bars = Bars(h) if h is not None and h.height else None
        for ev in raw_events(sym, ts, r):
            if ev["tau"] is None:
                continue
            ev.update(event_metrics(ev, ts, r, bars, U.get(sym, {})))
            evs.append(ev)
        ctl += control_rows(sym, ts, r, bars)
        if k % 100 == 0:
            gc.collect()
    E = pl.DataFrame(evs, infer_schema_length=None)
    Ct = pl.DataFrame(ctl, infer_schema_length=None)
    # gate + batch exclusion (block header)
    E = E.with_columns((pl.col("t_on") // C.DAY).alias("on_day"))
    E = E.with_columns(pl.len().over(["on_day", "m_prev", "m_new"]).alias("batch_n"))
    E = E.with_columns(((pl.col("r_prev").abs() >= CAP) & (pl.col("batch_n") < BATCH)).alias("event"),
                       pl.Series("seg", C.segment(E["tau"].to_numpy()).tolist()), (pl.col("tau") // C.DAY).alias("day"))
    return E, Ct


def run() -> dict:
    E_all, Ct = build()
    E_all.write_parquet(C.out("events_all.parquet"))
    Ct.write_parquet(C.out("controls.parquet"))
    E = E_all.filter(pl.col("event") & (pl.col("seg") != ""))
    n_rtau0 = int((E["r_tau"] == 0).sum())
    E = E.filter(pl.col("r_tau") != 0)
    E = E.with_columns(pl.Series("y", clip_log(E["P24"].to_numpy() / E["F"].to_numpy())),
                       pl.Series("z", clip_log(E["P24"].to_numpy() / E["D"].to_numpy())))
    E = E.with_columns(pl.when(pl.col("P24").is_nan()).then(None).otherwise(pl.col("y")).alias("y"),
                       pl.when(pl.col("P24").is_nan()).then(None).otherwise(pl.col("z")).alias("z"))
    E.write_parquet(C.out("events.parquet"))
    res: dict = {"as_of": datetime.now(UTC).isoformat(timespec="seconds"), "n_events": E.height, "n_r_tau_zero_dropped": n_rtau0,
                 "n_by_seg": dict(E.group_by("seg").len().iter_rows())}
    seg = {s: E.filter(pl.col("seg") == s) for s in ("IS", "HO")}

    # ---- H-FIX-1 / H-FIX-5
    for hid, col, theta, key in (("H-FIX-1", "y", LN2, "p_gt"), ("H-FIX-5", "z", 0.0, "p_lt")):
        rr = {}
        for s, d in seg.items():
            d = d.drop_nulls(col)
            b = boot(d[col].to_numpy(), d["day"].to_numpy(), "median", theta)
            chk = C.cluster_mean(d[col].to_numpy() - theta, d["day"].to_numpy())
            rr[s] = {**b, "check_cluster_mean": chk, "n_trunc_closed": int(d["trunc24"].sum()), "share_P_le_0": float((d["P24"] <= 0).mean())}
        res[hid] = rr
    # ---- H-FIX-2
    P = match(E, Ct)
    P = P.with_columns([(pl.col(f"e_doi{h}") - pl.col(f"c_doi{h}")).alias(f"d{h}") for h in (8, 24, 72)])
    P.write_parquet(C.out("pairs.parquet"))
    rr = {}
    for s in ("IS", "HO"):
        d = P.filter((pl.col("seg") == s) & pl.col("d24").is_finite())
        r2 = cm(d["d24"].to_numpy(), d["day"].to_numpy())
        r2["arms"] = {"event_mean_doi24": float(d["e_doi24"].mean()) if d.height else None, "control_mean_doi24": float(d["c_doi24"].mean()) if d.height else None,
                      "how": dict(d.group_by("how").len().iter_rows()) if d.height else {}}
        for h in (8, 72):
            dd = P.filter((pl.col("seg") == s) & pl.col(f"d{h}").is_finite())
            r2[f"d{h}"] = cm(dd[f"d{h}"].to_numpy(), dd["day"].to_numpy())
        rr[s] = r2
    res["H-FIX-2"] = rr
    # ---- H-FIX-3 (+ placebo at the matched controls)
    rr = {}
    for s, d in seg.items():
        out = {}
        for h in (24, 72):
            dd = d.filter(pl.col(f"u{h}").is_finite())
            out[f"u{h}"] = cm(dd[f"u{h}"].to_numpy(), dd["day"].to_numpy())
        rr[s] = out
    bars_cache: dict[str, Bars | None] = {}

    def bars_of(sym: str) -> Bars | None:
        if sym not in bars_cache:
            h = by1h(sym)
            bars_cache[sym] = Bars(h) if h is not None and h.height else None
            if len(bars_cache) > 60:
                bars_cache.pop(next(iter(bars_cache)))
        return bars_cache[sym]

    PC = control_returns(P.select(pl.col("c_sym").alias("sym"), "c", pl.col("c_s").alias("s"), "seg", "day", pl.col("sym").alias("ev_sym"), "tau"),
                         bars_of)
    PC.write_parquet(C.out("placebo_u.parquet"))
    for s in ("IS", "HO"):
        d = PC.filter(pl.col("seg") == s)
        rr[s]["placebo"] = {f"u{h}": cm(d.filter(pl.col(f"cu{h}").is_finite())[f"cu{h}"].to_numpy(), d.filter(pl.col(f"cu{h}").is_finite())["day"].to_numpy()) for h in (24, 72)}
    res["H-FIX-3"] = rr
    # ---- H-FIX-4 (gated)
    is_med = res["H-FIX-1"]["IS"].get("stat")
    gate = bool(seg["IS"].height >= 100 and is_med is not None and is_med > LN2)
    res["H-FIX-4"] = {"gate_open": gate, "gate": {"is_events": seg["IS"].height, "is_median_y": is_med}}
    if gate:
        res["H-FIX-4"].update(run_fix4(E, P, bars_of))
    # ---- descriptives
    res["desc"] = descriptives(E)
    C.save("study.json", res)
    return res


def run_fix4(E: pl.DataFrame, P: pl.DataFrame, bars_of) -> dict:
    from ai_trader.research.carryx.basis import tbill
    from ai_trader.research.compare_build import dsr
    from ai_trader.research.ledger import n_trials

    U = universe()
    tb = tbill()
    btc = Bars(by1h("BTCUSDT"))
    bfu = funding("BTCUSDT")
    rows = []
    for ev in E.iter_rows(named=True):
        b = bars_of(ev["sym"])
        if b is None or not len(b.ts):
            continue
        st = U.get(ev["sym"], {})
        e = ev["tau"] + C.H1
        excl = bool(st.get("status") != "Trading" and int(st.get("end_ms") or 0) - e <= 14 * C.DAY)
        x = fix4_episode(ev, funding(ev["sym"]), b, btc, bfu, tb, e, ev["s"], ev["back_ts"] if ev["back_ts"] > 0 else None)
        if x is None:
            continue
        rows.append({"sym": ev["sym"], "tau": ev["tau"], "seg": ev["seg"], "day": ev["day"], "band": ev["band"], "excl14": excl, **x})
    F4 = pl.DataFrame(rows)
    F4.write_parquet(C.out("fix4.parquet"))
    # placebo: the same trade at the matched controls (entry c + 1 h, receiver of the control's payer, 24 h, no back-switch)
    pr = []
    for c in P.select("c_sym", "c", "c_s", "seg", "day").iter_rows(named=True):
        b = bars_of(c["c_sym"])
        if b is None or not len(b.ts):
            continue
        x = fix4_episode({"closed": U.get(c["c_sym"], {}).get("status") != "Trading"}, funding(c["c_sym"]), b, btc, bfu, tb, c["c"] + C.H1, c["c_s"], None)
        if x is not None:
            pr.append({"seg": c["seg"], "day": c["day"], **x})
    PL = pl.DataFrame(pr)
    N = n_trials("CARRY")
    out = {"n_trials_carry": N}
    for s in ("IS", "HO"):
        d = F4.filter((pl.col("seg") == s) & ~pl.col("excl14"))
        dall = F4.filter(pl.col("seg") == s)
        b = boot(d["X"].to_numpy(), d["day"].to_numpy(), "mean", 0.0)
        X = d["X"].to_numpy()
        mean_cost = float(d["cost"].mean()) if d.height else None
        out[s] = {**b, "dsr": dsr(X, N), "sharpe_per_episode": float(X.mean() / X.std(ddof=1)) if len(X) > 2 else None,
                  "components_mean": {k: float(d[k].mean()) for k in ("price", "hedge", "fund", "fund_hedge", "cost", "tbill", "net", "X", "gross_excess")} if d.height else {},
                  "cost_break_even_bp": 1e4 * float(d["gross_excess"].mean()) if d.height else None, "mean_cost_bp": 1e4 * mean_cost if mean_cost else None,
                  "median_X": float(np.median(X)) if len(X) else None, "mean_hold_d": float(d["hold_d"].mean()) if d.height else None,
                  "unexcluded": boot(dall["X"].to_numpy(), dall["day"].to_numpy(), "mean", 0.0, reps=2000),
                  "by_band": {int(k[0]): {"n": g.height, "mean_X": float(g["X"].mean())} for k, g in d.group_by(["band"])},
                  "placebo": boot(PL.filter(pl.col("seg") == s)["X"].to_numpy(), PL.filter(pl.col("seg") == s)["day"].to_numpy(), "mean", 0.0, reps=2000) if PL.height else None}
    return out


def descriptives(E: pl.DataFrame) -> dict:
    out = {}
    for s in ("IS", "HO"):
        d = E.filter(pl.col("seg") == s)
        o: dict = {"n": d.height, "days": d["day"].n_unique(), "perps": d["sym"].n_unique()}
        for h in (8, 72):
            dd = d.filter(pl.col(f"P{h}").is_not_nan())
            yh = clip_log(dd[f"P{h}"].to_numpy() / (dd["F"].to_numpy() * h / 24))
            o[f"median_y_{h}h_vs_F_scaled"] = float(np.median(yh)) if len(yh) else None
        dd = d.filter(pl.col("P24").is_not_nan())
        o["median_y_rprev"] = float(np.median(clip_log(dd["P24"].to_numpy() / dd["F_prev"].to_numpy()))) if dd.height else None
        o["P24_pct_q"] = {str(q): 100 * float(np.quantile(dd["P24"].to_numpy(), q)) for q in (0.1, 0.25, 0.5, 0.75, 0.9)} if dd.height else {}
        o["F_pct_median"] = 100 * float(dd["F"].median()) if dd.height else None
        o["D_pct_median"] = 100 * float(dd["D"].median()) if dd.height else None
        o["ratio_P_over_F_median"] = float(np.median(dd["P24"].to_numpy() / dd["F"].to_numpy())) if dd.height else None
        o["ratio_P_over_D_median"] = float(np.median(dd["P24"].to_numpy() / dd["D"].to_numpy())) if dd.height else None
        ds = dd.filter(pl.col("sig_e").is_finite())
        o["P24_in_4sigma4h_stops_q"] = {str(q): float(np.quantile(ds["P24"].to_numpy() / (8 * ds["sig_e"].to_numpy()), q)) for q in (0.25, 0.5, 0.75, 0.9)} if ds.height else {}
        o["hours_to_back_q"] = {str(q): float(np.nanquantile(d["hours_to_back"].to_numpy(), q)) for q in (0.25, 0.5, 0.75, 0.9)} if d.height else {}
        o["cap_share24_median"] = float(d["cap_share24"].drop_nans().median()) if d.height else None
        o["by_transition"] = {f"{a}->{b}": {"n": g.height, "median_y": float(g["y"].drop_nulls().median()) if g["y"].drop_nulls().len() else None,
                                            "median_z": float(g["z"].drop_nulls().median()) if g["z"].drop_nulls().len() else None}
                              for (a, b), g in d.group_by(["m_prev", "m_new"])}
        o["by_side"] = {("longs_pay" if k[0] > 0 else "shorts_pay"): {"n": g.height, "median_y": float(g["y"].drop_nulls().median()) if g["y"].drop_nulls().len() else None}
                        for k, g in d.group_by(["s"])}
        o["by_band"] = {int(k[0]): {"n": g.height, "median_y": float(g["y"].drop_nulls().median()) if g["y"].drop_nulls().len() else None,
                                    "median_P24_pct": 100 * float(g["P24"].drop_nans().median()) if g["P24"].drop_nans().len() else None}
                        for k, g in d.group_by(["band"])}
        out[s] = o
    return out


if __name__ == "__main__":
    print(json.dumps(C.jsonable(run()), indent=1, default=str)[:20000])
