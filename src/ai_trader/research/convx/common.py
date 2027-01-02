"""CONVX shared pieces (IDEATION-26 2027-01-02e, commit 6f68ac1, programme 4 CONVX; charter v4): the weekly grid, the trend
leg's weekly P&L marked at Friday 08:00 UTC, BTC's vol-standardised weekly move, the 7-day ATM straddle from the Deribit
month files, the break-even fits, the null families and the verdict rule.

Ids: D-CONVX-P (premise, descriptive) and MEC-CONVX-COST (mechanical, prior 0.233: is spec A's convexity cheaper than the
option market's?). OVL-CONVX-PAIR waits for D-TCAL-3 (not registered here).

CONSTRUCTION (stated before any CONVX statistic was computed):
  weeks     W = [F 08:00, F + 7 days 08:00) UTC for each Friday F (Deribit's weekly expiry). Cells by F: E1 2021-01-08 ..
            2022-12-30, E2 2023 .. 2024-06, E3 2024-07 .. 2026-06-26 (IS = E1-E3, llm_in_sample), HO F in 2026-07-03 ..
            2026-11-27 (clean_holdout; the last straddle settles 2026-12-04, the end of the BTC option marks on disk).
  trend     BETATR's BTC spec A leg: the BTCUSDT rows of betatr/series.npz (EDGE20's frozen Binance stream, 1 R per trade,
            net_r with the config costs), re-marked by BETATR's frozen common.trade_daily on a day grid shifted by 8 hours
            (every day boundary at 08:00 UTC instead of 00:00: the same marks at the last 1h close, the same entry cost and the
            same final increment to net_r), summed over the 7 days of W. Flat weeks count as 0 (primary: included).
  move      x_W = ln(C(F+7 08:00) / C(F 08:00)) / (sigma_1h x sqrt(168)), C = BTCUSDT 1h close known at the instant (BETATR's
            closes.npz, the stream's own bars), sigma_1h = the house robust_bc sigma (tfrisk.dchecks.robust_bc: lambda 0.94,
            4-sigma clip, bias correction) of the hourly log closes, the forecast made at the close of the bar opening at
            F 07:00 (known at F 08:00).
  straddle  long the call and the put of the expiry F + 7 at K = the strike nearest the Deribit index S0 among strikes with a
            call and a put row in the hour-07 snapshot of F (rows with trades in [07:00, 08:00); S0 = last_index of the
            snapshot's latest row); premium = sum of last_mark x last_index of the two rows (USD); Deribit fees: taker
            0.03 % of the index per leg capped at 12.5 % of the leg premium, delivery 0.015 % of S_T on the ITM leg capped at
            12.5 % of its payoff; payoff |S_T - K| (USD; inverse settlement converted at S_T); S_T = Deribit's delivery price
            (svix deliv file, 2024-11-21 onward) else the median last_index of the expiry day's rows with trades in
            [07:30, 08:00) (a 30-minute index average like Deribit's settlement), else the BTCUSDT close at 08:00.
            P_s = (payoff - premium - fees) / premium (per unit of premium). Usable iff |K / S0 - 1| <= 1 %.
  fits      P_t = a + b x^2 + d x (trend), P_s = a + b x^2 (straddle), OLS on the cell's usable weeks. BE = sqrt(-a / b)
            (weekly sigma units) when b > 0 and a < 0; 0 when a >= 0 and b > 0; the cap BE_CAP (6) when b <= 0 and a < 0
            (never breaks even on the data's range); 0 when b <= 0 and a >= 0. Delta = BE_s - BE_t.
  nulls     (i) shifted-move worlds: both legs paired with x from a week >= 26 weeks away (circular within the cell), centred
            at their median; (ii) 8-week circular block bootstrap of the paired weeks (x, P_t, P_s), centred at Delta (pivot);
            (iii) planted equal-cost worlds: 8-week blocks of (x, P_s, e_t) with P_t* = b_t (x*^2 - BE_s^2) + d_t x* + e_t*
            (the trend leg as a straddle with the option market's break-even plus the trend leg's real residual), not
            recentred (truth Delta = 0). Lines: hi = max q95, lo = min q05 over the three.

Inputs are read-only: betatr/series.npz, closes.npz, sideh/trades.npz, data/research/options (one month file at a time),
options_eth, svix/deliv_*.parquet, optrel/days_BTC.parquet, optw2/surface smiles. Outputs go to data/research/convx/ only.
Principle 1: no LLM decision is evaluated.
"""

from __future__ import annotations

import json
import math
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import numpy as np

from ai_trader.research.betatr import common as BC
from ai_trader.research.bystream import common as BS

ROOT = BC.ROOT
OUT = ROOT / "data" / "research" / "convx"
CAP = OUT / "append"
PROGRAMME = "CONVX"
VERSION = "convx.v1"
SEED = 20270126
H1, DAY = BC.H1, BC.DAY
SH = 8 * H1                                       # the 08:00 shift of the day grid
INF = BC.INF
ERAS = BC.ERAS
IS_ERAS = ("E1", "E2", "E3")
CELLS = ("IS", "E1", "E2", "E3", "HO")
HO_LAST_F = date(2026, 11, 27)
FIRST_F = {"BTC": date(2021, 1, 8), "ETH": date(2024, 11, 29)}
BE_CAP = 6.0
BLOCK_W = 8
SHIFT_MIN_W = 26
ATM_TOL = 0.01
TAKER_FEE, DELIV_FEE, FEE_CAP = 3e-4, 1.5e-4, 0.125
HALF_SPREAD = {"BTC": 0.023, "ETH": 0.017}       # OPTMS real half-spread, % of premium, 7-day ATM cell (arm only)
HAIRCUT = 0.5                                     # DCHK22
PRIOR = {"MEC-CONVX-COST": 0.233, "MEC-CONVX-COST-L": 0.233}
FAMILY = {"D-CONVX-P": "DESKAUD", "MEC-CONVX-COST": "tr_fac", "MEC-CONVX-COST-L": "tr_fac"}
SERIES_SHA16 = "61d5d2c7d9734951"
CORE_BASKET_SHA16 = "0a084aefc2d15319"
SIDEH_TRADES_SHA16 = "467bdeec6b2ace62"
RB1_EDGE20 = BC.RB1_EDGE20
iso, log, jsonable, sha_file = BS.iso, BS.log, BS.jsonable, BS.sha_file


def ms_of(d: date, h: int = 8) -> int:
    return int(datetime(d.year, d.month, d.day, tzinfo=UTC).timestamp() * 1000) + h * H1


def fridays(first: date, last: date, step: int = 7) -> list[date]:
    out, d = [], first
    while d <= last:
        out.append(d)
        d += timedelta(days=step)
    return out


def cell_of(F: date) -> str | None:
    t = ms_of(F, 8)
    for e in ("E1", "E2", "E3"):
        lo, hi = ERAS[e]
        if lo <= t < hi:
            return e
    if ERAS["HO"][0] <= t and F <= HO_LAST_F:
        return "HO"
    return None


def in_cell(cells: np.ndarray, cell: str) -> np.ndarray:
    cells = np.asarray(cells).astype(str)
    if cell == "IS":
        return np.isin(cells, IS_ERAS)
    return cells == cell


# ============================================================================ trend leg (pure; BETATR's frozen marks)
def trade_weeks(side: int, entry: float, stop: float, entry_ms: int, exit_ms: int, net: float, cl: np.ndarray, costs: dict) -> np.ndarray:
    """Daily R increments of one trade on the 08:00-anchored day grid (day j = [BOOK_START + j DAY + 8 h, + 1 day)), by BETATR's
    frozen common.trade_daily on times shifted by -8 h (the close grid shifted with them, so every mark is the same 1h close)."""
    ex = int(exit_ms) - SH if exit_ms < INF else INF
    return BC.trade_daily(int(side), float(entry), float(stop), int(entry_ms) - SH, ex, float(net), cl, costs, nd=BC.ND,
                          t0=BC.GRID_START - SH, start=BC.BOOK_START, day_end=BC.DAY_END - SH)


def week_day0(F: date) -> int:
    """Index of W's first day on the 08:00-anchored grid."""
    return int((ms_of(F, 8) - SH - BC.BOOK_START) // DAY)


def sum_weeks(daily: np.ndarray, Fs: list[date], days: int = 7) -> np.ndarray:
    out = np.full(len(Fs), np.nan)
    for i, F in enumerate(Fs):
        d0 = week_day0(F)
        if 0 <= d0 and d0 + days <= len(daily):
            out[i] = float(daily[d0:d0 + days].sum())
    return out


def in_position_share(entry_ms: np.ndarray, exit_ms: np.ndarray, Fs: list[date], days: int = 7) -> np.ndarray:
    """Share of W's hours with at least one open trade (open trades run to BETATR's grid end)."""
    out = np.zeros(len(Fs))
    ex = np.where(np.asarray(exit_ms) >= INF, BC.DAY_END, exit_ms)
    for i, F in enumerate(Fs):
        t0 = ms_of(F, 8)
        hrs = t0 + np.arange(24 * days, dtype=np.int64) * H1
        on = np.zeros(len(hrs), bool)
        for a, b in zip(entry_ms, ex, strict=True):
            if a < t0 + days * DAY and b > t0:
                on |= (hrs + H1 > a) & (hrs < b)
        out[i] = on.mean()
    return out


# ============================================================================ the move
def house_sigma(cl: np.ndarray) -> np.ndarray:
    """sigma_1h forecast per hour index h (made at the close of the bar opening at GRID_START + h H1) on the ffilled close grid."""
    from ai_trader.research.tfrisk.dchecks import robust_bc

    c = np.asarray(cl, float)
    first = int(np.argmax(np.isfinite(c)))
    r = np.full(len(c), np.nan)
    r[first + 1:] = np.diff(np.log(c[first:]))
    out = np.full(len(c), np.nan)
    out[first:] = np.sqrt(robust_bc(r[first:]))
    return out


def moves(cl: np.ndarray, sig: np.ndarray, Fs: list[date], days: int = 7) -> dict:
    t0 = np.asarray([ms_of(F, 8) for F in Fs], np.int64)
    t1 = t0 + days * DAY
    c0, c1 = BC.close_at(cl, t0), BC.close_at(cl, t1)
    i = ((t0 - BC.GRID_START) // H1 - 1).astype(np.int64)
    s = sig[np.clip(i, 0, len(sig) - 1)] * math.sqrt(24 * days)
    lr = np.log(c1 / c0)
    return {"lr": lr, "sig": s, "x": lr / s, "c0": c0, "c1": c1}


# ============================================================================ the straddle (pure on arrays)
def pick_straddle(strike: np.ndarray, cp: np.ndarray, mark: np.ndarray, index: np.ndarray, ts: np.ndarray, S0: float) -> dict | None:
    """K nearest S0 among strikes with a call and a put row (one row per instrument: the hour-07 aggregate). Returns K, the
    two legs' USD premiums, their mark timestamps."""
    best = None
    for K in np.unique(strike):
        c = np.where((strike == K) & (cp == "C"))[0]
        p = np.where((strike == K) & (cp == "P"))[0]
        if len(c) == 0 or len(p) == 0:
            continue
        ic, ip = c[np.argmax(ts[c])], p[np.argmax(ts[p])]
        dist = abs(K - S0)
        if best is None or dist < best[0]:
            best = (dist, float(K), ic, ip)
    if best is None:
        return None
    _, K, ic, ip = best
    return {"K": K, "prem_c": float(mark[ic] * index[ic]), "prem_p": float(mark[ip] * index[ip]), "ts_c": int(ts[ic]), "ts_p": int(ts[ip])}


def straddle_pnl(K: float, prem_c: float, prem_p: float, S0: float, ST: float, fees: bool = True, half_spread: float = 0.0) -> float:
    """Net USD P&L per unit of premium of a long straddle held to settlement."""
    prem = prem_c + prem_p
    pay_c, pay_p = max(ST - K, 0.0), max(K - ST, 0.0)
    cost = prem * half_spread
    if fees:
        cost += min(TAKER_FEE * S0, FEE_CAP * prem_c) + min(TAKER_FEE * S0, FEE_CAP * prem_p)
        cost += min(DELIV_FEE * ST, FEE_CAP * pay_c) if pay_c > 0 else 0.0
        cost += min(DELIV_FEE * ST, FEE_CAP * pay_p) if pay_p > 0 else 0.0
    return (pay_c + pay_p - prem - cost) / prem


# ============================================================================ fits (pure, vectorised over rows)
def ols_rows(Y: np.ndarray, X: np.ndarray) -> np.ndarray:
    """Row-wise OLS: Y (k, n), X (k, n, p) -> coefficients (k, p). Singular rows give NaN."""
    Y = np.atleast_2d(Y)
    if X.ndim == 2:
        X = X[None]
    XtX = np.einsum("knp,knq->kpq", X, X)
    Xty = np.einsum("knp,kn->kp", X, Y)
    out = np.full((Y.shape[0], X.shape[2]), np.nan)
    det = np.linalg.det(XtX)
    ok = np.abs(det) > 1e-12
    if ok.any():
        out[ok] = np.linalg.solve(XtX[ok], Xty[ok][..., None])[..., 0]
    return out


def design(x: np.ndarray, trend: bool) -> np.ndarray:
    x = np.atleast_2d(x)
    cols = [np.ones_like(x), x * x] + ([x] if trend else [])
    return np.stack(cols, axis=-1)


def be(a: np.ndarray, b: np.ndarray, cap: float = BE_CAP) -> np.ndarray:
    a, b = np.asarray(a, float), np.asarray(b, float)
    with np.errstate(invalid="ignore", divide="ignore"):
        v = np.where(b > 0, np.where(a < 0, np.sqrt(np.maximum(-a, 0.0) / np.where(b > 0, b, 1.0)), 0.0), np.where(a < 0, cap, 0.0))
    v = np.minimum(v, cap)
    return np.where(np.isfinite(a) & np.isfinite(b), v, np.nan)


def fit_pair(x: np.ndarray, Pt: np.ndarray, Ps: np.ndarray) -> dict:
    """Both fits on (k, n) rows; returns coefficients, the two break-evens and Delta per row."""
    ct = ols_rows(Pt, design(x, True))
    cs = ols_rows(Ps, design(x, False))
    bt, bs = be(ct[:, 0], ct[:, 1]), be(cs[:, 0], cs[:, 1])
    return {"ct": ct, "cs": cs, "be_t": bt, "be_s": bs, "delta": bs - bt}


# ============================================================================ null families
def block_idx(n: int, k: int, rng, L: int = BLOCK_W) -> np.ndarray:
    """Circular L-week block bootstrap indices (k, n)."""
    nb = int(np.ceil(n / L))
    st = rng.integers(0, n, (k, nb))
    idx = (st[:, :, None] + np.arange(L)[None, None, :]) % n
    return idx.reshape(k, nb * L)[:, :n]


def shift_draws(n: int, k: int, rng, min_w: int = SHIFT_MIN_W) -> np.ndarray:
    if n <= 2 * min_w:
        return rng.integers(1, max(n, 2), k)
    return rng.integers(min_w, n - min_w + 1, k)


def fam_shift(x, Pt, Ps, k, rng) -> np.ndarray:
    n = len(x)
    s = shift_draws(n, k, rng)
    X = np.stack([np.roll(x, int(v)) for v in s])
    return fit_pair(X, np.broadcast_to(Pt, X.shape), np.broadcast_to(Ps, X.shape))["delta"]


def fam_boot(x, Pt, Ps, k, rng) -> np.ndarray:
    J = block_idx(len(x), k, rng)
    return fit_pair(x[J], Pt[J], Ps[J])["delta"]


def planted(x, Pt, Ps, k, rng, shift: float = 0.0) -> np.ndarray:
    """Planted worlds: P_t* = b_t (x*^2 - (BE_s - shift)^2) + d_t x* + e_t* with the straddle resampled with x; returns Delta*
    (truth = shift). Uses the cell's own fits internally (nothing leaves but the distribution)."""
    f = fit_pair(x[None], Pt[None], Ps[None])
    a, b, d = f["ct"][0]
    e = Pt - (a + b * x * x + d * x)
    be0 = float(f["be_s"][0]) - shift
    J = block_idx(len(x), k, rng)
    xs = x[J]
    bb = b if b > 0 else abs(b) + 1e-9
    Pt_s = bb * (xs * xs - be0 * be0) + d * xs + e[J]
    return fit_pair(xs, Pt_s, Ps[J])["delta"]


def random_entry_legs(cl: np.ndarray, entry_ms: np.ndarray, exit_ms: np.ndarray, sf: np.ndarray, cost_r: np.ndarray, Fs: list[date],
                      k: int, rng, days: int = 7) -> np.ndarray:
    """Random-entry trend legs matched on holding period: each trade re-entered at a uniformly random hour of its own era with a
    random side, held for its real number of hours (open trades: to BETATR's grid end), P&L = side x log move / stop fraction minus
    its round-trip cost in R; weekly sums on the 08:00 grid (k worlds x weeks). No stop logic (gross path P&L)."""
    lc = np.log(np.asarray(cl, float))
    t0 = BC.GRID_START
    wk0 = np.asarray([(ms_of(F, 8) - t0) // H1 for F in Fs], np.int64)
    wk1 = wk0 + 24 * days
    out = np.zeros((k, len(Fs)))
    ex = np.where(np.asarray(exit_ms) >= INF, BC.DAY_END, exit_ms)

    def px(u):
        return lc[np.clip(u - 1, 0, len(lc) - 1)]

    for i in range(len(entry_ms)):
        h = int(max(1, (ex[i] - entry_ms[i]) // H1))
        era = next((e for e in ("E1", "E2", "E3", "HO") if ERAS[e][0] <= entry_ms[i] < ERAS[e][1]), None)
        if era is None:
            continue
        lo = (max(ERAS[era][0], BC.BOOK_START) - t0) // H1
        hi = (min(ERAS[era][1], BC.DAY_END) - t0) // H1 - h
        if hi <= lo:
            continue
        s = rng.integers(lo, hi, k)
        e = s + h
        sd = rng.choice(np.asarray([-1.0, 1.0]), k)
        j = np.where((wk1 > lo) & (wk0 < hi + h))[0]
        for jj in j:
            a = np.maximum(s, wk0[jj])
            b = np.minimum(e, wk1[jj])
            on = b > a
            out[:, jj] += np.where(on, sd * (px(b) - px(a)) / sf[i], 0.0)
            first = (s >= wk0[jj]) & (s < wk1[jj])
            out[:, jj] -= np.where(first, cost_r[i], 0.0)
    return out


def fam_random_entry(x, Ps, R: np.ndarray) -> np.ndarray:
    """Delta with the trend leg replaced by each random-entry world's weekly P&L (rows of R on the cell's weeks)."""
    X = np.broadcast_to(x, R.shape)
    return fit_pair(X, R, np.broadcast_to(Ps, R.shape))["delta"]


def q(v: np.ndarray, p: float) -> float:
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    return float(np.quantile(v, p)) if len(v) else float("nan")


def family_lines(x, Pt, Ps, rng, k_shift: int = 1000, k_boot: int = 2000, k_plant: int = 2000, R: np.ndarray | None = None) -> dict:
    """Centred lines per family and the widest. The real Delta is used inside (the bootstrap pivot) and never returned. R: the
    cell's random-entry legs (worlds x weeks), a fourth family centred at its median."""
    d0 = float(fit_pair(x[None], Pt[None], Ps[None])["delta"][0])
    sh = fam_shift(x, Pt, Ps, k_shift, rng)
    bo = fam_boot(x, Pt, Ps, k_boot, rng)
    pl = planted(x, Pt, Ps, k_plant, rng)
    fam = {"shift": sh - np.nanmedian(sh), "boot": bo - d0, "plant": pl}
    if R is not None:
        re = fam_random_entry(x, Ps, R)
        fam["random_entry"] = re - np.nanmedian(re)
    L = {f: {"q05": q(v, 0.05), "q95": q(v, 0.95), "finite": float(np.isfinite(v).mean()), "capped": float((np.abs(v) >= BE_CAP - 1e-9).mean())}
         for f, v in fam.items()}
    return {"fam": L, "hi": max(v["q95"] for v in L.values()), "lo": min(v["q05"] for v in L.values())}


# ============================================================================ verdict (pure, unit-tested)
def verdict(cells: dict) -> dict:
    """cells[c] = {delta, hi, lo} and, for IS, {b_t, b_line}. Premise fix (disclosed): hi / lo are the widest over the
    bootstrap pivot and the planted equal-cost family; the shifted-move and random-entry families set b_line (the widest q95 of
    the trend leg's x^2 coefficient in worlds without timing convexity). IS supports iff Delta_IS > 0, Delta_IS > hi_IS, at
    least two of E1-E3 have Delta > hi_era, and b_t_IS > b_line_IS (the trend leg carries convexity to price); contradicts iff
    Delta_IS < lo_IS; HO supports iff IS supports and Delta_HO > max(0, hi_HO); HO contradicts iff Delta_HO < lo_HO."""
    c = cells["IS"]
    n_era = sum(1 for e in IS_ERAS if cells[e]["delta"] > cells[e]["hi"])
    conv = c.get("b_t", float("inf")) > c.get("b_line", float("-inf"))
    sup = c["delta"] > 0 and c["delta"] > c["hi"] and n_era >= 2 and conv
    con = c["delta"] < c["lo"]
    v_is = "supports" if sup else ("contradicts" if con else "inconclusive")
    h = cells["HO"]
    v_ho = "supports" if (v_is == "supports" and h["delta"] > max(0.0, h["hi"])) else ("contradicts" if h["delta"] < h["lo"] else "inconclusive")
    return {"llm_in_sample": v_is, "clean_holdout": v_ho, "n_eras_above": n_era, "convexity_precondition": bool(conv)}


def fixed_lines(fam: dict) -> dict:
    """Premise fix: Delta's lines from the two families that generate Delta near its truth (bootstrap pivot, planted equal cost)."""
    return {"hi": max(fam["boot"]["q95"], fam["plant"]["q95"]), "lo": min(fam["boot"]["q05"], fam["plant"]["q05"])}


def b_null(x, Pt, rng, k: int = 1000, R: np.ndarray | None = None) -> dict:
    """q95 of the trend leg's x^2 coefficient in shifted-move worlds (and random-entry worlds when R is given)."""
    s = shift_draws(len(x), k, rng)
    X = np.stack([np.roll(x, int(v)) for v in s])
    b_sh = ols_rows(np.broadcast_to(Pt, X.shape), design(X, True))[:, 1]
    out = {"shift_q95": q(b_sh, 0.95)}
    if R is not None:
        b_re = ols_rows(R, design(np.broadcast_to(x, R.shape), True))[:, 1]
        out["random_entry_q95"] = q(b_re, 0.95)
    out["b_line"] = max(out.values())
    return out


# ============================================================================ IO
def guard(p: Path) -> Path:
    s = str(Path(p).resolve()).replace("\\", "/")
    if "/data/lake" in s or "/data/research/options" in s or "/deribit_ticks" in s:
        raise PermissionError("never write to the lake or the option history")
    if "/data/research/convx" not in s:
        raise PermissionError(f"refusing to write {p} (outputs go to data/research/convx/)")
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    return Path(p)


def save(name: str, obj) -> Path:
    p = guard(OUT / name)
    p.write_text(json.dumps(jsonable(obj), indent=1, default=str) + "\n", encoding="utf-8", newline="\n")
    return p


def load(name: str):
    return json.loads((OUT / name).read_text(encoding="utf-8"))


def save_npz(name: str, **arr) -> Path:
    p = guard(OUT / name)
    np.savez_compressed(p, **arr)
    return p


def load_npz(name: str) -> dict:
    f = np.load(OUT / name, allow_pickle=False)
    return {k: f[k] for k in f.files}


def gate() -> dict:
    """RB-1: refuse to run before premise.json exists with every check passed and its inputs unchanged."""
    p = OUT / "premise.json"
    if not p.is_file():
        raise SystemExit("CONVX: premise.json missing (run convx.premise first; RB-1)")
    pr = json.loads(p.read_text(encoding="utf-8"))
    if not pr.get("all_pass"):
        raise SystemExit(f"CONVX: premise checks did not pass (RB-1): {[k for k, v in pr.get('checks', {}).items() if not v]}")
    for rel, h in (pr.get("sha256") or {}).items():
        if sha_file(ROOT / rel) != h:
            raise SystemExit(f"CONVX: input {rel} changed since the premise (RB-1)")
    return pr


def diary(kind: str, title: str, body: str, hyps=()) -> dict:
    return BS.diary(kind, title, body, hyps=hyps, tags=(PROGRAMME,), cap_dir=CAP)


def record(hid: str, segment: str, verdict_: str, metrics: dict, note: str, data: str = "") -> dict:
    return BS.record(hid, segment, verdict_, metrics, note, data=data, programme=PROGRAMME, version=VERSION, cap_dir=CAP)
