"""OPTX build: every book's trades, daily marked equity and weekly P&L (registered block OPTX, commit 3c12936).

Books (cells), each a USD 250k book in % of capital:
  S1_<coin>          H-OPTX-1  always-on short Friday-weekly ATM straddle, daily 08:00 perp hedge
  S2_<coin>          H-OPTX-2  S1 gated: BTC v0 cell not R7 / R8 and own 24h RV < trailing-90d p80
  S3_<coin>          H-OPTX-3  vega-matched short 25-delta strangle, same hedge
  T4_<coin>_<tf>     H-OPTX-4  long ~30d ATM call / put on the TRX EW sign, 0.5 % premium budget, roll at DTE <= 7 / flip
  P4_<coin>_<tf>               the perp version (TRX lev_path), vol-matched to T4 on IS (baseline, not a candidate)
  C5_<coin>_<tf>     H-OPTX-5  S1 when |z| < 0.5 + T4 held only while |z| >= 1 (z = TSMOM60 z)
Cost variants: base, x15 (option half-spread / fees / delivery / hedge x 1.5), maker (hedge 2 bp).

    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.optx_build      -> data/research/optx/*.parquet
"""

from __future__ import annotations

import json
import sys
import time
from datetime import date, timedelta

import numpy as np
import polars as pl

from ai_trader.research import optx_core as C
from ai_trader.research import optx_data as D
from ai_trader.research.volx_core import perp_path

CAP = 250_000.0
CAPS = (100_000.0, 250_000.0, 1_000_000.0)
COSTS = {"base": (1.0, C.TAKER_HEDGE), "x15": (1.5, 1.5 * C.TAKER_HEDGE), "maker": (1.0, C.MAKER_HEDGE)}
TFS = ("4h", "1d")
T_DAYS = 7
PREM_BUDGET = 0.005
GAPS = (-0.30, 0.30)


def half_beta() -> list[float]:
    return json.loads((D.ROOT / "data" / "research" / "volx" / "half_model.json").read_text())["beta"]


class Ctx:
    """Per-coin inputs."""

    def __init__(self, coin: str, L, beta: list[float]):
        self.coin = coin
        self.h = D.perp_hourly(coin, L)
        self.ms = self.h["ms"].to_numpy().astype(np.int64)
        self.op = self.h["open"].to_numpy().astype(float)
        by_first = int(self.h.filter(pl.col("venue") == "bybit")["ms"].min())
        self.t_split = by_first
        self.f_ms, self.f_rate = D.funding(coin, by_first, L)
        self.kms, self.fits = D.svi_fits(coin, L)
        self.rv = D.rv24_at_0800(self.h)
        self.trend = {tf: D.trend_signals(self.h, tf) for tf in TFS}
        self.beta = beta

    def S_at(self, t: int) -> float | None:
        j = int(np.searchsorted(self.ms, t))
        return float(self.op[j]) if j < len(self.ms) and self.ms[j] == t else None

    def fit(self, t: int) -> dict | None:
        return D.fit_at(self.kms, self.fits, t)


# ====================================================================== short-vol entries
def straddle_entry(ctx: Ctx, E: date, S0p: float) -> dict | None:
    """ATM straddle legs at entry: BTC prints (vols_study.straddle_entry) else the SVI smile. Legs {cp, K, iv, mid, half}."""
    X = E + timedelta(days=T_DAYS)
    if ctx.coin == "BTC":
        e = D.btc_print_entry(E, X)
        if e is not None:
            return {"src": "prints", "S0": e["S0"], "legs": [{"cp": cp, "K": e["K"], "iv": e["iv"], "mid": e[f"mid_{cp}"], "half": e[f"half_{cp}"]}
                                                               for cp in "CP"]}
    f = ctx.fit(D.ms_of(E))
    if f is None:
        return None
    K = C.listed_strike(ctx.coin, S0p, S0p)
    legs = []
    for cp in "CP":
        iv = C.smile_iv(f, S0p, K, T_DAYS)
        mid = C.b76(S0p, K, iv, T_DAYS / C.YEAR, cp)
        legs.append({"cp": cp, "K": K, "iv": iv, "mid": mid, "half": C.half_from_model(ctx.beta, mid, S0p, K, T_DAYS, iv)})
    return {"src": "svi", "S0": S0p, "legs": legs}


def delta_strike(f: dict, S: float, t_days: float, delta: float, cp: str) -> float:
    K = S
    for _ in range(6):
        iv = C.smile_iv(f, S, K, t_days)
        K = C.strike_from_delta(S, iv, t_days / C.YEAR, delta, cp)
    return K


def strangle_entry(ctx: Ctx, E: date, S0p: float) -> dict | None:
    X = E + timedelta(days=T_DAYS)
    f = ctx.fit(D.ms_of(E))
    if f is None:
        return None
    Ks = {"C": C.listed_strike(ctx.coin, S0p, delta_strike(f, S0p, T_DAYS, 0.25, "C")),
          "P": C.listed_strike(ctx.coin, S0p, delta_strike(f, S0p, T_DAYS, -0.25, "P"))}
    if ctx.coin == "BTC":
        pr = D.btc_strike_prints(E, X, Ks)
        if pr is not None:
            return {"src": "prints", "S0": float(np.mean([pr[c]["S0"] for c in "CP"])),
                    "legs": [{"cp": cp, "K": Ks[cp], "iv": pr[cp]["iv"], "mid": pr[cp]["mid"], "half": pr[cp]["half"]} for cp in "CP"]}
    legs = []
    for cp in "CP":
        iv = C.smile_iv(f, S0p, Ks[cp], T_DAYS)
        mid = C.b76(S0p, Ks[cp], iv, T_DAYS / C.YEAR, cp)
        legs.append({"cp": cp, "K": Ks[cp], "iv": iv, "mid": mid, "half": C.half_from_model(ctx.beta, mid, S0p, Ks[cp], T_DAYS, iv)})
    return {"src": "svi", "S0": S0p, "legs": legs}


def unit_vega(e: dict) -> float:
    return sum(C.b76_vega(e["S0"], lg["K"], lg["iv"], T_DAYS / C.YEAR) for lg in e["legs"])


def short_trade(ctx: Ctx, e: dict, q: float, S: np.ndarray, t0: int, cm: float, hcost: float) -> dict:
    """Net USD of a short multi-leg position (q coins per leg) held to expiry with the daily hedge; daily marks (k = 24 ..
    144 h, then settlement), hourly IM peak / mean, gap stress one day after entry."""
    coin, S0 = ctx.coin, e["S0"]
    legs = [{**lg, "q": -q} for lg in e["legs"]]
    hp = C.hedge_legs(S, legs, T_DAYS, 24, coin, hcost)
    fc = C.funding_cum(hp["pos"], S, t0, ctx.f_ms, ctx.f_rate)
    prem, fee = 0.0, 0.0
    for lg in e["legs"]:
        bid = C.round_px(lg["mid"] - cm * lg["half"], S0, "sell")
        lg["bid"] = bid
        prem += bid
        fee += cm * C.option_fee(S0, bid)
    ST = float(S[-1])
    pay = sum(max(ST - lg["K"], 0.0) if lg["cp"] == "C" else max(lg["K"] - ST, 0.0) for lg in e["legs"])
    deliv = cm * sum(C.delivery_fee(ST, max(ST - lg["K"], 0.0) if lg["cp"] == "C" else max(lg["K"] - ST, 0.0)) for lg in e["legs"])
    nh = len(S) - 1
    net = q * (prem - fee - pay - deliv) + hp["cum_pnl"][nh] - hp["cum_cost"][nh] - fc[nh]
    # daily marks with the then-current smile (mid), IV per day reused for the hourly margin of that day
    marks, im = [], np.zeros(nh)
    day_iv = {}
    for d in range(T_DAYS):
        f = ctx.fit(t0 + d * 24 * C.H_MS)
        day_iv[d] = [C.smile_iv(f, float(S[d * 24]), lg["K"], T_DAYS - d) if (f is not None and d > 0) else lg["iv"] for lg in e["legs"]]
    for k in range(nh):
        d = k // 24
        tau = (nh - k) / 24 / C.YEAR
        val_legs = [C.b76(float(S[k]), lg["K"], iv, tau, lg["cp"]) for lg, iv in zip(e["legs"], day_iv[d], strict=True)]
        im[k] = q * sum(C.im_short(lg["cp"], float(S[k]), lg["K"], v) for lg, v in zip(e["legs"], val_legs, strict=True)) \
            + C.perp_im(hp["pos"][k] * S[k])
        if k > 0 and k % 24 == 0:
            marks.append(q * (prem - fee - sum(val_legs)) + hp["cum_pnl"][k] - hp["cum_cost"][k] - fc[k])
    marks.append(net)
    # gap stress at k = 24 (after the hedge reset): S x (1 + g), IV x {1, 1.5}
    k = 24
    S1 = float(S[k])
    tau = (nh - k) / 24 / C.YEAR
    v_now = sum(C.b76(S1, lg["K"], iv, tau, lg["cp"]) for lg, iv in zip(e["legs"], day_iv[1], strict=True))
    gap = {}
    for g in GAPS:
        for m in (1.0, 1.5):
            v_sh = sum(C.b76(S1 * (1 + g), lg["K"], iv * m, tau - 1 / C.YEAR / 24, lg["cp"]) for lg, iv in zip(e["legs"], day_iv[1], strict=True))
            gap[f"gap{int(g * 100):+d}_iv{m}"] = (-q * (v_sh - v_now) + hp["pos"][k] * S1 * g) / CAP * 100
    return {"net_usd": float(net), "prem_usd": q * prem, "fee_usd": q * fee, "pay_usd": q * pay, "deliv_usd": q * deliv,
            "hedge_pnl": float(hp["cum_pnl"][nh]), "hedge_cost": float(hp["cum_cost"][nh]), "funding": float(fc[nh]),
            "marks_usd": marks, "im_peak": float(im.max()), "im_mean": float(im.mean()), "S_T": ST, **gap}


def build_short(ctx: Ctx, kind: str) -> tuple[list[dict], list[dict]]:
    rows, marks = [], []
    for E in D.fridays():
        t0 = D.ms_of(E)
        S = perp_path(ctx.ms, ctx.op, t0, T_DAYS)
        base = {"coin": ctx.coin, "kind": kind, "entry": E, "segment": D.segment(E), "year": E.year}
        if S is None:
            rows.append({**base, "status": "no_path"})
            continue
        e = straddle_entry(ctx, E, float(S[0])) if kind == "straddle" else strangle_entry(ctx, E, float(S[0]))
        if e is None:
            rows.append({**base, "status": "no_price"})
            continue
        S0 = e["S0"]
        q_raw = CAP / S0
        if kind == "strangle":
            ea = straddle_entry(ctx, E, float(S[0]))
            if ea is None:
                rows.append({**base, "status": "no_price"})
                continue
            q_raw = CAP / ea["S0"] * unit_vega(ea) / max(unit_vega(e), 1e-12)
        q = C.contracts(q_raw, ctx.coin)
        if q <= 0:
            rows.append({**base, "status": "zero_size"})
            continue
        cap_q = {int(c): C.contracts((c / S0) * (q_raw / (CAP / S0)), ctx.coin) for c in CAPS}
        vol = {}
        if ctx.coin == "BTC":
            vol = {f"vol_{lg['cp']}": D.btc_leg_volume(E, E + timedelta(days=T_DAYS), lg["K"], lg["cp"]) for lg in e["legs"]}
        info = {**base, "status": "ok", "src": e["src"], "S0": S0, "q": q, **{f"q_{k}": v for k, v in cap_q.items()},
                "K_C": e["legs"][0]["K"], "K_P": e["legs"][1]["K"], "iv_C": e["legs"][0]["iv"], "iv_P": e["legs"][1]["iv"],
                "mid_usd": sum(lg["mid"] for lg in e["legs"]), "half_usd": sum(lg["half"] for lg in e["legs"]), **vol}
        for cv, (cm, hc) in COSTS.items():
            r = short_trade(ctx, {**e, "legs": [dict(lg) for lg in e["legs"]]}, q, S, t0, cm, hc)
            rows.append({**info, "cost": cv, **{k: v for k, v in r.items() if k != "marks_usd"},
                         "net_pct": r["net_usd"] / CAP * 100})
            for j, m in enumerate(r["marks_usd"]):
                marks.append({"coin": ctx.coin, "kind": kind, "cost": cv, "entry": E, "day": E + timedelta(days=j + 1), "pct": m / CAP * 100})
    return rows, marks


# ====================================================================== trend options book
def expiry_30(t: int) -> int:
    """Friday 08:00 nearest t + 30 days (ties -> later)."""
    tgt = t + 30 * C.DAY_MS
    d = D.day_of(tgt)
    best = None
    for k in range(-7, 8):
        dd = d + timedelta(days=k)
        if dd.weekday() == 4:
            m = D.ms_of(dd)
            if best is None or abs(m - tgt) < abs(best - tgt) or (abs(m - tgt) == abs(best - tgt) and m > best):
                best = m
    return best


def option_px(ctx: Ctx, t: int, S: float, K: float, exp_ms: int, cp: str) -> tuple[float, float, float] | None:
    f = ctx.fit(t)
    if f is None:
        return None
    dte = (exp_ms - t) / C.DAY_MS
    iv = C.smile_iv(f, S, K, dte)
    mid = C.b76(S, K, iv, dte / C.YEAR, cp)
    return mid, C.half_from_model(ctx.beta, mid, S, K, dte, iv), iv


def trend_book(ctx: Ctx, tf: str, cm: float, gate_z: bool | str, cap: float = CAP) -> dict:
    """Long-option trend book on the TRX EW sign. Returns daily equity (08:00 marks, % of CAP), trade log, the Friday
    gap-stress rows and premium-at-risk. gate_z: False, True / 'z' (|TSMOM60 z| >= 1) or 'ew' (|EW| >= 1, reported reading)."""
    tr = ctx.trend[tf]
    dec = tr["cts"]
    first = int(np.argmax(np.isfinite(tr["ew"])))
    t_start = int(dec[first])
    days = [D.ms_of(D.day_of(t_start) + timedelta(days=1))]
    t_end = D.ms_of(D.LAST_FRI + timedelta(days=7))
    while days[-1] + C.DAY_MS <= t_end:
        days.append(days[-1] + C.DAY_MS)
    events = sorted([(int(t), 0) for t in dec[first:] if t_start <= t <= t_end] + [(t, 1) for t in days])
    cash, pos = 0.0, None
    eq, trades, gaps, prem_risk = [], [], [], []

    def close(t, S, why):
        nonlocal cash, pos
        px = option_px(ctx, t, S, pos["K"], pos["exp"], pos["cp"])
        if px is None:
            mid, half = max(S - pos["K"], 0) if pos["cp"] == "C" else max(pos["K"] - S, 0), 0.0
        else:
            mid, half, _ = px
        bid = C.round_px(mid - cm * half, S, "sell") if mid > 0 else 0.0
        fee = cm * C.option_fee(S, bid)
        cash += pos["q"] * (bid - fee)
        trades.append({"t_in": pos["t"], "t_out": t, "cp": pos["cp"], "q": pos["q"], "cost_in": pos["cost"], "proceeds": pos["q"] * (bid - fee),
                       "why": why, "pnl_usd": pos["q"] * (bid - fee) - pos["cost"]})
        pos = None

    for t, typ in events:
        S = ctx.S_at(t)
        if S is None:
            if typ == 1 and eq:
                eq.append((t, eq[-1][1]))
            continue
        if typ == 1:
            val = 0.0
            if pos is not None:
                px = option_px(ctx, t, S, pos["K"], pos["exp"], pos["cp"])
                val = pos["q"] * (px[0] if px else 0.0)
                if D.day_of(t).weekday() == 4:
                    f = ctx.fit(t)
                    dte = (pos["exp"] - t) / C.DAY_MS
                    if f is not None:
                        g = {}
                        for gg in GAPS:
                            for m in (1.0, 1.5):
                                iv = C.smile_iv(f, S, pos["K"], dte)
                                v1 = pos["q"] * C.b76(S * (1 + gg), pos["K"], iv * m, max(dte - 1 / 24, 0) / C.YEAR, pos["cp"])
                                g[f"gap{int(gg * 100):+d}_iv{m}"] = (v1 - val) / cap * 100
                        gaps.append({"t": t, **g})
            prem_risk.append(val / cap * 100)
            eq.append((t, (cash + val) / cap * 100))
            continue
        s = D.sig_at(tr, t, "ew")
        want = 0 if not np.isfinite(s) else int(np.sign(s))
        if gate_z:
            z = D.sig_at(tr, t, "ew" if gate_z == "ew" else "z")
            if not (np.isfinite(z) and abs(z) >= 1.0 - 1e-9):
                want = 0
        if pos is not None:
            dte = (pos["exp"] - t) / C.DAY_MS
            sgn = 1 if pos["cp"] == "C" else -1
            if want == 0:
                close(t, S, "flat")
            elif want != sgn:
                close(t, S, "flip")
            elif dte <= 7:
                close(t, S, "roll")
        if pos is None and want != 0:
            exp = expiry_30(t)
            K = C.listed_strike(ctx.coin, S, S)
            cp = "C" if want > 0 else "P"
            px = option_px(ctx, t, S, K, exp, cp)
            if px is None:
                continue
            mid, half, iv = px
            ask = C.round_px(mid + cm * half, S, "buy")
            fee = cm * C.option_fee(S, ask)
            q = C.contracts(PREM_BUDGET * cap / (ask + fee), ctx.coin)
            if q <= 0:
                continue
            cash -= q * (ask + fee)
            pos = {"t": t, "K": K, "exp": exp, "cp": cp, "q": q, "iv": iv, "cost": q * (ask + fee)}
    return {"eq": eq, "trades": trades, "gaps": gaps, "prem_risk": prem_risk}


# ====================================================================== perp trend book (baseline)
def perp_book(ctx: Ctx, tf: str, cost: float) -> list[tuple[int, float]]:
    """TRX lev_path book on the same EW signal: per bar (open ms, P&L in risk units) = lev x ln(O_{j+1} / O_j) - cost
    |d lev| - lev x funding settled in (ts_j, ts_{j+1}]."""
    from ai_trader.research.trx_rules import lev_path

    tr = ctx.trend[tf]
    ts, o = tr["ts"], tr["o"]
    step = 4 * C.H_MS if tf == "4h" else C.DAY_MS
    cont = np.r_[np.diff(ts) == step, False]
    ret = np.where(cont, np.r_[np.log(o[1:] / o[:-1]), 0.0], 0.0)
    u = np.r_[0.0, np.nan_to_num(tr["ew"][:-1])]
    sig_prev = np.r_[np.nan, tr["sig"][:-1]]
    lev = lev_path(u, sig_prev)
    dl = np.abs(np.diff(np.r_[0.0, lev]))
    cf = np.r_[0.0, np.cumsum(ctx.f_rate)]
    lo = np.searchsorted(ctx.f_ms, ts, side="right")
    hi = np.searchsorted(ctx.f_ms, ts + step, side="right")
    fund = cf[hi] - cf[lo]
    pnl = lev * ret - cost * dl - lev * fund
    return [(int(t), float(p)) for t, p, w in zip(ts, pnl, np.isfinite(u), strict=True) if w]


# ====================================================================== main
def build() -> dict:
    D.OUT.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    L = D.lake()
    beta = half_beta()
    short_rows, short_marks, eq_rows, trade_rows, gap_rows, perp_rows, gate_rows = [], [], [], [], [], [], []
    info = {"half_beta": beta}
    btc_cells = None
    for coin in D.COINS:
        ctx = Ctx(coin, L, beta)
        info[f"{coin}_split_ms"] = ctx.t_split
        info[f"{coin}_svi_fits"] = len(ctx.fits)
        if coin == "BTC":
            btc_cells = D.v0_cells_btc(ctx.h)
        # gates per Friday
        for E in D.fridays():
            t0 = D.ms_of(E)
            row = {"coin": coin, "entry": E, "cell": D.cell_at(btc_cells[0], btc_cells[1], t0), "rv_ok": D.rv_gate(ctx.rv, E),
                   "rv24": ctx.rv.get(E)}
            for tf in TFS:
                row[f"z_{tf}"] = D.sig_at(ctx.trend[tf], t0, "z")
                row[f"ew_{tf}"] = D.sig_at(ctx.trend[tf], t0, "ew")
            gate_rows.append(row)
        for kind in ("straddle", "strangle"):
            r, m = build_short(ctx, kind)
            short_rows += r
            short_marks += m
            print(coin, kind, sum(x.get("status") == "ok" for x in r) // 3, f"{time.time() - t_start:.0f}s", flush=True)
        for tf in TFS:
            for cv, (cm, hc) in COSTS.items():
                if cv == "maker":
                    continue
                for gated in (False, True):
                    b = trend_book(ctx, tf, cm, gated)
                    name = f"{'G' if gated else 'T'}4_{coin}_{tf}"
                    eq_rows += [{"book": name, "cost": cv, "ms": t, "eq": e} for t, e in b["eq"]]
                    trade_rows += [{"book": name, "cost": cv, **x} for x in b["trades"]]
                    gap_rows += [{"book": name, "cost": cv, **x} for x in b["gaps"]]
                    info[f"{name}_{cv}_trades"] = len(b["trades"])
                    info[f"{name}_{cv}_prem_risk_max"] = float(max(b["prem_risk"])) if b["prem_risk"] else float("nan")
                pc = C.TAKER_HEDGE * (1.5 if cv == "x15" else 1.0)
                perp_rows += [{"book": f"P4_{coin}_{tf}", "cost": cv, "ms": t, "pnl": p} for t, p in perp_book(ctx, tf, pc)]
            print(coin, tf, "trend done", f"{time.time() - t_start:.0f}s", flush=True)
        del ctx
    pl.DataFrame(short_rows, infer_schema_length=None).write_parquet(D.OUT / "short_trades.parquet")
    pl.DataFrame(short_marks).write_parquet(D.OUT / "short_marks.parquet")
    pl.DataFrame(eq_rows).write_parquet(D.OUT / "trend_equity.parquet")
    pl.DataFrame(trade_rows, infer_schema_length=None).write_parquet(D.OUT / "trend_trades.parquet")
    pl.DataFrame(gap_rows, infer_schema_length=None).write_parquet(D.OUT / "trend_gaps.parquet")
    pl.DataFrame(perp_rows).write_parquet(D.OUT / "perp_bars.parquet")
    pl.DataFrame(gate_rows, infer_schema_length=None).write_parquet(D.OUT / "gates.parquet")
    info["seconds"] = time.time() - t_start
    (D.OUT / "build_info.json").write_text(json.dumps(info, indent=1, default=str))
    return info


def main(argv: list[str] | None = None) -> int:
    print(json.dumps(build(), default=str)[:3000])
    return 0


if __name__ == "__main__":
    sys.exit(main())
