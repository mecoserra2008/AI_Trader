"""D-BETATR-P (BETATR premise; descriptive): RB-1 reproductions, the basket index and its spec A walk, counts, the daily P&L
series (built, never correlated with each other here), PS-1(d) real-design nulls and IP-1 power for MEC-BASKTR-SPAN-BN,
OVL-BASKTR-NI-BN and DIR-ALTLONG-TAIL-BN, committed alone before registration and before any BETATR statistic.

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.betatr.premise build | series | counts | nulls | assemble

build     EDGE20's stream re-walked (edge20.book.walk, frozen) and compared field by field with SIDEH's cached trades.npz; SIDEH's
          returns.npz recomputed from the stream paths (sideh.common.coin_returns) and compared; SIDEH's stored LOO basket moves /
          BTC moves / betas (features.npz) recomputed by sideh.premise.hedge_moves and compared; EDGE20's closed counts per era and
          the pilot's BTC / ETH side counts; the basket index (common.basket_index, primary and intrabar arm) walked by
          tstop.core.walk_symbol at k 4.0; forward-filled hourly closes per coin for the marks.
series    daily R series on the 2021-01-01 .. 2026-12-27 grid: one row per stream candidate (entered >= 2021-01-01; unhedged and,
          for non-BTC, basket-hedged), the basket core trades (both arms), the 3-slot and 10-slot non-BTC books' admission masks,
          the long-only non-BTC book, the ex-ETH book and EDGE20's 20-coin book. Nothing is correlated or summarised here.
counts    counts only: constituents per day, core trades per era and instrument, basket turnover per day (and its cost per year at
          the stream's taker cost), admissions, random-core family size.
nulls     MEC: per cell the shifted-core placebos (>= 90 days), independent stationary bootstraps of the two series (20-day mean
          block, zero cross-correlation), the random three-coin cores (all 1,140 triples) and planted worlds (core correlation 0,
          0.3, 0.4, 0.5, 0.6; two generators: independent-bootstrap mixtures and the real pair's centred paired bootstrap shifted to
          the planted value); the ideation's rule's support / contradiction rates per planted value; the bare Fisher-z rule and the
          bare HAC t of the spanning alpha read on the no-span families. NI: centred paired stationary and whole-block bootstraps
          and the centred random-core family; sizes at the -0.20 boundary; the bare Memmel z. DIR: centred whole-block bootstrap
          (both skews), block sign-flipped sleeves and placebo sleeves from side labels permuted within 30-day blocks (centred);
          sizes; the bare Memmel z; power. Only centred distributions and rates leave this step (no real correlation, R2, Sharpe
          or Sharpe difference).
assemble  checks, registered choices (the premise fixes), sha256 of the inputs -> premise.json.
"""

from __future__ import annotations

import sys
from itertools import combinations

import numpy as np

from . import common as C

SIDEH_DIR = C.ROOT / "data" / "research" / "sideh"


def _costs() -> dict:
    from ai_trader.agent.trend_sleeves import _costs as tc

    return tc()


def ffill_closes(ts: np.ndarray, c: np.ndarray, nh: int, t0: int = C.GRID_START) -> np.ndarray:
    out = np.full(nh, np.nan)
    h = ((np.asarray(ts, np.int64) - t0) // C.H1).astype(np.int64)
    ok = (h >= 0) & (h < nh)
    out[h[ok]] = np.asarray(c, float)[ok]
    idx = np.where(np.isfinite(out), np.arange(nh), 0)
    np.maximum.accumulate(idx, out=idx)
    res = out[idx]
    first = int(np.argmax(np.isfinite(out))) if np.isfinite(out).any() else nh
    res[:first] = np.nan
    return res


def hl_returns(p: dict, t0: int, nh: int) -> tuple[np.ndarray, np.ndarray]:
    """log(high / previous close), log(low / previous close) on the grid (consecutive bars, first 24 dropped, |r| > 1 dropped)."""
    ts, c, h, lo = (np.asarray(p[k], float) if k != "ts" else np.asarray(p[k], np.int64) for k in ("ts", "c", "h", "l"))
    RH, RL = np.full(nh, np.nan), np.full(nh, np.nan)
    if len(ts) < 2:
        return RH, RL
    with np.errstate(divide="ignore", invalid="ignore"):
        rh, rl = np.log(h[1:] / c[:-1]), np.log(lo[1:] / c[:-1])
    cons = (ts[1:] - ts[:-1]) == C.H1
    rh = np.where(cons & np.isfinite(rh) & (np.abs(rh) <= 1.0), rh, np.nan)
    rl = np.where(cons & np.isfinite(rl) & (np.abs(rl) <= 1.0), rl, np.nan)
    rh[:24], rl[:24] = np.nan, np.nan
    k = (ts[1:] - t0) // C.H1
    ok = (k >= 0) & (k < nh)
    RH[k[ok]], RL[k[ok]] = rh[ok], rl[ok]
    return RH, RL


def walk_basket(bars: dict) -> tuple[list[dict], dict | None, dict]:
    import polars as pl

    from ai_trader.agent import trend_sleeves as TS
    from ai_trader.research.stopbn import common as SC
    from ai_trader.research.stopbn import data as SD
    from ai_trader.research.tstop import core as TK

    b1 = pl.DataFrame({"ts": bars["ts"].astype(np.int64), "o": bars["o"], "h": bars["h"], "l": bars["l"], "c": bars["c"],
                       "v": np.ones(len(bars["ts"])), "turnover": np.ones(len(bars["ts"]))})
    f4 = SD.frame_4h(C.BASKET, b1)
    sg = TS.signals_from_frame(C.BASKET, f4, SC.AS_OF)
    lb = TS.lookback_bars()
    sv = np.asarray(sg.s["zoo_ew"], float).copy()
    sv[:lb] = np.nan
    d = {"close_ms": sg.close_ms, "close": sg.close, "sigma": sg.sigma4, "s": sv, "path": SD.path_1h(b1)}
    tr, op = TK.walk_symbol(C.BASKET, d, C.K, C.E20.BN_START, C.GRID_END)
    info = {"bars_1h": int(b1.height), "bars_4h": int(f4.height), "warm": bool(sg.warm), "first_warm": C.iso(int(sg.close_ms[lb])) if len(sg.close_ms) > lb else None}
    return [dict(t) for t in tr], op, info


def _arr(allt: list[dict]) -> dict:
    return {"symbol": np.asarray([t["symbol"] for t in allt]), "side": np.asarray([int(t["side"]) for t in allt], np.int64),
            "entry": np.asarray([float(t["entry"]) for t in allt]), "stop": np.asarray([float(t["stop"]) for t in allt]),
            "entry_ms": np.asarray([int(t["entry_ms"]) for t in allt], np.int64),
            "exit_ms": np.asarray([C.INF if t.get("exit_ms") is None else int(t["exit_ms"]) for t in allt], np.int64),
            "net_r": np.asarray([np.nan if t.get("net_r") is None else float(t["net_r"]) for t in allt])}


# ============================================================================ build
def build() -> dict:
    from ai_trader.research.edge20 import book as EB
    from ai_trader.research.sideh import common as SH
    from ai_trader.research.sideh import premise as SP

    out: dict = {}
    st = EB.stream()
    closed, opened = EB.walk(st)
    A = _arr(closed + [{**o, "exit_ms": None, "net_r": None} for o in opened])
    S = C.load_npz("trades.npz", SIDEH_DIR)
    eq = {}
    for k in ("side", "entry", "stop", "entry_ms", "exit_ms"):
        eq[k] = bool(np.array_equal(A[k], S[k]))
    eq["symbol"] = bool(np.array_equal(A["symbol"].astype(str), S["symbol"].astype(str)))
    eq["net_r"] = bool(np.array_equal(np.nan_to_num(A["net_r"], nan=-999.0), np.nan_to_num(S["net_r"], nan=-999.0)))
    out["rb1_sideh_trades_equal"] = eq
    out["sideh_trades_sha16"] = C.sha_file(SIDEH_DIR / "trades.npz")[:16]
    closed_m = S["exit_ms"] < C.INF
    rb = {}
    for e in C.SEGS:
        lo, hi = C.ERAS[e]
        m = (S["entry_ms"] >= lo) & (S["entry_ms"] < hi) & closed_m
        rb[e] = {"closed": int(m.sum()), "closed_ref": C.RB1_EDGE20[e],
                 "btc": [int((m & (S["symbol"] == C.BTC) & (S["side"] == s)).sum()) for s in (1, -1)], "btc_ref": list(C.PILOT_BTC[e]),
                 "eth": [int((m & (S["symbol"] == C.ETH) & (S["side"] == s)).sum()) for s in (1, -1)], "eth_ref": list(C.PILOT_ETH[e])}
    out["rb1_counts"] = rb
    syms = list(st["symbols"])
    nh = int((C.GRID_END - C.GRID_START) // C.H1)
    RR = SP.returns()
    R = np.full((nh, len(syms)), np.nan)
    RH, RL = np.full((nh, len(syms)), np.nan), np.full((nh, len(syms)), np.nan)
    CL = np.full((len(syms), nh), np.nan)
    for j, s in enumerate(syms):
        p = st["data"][s]["path"]
        R[:, j] = SH.coin_returns(p["ts"], p["c"], C.GRID_START, nh)
        RH[:, j], RL[:, j] = hl_returns(p, C.GRID_START, nh)
        CL[j] = ffill_closes(p["ts"], p["c"], nh)
    out["rb1_sideh_returns_equal"] = bool(RR["syms"] == syms and np.array_equal(np.nan_to_num(R.astype(np.float32), nan=-9.0),
                                                                             np.nan_to_num(RR["R"].astype(np.float32), nan=-9.0)))
    # SIDEH's stored LOO basket moves recomputed from its frozen code
    F = C.load_npz("features.npz", SIDEH_DIR)
    H = SP.hedge_moves(S, RR)
    out["rb1_sideh_loo_basket"] = {k: bool(np.array_equal(np.nan_to_num(H[k], nan=-9.0), np.nan_to_num(F[k], nan=-9.0))) for k in ("move", "move_btc", "beta")}
    del st
    # basket index on SIDEH's returns (identical to R by the check above)
    first = RR["first_ms"]
    Rb = RR["R"]
    bi = C.basket_index(Rb, syms, first, C.GRID_START, RH=RH, RL=RL)
    start_h = int(np.argmax(bi["n"] >= C.MIN_BASKET))
    arms = {}
    trades = {}
    for arm, (lh, ll) in (("primary", (None, None)), ("intrabar", (bi["lh"], bi["ll"]))):
        bars = C.index_bars(bi["lc"], C.GRID_START, lh, ll, start_h=start_h)
        tr, op, info = walk_basket(bars)
        arms[arm] = {**info, "closed": len(tr), "open": op is not None}
        trades[arm] = _arr(tr + ([{**op, "exit_ms": None, "net_r": None}] if op is not None else []))
    out["basket_walk"] = arms
    out["basket_start"] = C.iso(C.GRID_START + start_h * C.H1)
    cl_b = 100.0 * np.exp(bi["lc"])
    C.save_npz("basket.npz", lc=bi["lc"], lh=bi["lh"], ll=bi["ll"], n=bi["n"], turnover=bi["turnover"], start_h=np.asarray(start_h))
    C.save_npz("closes.npz", CL=CL.astype(np.float64), syms=np.asarray(syms), basket=cl_b)
    C.save_npz("core_basket.npz", **{f"{a}_{k}": v for a in trades for k, v in trades[a].items()})
    C.save("premise_build.json", out)
    C.log("[build]", {k: out[k] for k in ("rb1_sideh_trades_equal", "rb1_sideh_returns_equal", "rb1_sideh_loo_basket", "basket_walk")}, rb)
    return out


# ============================================================================ series
def _basket_trades(arm: str) -> dict:
    B = C.load_npz("core_basket.npz")
    return {k.split("_", 1)[1]: v for k, v in B.items() if k.startswith(arm + "_")}


def series() -> dict:
    from ai_trader.agent import trend_sleeves as TS
    from ai_trader.research.edge20 import book as EB
    from ai_trader.research.redata import sect as RS
    from ai_trader.research.sideh import common as SH
    from ai_trader.research.sideh import premise as SP

    costs = _costs()
    S = C.load_npz("trades.npz", SIDEH_DIR)
    CLz = C.load_npz("closes.npz")
    syms = [str(s) for s in CLz["syms"]]
    cl = {s: CLz["CL"][j] for j, s in enumerate(syms)}
    cl[C.BASKET] = CLz["basket"]
    bz = C.load_npz("basket.npz")
    rebal = {C.BASKET: bz["turnover"]}
    allt = [{"symbol": str(S["symbol"][i]), "side": int(S["side"][i]), "entry_ms": int(S["entry_ms"][i]), "entry": float(S["entry"][i]), "stop": float(S["stop"][i]),
             "exit_ms": None if S["exit_ms"][i] >= C.INF else int(S["exit_ms"][i]), "net_r": None if not np.isfinite(S["net_r"][i]) else float(S["net_r"][i])}
            for i in range(len(S["entry_ms"]))]
    cd = EB.candidates([t for t in allt if t["exit_ms"] is not None], [t for t in allt if t["exit_ms"] is None], list(TS.UNIVERSE_L))
    T = _arr(cd["trades"])
    n = len(T["entry_ms"])
    Dm = np.zeros((n, C.ND), np.float32)
    for i in range(n):
        Dm[i] = C.trade_daily(int(T["side"][i]), float(T["entry"][i]), float(T["stop"][i]), int(T["entry_ms"][i]), int(T["exit_ms"][i]),
                              float(T["net_r"][i]), cl[str(T["symbol"][i])], costs)
    # basket hedge per non-BTC candidate (SIDEH's LOO constituents at entry; daily sums of the basket's hourly log moves over the
    # trade's hours; side x move / s; one basket round trip at taker + slip charged on the exit day)
    RR = SP.returns()
    R, first = RR["R"], RR["first_ms"]
    Hm = np.zeros((n, C.ND), np.float32)
    c_rt = 2 * (costs["taker"] + costs["slip"]) / 1e4
    for i in range(n):
        s = str(T["symbol"][i])
        if s == C.BTC:
            continue
        cols = SH.constituents(syms, first, s, int(T["entry_ms"][i]))
        end = min(int(T["exit_ms"][i]), C.DAY_END) if T["exit_ms"][i] < C.INF else C.DAY_END
        h0, h1 = SH.window(int(T["entry_ms"][i]), end)
        h1 = min(max(h1, h0), R.shape[0])
        bm = SH.basket_mean(R[h0:h1][:, cols]) if cols else np.zeros(h1 - h0)
        close_t = C.GRID_START + (np.arange(h0, h1, dtype=np.int64) + 1) * C.H1
        dd = C.day_of(close_t - 1)
        ok = (dd >= 0) & (dd < C.ND)
        sd = abs(T["entry"][i] - T["stop"][i]) / T["entry"][i]
        v = np.zeros(C.ND)
        np.add.at(v, dd[ok], -int(T["side"][i]) * bm[ok] / sd)
        if T["exit_ms"][i] < C.INF:
            v[min(int(C.day_of(end - 1)), C.ND - 1)] -= c_rt / sd
        Hm[i] = v
    # books (admission masks over the candidates)
    K = EB.Classes(syms, RS.effective_labels())
    oidx = K.origin_index(T["entry_ms"])
    table = K.table("sector")
    bs = {"cd": {"sym": list(T["symbol"].astype(str)), "entry_ms": T["entry_ms"], "exit_ms": T["exit_ms"], "R": T["net_r"]}, "oidx": oidx, "table": table}
    nb = T["symbol"] != C.BTC
    masks = {"alt3": SP.sub_book(bs, nb), "alt10": SP.sub_book(bs, nb, 10), "altx3": SP.sub_book(bs, nb & (T["symbol"] != C.ETH)),
             "all3": SP.sub_book(bs, np.ones(n, bool)), "long3": SP.sub_book(bs, nb & (T["side"] == 1))}
    # basket core trades (both arms)
    core_b = {}
    for arm in ("primary", "intrabar"):
        Bt = _basket_trades(arm)
        keep = Bt["entry_ms"] >= C.BOOK_START
        Bt = {k: v[keep] for k, v in Bt.items()}
        core_b[arm] = np.vstack([C.trade_daily(int(Bt["side"][i]), float(Bt["entry"][i]), float(Bt["stop"][i]), int(Bt["entry_ms"][i]), int(Bt["exit_ms"][i]),
                                               float(Bt["net_r"][i]), cl[C.BASKET], costs, rebal=rebal[C.BASKET]) for i in range(len(Bt["entry_ms"]))])
        core_b[arm + "_side"] = Bt["side"]
        core_b[arm + "_entry_ms"] = Bt["entry_ms"]
        core_b[arm + "_exit_ms"] = Bt["exit_ms"]
        core_b[arm + "_norebal"] = np.vstack([C.trade_daily(int(Bt["side"][i]), float(Bt["entry"][i]), float(Bt["stop"][i]), int(Bt["entry_ms"][i]), int(Bt["exit_ms"][i]),
                                                            float(Bt["net_r"][i]), cl[C.BASKET], costs) for i in range(len(Bt["entry_ms"]))]).sum(0)
    # BTC daily log return on the P&L grid (hedged arm), from 00:00 to 00:00 closes
    t = C.BOOK_START + np.arange(C.ND + 1, dtype=np.int64) * C.DAY
    btc_ret = np.diff(np.log(C.close_at(cl[C.BTC], t)))
    bsk_ret = np.diff(np.log(C.close_at(cl[C.BASKET], t)))
    C.save_npz("series.npz", D=Dm, H=Hm, symbol=T["symbol"].astype(str), side=T["side"], entry_ms=T["entry_ms"], exit_ms=T["exit_ms"],
               **{f"mask_{k}": v for k, v in masks.items()}, core_basket=core_b["primary"].sum(0), core_basket_ib=core_b["intrabar"].sum(0),
               core_basket_norebal=core_b["primary_norebal"], core_basket_side=core_b["primary_side"], core_basket_entry=core_b["primary_entry_ms"],
               core_basket_exit=core_b["primary_exit_ms"], btc_ret=btc_ret, bsk_ret=bsk_ret)
    out = {"candidates": int(n), "nonbtc": int(nb.sum()), "days": C.ND, "admitted": {k: int(v.sum()) for k, v in masks.items()},
           "basket_core_trades": {a: int(len(core_b[a + "_side"])) for a in ("primary", "intrabar")},
           "sum_check_closed": float(np.nanmax(np.abs(Dm[T["exit_ms"] < C.INF].sum(1) - T["net_r"][T["exit_ms"] < C.INF])))}
    C.save("premise_series.json", out)
    C.log("[series]", out)
    return out


def load_series() -> dict:
    z = C.load_npz("series.npz")
    z["D"] = z["D"].astype(np.float64)
    z["H"] = z["H"].astype(np.float64)
    return z


def books(z: dict) -> dict:
    """Daily series of every book and core (no statistic)."""
    D, H, sym = z["D"], z["H"], z["symbol"]
    coin = {s: D[sym == s].sum(0) for s in np.unique(sym)}
    alt = D[z["mask_alt3"]].sum(0)
    core = coin[C.BTC] + coin[C.ETH] + z["core_basket"]
    return {"alt": alt, "core": core, "coin": coin, "btc": coin[C.BTC], "eth": coin[C.ETH], "basket": z["core_basket"],
            "sleeve": (D + H)[z["mask_long3"]].sum(0)}


# ============================================================================ counts
def counts() -> dict:
    z = load_series()
    bz = C.load_npz("basket.npz")
    costs = _costs()
    day0 = C.GRID_START // C.DAY
    out = {"constituents": {}, "core_trades": {}, "admitted": {}, "turnover": {}}
    nday = bz["n"][::24]
    for e in C.SEGS:
        lo, hi = C.ERAS[e]
        d = (np.arange(len(nday)) + day0) * C.DAY
        m = (d >= lo) & (d < hi)
        out["constituents"][e] = [int(np.min(nday[m])), int(np.median(nday[m])), int(np.max(nday[m]))]
        tu = bz["turnover"][: len(nday)][m]
        out["turnover"][e] = {"mean_one_way_per_day": float(tu.mean()), "cost_bp_per_year_held": float(tu.mean() * 365 * (costs["taker"] + costs["slip"]))}
        em = (z["entry_ms"] >= lo) & (z["entry_ms"] < hi)
        out["core_trades"][e] = {"BTC": int((em & (z["symbol"] == C.BTC)).sum()), "ETH": int((em & (z["symbol"] == C.ETH)).sum()),
                                 "basket": int(((z["core_basket_entry"] >= lo) & (z["core_basket_entry"] < hi)).sum())}
        out["admitted"][e] = {k[5:]: int((em & z[k]).sum()) for k in z if k.startswith("mask_")}
    out["random_core_family"] = len(list(combinations(range(len(np.unique(z["symbol"]))), 3)))
    out["coins"] = int(len(np.unique(z["symbol"])))
    out["days"] = {c: int(C.cell_days(c).sum()) for c in C.CELLS}
    out["costs_bp"] = costs
    C.save("premise_counts.json", out)
    C.log("[counts]", out)
    return out


# ============================================================================ nulls
def _q(x, q):
    x = np.asarray(x, float)
    return float(np.nanpercentile(x[np.isfinite(x)], q))


def mec_nulls(B: dict, rng) -> dict:
    alt, core = B["alt"], B["core"]
    coins = sorted(B["coin"])
    triples = list(combinations(coins, 3))
    out = {}
    for c in C.CELLS:
        m = C.cell_days(c)
        x, y = core[m], alt[m]
        n = len(x)
        fam = {}
        sh = C.shifts(n, C.N_SHIFT, rng)
        fam["shift"] = C.corr_rows(np.vstack([np.roll(x, k) for k in sh]), y)
        i1, i2 = C.stat_boot_idx(n, C.N_WORLD, rng), C.stat_boot_idx(n, C.N_WORLD, rng)
        fam["indep_boot"] = C.corr_rows(x[i1], y[i2])
        rc = np.vstack([sum(B["coin"][s][m] for s in tr) for tr in triples])
        fam_rc = C.corr_rows(rc, y)
        # planted worlds: (a) mixtures of independent stationary bootstraps; (b) the real pair's centred paired bootstrap shifted to b
        ip = C.stat_boot_idx(n, C.N_WORLD, rng)
        r_pair = C.corr_rows(x[ip], y[ip])
        r_hat = float(C.corr_rows(x, y)[0])
        dev = r_pair - r_hat                                          # centred (the real value never leaves this function)
        xs, ya = C.zs(x[i1]), C.zs(y[i2])
        plant = {}
        for b in C.PLANT:
            yy = b * xs + np.sqrt(1 - b * b) * ya
            plant[str(b)] = {"mix": C.corr_rows(yy, x[i1]), "pair": np.clip(b + dev, -1, 1)}
        lines = {"shift_q95": _q(fam["shift"], 95), "indep_q95": _q(fam["indep_boot"], 95), "shift_q05": _q(fam["shift"], 5),
                 "indep_q05": _q(fam["indep_boot"], 5), "r2_shift_q95": _q(fam["shift"] ** 2, 95), "r2_indep_q95": _q(fam["indep_boot"] ** 2, 95)}
        # bare Fisher z (iid) at 5 % one-sided on the no-span families
        zcrit = np.tanh(1.645 / np.sqrt(max(n - 3, 1)))
        bare = {f: float(np.mean(v > zcrit)) for f, v in fam.items()}
        # spanning alpha: bare HAC t on the no-span worlds (alpha removed from the paired bootstrap: y - a_hat; shifted cores)
        a_hat, b_hat = C.alpha_rows(y, x)
        y0 = y - a_hat[0]
        ta_pair = np.asarray([C.hac_t_alpha(y0[ip[k]], x[ip[k]])[2] for k in range(200)])
        ta_shift = np.asarray([C.hac_t_alpha(y - np.mean(y) + 0 * k, np.roll(x, k))[2] for k in sh[:200]])
        ta_rc = np.asarray([C.hac_t_alpha(y, rc[k])[2] for k in range(len(triples))])
        ta_rc = ta_rc - np.median(ta_rc)
        out[c] = {"n": n, "lines": lines, "bare_fisher_false": bare, "bare_fisher_line": float(zcrit),
                  "random_core_q": {q: _q(fam_rc, q) for q in (5, 25, 50, 75, 95)},
                  "plant": {b: {g: {"q05": _q(v, 5), "q50": _q(v, 50), "q95": _q(v, 95), "p_gt_05": float(np.mean(v > C.CORR_SUP)),
                                    "p_lt_03": float(np.mean(v < C.CORR_CON)), "r2_ge_025": float(np.mean((v > 0) & (v * v >= C.R2_SUP)))}
                                for g, v in plant[b].items()} for b in plant},
                  "alpha_hac": {"bare_false_two_sided_pair": float(np.mean(np.abs(ta_pair) > 1.96)), "bare_false_two_sided_shift": float(np.mean(np.abs(ta_shift) > 1.96)),
                                "bare_false_two_sided_random_core_centred": float(np.mean(np.abs(ta_rc) > 1.96)),
                                "t_lines": {"hi": max(_q(ta_pair, 95), _q(ta_shift, 95), _q(ta_rc, 95)), "lo": min(_q(ta_pair, 5), _q(ta_shift, 5), _q(ta_rc, 5))}},
                  "_plant_raw": plant, "_fam": fam}
    return out


def ideation_lines(nl: dict) -> dict:
    """The ideation's rule as lines: era / HO corr > max(0.5, the no-span families' q95); pooled R2 >= 0.25 above the no-span q95;
    contradiction at corr < 0.3."""
    L = {c: {"corr_line": max(C.CORR_SUP, nl[c]["lines"]["shift_q95"], nl[c]["lines"]["indep_q95"]), "con_line": C.CORR_CON} for c in C.IS_ERAS + ("HO",)}
    L["IS"] = {"r2_line": max(nl["IS"]["lines"]["r2_shift_q95"], nl["IS"]["lines"]["r2_indep_q95"]), "con_line": C.CORR_CON}
    return L


def rule_rates(nl: dict, L: dict) -> dict:
    """Support / contradiction rates of a rule (lines L) in the planted worlds (eras treated as independent draws)."""
    rates = {}
    for b in map(str, C.PLANT):
        r = {}
        for g in ("mix", "pair"):
            p_era = 1.0
            for e in C.IS_ERAS:
                v = nl[e]["_plant_raw"][b][g]
                p_era *= float(np.mean(v > max(C.CORR_SUP, L[e]["corr_line"])))
            v = nl["IS"]["_plant_raw"][b][g]
            p_pool = float(np.mean((v > 0) & (v * v >= C.R2_SUP) & (v * v > L["IS"]["r2_line"])))
            vh = nl["HO"]["_plant_raw"][b][g]
            r[g] = {"support_IS": p_era * p_pool, "era_clause": p_era, "pooled_clause": p_pool,
                    "contradict_IS": float(np.mean(v < min(C.CORR_CON, L["IS"]["con_line"]))),
                    "HO_clause": float(np.mean(vh > max(C.CORR_SUP, L["HO"]["corr_line"]))),
                    "contradict_HO": float(np.mean(vh < min(C.CORR_CON, L["HO"]["con_line"])))}
        r["worst"] = {k: max(r["mix"][k], r["pair"][k]) for k in r["mix"]}
        r["min"] = {k: min(r["mix"][k], r["pair"][k]) for k in r["mix"]}
        rates[b] = r
    return rates


def fixed_lines(nl: dict) -> dict:
    """Premise fix candidate: the per-era / HO support line raised to the worse generator's q95 in planted rho = 0.3 worlds, the
    pooled R2 line to that q95 squared, the contradiction line lowered to the worse generator's q05 in planted rho = 0.5 worlds
    (so the rule supports in <= 5 % of rho 0.3 worlds per clause and contradicts in <= 5 % of rho 0.5 worlds)."""
    L = ideation_lines(nl)
    for c in C.IS_ERAS + ("HO",):
        q95 = max(nl[c]["plant"]["0.3"][g]["q95"] for g in ("mix", "pair"))
        q05 = min(nl[c]["plant"]["0.5"][g]["q05"] for g in ("mix", "pair"))
        L[c] = {"corr_line": max(L[c]["corr_line"], q95), "con_line": min(C.CORR_CON, q05)}
    q95 = max(nl["IS"]["plant"]["0.3"][g]["q95"] for g in ("mix", "pair"))
    q05 = min(nl["IS"]["plant"]["0.5"][g]["q05"] for g in ("mix", "pair"))
    L["IS"] = {"r2_line": max(L["IS"]["r2_line"], max(q95, 0.0) ** 2), "con_line": min(C.CORR_CON, q05)}
    return L


def _memmel_se(x: np.ndarray, y: np.ndarray) -> float:
    """iid (Memmel 2003) se of the annualised Sharpe difference SR(x) - SR(y) on daily data."""
    n = len(x)
    s1, s2 = x.mean() / x.std(ddof=1), y.mean() / y.std(ddof=1)
    r = float(np.corrcoef(x, y)[0, 1])
    v = (2 * (1 - r) + 0.5 * (s1 * s1 + s2 * s2 - 2 * s1 * s2 * r * r)) / n
    return float(np.sqrt(max(v, 0)) * np.sqrt(C.ANN))


def ni_nulls(B: dict, rng) -> dict:
    alt, core = B["alt"], B["core"]
    coins = sorted(B["coin"])
    triples = list(combinations(coins, 3))
    out = {}
    for c in C.CELLS:
        m = C.cell_days(c)
        x, y = core[m], alt[m]
        n = len(x)
        d_hat = float(C.sharpe_rows(x)[0] - C.sharpe_rows(y)[0])
        ip = C.stat_boot_idx(n, C.N_WORLD, rng)
        d_st = C.sharpe_rows(x[ip]) - C.sharpe_rows(y[ip]) - d_hat
        wb = C.whole_block_idx(n, C.N_WORLD, rng)
        d_wb = np.asarray([C.sharpe_rows(x[i])[0] - C.sharpe_rows(y[i])[0] for i in wb]) - d_hat
        rc = np.vstack([sum(B["coin"][s][m] for s in tr) for tr in triples])
        d_rc = C.sharpe_rows(rc) - C.sharpe_rows(y)[0]
        d_rc = d_rc - np.median(d_rc)
        fam = {"paired_stat": d_st, "paired_block30": d_wb, "random_core": d_rc}
        q05 = min(_q(v, 5) for v in fam.values())
        q95 = max(_q(v, 95) for v in fam.values())
        se_b = _memmel_se(x, y)
        # premise fix 2 (disclosed): the ideation's 'lower calibrated bound' read as the percentile bound dsr + q05 falsely supports
        # at the -0.20 boundary in 7.1 % of the paired stationary worlds (right-skewed noise); the registered bounds are the basic
        # (pivotal) bounds LB = dsr - max_f q95_f, UB = dsr - min_f q05_f, so each family's size is <= 5 % by construction
        size = {f: {"false_support_at_margin": float(np.mean(v - q95 > 0)), "false_contra_at_margin": float(np.mean(v - q05 < 0)),
                    "percentile_bound_false_support": float(np.mean(v + q05 > 0)), "percentile_bound_false_contra": float(np.mean(v + q95 < 0)),
                    "bare_memmel_false_support": float(np.mean(v - 1.645 * se_b > 0)), "bare_memmel_false_contra": float(np.mean(v + 1.645 * se_b < 0))}
                for f, v in fam.items()}
        power = {str(e): {f: float(np.mean(e + v - q95 > C.NI_MARGIN)) for f, v in fam.items()} for e in C.DSR_EFFECTS}
        for e in power:
            power[e]["min"] = min(power[e].values())
        out[c] = {"n": n, "q05": q05, "q95": q95, "fam_q": {f: [_q(v, 5), _q(v, 95)] for f, v in fam.items()}, "size": size, "power": power,
                  "bare_memmel_halfwidth": 1.645 * se_b}
    return out


def tail_nulls(B: dict, z: dict, rng) -> dict:
    from ai_trader.research.edge20 import book as EB
    from ai_trader.research.redata import sect as RS
    from ai_trader.research.sideh import premise as SP
    from ai_trader.research.specliq import common as SQ

    core, sleeve = B["core"], B["sleeve"]
    syms = [str(s) for s in C.load_npz("closes.npz")["syms"]]
    K = EB.Classes(syms, RS.effective_labels())
    T = {"sym": list(z["symbol"]), "entry_ms": z["entry_ms"], "exit_ms": z["exit_ms"], "R": np.zeros(len(z["entry_ms"]))}
    bs = {"cd": T, "oidx": K.origin_index(z["entry_ms"]), "table": K.table("sector")}
    nb = z["symbol"] != C.BTC
    bid = C.E20.block_ids(z["entry_ms"], C.BOOK_START)
    blk = np.where(nb, bid, -1)
    DH = z["D"] + z["H"]
    placebo = []
    for _ in range(C.N_PERM):
        L = z["side"].copy()
        L[nb] = SQ.perm_within(z["side"][nb], blk[nb], rng)
        a = SP.sub_book(bs, nb & (L == 1))
        placebo.append(DH[a].sum(0))
    placebo = np.vstack(placebo)
    out = {}
    for c in C.CELLS:
        m = C.cell_days(c)
        x, s = core[m], sleeve[m]
        n = len(x)
        d_hat = float(C.sharpe_rows(x + s)[0] - C.sharpe_rows(x)[0])
        wb = C.whole_block_idx(n, C.N_WORLD, rng)
        d_wb = np.asarray([C.sharpe_rows(x[i] + s[i])[0] - C.sharpe_rows(x[i])[0] for i in wb]) - d_hat
        nbk = int(np.ceil(n / C.BLOCK_D))
        sg = rng.choice([-1.0, 1.0], size=(C.N_WORLD, nbk))
        flip = np.repeat(sg, C.BLOCK_D, axis=1)[:, :n]
        d_fl = C.sharpe_rows(x[None, :] + flip * s[None, :]) - C.sharpe_rows(x)[0]
        d_fl = d_fl - np.mean(d_fl)
        d_pl = C.sharpe_rows(x[None, :] + placebo[:, m]) - C.sharpe_rows(x)[0]
        d_pl = d_pl - np.mean(d_pl)
        fam = {"block30+": d_wb, "block30-": -d_wb, "signflip": d_fl, "perm30": d_pl}
        hi = max(_q(v, 95) for v in fam.values())
        lo = min(_q(v, 5) for v in fam.values())
        se_b = _memmel_se(x + s, x)
        size = {f: {"false_hi": float(np.mean(v > hi)), "false_lo": float(np.mean(v < lo)), "bare_memmel_false_hi": float(np.mean(v > 1.645 * se_b)),
                    "bare_memmel_false_lo": float(np.mean(v < -1.645 * se_b))} for f, v in fam.items()}
        power = {str(e): {f: float(np.mean(e + v > hi)) for f, v in fam.items()} for e in C.TAIL_EFFECTS}
        for e in power:
            power[e]["min"] = min(power[e].values())
        out[c] = {"n": n, "lines": {"hi": hi, "lo": lo}, "fam_q": {f: [_q(v, 5), _q(v, 95)] for f, v in fam.items()}, "size": size, "power": power,
                  "bare_memmel_halfwidth": 1.645 * se_b}
    return out


def nulls() -> dict:
    z = load_series()
    B = books(z)
    rng = np.random.default_rng(C.SEED)
    nl = mec_nulls(B, rng)
    L0, L1 = ideation_lines(nl), fixed_lines(nl)
    r0, r1 = rule_rates(nl, L0), rule_rates(nl, L1)
    mec = {c: {k: v for k, v in nl[c].items() if not k.startswith("_")} for c in C.CELLS}
    ni = ni_nulls(B, rng)
    tl = tail_nulls(B, z, rng)
    out = {"MEC": mec, "MEC_lines_ideation": L0, "MEC_rates_ideation": r0, "MEC_lines_fixed": L1, "MEC_rates_fixed": r1, "NI": ni, "TAIL": tl}
    C.save("premise_nulls.json", out)
    C.log("[nulls] MEC ideation rule", L0, {b: r0[b]["worst"] for b in r0})
    C.log("[nulls] MEC fixed rule", L1, {b: r1[b]["worst"] for b in r1}, {b: r1[b]["min"] for b in r1})
    C.log("[nulls] NI", {c: (ni[c]["q05"], ni[c]["q95"], ni[c]["power"]) for c in ("IS", "HO")})
    C.log("[nulls] TAIL", {c: (tl[c]["lines"], tl[c]["power"]) for c in ("IS", "HO")})
    return out


# ============================================================================ assemble
def assemble() -> dict:
    bd, se, ct, nl = C.load("premise_build.json"), C.load("premise_series.json"), C.load("premise_counts.json"), C.load("premise_nulls.json")
    r0, r1 = nl["MEC_rates_ideation"], nl["MEC_rates_fixed"]
    # ---- MEC premise fix (PS-1(d)): applied iff the ideation's rule supports in > 5 % of planted rho = 0.3 worlds or contradicts in
    # > 5 % of planted rho = 0.5 worlds (either clause, IS or HO, worse generator); the fixed lines are premise.fixed_lines
    bad0 = {"support_IS_at_rho03": r0["0.3"]["worst"]["support_IS"], "contradict_IS_at_rho05": r0["0.5"]["worst"]["contradict_IS"],
            "HO_clause_at_rho03": r0["0.3"]["worst"]["HO_clause"], "contradict_HO_at_rho05": r0["0.5"]["worst"]["contradict_HO"],
            "support_at_rho05_boundary": r0["0.5"]["worst"]["support_IS"]}
    # premise fix 1 (disclosed): each single clause must fire in <= 5 % of planted rho = 0.3 worlds (worse generator); E3's era clause
    # alone passes 7.4 % of the paired-generator worlds (right-skewed sampling: a few co-moving days), so the fixed lines apply
    clause03 = {c: max(nl["MEC"][c]["plant"]["0.3"][g]["p_gt_05"] for g in ("mix", "pair")) for c in C.IS_ERAS + ("HO",)}
    bad0["single_clause_at_rho03"] = clause03
    apply_fix = any(v > 0.05 for k, v in bad0.items() if k not in ("single_clause_at_rho03", "support_at_rho05_boundary")) or any(v > 0.05 for v in clause03.values())
    fixed = nl["MEC_lines_fixed"] if apply_fix else nl["MEC_lines_ideation"]
    rr = r1 if apply_fix else r0
    miscal = {"ideation_rule": bad0, "fix_applied": apply_fix,
              "rule_used": {"support_IS_at_rho03": rr["0.3"]["worst"]["support_IS"], "contradict_IS_at_rho05": rr["0.5"]["worst"]["contradict_IS"],
                            "HO_clause_at_rho03": rr["0.3"]["worst"]["HO_clause"], "contradict_HO_at_rho05": rr["0.5"]["worst"]["contradict_HO"],
                            "support_at_rho05_boundary": rr["0.5"]["worst"]["support_IS"]}}
    power = {"MEC": {b: {"support_IS_min_gen": rr[b]["min"]["support_IS"], "support_IS_haircut": C.HAIRCUT * rr[b]["min"]["support_IS"],
                         "HO_clause_min_gen": rr[b]["min"]["HO_clause"], "contradict_IS_worst": rr[b]["worst"]["contradict_IS"]} for b in rr},
             "NI": {c: nl["NI"][c]["power"] for c in ("IS", "HO")}, "TAIL": {c: nl["TAIL"][c]["power"] for c in ("IS", "HO")}}
    e20 = bd["rb1_counts"]
    checks = {
        "rb1_sideh_trades_exact": all(bd["rb1_sideh_trades_equal"].values()),
        "rb1_sideh_trades_sha": bd["sideh_trades_sha16"] == C.SIDEH_TRADES_SHA,
        "rb1_edge20_closed_counts": all(e20[e]["closed"] == e20[e]["closed_ref"] for e in C.SEGS),
        "rb1_pilot_btc_eth_counts": all(e20[e]["btc"] == e20[e]["btc_ref"] and e20[e]["eth"] == e20[e]["eth_ref"] for e in C.SEGS),
        "rb1_sideh_returns_exact": bd["rb1_sideh_returns_equal"],
        "rb1_sideh_loo_basket_exact": all(bd["rb1_sideh_loo_basket"].values()),
        "basket_walk_warm": all(v["warm"] for v in bd["basket_walk"].values()),
        "basket_median_ge_15_constituents_each_IS_era": all(ct["constituents"][e][1] >= 15 for e in C.IS_ERAS),
        "daily_marks_sum_to_net_r": se["sum_check_closed"] < 1e-4,
        "core_trades_ge_30_each_era": all(sum(ct["core_trades"][e].values()) >= 30 for e in C.IS_ERAS),
        "alt_book_admits_ge_100_each_era": all(ct["admitted"][e]["alt3"] >= 100 for e in C.IS_ERAS),
        "random_core_family_1140": ct["random_core_family"] == 1140,
        "mec_rule_support_at_rho03_le_5pct": miscal["rule_used"]["support_IS_at_rho03"] <= 0.05 and miscal["rule_used"]["HO_clause_at_rho03"] <= 0.055,
        "mec_rule_contradict_at_rho05_le_5pct": miscal["rule_used"]["contradict_IS_at_rho05"] <= 0.055 and miscal["rule_used"]["contradict_HO_at_rho05"] <= 0.055,
        "ni_lines_calibrated": all(max(v["false_support_at_margin"], v["false_contra_at_margin"]) <= 0.055 for c in C.CELLS for v in nl["NI"][c]["size"].values()),
        "tail_lines_calibrated": all(max(v["false_hi"], v["false_lo"]) <= 0.055 for c in C.CELLS for v in nl["TAIL"][c]["size"].values()),
    }
    rel = ["data/research/sideh/trades.npz", "data/research/sideh/returns.npz", "data/research/sideh/features.npz", "data/research/betatr/series.npz",
           "data/research/betatr/basket.npz", "data/research/betatr/closes.npz", "data/research/betatr/core_basket.npz",
           "data/research/clusx/clusters_bn1h.json", "config/sectors.yaml"]
    # power (IP-1): MEC IS = support rate at rho 0.6 under the fixed rule (min over generators), x DCHK22's haircut; HO = HO clause
    out = {"id": "D-BETATR-P", "checks": checks, "all_pass": all(checks.values()), "n_checks": len(checks), "n_pass": sum(checks.values()),
           "registered": {"mec": fixed, "ni": {c: {"q05": nl["NI"][c]["q05"], "q95": nl["NI"][c]["q95"]} for c in C.CELLS},
                          "tail": {c: nl["TAIL"][c]["lines"] for c in C.CELLS}, "block_mean": C.BLOCK_MEAN, "block_d": C.BLOCK_D,
                          "shift_min_d": C.SHIFT_MIN_D, "slots": C.SLOTS, "min_basket": C.MIN_BASKET, "elig_d": C.ELIG_D},
           "miscalibration": miscal, "power": power, "alpha_t_lines": {c: nl["MEC"][c]["alpha_hac"]["t_lines"] for c in C.CELLS},
           "ip1": {"MEC-BASKTR-SPAN-BN-L": power["MEC"]["0.6"]["HO_clause_min_gen"] < 0.5,
                   "OVL-BASKTR-NI-BN-L": power["NI"]["HO"]["0.0"]["min"] < 0.5,
                   "DIR-ALTLONG-TAIL-BN-L": power["TAIL"]["HO"]["0.4"]["min"] < 0.5},
           "sha256": {r: C.sha_file(C.ROOT / r) for r in rel}}
    C.save("premise.json", out)
    C.log("[assemble]", out["n_pass"], "/", out["n_checks"], {k: v for k, v in checks.items() if not v}, fixed, miscal)
    return out


if __name__ == "__main__":
    for part in sys.argv[1:] or ["build", "series", "counts", "nulls", "assemble"]:
        {"build": build, "series": series, "counts": counts, "nulls": nulls, "assemble": assemble}[part]()
