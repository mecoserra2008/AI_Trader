"""PAIRS study: mechanism battery for every candidate, registered tests H-PAIRS-1..5, exploratory cards for short-history
A pairs, the ranked table and the execution shortlist.

    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.pairs.study run      # compute: out/eval.json, cards, table
    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.pairs.study record   # append H-PAIRS-1..5 rows (once)

Registration: research/hypotheses_pending/PAIRS.yaml (appended before any price history was fetched). Signals are computed
on each pair's full history and P&L is split by bar date (protocol 3b). Long-history ids: llm_in_sample < 2026-07-01 <=
clean_holdout < 2026-12-08 (read once, here). Short-history pairs: exploratory only (not recorded); forward in forward.py.
"""

from __future__ import annotations

import json
import math
import sys
import numpy as np
import pandas as pd
from scipy import stats

from ai_trader.research import econ_gate as G
from ai_trader.research.pairs import book as K
from ai_trader.research.pairs import data as D
from ai_trader.research.pairs import spread as S
from ai_trader.research.pairs import universe as U

CUT = "2026-07-01"
END = "2026-12-08"
OUT = U.BASE / "out"
GRID = {"5m": [(L, z) for L in (96, 288, 864) for z in (1.5, 2.0, 3.0)], "1h": [(L, z) for L in (24, 72, 168) for z in (1.5, 2.0, 3.0)]}
PRIMARY = {"5m": (288, 2.0), "1h": (168, 2.0)}
N_TRIALS = 36                     # 9 grid cells x 4 registered book ids (H-PAIRS-1..4)
BOOK_IDS = {"H-PAIRS-1": "XAUT_PAXG", "H-PAIRS-2": "XAUT_XAU", "H-PAIRS-3": "BTC_USDC", "H-PAIRS-4": "BZ_CL"}
FAMILY = ["H-PAIRS-1", "H-PAIRS-2", "H-PAIRS-3", "H-PAIRS-4", "H-PAIRS-5"]
MAKER_BP = U.MAKER_BP
OUR_LEG_USD = (10.0, 15.0)        # per-leg notional at our size (TSX sizing: $2 worst case a leg through a 12 % gap)
LETF_POOL = ["SOXL_SOXS", "TQQQ_SQQQ", "TQQQ_QQQ", "KORU_EWY", "NVDL_NVDA", "MUU_MU", "SNXX_SNDK", "TSLL_TSLA", "MSTU_MSTR",
             "CONL_COIN", "IBIT_BTC"]


def _c(o):
    if isinstance(o, dict):
        return {str(k): _c(v) for k, v in o.items()}
    if isinstance(o, list | tuple):
        return [_c(v) for v in o]
    if isinstance(o, float | np.floating):
        return None if not math.isfinite(float(o)) else float(o)
    if isinstance(o, np.integer | np.bool_):
        return o.item()
    if isinstance(o, pd.Timestamp):
        return o.isoformat()
    return o


def leg_cost(sym: str) -> float:
    """Taker fee + slip per side (bp): slip = max(1.0, half the median quoted spread over the 12-08 book snapshots)."""
    hs = D.half_spread_bp(sym)
    return U.TAKER_BP + max(1.0, hs if np.isfinite(hs) else 1.0)


def nw_mean(x: np.ndarray, lag: int | None = None) -> dict:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 3:
        return {"n": n}
    lag = G.nw_auto_lag(n) if lag is None else lag
    mu = float(x.mean())
    e = x - mu
    v = float(e @ e) / n
    for k in range(1, min(lag, n - 1) + 1):
        v += 2 * (1 - k / (lag + 1)) * float(e[k:] @ e[:-k]) / n
    se = math.sqrt(max(v, 0) / n)
    t = mu / se if se > 0 else float("nan")
    return {"n": n, "mean": mu, "se": se, "t": t, "p_one_sided": float(1 - stats.norm.cdf(t)) if np.isfinite(t) else None}


def seg_mask(idx, a: str | None, b: str | None) -> np.ndarray:
    m = np.ones(len(idx), bool)
    if a:
        m &= idx >= pd.Timestamp(a, tz="UTC")
    if b:
        m &= idx < pd.Timestamp(b, tz="UTC")
    return m


def segments(pr: U.Pair, p: pd.DataFrame) -> dict[str, tuple[str | None, str | None]]:
    if pr.history == "long":
        return {"llm_in_sample": (None, CUT), "clean_holdout": (CUT, END)}
    return {"exploratory": (None, END)}


# ------------------------------------------------------------------------------------------------------------ books
def books(pr: U.Pair, p: pd.DataFrame) -> dict:
    tf = pr.tf
    ca, cb = leg_cost(pr.a), leg_cost(pr.b)
    res: dict = {"costs": {"taker_side_a": ca, "taker_side_b": cb, "maker_side": MAKER_BP,
                           "rt_taker_bp": 2 * (ca + cb * abs(pr.hedge)), "rt_maker_bp": 2 * MAKER_BP * (1 + abs(pr.hedge))}}
    daily = {}
    trades = {}
    for L, z in GRID[tf]:
        sp = K.BookSpec(L=L, z_in=z, c_a=ca, c_b=cb)
        tr, pnl = K.run(p, pr.hedge, sp)
        daily[(L, z)] = K.daily(pnl, p.index)
        trades[(L, z)] = tr
    L0, z0 = PRIMARY[tf]
    sp_m = K.BookSpec(L=L0, z_in=z0, c_a=MAKER_BP, c_b=MAKER_BP)
    tr_m, pnl_m = K.run(p, pr.hedge, sp_m)
    tr_d, _ = K.run(p, pr.hedge, K.BookSpec(L=L0, z_in=z0, c_a=ca, c_b=cb), delay=1)   # one-bar-delay robustness
    geared = {}
    if pr.kind == "letf":   # index-neutral hedge at the signal bar (k_eff after intraday moves), reported, not registered
        hg = S.geared_hedge(p, pr)
        geared["taker"] = K.run(p, hg, K.BookSpec(L=L0, z_in=z0, c_a=ca, c_b=cb))[0]
        geared["maker_delay1"] = K.run(p, hg, K.BookSpec(L=L0, z_in=z0, c_a=MAKER_BP, c_b=MAKER_BP), delay=1)[0]
    first = p.index[min(int(0.8 * max(c[0] for c in GRID[tf])), len(p) - 1)]   # every cell warmed up
    res["first_day"] = str(first.date())
    for name, (a, b) in segments(pr, p).items():
        a2 = max(pd.Timestamp(a, tz="UTC") if a else first, first.normalize())
        segd = {}
        for cell, dser in daily.items():
            ds = dser[(dser.index >= a2) & (dser.index < pd.Timestamp(b, tz="UTC"))]
            segd[f"{cell[0]}/{cell[1]}"] = {"days": int(len(ds)), "daily_mean_bp": float(ds.mean()) if len(ds) else None,
                                            **K.trade_stats(trades[cell], str(a2), b)}
        pm = trades[(L0, z0)]
        res[name] = {"from": str(a2), "to": b, "grid": segd, "primary": segd[f"{L0}/{z0}"],
                     "maker_primary": K.trade_stats(tr_m, str(a2), b), "delay1_primary": K.trade_stats(tr_d, str(a2), b),
                     **{f"geared_{k}": K.trade_stats(v, str(a2), b) for k, v in geared.items()}}
    res["_daily"] = daily
    res["_trades_primary"] = trades[(L0, z0)]
    return res


def strategy_card(hid: str, seg: str, pr: U.Pair, daily: dict, a: str, b: str) -> dict:
    tf = pr.tf
    L0, z0 = PRIMARY[tf]
    x = daily[(L0, z0)]
    m = (x.index >= pd.Timestamp(a, tz="UTC")) & (x.index < pd.Timestamp(b, tz="UTC"))
    V = pd.DataFrame({f"{c[0]}/{c[1]}": d for c, d in daily.items()})[m]
    spec = G.GateSpec(name=f"{hid}_{seg}", horizon=1, step=1, mechanism=pr.mechanism, expected_sign=1, family="PAIRS",
                      hypothesis=hid, n_trials=N_TRIALS)
    card = G.strategy_gate(x[m].to_numpy(), spec, dates=list(x.index[m]), variants=V.to_numpy(), periods=365)
    card["nw_fallback"] = nw_mean(x[m].to_numpy(), lag=3)
    return card


# ------------------------------------------------------------------------------------------------------------ LETF / NAV
def letf_checks(pr: U.Pair, p: pd.DataFrame) -> dict:
    """Empirical leverage (close-to-close perp returns), session vs off-hours deviation, and the convergence regression
    (H-PAIRS-8 statistic) on the exploratory history."""
    out: dict = {}
    c = p[p.is_close]
    if len(c) > 10:
        ra, rb = c.a_c.pct_change().to_numpy()[1:], c.b_c.pct_change().to_numpy()[1:]
        ok = np.isfinite(ra) & np.isfinite(rb)
        if ok.sum() > 10:
            out["leverage_ratio_obs"] = float(np.sum(ra[ok] * rb[ok]) / np.sum(rb[ok] ** 2))
            out["leverage_ratio_expected"] = float(pr.k_a / pr.k_b) if pr.kind == "letf" else 1.0
            out["close_days"] = int(ok.sum())
    dev = (p.s - p.s.rolling(288, min_periods=230).mean()) * 1e4
    out["abs_dev_bp_session_median"] = float(dev[p.in_session].abs().median())
    out["abs_dev_bp_offhours_median"] = float(dev[~p.in_session].abs().median())
    out["conv"] = convergence_rows(p).to_dict("list")
    return out


def convergence_rows(p: pd.DataFrame) -> pd.DataFrame:
    """Per US trading day: d = s(pre-open bar close) - s(previous session close), y = s(session close) - s(pre-open)."""
    s = p.s
    closes = s[p.is_close.to_numpy()]
    pre = s[p.is_preopen.to_numpy()]
    rows = []
    cl_days = {d: v for d, v in zip(p.day[p.is_close.to_numpy()], closes.to_numpy(), strict=True)}
    pr_days = {d: v for d, v in zip(p.day[p.is_preopen.to_numpy()], pre.to_numpy(), strict=True)}
    days = sorted(cl_days)
    for i in range(1, len(days)):
        d, d0 = days[i], days[i - 1]
        if d in pr_days and np.isfinite(pr_days[d]) and np.isfinite(cl_days[d]) and np.isfinite(cl_days[d0]):
            rows.append({"day": str(d), "d": (pr_days[d] - cl_days[d0]) * 1e4, "y": (cl_days[d] - pr_days[d]) * 1e4})
    return pd.DataFrame(rows, columns=["day", "d", "y"])


def pooled_slope(df: pd.DataFrame) -> dict:
    """OLS y = a + b d (bp), SE clustered by day; one-sided p for b < 0."""
    df = df.dropna()
    if len(df) < 10:
        return {"n": len(df)}
    X = np.column_stack([np.ones(len(df)), df.d.to_numpy()])
    y = df.y.to_numpy()
    XtX_inv = np.linalg.pinv(X.T @ X)
    b = XtX_inv @ X.T @ y
    e = y - X @ b
    meat = np.zeros((2, 2))
    for _, g in df.assign(e=e, i=np.arange(len(df))).groupby("day"):
        sc = X[g.i.to_numpy()].T @ g.e.to_numpy()
        meat += np.outer(sc, sc)
    G_ = df.day.nunique()
    V = XtX_inv @ meat @ XtX_inv * (G_ / max(G_ - 1, 1))
    se = math.sqrt(V[1, 1]) if V[1, 1] > 0 else float("nan")
    t = b[1] / se if se > 0 else float("nan")
    return {"n": int(len(df)), "days": int(G_), "slope": float(b[1]), "se": se, "t": float(t),
            "p_one_sided_lt0": float(stats.norm.cdf(t)) if np.isfinite(t) else None,
            "r2": float(1 - e @ e / ((y - y.mean()) @ (y - y.mean()))) if len(y) > 2 else None,
            "mean_abs_d_bp": float(df.d.abs().mean())}


# ------------------------------------------------------------------------------------------------------------ H-PAIRS-5
def brent_wti() -> dict:
    bz, cl = D.yahoo("BZ=F"), D.yahoo("CL=F")
    df = pd.DataFrame({"bz": bz.close, "cl": cl.close}).dropna()
    df = df[(df.bz > 0) & (df.cl > 0)]
    df.index = pd.to_datetime(df.index)
    df = df[df.index < pd.Timestamp(END)]
    ls = np.log(df.bz / df.cl)
    dollar = df.bz - df.cl
    x = ls - ls.rolling(250, min_periods=200).mean()
    y = ls.shift(-20) - ls
    pos = np.arange(len(df))
    eras = {"2008-2010": ("2008", "2011"), "2011-2013 (Cushing glut)": ("2011", "2014"), "2014-2015 (export ban)": ("2014", "2016"),
            "2016-2019 (exports, Permian)": ("2016", "2020"), "2020-2022": ("2020", "2023"), "2023-2025": ("2023", "2026"),
            "2026 H1": ("2026-01-01", "2026-07-01"), "2026 H2 (to 12-07)": ("2026-07-01", END)}
    lv = {}
    for k, (a, b) in eras.items():
        q = dollar[(dollar.index >= pd.Timestamp(a)) & (dollar.index < pd.Timestamp(b))]
        if len(q):
            lv[k] = {"n": int(len(q)), **{f"p{int(v * 100)}": float(q.quantile(v)) for v in (0.05, 0.25, 0.5, 0.75, 0.95)},
                     "min": float(q.min()), "max": float(q.max())}
    out: dict = {"levels_usd": lv, "last": {"date": str(df.index[-1].date()), "brent": float(df.bz.iloc[-1]), "wti": float(df.cl.iloc[-1]),
                                            "spread_usd": float(dollar.iloc[-1]), "log_spread": float(ls.iloc[-1]),
                                            "pct_rank_since_2008": float((dollar <= dollar.iloc[-1]).mean())}}
    rows = pos[::5]
    cut = pd.Timestamp(CUT)
    tgt_date = pd.Series(df.index).shift(-20)
    segs = {"llm_in_sample": [r for r in rows if pd.notna(tgt_date.iloc[r]) and tgt_date.iloc[r] < cut],
            "clean_holdout": [r for r in rows if df.index[r] >= cut and pd.notna(tgt_date.iloc[r])]}
    ret = ls.diff().to_numpy()
    out["cards"] = {}
    for seg, rr in segs.items():
        rr = np.array(rr)
        yy, xx = y.to_numpy()[rr], x.to_numpy()[rr]
        spec = G.GateSpec(name=f"H-PAIRS-5_{seg}", horizon=20, step=5, expected_sign=-1, family="PAIRS", hypothesis="H-PAIRS-5",
                          mechanism="US Gulf export arbitrage + Cushing storage pull the Brent-WTI spread back toward its cost band.")
        card = G.predictive_gate(yy, xx, spec, feature_names=["dev_250d"], dates=[df.index[r] for r in rr], ret=ret, rows=rr)
        if card.get("checks", {}).get("data") == "fail":   # too few rows for the battery: NW / Hansen-Hodrick slope only
            ok = np.isfinite(yy) & np.isfinite(xx)
            card["inference"] = G.inference(yy[ok], np.column_stack([np.ones(ok.sum()), xx[ok]]), 1, 20, 5, -1)
            card["inference"]["fallback"] = "battery skipped (fewer than 60 rows); slope inference only"
        out["cards"][seg] = card
    # descriptive: fraction of large deviations reversed within 20 days, and the dollar spread series (weekly) for the report
    big = x.abs() > 2 * x.rolling(250, min_periods=200).std()
    rev = (np.sign(y) == -np.sign(x))[big & y.notna()]
    out["big_dev_reversal_share"] = float(rev.mean()) if len(rev) else None
    out["weekly_dollar"] = {str(k.date()): float(v) for k, v in dollar.resample("W").last().dropna().items()}
    return out


# ------------------------------------------------------------------------------------------------------------ capacity
def capacity(pr: U.Pair, p: pd.DataFrame) -> dict:
    bk = D.books()
    out: dict = {}
    for leg, sym in (("a", pr.a), ("b", pr.b)):
        sp = U.spec(sym)
        q = bk[bk.symbol == sym] if len(bk) else bk
        out[leg] = {"symbol": sym, "min_order_usd": max(sp.get("min_notional", 0) or 0, (sp.get("min_qty") or 0) * (sp.get("last") or 0)),
                    "turnover24h_usd": sp.get("turnover24h_usd"), "spread_bp_med": float(q.spread_bp.median()) if len(q) else None,
                    "depth10_usd_med": float(q.depth_usd_10bp.median()) if len(q) and "depth_usd_10bp" in q else None,
                    "funding_interval_min": sp.get("funding_interval_min"), "tick": sp.get("tick"), "min_qty": sp.get("min_qty")}
    need = max(out["a"]["min_order_usd"], out["b"]["min_order_usd"] / max(abs(pr.hedge), 1e-9))
    out["min_a_leg_usd_for_both_mins"] = float(need)
    out["fits_our_size"] = bool(need <= OUR_LEG_USD[1] * 1.0 + 1e-9)
    d10 = [out[k]["depth10_usd_med"] for k in ("a", "b") if out[k]["depth10_usd_med"] is not None]
    out["depth10_min_usd"] = float(min(d10)) if d10 else None
    # worst 1-day move of the spread (bp) -> per-leg notional that keeps a 1-day worst case under $2
    dd = (p.s.resample("1D").last().diff().abs() * 1e4).dropna()
    out["spread_worst_day_bp"] = float(dd.max()) if len(dd) else None
    out["leg_usd_for_2usd_worst_day"] = float(2.0 / (dd.max() / 1e4)) if len(dd) and dd.max() > 0 else None
    return out


# ------------------------------------------------------------------------------------------------------------ run
def run() -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "cards").mkdir(exist_ok=True)
    ev: dict = {"as_of": pd.Timestamp.now(tz="UTC").isoformat(), "end": END, "cut": CUT, "pairs": {}}
    cards: dict = {}
    conv_pool = []
    for pr in U.PAIRS:
        print("pair", pr.pid, flush=True)
        try:
            p = S.panel(pr, end=END)
        except FileNotFoundError as e:
            ev["pairs"][pr.pid] = {"pair": U.as_dict(pr), "skip": f"missing data: {e}"}
            continue
        if len(p) < 300:
            ev["pairs"][pr.pid] = {"pair": U.as_dict(pr), "skip": f"too short ({len(p)} bars)"}
            continue
        L0 = PRIMARY[pr.tf][0]
        rec: dict = {"pair": U.as_dict(pr), "bars": int(len(p)), "start": str(p.index.min()), "end": str(p.index.max())}
        rec["battery"] = {"full": S.battery(p, pr, pr.tf, L0)}
        if pr.history == "long":
            rec["battery"]["llm_in_sample"] = S.battery(p, pr, pr.tf, L0, None, CUT)
            rec["battery"]["clean_holdout"] = S.battery(p, pr, pr.tf, L0, CUT, END)
        if pr.full:
            bk = books(pr, p)
            daily = bk.pop("_daily")
            trp = bk.pop("_trades_primary")
            rec["books"] = bk
            rec["capacity"] = capacity(pr, p)
            if len(trp):
                trp.astype({"entry_ts": str, "exit_ts": str}).to_csv(OUT / f"trades_{pr.pid}.csv", index=False)
            for seg, (a, b) in segments(pr, p).items():
                a2 = bk[seg]["from"]
                hid = pr.hyp if pr.hyp in BOOK_IDS else f"X-{pr.pid}"
                card = strategy_card(hid, seg, pr, daily, a2, b)
                G.write_card(card, OUT / "cards" / f"{hid}_{seg}.json")
                if pr.hyp in BOOK_IDS:
                    cards[(pr.hyp, seg)] = card
                rec.setdefault("cards", {})[seg] = {"verdict": card.get("verdict"), "checks": card.get("checks"),
                                                    "p_inference": card.get("inference", {}).get("p_inference"),
                                                    "t_nw": card.get("inference", {}).get("t_nw"),
                                                    "sharpe_ann": card.get("inference", {}).get("sharpe_ann"),
                                                    "dsr": card.get("multiple_testing", {}).get("dsr", {}).get("dsr"),
                                                    "pbo": card.get("multiple_testing", {}).get("pbo", {}).get("pbo"),
                                                    "nw_fallback": card.get("nw_fallback"), "n": card.get("n"),
                                                    "reason": card.get("reason")}
            if pr.kind == "letf" or pr.pid == "IBIT_BTC":
                lc = letf_checks(pr, p)
                cv = pd.DataFrame(lc.pop("conv"))
                lc["convergence"] = pooled_slope(cv)
                rec["letf"] = lc
                if pr.pid in LETF_POOL and len(cv):
                    conv_pool.append(cv.assign(pair=pr.pid))
        ev["pairs"][pr.pid] = rec
    if conv_pool:
        allc = pd.concat(conv_pool)
        ev["convergence_pooled_exploratory"] = pooled_slope(allc)
        ev["convergence_pooled_exploratory"]["pairs"] = sorted(allc.pair.unique())
    print("brent-wti", flush=True)
    bw = brent_wti()
    for seg, c in bw["cards"].items():
        G.write_card(c, OUT / "cards" / f"H-PAIRS-5_{seg}.json")
        cards[("H-PAIRS-5", seg)] = c
    ev["brent_wti"] = {k: v for k, v in bw.items() if k != "cards"}
    ev["brent_wti"]["cards"] = {seg: {"verdict": c.get("verdict"), "checks": c.get("checks"), "slope": c.get("inference", {}).get("beta"),
                                      "t_nw": c.get("inference", {}).get("t_nw"), "t_hh": c.get("inference", {}).get("t_hh"),
                                      "p_inference": c.get("inference", {}).get("p_inference"), "n": c.get("n")}
                                for seg, c in bw["cards"].items()}
    ev["verdicts"] = verdicts(cards)
    ev["table"] = table(ev)
    ev["shortlist"] = shortlist(ev)
    (OUT / "eval.json").write_text(json.dumps(_c(ev), indent=1, default=str), encoding="utf-8")
    write_shortlist(ev)
    return ev


def _est_p(card: dict) -> tuple[float | None, float | None, str]:
    """Registered-direction estimate and one-sided p from the card (inference: the larger of the NW and HH p); the NW
    fallback when the card had too few rows for the battery."""
    inf = card.get("inference") or {}
    if inf.get("p_inference") is not None:
        return inf.get("beta"), inf.get("p_inference"), "card"
    fb = card.get("nw_fallback") or {}
    return fb.get("mean"), fb.get("p_one_sided"), "nw_fallback (card had too few rows)"


def verdicts(cards: dict) -> dict:
    out: dict = {}
    ps_hold = {}
    for (hid, seg), c in cards.items():
        est, p, src = _est_p(c)
        out.setdefault(hid, {})[seg] = {"est": est, "p": p, "p_source": src, "gate": c.get("verdict"), "checks": c.get("checks")}
        if seg == "clean_holdout" and p is not None:
            ps_hold[hid] = p
    holm = G.holm(ps_hold) if ps_hold else {}
    for hid, segs in out.items():
        sign = -1 if hid == "H-PAIRS-5" else 1
        for seg, r in segs.items():
            est, p = r["est"], r["p"]
            if est is None or p is None:
                r["verdict"] = "inconclusive"
                continue
            right = est * sign > 0
            if seg == "clean_holdout":
                r["p_holm"] = holm.get(hid)
                ok = right and p < 0.05 and (holm.get(hid) or 1) < 0.05
            else:
                ok = right and p < 0.05
            if (r.get("checks") or {}).get("data") == "fail":   # the econ gate could not run (fewer than 60 rows): never supports
                ok = False
                r["note"] = "econ gate data check failed (fewer than 60 rows); p from the fallback inference is descriptive"
            r["verdict"] = "supports" if ok else ("contradicts" if not right else "inconclusive")
        a, b = segs.get("llm_in_sample", {}).get("verdict"), segs.get("clean_holdout", {}).get("verdict")
        segs["pooled"] = {"verdict": "supports" if (a == "supports" and b == "supports") else
                          ("contradicts" if b == "contradicts" else "inconclusive")}
    return out


GRADE_RANK = {"A": 0, "B": 1, "C": 2, "D": 3}
CAVEATS = {
    "CONL_COIN": ["CONLUSDT book is thin: median quoted spread ~14 bp, ~$650 within 10 bp; legs of $10-15 only",
                  "CONL tick 0.001 on a ~$1.3 price = 7.7 bp per tick: maker queue priority matters"],
    "SOXL_SOXX": ["SOXXUSDT funding hit 0.87-1.41 % per 8 h on 2026-08-02/03 (cap 2 %): one short-spread trade lost 1052 bp "
                  "net on funding alone; never carry the pair through a settlement when |funding| on SOXX > 0.1 %",
                  "SOXX perp ~$1 M a day vs SOXL ~$690 M: SOXX is the leg to quote passively"],
    "NVDL_NVDA": ["NVDLUSDT median quoted spread ~10 bp, ~$1.8 k within 10 bp; NVDA side is deep"],
}


def table(ev: dict) -> list[dict]:
    rows = []
    for pid, r in ev["pairs"].items():
        pr = U.BY_ID[pid]
        if "skip" in r:
            rows.append({"pair": pid, "legs": f"{pr.a} / {pr.b}", "grade": pr.grade, "skip": r["skip"]})
            continue
        bf = r["battery"]["full"]
        last = r["battery"].get("clean_holdout") or bf
        row = {"pair": pid, "legs": f"{pr.a} / {pr.b}", "grade": pr.grade, "kind": pr.kind, "tf": pr.tf, "history": pr.history,
               "hyp": pr.hyp, "full_battery": pr.full, "start": r["start"][:10],
               "stationary_1h": (last.get("stationarity_1h") or {}).get("verdict"),
               "adf_p_1h": (last.get("stationarity_1h") or {}).get("adf_p"),
               "eg_p_1h": (last.get("engle_granger_1h") or {}).get("p"),
               "johansen_rank": (last.get("johansen_1h") or {}).get("rank_trace_95"),
               "hl_1h": (last.get("ou_1h") or {}).get("half_life"), "hl_1h_ci90": (last.get("ou_1h") or {}).get("ci90"),
               "hl_base": (last.get("ou_base") or {}).get("half_life"), "dev_sd_bp": (last.get("dev_bp") or {}).get("sd"),
               "dev_abs_q99_bp": (last.get("dev_bp") or {}).get("abs_q99"), "crossings_per_day": last.get("crossings_per_day"),
               "funding_carry_bp_yr_long_spread": (last.get("funding_bp_year") or {}).get("long_spread_carry"),
               "turnover_min_usd_day": min((last.get("turnover_usd_day") or {"a": 0, "b": 0}).values())}
        if pr.full:
            seg = "clean_holdout" if pr.history == "long" else "exploratory"
            pm = r["books"][seg]["primary"]
            mk = r["books"][seg]["maker_primary"]
            dl = r["books"][seg].get("delay1_primary", {})
            row.update(segment=seg, trades=pm.get("trades"), gross_bp_trade=pm.get("gross_bp"), net_taker_bp_trade=pm.get("net_bp"),
                       daily_net_taker_bp=pm.get("daily_mean_bp"), net_maker_bp_trade=mk.get("net_bp"),
                       gross_bp_trade_delay1=dl.get("gross_bp"), net_taker_bp_trade_delay1=dl.get("net_bp"),
                       rt_taker_bp=r["books"]["costs"]["rt_taker_bp"], rt_maker_bp=r["books"]["costs"]["rt_maker_bp"],
                       gate=r.get("cards", {}).get(seg, {}).get("verdict"),
                       p_nw=(r.get("cards", {}).get(seg, {}).get("nw_fallback") or {}).get("p_one_sided"),
                       fits_our_size=r["capacity"]["fits_our_size"], min_a_leg_usd=r["capacity"]["min_a_leg_usd_for_both_mins"],
                       depth10_min_usd=r["capacity"]["depth10_min_usd"], leg_usd_2usd_worst_day=r["capacity"]["leg_usd_for_2usd_worst_day"])
            if "letf" in r:
                row.update(leverage_obs=r["letf"].get("leverage_ratio_obs"), leverage_exp=r["letf"].get("leverage_ratio_expected"),
                           conv_slope=r["letf"]["convergence"].get("slope"), conv_t=r["letf"]["convergence"].get("t"))
        hv = ev.get("verdicts", {}).get(pr.hyp, {})
        if hv:
            row["verdicts"] = {k: v.get("verdict") for k, v in hv.items()}
        rows.append(row)

    def key(x):
        g = GRADE_RANK.get(x["grade"], 9)
        edge = x.get("gross_bp_trade_delay1")
        mk = (edge - x.get("rt_maker_bp", 8)) if edge is not None else -1e9
        return (g, 0 if x.get("full_battery") else 1, -mk)
    return sorted(rows, key=key)


def shortlist(ev: dict, k: int = 5) -> list[str]:
    """Top pairs for the maker-based execution agent (rule v2, revised 2026-12-08 after a first look at the exploratory
    table: v1 required >= $1 M a day on both legs, which is irrelevant at $10-15 legs; capacity is now judged by the book).
    Grade A / B, full battery; mean-reverting (ADF / KPSS stationary, or an OU half-life CI upper bound under one week);
    gross edge per trade of the primary book above the all-maker round trip both at the signal bar AND with one bar of
    delay (so it is not last-price bounce or a stale print); both legs >= $250 k a day and >= $300 of depth within 10 bp
    (20x a $15 leg); both exchange minimums within our leg size. Ranked by the one-bar-delay gross edge net of the maker
    round trip."""
    cand = []
    for r in ev["table"]:
        if r.get("skip") or not r.get("full_battery") or r["grade"] not in ("A", "B"):
            continue
        g, gd, rt = r.get("gross_bp_trade"), r.get("gross_bp_trade_delay1"), r.get("rt_maker_bp", 8)
        if g is None or gd is None or g <= rt or gd <= rt:
            continue
        if (r.get("turnover_min_usd_day") or 0) < 2.5e5 or (r.get("depth10_min_usd") or 0) < 300:
            continue
        ci = r.get("hl_1h_ci90") or [None, None]
        if r.get("stationary_1h") != "stationary" and not (ci[1] is not None and np.isfinite(ci[1]) and ci[1] < 24 * 7):
            continue
        if not r.get("fits_our_size"):
            continue
        cand.append((gd - rt, r["pair"]))
    return [pid for _, pid in sorted(cand, reverse=True)[:k]]


def watchlist(ev: dict) -> list[dict]:
    """Grade-A pairs that miss the shortlist on one criterion, with the reason (for the execution agent's judgement)."""
    out = []
    for r in ev["table"]:
        if r.get("skip") or not r.get("full_battery") or r["pair"] in ev["shortlist"] or r["grade"] not in ("A", "B"):
            continue
        rt, g, gd = r.get("rt_maker_bp", 8), r.get("gross_bp_trade"), r.get("gross_bp_trade_delay1")
        why = []
        if g is None or g <= rt:
            why.append(f"gross {g:.1f} bp <= maker RT {rt:.0f}" if g is not None else "no trades")
        elif gd is None or gd <= rt:
            why.append(f"edge gone with one bar of delay ({gd:.1f} bp <= maker RT {rt:.0f})" if gd is not None else "no delayed trades")
        if (r.get("turnover_min_usd_day") or 0) < 2.5e5:
            why.append(f"thin leg (${(r.get('turnover_min_usd_day') or 0) / 1e3:.0f} k a day)")
        if (r.get("depth10_min_usd") or 0) < 300:
            why.append(f"depth within 10 bp ${r.get('depth10_min_usd') or 0:.0f}")
        if not r.get("fits_our_size"):
            why.append(f"exchange minimum needs a ${r.get('min_a_leg_usd'):.0f} leg")
        ci = r.get("hl_1h_ci90") or [None, None]
        if r.get("stationary_1h") != "stationary" and not (ci[1] is not None and np.isfinite(ci[1]) and ci[1] < 24 * 7):
            why.append(f"not mean-reverting within a week ({r.get('stationary_1h')}, HL CI {ci})")
        if len(why) == 1 and (gd or -1e9) > 0:
            out.append({"pair": r["pair"], "legs": r["legs"], "miss": why[0], "gross_bp_trade": g, "gross_bp_trade_delay1": gd,
                        "rt_maker_bp": rt, "hl_1h": r.get("hl_1h"), "stationary_1h": r.get("stationary_1h")})
    return out


def write_shortlist(ev: dict) -> None:
    items = []
    for pid in ev["shortlist"]:
        pr = U.BY_ID[pid]
        r = ev["pairs"][pid]
        row = next(x for x in ev["table"] if x["pair"] == pid)
        seg = row["segment"]
        defn = ("s = log(P_A / P_B) on perp last (or mid) prices" if pr.kind == "log" else
                f"LETF implied-index spread s = log I_A - log I_B, I_X(t) = I_X(c) (1 + (P_X(t)/P_X(c) - 1)/k_X), k_A {pr.k_a:+g}, "
                f"k_B {pr.k_b:+g}, c = last US session close (16:00 NY, 13:00 early close) before t")
        items.append({
            "pair": pid, "grade": pr.grade, "legs": {"A": U.spec(pr.a), "B": U.spec(pr.b)},
            "mechanism": pr.mechanism, "hypotheses": [h for h in (pr.hyp,) if h] + (["H-PAIRS-8"] if pid in LETF_POOL else []),
            "spread_definition": defn, "mult_a": pr.mult_a,
            "hedge_ratio_method": ("fixed beta 1 in log (dollar-neutral: $1 A vs $1 B)" if pr.kind == "log" else
                                   f"index-neutral at entry: $1 A vs $h B with h = -k_eff,A / k_eff,B, k_eff = k x / (P / P_ref), x = 1 + (P / P_ref - 1) / k "
                                   f"(ai_trader.research.pairs.spread.geared_hedge); h = {pr.hedge:+g} right after a US close. Re-hedge at each US close "
                                   f"if a position is carried through it (the funds reset their leverage there)"),
            "dollar_hedge_B_per_A": pr.hedge,
            "signal_reference": {"tf": pr.tf, "zscore_L_bars": PRIMARY[pr.tf][0], "z_in": PRIMARY[pr.tf][1], "z_stop": PRIMARY[pr.tf][1] + 3.0,
                                 "exit": "z crosses 0", "max_hold_bars": PRIMARY[pr.tf][0]},
            "stats": {k: row.get(k) for k in ("stationary_1h", "hl_1h", "hl_1h_ci90", "hl_base", "dev_sd_bp", "dev_abs_q99_bp",
                                              "crossings_per_day", "gross_bp_trade", "net_taker_bp_trade", "net_maker_bp_trade",
                                              "rt_taker_bp", "rt_maker_bp", "trades", "funding_carry_bp_yr_long_spread")},
            "stats_segment": seg, "capacity": r["capacity"],
            "funding": {"interval_min": {"A": U.spec(pr.a).get("funding_interval_min"), "B": U.spec(pr.b).get("funding_interval_min")},
                        "rate_now": {"A": U.spec(pr.a).get("funding_rate_now"), "B": U.spec(pr.b).get("funding_rate_now")},
                        "carry_bp_year_long_spread": row.get("funding_carry_bp_yr_long_spread")},
            "data_paths": {"klines_5m": [f"data/research/pairs/raw/bybit/last_5m_{pr.a}.parquet", f"data/research/pairs/raw/bybit/last_5m_{pr.b}.parquet"],
                           "funding": [f"data/research/pairs/raw/bybit/funding_{pr.a}.parquet", f"data/research/pairs/raw/bybit/funding_{pr.b}.parquet"],
                           "books": "data/research/pairs/raw/bybit/book_snapshots.jsonl",
                           "reader": f"ai_trader.research.pairs.spread.panel(ai_trader.research.pairs.universe.BY_ID['{pid}'])",
                           "refresh": "python -m ai_trader.research.pairs.data fetch --no-yahoo"},
            "caveats": CAVEATS.get(pid, []) + [
                f"one bar (5m) of delay cuts the gross edge from {row.get('gross_bp_trade') or 0:.0f} to {row.get('gross_bp_trade_delay1') or 0:.0f} bp a trade: "
                "most of the at-signal edge is last-price bounce / stale prints of the thinner leg; quote-based fills decide",
                "exploratory history only (listed after the knowledge cutoff); selected on that history: the forward test (H-PAIRS-9) is the evidence"],
            "exploratory_variants": {k: r["books"][seg].get(k) for k in ("primary", "delay1_primary", "maker_primary", "geared_taker", "geared_maker_delay1")},
        })
    doc = {"schema": "pairs.shortlist.v1", "as_of": ev["as_of"], "source": "src/ai_trader/research/pairs/study.py",
           "report": "research/reports/pairs_2026-12-08.md", "fees_assumed": {"taker_bp": U.TAKER_BP, "maker_bp": U.MAKER_BP, "note": "non-VIP schedule; check the account's actual fee tier"},
           "selection_rule": shortlist.__doc__.strip(), "pairs": items, "watchlist": watchlist(ev)}
    (U.BASE / "shortlist.json").write_text(json.dumps(_c(doc), indent=1, default=str), encoding="utf-8")


def record() -> None:
    from ai_trader.research.hypotheses import record as rec

    ev = json.loads((OUT / "eval.json").read_text(encoding="utf-8"))
    for hid, segs in ev["verdicts"].items():
        for seg in ("llm_in_sample", "clean_holdout", "pooled"):
            r = segs.get(seg)
            if not r:
                continue
            m = {k: r.get(k) for k in ("est", "p", "p_holm", "p_source", "gate") if r.get(k) is not None}
            if hid in BOOK_IDS:
                pid = BOOK_IDS[hid]
                if seg in ev["pairs"][pid]["books"]:
                    m["primary"] = ev["pairs"][pid]["books"][seg]["primary"]
            rec(hid, seg, r["verdict"], m, note="econ-gate-v1 card data/research/pairs/out/cards/" + f"{hid}_{seg}.json" if seg != "pooled" else "pooled",
                data="Bybit public v5 perps" if hid != "H-PAIRS-5" else "yfinance BZ=F / CL=F daily")
    print("recorded")


if __name__ == "__main__":
    if sys.argv[1:2] == ["run"]:
        e = run()
        print(json.dumps(_c({"verdicts": e["verdicts"], "shortlist": e["shortlist"]}), indent=1, default=str))
    elif sys.argv[1:2] == ["record"]:
        record()
