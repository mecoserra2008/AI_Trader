"""SPREADSC study (H-SPC-1..8, registered in research/hypotheses.yaml before any number of this phase).

    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.spreadsc.study [--record]
        -> data/research/spreadsc/{panel_R.parquet, panel_UB.parquet, panel_S.parquet, portfolios.parquet, results.json,
           tables.md, cards/*.json}

Inputs (read-only): data/research/spreadsb/streams/phaseC_streams.parquet (spread sleeves), data/research/blend/panel.parquet
(60/40 legs, spec A, BTC, ^GSPC, T-bill), PORT streams (spec B). Research only: no orders, no live code, no keys.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ai_trader.research.blend import core as B
from ai_trader.research.spreadsc import core as C

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "data" / "research" / "spreadsc"
STREAMS = ROOT / "data" / "research" / "spreadsb" / "streams" / "phaseC_streams.parquet"
BLEND = ROOT / "data" / "research" / "blend"
CUT = pd.Timestamp("2026-07-01")
LONG = ("2021-06-01", "2026-12-06")
SPREAD = ("2026-01-21", "2026-12-06")
N_PRIOR = 2097
SEED = 20261210
VT = 0.10
METHODS = ["EW", "IV", "ERC", "HRP", "MV", "MDR"]
S_LONG = ["CORE", "SPECA", "SPECB", "CRACK321", "CRUSH"]
BYBIT = ["PAXG_USDC", "IBIT_BTC", "EWY_KODEX200"]
S_SPREAD = S_LONG + ["GLD_XAU"] + BYBIT
NONSPREAD = ["CORE", "SPECA", "SPECB"]
SHORT = {"IBIT_BTC", "EWY_KODEX200"}  # < 120 days: inference-unsafe
KIND = {
    "R": {"PAXG_USDC": "quote_haircut", "IBIT_BTC": "realistic", "EWY_KODEX200": "realistic"},
    "UB": {"PAXG_USDC": "MT_i", "IBIT_BTC": "MT_i", "EWY_KODEX200": "MT_i"},
    "S": {"PAXG_USDC": "quote_haircut", "IBIT_BTC": "printed_only", "EWY_KODEX200": "printed_only"},
}
CASES = ["R", "UB", "S"]
COST = {s: (2.0 if s == "CORE" else 5.5) for s in S_SPREAD}
MECH = ("Diversification across payers: slow-capital / hedging-pressure trend premium (spec A, spec B), refiners' and "
        "crushers' margin arbitrage (CRACK, CRUSH), arbitrage-capital-constrained correction of thin legs (Bybit spreads, "
        "GLD/XAU), equity and term premia (60/40). Independent payers lower the book's variance more than its mean, so the "
        "Sharpe of the sum rises with the effective number of bets only if each sleeve's mean is real.")


# ============================================================================================ panel
def _spread_sleeves(case: str, role: str = "primary") -> pd.DataFrame:
    d = pd.read_parquet(STREAMS)
    d = d[d.role == role]
    cols = {}
    for sid in ["CRACK321", "CRUSH", "GLD_XAU"] + BYBIT:
        kind = KIND[case].get(sid, "realistic")
        x = d[(d.strategy == sid) & (d.kind == kind)].sort_values("date")
        if x.date.duplicated().any():
            raise ValueError(f"{sid} {kind}: duplicated dates across segments")
        cols[sid] = pd.Series(x.r.to_numpy(float), index=pd.DatetimeIndex(x.date))
    return pd.DataFrame(cols)


def _spec_b(grid: pd.DatetimeIndex) -> tuple[pd.Series, float]:
    from ai_trader.research import port_study as PS

    w = PS.load_streams()[0].to_pandas().set_index("date")
    R = w[PS.SPEC_B].dropna()
    R.index = pd.DatetimeIndex(R.index)
    k = 0.10 / (R[R.index < CUT].std(ddof=1) * math.sqrt(365))  # same rule as BLEND's spec A (10 % IS vol)
    return (k * R).reindex(grid), float(k)


def build_panels() -> tuple[dict, pd.DataFrame, dict]:
    """Simple daily returns per case (and the `chosen` variant for case R), the BLEND panel (log) and build metadata."""
    P = pd.read_parquet(BLEND / "panel.parquet")
    grid = P.index
    rf = P["cash_tbill"]
    Rb = np.expm1(P[["bh_gspc", "bh_ief"]])
    core = B.backtest(Rb, rf, None, {"bh_gspc": 2.0, "bh_ief": 2.0}, fixed={"bh_gspc": 0.6, "bh_ief": 0.4}, start="2021-02-15")
    base = pd.DataFrame({"CORE": core["r"].reindex(grid), "SPECA": np.expm1(P["spec_a"])}, index=grid)
    sb, kb = _spec_b(grid)
    base["SPECB"] = sb
    panels = {}
    for case in CASES:
        panels[case] = pd.concat([base, _spread_sleeves(case).reindex(grid)], axis=1)[S_SPREAD]
    panels["R_chosen"] = pd.concat([base, _spread_sleeves("R", "chosen").reindex(grid)], axis=1)[S_SPREAD]
    meta = {"spec_b_k_per_R": kb, "core": "60/40 ^GSPC/IEF, monthly rebalance from 2021-02-15, 2 bp per side (blend.core.backtest)",
            "columns": {c: {"first": str(panels["R"][c].first_valid_index().date()), "last": str(panels["R"][c].last_valid_index().date()),
                            "n": int(panels["R"][c].notna().sum())} for c in S_SPREAD}}
    return panels, P, meta


# ============================================================================================ helpers
def seg_masks(idx: pd.DatetimeIndex) -> dict:
    return {"full": np.ones(len(idx), bool), "is": np.asarray(idx < CUT), "ho": np.asarray(idx >= CUT)}


def _logs(R: pd.DataFrame) -> pd.DataFrame:
    return np.log1p(R)


def _clean(o, k: int = 6):
    if isinstance(o, dict):
        return {str(a): _clean(b, k) for a, b in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v, k) for v in o]
    if isinstance(o, (np.floating, float)):
        v = float(o)
        return None if not math.isfinite(v) else round(v, k)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, pd.Timestamp):
        return str(o.date())
    return o


def corr_mat(G: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Pairwise-complete Pearson correlations and pair counts."""
    Cm = G.corr(min_periods=20)
    ok = G.notna().astype(float)
    N = ok.T @ ok
    return Cm, N


def enb_on(G: pd.DataFrame) -> dict:
    X = G.dropna()
    X = X.loc[:, X.std() > 0]
    if len(X) < 10 or X.shape[1] < 2:
        return {"n": len(X), "k": X.shape[1]}
    e = C.enb(np.corrcoef(X.to_numpy().T))
    Cm = X.corr().to_numpy()
    off = Cm[~np.eye(len(Cm), dtype=bool)]
    return {**e, "n": len(X), "cols": list(X.columns), "start": str(X.index[0].date()), "end": str(X.index[-1].date()),
            "mean_abs_corr": float(np.abs(off).mean()), "mean_corr": float(off.mean())}


# ============================================================================================ 1. sleeves and correlations
def sleeve_metrics(panels: dict, rf: pd.Series) -> dict:
    out = {}
    for case in CASES:
        G = _logs(panels[case])
        for s in S_SPREAD:
            if case != "R" and s not in BYBIT:
                continue
            g = G[s].loc[: SPREAD[1]].dropna()
            if s in S_LONG:
                g = g.loc[LONG[0]:]
            out[f"{s}:{case}"] = {seg: B.metrics(g[m], rf) for seg, m in seg_masks(g.index).items() if m.sum() >= 2}
    return out


def correlations(panels: dict, P: pd.DataFrame, tdays: pd.DatetimeIndex) -> dict:
    res: dict = {}
    btc = P["bh_btc"]
    for case in ("R", "UB"):
        G = _logs(panels[case]).loc[: SPREAD[1]]
        # (a) U_long sleeves: full / IS / HO matrices and ENB, tails
        GL = G.loc[LONG[0]: LONG[1], S_LONG]
        if case == "R":
            res["long"] = {}
            for seg, m in seg_masks(GL.index).items():
                Gs = GL[m]
                Cm, N = corr_mat(Gs)
                res["long"][seg] = {"corr": Cm.round(4).to_dict(), "n": N.astype(int).to_dict(), "enb": enb_on(Gs)}
                b = btc.reindex(Gs.index)
                thr = b.quantile(0.10)
                res["long"][seg]["tail_btc"] = enb_on(Gs[b <= thr])
                res["long"][seg]["tail_btc"]["corr"] = Gs[b <= thr].corr().round(4).to_dict()
                Gt = B.to_trading_clock(Gs, tdays)
                sp = P["bh_gspc"].reindex(Gt.index)
                thr2 = sp.quantile(0.10)
                res["long"][seg]["tail_spx"] = enb_on(Gt[sp <= thr2])
                res["long"][seg]["tail_spx"]["corr"] = Gt[sp <= thr2].corr().round(4).to_dict()
            res["long"]["rolling90"] = rolling_summary(GL)
        # (b) spread era: 7 sleeves with >= 120 days on their common window; all 9 on the common window (short)
        GS = G.loc[SPREAD[0]: SPREAD[1], S_SPREAD]
        seven = [s for s in S_SPREAD if s not in SHORT]
        Cm, N = corr_mat(GS)
        res[f"spread_{case}"] = {"pairwise": Cm.round(4).to_dict(), "n": N.astype(int).to_dict(),
                                 "enb7": enb_on(GS[seven]), "enb9": enb_on(GS), "rolling90": rolling_summary(GS)}
        b = btc.reindex(GS.index)
        tail = GS[b <= b.quantile(0.10)]
        res[f"spread_{case}"]["tail_btc_enb7"] = enb_on(tail[seven])
        res[f"spread_{case}"]["tail_btc_corr"] = tail.corr(min_periods=5).round(4).to_dict()
        Gt = B.to_trading_clock(GS, tdays)
        sp = P["bh_gspc"].reindex(Gt.index)
        tail2 = Gt[sp <= sp.quantile(0.10)]
        res[f"spread_{case}"]["tail_spx_enb7"] = enb_on(tail2[seven])
        res[f"spread_{case}"]["tail_spx_corr"] = tail2.corr(min_periods=5).round(4).to_dict()
        # (c) exposure to the market: corr with BTC (UTC) and S&P (trading clock), tail means
        mk = {}
        for s in S_SPREAD:
            if case == "UB" and s not in BYBIT:
                continue
            g = G[s].dropna()
            g = g.loc[LONG[0]:] if s in S_LONG else g
            row = {}
            D = pd.concat([g, btc.reindex(g.index)], axis=1, keys=["s", "m"]).dropna()
            row["btc"] = {**B.corr_ci(D.s.to_numpy(), D.m.to_numpy(), seed=SEED), **_tail(D)}
            Gt1 = B.to_trading_clock(g.to_frame("s"), tdays)
            D2 = pd.concat([Gt1["s"], P["bh_gspc"].reindex(Gt1.index)], axis=1, keys=["s", "m"]).dropna()
            row["spx"] = {**B.corr_ci(D2.s.to_numpy(), D2.m.to_numpy(), seed=SEED), **_tail(D2)}
            mk[s] = row
        res[f"market_{case}"] = mk
    return res


def _tail(D: pd.DataFrame) -> dict:
    thr = D.m.quantile(0.10)
    t = D.s[D.m <= thr].to_numpy()
    o = D.s[D.m > thr].to_numpy()
    nw = B.nw_mean_t(t)
    return {"n_tail": len(t), "tail_mean_bp": float(t.mean() * 1e4), "tail_t": nw["t"], "other_mean_bp": float(o.mean() * 1e4)}


def rolling_summary(G: pd.DataFrame, win: int = 90, minp: int = 60) -> dict:
    cols = list(G.columns)
    pairs, series = {}, []
    for i, a in enumerate(cols):
        for b in cols[i + 1:]:
            r = G[a].rolling(win, min_periods=minp).corr(G[b]).replace([np.inf, -np.inf], np.nan).dropna()
            if len(r) < 10:
                continue
            pairs[f"{a}|{b}"] = {"n": len(r), "median": float(r.median()), "p05": float(r.quantile(0.05)),
                                 "p95": float(r.quantile(0.95)), "min": float(r.min()), "max": float(r.max()),
                                 "max_date": str(r.idxmax().date())}
            series.append(r.rename(f"{a}|{b}"))
    out = {"pairs": pairs}
    if series:
        avg = pd.concat(series, axis=1).mean(axis=1, skipna=True).dropna()
        out["avg"] = {"median": float(avg.median()), "max": float(avg.max()), "max_date": str(avg.idxmax().date()),
                      "min": float(avg.min()), "weekly": {str(k.date()): round(float(v), 4) for k, v in avg.iloc[::7].items()}}
    return out


# ============================================================================================ 2. portfolios
def run_cfg(cf: dict, panels: dict, P: pd.DataFrame) -> dict:
    rf = P["cash_tbill"]
    a, e = (LONG if cf["uni"] == "long" else SPREAD)
    if cf.get("bench"):
        Rb = np.expm1(P[["bh_gspc", "bh_ief", "spec_a"]]).loc[:e]
        bt = B.backtest(Rb, rf.loc[:e], None, {"bh_gspc": 2.0, "bh_ief": 2.0, "spec_a": 5.5}, fixed={"bh_gspc": 0.6, "bh_ief": 0.4},
                        overlay={"spec_a": True}, start=a)
        g = pd.Series(bt["g"].to_numpy(), index=bt["r"].index)
        extra = {"turnover": bt["turnover"], "cost": bt["cost"], "years": len(g) / 365, "gross_mean": None, "dr_mean": None,
                 "w_last": bt["weights"].get(max(bt["weights"]), {}), "w_mean": None, "risk_share_mean": None}
        return {"g": g, **extra}
    R = panels[cf["panel"]][cf["sleeves"]].loc[:e]
    bt = C.backtest(R, rf, cf["method"], COST, start=a, end=e, cap=cf.get("cap", C.CAP), vt=cf.get("vt"),
                    cost_mult=cf.get("cost_mult", 1.0))
    g = pd.Series(bt["g"].to_numpy(), index=bt["r"].index)
    dg = bt["diag"]
    drs = [v.get("div_ratio") for v in dg.values() if v.get("div_ratio")]
    rs = pd.DataFrame([v.get("risk_share", {}) for v in dg.values()]).fillna(0.0)
    last = dg[max(dg)]
    return {"g": g, "turnover": bt["turnover"], "cost": bt["cost"], "years": bt["years"], "gross_mean": float(bt["W"].sum(axis=1).mean()),
            "dr_mean": float(np.mean(drs)) if drs else None, "w_last": last.get("w", {}), "w_last_date": max(dg),
            "w_mean": {c: float(v) for c, v in bt["W"].mean().items()}, "risk_share_mean": {c: float(v) for c, v in rs.mean().items()},
            "contrib": bt["contrib"], "W": bt["W"], "pred_vol_last": last.get("pred_vol")}


def summarize(res: dict, rf: pd.Series) -> dict:
    g = res["g"]
    m = {s: B.metrics(g[k], rf) for s, k in seg_masks(g.index).items() if k.sum() >= 2}
    yrs = res["years"]
    return {"metrics": m, "turnover_py": res["turnover"] / yrs if yrs else None, "cost_bp_py": res["cost"] * 1e4 / yrs if yrs else None,
            "gross_mean": res.get("gross_mean"), "dr_mean": res.get("dr_mean"), "w_last": res.get("w_last"),
            "w_last_date": res.get("w_last_date"), "w_mean": res.get("w_mean"), "risk_share_mean": res.get("risk_share_mean")}


def base_configs() -> list[dict]:
    out = []
    for m in METHODS:
        out.append({"id": f"long:{m}", "uni": "long", "case": "R", "method": m, "panel": "R", "sleeves": S_LONG, "tag": "main"})
    for case in CASES:
        for m in METHODS:
            out.append({"id": f"spread:{m}:{case}", "uni": "spread", "case": case, "method": m, "panel": case, "sleeves": S_SPREAD, "tag": "main"})
    out += [{"id": "long:BENCH", "uni": "long", "case": "R", "bench": True, "tag": "ref"},
            {"id": "spread:BENCH", "uni": "spread", "case": "R", "bench": True, "tag": "ref"}]
    for uni in ("long", "spread"):
        for s in ("SPECA", "CORE"):
            out.append({"id": f"{uni}:ALONE_{s}", "uni": uni, "case": "R", "method": "EW", "panel": "R", "sleeves": [s], "cap": 1.0, "tag": "ref"})
    return out


def best_method(results: dict, uni: str, methods=METHODS) -> str:
    ids = {m: (f"long:{m}" if uni == "long" else f"spread:{m}:R") for m in methods}
    sh = {m: results[i]["metrics"]["is"]["sharpe"] for m, i in ids.items()}
    return max(sh, key=lambda k: sh[k] if sh[k] is not None else -1e9)


def m7_configs(best: dict, single: dict) -> list[dict]:
    out = []
    bl, bs = best["long"], best["spread"]
    out.append({"id": "long:M7", "uni": "long", "case": "R", "method": bl, "vt": VT, "panel": "R", "sleeves": S_LONG, "tag": "main"})
    for case in CASES:
        out.append({"id": f"spread:M7:{case}", "uni": "spread", "case": case, "method": bs, "vt": VT, "panel": case, "sleeves": S_SPREAD, "tag": "main"})
    # comparators and sensitivities
    out.append({"id": "long:SINGLE_VT", "uni": "long", "case": "R", "method": "EW", "vt": VT, "cap": 1.0, "panel": "R", "sleeves": [single["long"]], "tag": "ref"})
    out.append({"id": "spread:SINGLE_VT", "uni": "spread", "case": "R", "method": "EW", "vt": VT, "cap": 1.0, "panel": "R", "sleeves": [single["spread"]], "tag": "ref"})
    # post-hoc descriptive config (added after the first run, counted in N): U_long without the commodity spread sleeves
    out.append({"id": "long:M7_NONSPREAD", "uni": "long", "case": "R", "method": bl, "vt": VT, "panel": "R", "sleeves": NONSPREAD, "tag": "posthoc"})
    out.append({"id": "spread:M7_NONSPREAD", "uni": "spread", "case": "R", "method": bs, "vt": VT, "panel": "R", "sleeves": NONSPREAD, "tag": "ref"})
    out.append({"id": "spread:M7:R_chosen", "uni": "spread", "case": "R", "method": bs, "vt": VT, "panel": "R_chosen", "sleeves": S_SPREAD, "tag": "sens"})
    out.append({"id": "long:M7_NOCORE", "uni": "long", "case": "R", "method": bl, "vt": VT, "panel": "R", "sleeves": [s for s in S_LONG if s != "CORE"], "tag": "sens"})
    out.append({"id": "spread:M7_NOCORE:R", "uni": "spread", "case": "R", "method": bs, "vt": VT, "panel": "R", "sleeves": [s for s in S_SPREAD if s != "CORE"], "tag": "sens"})
    out.append({"id": "long:M7_COSTx2", "uni": "long", "case": "R", "method": bl, "vt": VT, "panel": "R", "sleeves": S_LONG, "cost_mult": 2.0, "tag": "stress"})
    out.append({"id": "spread:M7_COSTx2:R", "uni": "spread", "case": "R", "method": bs, "vt": VT, "panel": "R", "sleeves": S_SPREAD, "cost_mult": 2.0, "tag": "stress"})
    out.append({"id": "long:BASE_BEST", "uni": "long", "case": "R", "method": bl, "panel": "R", "sleeves": S_LONG, "tag": "alias"})
    for uni, sl, bm in (("long", S_LONG, bl), ("spread", S_SPREAD, bs)):
        sfx = "" if uni == "long" else ":R"
        for s in sl:
            out.append({"id": f"{uni}:M7_LOO_{s}{sfx}", "uni": uni, "case": "R", "method": bm, "vt": VT, "panel": "R",
                        "sleeves": [x for x in sl if x != s], "tag": "loo"})
        out.append({"id": f"{uni}:M7_LOO_TREND{sfx}", "uni": uni, "case": "R", "method": bm, "vt": VT, "panel": "R",
                    "sleeves": [x for x in sl if x not in ("SPECA", "SPECB")], "tag": "loo"})
    # the stale-price question for the whole stack: the spread-era M7 without the Bybit sleeves
    out.append({"id": "spread:M7_NOBYBIT:R", "uni": "spread", "case": "R", "method": bs, "vt": VT, "panel": "R",
                "sleeves": [s for s in S_SPREAD if s not in BYBIT], "tag": "sens"})
    return out


# ============================================================================================ 3. tests, deflation
def ptest(raw: dict, results: dict, a: str, b: str, rf: pd.Series, segs=("full", "is", "ho")) -> dict:
    D = pd.concat([raw[a]["g"], raw[b]["g"]], axis=1, keys=["a", "b"]).dropna()
    rfx = np.log1p(np.expm1(rf.reindex(D.index).ffill().fillna(0.0)))
    out = {}
    for s, m in seg_masks(D.index).items():
        if s not in segs or m.sum() < 20:
            continue
        t = B.paired_sharpe_test(D.a[m].to_numpy(), D.b[m].to_numpy(), rfx[m].to_numpy(), seed=SEED)
        ma, mb = results[a]["metrics"].get(s, {}), results[b]["metrics"].get(s, {})
        t.update({"sharpe_a": ma.get("sharpe"), "sharpe_b": mb.get("sharpe"), "cagr_a": ma.get("cagr"), "cagr_b": mb.get("cagr"),
                  "maxdd_a": ma.get("maxdd"), "maxdd_b": mb.get("maxdd")})
        out[s] = t
    return out


def v_is_ho(t: dict, extra_ok: bool = True) -> tuple[str, str]:
    is_, ho = t.get("is"), t.get("ho")
    if is_["diff"] <= 0:
        return "contradicts", "llm_in_sample point difference <= 0"
    if is_["p"] < 0.05 and extra_ok and ho is not None and ho["diff"] > 0 and ho["p"] < 0.05:
        return "supports", ""
    return "inconclusive", (f"IS diff {is_['diff']:+.2f} (p {is_['p']:.3f}); HO diff {ho['diff']:+.2f} (p {ho['p']:.3f})"
                            + ("" if extra_ok else "; extra condition failed"))


def deflation(results: dict, raw: dict, rf: pd.Series, n_total: int) -> dict:
    from ai_trader.research.econ_gate import deflated_sharpe, pbo_cscv

    out = {"N": n_total, "per_config": {}, "pbo": {}}
    for uni in ("long", "spread"):
        ids = [k for k in raw if k.startswith(uni + ":") and results[k]["cf"].get("tag") != "alias"]
        X = {k: raw[k]["g"] - np.log1p(np.expm1(rf.reindex(raw[k]["g"].index).ffill().fillna(0.0))) for k in ids}
        for seg in ("full", "is"):
            sr = []
            for x in X.values():
                xs = x[seg_masks(x.index)[seg]]
                if len(xs) > 20 and xs.std() > 0:
                    sr.append(xs.mean() / xs.std(ddof=1))
            var = float(np.var(sr, ddof=1))
            out[f"var_sr_{uni}_{seg}"] = var
            for k, x in X.items():
                xs = x[seg_masks(x.index)[seg]]
                d = deflated_sharpe(xs.to_numpy(), n_total, var)
                out["per_config"].setdefault(k, {})[seg] = {"dsr": d.get("dsr"), "psr0": d.get("psr0"), "sr0_ann": d.get("sr0_ann"), "T": d.get("T")}
        cases = ["R"] if uni == "long" else CASES
        for case in cases:
            cols = [f"{uni}:{m}" if uni == "long" else f"{uni}:{m}:{case}" for m in METHODS] + [f"{uni}:M7" if uni == "long" else f"{uni}:M7:{case}"]
            M = pd.DataFrame({k: X[k] for k in cols}).dropna().to_numpy()
            out["pbo"][f"{uni}_{case}"] = pbo_cscv(M, 16)
    return out


# ============================================================================================ 4. stress
def stress(cid: str, raw: dict, results: dict, panels: dict, rf: pd.Series) -> dict:
    r = raw[cid]
    g = r["g"]
    contrib = r["contrib"]
    out: dict = {"id": cid}
    lg = g.cumsum()
    win = {}
    for L in (1, 5, 20, 60):
        s = g.rolling(L).sum().dropna()
        e = s.idxmin()
        st = g.index[g.index.get_loc(e) - L + 1]
        cw = contrib.loc[st:e].sum()
        win[str(L)] = {"ret": float(math.expm1(s.min())), "start": str(st.date()), "end": str(e.date()),
                       "by_sleeve_pct": {k: round(float(v) * 100, 3) for k, v in cw.items() if abs(v) > 1e-6}}
    out["worst_windows"] = win
    # max drawdown episode and its attribution
    peak = lg.cummax()
    dd = 1 - np.exp(lg - peak)
    trough = dd.idxmax()
    pk = lg.loc[:trough].idxmax()
    out["maxdd_episode"] = {"peak": str(pk.date()), "trough": str(trough.date()), "dd": float(dd.max()),
                            "by_sleeve_pct": {k: round(float(v) * 100, 3) for k, v in contrib.loc[pk:trough].iloc[1:].sum().items() if abs(v) > 1e-6}}
    # co-loss days: >= 75 % of the active sleeves (non-zero return that day, >= 3) lose together
    sl = [c for c in r["W"].columns]
    Rv = panels[results[cid]["cf"]["panel"]][sl].reindex(g.index)
    active = (Rv.fillna(0.0) != 0) & (r["W"] > 0)
    neg = (Rv < 0) & active
    na = active.sum(axis=1)
    share = neg.sum(axis=1) / na.replace(0, np.nan)
    co = (na >= 3) & (share >= 0.75)
    # independence baseline: circularly shift each sleeve's (return, held) columns by its own random offset, 200 draws
    rng = np.random.default_rng(SEED)
    A, Ng = active.to_numpy(), neg.to_numpy()
    base = []
    for _ in range(200):
        a2, n2 = np.empty_like(A), np.empty_like(Ng)
        for j in range(A.shape[1]):
            k = int(rng.integers(0, len(A)))
            a2[:, j], n2[:, j] = np.roll(A[:, j], k), np.roll(Ng[:, j], k)
        na2 = a2.sum(1)
        with np.errstate(invalid="ignore", divide="ignore"):
            base.append(int(((na2 >= 3) & (n2.sum(1) / np.where(na2 > 0, na2, np.nan) >= 0.75)).sum()))
    out["co_loss"] = {"days": int(co.sum()), "of": int((na >= 3).sum()), "indep_mean": float(np.mean(base)),
                      "indep_p95": float(np.percentile(base, 95)), "p_excess": float((1 + sum(b >= co.sum() for b in base)) / 201), "port_mean_bp": float(g[co].mean() * 1e4) if co.any() else None,
                      "port_mean_other_bp": float(g[~co].mean() * 1e4), "worst_day": str(g[co].idxmin().date()) if co.any() else None,
                      "worst_ret": float(math.expm1(g[co].min())) if co.any() else None,
                      "share_of_losses": float(g[co & (g < 0)].sum() / g[g < 0].sum()) if (g < 0).any() else None}
    # correlation spike: the 90-day window with the highest average pairwise correlation among held sleeves
    G = np.log1p(Rv)
    rs = rolling_summary(G)
    out["corr_spike"] = rs.get("avg", {})
    if "avg" in rs:
        d1 = pd.Timestamp(rs["avg"]["max_date"])
        w90 = g.loc[d1 - pd.Timedelta(days=89): d1]
        out["corr_spike"]["port_ret_window"] = float(math.expm1(w90.sum()))
        out["corr_spike"]["port_sharpe_window"] = float(w90.mean() / w90.std() * math.sqrt(365)) if w90.std() > 0 else None
    out["corr_spike"].pop("weekly", None)
    # contribution shares (simple-return approximation over the full window)
    out["contrib_pp"] = {k: float(v * 100) for k, v in contrib.sum().items()}  # sum of daily w_i r_i, pp of equity
    out["contrib_pp_seg"] = {sg: {k: float(v * 100) for k, v in contrib[m].sum().items()} for sg, m in seg_masks(contrib.index).items() if sg != "full"}
    out["risk_share_mean"] = r.get("risk_share_mean")
    return out


def live_sizing(results: dict) -> dict:
    """Research-only translation of the last target weights into the live limits ($2 worst case per trade, $10/day,
    3 open, $400 gross). Venue facts are from the program docs (SPREADS_PROGRAM §3, PORT inventory)."""
    gap = 0.12  # one-leg gap used by PAIRSTRESS for the $2 worst case
    leg_max = 2.0 / gap  # ~$16.7 per leg
    venue = {
        "CORE": "no Bybit treasury instrument; equity-index perps exist but a 60/40 core is a benchmark here, not a desk sleeve",
        "SPECA": "paper since 11-27 via the risk engine (1 R = $1.30, one position at a time); the only sleeve with a forward track",
        "SPECB": "paper benchmark (same desk path as spec A); a trend substitute, not an independent bet",
        "CRACK321": "CME CL/RB/HO futures: no venue under the live delegate; one contract set is ~$100k+ notional",
        "CRUSH": "CBOT ZS/ZM/ZL futures: no venue under the live delegate",
        "GLD_XAU": "GLD is an IBKR cash ETF: no venue under the live delegate (Bybit only)",
        "PAXG_USDC": "retired (quote-marked trades lose); Bybit, 2 of 3 open slots per pair",
        "IBIT_BTC": "Bybit pair, 2 of 3 open slots; stale-bar re-mark pending",
        "EWY_KODEX200": "Bybit pair, 2 of 3 open slots; KODEX quotes 28-34 bp, $36-54 at L1",
    }
    out = {"leg_max_usd": leg_max, "pair_gross_max_usd": 2 * leg_max, "venue": venue, "books": {}}
    for cid in ("long:M7", "spread:M7:R"):
        w = results[cid]["w_last"]
        tot = sum(w.values())
        rows = {}
        for s, v in w.items():
            usd = 400.0 * v / tot if tot > 0 else 0.0
            pair = s in BYBIT
            rows[s] = {"w": v, "usd_at_400_gross": usd, "binding": (f"$2 worst case caps a pair at ${2 * leg_max:.0f} gross" if pair and usd > 2 * leg_max else "")}
        out["books"][cid] = {"date": results[cid].get("w_last_date"), "gross": tot, "rows": rows}
    return out


# ============================================================================================ run
def run(record: bool = False) -> dict:
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    panels, P, meta = build_panels()
    rf = P["cash_tbill"]
    for k, v in panels.items():
        v.loc[:SPREAD[1]].to_parquet(OUT / f"panel_{k}.parquet")
    tdays = pd.DatetimeIndex(pd.read_parquet(BLEND / "raw" / "yf_IX_GSPC.parquet").index)
    res: dict = {"as_of": "2026-12-10", "program": "SPREADSC", "cut": str(CUT.date()), "windows": {"long": LONG, "spread": SPREAD},
                 "meta": meta}
    res["sleeves"] = sleeve_metrics(panels, rf)
    print("sleeves", round(time.time() - t0), flush=True)
    res["corr"] = correlations(panels, P, tdays)
    print("corr", round(time.time() - t0), flush=True)
    raw, results = {}, {}

    def go(cf):
        r = run_cfg(cf, panels, P)
        raw[cf["id"]] = r
        results[cf["id"]] = {"cf": {k: v for k, v in cf.items()}, **summarize(r, rf)}
        m = results[cf["id"]]["metrics"]
        print(cf["id"], round(m["full"]["sharpe"] or 0, 2), round(m["is"]["sharpe"] or 0, 2) if "is" in m else "-",
              round(m["ho"]["sharpe"] or 0, 2), round(time.time() - t0), flush=True)

    for cf in base_configs():
        go(cf)
    best = {"long": best_method(results, "long"), "spread": best_method(results, "spread")}
    best_risk = {"long": best_method(results, "long", METHODS[1:]), "spread": best_method(results, "spread", METHODS[1:])}

    def best_single(uni: str) -> str:
        sl = S_LONG if uni == "long" else [s for s in S_SPREAD if s not in SHORT]
        a = LONG[0] if uni == "long" else SPREAD[0]
        sh = {}
        for s in sl:
            g = np.log1p(panels["R"][s]).loc[a:CUT - pd.Timedelta(days=1)].dropna()
            if len(g) > 60:
                sh[s] = B.metrics(g, rf)["sharpe"]
        return max(sh, key=lambda k: sh[k])

    single = {"long": best_single("long"), "spread": best_single("spread")}
    res["selection"] = {"m7_base": best, "best_risk_based": best_risk, "best_single": single}
    print("selection", res["selection"], flush=True)
    for cf in m7_configs(best, single):
        go(cf)
    n_c = len([k for k in results if results[k]["cf"].get("tag") != "alias"])
    n_total = N_PRIOR + n_c
    res["trials"] = {"prior": N_PRIOR, "phase_c": n_c, "N": n_total,
                     "note": "every distinct backtest configuration of this phase (U_long has no Bybit sleeve, so its cases coincide and run once); "
                             "the alias long:BASE_BEST duplicates an M1-M6 run and is not counted"}

    # ---------------------------------------------------------------- hypotheses
    tests = {
        "H-SPC-2": ptest(raw, results, "long:M7", "long:BENCH", rf),
        "H-SPC-3": ptest(raw, results, "long:M7", "long:SINGLE_VT", rf),
        "H-SPC-4": {"R": ptest(raw, results, "spread:M7:R", "spread:M7_NONSPREAD", rf), "S": ptest(raw, results, "spread:M7:S", "spread:M7_NONSPREAD", rf)},
        "H-SPC-5": ptest(raw, results, "spread:M7:UB", "spread:M7:R", rf),
        "H-SPC-6": ptest(raw, results, f"long:{best_risk['long']}", "long:EW", rf),
        "H-SPC-7": ptest(raw, results, "long:M7", "long:M7_LOO_SPECA", rf),
    }
    desc = {f"{a} vs {b}": ptest(raw, results, a, b, rf) for a, b in (
        ("spread:M7:R", "spread:BENCH"), ("spread:M7:S", "spread:BENCH"), ("spread:M7:UB", "spread:BENCH"),
        ("long:M7", "long:ALONE_SPECA"), ("spread:M7:R", "spread:ALONE_SPECA"), ("long:M7", "long:M7_NOCORE"),
        ("spread:M7:R", "spread:M7_NOBYBIT:R"), ("spread:M7:R", "spread:SINGLE_VT"), ("long:M7", "long:BASE_BEST"),
        ("spread:M7:R", "spread:M7_LOO_SPECA:R"), ("long:M7", "long:M7_LOO_TREND"), ("long:M7_NONSPREAD", "long:BENCH"),
        ("long:M7", "long:M7_NONSPREAD"))}
    dfl = deflation(results | {}, raw, rf, n_total)
    for k, v in dfl["per_config"].items():
        results[k]["dsr"] = v
    verd = {}
    # H-SPC-1
    lg = res["corr"]["long"]
    e_is, e_ho = lg["is"]["enb"]["pr"], lg["ho"]["enb"]["pr"]
    t_b, t_s = lg["is"]["tail_btc"].get("pr"), lg["is"]["tail_spx"].get("pr")
    if e_is < 2.5:
        verd["H-SPC-1"] = ("contradicts", "IS ENB < 2.5")
    elif e_is >= 3.0 and e_ho >= 3.0 and t_b >= 2.5 and t_s >= 2.5:
        verd["H-SPC-1"] = ("supports", "")
    else:
        verd["H-SPC-1"] = ("inconclusive", f"ENB IS {e_is:.2f}, HO {e_ho:.2f}, tails BTC {t_b:.2f} / S&P {t_s:.2f}")
    t2 = tests["H-SPC-2"]
    verd["H-SPC-2"] = v_is_ho(t2, extra_ok=t2["is"]["cagr_a"] >= t2["is"]["cagr_b"])
    verd["H-SPC-3"] = v_is_ho(tests["H-SPC-3"])
    t4 = tests["H-SPC-4"]
    if t4["R"]["full"]["diff"] <= 0:
        verd["H-SPC-4"] = ("contradicts", "case R difference <= 0")
    elif t4["R"]["full"]["p"] < 0.05 and t4["S"]["full"]["diff"] > 0:
        verd["H-SPC-4"] = ("supports", "")
    else:
        verd["H-SPC-4"] = ("inconclusive", f"R diff {t4['R']['full']['diff']:+.2f} (p {t4['R']['full']['p']:.3f}); S diff {t4['S']['full']['diff']:+.2f}")
    t5 = tests["H-SPC-5"]["full"]
    verd["H-SPC-5"] = (("supports", "") if t5["diff"] > 1.0 and t5["p"] < 0.05 else ("contradicts", "difference <= 0.25") if t5["diff"] <= 0.25
                       else ("inconclusive", f"diff {t5['diff']:+.2f} p {t5['p']:.3f}"))
    verd["H-SPC-6"] = v_is_ho(tests["H-SPC-6"])
    verd["H-SPC-7"] = v_is_ho(tests["H-SPC-7"])
    d8 = dfl["per_config"]["long:M7"]["is"]["dsr"]
    p8 = dfl["pbo"]["long_R"]["pbo"]
    verd["H-SPC-8"] = (("supports", "") if d8 > 0.95 and p8 < 0.5 else ("contradicts", f"DSR {d8:.3f} < 0.5") if d8 < 0.5
                       else ("inconclusive", f"DSR {d8:.3f}, PBO {p8:.2f}"))
    res["tests"], res["desc_tests"], res["deflation"], res["verdicts"] = tests, desc, dfl, {k: list(v) for k, v in verd.items()}
    print(json.dumps(res["verdicts"], indent=0), flush=True)

    # ---------------------------------------------------------------- stress, cards, sizing
    res["stress"] = {cid: stress(cid, raw, results, panels, rf) for cid in ("long:M7", "spread:M7:R")}
    res["cards"] = gate_cards(raw, rf, n_total, dfl)
    res["live"] = live_sizing(results)
    res["configs"] = results
    res["secs"] = round(time.time() - t0, 1)
    port = pd.DataFrame({k: v["g"] for k, v in raw.items()})
    port.to_parquet(OUT / "portfolios.parquet")
    (OUT / "results.json").write_text(json.dumps(_clean(res), indent=1, default=str), encoding="utf-8")
    from ai_trader.research.spreadsc import tables as T

    (OUT / "tables.md").write_text(T.tables(_clean(res)), encoding="utf-8")
    if record:
        do_record(res)
    print("done", res["secs"], flush=True)
    return res


def gate_cards(raw: dict, rf: pd.Series, n_total: int, dfl: dict) -> dict:
    from ai_trader.research.econ_gate import GateSpec, strategy_gate, summary_line, write_card

    out = {}
    (OUT / "cards").mkdir(exist_ok=True)
    for cid, uni, case in (("long:M7", "long", "R"), ("spread:M7:R", "spread", "R")):
        cols = [f"{uni}:{m}" if uni == "long" else f"{uni}:{m}:{case}" for m in METHODS] + [cid]
        ex = {k: raw[k]["g"] - np.log1p(np.expm1(rf.reindex(raw[k]["g"].index).ffill().fillna(0.0))) for k in cols}
        V = pd.DataFrame(ex).dropna()
        x = V[cid]
        spec = GateSpec(name=f"SPREADSC {cid}", mechanism=MECH, expected_sign=1, family="spreadsc", hypothesis="H-SPC-8",
                        n_trials=n_total, n_boot=499, seed=SEED)
        card = strategy_gate(x.to_numpy(), spec, dates=[d.date() for d in x.index], variants=V.to_numpy(),
                             var_sr=dfl[f"var_sr_{uni}_full"])
        write_card(card, OUT / "cards" / f"{cid.replace(':', '_')}.json")
        out[cid] = {"verdict": card.get("verdict"), "checks": card.get("checks"), "summary": summary_line(card)}
    return out


def do_record(res: dict) -> None:
    from ai_trader.research.hypotheses import record

    T, V, D = res["tests"], res["verdicts"], res["deflation"]
    seg = {"H-SPC-4": "pooled", "H-SPC-5": "pooled", "H-SPC-8": "llm_in_sample"}
    data = "data/research/spreadsc/results.json"
    lg = res["corr"]["long"]
    mets = {
        "H-SPC-1": {s: {"enb_pr": lg[s]["enb"].get("pr"), "enb_entropy": lg[s]["enb"].get("entropy"), "n": lg[s]["enb"].get("n"),
                        "tail_btc_pr": lg[s]["tail_btc"].get("pr"), "tail_spx_pr": lg[s]["tail_spx"].get("pr"),
                        "mean_abs_corr": lg[s]["enb"].get("mean_abs_corr")} for s in ("full", "is", "ho")},
        "H-SPC-2": T["H-SPC-2"], "H-SPC-3": T["H-SPC-3"], "H-SPC-4": T["H-SPC-4"], "H-SPC-5": T["H-SPC-5"],
        "H-SPC-6": T["H-SPC-6"], "H-SPC-7": T["H-SPC-7"],
        "H-SPC-8": {"dsr_is": D["per_config"]["long:M7"]["is"], "dsr_full": D["per_config"]["long:M7"]["full"], "pbo": D["pbo"]["long_R"],
                    "N": D["N"], "var_sr_is": D["var_sr_long_is"]},
    }
    for hid, (v, note) in V.items():
        m = _clean({**mets[hid], "selection": res["selection"], "N": res["trials"]["N"]})
        hseg = seg.get(hid)
        if hseg:
            record(hid, hseg, v, m, note=note, data=data)
            continue
        # IS-first hypotheses: one row per segment; the verdict is the registered joint rule (recorded on both rows)
        record(hid, "llm_in_sample", v, m, note=note, data=data)
        record(hid, "clean_holdout", v, m, note=note + (" (holdout read once)" if note else "holdout read once"), data=data)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--record", action="store_true")
    a = ap.parse_args()
    run(record=a.record)
