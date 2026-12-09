"""BLEND study: metrics, correlations and walk-forward blends of the tested spread strategies, spec A and B&H assets
(H-BLEND-1..7, registered in research/hypotheses.yaml before any blend was computed).

    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.blend.study [--record] [--artifact DIR]
        -> data/research/blend/{results.json, tables.md}; with --artifact also DIR/data.json (compact, for the page)

Reads data/research/blend/panel.parquet (built by blend.panel). Research only: no orders, no live code, no keys.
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

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "data" / "research" / "blend"
CUT = pd.Timestamp("2026-07-01")
SPREAD_START, SPREAD_END = "2026-01-21", "2026-12-07"
LONG_START, LONG_END = "2021-06-01", "2026-12-06"
SEED = 20261209

# key: (label PT, group, traded asset)
SERIES = {
    "s_paxg_usdc_ecm": ("PAXG USDT/USDC · ECM", "spread", "bh_paxg"),
    "s_paxg_usdc_ecm_po": ("PAXG ECM · só impresso", "haircut", "bh_paxg"),
    "s_ibit_btc_ecm": ("IBIT/BTC · ECM", "spread", "bh_ibit"),
    "s_ibit_btc_ecm_po": ("IBIT ECM · só impresso", "haircut", "bh_ibit"),
    "s_btc_cal_s": ("Calendário BTC · S", "spread", "bh_btc"),
    "s_conl_coin_s": ("CONL/COIN · S", "spread", "bh_coin"),
    "s_nvdl_nvda_s": ("NVDL/NVDA · S", "spread", "bh_nvda"),
    "s_soxl_soxx_s": ("SOXL/SOXX · S", "spread", "bh_soxx"),
    "s_book": ("Livro PAXG+IBIT", "book", "bh_paxg"),
    "s_book_po": ("Livro · só impresso", "haircut", "bh_paxg"),
    "spec_a": ("Spec A · tendência", "trend", "bh_btc"),
    "bh_btc": ("BTC", "bh", None), "bh_eth": ("ETH", "bh", None), "bh_gspc": ("S&P 500", "bh", None),
    "bh_ndx": ("Nasdaq-100", "bh", None), "bh_ief": ("IEF (7-10a)", "bh", None), "bh_tlt": ("TLT (20a+)", "bh", None),
    "bh_gold": ("Ouro (GC=F)", "bh", None), "bh_paxg": ("PAXG", "bh", None), "bh_ibit": ("IBIT", "bh", None),
    "bh_coin": ("COIN", "bh", None), "bh_nvda": ("NVDA", "bh", None), "bh_soxx": ("SOXX", "bh", None),
    "cash_tbill": ("T-bill (^IRX)", "cash", None),
}
STRATS = [k for k, v in SERIES.items() if v[1] != "bh" and v[1] != "cash"]
TRADFI = {"bh_gspc", "bh_ndx", "bh_ief", "bh_tlt", "bh_gold", "bh_coin", "bh_nvda", "bh_soxx", "bh_ibit"}
CORE = ["bh_btc", "bh_eth", "bh_gspc", "bh_ndx", "bh_ief", "bh_tlt", "bh_gold"]
PAIR_UB = ["s_paxg_usdc_ecm", "s_ibit_btc_ecm", "s_btc_cal_s", "s_conl_coin_s", "s_nvdl_nvda_s", "s_soxl_soxx_s"]
PO = {"s_paxg_usdc_ecm": "s_paxg_usdc_ecm_po", "s_ibit_btc_ecm": "s_ibit_btc_ecm_po", "s_book": "s_book_po"}
COST = {c: (2.0 if c in TRADFI else 5.5) for c in SERIES}


def seg_slices(idx: pd.DatetimeIndex) -> dict:
    return {"full": np.ones(len(idx), bool), "is": np.asarray(idx < CUT), "ho": np.asarray(idx >= CUT)}


def _r(x, k=4):
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return None
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, (int, np.integer)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        return round(float(x), k)
    return x


def _clean(o, k=6):
    if isinstance(o, dict):
        return {str(a): _clean(b, k) for a, b in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v, k) for v in o]
    return _r(o, k)


# ============================================================================================ 1. metrics
def series_metrics(P: pd.DataFrame, rf: pd.Series) -> dict:
    out = {}
    for c in SERIES:
        g = P[c].dropna()
        out[c] = {}
        for s, m in seg_slices(g.index).items():
            out[c][s] = B.metrics(g[m], rf) if m.sum() >= 2 else {"n": int(m.sum())}
    return out


# ============================================================================================ 2. correlations
def correlations(P: pd.DataFrame, tdays: pd.DatetimeIndex) -> dict:
    T = B.to_trading_clock(P, tdays)  # every column on the TradFi session clock
    res: dict = {"rolling": {}, "tail": {}, "clock_note": "vs TradFi assets: 24/7 returns summed onto the next NYSE session; vs BTC: UTC calendar days"}
    for s in STRATS:
        traded = SERIES[s][2]
        res["rolling"][s] = {}
        for tgt in dict.fromkeys([traded, "bh_gspc", "bh_btc"]):
            D = (T if tgt in TRADFI else P)[[s, tgt]].dropna()
            if s == "spec_a":
                D = D[D.index >= pd.Timestamp("2025-12-01")]  # show the spread era for spec A (it runs since 2021)
            for w in (30, 90):
                rc = D[s].rolling(w, min_periods=int(w * 2 / 3)).corr(D[tgt]).dropna()
                res["rolling"][s][f"{tgt}|{w}"] = rc
            full = P[[s, tgt]].dropna() if tgt not in TRADFI else T[[s, tgt]].dropna()
            res["rolling"][s][f"{tgt}|full"] = B.corr_ci(full[s].to_numpy(), full[tgt].to_numpy()) if len(full) > 20 else None
        # tails: worst-decile market days over the sleeve's overlap
        res["tail"][s] = {}
        for mk, frame in (("bh_btc", P), ("bh_gspc", T)):
            D = frame[[s, mk]].dropna()
            q = D[mk].quantile(0.10)
            tail = D[D[mk] <= q]
            res["tail"][s][mk] = {"n_days": int(len(D)), "n_tail": int(len(tail)), "q10": float(q),
                                  "mean_tail_bp": float(tail[s].mean() * 1e4), "nw": B.nw_mean_t(tail[s].to_numpy()),
                                  "corr_tail": float(tail[[s, mk]].corr().iloc[0, 1]) if len(tail) > 5 and tail[s].std() > 0 else None,
                                  "corr_all": float(D[[s, mk]].corr().iloc[0, 1]) if D[s].std() > 0 else None,
                                  "mean_other_bp": float(D[D[mk] > q][s].mean() * 1e4)}
    # matrices: full overlap (every column live) and pairwise-complete, on the trading clock
    cols = [c for c in SERIES if c != "cash_tbill"]
    Tm = T[cols]
    ov = Tm.dropna()
    res["matrix_overlap"] = {"cols": cols, "start": str(ov.index.min().date()), "end": str(ov.index.max().date()), "n": int(len(ov)),
                             "corr": ov.corr().round(3).to_numpy().tolist()}
    pw = Tm.corr(min_periods=20)
    npw = Tm.notna().astype(int).T @ Tm.notna().astype(int)
    res["matrix_pairwise"] = {"cols": cols, "corr": pw.round(3).to_numpy().tolist(), "n": npw.to_numpy().tolist()}
    # strategies + crypto on the calendar clock over the spread era (all live sleeves), pairwise
    cc = STRATS + ["bh_btc", "bh_eth", "bh_paxg"]
    Pc = P.loc[SPREAD_START:SPREAD_END, cc]
    res["matrix_calendar"] = {"cols": cc, "corr": Pc.corr(min_periods=20).round(3).to_numpy().tolist(),
                              "n": (Pc.notna().astype(int).T @ Pc.notna().astype(int)).to_numpy().tolist()}
    return res


# ============================================================================================ 3. blends
def configs() -> list[dict]:
    out = []
    for uni in ("spread", "long"):
        bench = [("B_6040", dict(scheme=None, fixed={"bh_gspc": 0.6, "bh_ief": 0.4}), ["bh_gspc", "bh_ief"]),
                 ("B_BTC", dict(scheme=None, fixed={"bh_btc": 1.0}), ["bh_btc"]),
                 ("B_EW", dict(scheme="EW"), CORE),
                 ("BH_ERC", dict(scheme="ERC"), CORE), ("BH_MV", dict(scheme="MV"), CORE), ("BH_VT", dict(scheme="ERC", vt=0.10), CORE)]
        for name, kw, cols in bench:
            out.append({"id": f"{uni}:{name}", "uni": uni, "name": name, "variant": "-", "kw": kw, "cols": cols, "overlay": {}})
        if uni == "spread":
            # decomposition added after the first run (post-hoc, descriptive, not used by any verdict; counted in N)
            out.append({"id": "spread:C_6040_SPECA", "uni": uni, "name": "C_6040_SPECA", "variant": "-",
                        "kw": dict(scheme=None, fixed={"bh_gspc": 0.6, "bh_ief": 0.4}), "cols": ["bh_gspc", "bh_ief"], "overlay": {"spec_a": True}})
            for var in ("UB", "PO"):
                strat = [PO.get(c, c) if var == "PO" else c for c in PAIR_UB] + ["spec_a"]
                book = "s_book_po" if var == "PO" else "s_book"
                for name, kw, cols, ovl in (
                        ("S_EW", dict(scheme="EW"), strat, {}), ("S_IV", dict(scheme="IV"), strat, {}), ("S_ERC", dict(scheme="ERC"), strat, {}),
                        ("C_ERC", dict(scheme="ERC"), CORE + strat, {}), ("C_VT", dict(scheme="ERC", vt=0.10), CORE + strat, {}),
                        ("C_MV", dict(scheme="MV"), CORE + strat, {}),
                        ("C_6040_OVL", dict(scheme=None, fixed={"bh_gspc": 0.6, "bh_ief": 0.4}), ["bh_gspc", "bh_ief"], {"spec_a": True, book: True}),
                        ("C_EW_OVL", dict(scheme="EW"), CORE, {"spec_a": True, book: True})):
                    out.append({"id": f"spread:{name}:{var}", "uni": uni, "name": name, "variant": var, "kw": kw, "cols": cols, "overlay": ovl})
        else:
            for name, kw, cols, ovl in (("L_ERC", dict(scheme="ERC"), CORE + ["spec_a"], {}), ("L_VT", dict(scheme="ERC", vt=0.10), CORE + ["spec_a"], {}),
                                        ("L_MV", dict(scheme="MV"), CORE + ["spec_a"], {}),
                                        ("L_6040_OVL", dict(scheme=None, fixed={"bh_gspc": 0.6, "bh_ief": 0.4}), ["bh_gspc", "bh_ief"], {"spec_a": True}),
                                        ("L_EW_OVL", dict(scheme="EW"), CORE, {"spec_a": True})):
                out.append({"id": f"long:{name}", "uni": uni, "name": name, "variant": "-", "kw": kw, "cols": cols, "overlay": ovl})
    return out


def run_blends(P: pd.DataFrame, rf: pd.Series) -> dict:
    R = np.expm1(P)
    res = {}
    for cf in configs():
        a, e = (SPREAD_START, SPREAD_END) if cf["uni"] == "spread" else (LONG_START, LONG_END)
        cols = cf["cols"] + list(cf["overlay"])
        Rx = R.loc[:e, cols]
        bt = B.backtest(Rx, rf.loc[:e], cf["kw"].get("scheme"), COST, fixed=cf["kw"].get("fixed"), vt=cf["kw"].get("vt"),
                        overlay=cf["overlay"], start=a)
        g = pd.Series(bt["g"].to_numpy(), index=bt["r"].index)
        res[cf["id"]] = {"cf": cf, "g": g, "weights": bt["weights"], "turnover": bt["turnover"], "cost": bt["cost"],
                         "metrics": {s: B.metrics(g[m], rf) for s, m in seg_slices(g.index).items() if m.sum() >= 2}}
        print(cf["id"], round(res[cf["id"]]["metrics"]["full"]["sharpe"] or 0, 2), flush=True)
    return res


# ============================================================================================ 4. tests
def htest(bl: dict, rf: pd.Series, a_id: str, b_id: str) -> dict:
    ga, gb = bl[a_id]["g"], bl[b_id]["g"]
    D = pd.concat([ga, gb], axis=1, keys=["a", "b"]).dropna()
    rfx = rf.reindex(D.index).ffill().fillna(0.0)
    out = {}
    for s, m in seg_slices(D.index).items():
        if m.sum() < 20:
            continue
        t = B.paired_sharpe_test(D.a[m].to_numpy(), D.b[m].to_numpy(), rfx[m].to_numpy(), seed=SEED)
        t["maxdd_a"] = bl[a_id]["metrics"][s]["maxdd"]
        t["maxdd_b"] = bl[b_id]["metrics"][s]["maxdd"]
        t["sharpe_a"] = bl[a_id]["metrics"][s]["sharpe"]
        t["sharpe_b"] = bl[b_id]["metrics"][s]["sharpe"]
        out[s] = t
    return out


def verdict_ho_first(t: dict) -> tuple[str, str]:
    """H-BLEND-1/2: supports iff HO diff > 0 with p < 0.05 and IS diff > 0; contradicts iff HO diff <= 0."""
    ho, is_ = t.get("ho"), t.get("is")
    if ho is None:
        return "inconclusive", "no holdout"
    if ho["diff"] <= 0:
        return "contradicts", "holdout point difference <= 0"
    if ho["p"] < 0.05 and is_ is not None and is_["diff"] > 0:
        return "supports", ""
    return "inconclusive", f"HO diff {ho['diff']:+.2f} p {ho['p']:.3f}; IS diff {is_['diff'] if is_ else float('nan'):+.2f}"


def verdict_is_first(t: dict) -> tuple[str, str]:
    """H-BLEND-4/5: supports iff IS diff > 0 with p < 0.05 and HO diff > 0; contradicts iff IS diff <= 0."""
    is_, ho = t.get("is"), t.get("ho")
    if is_["diff"] <= 0:
        return "contradicts", "in-sample point difference <= 0"
    if is_["p"] < 0.05 and ho is not None and ho["diff"] > 0:
        return "supports", ""
    return "inconclusive", f"IS diff {is_['diff']:+.2f} p {is_['p']:.3f}; HO diff {ho['diff'] if ho else float('nan'):+.2f}"


def deflation(bl: dict, rf: pd.Series) -> dict:
    from ai_trader.research.econ_gate import deflated_sharpe, pbo_cscv

    N = len(bl)
    out = {"N": N, "per_config": {}, "pbo": {}}
    for uni in ("spread", "long"):
        ids = [k for k in bl if bl[k]["cf"]["uni"] == uni]
        X = {k: (bl[k]["g"] - rf.reindex(bl[k]["g"].index).ffill().fillna(0.0)) for k in ids}
        sr = np.array([x.mean() / x.std(ddof=1) for x in X.values() if x.std() > 0])
        var = float(np.var(sr, ddof=1))
        out[f"var_sr_{uni}"] = var
        for k, x in X.items():
            d = deflated_sharpe(x.to_numpy(), N, var)
            out["per_config"][k] = {"dsr": d.get("dsr"), "psr0": d.get("psr0"), "sr0_ann": d.get("sr0_ann"), "T": d.get("T")}
        M = pd.DataFrame(X).dropna().to_numpy()
        out["pbo"][uni] = pbo_cscv(M, 16)
        for var_ in ("UB", "PO"):
            ids2 = [k for k in ids if bl[k]["cf"]["variant"] in (var_, "-")]
            if uni == "spread":
                out["pbo"][f"{uni}_{var_}"] = pbo_cscv(pd.DataFrame({k: X[k] for k in ids2}).dropna().to_numpy(), 16)
    return out


def h7(corr: dict) -> dict:
    out = {}
    for s in ("s_paxg_usdc_ecm", "s_ibit_btc_ecm", "s_book", "s_paxg_usdc_ecm_po", "s_ibit_btc_ecm_po", "s_book_po"):
        row = {}
        for mk in ("bh_gspc", "bh_btc"):
            f = corr["rolling"][s][f"{mk}|full"]
            tl = corr["tail"][s][mk]
            t = tl["nw"]["t"]
            p_neg = None
            if t is not None:
                from scipy.stats import norm

                p_neg = float(norm.cdf(t))
            row[mk] = {"corr": f["corr"], "ci": f["ci"], "n": f["n"], "tail_mean_bp": tl["mean_tail_bp"], "tail_t": t,
                       "tail_p_neg": p_neg, "n_tail": tl["n_tail"]}
        out[s] = row
    bad = any(abs(r[m]["corr"]) >= 0.3 or (r[m]["tail_p_neg"] is not None and r[m]["tail_p_neg"] < 0.05) for r in out.values() for m in r)
    good = all(abs(r[m]["corr"]) < 0.2 and (r[m]["n"] < 120 or max(abs(r[m]["ci"][0]), abs(r[m]["ci"][1])) < 0.3)
               and not (r[m]["tail_p_neg"] is not None and r[m]["tail_p_neg"] < 0.05) for r in out.values() for m in r)
    v = "contradicts" if bad else "supports" if good else "inconclusive"
    return {"rows": out, "verdict": v}


# ============================================================================================ run
def run(record: bool = False, artifact: Path | None = None) -> dict:
    t0 = time.time()
    P = pd.read_parquet(OUT / "panel.parquet")
    rf = P["cash_tbill"]
    tdays = pd.DatetimeIndex(pd.read_parquet(OUT / "raw" / "yf_IX_GSPC.parquet").index)
    res = {"as_of": "2026-12-09", "program": "BLEND", "cut": str(CUT.date()), "windows": {"spread": [SPREAD_START, SPREAD_END], "long": [LONG_START, LONG_END]}}
    res["metrics"] = series_metrics(P, rf)
    corr = correlations(P, tdays)
    bl = run_blends(P, rf)
    tests = {
        "H-BLEND-1": htest(bl, rf, "spread:C_ERC:UB", "spread:BH_ERC"),
        "H-BLEND-2": htest(bl, rf, "spread:C_ERC:PO", "spread:BH_ERC"),
        "H-BLEND-3": {"PO": htest(bl, rf, "spread:C_6040_OVL:PO", "spread:B_6040"), "UB": htest(bl, rf, "spread:C_6040_OVL:UB", "spread:B_6040")},
        "H-BLEND-4": htest(bl, rf, "long:L_6040_OVL", "long:B_6040"),
        "H-BLEND-5": htest(bl, rf, "long:L_ERC", "long:BH_ERC"),
    }
    # extra descriptive pairs (not hypotheses)
    extra = {f"{a} vs {b}": htest(bl, rf, a, b) for a, b in (("spread:C_VT:UB", "spread:BH_VT"), ("spread:C_VT:PO", "spread:BH_VT"),
                                                             ("spread:C_MV:UB", "spread:BH_MV"), ("spread:C_MV:PO", "spread:BH_MV"),
                                                             ("spread:C_EW_OVL:UB", "spread:B_EW"), ("spread:C_EW_OVL:PO", "spread:B_EW"),
                                                             ("long:L_VT", "long:BH_VT"), ("long:L_MV", "long:BH_MV"), ("long:L_EW_OVL", "long:B_EW"))}
    dfl = deflation(bl, rf)
    v = {}
    v["H-BLEND-1"] = verdict_ho_first(tests["H-BLEND-1"])
    v["H-BLEND-2"] = verdict_ho_first(tests["H-BLEND-2"])
    t3 = tests["H-BLEND-3"]["PO"]
    dd_ok = all(t3[s]["maxdd_a"] <= t3[s]["maxdd_b"] + 0.02 for s in ("is", "ho") if s in t3)
    if t3["ho"]["diff"] <= 0:
        v["H-BLEND-3"] = ("contradicts", "PO holdout point difference <= 0")
    elif t3["ho"]["p"] < 0.05 and t3["is"]["diff"] > 0 and dd_ok:
        v["H-BLEND-3"] = ("supports", "")
    else:
        v["H-BLEND-3"] = ("inconclusive", f"PO HO diff {t3['ho']['diff']:+.2f} p {t3['ho']['p']:.3f}; IS diff {t3['is']['diff']:+.2f}; MaxDD ok {dd_ok}")
    v["H-BLEND-4"] = verdict_is_first(tests["H-BLEND-4"])
    v["H-BLEND-5"] = verdict_is_first(tests["H-BLEND-5"])
    # H-BLEND-6
    sid = "spread:S_ERC:PO"
    d6 = dfl["per_config"][sid]["dsr"]
    gho = bl[sid]["g"][bl[sid]["g"].index >= CUT]
    rng = np.random.default_rng(SEED)
    x = gho.to_numpy()
    bm = np.array([x[B.cbb_idx(len(x), 10, rng)].mean() for _ in range(5000)])
    p_ho = float((1 + ((bm - x.mean()) >= x.mean()).sum()) / 5001) if len(x) else None  # centred bootstrap, H0: mean 0
    t6 = {"dsr": d6, "ho_mean_bp": float(x.mean() * 1e4), "ho_p": p_ho, "N": dfl["N"]}
    if d6 is not None and d6 < 0.5:
        v["H-BLEND-6"] = ("contradicts", f"DSR {d6:.3f} < 0.5")
    elif d6 is not None and d6 > 0.95 and x.mean() > 0 and p_ho < 0.05:
        v["H-BLEND-6"] = ("supports", "")
    else:
        v["H-BLEND-6"] = ("inconclusive", f"DSR {d6}")
    tests["H-BLEND-6"] = t6
    r7 = h7(corr)
    tests["H-BLEND-7"] = r7["rows"]
    v["H-BLEND-7"] = (r7["verdict"], "")
    res["tests"] = tests
    res["extra_tests"] = extra
    res["verdicts"] = {k: {"verdict": a, "note": b} for k, (a, b) in v.items()}
    res["deflation"] = dfl
    res["blends"] = {k: {"cf": {kk: vv for kk, vv in b["cf"].items() if kk != "kw"} | {"kw": {kk: vv for kk, vv in b["cf"]["kw"].items()}},
                         "metrics": b["metrics"], "turnover": b["turnover"], "cost": b["cost"], "weights": b["weights"]} for k, b in bl.items()}
    res["corr"] = {"matrix_overlap": corr["matrix_overlap"], "matrix_pairwise": corr["matrix_pairwise"], "matrix_calendar": corr["matrix_calendar"],
                   "full": {s: {k: v_ for k, v_ in d.items() if k.endswith("|full")} for s, d in corr["rolling"].items()},
                   "tail": corr["tail"], "clock_note": corr["clock_note"]}
    res["secs"] = round(time.time() - t0, 1)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "results.json").write_text(json.dumps(_clean(res), indent=1, default=str), encoding="utf-8")
    (OUT / "tables.md").write_text(tables(res), encoding="utf-8")
    if record:
        do_record(res)
    if artifact is not None:
        artifact.mkdir(parents=True, exist_ok=True)
        (artifact / "data.json").write_text(json.dumps(compact(P, res, corr, bl), separators=(",", ":"), default=str), encoding="utf-8")
    return res


# ============================================================================================ record
def do_record(res: dict) -> None:
    from ai_trader.research.hypotheses import record

    data = "data/research/blend/ (panel.parquet, results.json, tables.md)"
    T, V = res["tests"], res["verdicts"]

    def seg_rows(hid, t, decide_on, note_extra=""):
        for s, seg in (("is", "llm_in_sample"), ("ho", "clean_holdout")):
            if s not in t:
                continue
            m = {k: _r(t[s][k]) for k in ("diff", "p", "sharpe_a", "sharpe_b", "maxdd_a", "maxdd_b", "n")}
            m["ci"] = [_r(x) for x in t[s]["ci"]]
            verdict = V[hid]["verdict"] if s == decide_on else ("supports" if t[s]["diff"] > 0 and t[s]["p"] < 0.05 else
                                                                 "contradicts" if t[s]["diff"] <= 0 else "inconclusive")
            record(hid, seg, verdict, m, note=(V[hid]["note"] + " " + note_extra).strip() if s == decide_on else
                   f"secondary segment; the verdict is decided on the other one. {note_extra}".strip(), data=data)

    nominal = "Spread sleeves: the 2026-07-01 split is nominal (K-fold cells fitted on all history), so this holdout is not clean for them."
    seg_rows("H-BLEND-1", T["H-BLEND-1"], "ho", nominal)
    seg_rows("H-BLEND-2", T["H-BLEND-2"], "ho", nominal)
    seg_rows("H-BLEND-3", T["H-BLEND-3"]["PO"], "ho", nominal + f" UB overlay: HO diff {T['H-BLEND-3']['UB']['ho']['diff']:+.2f} (p {T['H-BLEND-3']['UB']['ho']['p']:.3f}), IS diff {T['H-BLEND-3']['UB']['is']['diff']:+.2f}.")
    seg_rows("H-BLEND-4", T["H-BLEND-4"], "is")
    seg_rows("H-BLEND-5", T["H-BLEND-5"], "is")
    t6 = T["H-BLEND-6"]
    record("H-BLEND-6", "pooled", V["H-BLEND-6"]["verdict"], {k: _r(v) for k, v in t6.items()}, note=V["H-BLEND-6"]["note"] + " " + nominal, data=data)
    m7 = {s: {mk: {k: (_r(v) if not isinstance(v, list) else [_r(x) for x in v]) for k, v in d.items()} for mk, d in r.items()} for s, r in T["H-BLEND-7"].items()}
    record("H-BLEND-7", "pooled", V["H-BLEND-7"]["verdict"], m7, note="corr on the NYSE-session clock for S&P, UTC days for BTC; tail = worst-decile market days", data=data)


# ============================================================================================ tables
def _p(x, k=1):
    return "n/a" if x is None else f"{100 * x:.{k}f} %"


def _n(x, k=2):
    return "n/a" if x is None else f"{x:.{k}f}"


MCOLS = ("start", "end", "n", "cagr", "vol", "sharpe", "sharpe0", "sortino", "maxdd", "calmar", "dd_days", "skew", "kurt", "worst", "hit", "in_mkt")


def mrow(name: str, m: dict) -> str:
    if not m or m.get("n", 0) < 2:
        return f"| {name} | – |" + " |" * 15
    flag = " ⚠" if m.get("short") else ""
    return (f"| {name}{flag} | {m['start']} | {m['end']} | {m['n']} | {_p(m['cagr'])} | {_p(m['vol'])} | {_n(m['sharpe'])} | {_n(m['sharpe0'])} | "
            f"{_n(m['sortino'])} | {_p(m['maxdd'])} | {_n(m['calmar'])} | {m['dd_days']} | {_n(m['skew'])} | {_n(m['kurt'])} | {_p(m['worst'], 2)} | "
            f"{_p(m['hit'], 0)} | {_p(m['in_mkt'], 0)} |")


MHEAD = ("| series | start | end | N days | CAGR | vol (365) | Sharpe (rf T-bill) | Sharpe (rf 0) | Sortino | MaxDD | Calmar | longest DD (d) | skew | "
         "ex. kurt | worst day | hit | days in mkt |\n|" + "---|" * 17)


def tables(res: dict) -> str:
    L = ["# BLEND tables (generated)", ""]
    for s, nm in (("full", "full sample"), ("is", "llm_in_sample (< 2026-07-01)"), ("ho", "clean_holdout (>= 2026-07-01)")):
        L += [f"## Series metrics: {nm}", "", MHEAD]
        for c in SERIES:
            L.append(mrow(f"{c}", res["metrics"][c].get(s, {})))
        L.append("")
    for uni in ("spread", "long"):
        for s, nm in (("full", "full window"), ("is", "llm_in_sample"), ("ho", "clean_holdout")):
            L += [f"## Blends {uni}: {nm}", "", MHEAD.replace("| series |", "| config |").replace("|" + "---|" * 17, "|" + "---|" * 19).replace(
                "days in mkt |", "days in mkt | DSR | turnover (x) |")]
            for k, b in res["blends"].items():
                if b["cf"]["uni"] != uni:
                    continue
                d = res["deflation"]["per_config"][k]["dsr"]
                L.append(mrow(k, b["metrics"].get(s, {})) + f" {_n(d, 3)} | {_n(b['turnover'], 1)} |")
            L.append("")
    L += ["## Hypothesis tests", ""]
    for h, t in res["tests"].items():
        L.append(f"- **{h}** {res['verdicts'][h]['verdict']}: {json.dumps(_clean(t, 3), default=str)[:1500]}")
    L += ["", "## PBO (CSCV, 16 blocks)", ""]
    for k, v in res["deflation"]["pbo"].items():
        L.append(f"- {k}: {json.dumps(_clean(v, 3))}")
    return "\n".join(L) + "\n"


# ============================================================================================ compact page data
def _curve(g: pd.Series, step: int | None = None) -> dict:
    """Cumulative log return in bp, DELTA-encoded integers on a regular grid: s = first date (the day before the first
    return, value 0), k = step in days (1 if the series is < 1 year, else 7), t = offset in days of the last point (always
    included). The page rebuilds dates as s + i*k (last point s + t) and equity = exp(cumsum(v) / 1e4)."""
    g = g.dropna()
    cum = np.r_[0.0, np.cumsum(g.to_numpy())]
    n = len(cum)
    k = step or (1 if len(g) < 365 else 7)
    pos = list(range(0, n, k))
    if pos[-1] != n - 1:
        pos.append(n - 1)
    bp = np.round(cum[pos] * 1e4).astype(int)
    return {"s": str((g.index[0] - pd.Timedelta(days=1)).date()), "k": k, "t": n - 1, "v": np.diff(np.r_[0, bp]).tolist()}


MKEYS = ("n", "cagr", "vol", "sharpe", "sharpe0", "sortino", "maxdd", "calmar", "dd_days", "skew", "kurt", "worst", "hit", "in_mkt")
BKEYS = ("n", "cagr", "vol", "sharpe", "sortino", "maxdd", "calmar", "dd_days")


def _m(m: dict, keys=MKEYS, dates: bool = True) -> list | None:
    if not m or m.get("n", 0) < 2:
        return None
    return ([m["start"], m["end"]] if dates else []) + [_r(m.get(k), 3) for k in keys]


def _weekly(s: pd.Series) -> dict:
    """Rolling-correlation series sampled on Sundays (last value of the week), x100 integers."""
    w = s.resample("W-SUN").last().dropna()
    if not len(w):
        return {}
    return {"s": str(w.index[0].date()), "v": [int(round(x * 100)) for x in w.to_numpy()]}


SHOW_SPREAD = ["spread:B_6040", "spread:B_BTC", "spread:B_EW", "spread:BH_ERC", "spread:C_6040_SPECA"] + [
    f"spread:{n}:{v}" for n in ("S_ERC", "C_ERC", "C_MV", "C_6040_OVL") for v in ("UB", "PO")]
SHOW_LONG = ["long:B_6040", "long:B_BTC", "long:B_EW", "long:BH_ERC", "long:L_ERC", "long:L_MV", "long:L_6040_OVL"]
SHOW_W = ["spread:C_ERC:UB", "spread:C_ERC:PO", "spread:C_6040_OVL:UB", "spread:C_6040_OVL:PO",
          "long:L_ERC", "long:L_6040_OVL"]


def compact(P: pd.DataFrame, res: dict, corr: dict, bl: dict) -> dict:
    out = {"as_of": res["as_of"], "cut": res["cut"], "windows": res["windows"], "mkeys": ["start", "end", *MKEYS], "bkeys": list(BKEYS),
           "series": {c: [SERIES[c][0], SERIES[c][1], SERIES[c][2]] for c in SERIES},
           "metrics": {c: {s: _m(res["metrics"][c].get(s, {})) for s in ("full", "is", "ho")} for c in SERIES},
           "curves": {}, "roll": {}, "rollfull": {}, "tail": {}, "mat": {}, "blends": {}, "verdicts": {k: v["verdict"] for k, v in res["verdicts"].items()}}
    for c in SERIES:
        if c != "cash_tbill":
            g = P[c]
            if c in ("bh_coin", "bh_nvda", "bh_soxx", "bh_ibit"):
                g = g[g.index >= pd.Timestamp("2025-07-01")]  # traded assets: the last ~17 months only (page size)
            out["curves"][c] = _curve(g)
    for s, d in corr["rolling"].items():
        out["roll"][s], out["rollfull"][s] = {}, {}
        for k, v in d.items():
            if k.endswith("|full"):
                out["rollfull"][s][k.split("|")[0]] = None if v is None else [round(v["corr"], 2), round(v["ci"][0], 2), round(v["ci"][1], 2), v["n"]]
            else:
                out["roll"][s][k] = _weekly(v)
    out["tail"] = {s: {mk: [d["n_tail"], round(d["mean_tail_bp"], 1), _r(d["nw"]["t"], 2), _r(d["corr_tail"], 2), _r(d["corr_all"], 2), round(d["mean_other_bp"], 1)]
                       for mk, d in v.items()} for s, v in corr["tail"].items()}
    mo = corr["matrix_overlap"]
    out["mat"]["overlap"] = {"cols": mo["cols"], "start": mo["start"], "end": mo["end"], "n": mo["n"], "c": [[_r(x, 2) for x in row] for row in mo["corr"]]}
    mp = corr["matrix_pairwise"]
    nn = np.array(mp["n"], float)
    out["mat"]["pairwise"] = {"c": [[_r(x, 2) for x in row] for row in mp["corr"]],
                              "nmin": int(nn[nn > 0].min()), "nmax": int(nn.max())}
    for k, b in bl.items():
        ent = {"name": b["cf"]["name"], "uni": b["cf"]["uni"], "variant": b["cf"]["variant"],
               "m": {s: _m(m, BKEYS, dates=False) for s, m in b["metrics"].items()}, "dsr": _r(res["deflation"]["per_config"][k]["dsr"], 3),
               "to": _r(b["turnover"], 1), "cost": _r(b["cost"] * 1e4, 0)}
        if k in SHOW_SPREAD or k in SHOW_LONG:
            ent["curve"] = _curve(b["g"])
        if k in SHOW_W:
            W = b["weights"]
            ds = list(W)
            if b["cf"]["uni"] == "long":
                ds = [d for d in ds if d[5:7] in ("01", "07")]
            cols = sorted({c for d in ds for c in W[d]})
            ent["w"] = {"cols": cols, "d": ds, "v": [[round(W[d].get(c, 0.0), 2) for c in cols] for d in ds]}
        out["blends"][k] = ent
    t = res["tests"]
    cmp_ = {"H-BLEND-1": t["H-BLEND-1"], "H-BLEND-2": t["H-BLEND-2"], "H-BLEND-3 PO": t["H-BLEND-3"]["PO"], "H-BLEND-3 UB": t["H-BLEND-3"]["UB"],
            "H-BLEND-4": t["H-BLEND-4"], "H-BLEND-5": t["H-BLEND-5"]}
    out["tests"] = {h: {s: [round(x["diff"], 2), round(x["p"], 3), round(x["sharpe_a"], 2), round(x["sharpe_b"], 2), round(x["maxdd_a"], 3), round(x["maxdd_b"], 3)]
                        for s, x in d.items()} for h, d in cmp_.items()}
    out["h6"] = _clean(t["H-BLEND-6"], 3)
    out["pbo"] = {k: _r(v.get("pbo"), 3) for k, v in res["deflation"]["pbo"].items()}
    out["N"] = res["deflation"]["N"]
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--record", action="store_true")
    ap.add_argument("--artifact", type=Path, default=None)
    a = ap.parse_args()
    r = run(record=a.record, artifact=a.artifact)
    print(json.dumps(_clean(r["verdicts"]), indent=1))
    print("secs", r["secs"])
