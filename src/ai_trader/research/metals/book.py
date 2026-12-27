"""METALS Book v1c tests (test 2; registered 2c6351b): the metals sleeve as a fourth cluster (A4), in the carry slot (A3),
as a reweight of the futures cluster (RW50 / RW25), the futures-only long-horizon book (FB), cost break-even at the book
level, correlation with the v1c crypto sleeve in v1c's bad weeks, and the deflated Sharpe (D-METALS-3).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/ops/governor.py run --mb 1000 --slots light --threads 1 --name metals_b -- \
        .venv/Scripts/python.exe -W ignore -m ai_trader.research.metals.book      # after sleeve core -> data/research/metals/book.json

Every book goes through the frozen bookv1.spec.compose (imported, not edited); the base v1c is reconciled to
data/research/bookv1/book_daily_v1c.parquet before any variant is read.
"""

from __future__ import annotations

import json
import math
from datetime import UTC, datetime

import numpy as np
import pandas as pd
from scipy.stats import norm

from ai_trader.research.metals import common as C

GAMMA = 0.5772156649


def load_streams():
    from ai_trader.research.bookv1 import backtest as BT
    from ai_trader.research.bookx import book as B

    W, V, meta = BT.load_v()
    S = pd.read_parquet(C.OUT / "streams.parquet")
    return W, V, meta, B, S


def cal_scaled(x: pd.Series, index: pd.DatetimeIndex) -> tuple[pd.Series, pd.Series]:
    """Trading-day stream -> (raw calendar stream, BOOKX vol-scaled calendar stream) on `index`."""
    from ai_trader.research.bookx import book as B

    raw = C.to_calendar(x, end=index.max()).reindex(index)
    v = B.vol_scale(raw.to_frame("x"), pd.Series("daily", index=["x"]))["x"]
    return raw, v


def compose_book(V: pd.DataFrame, W: pd.DataFrame, cl: dict, notional=("CARRY",), crypto_cap=True) -> pd.DataFrame:
    from ai_trader.research.bookv1 import spec as SP

    nt = tuple(k for k in notional if k in cl)
    bk = SP.compose(V, cl, crypto_cap=SP.CRYPTO_CAP if crypto_cap else None, notional=nt, raw=W if nt else None)
    bk["v1c"] = bk["book"] - (bk["contrib_CARRY"] if "contrib_CARRY" in bk else 0.0)
    return bk


def build_books(W, V, S, met_col: str = C.MET, variant: str = "v1", gate_src: pd.Series | None = None) -> tuple[dict, dict, dict]:
    """All registered book variants. Returns (books: name -> daily series, comps: name -> compose frame, gate dict)."""
    from ai_trader.research.bookv1 import spec as SP

    idx = V.index
    g = C.gate(gate_src if gate_src is not None else S[C.MET], range(2006, 2027))
    mask = C.gate_mask(idx, g)
    out, comps = {}, {}
    base_cl = SP.clusters(variant)
    comps["BASE"] = compose_book(V, W, base_cl)
    out["BASE"] = comps["BASE"]["v1c"]

    def with_met(col: str, raw_src: str, m: pd.Series):
        r, v = cal_scaled(S[raw_src], idx)
        V2, W2 = V.copy(), W.copy()
        V2[col], W2[col] = v * m, r * m
        return V2, W2, v

    for tag, m in (("WF", mask), ("ST", pd.Series(1.0, index=idx))):
        V2, W2, vmet = with_met("METALS", met_col, m)
        comps[f"A4-{tag}"] = compose_book(V2, W2, {**base_cl, "METALS": {"METALS": 1.0}})
        out[f"A4-{tag}"] = comps[f"A4-{tag}"]["v1c"]
        if tag == "WF":
            cl3 = {k: w for k, w in base_cl.items() if k != "CARRY"} | {"METALS": {"METALS": 1.0}}
            comps["A3-WF"] = compose_book(V2, W2, cl3, notional=())
            out["A3-WF"] = comps["A3-WF"]["v1c"]
            for nm, w in (("RW50-WF", 0.5), ("RW25-WF", 0.25)):
                V3 = V2.copy()
                vf = V3[SP.FUT].fillna(0.0)
                V3["FUTRW"] = np.where(m > 0, (1 - w) * vf + w * vmet.fillna(0.0), vf)
                V3.loc[V[SP.FUT].isna() & (m == 0), "FUTRW"] = np.nan
                clr = {k: ({"FUTRW": 1.0} if k == "FUT" else wk) for k, wk in base_cl.items()}
                comps[nm] = compose_book(V3, W2, clr)
                out[nm] = comps[nm]["v1c"]
            # futures-only long horizon
            comps["FB1"] = compose_book(V2, W2, {"FUT": {SP.FUT: 1.0}}, notional=(), crypto_cap=False)
            comps["FB2-WF"] = compose_book(V2, W2, {"FUT": {SP.FUT: 1.0}, "METALS": {"METALS": 1.0}}, notional=(), crypto_cap=False)
            out["FB1"], out["FB2-WF"] = comps["FB1"]["v1c"], comps["FB2-WF"]["v1c"]
        else:
            comps["FB2-ST"] = compose_book(V2, W2, {"FUT": {SP.FUT: 1.0}, "METALS": {"METALS": 1.0}}, notional=(), crypto_cap=False)
            out["FB2-ST"] = comps["FB2-ST"]["v1c"]
    return out, comps, g


def compare(books: dict, pairs: list[tuple[str, str]], segs: dict) -> dict:
    """Joint paired stationary bootstrap per segment (one index matrix per segment for every pair)."""
    from ai_trader.research.volmon import sizing as Z

    res = {}
    for sname, (lo, hi) in segs.items():
        n = len(books[pairs[0][1]].loc[lo:hi])
        idx = Z.sb_indices(n, C.REPS, C.BLOCK, C.SEED)
        res[sname] = {}
        for a, b in pairs:
            x, y = books[a].loc[lo:hi].fillna(0.0).to_numpy(), books[b].loc[lo:hi].fillna(0.0).to_numpy()
            assert len(x) == len(y) == n
            res[sname][f"{a}|{b}"] = {"alt": Z.summary(x, units="ret"), "base": Z.summary(y, units="ret"),
                                      "diff": Z.paired(x, y, Z.sharpe, idx), "es5_diff": Z.paired(x, y, lambda v: Z.es(v, 0.05), idx),
                                      "dd_diff": Z.paired(x, y, lambda v: -Z.max_dd_comp(v), idx), "nw_t_diff": Z.nw_t(x - y),
                                      "corr": float(np.corrcoef(x, y)[0, 1]), "es1": [Z.es(x, 0.01), Z.es(y, 0.01)],
                                      "worst_week": [Z.worst_week(x), Z.worst_week(y)]}
    return res


def verdict_es(is_: dict, ho: dict, alpha: float = 0.15) -> dict:
    """ES5 difference (alt - base, positive loss): supports = lower tail loss."""
    sup = is_["diff"] < 0 and is_["p_ge0"] < alpha and ho["diff"] < 0
    con = is_["diff"] > 0 and is_["p_le0"] < alpha and ho["diff"] > 0
    seg = lambda d: "supports" if (d["diff"] < 0 and d["p_ge0"] < alpha) else ("contradicts" if (d["diff"] > 0 and d["p_le0"] < alpha) else "inconclusive")
    return {"verdict": "supports" if sup else ("contradicts" if con else "inconclusive"), "llm_in_sample": seg(is_), "clean_holdout": seg(ho)}


def strict(is_: dict, ho: dict) -> str:
    return "supports" if (is_["diff"] > 0 and is_["p_le0"] < 0.05 and ho["diff"] > 0 and ho["p_le0"] < 0.05) else "not supported"


def btc_daily() -> pd.Series:
    p = pd.read_parquet(C.ROOT / "data" / "research" / "trendx" / "daily_panel.parquet", columns=["sym", "ts", "c"])
    p = p[p.sym == "BTCUSDT"]
    return pd.Series(p.c.to_numpy(float), index=pd.to_datetime(p.ts.to_numpy(), unit="ms")).sort_index()


def bad_weeks(comps: dict, books: dict, vmet: pd.Series) -> dict:
    base = comps["BASE"]
    d = pd.DataFrame({"v1c": books["BASE"], "crypto": base["contrib_CRYPTO"], "fut": base["contrib_FUT"], "met": vmet,
                      "met_in_A4": comps["A4-WF"]["contrib_METALS"]})
    btc = np.log(btc_daily()).diff()
    d["btc"] = btc.reindex(d.index)
    out = {}
    for sname, (lo, hi) in (("IS", (C.B_IS0, C.CUT - pd.Timedelta(days=1))), ("HO", (C.CUT, pd.Timestamp("2026-12-17")))):
        w = d.loc[lo:hi].resample("W-SUN").sum(min_count=5).dropna()
        o = {"weeks": len(w), "corr_daily": {k: float(d.loc[lo:hi][["met", k]].dropna().corr().iloc[0, 1]) for k in ("crypto", "v1c", "fut", "btc")},
             "corr_weekly": {k: float(w[["met", k]].corr().iloc[0, 1]) for k in ("crypto", "v1c", "fut", "btc")}}
        thr_bad = w["v1c"].quantile(0.10) if sname == "IS" else out["IS"]["thr_bad_v1c"]
        thr_btc = w["btc"].quantile(0.90) if sname == "IS" else out["IS"]["thr_btc_rally"]
        o["thr_bad_v1c"], o["thr_btc_rally"] = float(thr_bad), float(thr_btc)
        sets = {"all": w, "bad_v1c": w[w["v1c"] <= thr_bad], "btc_rally": w[w["btc"] >= thr_btc],
                "squeeze": w[(w["btc"] >= thr_btc) & (w["crypto"] < 0)]}
        for k, s in sets.items():
            m = s["met"]
            o[k] = {"n": len(s), "met_mean_weekly": float(m.mean()) if len(s) else None,
                    "met_t": float(m.mean() / (m.std(ddof=1) / math.sqrt(len(m)))) if len(m) > 2 and m.std() > 0 else None,
                    "met_share_pos": float((m > 0).mean()) if len(s) else None, "crypto_mean": float(s["crypto"].mean()) if len(s) else None,
                    "v1c_mean": float(s["v1c"].mean()) if len(s) else None, "met_in_A4_mean": float(s["met_in_A4"].mean()) if len(s) else None,
                    "corr_met_crypto": float(s[["met", "crypto"]].corr().iloc[0, 1]) if len(s) > 3 else None}
        out[sname] = o
    return out


def dsr(x: np.ndarray, sr_ann_list: list[float], n_trials: int, ppy: float) -> dict:
    """Deflated Sharpe (Bailey / Lopez de Prado) of daily returns x; SR0 from the cross-trial variance of annual Sharpes."""
    from scipy.stats import kurtosis, skew

    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    sr = x.mean() / x.std(ddof=1)
    var = float(np.var(np.asarray(sr_ann_list, float), ddof=1)) / ppy
    z = (1 - GAMMA) * norm.ppf(1 - 1.0 / n_trials) + GAMMA * norm.ppf(1 - 1.0 / (n_trials * math.e))
    sr0 = math.sqrt(max(var, 0.0)) * z
    g3, g4 = float(skew(x)), float(kurtosis(x, fisher=False))
    den = math.sqrt(max(1 - g3 * sr + (g4 - 1) / 4 * sr * sr, 1e-12))
    return {"sr_ann": float(sr * math.sqrt(ppy)), "sr0_ann": float(sr0 * math.sqrt(ppy)), "dsr": float(norm.cdf((sr - sr0) * math.sqrt(len(x) - 1) / den)),
            "n_trials": n_trials, "var_sr_ann": var * ppy, "skew": g3, "kurt": g4, "n": len(x)}


def run() -> dict:
    W, V, meta, B, S = load_streams()
    res = {"ts": datetime.now(UTC).isoformat(timespec="seconds")}
    ref = pd.read_parquet(C.ROOT / "data" / "research" / "bookv1" / "book_daily_v1c.parquet")
    books, comps, g = build_books(W, V, S)
    rc = float((books["BASE"].reindex(ref.index) - ref["v1c"]).abs().max())
    res["reconcile_base_vs_book_daily_v1c"] = rc
    if not rc < 1e-10:
        raise SystemExit(f"v1c reconciliation failed: {rc}")
    res["gate"] = {str(k): v for k, v in g.items()}
    booksP, compsP, _ = build_books(W, V, S, variant="v1P")
    rcP = float((booksP["BASE"].reindex(ref.index) - ref["v1cP"]).abs().max())
    res["reconcile_v1cP"] = rcP
    booksA, _, _ = build_books(W, V, S, met_col=C.MET_ATTR)
    allb = {**books, "A4-ATTR-WF": booksA["A4-WF"], "P|BASE": booksP["BASE"], "P|A4-WF": booksP["A4-WF"], "P|RW50-WF": booksP["RW50-WF"]}
    segs = {"llm_in_sample": (C.B_IS0, C.CUT - pd.Timedelta(days=1)), "IS_2022": (C.B_IS0_ALT, C.CUT - pd.Timedelta(days=1)),
            "clean_holdout": (C.CUT, C.B_END)}
    pairs = [("A4-WF", "BASE"), ("RW50-WF", "BASE"), ("A4-ST", "BASE"), ("A3-WF", "BASE"), ("A4-ATTR-WF", "BASE"), ("RW25-WF", "BASE"),
             ("P|A4-WF", "P|BASE"), ("P|RW50-WF", "P|BASE")]
    res["v1c"] = compare(allb, pairs, segs)
    res["fb"] = compare(allb, [("FB2-WF", "FB1"), ("FB2-ST", "FB1")], {"llm_in_sample": (C.FB_IS0, C.CUT - pd.Timedelta(days=1)), "clean_holdout": (C.CUT, C.B_END)})
    from ai_trader.research.volmon import sizing as Z

    v = res["v1c"]
    I, H = "llm_in_sample", "clean_holdout"
    res["verdicts"] = {
        "H-METALS-1": Z.verdict_3a(v[I]["A4-WF|BASE"]["diff"], v[H]["A4-WF|BASE"]["diff"]) | {"strict": strict(v[I]["A4-WF|BASE"]["diff"], v[H]["A4-WF|BASE"]["diff"])},
        "H-METALS-2": verdict_es(v[I]["A4-WF|BASE"]["es5_diff"], v[H]["A4-WF|BASE"]["es5_diff"]),
        "H-METALS-3": Z.verdict_3a(v[I]["RW50-WF|BASE"]["diff"], v[H]["RW50-WF|BASE"]["diff"]) | {"strict": strict(v[I]["RW50-WF|BASE"]["diff"], v[H]["RW50-WF|BASE"]["diff"])},
        "H-METALS-3b": verdict_es(v[I]["RW50-WF|BASE"]["es5_diff"], v[H]["RW50-WF|BASE"]["es5_diff"]),
        "H-METALS-4": Z.verdict_3a(res["fb"][I]["FB2-WF|FB1"]["diff"], res["fb"][H]["FB2-WF|FB1"]["diff"]) | {"strict": strict(res["fb"][I]["FB2-WF|FB1"]["diff"], res["fb"][H]["FB2-WF|FB1"]["diff"])}}
    res["p_IS"] = {"H-METALS-1": v[I]["A4-WF|BASE"]["diff"]["p_le0"], "H-METALS-2": v[I]["A4-WF|BASE"]["es5_diff"]["p_ge0"],
                   "H-METALS-3": v[I]["RW50-WF|BASE"]["diff"]["p_le0"], "H-METALS-3b": v[I]["RW50-WF|BASE"]["es5_diff"]["p_ge0"],
                   "H-METALS-4": res["fb"][I]["FB2-WF|FB1"]["diff"]["p_le0"]}
    # exposures (mean e_k L_k) per book, IS
    lo, hi = segs[I]
    res["exposure_IS"] = {nm: {k[2:]: float((c[k] * c["L_" + k[2:]]).loc[lo:hi].mean()) for k in c.columns if k.startswith("e_")} | {"M": float(c["M"].loc[lo:hi].mean())}
                          for nm, c in comps.items() if nm in ("BASE", "A4-WF", "A3-WF", "RW50-WF")}
    # book-level cost break-even (each cost stream with its own gate)
    kb = {}
    for k in C.COST_GRID:
        col = f"MET-SA|cost{k:g}"
        bk, _, _ = build_books(W, V, S, met_col=col, gate_src=S[col])
        x, y = bk["A4-WF"].loc[lo:hi].to_numpy(), books["BASE"].loc[lo:hi].to_numpy()
        kb[k] = Z.sharpe(x) - Z.sharpe(y)
    res["book_cost_grid_IS_delta"] = {str(k): v_ for k, v_ in kb.items()}
    res["kstar_book"] = C.kstar(C.COST_GRID, list(kb.values()))
    # bad weeks
    _, vmet = cal_scaled(S[C.MET], V.index)
    res["bad_weeks"] = bad_weeks(comps, books, vmet)
    # DSR at N = 892 (D-METALS-3)
    sj = json.loads((C.OUT / "sleeve.json").read_text(encoding="utf-8"))
    tx = json.loads((C.ROOT / "data" / "research" / "trendx" / "futures.json").read_text(encoding="utf-8"))
    cls_sr = [vv["book"]["llm_in_sample"]["sharpe"] for kk, vv in tx["classes"].items() if kk in ("FX", "RATES", "EQUITY", "ENERGY", "METALS", "AGS")]
    own_sr = [sj["MET-SA"]["llm_in_sample"]["sharpe"], sj["MET-ATTR"]["llm_in_sample"]["sharpe"]] + [vv["IS"]["sharpe"] for vv in sj["LOO"].values()]
    book_sr = [res["v1c"][I][p]["alt"]["sharpe"] for p in ("A4-WF|BASE", "A4-ST|BASE", "A3-WF|BASE", "A4-ATTR-WF|BASE", "RW50-WF|BASE", "RW25-WF|BASE")] + [res["v1c"][I]["A4-WF|BASE"]["base"]["sharpe"]]
    met_is = S[C.MET].loc[C.F_IS0:C.CUT - pd.Timedelta(days=1)].dropna().to_numpy()
    a4_is = books["A4-WF"].loc[lo:hi].to_numpy()
    Ntot = C.N_TRIALS_PRIOR + C.N_TRIALS_METALS
    res["dsr"] = {"MET-SA": {"N892_var_classes": dsr(met_is, cls_sr, Ntot, 252), "N892_var_own": dsr(met_is, own_sr, Ntot, 252),
                             "N16_var_own": dsr(met_is, own_sr, C.N_TRIALS_METALS, 252)},
                  "A4-WF": {"N892_var_classes": dsr(a4_is, cls_sr, Ntot, 365), "N892_var_books": dsr(a4_is, book_sr, Ntot, 365),
                            "N16_var_books": dsr(a4_is, book_sr, C.N_TRIALS_METALS, 365)},
                  "sr_lists": {"classes": cls_sr, "own": own_sr, "books": book_sr}}
    pd.DataFrame(allb).loc[C.FB_IS0:C.B_END].to_parquet(C.OUT / "books.parquet")
    (C.OUT / "book.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    return res


if __name__ == "__main__":
    r = run()
    v = r["v1c"]
    show = {s: {p: (round(d["alt"]["sharpe"], 3), round(d["base"]["sharpe"], 3), round(d["diff"]["diff"], 3), round(d["diff"]["p_le0"], 3),
                    [round(c, 3) for c in d["diff"]["ci90"]], round(d["es5_diff"]["diff"] * 1e4, 2), round(d["corr"], 3)) for p, d in v[s].items()} for s in v}
    print(json.dumps({"rc": r["reconcile_base_vs_book_daily_v1c"], "rcP": r["reconcile_v1cP"], "gate": r["gate"], "v1c": show,
                      "fb": {s: {p: (round(d["alt"]["sharpe"], 3), round(d["base"]["sharpe"], 3), round(d["diff"]["diff"], 3), round(d["diff"]["p_le0"], 3), [round(c, 3) for c in d["diff"]["ci90"]]) for p, d in r["fb"][s].items()} for s in r["fb"]},
                      "verdicts": r["verdicts"], "p_IS": r["p_IS"], "kstar_book": r["kstar_book"], "book_cost": r["book_cost_grid_IS_delta"],
                      "exposure": r["exposure_IS"]}, indent=1, default=float))
