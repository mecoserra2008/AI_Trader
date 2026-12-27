"""TRENDX futures (asset class 2): H-TRENDX-7 (V11 stand-alone per asset class, and the per-class ids) and H-TRENDX-8 (V11
on the 16 ETF markets with no futures counterpart, combined at equal vol). Registered 4f75458. Cached yfinance raw only.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/ops/governor.py run --mb 1000 --slots light --threads 1 --name trendx_f -- \
        .venv/Scripts/python.exe -W ignore -m ai_trader.research.trendx.futures     # -> data/research/trendx/futures.json
"""

from __future__ import annotations

import gc
import json
import math
from datetime import UTC, datetime

import numpy as np
import pandas as pd

from ai_trader.research.trendx import common as C

CUT = pd.Timestamp("2026-07-01")
IS0 = pd.Timestamp("2005-01-01")
CLASSES = {"FX": ("FX",), "RATES": ("Bond", "STIR"), "EQUITY": ("Equity",), "ENERGY": ("OilGas",), "METALS": ("Metals",), "AGS": ("Ags",)}
INFO_CLASSES = {"CRYPTO": ("Crypto",), "VOL": ("Vol",)}
ETF16 = ["XLK", "XLF", "XLE", "XLV", "XLI", "XLY", "XLP", "XLU", "XLB", "VNQ", "EFA", "EEM", "EWZ", "LQD", "HYG", "TIP"]
V11 = "TRENDSR|FUT|V11_trendonly"
TGT = 0.10 / math.sqrt(252)


def seg_stats(r: pd.Series) -> dict:
    from ai_trader.research.trendsr import run as R

    out = {}
    for nm, (lo, hi) in (("llm_in_sample", (IS0, CUT - pd.Timedelta(days=1))), ("clean_holdout", (CUT, r.index.max()))):
        x = r.loc[lo:hi].dropna()
        if len(x) < 20:
            out[nm] = {"n": len(x)}
            continue
        t, p = R.nw_t(x.to_numpy())
        sd = x.std()
        out[nm] = {"n": len(x), "sharpe": float(x.mean() / sd * math.sqrt(252)) if sd > 0 else float("nan"), "hac_t": t, "p_pos": p,
                   "ann_ret": float(x.mean() * 252), "ann_vol": float(sd * math.sqrt(252))}
    return out


def class_verdict(st: dict) -> dict:
    i, h = st["llm_in_sample"], st["clean_holdout"]
    sup = i.get("sharpe", 0) > 0 and i.get("p_pos", 1) < 0.15 and h.get("sharpe", -1) > 0
    con = i.get("sharpe", 0) < 0 and (1 - i.get("p_pos", 0)) < 0.15 and h.get("sharpe", 1) < 0
    return {"verdict": "supports" if sup else ("contradicts" if con else "inconclusive"),
            "llm_in_sample": "supports" if (i.get("sharpe", 0) > 0 and i.get("p_pos", 1) < 0.15) else ("contradicts" if (i.get("sharpe", 0) < 0 and (1 - i.get("p_pos", 0)) < 0.15) else "inconclusive"),
            "clean_holdout": "supports" if (h.get("sharpe", -1) > 0 and h.get("p_pos", 1) < 0.15) else ("contradicts" if (h.get("sharpe", 1) < 0 and (1 - h.get("p_pos", 0)) < 0.15) else "inconclusive")}


def vol_target(r: pd.Series) -> pd.Series:
    sd = r.rolling(90, min_periods=45).std().shift(1)
    return (r * (TGT / sd.where(sd > 0))).fillna(0.0)


def etf_book(rf):
    from ai_trader.research.trendsr import data as D
    from ai_trader.research.trendsr import engine as E
    from ai_trader.research.trendsr import run as R

    frames, meta = {}, {}
    tiers = {t: bp for bp, ts in D.ETF_TIERS.items() for t in ts}
    for tk in ETF16:
        f = D.etf_frame(tk)
        if f is None:
            continue
        bp = tiers[tk] * 1e-4
        f["cost"] = np.where(f.index < pd.Timestamp("2010-01-01"), 2 * bp, bp)
        rfd = rf.reindex(f.index, method="ffill").fillna(0.0)
        cal = np.r_[0, (f.index[1:] - f.index[:-1]).days]
        f["fin"] = (rfd / 360.0 * cal).to_numpy()
        f["short_fee"] = 0.005 / 360.0 * cal
        frames[tk], meta[tk] = f, {"mult": 1.0, "ccy": "USD", "cls": D.ETF_CLASS[tk], "cost_side": (0.0, 0.0)}
    cfg = E.Cfg(sleeves=("trend",), integer=False)
    _P, s = R.run_book(frames, meta, cfg, rf=rf, tag="ETF16 V11")
    return R.series(s), {k: str(v.index[0].date()) for k, v in frames.items()}


def run() -> dict:
    from ai_trader.research.trendsr import data as D
    from ai_trader.research.trendsr import engine as E
    from ai_trader.research.trendsr import run as R
    from ai_trader.research.volmon import sizing as Z

    res = {"ts": datetime.now(UTC).isoformat(timespec="seconds")}
    rf, fx = D.irx(), R.fx_dict()
    fr, meta0 = R.futures_frames("cal", "FS")
    meta = R.set_costs(meta0, "base")
    cfg = E.Cfg(sleeves=("trend",))
    res["markets"] = {n: meta[n]["cls"] for n in fr}
    P, s = R.run_book(fr, meta, cfg, fx, rf, tag="V11 full")
    full = R.series(s)
    nav = pd.Series(s["nav"], index=s["dates"]).shift(1)
    ip = pd.DataFrame(s["inst_pnl"], index=s["dates"], columns=s["names"]).div(nav, axis=0).iloc[s["t0"]:]
    del P, s
    gc.collect()
    from ai_trader.research.bookx import streams as ST

    Wb, _ = ST.load()
    j = pd.concat([full, Wb[V11]], axis=1, join="inner").dropna()
    res["reconcile_full_vs_bookx"] = {"corr": float(j.corr().iloc[0, 1]), "days": len(j)}
    res["full"] = seg_stats(full)
    # per-instrument binomial inside each class (full-book attribution)
    inst = {}
    for n in ip.columns:
        x = ip[n].loc[IS0:CUT - pd.Timedelta(days=1)]
        x = x[x != 0]
        if len(x) < 250:
            continue
        t, p = R.nw_t(x.to_numpy())
        inst[n] = {"cls": meta[n]["cls"], "n": len(x), "t": t, "p": p, "ho_sum": float(ip[n].loc[CUT:].sum())}
    res["instruments"] = inst
    per_cls = {}
    for cname, cl in {**CLASSES, **INFO_CLASSES}.items():
        names = [n for n in fr if meta[n]["cls"] in cl]
        if not names:
            continue
        ii = [inst[n] for n in names if n in inst]
        k = sum(1 for x in ii if x["p"] < 0.15)
        st = {"markets": names, "inst_pass": k, "inst_n": len(ii), "inst_binom_p": C.binom_sf(k, len(ii), 0.15)}
        _, sc = R.run_book({n: fr[n] for n in names}, {n: meta[n] for n in names}, cfg, fx, rf, tag=f"V11 {cname}")
        r = R.series(sc)
        del sc
        gc.collect()
        st["book"] = seg_stats(r)
        st["verdict"] = class_verdict(st["book"])
        attr = ip[[n for n in names if n in ip.columns]].sum(axis=1)
        st["attribution_in_full"] = seg_stats(attr)
        per_cls[cname] = st
        per_cls[cname]["_series"] = r
    res["classes"] = {k: {kk: vv for kk, vv in v.items() if kk != "_series"} for k, v in per_cls.items()}
    npass = sum(1 for k in CLASSES if per_cls.get(k, {}).get("verdict", {}).get("verdict") == "supports")
    nneg = sum(1 for k in CLASSES if per_cls.get(k, {}).get("book", {}).get("llm_in_sample", {}).get("sharpe", 0) < 0)
    res["H7"] = {"n_pass": npass, "n_neg_IS": nneg, "verdict": "supports" if npass >= 4 else ("contradicts" if nneg >= 3 else "inconclusive")}
    cc = pd.DataFrame({k: per_cls[k]["_series"] for k in CLASSES if k in per_cls}).loc[IS0:CUT - pd.Timedelta(days=1)]
    res["class_corr_IS"] = cc.corr().round(3).to_dict()
    # H-TRENDX-8: the ETF extension
    e16, starts = etf_book(rf)
    res["etf16_starts"] = starts
    res["etf16"] = seg_stats(e16)
    a = vol_target(full)
    b = vol_target(e16.reindex(full.index).fillna(0.0))
    comb = 0.5 * (a + b)
    res["etf16_corr_IS"] = float(pd.concat([full, e16], axis=1).dropna().loc[IS0:CUT].corr().iloc[0, 1])
    h8 = {}
    for nm, (lo, hi) in (("llm_in_sample", (IS0, CUT - pd.Timedelta(days=1))), ("clean_holdout", (CUT, full.index.max()))):
        x, y = comb.loc[lo:hi].to_numpy(), a.loc[lo:hi].to_numpy()
        idx = Z.sb_indices(len(x), C.REPS, C.BLOCK, C.SEED)
        d = Z.paired(x, y, lambda v: Z.sharpe(v, 252), idx)
        d["nw_t_diff"] = Z.nw_t(x - y)
        h8[nm] = {"alt": Z.summary(x, ppy=252, units="ret"), "base": Z.summary(y, ppy=252, units="ret"), "diff": d}
    h8["verdict"] = Z.verdict_3a(h8["llm_in_sample"]["diff"], h8["clean_holdout"]["diff"])
    h8["strict"] = C.strict(h8)
    res["H8"] = h8
    pd.DataFrame({"V11_full": full, **{k: v["_series"] for k, v in per_cls.items()}, "ETF16": e16.reindex(full.index)}).to_parquet(C.OUT / "futures_streams.parquet")
    (C.OUT / "futures.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    return res


if __name__ == "__main__":
    r = run()
    print(json.dumps({"rec": r["reconcile_full_vs_bookx"], "full": r["full"], "H7": r["H7"],
                      "classes": {k: (v["book"]["llm_in_sample"].get("sharpe"), v["book"]["llm_in_sample"].get("p_pos"), v["book"]["clean_holdout"].get("sharpe"),
                                      v["verdict"]["verdict"], f"{v['inst_pass']}/{v['inst_n']}") for k, v in r["classes"].items()},
                      "etf16": r["etf16"], "H8": {s: (r["H8"][s]["alt"].get("sharpe"), r["H8"][s]["base"].get("sharpe"), r["H8"][s]["diff"]["diff"], r["H8"][s]["diff"]["p_le0"])
                                                   for s in ("llm_in_sample", "clean_holdout")}, "H8v": r["H8"]["verdict"]}, indent=1, default=float))
