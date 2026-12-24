"""COMPA analysis (block COMPA, commit 7d2be92): streams, verdicts, nulls, neighbourhoods, DSR, Book v1b marginal tests.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/ops/governor.py run --mb 800 --slots light --threads 1 \
        --name complA -- .venv/Scripts/python.exe -W ignore -m ai_trader.research.compa.analyse [fam ...]

fam in: fval fxc babf tauc tme fomcc dynt marginal (default: all, in that order). Outputs: data/research/compa/res/.
"""

from __future__ import annotations

import json
import math
import sys
import time

import numpy as np
import pandas as pd

from ai_trader.research.bookx.book import _sb_index, nw_t, p_one, sharpe
from ai_trader.research.compa import core as C
from ai_trader.research.compa import strategies as S
from ai_trader.research.intake1 import common as K

RES = C.OUT / "res"
N_DSR = 1597
NULL_N = {"fval": 1000, "fxc": 1000, "babf": 500, "tauc": 1000, "tme": 1000, "fomcc": 1000, "dynt": 1000}
# continuous streams judged on the registered scaling; intermittent on the floored (declared in the block)
SCALING = {"FVAL": "registered", "FXC_XS": "registered", "FXC_USD": "registered", "BABF": "registered",
           "DYNT": "registered", "TAUC": "floored", "TME": "floored", "FOMCC": "floored"}


def js(o):
    if isinstance(o, dict):
        return {str(k): js(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [js(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, pd.Timestamp):
        return str(o.date())
    return o


def save(name: str, d: dict) -> None:
    RES.mkdir(parents=True, exist_ok=True)
    (RES / f"{name}.json").write_text(json.dumps(js(d), indent=1))


def save_streams(name: str, d: dict) -> None:
    RES.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(d).to_parquet(RES / f"streams_{name}.parquet")


def seg_stats(s: pd.Series) -> dict:
    return K.by_seg(C.trim(s), 252)


def verdict(st: dict) -> tuple[str, str]:
    """Block rule as REGISTERED: HO 'supports' needs the IS to have passed (intake1.common.verdict_3a does not enforce
    this, although its docstring says so; COMPA applies the registered text)."""
    vi, vh = K.verdict_3a(st)
    if vh == "supports" and vi != "supports":
        vh = "inconclusive"
    return vi, vh


def full(s: pd.Series, extra: dict | None = None) -> dict:
    st = seg_stats(s)
    v = verdict(st)
    out = {"stats": st, "verdict": v, "tier3a": K.tier3a(st),
           "dsr": K.dsr(C.trim(s)[C.trim(s).index < C.CUT], N_DSR, 252)}
    if extra:
        out.update(extra)
    return out


def null_verdict(obs: float, null: np.ndarray) -> dict:
    p = float((null >= obs).mean())
    v = "supports" if p < 0.15 else ("contradicts" if p > 0.85 else "inconclusive")
    return {"obs": obs, "null_mean": float(np.mean(null)), "null_p05": float(np.quantile(null, 0.05)),
            "null_p95": float(np.quantile(null, 0.95)), "p": p, "verdict": v, "draws": int(len(null))}


def nb_verdict(cells: dict) -> dict:
    nb = K.neighbourhood({k: C.trim(v) for k, v in cells.items()}, 252)
    v = "supports" if nb["pass"] else ("contradicts" if nb["share_pos"] < 0.5 else "inconclusive")
    ho = nb["avg"].get("HO", {})
    vh = "inconclusive"
    if ho.get("n", 0) >= 20 and np.isfinite(ho.get("nw_t", np.nan)):
        vh = "supports" if (nb["pass"] and ho["mean"] > 0 and ho["p_one"] < 0.05) else (
            "contradicts" if ho["mean"] < 0 and (1 - ho["p_one"]) < 0.05 else "inconclusive")
    nb["verdict"] = (v, vh)
    return nb


def is_sharpe(s: pd.Series) -> float:
    s = C.trim(s)
    return sharpe(s[s.index < C.CUT].to_numpy(), 252)


def is_mean(s: pd.Series) -> float:
    s = C.trim(s)
    return float(s[s.index < C.CUT].mean())


def yearly(s: pd.Series) -> dict:
    s = C.trim(s)
    g = s.groupby(s.index.year)
    return {int(y): {"ret": float(x.sum()), "sharpe": sharpe(x.to_numpy(), 252)} for y, x in g}


def T0():
    return time.time()


# ====================================================================================================== families
def run_fval() -> None:
    t = T0()
    P = C.panel()
    r = S.fval_streams(P)
    out = {"H-COMPA-01": full(r["primary"], {"gross": seg_stats(r["gross"]), "cost15": seg_stats(r["cost15"]),
                                              "yearly": yearly(r["primary"]), "n_instruments": len(P.codes)})}
    null = S.xs_perm_null(P, r["V"], r["me"], NULL_N["fval"])
    nv = null_verdict(is_sharpe(r["primary"]), null)
    out["H-COMPA-02"] = {**nv, "verdict": (nv["verdict"], "inconclusive")}
    out["H-COMPA-03"] = nb_verdict(r["cells"])
    # H-COMPA-04 correlations (IS, weekly sums, Fisher z one-sided for < 0)
    v11 = v11_stream()
    cor = {}
    for nm, other in (("mom", r["mom"]), ("v11", v11)):
        a = C.trim(r["primary"])
        df = pd.concat({"a": a, "b": other}, axis=1).dropna()
        df = df[df.index < C.CUT].resample("W-SUN").sum()
        df = df[(df != 0).all(axis=1)]
        rho = float(df["a"].corr(df["b"]))
        n = len(df)
        z = math.atanh(rho) * math.sqrt(max(n - 3, 1))
        from scipy.stats import norm
        cor[nm] = {"rho": rho, "weeks": n, "p_neg": float(norm.cdf(z)), "p_pos": float(1 - norm.cdf(z))}
    v4 = ("supports" if all(c["rho"] < 0 and c["p_neg"] < 0.05 for c in cor.values()) else
          "contradicts" if all(c["rho"] > 0 and c["p_pos"] < 0.05 for c in cor.values()) else "inconclusive")
    combo = 0.5 * C.trim(r["primary"]).add(0.5 * C.trim(r["mom"]), fill_value=0)
    out["H-COMPA-04"] = {"corr": cor, "verdict": (v4, "inconclusive"), "mom": seg_stats(r["mom"]),
                         "combo_50_50": seg_stats(combo)}
    save("fval", out)
    save_streams("fval", {"FVAL": r["primary"], "FVAL_mom": r["mom"], **{f"cell_{k}": v for k, v in r["cells"].items()}})
    print("fval done", round(time.time() - t), "s", out["H-COMPA-01"]["verdict"])


def v11_stream() -> pd.Series:
    s = pd.read_parquet(C.ROOT / "data" / "research" / "bookx" / "streams.parquet")
    cols = s.columns.tolist()
    sid = "sid" if "sid" in cols else cols[0]
    s = s[s[sid] == "TRENDSR|FUT|V11_trendonly"]
    dcol = [c for c in cols if c not in (sid,) and "date" in c.lower() or c in ("ts", "day")][0]
    rcol = [c for c in cols if c not in (sid, dcol)][0]
    x = s.set_index(pd.to_datetime(s[dcol]))[rcol].astype(float)
    return x[~x.index.duplicated()].sort_index()


def run_fxc() -> None:
    t = T0()
    P = C.panel()
    r = S.fxc_streams(P)
    out = {"H-COMPA-05": full(r["xs"], {"gross": seg_stats(r["xs_gross"]), "cost15": seg_stats(r["xs_cost15"]),
                                         "yearly": yearly(r["xs"])}),
           "H-COMPA-06": full(r["usd"], {"gross": seg_stats(r["usd_gross"]), "cost15": seg_stats(r["usd_cost15"]),
                                          "yearly": yearly(r["usd"]),
                                          "share_long_usd_short": float((np.sign(r["X"].mean(axis=1)) > 0).mean())})}
    nl = S.fxc_nulls(P, r["X"], r["me"], NULL_N["fxc"])
    a = null_verdict(is_sharpe(r["xs"]), nl["xs"])
    b = null_verdict(is_sharpe(r["usd"]), nl["usd"])
    v = "supports" if (a["p"] < 0.15 and b["p"] < 0.15) else ("contradicts" if (a["p"] > 0.85 and b["p"] > 0.85) else "inconclusive")
    out["H-COMPA-07"] = {"xs": a, "usd": b, "verdict": (v, "inconclusive")}
    out["H-COMPA-08"] = nb_verdict(r["cells"])
    out["carry_latest"] = r["X"].tail(3).round(3).to_dict()
    save("fxc", out)
    save_streams("fxc", {"FXC_XS": r["xs"], "FXC_USD": r["usd"], **{f"cell_{k}": v for k, v in r["cells"].items()}})
    print("fxc done", round(time.time() - t), "s", out["H-COMPA-05"]["verdict"], out["H-COMPA-06"]["verdict"])


def run_babf() -> None:
    t = T0()
    P = C.panel()
    r = S.babf_streams(P)
    out = {"H-COMPA-09": full(r["primary"], {"gross": seg_stats(r["gross"]), "cost15": seg_stats(r["cost15"]),
                                              "yearly": yearly(r["primary"])})}
    null = S.babf_null(P, r["B"], r["me"], NULL_N["babf"])
    nv = null_verdict(is_sharpe(r["primary"]), null)
    out["H-COMPA-10"] = {**nv, "verdict": (nv["verdict"], "inconclusive")}
    out["H-COMPA-11"] = nb_verdict(r["cells"])
    save("babf", out)
    save_streams("babf", {"BABF": r["primary"], **{f"cell_{k}": v for k, v in r["cells"].items()}})
    print("babf done", round(time.time() - t), "s", out["H-COMPA-09"]["verdict"])


def run_tauc() -> None:
    t = T0()
    P = C.sub(C.panel(), S.BONDS)
    r = S.tauc_streams(P)
    out = {"H-COMPA-12": full(r["primary"], {"gross": seg_stats(r["gross"]), "cost15": seg_stats(r["cost15"]),
                                              "yearly": yearly(r["primary"]), "pre_only": seg_stats(r["pre_only"]),
                                              "post_only": seg_stats(r["post_only"]), "nogate": seg_stats(r["nogate"]),
                                              "n_auctions": r["n_auctions"], "end": r["end"],
                                              "post_2011": K.stats(C.trim(r["primary"])[(C.trim(r["primary"]).index >= "2011-07-01") & (C.trim(r["primary"]).index < C.CUT)], 252)})}
    null = S.tauc_null(P, r["A"], r["end"], NULL_N["tauc"])
    nv = null_verdict(is_mean(r["primary"]), null)
    out["H-COMPA-13"] = {**nv, "verdict": (nv["verdict"], "inconclusive")}
    out["H-COMPA-14"] = nb_verdict(r["cells"])
    st = seg_stats(r["ex_monthend"])
    out["H-COMPA-15"] = {"stats": st, "verdict": (K.verdict_3a(st)[0], "inconclusive")}
    save("tauc", out)
    save_streams("tauc", {"TAUC": r["primary"], "TAUC_exme": r["ex_monthend"], **{f"cell_{k}": v for k, v in r["cells"].items()}})
    print("tauc done", round(time.time() - t), "s", out["H-COMPA-12"]["verdict"])


def run_tme() -> None:
    t = T0()
    P = C.sub(C.panel(), ["ZF", "ZN", "ZB"])
    r = S.tme_streams(P)
    out = {"H-COMPA-16": full(r["primary"], {"gross": seg_stats(r["gross"]), "cost15": seg_stats(r["cost15"]),
                                              "yearly": yearly(r["primary"]),
                                              "post_2019": K.stats(C.trim(r["primary"])[(C.trim(r["primary"]).index >= "2019-01-01") & (C.trim(r["primary"]).index < C.CUT)], 252)})}
    null = S.tme_null(P, NULL_N["tme"])
    nv = null_verdict(is_mean(r["primary"]), null)
    out["H-COMPA-17"] = {**nv, "verdict": (nv["verdict"], "inconclusive")}
    out["H-COMPA-18"] = nb_verdict(r["cells"])
    mef = pd.read_parquet(C.ROOT / "data" / "research" / "intake1" / "res" / "streams_others.parquet")["mef"]
    mef.index = pd.to_datetime(mef.index)
    tauc = pd.read_parquet(RES / "streams_tauc.parquet")["TAUC"] if (RES / "streams_tauc.parquet").exists() else None
    cr = {"mef_daily": float(pd.concat([C.trim(r["primary"]), mef], axis=1).dropna().corr().iloc[0, 1])}
    if tauc is not None:
        cr["tauc_daily"] = float(pd.concat([C.trim(r["primary"]), tauc], axis=1).dropna().corr().iloc[0, 1])
    out["H-COMPA-16"]["corr"] = cr
    save("tme", out)
    save_streams("tme", {"TME": r["primary"], **{f"cell_{k}": v for k, v in r["cells"].items()}})
    print("tme done", round(time.time() - t), "s", out["H-COMPA-16"]["verdict"])


def run_fomcc() -> None:
    t = T0()
    P = C.panel()
    r = S.fomcc_streams(P)
    out = {"H-COMPA-19": full(r["primary"], {"gross": seg_stats(r["gross"]), "cost15": seg_stats(r["cost15"]),
                                              "yearly": yearly(r["primary"]), "even_only": seg_stats(r["even_only"]),
                                              "buy_hold": seg_stats(r["bh"])})}
    null = S.fomcc_null(r["P"], NULL_N["fomcc"])
    nv = null_verdict(is_mean(r["primary"]), null)
    out["H-COMPA-20"] = {**nv, "verdict": (nv["verdict"], "inconclusive")}
    out["H-COMPA-21"] = nb_verdict(r["cells"])
    save("fomcc", out)
    save_streams("fomcc", {"FOMCC": r["primary"], "FOMCC_even_only": r["even_only"],
                           **{f"cell_{k}": v for k, v in r["cells"].items()}})
    print("fomcc done", round(time.time() - t), "s", out["H-COMPA-19"]["verdict"])


def run_dynt() -> None:
    t = T0()
    P = C.panel()
    r = S.dynt_streams(P)
    d, s = C.trim(r["dyn"]), r["sta"]
    s = s.reindex(d.index).fillna(0.0)
    diff = (d - s)
    out = {"H-COMPA-22": full(r["dyn"], {"gross": seg_stats(r["dyn_gross"]), "cost15": seg_stats(r["dyn_cost15"]),
                                          "yearly": yearly(r["dyn"]), "static": seg_stats(s),
                                          "static_yearly": yearly(s), "cost_per_day_dyn": r["turnover_dyn"],
                                          "cost_per_day_sta": r["turnover_sta"]})}
    # paired Sharpe difference bootstrap (IS)
    a = pd.concat({"d": d, "s": s}, axis=1)
    ai = a[a.index < C.CUT].to_numpy()
    rng = np.random.default_rng(C.SEED)
    obs = sharpe(ai[:, 0], 252) - sharpe(ai[:, 1], 252)
    bs = np.array([sharpe(ai[ix, 0], 252) - sharpe(ai[ix, 1], 252) for ix in (_sb_index(len(ai), 20.0, rng) for _ in range(2000))])
    ah = a[a.index >= C.CUT].to_numpy()
    st = seg_stats(diff)
    out["H-COMPA-23"] = {"stats": st, "verdict": verdict(st), "sharpe_diff_IS": obs, "p_diff_le0": float((bs <= 0).mean()),
                         "sharpe_diff_HO": (sharpe(ah[:, 0], 252) - sharpe(ah[:, 1], 252)) if len(ah) > 20 else None,
                         "corr_dyn_v11": float(pd.concat([d, v11_stream()], axis=1).dropna().corr().iloc[0, 1]),
                         "corr_sta_v11": float(pd.concat([s, v11_stream()], axis=1).dropna().corr().iloc[0, 1])}
    null = S.dynt_null(P, r["Rm"], r["me"], NULL_N["dynt"])
    nv = null_verdict(obs, null)
    out["H-COMPA-24"] = {**nv, "verdict": (nv["verdict"], "inconclusive")}
    out["H-COMPA-25"] = nb_verdict(r["cells"])
    save("dynt", out)
    save_streams("dynt", {"DYNT": r["dyn"], "DYNT_static": r["sta"], "DYNT_diff": r["dyn"] - r["sta"],
                          **{f"cell_{k}": v for k, v in r["cells"].items()}})
    print("dynt done", round(time.time() - t), "s", out["H-COMPA-22"]["verdict"], out["H-COMPA-23"]["verdict"])


# ====================================================================================================== marginal
def scaled(c: pd.Series, floored: bool) -> pd.Series:
    sd = c.rolling(120, min_periods=60).std().shift(1)
    if floored:
        sd = np.maximum(sd, sd.expanding(min_periods=60).median().shift(1))
    return (c * (0.10 / math.sqrt(365)) / sd).replace([np.inf, -np.inf], np.nan)


def tail_extras(cand: pd.Series, floored: bool, book: pd.Series) -> dict:
    c = K.to_calendar(C.trim(cand))
    cz = scaled(c, floored)
    df = pd.concat({"book": book, "cz": cz}, axis=1).dropna()
    df["B1"] = df["book"] + df["cz"] / math.sqrt(3)
    w = df.resample("W-SUN").sum()
    thr = w["book"].quantile(0.10)
    tl = w[w["book"] <= thr]

    def cvar(x):
        q = np.quantile(x, 0.05)
        return float(x[x <= q].mean())

    def mdd(r):
        eq = (1 + r).cumprod()
        return float((eq / eq.cummax() - 1).min())
    return {"tail_corr_worst_decile_weeks": float(tl["cz"].corr(tl["book"])) if len(tl) > 5 else None,
            "cand_mean_in_worst_book_weeks": float(tl["cz"].mean()), "worst_weeks": int(len(tl)),
            "cvar95_book": cvar(df["book"].to_numpy()), "cvar95_B1": cvar(df["B1"].to_numpy()),
            "maxdd_book": mdd(df["book"]), "maxdd_B1": mdd(df["B1"]),
            "corr_weekly": float(w["cz"].corr(w["book"]))}


def run_marginal() -> None:
    t = T0()
    st = {}
    for fam, cols in (("fval", ["FVAL"]), ("fxc", ["FXC_XS", "FXC_USD"]), ("babf", ["BABF"]), ("tauc", ["TAUC"]),
                      ("tme", ["TME"]), ("fomcc", ["FOMCC"]), ("dynt", ["DYNT", "DYNT_static", "DYNT_diff"])):
        f = RES / f"streams_{fam}.parquet"
        if f.exists():
            d = pd.read_parquet(f)
            for c in cols:
                st[c] = d[c]
    book = K.book_v1b()["book"]
    out = {}
    for nm, s in st.items():
        key = nm if nm in SCALING else ("DYNT" if nm.startswith("DYNT") else nm)
        mode = SCALING.get(key, "registered")
        m = K.marginal(C.trim(s), nm)
        m["decisive_scaling"] = mode
        if mode == "registered":
            gain, p = m.get("dSharpe"), m.get("p_gain_le0")
        else:
            gain, p = m.get("floored", {}).get("dSharpe"), m.get("floored", {}).get("p_gain_le0")
        m["earns_place"] = bool(gain is not None and gain > 0 and p is not None and p < 0.15 and (m.get("dSharpe_gated") or 0) > 0)
        m["tail"] = tail_extras(s, mode == "floored", book)
        out[nm] = m
    # information: over Book v1b + MEF (registered ex-ante scaling of MEF at 1/sqrt(3))
    mef = pd.read_parquet(C.ROOT / "data" / "research" / "intake1" / "res" / "streams_others.parquet")["mef"]
    mef.index = pd.to_datetime(mef.index)
    orig = K.book_v1b
    b = orig()
    mz = scaled(K.to_calendar(mef.dropna()), False).reindex(b.index)
    b2 = b.copy()
    b2["book"] = b["book"] + (mz.fillna(0.0) / math.sqrt(3))
    K.book_v1b = lambda: b2
    try:
        out["_over_book_plus_mef"] = {nm: {k: K.marginal(C.trim(s), nm).get(k) for k in ("dSharpe", "p_gain_le0", "dSharpe_gated", "IS_dSharpe", "HO_dSharpe")}
                                      | {"floored": K.marginal(C.trim(s), nm).get("floored", {}).get("dSharpe")}
                                      for nm, s in st.items() if nm in SCALING}
    finally:
        K.book_v1b = orig
    # joint (information): Book v1b + every primary that earns a place, each at 1/sqrt(3) / sqrt(k)
    win = [nm for nm, m in out.items() if not nm.startswith("_") and nm in SCALING and m.get("earns_place")]
    if win:
        bj = b["book"].copy()
        for nm in win:
            fl = SCALING[nm] == "floored"
            bj = bj.add(scaled(K.to_calendar(C.trim(st[nm])), fl).reindex(bj.index).fillna(0.0) / math.sqrt(3) / math.sqrt(len(win)), fill_value=0)
        first = min(C.trim(st[nm]).index[0] for nm in win)
        bb = b["book"][b.index >= first]
        bj = bj[bj.index >= first]
        out["_joint"] = {"members": win, "sharpe_book": sharpe(bb.to_numpy()), "sharpe_joint": sharpe(bj.to_numpy()),
                         "IS": [sharpe(bb[bb.index < C.CUT].to_numpy()), sharpe(bj[bj.index < C.CUT].to_numpy())],
                         "HO": [sharpe(bb[bb.index >= C.CUT].to_numpy()), sharpe(bj[bj.index >= C.CUT].to_numpy())]}
    save("marginal", out)
    print("marginal done", round(time.time() - t), "s", {k: v.get("earns_place") for k, v in out.items() if not k.startswith("_")})


def main() -> None:
    fams = sys.argv[1:] or ["fval", "fxc", "babf", "tauc", "tme", "fomcc", "dynt", "marginal"]
    fn = {"fval": run_fval, "fxc": run_fxc, "babf": run_babf, "tauc": run_tauc, "tme": run_tme, "fomcc": run_fomcc,
          "dynt": run_dynt, "marginal": run_marginal}
    for f in fams:
        fn[f]()


if __name__ == "__main__":
    main()
