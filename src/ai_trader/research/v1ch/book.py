"""V1CH books: the v1c analog under point-in-time coin rules, random sets and walk-forward FUT streams; the de-biased
expectation (D-V1CH-1 .. -4, registered 7653dfc).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/ops/governor.py run --mb 1800 --slots light --threads 1 --name v1ch_book -- \
        .venv/Scripts/python.exe -W ignore -m ai_trader.research.v1ch.book        # -> data/research/v1ch/book.json, books.parquet, rand.npz
"""

from __future__ import annotations

import json
import time
from datetime import UTC, datetime

import numpy as np
import pandas as pd

from ai_trader.research.v1ch import common as V
from ai_trader.research.v1ch import futures as FU
from ai_trader.research.v1ch import select as SE

N_RAND, N_RAND_H = 500, 200
FUTS = ("V11", "WF13", "WF9", "DSR13")


def load():
    S = pd.read_parquet(V.OUT / "coin_streams.parquet")
    med = pd.read_parquet(V.OUT / "coin_med.parquet")
    meta = json.loads((V.OUT / "coin_meta.json").read_text(encoding="utf-8"))
    return S, med, meta


def official() -> dict[str, pd.Series]:
    from ai_trader.research.bookv1 import v1c as VC

    return {"v1cP": VC.books("v1bP")["v1c"], "v1c": VC.books("v1b")["v1c"]}


def seg_stats(x: pd.Series) -> dict:
    return {"IS": V.summary(V.seg(x, V.IS0, V.CUT - pd.Timedelta(days=1))), "HO": V.summary(V.seg(x, V.CUT, V.END))}


def run() -> dict:
    t0 = time.time()
    S, med, meta = load()
    idx = S.index
    Vc = V.vol_scale_daily(S)
    fu = FU.run(V.END)
    from ai_trader.research.bookx import streams as ST

    W, _m = ST.load()
    bx = W[V.FUT].dropna()
    v11 = fu["streams"]["V11"]
    common_ix = bx.index.intersection(v11.index)
    recon_fut = {"max_abs_diff": float((bx.loc[common_ix] - v11.loc[common_ix]).abs().max()), "n": len(common_ix)}
    vf = {k: V.vol_scale_daily(s.to_frame(k))[k] for k, s in fu["streams"].items()}
    off = official()
    res = {"ts": datetime.now(UTC).isoformat(timespec="seconds"), "segments": {"IS": [str(V.IS0.date()), str((V.CUT - pd.Timedelta(days=1)).date())],
                                                                              "HO": [str(V.CUT.date()), str(V.END.date())]},
           "futures": fu["info"], "recon_fut_stream": recon_fut, "coins": meta["n_coins"]}
    res["official"] = {k: {**seg_stats(v), "IS_2021": V.summary(V.seg(v, V.OFF0, V.CUT - pd.Timedelta(days=1)))} for k, v in off.items()}
    # ------------------------------------------------------------------ rule sets
    fb = meta["first_bar_day"]
    sets = {"SIX": None, "LIQ6-H": SE.liq_sets(med), "LIQ6-H-AGE": SE.liq_sets(med, first_bar=fb, min_age=365),
            "LIQ6-Y": SE.liq_sets(med, SE.YEAR), "PERF6-H": SE.perf_sets(med, S)}
    masks = {k: (SE.six_mask(idx, S.columns) if v is None else SE.mask(idx, S.columns, v)) for k, v in sets.items()}
    books = {}
    for rk, A in masks.items():
        for fk in FUTS:
            books[f"{rk}|{fk}"] = V.compose_analog(Vc, A, vf[fk])
    res["rules"] = {}
    for rk, st in sets.items():
        d = {"books": {fk: seg_stats(books[f"{rk}|{fk}"]) for fk in FUTS}}
        if st is not None:
            d["sets"] = {str(k.date()): v for k, v in st.items()}
            d["overlap_with_six"] = {str(k.date()): len(set(v) & set(V.COINS6)) for k, v in st.items()}
            d["switches"] = SE.switches(st)
        res["rules"][rk] = d
    # current (2027-H1) LIQ6-H set with data through the panel edge
    cur = SE.eligible_at(med, V.END + pd.Timedelta(days=1)).sort_values(ascending=False, kind="mergesort")
    res["liq6_2027H1"] = {"set": list(cur.index[:6]), "overlap_with_six": len(set(cur.index[:6]) & set(V.COINS6)),
                          "top12": {k: float(v) for k, v in cur.iloc[:12].items()}}
    # reconciliation of the analog to the official v1cP
    o = off["v1cP"]
    a6 = books["SIX|V11"]
    j = o.loc[V.IS0:V.CUT - pd.Timedelta(days=1)].index
    res["recon_analog"] = {"corr_IS": float(np.corrcoef(o.reindex(j).fillna(0), a6.reindex(j).fillna(0))[0, 1]),
                           "corr_HO": float(np.corrcoef(o.loc[V.CUT:V.END].fillna(0), a6.loc[V.CUT:V.END].fillna(0))[0, 1])}
    # p95 182-day DD (IS 2022-01 .. 2026-06) for the main books
    from ai_trader.research.bookv1 import spec as SP

    res["dd_p95_182d_IS"] = {k: SP.dd_p95(x.loc[V.IS0:V.CUT - pd.Timedelta(days=1)].fillna(0.0))
                             for k, x in (("official_v1cP", o), ("SIX|V11", a6), ("LIQ6-H|WF13", books["LIQ6-H|WF13"]), ("LIQ6-H|V11", books["LIQ6-H|V11"]))}
    print("rules done", round(time.time() - t0), flush=True)
    # ------------------------------------------------------------------ random sets
    rng = np.random.default_rng(V.SEED)
    rand = {f"{tag}|{fk}": [] for tag in ("Y", "H") for fk in ("V11", "WF13")}
    for i in range(N_RAND + N_RAND_H):
        tag = "Y" if i < N_RAND else "H"
        st = SE.random_sets(med, rng, SE.YEAR if tag == "Y" else SE.HALF)
        A = SE.mask(idx, S.columns, st)
        for fk in ("V11", "WF13"):
            b = V.compose_analog(Vc, A, vf[fk])
            rand[f"{tag}|{fk}"].append((V.sharpe(V.seg(b, V.IS0, V.CUT - pd.Timedelta(days=1))), V.sharpe(V.seg(b, V.CUT, V.END))))
        if i % 100 == 0:
            print("rand", i, round(time.time() - t0), flush=True)
    rand = {k: np.array(v) for k, v in rand.items()}
    np.savez_compressed(V.OUT / "rand.npz", **{k.replace("|", "__"): v for k, v in rand.items()})
    # ------------------------------------------------------------------ de-biasing (IS)
    is_ = lambda x: V.seg(x, V.IS0, V.CUT - pd.Timedelta(days=1))
    S_off = V.sharpe(is_(o))
    A6 = {fk: V.sharpe(is_(books[f"SIX|{fk}"])) for fk in FUTS}
    deb = {"S_off_v1cP_IS2022": S_off, "S_off_v1c_IS2021": res["official"]["v1c"]["IS_2021"]["sharpe"],
           "S_off_v1cP_IS2021": res["official"]["v1cP"]["IS_2021"]["sharpe"], "A_six": A6, "by_rule": {}}
    n = len(is_(o))
    bidx = V.sb_idx(n)
    b_off = V.boot_sharpes(is_(o), bidx)
    b_six = {fk: V.boot_sharpes(is_(books[f"SIX|{fk}"]), bidx) for fk in ("V11",)}
    for rk in ("LIQ6-H", "LIQ6-H-AGE", "LIQ6-Y", "PERF6-H"):
        for fk in ("V11", "WF13", "WF9", "DSR13"):
            ar = V.sharpe(is_(books[f"{rk}|{fk}"]))
            dl = A6["V11"] - ar
            sd = S_off - dl
            e = {"A_rule": ar, "delta": dl, "S_d": sd, "ratio": S_off * ar / A6["V11"], "hindsight_share": dl / S_off}
            if rk == "LIQ6-H" or fk == "WF13":
                bs = b_off - (b_six["V11"] - V.boot_sharpes(is_(books[f"{rk}|{fk}"]), bidx))
                e["S_d_boot"] = V.q(bs)
                e["S_d_boot_sd"] = float(np.nanstd(bs, ddof=1))
                e["delta_boot"] = V.q(b_six["V11"] - V.boot_sharpes(is_(books[f"{rk}|{fk}"]), bidx))
                if rk == "LIQ6-H" and fk == "WF13":
                    np.save(V.OUT / "S_d_boot_primary.npy", bs)
            deb["by_rule"][f"{rk}|{fk}"] = e
    # decomposition for the primary
    a_c = V.sharpe(is_(books["LIQ6-H|V11"]))
    a_f = A6["WF13"]
    a_cf = V.sharpe(is_(books["LIQ6-H|WF13"]))
    deb["decomposition_primary"] = {"delta_crypto": A6["V11"] - a_c, "delta_fut": A6["V11"] - a_f, "delta_total": A6["V11"] - a_cf,
                                    "interaction": (A6["V11"] - a_cf) - (A6["V11"] - a_c) - (A6["V11"] - a_f)}
    deb["delta_fut_by_stream"] = {fk: A6["V11"] - A6[fk] for fk in FUTS}
    # random-set de-biased distributions
    deb["random"] = {}
    for k, arr in rand.items():
        fk = k.split("|")[1]
        sd = S_off - (A6["V11"] - arr[:, 0])
        deb["random"][k] = {"IS_sharpe": V.q(arr[:, 0]), "IS_mean": float(np.nanmean(arr[:, 0])), "IS_sd": float(np.nanstd(arr[:, 0], ddof=1)),
                            "HO_mean": float(np.nanmean(arr[:, 1])), "HO_q": V.q(arr[:, 1]),
                            "pct_SIX": float(np.mean(arr[:, 0] <= A6[fk])), "pct_LIQ6H": float(np.mean(arr[:, 0] <= V.sharpe(is_(books[f"LIQ6-H|{fk}"])))),
                            "S_d": V.q(sd), "S_d_mean": float(np.nanmean(sd)), "hindsight_share_mean": float(np.nanmean(S_off - sd) / S_off)}
    prim = deb["by_rule"]["LIQ6-H|WF13"]
    deb["primary"] = {"S_d": prim["S_d"], "interval80": [prim["S_d_boot"]["p10"], prim["S_d_boot"]["p90"]],
                      "interval90": [prim["S_d_boot"]["p05"], prim["S_d_boot"]["p95"]], "ratio": prim["ratio"], "hindsight_share_S_off": prim["hindsight_share"],
                      "hindsight_share_of_1.40": prim["delta"] / deb["S_off_v1c_IS2021"], "debiased_1.40": deb["S_off_v1c_IS2021"] - prim["delta"],
                      "rule_range_S_d": [min(e["S_d"] for k, e in deb["by_rule"].items() if k.endswith("|WF13")),
                                         max(e["S_d"] for k, e in deb["by_rule"].items() if k.endswith("|WF13"))],
                      "random_mean_S_d": deb["random"]["Y|WF13"]["S_d_mean"]}
    res["debias"] = deb
    res["elapsed_s"] = round(time.time() - t0)
    (V.OUT / "book.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    pd.DataFrame({"official_v1cP": o.reindex(idx), "official_v1c": off["v1c"].reindex(idx), **books}).to_parquet(V.OUT / "books.parquet")
    return res


if __name__ == "__main__":
    r = run()
    print(json.dumps({"recon": r["recon_analog"], "recon_fut": r["recon_fut_stream"], "primary": r["debias"]["primary"],
                      "decomp": r["debias"]["decomposition_primary"], "A_six": r["debias"]["A_six"], "S_off": r["debias"]["S_off_v1cP_IS2022"],
                      "rand": {k: (v["IS_mean"], v["pct_SIX"], v["S_d_mean"]) for k, v in r["debias"]["random"].items()},
                      "liq6_2027H1": r["liq6_2027H1"], "elapsed": r["elapsed_s"]}, indent=1, default=float))
