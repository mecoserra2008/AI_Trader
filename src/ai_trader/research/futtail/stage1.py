"""FUTTAIL Stage 1 (block FUTTAIL, registered 11dea6d): the structural candidates S1 (correlation-cluster cap inside V11),
S2 (cross-class correlation sleeve-share cap on v1c's FUT stream) and S3 (class cap inside V11), each run ONLY if the
D-FUTTAIL-G gate in stage0.json passed it, with the timing-matched uniform-cut placebo P-UNI, the random-date placebo
P-RAND, the plain mean-matched cut, the section-3a walk-forward gate, the TRADE-OFF RULE at sleeve and book level and the
DSR of the walk-forward increment.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/ops/governor.py run --mb 1400 --slots light --threads 1 --name futtail_s1 -- \
        .venv/Scripts/python.exe -W ignore -m ai_trader.research.futtail.stage1      # after stage0 -> data/research/futtail/stage1.json
"""

from __future__ import annotations

import json
import time
from datetime import UTC, datetime

import numpy as np
import pandas as pd

from ai_trader.research.futtail import common as C
from ai_trader.research.futtail import engine as EN

N_RAND_ENGINE, N_RAND_S2, MIN_SHIFT = 200, 1000, 252
NB_S1 = {"cut0.4": dict(cut=0.4), "cut0.6": dict(cut=0.6), "win126": dict(win=126), "win504": dict(win=504)}
NB_S2 = {"p70": (0.70, 0.5), "p90": (0.90, 0.5), "p80g0": (0.80, 0.0)}
K_FUTTAIL = 10


def seg(x: pd.Series, lo, hi) -> np.ndarray:
    return x.loc[lo:hi].fillna(0.0).to_numpy()


def point(x: np.ndarray, y: np.ndarray, ppy: float) -> dict:
    from ai_trader.research.volmon import sizing as Z

    return {"dSR": C.sharpe(x, ppy) - C.sharpe(y, ppy), "dES5": Z.es(x, 0.05) - Z.es(y, 0.05)}


def gate_years(cand: pd.Series, base: pd.Series, years=range(2021, 2027)) -> dict[int, bool]:
    out = {}
    for y in years:
        p = point(seg(cand, C.S_IS0, pd.Timestamp(f"{y - 1}-12-31")), seg(base, C.S_IS0, pd.Timestamp(f"{y - 1}-12-31")), 252.0)
        out[y] = bool(p["dSR"] > 0 or (p["dES5"] < 0 and p["dSR"] >= C.SR_FLOOR))
    return out


def splice(cand: pd.Series, base: pd.Series, act: dict[int, bool]) -> pd.Series:
    j = pd.concat([cand.rename("c"), base.rename("b")], axis=1)
    on = np.array([act.get(d.year, False) for d in j.index])
    return pd.Series(np.where(on, j["c"].fillna(0.0), j["b"].fillna(0.0)), index=j.index)


class Ctx:
    def __init__(self):
        t0 = time.time()
        self.pre, self.meta, self.cls = C.setup()
        self.off = EN.simulate(self.pre)
        self.v11 = self.off["net"]
        self.W, self.V, _m, self.comp, _rc = C.load_book()
        self.v1c = self.comp["v1c"]
        self.T = len(self.pre.dates)
        isd = (self.pre.dates >= C.S_IS0) & (self.pre.dates <= C.S_IS1)
        self.c_bar = float(self.off["cost"][isd].sum() / self.off["traded_notional"][isd].sum())
        self.idx = {}
        for nm, s, lo, hi, ppy in (("S_IS", self.v11, C.S_IS0, C.S_IS1, 252), ("S_HO", self.v11, C.S_HO0, C.S_HO1, 252),
                                   ("B_IS", self.v1c, C.B_IS0, C.B_IS1, 365), ("B_HO", self.v1c, C.B_HO0, C.B_HO1, 365)):
            self.idx[nm] = C.sb_idx(len(s.loc[lo:hi]), C.REPS, C.BLOCK, C.SEED)
        self.sw = pd.read_parquet(C.OUT / "weeks_sleeve.parquet")
        self.vw = pd.read_parquet(C.OUT / "weeks_v1c.parquet")
        print("ctx", round(time.time() - t0), "c_bar", self.c_bar, flush=True)

    def book(self, stream: pd.Series) -> pd.Series:
        return C.book_with_fut(self.W, self.V, stream)["v1c"]

    def compare(self, x: pd.Series, y: pd.Series, level: str) -> tuple[dict, dict]:
        lo_is, hi_is, lo_ho, hi_ho, ppy = ((C.S_IS0, C.S_IS1, C.S_HO0, C.S_HO1, 252.0) if level == "S" else (C.B_IS0, C.B_IS1, C.B_HO0, C.B_HO1, 365.0))
        xi, yi = seg(x.reindex(y.index), lo_is, hi_is), seg(y, lo_is, hi_is)
        xh, yh = seg(x.reindex(y.index), lo_ho, hi_ho), seg(y, lo_ho, hi_ho)
        return C.paired_cmp(xi, yi, self.idx[f"{level}_IS"], ppy), C.paired_cmp(xh, yh, self.idx[f"{level}_HO"], ppy)

    def is_point(self, x: pd.Series, y: pd.Series, level: str) -> dict:
        lo, hi, ppy = (C.S_IS0, C.S_IS1, 252.0) if level == "S" else (C.B_IS0, C.B_IS1, 365.0)
        return point(seg(x.reindex(y.index), lo, hi), seg(y, lo, hi), ppy)

    def bad_saved(self, x: pd.Series, y: pd.Series, level: str) -> dict:
        from ai_trader.research.sqzh import common as SQ

        if level == "S":
            w = self.sw
            d = (x.reindex(y.index).fillna(0.0) - y.fillna(0.0)).loc[C.S_IS0:C.S_HO1]
            wk = d.groupby(C.week_start(d.index)).sum().reindex(w.index)
        else:
            w = self.vw
            d = (x.reindex(y.index).fillna(0.0) - y.fillna(0.0))
            wk = SQ.weekly(d.loc[SQ.IS0:SQ.END]).reindex(w.index)
        out = {}
        for s in ("IS", "HO"):
            m = w.seg == s
            out[s] = {"bad_mean_increment": float(wk[m & w["bad"]].mean()), "other_mean_increment": float(wk[m & ~w["bad"]].mean()),
                      "bad_sum_increment": float(wk[m & w["bad"]].sum()), "bad_sum_base": float(w.loc[m & w["bad"], "v" if level == "S" else "v1c"].sum())}
        return out


def evaluate(ctx: Ctx, name: str, cand_s: pd.Series, uni_s: pd.Series, rand_s: list[pd.Series], cand_b: pd.Series, uni_b: pd.Series,
             rand_b: list[pd.Series]) -> dict:
    """Sleeve and book trade-off verdicts for one candidate given its always-on sleeve, P-UNI and P-RAND sleeves, and the
    walk-forward books."""
    out = {}
    for level, x, u, rs, base in (("S", cand_s, uni_s, rand_s, ctx.v11), ("B", cand_b, uni_b, rand_b, ctx.v1c)):
        cis, cho = ctx.compare(x, base, level)
        uis, _uho = ctx.compare(u, base, level)
        lo, hi = (C.S_IS0, C.S_IS1) if level == "S" else (C.B_IS0, C.B_IS1)
        cut = C.size_cut(seg(x.reindex(base.index), lo, hi), seg(base, lo, hi))
        pr = [ctx.is_point(r, base, level) for r in rs]
        dsr_r = np.array([p["dSR"] for p in pr])
        des_r = np.array([p["dES5"] for p in pr])
        prand_sr = float(np.mean(dsr_r >= cis["dSR"])) if len(pr) else 1.0
        prand_es = float(np.mean(des_r <= cis["dES5"])) if len(pr) else 1.0
        v = C.tradeoff(cis, cho, uis, cut, prand_sr, prand_es)
        out[level] = {"IS": cis, "HO": cho, "P_UNI_IS": {"dSR": uis["dSR"], "dES5": uis["dES5"], "dMDD": uis["dMDD"], "x": uis["x"]}, "plain_cut_IS": cut,
                      "P_RAND": {"n": len(pr), "p_sr": prand_sr, "p_es": prand_es, "dSR_q": [float(np.quantile(dsr_r, q)) for q in (0.05, 0.5, 0.95)] if len(pr) else None,
                                 "dES5_q": [float(np.quantile(des_r, q)) for q in (0.05, 0.5, 0.95)] if len(pr) else None},
                      "bad_weeks": ctx.bad_saved(x, base, level), **v}
        print(name, level, v["verdict"], round(cis["dSR"], 4), round(cis["dES5"] * 1e4, 2), "HO", round(cho["dSR"], 4), flush=True)
    return out


def dsr_inc(x: pd.Series, y: pd.Series, sr_list: list[float], n: int) -> dict:
    from ai_trader.research.metals import book as MB

    d = seg(x.reindex(y.index), C.B_IS0, C.B_IS1) - seg(y, C.B_IS0, C.B_IS1)
    if np.std(d) == 0 or len(sr_list) < 2:
        return {"dsr": None, "n_trials": n}
    return MB.dsr(d, sr_list, n, 365.0)


def cap_candidate(ctx: Ctx, name: str, kind: str, G: C.Groups, rng: np.random.Generator, nb: dict | None) -> dict:
    t0 = time.time()
    r = EN.simulate(ctx.pre, scale_fn=G.cap_fn(kind))
    cand = r["net"]
    phi = r["phi"]
    uni = EN.simulate(ctx.pre, phi=phi)["net"]
    act = gate_years(cand, ctx.v11)
    wf_b = ctx.book(splice(cand, ctx.v11, act))
    uni_b = ctx.book(splice(uni, ctx.v11, act))
    al_b = ctx.book(cand)
    print(name, "core runs", round(time.time() - t0), "gate", act, flush=True)
    rand_s, rand_b = [], []
    for i in range(N_RAND_ENGINE):
        sh = int(rng.integers(MIN_SHIFT, ctx.T - MIN_SHIFT))
        rr = EN.simulate(ctx.pre, phi=np.roll(phi, sh))["net"]
        rand_s.append(rr)
        rand_b.append(ctx.book(splice(rr, ctx.v11, act)))
        if i % 25 == 0:
            print(name, "rand", i, round(time.time() - t0), flush=True)
    res = evaluate(ctx, name, cand, uni, rand_s, wf_b, uni_b, rand_b)
    isd = (ctx.pre.dates >= C.S_IS0) & (ctx.pre.dates <= C.S_IS1)
    res["info"] = {"gate_years": {str(k): v for k, v in act.items()}, "phi_IS_mean": float(phi[isd].mean()), "phi_IS_p05": float(np.quantile(phi[isd], 0.05)),
                   "traded_notional_ratio_IS": float(r["traded_notional"][isd].sum() / ctx.off["traded_notional"][isd].sum()),
                   "always_on_book": {k: v for k, v in zip(("IS", "HO"), ctx.compare(al_b, ctx.v1c, "B"))},
                   "sleeve_per_year_dSR": {str(y): C.sharpe(cand.loc[str(y)]) - C.sharpe(ctx.v11.loc[str(y)]) for y in range(2005, 2027)}}
    nbr = {}
    if nb:
        for k, kw in nb.items():
            G2 = C.Groups(ctx.pre, ctx.cls, **kw)
            c2 = EN.simulate(ctx.pre, scale_fn=G2.cap_fn(kind))["net"]
            a2 = gate_years(c2, ctx.v11)
            b2 = ctx.book(splice(c2, ctx.v11, a2))
            s_is, s_ho = ctx.compare(c2, ctx.v11, "S")
            b_is, b_ho = ctx.compare(b2, ctx.v1c, "B")
            nbr[k] = {"sleeve": {"IS": {kk: s_is[kk] for kk in ("dSR", "dES5", "dMDD", "p_sr_le0", "p_es_ge0")}, "HO": {kk: s_ho[kk] for kk in ("dSR", "dES5")}},
                      "book_wf": {"IS": {kk: b_is[kk] for kk in ("dSR", "dES5", "dMDD", "p_sr_le0", "p_es_ge0")}, "HO": {kk: b_ho[kk] for kk in ("dSR", "dES5")}},
                      "gate_years": {str(a): v for a, v in a2.items()}, "_book": b2}
    res["neighbourhood"] = nbr
    res["_wf_book"] = wf_b
    return res


def s2_candidate(ctx: Ctx, rng: np.random.Generator, pct: float = 0.80, gval: float = 0.5, n_rand: int = N_RAND_S2) -> dict:
    ds = pd.read_parquet(C.OUT / "daily_structure.parquet")
    x = ds["xcc"]
    thr = x.expanding(min_periods=252).quantile(pct).shift(1)
    flag = (x > thr) & thr.notna()
    g_sess = pd.Series(np.where(flag.shift(1, fill_value=False), gval, 1.0), index=ds.index)        # decided at close t, applies to t+1
    gross = pd.Series(ctx.off["gross"], index=ctx.pre.dates)

    def sleeve(g: pd.Series) -> pd.Series:
        dg = g.diff().abs().fillna(0.0)
        s = ctx.v11.reindex(g.index) * g - dg * gross.shift(1).fillna(0.0) * ctx.c_bar
        return s.loc[ctx.v11.index]

    def book(g: pd.Series, act: dict[int, bool]) -> pd.Series:
        ga = pd.Series(np.where([act.get(d.year, False) for d in g.index], g, 1.0), index=g.index)
        gc = ga.reindex(ctx.W.index).ffill().fillna(1.0)
        bk = C.book_with_fut(ctx.W, ctx.V, ctx.v11, g=gc)
        dg = ga.diff().abs().fillna(0.0)
        cst = (dg * gross.shift(1).fillna(0.0) * ctx.c_bar).reindex(ctx.W.index).fillna(0.0)
        return bk["v1c_ov"] - bk["e_FUT"] * bk["L_FUT"] * bk["fut_scale"].fillna(0.0) * cst

    cand = sleeve(g_sess)
    act = gate_years(cand, ctx.v11)
    wf_b = book(g_sess, act)
    isd = (g_sess.index >= C.S_IS0) & (g_sess.index <= C.S_IS1)
    gbar_s = float(g_sess[isd].mean())
    uni = ctx.v11 * gbar_s
    ga = pd.Series(np.where([act.get(d.year, False) for d in g_sess.index], g_sess, 1.0), index=g_sess.index)
    gbar_b = float(ga.reindex(ctx.W.index).ffill().fillna(1.0).loc[C.B_IS0:C.B_IS1].mean())
    uni_b = book(pd.Series(gbar_b, index=g_sess.index), {y: True for y in range(2000, 2030)})
    rand_s, rand_b = [], []
    T = len(g_sess)
    for i in range(n_rand):
        sh = int(rng.integers(MIN_SHIFT, T - MIN_SHIFT))
        gr = pd.Series(np.roll(g_sess.to_numpy(), sh), index=g_sess.index)
        rand_s.append(sleeve(gr))
        rand_b.append(book(gr, act))
    res = evaluate(ctx, f"S2_p{int(pct * 100)}_g{gval}", cand, uni, rand_s, wf_b, uni_b, rand_b)
    al_b = book(g_sess, {y: True for y in range(2000, 2030)})
    res["info"] = {"gate_years": {str(k): v for k, v in act.items()}, "flag_rate_IS": float((g_sess[isd] < 1).mean()), "gbar_sleeve_IS": gbar_s, "gbar_book_IS": gbar_b,
                   "always_on_book": {k: v for k, v in zip(("IS", "HO"), ctx.compare(al_b, ctx.v1c, "B"))}}
    res["_wf_book"] = wf_b
    return res


def run() -> dict:
    from ai_trader.research import ledger as L

    t0 = time.time()
    s0 = json.loads((C.OUT / "stage0.json").read_text(encoding="utf-8"))
    gate = s0["D-FUTTAIL-G"]
    res = {"ts": datetime.now(UTC).isoformat(timespec="seconds"), "gate": gate, "candidates": {}}
    tested = [k for k, v in gate.items() if v["tested"]]
    res["tested"] = tested
    if not tested:
        res["note"] = "D-FUTTAIL-G closed for S1, S2 and S3: Stage 1 not run (registered rule)."
        (C.guard(C.OUT / "stage1.json")).write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
        print(res["note"], flush=True)
        return res
    ctx = Ctx()
    rng = np.random.default_rng(C.SEED)
    res["c_bar"] = ctx.c_bar
    n_to = L.n_trials("TREND_OVERLAY")
    n_tr = L.n_trials("TREND")
    res["N"] = {"TREND_OVERLAY": n_to, "TREND": n_tr, "used": n_to + K_FUTTAIL}
    books = {}
    if "S1" in tested:
        res["candidates"]["S1"] = cap_candidate(ctx, "S1", "cluster", C.Groups(ctx.pre, ctx.cls), rng, NB_S1)
    if "S3" in tested:
        res["candidates"]["S3"] = cap_candidate(ctx, "S3", "class", C.Groups(ctx.pre, ctx.cls), rng, None)
    if "S2" in tested:
        r2 = s2_candidate(ctx, rng)
        r2["neighbourhood"] = {}
        for k, (p, gv) in NB_S2.items():
            rk = s2_candidate(ctx, rng, p, gv, n_rand=0)
            r2["neighbourhood"][k] = {"B": {kk: rk["B"]["IS"][kk] for kk in ("dSR", "dES5", "dMDD")}, "B_HO": {kk: rk["B"]["HO"][kk] for kk in ("dSR", "dES5")},
                                      "S": {kk: rk["S"]["IS"][kk] for kk in ("dSR", "dES5", "dMDD")}, "_book": rk["_wf_book"]}
        res["candidates"]["S2"] = r2
    # DSR of each tested candidate's walk-forward increment (cross-trial variance from all FUTTAIL books computed)
    for nm, r in res["candidates"].items():
        books[nm] = r["_wf_book"]
        for k, v in r.get("neighbourhood", {}).items():
            books[f"{nm}|{k}"] = v["_book"]
    srs = [C.sharpe(seg(b.reindex(ctx.v1c.index), C.B_IS0, C.B_IS1) - seg(ctx.v1c, C.B_IS0, C.B_IS1), 365.0) for b in books.values()]
    for nm, r in res["candidates"].items():
        r["dsr"] = dsr_inc(r["_wf_book"], ctx.v1c, srs, res["N"]["used"])
        r["dsr_trend_N"] = dsr_inc(r["_wf_book"], ctx.v1c, srs, n_tr + K_FUTTAIL)
    pd.DataFrame({k: v.reindex(ctx.v1c.index) for k, v in books.items()} | {"v1c": ctx.v1c}).to_parquet(C.guard(C.OUT / "books.parquet"))
    for r in res["candidates"].values():
        r.pop("_wf_book", None)
        for v in r.get("neighbourhood", {}).values():
            v.pop("_book", None)
    res["compute_s"] = round(time.time() - t0)
    (C.guard(C.OUT / "stage1.json")).write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    print("done", res["compute_s"], flush=True)
    return res


if __name__ == "__main__":
    run()
