"""DCX evaluation: CV schemes with in-fold selection, metrics, overshoot law, Type I skill, detection lags, trade decomposition.

    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.dcx_eval cells --set T1      -> data/research/dcx/eval/<set>_<tf>.json

Inputs: the atx-dcx outputs in data/research/dcx/runs (daily.bin [book, tier, segment, day, NS], legs.bin, hist.bin, trades.bin,
hlegs.bin) and the XS momentum matrices from dcx_xs. Units: daily sums of trade R-units (net log return / delta_L at entry),
booked on the exit day; segment by entry. Capital metrics use r0 = 1 % / N_slots risk per trade.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np

from ai_trader.research import dcx_study as S

EVAL = S.OUT / "eval"
FIG = S.A.ROOT / "research" / "figures" / "dcx"
NS = 18
NL = 16
COL = {c: i for i, c in enumerate(["n", "sR", "sR2", "sR3", "sR4", "nwin", "sRwin", "sRloss", "sgrossR", "scostR", "sfundR", "sR2x", "shold",
                                   "snet", "sgross", "smaeR", "smfeR", "nstop"])}
LCOL = {c: i for i, c in enumerate(["n", "srho", "srho2", "npb", "sd", "sd2", "sdc", "sdc2", "spbm", "spbn", "spbcf", "sk", "samp", "sdur", "sdn", "sdn2"])}
START_D = (S.START_MS - S.DAY0_MS) // S.DAY
CUT_D = (S.CUTOFF_MS - S.DAY0_MS) // S.DAY
END_D = (S.END_MS - S.DAY0_MS) // S.DAY
CELLS = {"T1": [0], "T2": [1], "T3": [2], "T4": [3], "T5": [4, 5], "T5i": [5]}
SLOTS = {"T1": 2, "T2": 8, "T3": 20, "T4": 70, "T5": 432, "T5i": 95}
BAR_MS = {"1m": 60_000, "5m": 300_000, "15m": 900_000, "1h": 3_600_000, "4h": 14_400_000}
RISK = 0.01


# ------------------------------------------------------------------ loading


def load(set_: str, tf: str) -> dict:
    stem = S.RUNS / f"{set_}_{tf}"
    h = json.loads(Path(f"{stem}.json").read_text(encoding="utf-8"))
    nb, nd = h["n_books"], h["n_days"]
    daily = np.fromfile(f"{stem}.daily.bin", dtype="<f8").reshape(nb, 6, 2, nd, NS)
    nle, nw = h["n_leg_engines"], h["n_weeks"]
    legs = np.fromfile(f"{stem}.legs.bin", dtype="<f8").reshape(nle, 6, 3, 2, nw, NL)
    hist = np.fromfile(f"{stem}.hist.bin", dtype="<f8").reshape(nle, 6, 3, 2, h["hist_bins"])
    tr = np.fromfile(f"{stem}.trades.bin", dtype="<f8").reshape(-1, len(h["trade_cols"]))
    hl = np.fromfile(f"{stem}.hlegs.bin", dtype="<i8").reshape(-1, len(h["hleg_cols"]))
    books = json.loads((S.RUNS / "books.json").read_text(encoding="utf-8"))
    return {"h": h, "daily": daily, "legs": legs, "hist": hist, "trades": tr, "tcol": {c: i for i, c in enumerate(h["trade_cols"])},
            "hlegs": hl, "hcol": {c: i for i, c in enumerate(h["hleg_cols"])}, "books": books["books"], "leg_engines": books["leg_engines"],
            "tf": tf, "set": set_}


def cell_stats(D: dict, cell: str) -> tuple[np.ndarray, np.ndarray]:
    """(IS [book, T_is, NS], HO [book, T_ho, NS]) daily stats; in-sample trades exiting after the cutoff go on the last IS day."""
    x = D["daily"][:, CELLS[cell]].sum(1)                       # [book, seg, day, NS]
    ins = x[:, 0, START_D:CUT_D].copy()
    ins[:, -1] += x[:, 0, CUT_D:].sum(1)
    ho = x[:, 1, CUT_D:END_D + 1]
    return ins, ho


# ------------------------------------------------------------------ statistics


def nw_t(x: np.ndarray, lags: int = 5) -> float:
    x = np.asarray(x, float)
    n = len(x)
    if n < 10:
        return float("nan")
    e = x - x.mean()
    v = e @ e / n
    for k in range(1, lags + 1):
        v += 2 * (1 - k / (lags + 1)) * (e[k:] @ e[:-k]) / n
    return float(x.mean() / math.sqrt(v / n)) if v > 0 else float("nan")


def p_one(t: float) -> float:
    from scipy.stats import norm
    return float(1 - norm.cdf(t)) if np.isfinite(t) else float("nan")


def sharpe(x: np.ndarray) -> float:
    x = np.asarray(x, float)
    sd = x.std(ddof=1) if len(x) > 1 else 0.0
    return float(x.mean() / sd * math.sqrt(365)) if sd > 0 else 0.0


def metrics(R: np.ndarray, st: np.ndarray, r0: float, tf: str, n_trials: int = 1, var_sr: float = 0.0) -> dict:
    """R: daily R-unit sums (OOS series); st: [T, NS] aggregated daily stats of the same selection."""
    from ai_trader.research.econ_gate import deflated_sharpe

    R = np.asarray(R, float)
    T = len(R)
    ret = r0 * R
    r2 = r0 * st[:, COL["sR2x"]]
    out = {"days": T, "sharpe": sharpe(ret), "t_nw": nw_t(ret), "sharpe_2x": sharpe(r2)}
    out["p_one"] = p_one(out["t_nw"])
    srd = out["sharpe"] / math.sqrt(365)
    out["sharpe_se"] = math.sqrt((1 + 0.5 * srd ** 2) / max(T, 1)) * math.sqrt(365)
    out["dsr"] = deflated_sharpe(ret, n_trials, var_sr, periods=365).get("dsr") if n_trials > 1 and np.std(ret) > 0 else None
    dn = np.minimum(ret, 0)
    out["sortino"] = float(ret.mean() / math.sqrt(np.mean(dn ** 2)) * math.sqrt(365)) if np.any(dn < 0) else float("nan")
    eq = np.cumprod(1 + ret)
    peak = np.maximum.accumulate(np.r_[1.0, eq])[1:]
    dd = eq / peak - 1
    dur = cur = 0
    for v in dd:
        cur = cur + 1 if v < 0 else 0
        dur = max(dur, cur)
    out["maxdd"] = float(dd.min()) if T else 0.0
    out["dd_days"] = int(dur)
    out["cagr"] = float(eq[-1] ** (365 / T) - 1) if T and eq[-1] > 0 else -1.0
    out["vol"] = float(ret.std(ddof=1) * math.sqrt(365)) if T > 1 else 0.0
    out["calmar"] = float(out["cagr"] / abs(out["maxdd"])) if out["maxdd"] < 0 else float("nan")
    s = st.sum(0)
    n = s[COL["n"]]
    out["trades"] = int(n)
    out["trades_per_day"] = float(n / max(T, 1))
    if n > 0:
        m1 = s[COL["sR"]] / n
        m2, m3, m4 = s[COL["sR2"]] / n, s[COL["sR3"]] / n, s[COL["sR4"]] / n
        var = m2 - m1 ** 2
        nw_, nl_ = s[COL["nwin"]], n - s[COL["nwin"]]
        out.update({
            "R_per_trade": float(m1), "gross_R_per_trade": float(s[COL["sgrossR"]] / n), "cost_R_per_trade": float(s[COL["scostR"]] / n),
            "fund_R_per_trade": float(s[COL["sfundR"]] / n), "net_bp": float(s[COL["snet"]] / n * 1e4), "gross_bp": float(s[COL["sgross"]] / n * 1e4),
            "hit": float(nw_ / n), "avg_win_R": float(s[COL["sRwin"]] / nw_) if nw_ else 0.0,
            "avg_loss_R": float(s[COL["sRloss"]] / nl_) if nl_ else 0.0,
            "skew": float((m3 - 3 * m1 * m2 + 2 * m1 ** 3) / var ** 1.5) if var > 0 else float("nan"),
            "kurt": float((m4 - 4 * m1 * m3 + 6 * m1 ** 2 * m2 - 3 * m1 ** 4) / var ** 2) if var > 0 else float("nan"),
            "hold_h": float(s[COL["shold"]] / n * BAR_MS[tf] / 3.6e6),
            "cost_share_gross": float(s[COL["scostR"]] / max(abs(s[COL["sgrossR"]]), 1e-12)),
            "mae_R": float(s[COL["smaeR"]] / n), "mfe_R": float(s[COL["smfeR"]] / n), "stop_rate": float(s[COL["nstop"]] / n),
        })
        out["payoff"] = float(out["avg_win_R"] / -out["avg_loss_R"]) if out["avg_loss_R"] < 0 else float("nan")
    return out


def mean_per_trade(st: np.ndarray) -> tuple[float, float, int]:
    """Mean R per trade with an exit-day clustered SE, from daily (n, sR)."""
    n, s = st[:, COL["n"]], st[:, COL["sR"]]
    N = n.sum()
    if N < 2:
        return float("nan"), float("nan"), int(N)
    m = s.sum() / N
    se = math.sqrt(np.sum((s - n * m) ** 2)) / N
    return float(m), float(se), int(N)


# ------------------------------------------------------------------ CV schemes with in-fold selection


def _sel(M: np.ndarray, rows: np.ndarray, ntr: np.ndarray) -> int:
    sub = M[rows]
    sd = sub.std(0, ddof=1)
    sr = np.where(sd > 0, sub.mean(0) / np.where(sd > 0, sd, 1), -np.inf)
    best = np.flatnonzero(sr == sr.max())
    return int(best[np.argmin(ntr[best])])


def _purge(test: np.ndarray, n: int, e: int) -> np.ndarray:
    bad = np.zeros(n, bool)
    bad[max(test.min() - e, 0): test.max() + e + 1] = True
    return np.flatnonzero(~bad)


def schemes(T: int, e: int) -> dict[str, list[tuple[np.ndarray, np.ndarray]]]:
    out = {}
    for k in (5, 10):
        out[f"K{k}"] = [(_purge(te, T, e), te) for te in np.array_split(np.arange(T), k)]
    for tr_, te_ in ((180, 30), (270, 60)):
        for anch in (True, False):
            sp, t = [], tr_
            while t < T:
                te = np.arange(t, min(t + te_, T))
                tr = np.arange(0, max(t - e, 1)) if anch else np.arange(max(t - tr_, 0), max(t - e, 1))
                sp.append((tr, te))
                t += te_
            out[f"WF-{'A' if anch else 'R'}{tr_}/{te_}"] = sp
    return out


def cpcv(M: np.ndarray, ntr: np.ndarray, e: int, groups: int = 10, k: int = 2) -> dict:
    T = M.shape[0]
    G = np.array_split(np.arange(T), groups)
    combos = list(itertools.combinations(range(groups), k))
    pick = {}
    for c in combos:
        te = np.concatenate([G[g] for g in c])
        bad = np.zeros(T, bool)
        for g in c:
            bad[max(G[g][0] - e, 0): G[g][-1] + e + 1] = True
        pick[c] = _sel(M, np.flatnonzero(~bad), ntr)
    n_paths = math.comb(groups - 1, k - 1)
    occ = {g: [c for c in combos if g in c] for g in range(groups)}
    paths = []
    for j in range(n_paths):
        sel = np.empty(T, int)
        for g in range(groups):
            sel[G[g]] = pick[occ[g][j]]
        paths.append(sel)
    return {"paths": paths, "picks": pick}


def pbo(M: np.ndarray, blocks: int = 16) -> float:
    T, K = M.shape
    if K < 2:
        return float("nan")
    edges = np.linspace(0, T, blocks + 1).astype(int)
    S1 = np.array([M[edges[i]:edges[i + 1]].sum(0) for i in range(blocks)])
    S2 = np.array([(M[edges[i]:edges[i + 1]] ** 2).sum(0) for i in range(blocks)])
    L = np.diff(edges)
    lg = []
    for c in itertools.combinations(range(blocks), blocks // 2):
        ci = np.zeros(blocks, bool)
        ci[list(c)] = True

        def sr(mask):
            n = L[mask].sum()
            m = S1[mask].sum(0) / n
            v = S2[mask].sum(0) / n - m ** 2
            return m / np.sqrt(np.maximum(v, 1e-18))
        a, b = sr(ci), sr(~ci)
        best = int(np.argmax(a))
        w = (np.sum(b < b[best]) + 0.5 * (np.sum(b == b[best]) - 1) + 1) / (K + 1)
        lg.append(math.log(w / (1 - w)))
    return float((np.array(lg) <= 0).mean())


def family_cv(ins: np.ndarray, ho: np.ndarray, ids: list[int], r0: float, tf: str, e: int) -> dict:
    """ins / ho: [book, T, NS] of the whole book table; ids = the family's book ids."""
    M = ins[ids, :, COL["sR"]].T                    # [T, K]
    ntr = ins[ids, :, COL["n"]].sum(1)
    T = M.shape[0]
    K = len(ids)
    sr_all = np.array([M[:, j].mean() / M[:, j].std(ddof=1) if M[:, j].std(ddof=1) > 0 else 0.0 for j in range(K)])
    var_sr = float(np.var(sr_all, ddof=1)) if K > 1 else 0.0
    res = {"K": K, "embargo_days": e, "schemes": {}, "series": {}}
    for name, sp in schemes(T, e).items():
        sel = np.full(T, -1)
        chosen = []
        for tr, te in sp:
            j = _sel(M, tr, ntr)
            sel[te] = j
            chosen.append(ids[j])
        mask = sel >= 0
        days = np.flatnonzero(mask)
        R = M[days, sel[days]]
        st = ins[np.array(ids)[sel[days]], days]
        m = metrics(R, st, r0, tf, K, var_sr)
        m["trade_mean"] = mean_per_trade(st)
        if name == "K5":
            res["series"]["k5_oos"] = (r0 * R).tolist()
        vals, cnt = np.unique(chosen, return_counts=True)
        m["most_chosen"] = [int(vals[np.argmax(cnt)]), int(cnt.max()), len(chosen)]
        res["schemes"][name] = m
    cp = cpcv(M, ntr, e)
    psr = []
    for sel in cp["paths"]:
        R = M[np.arange(T), sel]
        psr.append(sharpe(R))
    mid = int(np.argsort(psr)[len(psr) // 2])
    sel = cp["paths"][mid]
    st = ins[np.array(ids)[sel], np.arange(T)]
    m = metrics(M[np.arange(T), sel], st, r0, tf, K, var_sr)
    m.update({"path_sharpes": [float(x) for x in psr], "median": float(np.median(psr)), "p05": float(np.percentile(psr, 5)),
              "p95": float(np.percentile(psr, 95))})
    vals, cnt = np.unique([ids[j] for j in cp["picks"].values()], return_counts=True)
    m["most_chosen"] = [int(vals[np.argmax(cnt)]), int(cnt.max()), len(cp["picks"])]
    res["schemes"]["CPCV"] = m
    res["pbo"] = pbo(M)
    jf = _sel(M, np.arange(T), ntr)
    res["final_book"] = int(ids[jf])
    res["final_is"] = metrics(M[:, jf], ins[ids[jf]], r0, tf, K, var_sr)
    res["final_ho"] = metrics(ho[ids[jf], :, COL["sR"]], ho[ids[jf]], r0, tf)
    res["series"].update({"final_is": (r0 * M[:, jf]).tolist(), "final_ho": (r0 * ho[ids[jf], :, COL["sR"]]).tolist()})
    res["final_ho"]["trade_mean"] = mean_per_trade(ho[ids[jf]])
    return res


def fixed_book(ins: np.ndarray, ho: np.ndarray, b: int, r0: float, tf: str) -> dict:
    return {"is": metrics(ins[b, :, COL["sR"]], ins[b], r0, tf), "ho": metrics(ho[b, :, COL["sR"]], ho[b], r0, tf),
            "is_trade": mean_per_trade(ins[b]), "ho_trade": mean_per_trade(ho[b]),
            "series_is": (r0 * ins[b, :, COL["sR"]]).tolist(), "series_ho": (r0 * ho[b, :, COL["sR"]]).tolist()}


# ------------------------------------------------------------------ overshoot law, Type I skill, detection


def _boot_mean(nw: np.ndarray, sw: np.ndarray, B: int = 1000, seed: int = 7) -> tuple[float, float]:
    """Mean of a ratio estimator sum(s)/sum(n) and its weekly block-bootstrap SE."""
    N = nw.sum()
    if N < 5:
        return float("nan"), float("nan")
    m = sw.sum() / N
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(nw), (B, len(nw)))
    bn, bs = nw[idx].sum(1), sw[idx].sum(1)
    ok = bn > 0
    return float(m), float(np.std(bs[ok] / bn[ok], ddof=1))


def overshoot(D: dict, cell: str) -> dict:
    """nu/delta_eff per leg engine (kL), bucket and segment; real vs sign-randomised null; Type I pinball skill."""
    L, Hh = D["legs"], D["hist"]
    out = {}
    ti = CELLS[cell]
    for li, le in enumerate(D["leg_engines"]):
        key = f"kl{le['kl']}" + ("_null" if le["null"] else "")
        ent = {}
        for seg, sname in ((0, "is"), (1, "ho")):
            x = L[li, ti].sum(0)[:, seg]           # [bucket, week, NL]
            for bname, bsel in (("a2", [2]), ("a1", [1]), ("c", [0]), ("aligned", [1, 2]), ("all", [0, 1, 2])):
                y = x[bsel].sum(0)                   # [week, NL]
                m, se = _boot_mean(y[:, LCOL["n"]], y[:, LCOL["srho"]])
                e = {"n": int(y[:, LCOL["n"]].sum()), "nu": m, "se": se}
                h = Hh[li, ti].sum(0)[bsel].sum(0)[seg]
                if h.sum() > 0:
                    cdf = np.cumsum(h) / h.sum()
                    e["q50"] = float(np.searchsorted(cdf, 0.5) * 0.1 + 0.05)
                    e["q90"] = float(np.searchsorted(cdf, 0.9) * 0.1 + 0.05)
                if not le["null"]:
                    npb = y[:, LCOL["npb"]]
                    if npb.sum() > 5:
                        for k, c in (("d", "sd"), ("dc", "sdc"), ("dn", "sdn")):
                            mm = y[:, LCOL[c]].sum() / npb.sum()
                            sec = math.sqrt(np.sum((y[:, LCOL[c]] - npb * mm) ** 2)) / npb.sum()
                            e[f"pb_{k}"], e[f"pb_{k}_se"] = float(mm), float(sec)
                        e["skill_null"] = float(1 - y[:, LCOL["spbm"]].sum() / y[:, LCOL["spbn"]].sum())
                        e["skill_cf"] = float(1 - y[:, LCOL["spbm"]].sum() / y[:, LCOL["spbcf"]].sum())
                        e["amp_ratio"] = float(y[:, LCOL["samp"]].sum() / max(y[:, LCOL["n"]].sum(), 1))
                ent[f"{sname}_{bname}"] = e
        out[key] = ent
    return out


def detection(D: dict, cell: str) -> dict:
    H, c = D["hlegs"], D["hcol"]
    if not len(H):
        return {}
    tiers = [t + 1 for t in CELLS[cell]]
    out = {}
    hrs = BAR_MS[D["tf"]] / 3.6e6
    for seg, sname in ((0, "is"), (1, "ho")):
        h = H[np.isin(H[:, c["tier"]], tiers) & (H[:, c["seg"]] == seg)]
        if not len(h):
            continue
        fired = h[:, c["lag_cu"]] >= 0
        lag_dc, lag_cu = h[:, c["lag_dc"]], h[:, c["lag_cu"]]
        win = (fired & (lag_cu < lag_dc)).sum()
        lose = ((~fired) | (lag_cu > lag_dc)).sum()
        from scipy.stats import binomtest
        p = binomtest(int(win), int(win + lose), 0.5, alternative="greater").pvalue if win + lose else float("nan")
        out[sname] = {"legs": int(len(h)), "lag_dc_med_bars": float(np.median(lag_dc)), "lag_cu_med_bars": float(np.median(lag_cu[fired])) if fired.any() else None,
                      "lag_dc_med_h": float(np.median(lag_dc) * hrs), "lag_cu_med_h": float(np.median(lag_cu[fired]) * hrs) if fired.any() else None,
                      "cu_miss": float(1 - fired.mean()), "cu_first": int(win), "dc_first_or_miss": int(lose), "sign_p": float(p),
                      "wrong_dc": float(h[:, c["wrong_dc"]].sum() / h[:, c["leg_bars"]].sum()),
                      "wrong_cu": float(h[:, c["wrong_cu"]].sum() / h[:, c["leg_bars"]].sum())}
    return out


def decomposition(D: dict, cell: str) -> dict:
    """E0 trade decomposition (emitted books): R = A - eps_e - eps_x in delta units, capture, MAE/MFE, triple-barrier."""
    tr, c = D["trades"], D["tcol"]
    if not len(tr):
        return {}
    tiers = [t + 1 for t in CELLS[cell]]
    books = {b["id"]: b for b in D["books"]}
    out = {}
    for bid in sorted(set(tr[:, c["book"]].astype(int))):
        b = books[bid]
        name = {"II": "II_agree" if b.get("agree") else "II", "I": "I", "GPS": "GPS"}[b["kind"]] if not b.get("tp_q") else "II_tp75"
        for seg, sname in ((0, "is"), (1, "ho")):
            t = tr[(tr[:, c["book"]] == bid) & np.isin(tr[:, c["tier"]], tiers) & ((tr[:, c["entry_ts"]] >= S.CUTOFF_MS) == bool(seg))]
            if len(t) < 3:
                continue
            dl = t[:, c["dl"]]
            hold_d = t[:, c["hold"]] * BAR_MS[D["tf"]] / S.DAY
            tb = t[:, c["tb"]]
            out[f"{name}_{sname}"] = {
                "n": int(len(t)), "A_d": float(np.mean(t[:, c["A"]] / dl)), "eps_e_d": float(np.mean(t[:, c["eps_e"]] / dl)),
                "eps_x_d": float(np.mean(t[:, c["eps_x"]] / dl)), "gross_d": float(np.mean(t[:, c["gross"]] / dl)),
                "capture": float(t[:, c["gross"]].sum() / max(t[:, c["A"]].sum(), 1e-12)),
                "mae_d": float(np.mean(t[:, c["mae"]] / dl)), "mfe_d": float(np.mean(t[:, c["mfe"]] / dl)),
                "net_bp": float(np.mean(t[:, c["net"]]) * 1e4), "cost_bp": float(np.mean(t[:, c["cost_e"]] + t[:, c["cost_x"]]) * 1e4),
                "fund_bp": float(np.mean(t[:, c["funding"]]) * 1e4), "delta_bp": float(np.mean(dl) * 1e4),
                "edge_pred_bp": float(np.mean(t[:, c["edge"]]) * 1e4),
                "net_bp_per_day": float(np.sum(t[:, c["net"]]) / max(np.sum(hold_d), 1e-9) * 1e4),
                "tb_up": float(np.mean(tb == 1)), "tb_dn": float(np.mean(tb == -1)), "tb_time": float(np.mean(tb == 0)),
                "reasons": {int(k): int(v) for k, v in zip(*np.unique(t[:, c["reason"]], return_counts=True))},
                "long_share": float(np.mean(t[:, c["dir"]] > 0)),
            }
    return out


def embargo_days(D: dict) -> int:
    tr, c = D["trades"], D["tcol"]
    if not len(tr):
        return 1
    hd = tr[:, c["hold"]] * BAR_MS[D["tf"]] / S.DAY
    return int(min(max(math.ceil(np.percentile(hd, 95)), 1), 30))


FAMILIES = ("II", "I", "GPS")


def evaluate(set_: str, tf: str, cells: list[str]) -> dict:
    D = load(set_, tf)
    books = D["books"]
    fam = {f: [b["id"] for b in books if S.family(b) == f] for f in FAMILIES}
    e0 = {b["kind"] + ("_agree" if b.get("agree") else "") + ("_tp" if b.get("tp_q") else ""): b["id"] for b in books
          if (b["kl"], b["hmult"], b["cusum_h"]) == S.E0 and not b.get("half") and (b["kind"] != "I" or b.get("lim_q") == 0.5)}
    e = embargo_days(D)
    out = {"set": set_, "tf": tf, "embargo_days": e, "e0_books": e0, "cells": {}}
    for cell in cells:
        ins, ho = cell_stats(D, cell)
        r0 = RISK / SLOTS[cell]
        c = {"families": {f: family_cv(ins, ho, ids, r0, tf, e) for f, ids in fam.items()},
             "fixed": {k: fixed_book(ins, ho, b, r0, tf) for k, b in e0.items()},
             "overshoot": overshoot(D, cell), "detection": detection(D, cell), "decomp": decomposition(D, cell)}
        out["cells"][cell] = c
    EVAL.mkdir(parents=True, exist_ok=True)
    (EVAL / f"{set_}_{tf}.json").write_text(json.dumps(out, default=float), encoding="utf-8")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["cells"])
    ap.add_argument("--set", default="T1")
    ap.add_argument("--tf", nargs="+", default=list(S.TFS))
    a = ap.parse_args()
    cells = ["T1"] if a.set == "T1" else ["T2", "T3", "T4", "T5", "T5i"]
    for tf in a.tf:
        if a.set == "ALT" and tf == "1m":
            continue
        r = evaluate(a.set, tf, cells)
        for cell, c in r["cells"].items():
            f = c["families"]["II"]
            print(f"{a.set} {tf} {cell}: II K5 {f['schemes']['K5']['sharpe']:+.2f} CPCV med {f['schemes']['CPCV']['median']:+.2f} "
                  f"HO {f['final_ho']['sharpe']:+.2f} (n {f['final_ho']['trades']})")


if __name__ == "__main__":
    main()
