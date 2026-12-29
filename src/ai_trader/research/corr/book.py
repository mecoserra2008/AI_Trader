"""H-CORR-6: a correlation-forecast cap on v1c's crypto cluster, judged by the section-3a trade-off rule (block CORR, bbbbc9e).
Runs only if D-CORR-G opens (H-CORR-1 llm_in_sample supports); otherwise `run(gate=False)` writes the untested record.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/ops/governor.py run --mb 1000 --slots light --threads 1 --name corr -- \
        .venv/Scripts/python.exe -W ignore -m ai_trader.research.corr.book    -> data/research/corr/book.json
"""

from __future__ import annotations

import json
import math
import sys
from datetime import UTC, datetime

import numpy as np
import pandas as pd

from ai_trader.research.corr import common as C

G_MIN = 0.5
N_STREAMS = 7
COST = 0.00075
STREAM_VOL = 0.10
BOOK_IS0, BOOK_IS1, BOOK_HO0, BOOK_END = pd.Timestamp("2022-01-01"), pd.Timestamp("2026-06-30"), pd.Timestamp("2026-07-01"), pd.Timestamp("2026-12-22")
REPS, BLOCK, N_RAND = 4000, 20.0, 1000
COINS6 = ("BTCUSDT", "ETHUSDT", "AVAXUSDT", "SOLUSDT", "ENAUSDT", "SUIUSDT")


def div(rho):
    return 1.0 / N_STREAMS + (N_STREAMS - 1) / N_STREAMS * np.maximum(rho, 0.0)


def forecasts_all_origins() -> pd.DataFrame:
    """HAR-z+X and EWMA forecasts at EVERY origin >= 2022-01-01 (the book needs the straddle days too), with the same purged
    expanding fits as corr1; rho_60d trailing."""
    from ai_trader.research.corr import corr1 as K
    from ai_trader.research.corr import models as M

    P, O = K.load()
    syms = [str(s) for s in P["syms"]]
    MEM = K.member_mask(O, syms)
    ok = (O["n_mem"] >= C.MIN_MEMBERS).to_numpy()
    ns = O.index.as_unit("ns").asi8
    F, _ = K.features(O)
    ylag = np.column_stack([C.fisher(O[c].to_numpy()) for c in ("rho_1d", "rho_7d", "rho_30d")])
    Xx = np.column_stack([ylag, F[list(K.XCOLS)].to_numpy()])
    y = np.where(ok, C.fisher(O["rho_fwd7d"].to_numpy()), np.nan)
    evm = ok & (O.index >= BOOK_IS0)
    fx, _ = M.har_forecasts(y, Xx, ns, 7, evm)
    ew = C.fisher(K.ewma_forecasts(P, O, MEM, np.flatnonzero(evm)))
    out = pd.DataFrame({"harx": fx, "ewma": ew, "rho_60d": O["rho_60d"].to_numpy()}, index=O.index)
    ref = pd.read_parquet(C.OUT / "corr1_forecasts.parquet")
    both = ref["harx_7d"].notna() & out["harx"].notna()
    out.attrs["max_diff_vs_corr1"] = float((ref.loc[both, "harx_7d"] - out.loc[both, "harx"]).abs().max())
    return out


def g_series(fc: pd.DataFrame, col: str, index: pd.DatetimeIndex) -> pd.Series:
    """g on book day d from the origin d - 1 forecast; 1 where no forecast exists."""
    rho_hat = np.tanh(fc[col])
    g = np.sqrt(div(fc["rho_60d"]) / div(rho_hat)).clip(G_MIN, 1.0)
    g.index = g.index + pd.Timedelta(days=1)
    return g.reindex(index).fillna(1.0)


def coin_vol(index: pd.DatetimeIndex) -> pd.DataFrame:
    """Annualised sd of daily log returns of the 00:00 UTC closes over the previous 60 days (lake panel), per coin."""
    from ai_trader.research.corr import corr1 as K

    P, _ = K.load()
    syms = [str(s) for s in P["syms"]]
    G0 = int(P["G"][0])
    out = {}
    for s in COINS6:
        cl = P["CL"][:, syms.index(s)]
        t = pd.date_range("2020-06-01", index.max(), freq="D")
        rows = ((t.as_unit("ms").asi8 - G0) // C.HOUR_MS - 1).astype(np.int64)
        ok = (rows >= 0) & (rows < len(cl))
        c = pd.Series(np.where(ok, cl[np.clip(rows, 0, len(cl) - 1)], np.nan), index=t)
        r = np.log(c / c.shift(1))
        out[s] = (r.rolling(60, min_periods=30).std().shift(1) * math.sqrt(365)).reindex(index)
    V = pd.DataFrame(out)
    V["TRB"] = V.mean(1)
    return V


def compose_x(V, W, cl, g: pd.Series, comp: pd.DataFrame, vol: pd.DataFrame, cost: float = COST) -> tuple[pd.Series, pd.Series]:
    from ai_trader.research.bookv1 import spec as SP

    crypto = list(cl[SP.CRYPTO])
    G = pd.DataFrame({s: g for s in crypto}, index=V.index)
    bk = SP.compose(V, cl, crypto_cap=SP.CRYPTO_CAP, g=G, notional=("CARRY",), raw=W)
    gross = bk["book_ov"] - bk["contrib_CARRY_ov"]
    notional = (STREAM_VOL / vol).mean(1).fillna(0.0)          # (1/7) sum_i 0.10 / sigma_i (TRB = mean of six)
    dg = g.diff().abs().fillna(0.0)
    c = dg * comp["e_CRYPTO"] * comp["L_CRYPTO"] * notional * cost
    return gross - c, c


def seg(x: pd.Series, a, b) -> np.ndarray:
    return x.loc[a:b].fillna(0.0).to_numpy()


def run(gate: bool = True) -> dict:
    if not gate:
        res = {"tested": False, "reason": "D-CORR-G closed: H-CORR-1 llm_in_sample did not support", "built": datetime.now(UTC).isoformat()}
        C.guard(C.OUT / "book.json").write_text(json.dumps(res, indent=1))
        return res
    from ai_trader.research import ledger
    from ai_trader.research.bookv1 import spec as SP
    from ai_trader.research.futtail import common as FT
    from ai_trader.research.metals import book as MB
    from ai_trader.research.sqzh import common as SQ
    from ai_trader.research.volmon import sizing as Z

    W, V, meta, comp = SQ.load_base()
    cl = SP.clusters("v1")
    base = comp["v1c"]
    idx = V.index
    fc = forecasts_all_origins()
    vol = coin_vol(idx)
    gx = g_series(fc, "harx", idx)
    ge = g_series(fc, "ewma", idx)
    X, cx = compose_x(V, W, cl, gx, comp, vol)
    E, ce = compose_x(V, W, cl, ge, comp, vol)
    Xg, _ = compose_x(V, W, cl, gx, comp, vol, cost=0.0)
    PU = base * gx                                               # P-UNI: the same daily g on the whole book (no cost)
    segs = {"llm_in_sample": (BOOK_IS0, BOOK_IS1), "clean_holdout": (BOOK_HO0, BOOK_END)}
    out = {"tested": True, "forecast_max_diff_vs_corr1": fc.attrs["max_diff_vs_corr1"], "g": {}, "cmp": {}}
    for s, (a, b) in segs.items():
        gs = gx.loc[a:b]
        out["g"][s] = {"mean": float(gs.mean()), "share_lt1": float((gs < 1).mean()), "min": float(gs.min()), "mean_ewma_arm": float(ge.loc[a:b].mean()),
                       "turnover_sum_dg": float(gs.diff().abs().sum()), "cost_bp_ann": float(1e4 * cx.loc[a:b].mean() * 365)}
        idxm = Z.sb_indices(len(seg(base, a, b)), REPS, BLOCK, C.SEED)
        y = seg(base, a, b)
        out["cmp"][s] = {"X_vs_v1c": FT.paired_cmp(seg(X, a, b), y, idxm, 365.0), "E_vs_v1c": FT.paired_cmp(seg(E, a, b), y, idxm, 365.0),
                         "X_vs_E": FT.paired_cmp(seg(X, a, b), seg(E, a, b), idxm, 365.0), "PUNI_vs_v1c": FT.paired_cmp(seg(PU, a, b), y, idxm, 365.0),
                         "Xgross_vs_v1c": FT.paired_cmp(seg(Xg, a, b), y, idxm, 365.0)}
        del idxm
    a, b = segs["llm_in_sample"]
    cut_is = FT.size_cut(seg(X, a, b), seg(base, a, b))
    # P-RAND: circular shift of the active g inside [2022-01-01, end]
    act = gx.loc[BOOK_IS0:BOOK_END]
    n = len(act)
    rng = np.random.default_rng(C.SEED)
    obs = out["cmp"]["llm_in_sample"]["X_vs_v1c"]
    dsr, des = [], []
    for off in rng.integers(365, n - 365, size=N_RAND):
        gsh = gx.copy()
        gsh.loc[BOOK_IS0:BOOK_END] = np.roll(act.to_numpy(), int(off))
        Xs, _ = compose_x(V, W, cl, gsh, comp, vol)
        xs, y = seg(Xs, a, b), seg(base, a, b)
        dsr.append(FT.sharpe(xs, 365.0) - FT.sharpe(y, 365.0))
        des.append(Z.es(xs, 0.05) - Z.es(y, 0.05))
    dsr, des = np.array(dsr), np.array(des)
    prand_sr = float(np.mean(dsr >= obs["dSR"]))
    prand_es = float(np.mean(des <= obs["dES5"]))
    tv = FT.tradeoff(obs, out["cmp"]["clean_holdout"]["X_vs_v1c"], out["cmp"]["llm_in_sample"]["PUNI_vs_v1c"], cut_is, prand_sr, prand_es)
    # break-even cost rate c*
    def net_dsr(c):
        Xc, _ = compose_x(V, W, cl, gx, comp, vol, cost=c)
        return FT.sharpe(seg(Xc, a, b), 365.0) - FT.sharpe(seg(base, a, b), 365.0)
    d0 = net_dsr(0.0)
    cstar = None
    if d0 > 0:
        lo, hi = 0.0, 0.05
        if net_dsr(hi) > 0:
            cstar = float("inf")
        else:
            for _ in range(40):
                mid = (lo + hi) / 2
                lo, hi = (mid, hi) if net_dsr(mid) > 0 else (lo, mid)
            cstar = float((lo + hi) / 2)
    # walk-forward gate sensitivity (SQZH's yearly gate on history from 2022)
    wf = SQ.wf_gate(X, base, BOOK_IS0, years=range(2023, 2027))
    mask = SQ.gate_mask(idx, wf)
    Xwf = X.where(mask > 0, base)
    idxm = Z.sb_indices(len(seg(base, a, b)), REPS, BLOCK, C.SEED)
    wf_is = FT.paired_cmp(seg(Xwf, a, b), seg(base, a, b), idxm, 365.0)
    del idxm
    n_tr = ledger.n_trials("TREND_OVERLAY") + 1
    inc = seg(X, a, b) - seg(base, a, b)
    inc_e = seg(E, a, b) - seg(base, a, b)
    sr_list = [float(np.mean(v) / np.std(v, ddof=1) * math.sqrt(365)) for v in (inc, inc_e)]
    out.update({"size_cut_is": cut_is, "prand": {"p_sr": prand_sr, "p_es": prand_es, "n": N_RAND, "mean_dsr": float(dsr.mean()), "mean_des": float(des.mean())},
                "verdict": tv, "break_even_cost": {"gross_dSR_is": d0, "c_star": cstar, "c_registered": COST},
                "wf_gate": {"years": {int(k): bool(v) for k, v in wf.items()}, "is": wf_is},
                "dsr": MB.dsr(inc, sr_list, n_tr, 365.0), "n_trials_trend_overlay": n_tr, "built": datetime.now(UTC).isoformat()})
    pd.DataFrame({"v1c": base, "X": X, "E": E, "g_x": gx, "g_e": ge, "cost_x": cx}).to_parquet(C.guard(C.OUT / "book_daily.parquet"))
    C.guard(C.OUT / "book.json").write_text(json.dumps(out, indent=1, default=float))
    return out


def main(argv=None) -> int:
    gate = json.loads((C.OUT / "gate.json").read_text())["open"]
    r = run(gate)
    print(json.dumps({k: r.get(k) for k in ("tested", "verdict", "break_even_cost")}, default=float))
    return 0


if __name__ == "__main__":
    sys.exit(main())
