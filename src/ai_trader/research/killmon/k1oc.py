"""D-K1-OC (registered 290e05a): BOOK_V1's K1 (crypto and FUT units) and K2 at the de-biased expectation.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.killmon.k1oc     # -> data/research/killmon/D-K1-OC.json

K1 crypto: spec A (trend_zoo_ew) er_trades on bookv1.spec.COINS closed by FORWARD_START; deskfix9.kill.DaySampler day-bootstrap
draws (seed 20261232, B 2,000 per m); the count starts after a 60-day burn-in (book K1 counts exits from 2026-12-24 of a walk
already running); K1 as coded = spec.first_n_mean over exit days (whole days until >= 100) < -0.30 R; entry cohort = the first
100 trades entered after the burn-in, judged when all have closed.
K1 FUT: bookv1.forward.kill_rules' unit (V[FUT] / spec.TGT on active days) from bookv1.backtest.load_v to 2026-06-30,
standardised and shifted to Sharpe S (annualised with sqrt(active days per year)); stationary bootstrap (mean block 20
active days, 20,000 paths of 100, seed 20261233); P(mean < -0.30).
K2: v1ch.odds.path_idx / simulate (block 20, 20,000 paths, v1ch SEED) on 181 book days (arm 182), thresholds FcP 18.11 %,
Fc and Fb; bases: the official v1cP IS shape and the LIQ6-H|PIT-LIQ50 analog shape.
"""

from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd

from . import common as C

BURN_DAYS = 60
K1_N, K1_R = 100, -0.30
SEED_C, SEED_F = 20261232, 20261233
B_C, B_F = 2000, 20_000
THR_FCP = 2.0 * 0.0905693566


def k1_crypto() -> dict:
    from ai_trader.agent import trend_sleeves as TS
    from ai_trader.research.bookv1 import spec as SP
    from ai_trader.research.deskfix9 import kill as K

    from .cohort import er_frame

    d = er_frame()
    fs = int(TS.FORWARD_START.timestamp() * 1000)
    tr = [t for t in K.sleeve_trades(d, "trend_zoo_ew", fs) if t["symbol"] in SP.COINS]
    S = K.DaySampler(tr, TS.MIN_BLOCK_DAYS)
    need_days = int(math.ceil(1.6 * K1_N / S.rate))
    n_days = BURN_DAYS + max(need_days, 181) + 60
    out = {"coins": list(SP.COINS), "n_trades": len(tr), "hist_mean": S.mean, "rate_per_day": S.rate, "exits_per_year": S.rate * 365, "block_days": S.block,
           "n_days_drawn": n_days, "burn_days": BURN_DAYS, "B": B_C, "m": {}}
    keys = [("m_" + f"{m:+.2f}", m) for m in (0.10, 0.0, -0.10, -0.30)] + [("unshifted", None)]
    b0 = BURN_DAYS * C.DAY_MS
    for j, (lab, m) in enumerate(keys):
        rng = np.random.default_rng([SEED_C, j])
        draws = S.day_draws(n_days, B_C, rng)
        coded_f, coded_t, ent_f, ent_t, reach = [], [], [], [], []
        for days in draws:
            parts = [S.by_day[S.start[dd]:S.start[dd] + S.cnt[dd]] for dd in days]
            lens = [len(p) for p in parts]
            if sum(lens) == 0:
                coded_f.append(False), coded_t.append(None), ent_f.append(False), ent_t.append(None), reach.append(None)
                continue
            ix = np.concatenate(parts)
            ent = np.repeat(np.arange(len(days), dtype=np.int64), lens) * C.DAY_MS + S.tod[ix]
            ext = ent + S.hold[ix]
            r = S.r[ix] - (S.mean - m if m is not None else 0.0)
            # as coded: exits dated from the burn-in, grouped by exit day, whole days until >= 100
            sel = ext >= b0
            xd = ext[sel] // C.DAY_MS
            if sel.sum() >= K1_N:
                g = pd.DataFrame({"d": xd, "r": r[sel]}).groupby("d")["r"].agg(["size", "sum"])
                k, mean = SP.first_n_mean(g["size"].astype(float), g["sum"], K1_N)
                cum = g["size"].cumsum()
                day_k = int(cum.index[int((cum < K1_N).sum())])
                coded_f.append(bool(k >= K1_N and mean is not None and mean < K1_R))
                coded_t.append((day_k + 1) * C.DAY_MS - b0)
                reach.append((day_k + 1) * C.DAY_MS - b0)
            else:
                coded_f.append(False), coded_t.append(None), reach.append(None)
            # entry cohort: first 100 entered after the burn-in, judged when all have closed
            es = np.flatnonzero(ent >= b0)
            if len(es) >= K1_N:
                o = es[np.lexsort((es, ent[es]))][:K1_N]
                ent_f.append(bool(r[o].mean() < K1_R))
                ent_t.append(int(ext[o].max()) - b0)
            else:
                ent_f.append(False), ent_t.append(None)
        D181 = 181 * C.DAY_MS
        out["m"][lab] = {
            "shift": m, "P_fires_coded": float(np.mean(coded_f)), "P_fires_entry_cohort": float(np.mean(ent_f)),
            "P_100th_exit_within_181d": float(np.mean([x is not None and x <= D181 for x in reach])),
            "P_fires_coded_within_181d": float(np.mean([f and t is not None and t <= D181 for f, t in zip(coded_f, coded_t, strict=True)])),
            "P_fires_entry_within_181d": float(np.mean([f and t is not None and t <= D181 for f, t in zip(ent_f, ent_t, strict=True)])),
            "median_days_to_100th_exit": float(np.median([x / C.DAY_MS for x in reach if x is not None])) if any(x is not None for x in reach) else None,
            "median_days_entry_cohort_judged": float(np.median([x / C.DAY_MS for x in ent_t if x is not None])) if any(x is not None for x in ent_t) else None}
        C.log(f"[K1 crypto] {lab}: {out['m'][lab]}")
    return out


def k1_fut() -> dict:
    from ai_trader.research.bookv1 import backtest as BT
    from ai_trader.research.bookv1 import spec as SP
    from ai_trader.research.v1ch import odds as OD

    _W, V, _meta = BT.load_v()
    f = V[SP.FUT].loc[:"2026-06-30"]
    u = (f[(f != 0) & f.notna()] / SP.TGT).astype(float)
    del _W, V
    years = (u.index[-1] - u.index[0]).days / 365.25
    ady = len(u) / years
    mu, sd = float(u.mean()), float(u.std(ddof=1))
    z = ((u - mu) / sd).to_numpy()
    idx = OD.path_idx(len(z), K1_N, B_F, block=20.0, seed=SEED_F)
    out = {"stream": SP.FUT, "active_days": len(u), "first": str(u.index[0].date()), "last": str(u.index[-1].date()), "active_days_per_year": ady,
           "unit_mean": mu, "unit_sd": sd, "hist_sharpe": mu / sd * math.sqrt(ady), "B": B_F, "by_S": {}}
    for S in (0.57, 0.47, 0.0, -0.30):
        m = S * sd / math.sqrt(ady)
        X = z[idx] * sd + m
        mm = X.mean(axis=1)
        out["by_S"][f"{S:+.2f}"] = {"unit_mean": m, "P_K1_fires": float(np.mean(mm < K1_R)), "q01_mean100": float(np.quantile(mm, 0.01)),
                                    "normal_iid": float(0.5 * math.erfc(-((K1_R - m) / (sd / 10.0)) / math.sqrt(2)))}
    C.log(f"[K1 FUT] {out}")
    return out


def k2() -> dict:
    from ai_trader.research.bookv1 import v1c as VC
    from ai_trader.research.v11u import common as UC
    from ai_trader.research.v1ch import common as V
    from ai_trader.research.v1ch import odds as OD

    deb = C.load("D-V1C-DEBIAS3.json", C.ROOT / "data" / "research" / "ideation13")
    S_d3, (p10, p90) = deb["S_d3"], deb["S_d3_interval80"]
    o = VC.books("v1bP")["v1c"].loc[V.OFF0:V.CUT - pd.Timedelta(days=1)].fillna(0.0).to_numpy(float)
    a = pd.read_parquet(UC.OUT / "books.parquet")["LIQ6-H|PIT-LIQ50"]
    a = V.seg(a, V.IS0, V.CUT - pd.Timedelta(days=1))
    bases = {"v1cP_official_shape": o, "LIQ6H_PITLIQ50_analog_shape": np.asarray(a, float)}
    thr = {"FcP_18.11": THR_FCP, "Fc_15.17": V.THR_C, "Fb_15.02": V.THR_B}
    out = {"S_d3": S_d3, "S_d3_p10": p10, "S_d3_p90": p90, "n_paths": OD.N_PATHS, "bases": {}}
    for bn, x in bases.items():
        sd_d = float(np.std(x, ddof=1))
        z = (x - x.mean()) / sd_d
        out["bases"][bn] = {"vol_ann": sd_d * math.sqrt(365), "days": {}}
        for days in (181, 182):
            idx = OD.path_idx(len(z), days, OD.N_PATHS)
            row = {}
            for lab, S in (("S_d3", S_d3), ("p10", p10), ("p90", p90), ("zero", 0.0), ("S_d2_0.98", 0.98)):
                X = OD.simulate(z, sd_d, idx, S)
                dd = V.maxdd_rows(X)
                row[lab] = {"S": S, **{f"P_K2_{k}": float(np.mean(dd > t)) for k, t in thr.items()},
                            "maxdd_q50": float(np.quantile(dd, 0.5)), "maxdd_q90": float(np.quantile(dd, 0.9)), "maxdd_q95": float(np.quantile(dd, 0.95)),
                            "maxdd_q99": float(np.quantile(dd, 0.99))}
            out["bases"][bn]["days"][str(days)] = row
    C.log(f"[K2] {json.dumps(out)[:600]}")
    return out


def run() -> dict:
    res = {"id": "D-K1-OC", "K1_crypto": k1_crypto()}
    C.save("D-K1-OC.json", res)
    res["K1_FUT"] = k1_fut()
    C.save("D-K1-OC.json", res)
    res["K2"] = k2()
    C.save("D-K1-OC.json", res)
    return res


if __name__ == "__main__":
    run()
