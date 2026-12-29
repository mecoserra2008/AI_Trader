"""REP-PX10-BN: R-PX-10 (H-BO1 / H-D7F-3) on new universes.

Events and placebo (breakout_cipher_kalman_study.pivot_events, H-BO1's registered code): the first 1h close beyond the
prior UTC day's floor pivot R1 (S1); one time-shifted placebo per real event at the same sigma distance from another valid
day's prior close (same symbol, same segment); y_h = (side x log return over h bars - 2 x 7.5 bp) / (sigma_next x sqrt h)
and the gross g_h. `pivot_events_pool` is that function with one extra argument, `first_day`: days before it are not valid
(neither as event days nor as placebo days). With first_day None it is the source function, line for line (premise check),
except that a level <= 0 (S1 = 2P - H on an extreme day, which the source never met on universe L and where it would raise
on log) is skipped and logged as a 'skip_nonpos' row.

Statistic (as H-BO1 / H-D7F-3): OLS of y4 on [1, is_pivot] over real + placebo events, CR1 SEs clustered by event UTC date;
diff = the is_pivot coefficient; non-superiority z = (diff - 0.10) / se, p = Phi(z) (H-D7F-3's test, analytic; decisive).
Robustness: date-cluster bootstrap of diff, p_boot = (1 + #draws >= 0.10) / (1 + B). Secondary (reported): gross pivot
drift g4 below +0.05 sigma, z = (mean - 0.05) / se, p = Phi(z).
"""

from __future__ import annotations

import math

import numpy as np
import polars as pl

from ai_trader.research.sigrep import common as C

MARGIN = 0.10
GROSS_BAR = 0.05


def pivot_events_pool(f: pl.DataFrame, sym: str, first_day=None) -> list[dict]:
    from ai_trader.research import breakout_cipher_kalman_study as B

    c = B.cost_frac()
    lc = np.log(f["close"].to_numpy())
    hi = f["high"].to_numpy()
    lo = f["low"].to_numpy()
    sig = f["sigma_next"].to_numpy()
    t_ns = f["event_ts"].dt.epoch("s").to_numpy()
    tab = B._day_table(f)
    D = len(tab["dates"])
    valid = np.zeros(D, bool)
    cprev = np.full(D, np.nan)
    s0 = np.full(D, np.nan)
    r1 = np.full(D, np.nan)
    s1 = np.full(D, np.nan)
    for d in range(1, D):
        if first_day is not None and tab["dates"][d].astype(object) < first_day:
            continue
        a, b = tab["a"][d - 1], tab["b"][d - 1]
        if (tab["dates"][d] - tab["dates"][d - 1]).astype("timedelta64[D]").astype(int) != 1 or b - a != 24:
            continue
        H, L = hi[a:b].max(), lo[a:b].min()
        Cc = math.exp(lc[b - 1])
        sg = sig[b - 1]
        if not (H > L) or not np.isfinite(sg) or sg <= 0 or tab["b"][d] - tab["a"][d] < 1:
            continue
        P = (H + L + Cc) / 3
        valid[d], cprev[d], s0[d], r1[d], s1[d] = True, Cc, sg, 2 * P - L, 2 * P - H
    seg_day = np.array([B.seg_of(x.astype(object)) for x in tab["dates"]])

    def fwd(i: int, side: int) -> dict | None:
        out = {}
        for h in B.BO_H:
            if i + h >= len(lc) or t_ns[i + h] - t_ns[i] != 3600 * h or not np.isfinite(sig[i]) or sig[i] <= 0:
                return None
            g = side * (lc[i + h] - lc[i])
            out[f"y{h}"] = (g - 2 * c) / (sig[i] * math.sqrt(h))
            out[f"g{h}"] = g / (sig[i] * math.sqrt(h))
        return out

    def first_cross(d: int, log_level: float, side: int) -> int | None:
        a, b = tab["a"][d], tab["b"][d]
        x = lc[a:b]
        hit = np.nonzero(x > log_level)[0] if side > 0 else np.nonzero(x < log_level)[0]
        return int(a + hit[0]) if len(hit) else None

    rng = np.random.default_rng(B._seed("BO1", sym))
    pool = {s: np.nonzero(valid & (seg_day == s))[0] for s in B.SEGS}
    rows = []
    for d in np.nonzero(valid)[0]:
        seg = seg_day[d]
        date = tab["dates"][d].astype(object)
        for side, lvl in ((1, r1[d]), (-1, s1[d])):
            if not lvl > 0:                  # S1 = 2P - H <= 0 on an extreme day (never on universe L); no log level
                rows.append({"symbol": sym, "seg": seg, "side": side, "kind": "skip_nonpos", "date": date})
                continue
            i = first_cross(d, math.log(lvl), side)
            if i is None:
                continue
            fr = fwd(i, side)
            if fr is None:
                continue
            k = abs(math.log(lvl / cprev[d])) / s0[d]
            base = {"symbol": sym, "seg": seg, "side": side, "k": k}
            rows.append({**base, "kind": "pivot", "date": date, "hour": int(tab["hrs"][i]), **fr})
            cand = pool[seg][pool[seg] != d]
            got = None
            if len(cand):
                for _ in range(200):
                    dd = int(cand[rng.integers(len(cand))])
                    j = first_cross(dd, math.log(cprev[dd]) + side * k * s0[dd], side)
                    if j is None:
                        continue
                    fp = fwd(j, side)
                    if fp is None:
                        continue
                    got = {**base, "kind": "placebo", "date": tab["dates"][dd].astype(object), "hour": int(tab["hrs"][j]), **fp}
                    break
            if got is not None:
                rows.append(got)
            else:
                rows[-1]["no_placebo"] = True
            j = first_cross(d, math.log(cprev[d]) - side * k * s0[d], -side)
            if j is not None:
                fm = fwd(j, -side)
                if fm is not None:
                    rows.append({**base, "side": -side, "kind": "mirror", "date": date, "hour": int(tab["hrs"][j]), **fm})
    return rows


def to_frame(rows: list[dict]) -> pl.DataFrame:
    if not rows:
        return pl.DataFrame()
    cols = ["symbol", "seg", "side", "k", "kind", "date", "hour", "y4", "g4", "y12", "g12", "no_placebo"]
    return pl.DataFrame([{c: r.get(c) for c in cols} for r in rows], schema_overrides={"no_placebo": pl.Boolean})


def arm_stat(ev: pl.DataFrame, h: int = 4, n_boot: int = C.N_BOOT, seed: int = C.SEED) -> dict:
    from ai_trader.research.breakout_cipher_kalman_study import cluster_ols

    piv = ev.filter(pl.col("kind") == "pivot")
    plc = ev.filter(pl.col("kind") == "placebo")
    if piv.height < 30 or plc.height < 30:
        return {"n_pivot": piv.height, "n_placebo": plc.height, "empty": True}
    dnum = lambda s: np.array([x.toordinal() for x in s.to_list()])  # noqa: E731
    yp, yq = piv[f"y{h}"].to_numpy(), plc[f"y{h}"].to_numpy()
    gp_, gq_ = dnum(piv["date"]), dnum(plc["date"])
    y = np.r_[yp, yq]
    X = np.c_[np.ones(len(y)), np.r_[np.ones(len(yp)), np.zeros(len(yq))]]
    b, se = cluster_ols(y, X, np.r_[gp_, gq_])
    diff, se_d = float(b[1]), float(se[1])
    z = (diff - MARGIN) / se_d if se_d > 0 else float("nan")
    p = 1.0 - C.norm_sf(z) if np.isfinite(z) else None              # Phi(z): H1 diff < margin
    g = piv[f"g{h}"].to_numpy()
    bg, sg = cluster_ols(g, np.ones((len(g), 1)), gp_)
    zg = (float(bg[0]) - GROSS_BAR) / float(sg[0]) if sg[0] > 0 else float("nan")
    pn, sn = cluster_ols(yp, np.ones((len(yp), 1)), gp_)
    # date-cluster bootstrap of diff
    allg = np.unique(np.r_[gp_, gq_])
    gi = {x: i for i, x in enumerate(allg)}
    ip = np.array([gi[x] for x in gp_])
    iq = np.array([gi[x] for x in gq_])
    G = len(allg)
    Sp, Np = np.bincount(ip, weights=yp, minlength=G), np.bincount(ip, minlength=G).astype(float)
    Sq, Nq = np.bincount(iq, weights=yq, minlength=G), np.bincount(iq, minlength=G).astype(float)
    rng = np.random.default_rng(seed + 41)
    w = rng.multinomial(G, np.full(G, 1.0 / G), size=n_boot).astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        draws = (w @ Sp) / (w @ Np) - (w @ Sq) / (w @ Nq)
    d_ = draws[np.isfinite(draws)]
    p_boot = float((1 + np.sum(d_ >= MARGIN)) / (1 + len(d_)))
    return {"n_pivot": piv.height, "n_placebo": plc.height, "n_dates": int(piv["date"].n_unique()), "n_symbols": int(piv["symbol"].n_unique()),
            "diff": diff, "se": se_d, "t_vs_placebo": diff / se_d if se_d > 0 else None, "z": z, "p": p, "p_boot": p_boot,
            "diff_ci95": [float(np.quantile(d_, 0.025)), float(np.quantile(d_, 0.975))],
            "pivot_mean_net": float(pn[0]), "pivot_t_net": float(pn[0] / sn[0]) if sn[0] > 0 else None,
            "placebo_mean_net": float(yq.mean()), "pivot_mean_gross": float(bg[0]), "gross_se": float(sg[0]),
            "gross_z": zg, "gross_p": 1.0 - C.norm_sf(zg) if np.isfinite(zg) else None,
            "k_median": float(piv["k"].median()), "no_placebo": int(piv["no_placebo"].fill_null(False).sum()) if "no_placebo" in piv.columns else 0}


def rule(st: dict, alpha: float = 0.05) -> dict:
    if not st or st.get("empty"):
        return {"pass": False, "fail": False, "p": None}
    p_opp = C.norm_sf(st["z"]) if np.isfinite(st["z"]) else None     # H1' diff > margin
    return {"pass": bool(st["p"] is not None and st["p"] < alpha), "fail": bool(p_opp is not None and p_opp < alpha), "p": st["p"], "p_opp": p_opp,
            "p_analytic": st["p"], "p_boot": st["p_boot"]}
