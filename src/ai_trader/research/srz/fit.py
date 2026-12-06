"""SRZ stage A / stage B statistics (registered H-SRZ-1..8; research/hypotheses_pending/SRZ.yaml), the frozen card models and
the descriptive lenses.

    python scripts/ops/governor.py run --mb 1500 --slots heavy --threads 2 --name srz -- \
        uv run python -m ai_trader.research.srz.fit stageA      # in-sample only; writes out/stageA.json + descriptive tables
        uv run python -m ai_trader.research.srz.fit stageB      # one clean_holdout read per stage-A passer (logged)
        uv run python -m ai_trader.research.srz.fit card        # frozen in-sample card models -> data/models/srz/card_v1.json
        uv run python -m ai_trader.research.srz.fit record      # result rows (after stage B)

Distance-only reference p_base: GLM-L (FPT S1) touch probabilities at k in {0.5, 1, 1.5, 2, 3} sig_h for the row's origin
(out-of-fold in-sample: cache/stageA/glm_l/oof.npy; frozen stage-B fit in the holdout: cache/stageB/glm_l.npy), carried to
the zone distance d_h = d sig_1 / sig_h by logit p_base = logit AT(d_h) + r(d_h), r = logit GLM-L - logit AT on the grid,
linear in k and constant outside [0.5, 3] (AT = the Student-t mixture 2 sf_t(d / c, nu) with the same fold's (nu, c)).
"""

from __future__ import annotations

import json
import math
import sys

import numpy as np
import polars as pl
from scipy import optimize, special, stats

from ai_trader.research.fpt import analytic as A
from ai_trader.research.fpt import common as C
from ai_trader.research.srz import build as B
from ai_trader.research.srz import outcomes as O
from ai_trader.research.srz.zones import GROUPS

KGRID = np.array(C.K)
HS = (4, 24)
DIST_KNOTS = np.log([0.3, 0.5, 0.8, 1.3, 2.2])  # registered natural cubic spline (4 df) in log d, approach rows
CARD_KNOTS = np.log([0.2, 0.5, 1.0, 2.0, 4.0])
L2 = 1e-3
D_MIN, D_MAX = 0.25, 3.0
CARD_D = (0.1, 6.0)
CARD_SUB = 0.35
TOST_MARGIN = 0.20
MODEL_VERSION = "srz-card-v1"


def out_dir():
    return B.sub("out")


# ------------------------------------------------------------------ basics


def rcs(x: np.ndarray, knots: np.ndarray) -> np.ndarray:
    """Restricted (natural) cubic spline basis (Harrell): [x, s_1..s_{K-2}], linear beyond the outer knots."""
    k = knots
    K = len(k)
    cols = [x]
    norm = (k[-1] - k[0]) ** 2

    def p3(v):
        return np.maximum(v, 0.0) ** 3

    for j in range(K - 2):
        s = (p3(x - k[j]) - p3(x - k[K - 2]) * (k[K - 1] - k[j]) / (k[K - 1] - k[K - 2])
             + p3(x - k[K - 1]) * (k[K - 2] - k[j]) / (k[K - 1] - k[K - 2]))
        cols.append(s / norm)
    return np.stack(cols, 1)


def logit(p):
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1 - 1e-6)
    return np.log(p) - np.log1p(-p)


def logistic_l2(X: np.ndarray, y: np.ndarray, off: np.ndarray, l2: float = L2, w0: np.ndarray | None = None) -> np.ndarray:
    """L2 logistic (intercept unpenalised) with an offset; X standardised float32. Returns [w..., b]."""
    n, p = X.shape
    y = y.astype(np.float32)

    def f(th):
        z = (X @ th[:p].astype(np.float32)).astype(np.float64) + off + th[p]
        g = (special.expit(z) - y).astype(np.float32)
        return ((np.logaddexp(0, z) - y * z).mean() + 0.5 * l2 * th[:p] @ th[:p],
                np.concatenate([(X.T @ g).astype(np.float64) / n + l2 * th[:p], [float(g.mean())]]))

    x0 = np.zeros(p + 1) if w0 is None else w0
    return optimize.minimize(f, x0, jac=True, method="L-BFGS-B", options={"maxiter": 300}).x


def predict(X, th, off):
    return special.expit((X @ th[:-1].astype(np.float32)).astype(np.float64) + off + th[-1])


def std_stats(X, rows):
    Xr = X[rows] if rows is not None and not (rows.dtype == bool and rows.all()) else X
    mu = np.nanmean(Xr, 0, dtype=np.float64)
    sd = np.nanstd(Xr, 0, dtype=np.float64)
    return mu, np.where(sd > 1e-9, sd, 1.0)


def apply_std(X, st):
    Z = np.array(X, dtype=np.float32, copy=True)
    Z -= st[0].astype(np.float32)
    Z /= st[1].astype(np.float32)
    return np.nan_to_num(Z, nan=0.0, copy=False)


def logit_cluster(X: np.ndarray, y: np.ndarray, off: np.ndarray, cl: np.ndarray, names: list[str]) -> dict:
    """Unpenalised logistic (Newton) with an offset; coefficients with UTC-day cluster-robust sandwich SEs (G / (G - 1))."""
    Xc = np.column_stack([np.ones(len(y)), X]).astype(np.float64)
    th = np.zeros(Xc.shape[1])
    for _ in range(50):
        p = special.expit(Xc @ th + off)
        W = p * (1 - p)
        g = Xc.T @ (y - p)
        Hm = (Xc * W[:, None]).T @ Xc
        step = np.linalg.solve(Hm + 1e-9 * np.eye(len(th)), g)
        th += step
        if np.max(np.abs(step)) < 1e-9:
            break
    p = special.expit(Xc @ th + off)
    Hm = (Xc * (p * (1 - p))[:, None]).T @ Xc
    Ai = np.linalg.inv(Hm)
    sc = Xc * (y - p)[:, None]
    u, inv = np.unique(cl, return_inverse=True)
    S = np.zeros((len(u), Xc.shape[1]))
    np.add.at(S, inv, sc)
    G = len(u)
    V = Ai @ (S.T @ S) @ Ai * G / (G - 1)
    se = np.sqrt(np.diag(V))
    nm = ["const", *names]
    return {"coef": dict(zip(nm, th.tolist(), strict=True)), "se": dict(zip(nm, se.tolist(), strict=True)),
            "z": dict(zip(nm, (th / se).tolist(), strict=True)), "n": int(len(y)), "clusters": G,
            "mean_y": float(y.mean()), "mean_p": float(p.mean())}


def daily(x, ts):
    return C.daily_mean(np.asarray(x, dtype=float), np.asarray(ts, dtype=np.int64))


def holm(ps):
    from ai_trader.research.fpt.s12 import holm as h

    return h(list(ps))


# ------------------------------------------------------------------ the distance-only reference


def _data(seg: str) -> dict:
    """The FPT data arrays SRZ needs (cached as a small npz: the full FPT file holds X / Y / E for every origin)."""
    p = out_dir() / f"fptdata_{seg}.npz"
    if p.is_file():
        d = np.load(p, allow_pickle=False)
        return {k: d[k] for k in d.files}
    d = np.load(C.sub("cache") / f"data_{seg}.npz", allow_pickle=False)
    out = {k: d[k] for k in ("ts", "sym", "v0vol", "cell")}
    out["Dn"] = d["Dn"][:, [6, 11]].copy()  # (k = 1, h = 4) and (k = 1, h = 24): sig_h / sig_1
    names = [str(x) for x in d["names"]]
    X = d["X"]
    for nm in ("fund_z90", "oi24", "oi_ok"):
        out[nm] = X[:, names.index(nm)].astype(np.float32)
    del X
    np.savez(p, **out)
    return out


def at_params(seg: str, ts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(nu, c) per row and horizon index (rows x 3 for 1 / 4 / 24 h): fold-specific in-sample, the stage-B fit in the holdout."""
    from ai_trader.research.fpt import s12

    nu = np.full((len(ts), 3), np.nan)
    cc = np.full((len(ts), 3), np.nan)
    if seg == "is":
        for k, _fit, _val, test in s12.folds(ts):
            tf = json.loads((s12.cache("stageA", "at") / f"fold{k}.json").read_text())["tfit"]
            for i, h in enumerate(C.H_HOURS):
                nu[test, i], cc[test, i] = tf[str(h)]["nu"], tf[str(h)]["c"]
    else:
        tf = stageB_t()
        for i, h in enumerate(C.H_HOURS):
            nu[:, i], cc[:, i] = tf[h]["nu"], tf[h]["c"]
    return nu, cc


def stageB_t() -> dict:
    """The stage-B t fit FPT used for its holdout predictions (refitted deterministically; cached)."""
    from ai_trader.research.fpt import s12

    p = out_dir() / "stageB_tfit.json"
    if p.is_file():
        return {int(k): v for k, v in json.loads(p.read_text()).items()}
    dis = s12.build_data("is")
    fit, _val = s12.stageB_split(dis["ts"])
    tf = s12.fit_at(dis, fit & s12.subsample(len(dis["ts"])))
    C.write_json(p, {str(k): v for k, v in tf.items()})
    return tf


def glm_probs(seg: str) -> np.ndarray:
    from ai_trader.research.fpt import s12

    if seg == "is":
        return np.load(s12.cache("stageA", "glm_l") / "oof.npy").astype(np.float32)
    return np.load(s12.cache("stageB") / "glm_l.npy").astype(np.float32)


def p_base(Pg: np.ndarray, nu: np.ndarray, cc: np.ndarray, idx: np.ndarray, side: np.ndarray, h: int, dh: np.ndarray) -> np.ndarray:
    """Distance-only touch probability at d_h (sig_h units) for rows idx of the FPT data arrays."""
    hi = C.H_HOURS.index(h)
    si = np.where(side > 0, 0, 1)
    cols = np.array([[hi * 10 + ki * 2 + s for ki in range(len(KGRID))] for s in (0, 1)])  # target_names order
    G = Pg[idx[:, None], cols[si]].astype(np.float64)  # rows x 5
    n_, c_ = nu[idx, hi][:, None], cc[idx, hi][:, None]
    atg = np.minimum(1.0, 2.0 * stats.t.sf(KGRID[None, :] / c_, n_))
    r = logit(G) - logit(atg)
    j = np.clip(np.searchsorted(KGRID, dh) - 1, 0, len(KGRID) - 2)
    x0, x1 = KGRID[j], KGRID[j + 1]
    wgt = np.clip((dh - x0) / (x1 - x0), 0.0, 1.0)
    rr = r[np.arange(len(dh)), j] * (1 - wgt) + r[np.arange(len(dh)), j + 1] * wgt
    at = np.minimum(1.0, 2.0 * stats.t.sf(dh / c_[:, 0], n_[:, 0]))
    return special.expit(logit(at) + rr)


def _row_index(data_ts: np.ndarray, data_sym: np.ndarray, ts: np.ndarray, j: np.ndarray) -> np.ndarray:
    key = data_ts.astype(np.int64) * 64 + data_sym.astype(np.int64)
    q = ts.astype(np.int64) * 64 + j.astype(np.int64)
    i = np.searchsorted(key, q)
    i = np.clip(i, 0, len(key) - 1)
    return np.where(key[i] == q, i, -1)


# ------------------------------------------------------------------ approach rows


def approach(seg: str, d_rng=(D_MIN, D_MAX), ranks=(0,), sub: float = 1.0) -> dict:
    """Approach rows with labels, p_base at 4 h / 24 h and the zone / context features (sub < 1: a deterministic share of
    origin hours, for memory)."""
    import gc

    cols = ["ts", "j", "side", "rank", "d_near", "fh", "conf", "groups", "age_h", "ptests", "width", "n_mem", "major"]
    fs = sorted(B.sub(f"rows_{seg}").glob("*.parquet"))
    rows = pl.concat([pl.scan_parquet(f).select(cols).filter(pl.col("rank").is_in(list(ranks)) & (pl.col("d_near") >= d_rng[0])
                                                             & (pl.col("d_near") <= d_rng[1]) & (pl.col("fh") != -1)).collect()
                      for f in fs])
    if sub < 1.0:
        hrs = rows["ts"].to_numpy() // C.HOUR
        rows = rows.filter(pl.Series((hrs * 2654435761 % 1000) < sub * 1000))
    dat = _data(seg)
    order = np.lexsort((dat["sym"], dat["ts"]))
    if not np.all(order == np.arange(len(order))):
        raise ValueError("FPT data arrays not sorted by (ts, sym)")
    idx = _row_index(dat["ts"], dat["sym"], rows["ts"].to_numpy(), rows["j"].to_numpy())
    rows = rows.filter(pl.Series(idx >= 0))
    idx = idx[idx >= 0]
    Pg = glm_probs(seg)
    nu, cc = at_params(seg, dat["ts"])
    side = rows["side"].to_numpy().astype(np.int64)
    d = rows["d_near"].to_numpy().astype(np.float64)
    fh = rows["fh"].to_numpy()
    out = {"rows": rows, "idx": idx, "ts": rows["ts"].to_numpy(), "side": side, "d": d}
    for h in HS:
        ratio = dat["Dn"][idx, 0] if h == 4 else dat["Dn"][idx, 1]  # (k = 1, h) -> sig_h / sig_1
        dh = d / ratio.astype(np.float64)
        ok = np.isfinite(Pg[idx, (C.H_HOURS.index(h)) * 10]) & np.isfinite(dh)
        dsafe = np.where(np.isfinite(dh), dh, 1.0)
        pb = np.full(len(idx), np.nan)
        for a in range(0, len(idx), 200_000):
            sl = slice(a, a + 200_000)
            pb[sl] = p_base(Pg, nu, cc, idx[sl], side[sl], h, dsafe[sl])
        pb = np.where(ok, pb, np.nan)
        out[f"pb{h}"] = pb
        out[f"dh{h}"] = dh
        out[f"y{h}"] = ((fh >= 1) & (fh <= h)).astype(np.float64)
    out["v0vol"] = dat["v0vol"][idx]
    out["fund_z90"], out["oi24"], out["oi_ok"] = dat["fund_z90"][idx], dat["oi24"][idx], dat["oi_ok"][idx]
    del Pg, dat, nu, cc
    gc.collect()
    return out


def zone_X(rows: pl.DataFrame) -> tuple[np.ndarray, list[str]]:
    g = rows["groups"].to_numpy().astype(np.int64)
    conf = rows["conf"].to_numpy()
    cols = {"conf2": conf == 2, "conf3": conf == 3, "conf4p": conf >= 4}
    for i, nm in enumerate(GROUPS):
        cols[f"g_{nm}"] = (g >> i) & 1
    cols["log_age"] = np.log1p(rows["age_h"].to_numpy())
    cols["log_tests"] = np.log1p(np.minimum(rows["ptests"].to_numpy(), 10))
    cols["width"] = rows["width"].to_numpy()
    cols["log_mem"] = np.log(rows["n_mem"].to_numpy())
    cols["major"] = rows["major"].to_numpy()
    return np.stack([np.asarray(v, dtype=np.float32) for v in cols.values()], 1), list(cols)


def dist_X(d: np.ndarray, side: np.ndarray, knots=DIST_KNOTS) -> tuple[np.ndarray, list[str]]:
    b = rcs(np.log(d), knots)
    up = (side > 0)[:, None].astype(np.float64)
    X = np.concatenate([b * up, b * (1 - up), up], 1).astype(np.float32)
    nb = b.shape[1]
    return X, [f"up_s{i}" for i in range(nb)] + [f"dn_s{i}" for i in range(nb)] + ["up"]


def card_X(d, side, ts, v0vol, rows: pl.DataFrame) -> tuple[np.ndarray, list[str]]:
    Xd, dn = dist_X(d, side, CARD_KNOTS)
    Xc, cn = ctx_X(ts, v0vol)
    Xz, zn = zone_X(rows)
    r1 = (rows["rank"].to_numpy() == 1).astype(np.float32)[:, None]
    return np.concatenate([Xd, Xc, Xz, r1], 1), dn + cn + zn + ["rank1"]


def ctx_X(ts: np.ndarray, v0vol: np.ndarray) -> tuple[np.ndarray, list[str]]:
    hr = (ts // C.HOUR) % 24
    dow = ((ts // C.DAY) + 3) % 7  # 0 = Monday
    cols = {"vol_low": v0vol == 0, "vol_high": v0vol == 2, "hb_6": (hr >= 6) & (hr < 12), "hb_12": (hr >= 12) & (hr < 18),
            "hb_18": hr >= 18, "weekend": dow >= 5}
    return np.stack([np.asarray(v, dtype=np.float32) for v in cols.values()], 1), list(cols)


# ------------------------------------------------------------------ H-SRZ-1 / 2


def h1_stageA(ap: dict) -> dict:
    from ai_trader.research.nne.validity import blocked_kfold

    ts = ap["ts"]
    Xd, _ = dist_X(ap["d"], ap["side"])
    Xz, zn = zone_X(ap["rows"])
    Xf = np.concatenate([Xd, Xz], 1)
    ll = {m: {h: np.full(len(ts), np.nan) for h in HS} for m in ("dist", "zone")}
    coefs = []
    for f in blocked_kfold(ts, k=5):
        tr, te = f.train, f.test
        for h in HS:
            y, pb = ap[f"y{h}"], ap[f"pb{h}"]
            ok = np.isfinite(pb)
            off = logit(np.where(ok, pb, 0.5))
            for m, X in (("dist", Xd), ("zone", Xf)):
                st = std_stats(X, tr & ok)
                th = logistic_l2(apply_std(X[tr & ok], st), y[tr & ok], off[tr & ok])
                p = predict(apply_std(X[te & ok], st), th, off[te & ok])
                ll[m][h][te & ok] = C.logloss(p, y[te & ok])
                if m == "zone":
                    coefs.append({"fold": f.k, "h": h, **dict(zip(zn, (th[Xd.shape[1]:-1] / st[1][Xd.shape[1]:]).tolist(), strict=True))})
    diff = np.nanmean(np.stack([ll["zone"][h] - ll["dist"][h] for h in HS], 1), 1)
    r = C.nw_mean(daily(diff, ts))
    r["p"] = float(stats.norm.cdf(r["t"]))
    base_ll = {h: float(np.nanmean(C.logloss(ap[f"pb{h}"], ap[f"y{h}"]))) for h in HS}
    return {"stat": r, "mean_ll": {m: {h: float(np.nanmean(v)) for h, v in d_.items()} for m, d_ in ll.items()},
            "mean_ll_pbase": base_ll, "rel_gain_pct": {h: 100 * (1 - np.nanmean(ll["zone"][h]) / np.nanmean(ll["dist"][h])) for h in HS},
            "n_rows": int(len(ts)), "n_days": int(len(np.unique(ts // C.DAY))), "coef_fold_mean_per_sd": _mean_coefs(coefs)}


def _mean_coefs(rows: list[dict]) -> dict:
    out = {}
    for h in HS:
        rr = [r for r in rows if r["h"] == h]
        if rr:
            out[h] = {k: float(np.mean([r[k] for r in rr])) for k in rr[0] if k not in ("fold", "h")}
    return out


def h1_stageB(ap_is: dict, ap_ho: dict) -> dict:
    Xd_i, _ = dist_X(ap_is["d"], ap_is["side"])
    Xz_i, _ = zone_X(ap_is["rows"])
    Xd_h, _ = dist_X(ap_ho["d"], ap_ho["side"])
    Xz_h, _ = zone_X(ap_ho["rows"])
    ll = {m: {} for m in ("dist", "zone")}
    for h in HS:
        oki, okh = np.isfinite(ap_is[f"pb{h}"]), np.isfinite(ap_ho[f"pb{h}"])
        offi, offh = logit(np.where(oki, ap_is[f"pb{h}"], .5)), logit(np.where(okh, ap_ho[f"pb{h}"], .5))
        for m, Xi, Xh in (("dist", Xd_i, Xd_h), ("zone", np.concatenate([Xd_i, Xz_i], 1), np.concatenate([Xd_h, Xz_h], 1))):
            st = std_stats(Xi, oki)
            th = logistic_l2(apply_std(Xi, st)[oki], ap_is[f"y{h}"][oki], offi[oki])
            v = np.full(len(okh), np.nan)
            v[okh] = C.logloss(predict(apply_std(Xh, st)[okh], th, offh[okh]), ap_ho[f"y{h}"][okh])
            ll[m][h] = v
    diff = np.nanmean(np.stack([ll["zone"][h] - ll["dist"][h] for h in HS], 1), 1)
    r = C.nw_mean(daily(diff, ap_ho["ts"]))
    r["p"] = float(stats.norm.cdf(r["t"]))
    return {"stat": r, "mean_ll": {m: {h: float(np.nanmean(v)) for h, v in d_.items()} for m, d_ in ll.items()},
            "rel_gain_pct": {h: 100 * (1 - np.nanmean(ll["zone"][h]) / np.nanmean(ll["dist"][h])) for h in HS},
            "n_rows": int(len(ap_ho["ts"])), "n_days": int(len(np.unique(ap_ho["ts"] // C.DAY)))}


def h2(ap: dict) -> dict:
    conf = ap["rows"]["conf"].to_numpy()
    sel = (conf >= 2) & np.isfinite(ap["pb24"])
    x = ap["y24"][sel] - ap["pb24"][sel]
    r = C.nw_mean(daily(x, ap["ts"][sel]))
    r["p"] = float(stats.norm.sf(r["t"]))
    return {"stat": r, "n_rows": int(sel.sum()), "touch_rate": float(ap["y24"][sel].mean()), "p_base_mean": float(ap["pb24"][sel].mean())}


def interp_check(seg: str, ks=(0.75, 1.25, 2.5)) -> list[dict]:
    """Off-grid vol barriers on every FPT origin: realised touch - p_base (the interpolation error of the reference)."""
    from ai_trader.research.fpt import labels as LB

    dat = _data(seg)
    Pg = glm_probs(seg)
    nu, cc = at_params(seg, dat["ts"])
    lab = LB.load_hourly(["ts", "sym", "s", "lf1", "lf4", "lf24", "U4", "D4", "U24", "D24"], "labels_h" if seg == "is" else "labels_ho")
    lab = lab.sort(["ts", "sym"])
    idx = _row_index(dat["ts"], dat["sym"], lab["ts"].to_numpy(), lab["sym"].to_numpy())
    ok = idx >= 0
    lab, idx = lab.filter(pl.Series(ok)), idx[ok]
    from ai_trader.research.fpt import targets as TG

    sig = TG.sig_cols(lab)
    out = []
    for h in HS:
        for side, col in ((1, f"U{h}"), (-1, f"D{h}")):
            ext = lab[col].to_numpy().astype(np.float64)
            good = np.isfinite(ext) & np.isfinite(Pg[idx, C.H_HOURS.index(h) * 10])
            for k in ks:
                y = (side * ext >= k * sig[h]).astype(np.float64)
                p = p_base(Pg, nu, cc, idx[good], np.full(good.sum(), side), h, np.full(good.sum(), k))
                out.append({"seg": seg, "h": h, "side": side, "k": k, "rate": float(y[good].mean()), "p_base": float(p.mean()),
                            "diff": float(y[good].mean() - p.mean())})
    return out


# ------------------------------------------------------------------ hold / break events


def load_events(seg: str) -> pl.DataFrame:
    cols = ["ts", "side", "s", "kind", "q", "code", "tmin", "tres", "over_log", "p_null", "d_near", "width", "conf", "groups", "age_h",
            "ptests", "mv4", "sym"]
    fs = sorted(B.sub(f"events_{seg}").glob("*.parquet"))
    return pl.concat([pl.read_parquet(f, columns=cols) for f in fs], how="diagonal_relaxed")


def hold_design(ev: pl.DataFrame, seg: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str], pl.DataFrame]:
    """Registered hold model design on resolved zone events: X, y, offset, day clusters, names, and the rows."""
    z = ev.filter((pl.col("kind") == "zone") & pl.col("code").is_in([O.HOLD, O.BREAK]))
    dat = _data(seg)
    syms = [str(s) for s in C.load_panel_is(("symbols",))["symbols"]]
    j = np.array([syms.index(s) for s in z["sym"].to_list()])
    idx = _row_index(dat["ts"], dat["sym"], z["ts"].to_numpy(), j)
    keep = idx >= 0
    z, idx = z.filter(pl.Series(keep)), idx[keep]
    ts = z["ts"].to_numpy()
    s = z["s"].to_numpy().astype(np.float64)
    side = z["side"].to_numpy().astype(np.float64)
    w = z["width"].to_numpy().astype(np.float64)
    touch_us = ts + z["tmin"].to_numpy().astype(np.int64) * 60_000_000
    dow = ((touch_us // C.DAY) + 3) % 7
    hr = (ts // C.HOUR) % 24
    v0 = dat["v0vol"][idx]
    cols = {
        "conf": np.minimum(z["conf"].to_numpy(), 4) - 1,
        "first": (z["ptests"].to_numpy() == 0).astype(float),
        "vol_low": (v0 == 0).astype(float), "vol_high": (v0 == 2).astype(float),
        "speed": np.clip(side * z["mv4"].to_numpy().astype(np.float64) / (2 * s), -4, 4),
        "weekend": (dow >= 5).astype(float),
        "up": (side > 0).astype(float), "log_w": np.log(w + 0.05), "d": z["d_near"].to_numpy().astype(np.float64),
        "hb_6": ((hr >= 6) & (hr < 12)).astype(float), "hb_12": ((hr >= 12) & (hr < 18)).astype(float), "hb_18": (hr >= 18).astype(float),
    }
    X = np.stack([np.nan_to_num(np.asarray(v, dtype=np.float64)) for v in cols.values()], 1)
    y = (z["code"].to_numpy() == O.HOLD).astype(np.float64)
    off = logit(z["p_null"].to_numpy())
    z = z.with_columns(pl.Series("v0vol", v0), pl.Series("fund_z90", dat["fund_z90"][idx]), pl.Series("oi24", dat["oi24"][idx]),
                       pl.Series("oi_ok", dat["oi_ok"][idx]), pl.Series("touch_us", touch_us))
    return X, y, off, ts // C.DAY, list(cols), z


def h3(ev: pl.DataFrame) -> dict:
    res = ev.filter(pl.col("code").is_in([O.HOLD, O.BREAK]))
    zz = res.filter(pl.col("kind") == "zone")
    pp = res.filter(pl.col("kind") == "placebo")
    dz = zz.with_columns(((pl.col("code") == O.HOLD).cast(pl.Float64) - pl.col("p_null")).alias("x"), (pl.col("ts") // C.DAY).alias("day")) \
        .group_by("day").agg(pl.col("x").mean().alias("z"))
    dp = pp.with_columns(((pl.col("code") == O.HOLD).cast(pl.Float64) - 0.5).alias("x"), (pl.col("ts") // C.DAY).alias("day")) \
        .group_by("day").agg(pl.col("x").mean().alias("p"))
    m = dz.join(dp, on="day", how="inner").sort("day")
    r = C.nw_mean((m["z"] - m["p"]).to_numpy())
    r["p"] = float(stats.norm.cdf(r["t"]))
    return {"stat": r, "zone_hold": float((zz["code"] == O.HOLD).mean()), "zone_p_null": float(zz["p_null"].mean()),
            "placebo_hold": float((pp["code"] == O.HOLD).mean()), "n_zone": zz.height, "n_placebo": pp.height, "n_days": m.height,
            "zone_minus_null": float(m["z"].mean()), "placebo_minus_half": float(m["p"].mean())}


def hold_tests(fit: dict) -> dict:
    z, se = fit["z"], fit["se"]
    out = {}
    for hid, nm, alt in (("H-SRZ-4", "conf", "greater"), ("H-SRZ-5", "first", "greater"), ("H-SRZ-6", "vol_high", "less"),
                         ("H-SRZ-7", "speed", "less")):
        p = float(stats.norm.sf(z[nm])) if alt == "greater" else float(stats.norm.cdf(z[nm]))
        pc = float(stats.norm.cdf(z[nm])) if alt == "greater" else float(stats.norm.sf(z[nm]))
        out[hid] = {"coef": fit["coef"][nm], "se": se[nm], "z": z[nm], "p": p, "p_contra": pc, "term": nm}
    b, s_ = fit["coef"]["weekend"], fit["se"]["weekend"]
    p_lo = float(stats.norm.sf((b + TOST_MARGIN) / s_))
    p_hi = float(stats.norm.cdf((b - TOST_MARGIN) / s_))
    out["H-SRZ-8"] = {"coef": b, "se": s_, "z": b / s_, "p": max(p_lo, p_hi), "p_lower": p_lo, "p_upper": p_hi, "margin": TOST_MARGIN,
                      "p_contra": float(min(stats.norm.sf((b - TOST_MARGIN) / s_), stats.norm.cdf((b + TOST_MARGIN) / s_))),
                      "term": "weekend"}
    return out


# ------------------------------------------------------------------ descriptive lenses (no verdicts)


def lenses_touch(ap: dict) -> pl.DataFrame:
    rows = ap["rows"]
    g = rows["groups"].to_numpy().astype(np.int64)
    base = pl.DataFrame({"ts": ap["ts"], "y4": ap["y4"], "pb4": ap["pb4"], "y24": ap["y24"], "pb24": ap["pb24"],
                         "conf": np.minimum(rows["conf"].to_numpy(), 4), "v0vol": ap["v0vol"],
                         "ptests": np.minimum(rows["ptests"].to_numpy(), 3), "side": ap["side"],
                         "dbin": np.digitize(ap["d"], [0.5, 1.0, 1.5, 2.0])}).filter(pl.col("pb24").is_not_nan())
    for i, nm in enumerate(GROUPS):
        base = base.with_columns(pl.Series(f"g_{nm}", ((g >> i) & 1).astype(bool)[np.isfinite(ap["pb24"])]))
    frames = []
    for lens in ("conf", "v0vol", "ptests", "side", "dbin", *[f"g_{nm}" for nm in GROUPS]):
        t = base.group_by(lens).agg(pl.len().alias("n"), pl.col("y4").mean().alias("touch4"), pl.col("pb4").mean().alias("pbase4"),
                                    pl.col("y24").mean().alias("touch24"), pl.col("pb24").mean().alias("pbase24"))
        frames.append(t.rename({lens: "level"}).with_columns(pl.lit(lens).alias("lens"), pl.col("level").cast(pl.Utf8)))
    return pl.concat(frames).with_columns((pl.col("touch24") / pl.col("pbase24")).alias("ratio24"),
                                          (pl.col("touch4") / pl.col("pbase4")).alias("ratio4")).sort("lens", "level")


def lenses_hold(z: pl.DataFrame, ev: pl.DataFrame) -> pl.DataFrame:
    g = z["groups"].to_numpy().astype(np.int64)
    hr = (z["ts"].to_numpy() // C.HOUR) % 24
    dow = ((z["touch_us"].to_numpy() // C.DAY) + 3) % 7
    fz = z["fund_z90"].to_numpy()
    oi = np.where(z["oi_ok"].to_numpy() > 0, z["oi24"].to_numpy(), np.nan)
    sp = np.clip(z["side"].to_numpy() * z["mv4"].to_numpy() / (2 * z["s"].to_numpy()), -4, 4)
    base = z.select("ts", "code", "p_null", "over_log", "s", "tres").with_columns(
        (pl.col("code") == O.HOLD).cast(pl.Float64).alias("hold"), (pl.col("over_log") / pl.col("s")).alias("over"),
        pl.Series("conf", np.minimum(z["conf"].to_numpy(), 4)), pl.Series("v0vol", z["v0vol"].to_numpy()),
        pl.Series("ptests", np.minimum(z["ptests"].to_numpy(), 3)), pl.Series("side", z["side"].to_numpy()),
        pl.Series("hblock", (hr // 6) * 6), pl.Series("weekend", dow >= 5),
        pl.Series("speed_bin", np.digitize(sp, [-1, 0, 1, 2])),
        pl.Series("fund_t", np.where(np.isfinite(fz), np.digitize(fz, [-1, 1]), -1)),
        pl.Series("oi24_t", np.where(np.isfinite(oi), np.digitize(oi, [-0.02, 0.02]), -1)))
    for i, nm in enumerate(GROUPS):
        base = base.with_columns(pl.Series(f"g_{nm}", ((g >> i) & 1).astype(bool)))
    frames = []
    for lens in ("conf", "v0vol", "ptests", "side", "hblock", "weekend", "speed_bin", "fund_t", "oi24_t", *[f"g_{nm}" for nm in GROUPS]):
        t = base.group_by(lens).agg(pl.len().alias("n"), pl.col("hold").mean().alias("hold"), pl.col("p_null").mean().alias("p_null"),
                                    pl.col("over").filter(pl.col("code") == O.BREAK).median().alias("overshoot_break_med"),
                                    pl.col("tres").median().alias("min_to_resolve_med"))
        frames.append(t.rename({lens: "level"}).with_columns(pl.lit(lens).alias("lens"), pl.col("level").cast(pl.Utf8)))
    pp = ev.filter((pl.col("kind") == "placebo") & pl.col("code").is_in([O.HOLD, O.BREAK]))
    pt = pp.group_by("q").agg(pl.len().alias("n"), (pl.col("code") == O.HOLD).mean().alias("hold"), pl.lit(0.5).alias("p_null"),
                              (pl.col("over_log") / pl.col("s")).filter(pl.col("code") == O.BREAK).median().alias("overshoot_break_med"),
                              pl.col("tres").median().cast(pl.Float64).alias("min_to_resolve_med"))
    frames.append(pt.rename({"q": "level"}).with_columns(pl.lit("placebo_q").alias("lens"), pl.col("level").cast(pl.Utf8)))
    return pl.concat(frames, how="diagonal_relaxed").sort("lens", "level")


def event_counts(ev: pl.DataFrame) -> list[dict]:
    t = ev.group_by("kind", "code").agg(pl.len().alias("n")).sort("kind", "code")
    names = {O.HOLD: "hold", O.BREAK: "break", O.UNRES: "unresolved", O.CENS_TOUCHMIN: "cens_touch_minute", O.CENS_SAME: "cens_same_minute",
             O.CENS_GAP: "cens_gap", O.CENS_NOTOUCH: "cens_no_1m_touch"}
    return [{"kind": r["kind"], "code": names[r["code"]], "n": r["n"]} for r in t.iter_rows(named=True)]


# ------------------------------------------------------------------ drivers


def stageA() -> dict:
    import gc

    res: dict = {"segment": "llm_in_sample"}
    ap = approach("is")
    print("approach rows", len(ap["ts"]), flush=True)
    res["H-SRZ-1"] = h1_stageA(ap)
    print("H1", res["H-SRZ-1"]["stat"], flush=True)
    res["H-SRZ-2"] = h2(ap)
    lenses_touch(ap).write_parquet(out_dir() / "lens_touch_is.parquet")
    del ap
    gc.collect()
    res["interp_check"] = interp_check("is")
    gc.collect()
    ev = load_events("is")
    res["events"] = event_counts(ev)
    res["tokens_1m"] = json.loads((B.sub("events_is") / "tokens.json").read_text())
    res["H-SRZ-3"] = h3(ev)
    X, y, off, cl, names, z = hold_design(ev, "is")
    fit = logit_cluster(X, y, off, cl, names)
    res["hold_model"] = fit
    res.update(hold_tests(fit))
    lenses_hold(z, ev).write_parquet(out_dir() / "lens_hold_is.parquet")
    ids = [f"H-SRZ-{i}" for i in range(1, 9)]
    ps = [res[i]["stat"]["p"] if "stat" in res[i] else res[i]["p"] for i in ids]
    hp = holm(ps)
    res["holm"] = dict(zip(ids, hp, strict=True))
    res["pass_stageA"] = {i: bool(h < 0.05) for i, h in zip(ids, hp, strict=True)}
    pc = [res[i].get("p_contra", (1 - res[i]["stat"]["p"]) if "stat" in res[i] else 1.0) for i in ids]
    res["holm_contra"] = dict(zip(ids, holm(pc), strict=True))
    res["deflation"] = {i: {"n_trials": 1, "note": "one pre-specified statistic; no variant selection"} for i in ids}
    C.write_json(out_dir() / "stageA.json", res)
    return res


def stageB() -> dict:
    A_ = json.loads((out_dir() / "stageA.json").read_text())
    passed = [i for i, v in A_["pass_stageA"].items() if v]
    res: dict = {"segment": "clean_holdout", "read": passed}
    C.log_holdout_access(f"SRZ stage B: one clean_holdout read for {passed or 'none'} (zone rows, labels_ho, FPT stage-B GLM-L)")
    if any(i in passed for i in ("H-SRZ-1", "H-SRZ-2")):
        ap_h = approach("ho")
        if "H-SRZ-1" in passed:
            res["H-SRZ-1"] = h1_stageB(approach("is"), ap_h)
        if "H-SRZ-2" in passed:
            res["H-SRZ-2"] = h2(ap_h)
        res["interp_check"] = interp_check("ho")
        lenses_touch(ap_h).write_parquet(out_dir() / "lens_touch_ho.parquet")
    if any(i in passed for i in ("H-SRZ-3", "H-SRZ-4", "H-SRZ-5", "H-SRZ-6", "H-SRZ-7", "H-SRZ-8")):
        ev = load_events("ho")
        res["events"] = event_counts(ev)
        if "H-SRZ-3" in passed:
            res["H-SRZ-3"] = h3(ev)
        X, y, off, cl, names, z = hold_design(ev, "ho")
        fit = logit_cluster(X, y, off, cl, names)
        res["hold_model"] = fit
        for k, v in hold_tests(fit).items():
            if k in passed:
                res[k] = v
        lenses_hold(z, ev).write_parquet(out_dir() / "lens_hold_ho.parquet")
    ids = [i for i in passed]
    ps = [_p(res[i]) for i in ids]
    pc = [res[i].get("p_contra", 1 - _p(res[i])) for i in ids]
    res["holm"] = dict(zip(ids, holm(ps), strict=True)) if ids else {}
    res["holm_contra"] = dict(zip(ids, holm(pc), strict=True)) if ids else {}
    C.write_json(out_dir() / "stageB.json", res)
    return res


def _p(r: dict) -> float:
    return r["stat"]["p"] if "stat" in r else r["p"]


def record() -> None:
    from ai_trader.research.hypotheses import record as rec

    A_ = json.loads((out_dir() / "stageA.json").read_text())
    Bp = out_dir() / "stageB.json"
    B_ = json.loads(Bp.read_text()) if Bp.is_file() else {"read": [], "holm": {}}
    data = ("SRZ zones (desk geometry levels rebuilt hourly from Bybit last 1h bars, point in time) at FPT hourly origins (universe L, "
            "23 perps); touch labels hourly tier; hold / break from Bybit 1m (backfill in-sample, IX 1m holdout); src/ai_trader/research/srz/")
    for i in [f"H-SRZ-{k}" for k in range(1, 9)]:
        a = A_[i]
        hp, hc = A_["holm"][i], A_["holm_contra"][i]
        va = "supports" if hp < 0.05 else ("contradicts" if hc < 0.05 else "inconclusive")
        m = {"stat": a.get("stat", {k: a[k] for k in ("coef", "se", "z", "p") if k in a}), "p": _p(a), "holm_p": hp, "holm_p_contra": hc,
             "n_trials": 1, "stage": "A"}
        for k in ("n_rows", "n_days", "rel_gain_pct", "touch_rate", "p_base_mean", "zone_hold", "zone_p_null", "placebo_hold", "n_zone",
                  "n_placebo", "margin", "p_lower", "p_upper"):
            if k in a:
                m[k] = a[k]
        rec(i, "llm_in_sample", va, m, note="SRZ stage A (purged CV / day-clustered; Holm over H-SRZ-1..8)", data=data)
        if i in B_["read"]:
            b = B_[i]
            ph, phc = B_["holm"][i], B_["holm_contra"][i]
            vb = "supports" if ph < 0.05 else ("contradicts" if phc < 0.05 else "inconclusive")
            mb = {"stat": b.get("stat", {k: b[k] for k in ("coef", "se", "z", "p") if k in b}), "p": _p(b), "holm_p": ph, "holm_p_contra": phc, "read": True,
                  "n_trials": 1, "stage": "B"}
            for k in ("n_rows", "n_days", "rel_gain_pct", "touch_rate", "p_base_mean", "zone_hold", "zone_p_null", "placebo_hold", "n_zone",
                      "n_placebo", "p_lower", "p_upper"):
                if k in b:
                    mb[k] = b[k]
            rec(i, "clean_holdout", vb, mb, note="SRZ stage B: one read; in-sample models frozen where scored", data=data)
        else:
            m0 = {"read": False, "p": 1.0, "stage": "B"}
            term = {"H-SRZ-4": "conf", "H-SRZ-5": "first", "H-SRZ-6": "vol_high", "H-SRZ-7": "speed"}.get(i)
            note = "SRZ: stage A did not pass, so clean_holdout was not read (registered rule)"
            if term and "hold_model" in B_:
                m0["joint_fit_exposed"] = {"coef": B_["hold_model"]["coef"][term], "z": B_["hold_model"]["z"][term]}
                note += ("; its coefficient was computed in the joint hold-model refit needed for H-SRZ-8 (disclosed, descriptive, "
                         "not a verdict and not used for any choice)")
            rec(i, "clean_holdout", "inconclusive", m0, note=note, data=data)


# ------------------------------------------------------------------ frozen card models


def card_fit() -> dict:
    """Frozen in-sample card models. Touch: per h, offset logit AT(d / sqrt(h)) with the stage-B t fit, spline in log d by side,
    context (vol state, 6-h block, weekend) and zone features; nearest two zones per side, 0.1 <= d <= 6. Hold: the registered
    hold model. Inputs are all computable at as_of from 1h bars and the desk sigma (no NNX panel)."""
    tf = stageB_t()
    ap = approach("is", CARD_D, ranks=(0, 1), sub=CARD_SUB)
    rows = ap["rows"]
    d, side, ts = ap["d"], ap["side"], ap["ts"]
    X, names = card_X(d, side, ts, ap["v0vol"], rows)
    model: dict = {"version": MODEL_VERSION, "fitted_on": "llm_in_sample (origins t + 24 h <= 2026-07-01)", "names": names,
                   "knots": CARD_KNOTS.tolist(), "d_range": list(CARD_D), "tfit": {str(k): v for k, v in tf.items()}, "touch": {}}
    from ai_trader.research.nne.validity import blocked_kfold

    calib = {}
    for h in HS:
        off = logit(np.minimum(1.0, 2 * stats.t.sf(d / math.sqrt(h) / tf[h]["c"], tf[h]["nu"])))
        y = ap[f"y{h}"]
        st = std_stats(X, np.ones(len(y), bool))
        th = logistic_l2(apply_std(X, st), y, off)
        model["touch"][str(h)] = {"mu": st[0].tolist(), "sd": st[1].tolist(), "theta": th.tolist()}
        # out-of-fold calibration (descriptive)
        pr = np.full(len(y), np.nan)
        for f in blocked_kfold(ts, k=5):
            stf = std_stats(X, f.train)
            thf = logistic_l2(apply_std(X[f.train], stf), y[f.train], off[f.train], w0=th)
            pr[f.test] = predict(apply_std(X[f.test], stf), thf, off[f.test])
        calib[h] = _reliability(pr, y) | {"ll_card": float(np.mean(C.logloss(pr, y))), "ll_pbase": float(np.nanmean(C.logloss(ap[f"pb{h}"], y))),
                                          "ll_at": float(np.mean(C.logloss(special.expit(off), y)))}
    model["touch_oof_calibration"] = calib
    fit = json.loads((out_dir() / "stageA.json").read_text())["hold_model"]  # the registered in-sample hold fit
    names_h = [k for k in fit["coef"] if k != "const"]
    model["hold"] = {"names": names_h, "coef": fit["coef"], "se": fit["se"], "b_sig": O.B_SIG, "n": fit["n"]}
    from ai_trader.core.config import load

    p = load().root / "data" / "models" / "srz" / "card_v1.json"
    C.write_json(p, model)
    C.write_json(out_dir() / "card_v1.json", model)
    return model


def _reliability(p, y, nb=10) -> dict:
    ok = np.isfinite(p)
    p, y = p[ok], y[ok]
    q = np.quantile(p, np.linspace(0, 1, nb + 1))
    b = np.clip(np.searchsorted(q, p, side="right") - 1, 0, nb - 1)
    rows = [{"p": float(p[b == i].mean()), "y": float(y[b == i].mean()), "n": int((b == i).sum())} for i in range(nb) if (b == i).any()]
    ece = sum(r["n"] * abs(r["p"] - r["y"]) for r in rows) / max(1, len(p))
    return {"ece": float(ece), "bins": rows}


def card_holdout_check() -> dict:
    """Descriptive calibration of the frozen card on clean_holdout rows (part of the stage-B read; no verdict)."""
    from ai_trader.research.srz import card as CD

    C.log_holdout_access("SRZ: descriptive calibration of the frozen card models on clean_holdout rows / events (no verdict)")
    model = CD.load_model()
    ap = approach("ho", CARD_D, ranks=(0, 1))
    out = {}
    for h in HS:
        p = CD.touch_prob_rows(model, h, ap["d"], ap["side"], ap["ts"], ap["v0vol"], ap["rows"])
        out[h] = _reliability(p, ap[f"y{h}"]) | {"ll_card": float(np.mean(C.logloss(p, ap[f"y{h}"]))),
                                                 "ll_pbase": float(np.nanmean(C.logloss(ap[f"pb{h}"], ap[f"y{h}"])))}
    ev = load_events("ho")
    X, y, off, cl, names_h, _z = hold_design(ev, "ho")
    ph = CD.hold_prob_X(model, X, off, names_h)
    out["hold"] = _reliability(ph, y) | {"ll_model": float(np.mean(C.logloss(ph, y))),
                                         "ll_null": float(np.mean(C.logloss(special.expit(off), y))), "n": int(len(y))}
    C.write_json(out_dir() / "card_holdout_check.json", out)
    return out


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "stageA":
        print(json.dumps(stageA(), default=str)[:4000])
    elif cmd == "stageB":
        print(json.dumps(stageB(), default=str)[:4000])
    elif cmd == "card":
        m = card_fit()
        print(json.dumps(m["touch_oof_calibration"], default=str)[:3000])
    elif cmd == "cardcheck":
        print(json.dumps(card_holdout_check(), default=str)[:3000])
    elif cmd == "record":
        record()
