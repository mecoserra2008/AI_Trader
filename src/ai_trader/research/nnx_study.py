"""NNX stage 2: forecasting family (H-NNX-1..7) and taker-flow family (H-NNX-8/9). Research only; nothing goes live.

    PYTHONIOENCODING=utf-8 uv run --extra ml python -m ai_trader.research.nnx_study search
    ... walk                  purged quarterly walk-forward, one checkpoint file per quarter (resumable)
    ... evaluate [--record]   H-NNX-1..7 (both segments) + plot-ready outputs
    ... tierb [--record]      H-NNX-8/9 historical record (2026-09-01 .. 2026-12-04) + frozen heads for the forward record

Design as registered (research/hypotheses.yaml H-NNX header, research/reports/nnx_design_2026-12-04.md):
  rows    (hour t, token i) present in the nnx_data panel with z_1 finite; the design row is X[t, i] (43) + M[t] (8) +
          sector one-hot (9) = 60 inputs, standardised with fit-block statistics, missing -> 0, clipped +/- 6.
  walk    quarterly expanding refits, first test quarter 2022-Q1, last 2026-Q4 (to the 2026-12-05 label end); training
          rows t <= quarter start - 48 h (purge of the 24 h label + 24 h embargo), deterministic 1/3 subsample
          (hourly.train_subsample); fit / validation split = models.val_split (last 15% of dates, purged 1 day).
  NNX-Q   3 seeds, mean of quantiles; config from `search` (in-sample rows before 2022-01-01 only).
  B0      zero-location Student-t on u = z_h / sqrt(exp(lfac_h)), nu >= 3 and scale by MLE on the training rows.
  B1      training-row empirical quantiles of z_h. B2 = LinQ (seed 0). B3 = B0 shifted by beta_h * spec A s (OLS).
  P_up / P_tail from NNX-Q's quantile CDF, isotonic-calibrated on the refit's validation block.
"""

from __future__ import annotations

import json
import sys
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np

from ai_trader.ml import nnx as nx
from ai_trader.research import nnx_data as D

HOUR = 3600 * 1_000_000
DAY = 24 * HOUR
CUT = int(datetime(2026, 7, 1, tzinfo=UTC).timestamp() * 1_000_000)
LABEL_END = int(D.LABEL_END.timestamp() * 1_000_000)
FIRST_Q = datetime(2022, 1, 1, tzinfo=UTC)
LAST_Q = datetime(2026, 10, 1, tzinfo=UTC)
GRID = [{"hidden": h, "weight_decay": wd} for h in ((64, 32), (32, 16)) for wd in (1e-4, 1e-2)]
SEEDS = (0, 1, 2)
CLIP = 6.0
SAVE_MODELS = ("2025-07-01", "2026-04-01", "2026-07-01", "2026-10-01")
COST = 9.5e-4
COST_STRESS = 15e-4
SEGS = ("llm_in_sample", "clean_holdout")


def us(d: datetime) -> int:
    return int(d.timestamp() * 1_000_000)


def quarter_starts() -> list[datetime]:
    out, d = [], FIRST_Q
    while d <= LAST_Q:
        out.append(d)
        d = datetime(d.year + (d.month + 3 > 12), (d.month + 2) % 12 + 1, 1, tzinfo=UTC)
    return out


def qdir() -> Path:
    p = D.cache() / "walk"
    p.mkdir(parents=True, exist_ok=True)
    return p


def mdir() -> Path:
    p = D.root() / "models"
    p.mkdir(parents=True, exist_ok=True)
    return p


def outdir() -> Path:
    p = D.root() / "out"
    p.mkdir(parents=True, exist_ok=True)
    return p


# ------------------------------------------------------------------ rows / design


def all_rows(P: dict) -> tuple[np.ndarray, np.ndarray]:
    ok = P["present"] & np.isfinite(P["Z"][..., 0]) & np.isfinite(P["s"])
    ti, ni = np.nonzero(ok)
    return ti.astype(np.int64), ni.astype(np.int64)


def design(P: dict, ti: np.ndarray, ni: np.ndarray) -> np.ndarray:
    sec = P["sector"]
    oh = np.zeros((len(ti), len(D.SECTORS)), dtype=np.float32)
    oh[np.arange(len(ti)), np.array([D.SECTORS.index(sec[j]) for j in ni])] = 1.0
    return np.concatenate([P["X"][ti, ni], P["M"][ti], oh], axis=1).astype(np.float32)


def input_names(P: dict) -> list[str]:
    from ai_trader.ml import xs_net as xs

    return [*P["features"].tolist(), *xs.MKT_FEATURES, *[f"sec_{s}" for s in D.SECTORS]]


class Std:
    """Column standardisation with fit-block statistics; missing -> 0 after standardising; clip +/- CLIP. Column-wise
    loops keep the temporaries small (memory cap)."""

    def __init__(self, X: np.ndarray) -> None:
        n = X.shape[1]
        self.mu, self.sd = np.zeros(n), np.ones(n)
        for j in range(n):
            c = X[:, j]
            f = c[np.isfinite(c)].astype(np.float64)
            if len(f):
                self.mu[j] = f.mean()
                sd = f.std()
                self.sd[j] = sd if np.isfinite(sd) and sd > 0 else 1.0

    def __call__(self, X: np.ndarray) -> np.ndarray:
        out = np.empty(X.shape, dtype=np.float32)
        for j in range(X.shape[1]):
            c = (X[:, j].astype(np.float32) - np.float32(self.mu[j])) / np.float32(self.sd[j])
            c[~np.isfinite(c)] = 0.0
            np.clip(c, -CLIP, CLIP, out=out[:, j])
        return out


def targets(P: dict, ti, ni) -> np.ndarray:
    return P["Z"][ti, ni].astype(np.float32)


def val_split(ts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    from ai_trader.ml.models import val_split as vs

    return vs(ts.astype("datetime64[us]"))


# ------------------------------------------------------------------ search / walk


def search() -> dict:
    from ai_trader.ml.hourly import train_subsample

    p = D.root() / "search.json"
    if p.is_file():
        return json.loads(p.read_text(encoding="utf-8"))
    P = D.load_panel()
    ti, ni = all_rows(P)
    sub = train_subsample(len(ti))
    ts = P["ts"][ti]
    tr = sub & (ts <= us(FIRST_Q) - 2 * DAY)
    ti, ni, ts = ti[tr], ni[tr], ts[tr]
    fit, val = val_split(ts)
    X = design(P, ti, ni)
    st = Std(X[fit])
    Y = targets(P, ti, ni)
    res = []
    for c in GRID:
        t0 = time.time()
        f = nx.train("qnet", {"n_in": X.shape[1], "hidden": c["hidden"]}, st(X[fit]), Y[fit], st(X[val]), Y[val], seed=0, cfg=c)
        res.append({"cfg": {"hidden": list(c["hidden"]), "weight_decay": c["weight_decay"]}, "val": f.best_val, "epochs": f.epochs,
                    "sec": round(time.time() - t0, 1)})
        print(res[-1], flush=True)
    best = min(res, key=lambda r: r["val"])
    out = {"grid": res, "best": best["cfg"], "rows_fit": int(fit.sum()), "rows_val": int(val.sum())}
    p.write_text(json.dumps(out, indent=1), encoding="utf-8")
    return out


def _probs(q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(P_up, P_tail) raw from quantiles (n, 3, 7) -> (n, 3) each."""
    n = q.shape[0]
    pu, pt = np.empty((n, 3)), np.empty((n, 3))
    for k in range(3):
        pu[:, k] = 1 - nx.cdf_from_q_vec(q[:, k], 0.0)
        pt[:, k] = nx.cdf_from_q_vec(q[:, k], -2.0) + 1 - nx.cdf_from_q_vec(q[:, k], 2.0)
    return np.clip(pu, 0.01, 0.99), np.clip(pt, 0.01, 0.99)


def run_quarter(P: dict, ti_all, ni_all, sub, qs: datetime, qn: datetime | None, cfg: dict) -> dict:
    tag = qs.strftime("%Y-%m-%d")
    path = qdir() / f"q_{tag}.npz"
    if path.is_file():
        return {"tag": tag, "skipped": True}
    t0 = time.time()
    ts_all = P["ts"][ti_all]
    tr = sub & (ts_all <= us(qs) - 2 * DAY)
    te = (ts_all >= us(qs)) & ((ts_all < us(qn)) if qn else (ts_all < LABEL_END))
    ti, ni, ts = ti_all[tr], ni_all[tr], ts_all[tr]
    fit, val = val_split(ts)
    X = design(P, ti, ni)
    st = Std(X[fit])
    Y = targets(P, ti, ni)
    Xf, Xv = st(X[fit]), st(X[val])
    del X
    import gc

    gc.collect()
    tti, tni = ti_all[te], ni_all[te]
    Xt = st(design(P, tti, tni))
    meta = {"n_in": Xf.shape[1], "hidden": tuple(cfg["hidden"])}
    qv, qt, eps, fits = [], [], [], []
    for sd in SEEDS:
        f = nx.train("qnet", meta, Xf, Y[fit], Xv, Y[val], seed=sd, cfg=cfg)
        qv.append(nx.predict(f, Xv))
        qt.append(nx.predict(f, Xt))
        eps.append(f.epochs)
        fits.append(f)
    qv, qt = np.mean(qv, 0), np.mean(qt, 0)
    fl = nx.train("linq", {"n_in": Xf.shape[1]}, Xf, Y[fit], Xv, Y[val], seed=0, cfg=cfg)
    qlt = nx.predict(fl, Xt)
    # baselines on all training rows (fit + val)
    lf = P["lfac"][ti, ni].astype(float)
    b0 = np.zeros((3, 2))
    b1 = np.zeros((3, 7))
    base_up = np.zeros(3)
    beta = np.zeros((3, 2))
    sp = P["spec"][ti, ni].astype(float)
    for k in range(3):
        z = Y[:, k].astype(float)
        with np.errstate(all="ignore"):
            u = z / np.sqrt(np.exp(lf[:, k]))
        b0[k] = nx.fit_t(u, seed=k)
        okz = np.isfinite(z)
        b1[k] = np.quantile(z[okz], nx.TAUS)
        base_up[k] = float(np.mean(z[okz] > 0))
        ok = okz & np.isfinite(sp)
        A = np.c_[np.ones(ok.sum()), sp[ok]]
        beta[k] = np.linalg.lstsq(A, z[ok], rcond=None)[0]
    # isotonic maps on the validation block
    pu_v, pt_v = _probs(qv)
    pu_t, pt_t = _probs(qt)
    Yv = Y[val].astype(float)
    pu_c, pt_c = np.full_like(pu_t, np.nan), np.full_like(pt_t, np.nan)
    for k in range(3):
        okv = np.isfinite(Yv[:, k])
        iu = nx.Iso(pu_v[okv, k], (Yv[okv, k] > 0).astype(float))
        it = nx.Iso(pt_v[okv, k], (np.abs(Yv[okv, k]) > 2).astype(float))
        pu_c[:, k], pt_c[:, k] = iu(pu_t[:, k]), it(pt_t[:, k])
    np.savez(path, ti=tti.astype(np.int32), ni=tni.astype(np.int16), qN=qt.astype(np.float32), qL=qlt.astype(np.float32),
             pu_raw=pu_t.astype(np.float32), pt_raw=pt_t.astype(np.float32), pu=pu_c.astype(np.float32), pt=pt_c.astype(np.float32),
             b0=b0, b1=b1, base_up=base_up, beta=beta, epochs=np.array(eps), lin_epochs=np.array([fl.epochs]),
             val_loss=np.array([f.best_val for f in fits]), n_fit=np.array([fit.sum(), val.sum()]))
    if tag in SAVE_MODELS:
        import torch

        torch.save({"cfg": {"hidden": list(cfg["hidden"]), "weight_decay": cfg["weight_decay"]}, "n_in": Xf.shape[1],
                    "mu": st.mu, "sd": st.sd, "states": [f.state for f in fits], "lin": fl.state,
                    "train_end_us": int(us(qs) - 2 * DAY), "inputs": input_names(P)}, mdir() / f"nnxq_{tag}.pt")
    return {"tag": tag, "sec": round(time.time() - t0, 1), "epochs": eps, "lin_epochs": fl.epochs, "n_fit": int(fit.sum()),
            "n_test": int(te.sum())}


def walk() -> None:
    from ai_trader.ml.hourly import train_subsample

    cfg = search()["best"]
    cfg = {"hidden": tuple(cfg["hidden"]), "weight_decay": cfg["weight_decay"]}
    P = D.load_panel()
    P.pop("B")  # not used by the walk (memory)
    ti, ni = all_rows(P)
    sub = train_subsample(len(ti))
    qs = quarter_starts()
    for i, q in enumerate(qs):
        r = run_quarter(P, ti, ni, sub, q, qs[i + 1] if i + 1 < len(qs) else None, cfg)
        print(json.dumps(r), flush=True)
        import gc

        gc.collect()


# ------------------------------------------------------------------ evaluation (H-NNX-1..7)


def collect(P: dict) -> dict:
    parts = [np.load(f) for f in sorted(qdir().glob("q_*.npz"))]
    out = {}
    for k in ("ti", "ni", "qN", "qL", "pu", "pt"):
        out[k] = np.concatenate([p[k] for p in parts])
    n_by = [len(p["ti"]) for p in parts]
    out["qi"] = np.concatenate([np.full(n, i, dtype=np.int16) for i, n in enumerate(n_by)])
    for k in ("b0", "b1", "base_up", "beta"):
        out["_" + k] = np.stack([p[k] for p in parts])  # per quarter; rows index it through qi
    ti, ni = out["ti"].astype(np.int64), out["ni"].astype(np.int64)
    out["ts"] = P["ts"][ti]
    out["Z"] = P["Z"][ti, ni].astype(float)
    out["lfac"] = P["lfac"][ti, ni].astype(float)
    out["s"] = P["s"][ti, ni].astype(float)
    out["spec"] = P["spec"][ti, ni].astype(float)
    out["cell"] = P["cell"][ti, ni]
    out["sym"] = ni
    out["quarters"] = [Path(f).stem[2:] for f in sorted(qdir().glob("q_*.npz"))]
    return out


def seg_mask(ts: np.ndarray, h: int, seg: str) -> np.ndarray:
    if seg == "llm_in_sample":
        return ts + h * HOUR <= CUT
    return (ts >= CUT) & (ts + h * HOUR <= LABEL_END)


def b0_q(C: dict, k: int, idx) -> np.ndarray:
    from scipy.stats import t as st

    nu = C["_b0"][C["qi"][idx], k, 0]
    sc = C["_b0"][C["qi"][idx], k, 1] * np.sqrt(np.exp(C["lfac"][idx, k]))
    out = np.empty((len(idx), 7))
    for v in np.unique(nu):
        sel = nu == v
        out[sel] = sc[sel, None] * st.ppf(np.asarray(nx.TAUS), v)[None, :]
    return out


def b0_tail(C: dict, k: int, idx) -> np.ndarray:
    from scipy.stats import t as st

    nu = C["_b0"][C["qi"][idx], k, 0]
    sc = C["_b0"][C["qi"][idx], k, 1] * np.sqrt(np.exp(C["lfac"][idx, k]))
    return 2 * st.sf(2.0 / sc, nu)


def _day(ts):
    return ts // DAY


def paired(x: np.ndarray, ts: np.ndarray) -> dict:
    _, d = nx.per_day(x, _day(ts))
    r = nx.nw(d, 5)
    r["boot_p_gt"] = nx.stationary_bootstrap_p(d, B=500)
    return r


def fc_metrics(C: dict, seg: str) -> dict:
    """All H-NNX-1..7 statistics for one segment."""
    res: dict = {"qs": {}, "brier_up": {}, "brier_tail": {}, "cov": {}, "econ": {}}
    for k, h in enumerate(D.H):
        m = seg_mask(C["ts"], h, seg) & np.isfinite(C["Z"][:, k])
        idx = np.nonzero(m)[0]
        z, ts = C["Z"][idx, k], C["ts"][idx]
        qsN = nx.qs(z, C["qN"][idx, k])
        qsL = nx.qs(z, C["qL"][idx, k])
        q0 = b0_q(C, k, idx)
        qs0 = nx.qs(z, q0)
        qs1 = nx.qs(z, C["_b1"][C["qi"][idx], k])
        bt = C["_beta"][C["qi"][idx], k]
        sp = np.nan_to_num(C["spec"][idx], nan=0.0)
        qs3 = nx.qs(z, q0 + (bt[:, 0] + bt[:, 1] * sp)[:, None])
        qc = C["qN"][idx, k] - C["qN"][idx, k, 3:4]  # re-centred (location-ablated)
        qsC = nx.qs(z, qc)
        res["qs"][h] = {"n": int(len(idx)), "days": int(len(np.unique(_day(ts)))),
                        "mean": {"nnxq": float(qsN.mean()), "b0": float(qs0.mean()), "b1": float(qs1.mean()), "b2_lin": float(qsL.mean()),
                                 "b3_spec": float(qs3.mean()), "nnxq_recentred": float(qsC.mean())},
                        "nnxq_minus_b0": paired(qsN - qs0, ts), "nnxq_minus_b2": paired(qsN - qsL, ts),
                        "nnxq_minus_b1": paired(qsN - qs1, ts), "nnxq_minus_recentred": paired(qsN - qsC, ts),
                        "b3_minus_b0": paired(qs3 - qs0, ts)}
        y_up = (z > 0).astype(float)
        bu_m = (C["pu"][idx, k] - y_up) ** 2
        bu_r = (C["_base_up"][C["qi"][idx], k] - y_up) ** 2
        y_t = (np.abs(z) > 2).astype(float)
        bt_m = (C["pt"][idx, k] - y_t) ** 2
        bt_0 = (b0_tail(C, k, idx) - y_t) ** 2
        from sklearn.metrics import roc_auc_score

        auc = float(roc_auc_score(y_up, C["pu"][idx, k])) if 0 < y_up.mean() < 1 else float("nan")
        res["brier_up"][h] = {"base_minus_model": paired(bu_r - bu_m, ts), "brier_model": float(bu_m.mean()), "brier_base": float(bu_r.mean()),
                              "skill": float(1 - bu_m.mean() / bu_r.mean()), "auc": auc, "rate": float(y_up.mean())}
        res["brier_tail"][h] = {"model_minus_b0": paired(bt_m - bt_0, ts), "brier_model": float(bt_m.mean()), "brier_b0": float(bt_0.mean()),
                                "rate": float(y_t.mean()), "b0_mean_p": float(np.mean(b0_tail(C, k, idx))), "model_mean_p": float(C["pt"][idx, k].mean())}
        q = C["qN"][idx, k]
        cov = {}
        for name, lo, hi, nom in (("50", 2, 4, 0.5), ("80", 1, 5, 0.8), ("90", 0, 6, 0.9)):
            ind = ((z >= q[:, lo]) & (z <= q[:, hi])).astype(float)
            dev = ind - nom
            r = paired(dev, ts)
            ind0 = ((z >= q0[:, lo]) & (z <= q0[:, hi])).astype(float)
            from scipy.stats import norm

            se = r["se"]
            p_lo = float(norm.sf((r["mean"] + 0.03) / se))   # H0: dev <= -0.03
            p_hi = float(norm.cdf((r["mean"] - 0.03) / se))  # H0: dev >= +0.03
            p_out = float(min(norm.sf((r["mean"] - 0.03) / se), norm.cdf((r["mean"] + 0.03) / se)))  # dev outside the band
            cov[name] = {"coverage": float(ind.mean()), "b0_coverage": float(ind0.mean()), "dev": r["mean"], "se": se,
                         "p_tost": max(p_lo, p_hi), "p_outside": p_out}
        res["cov"][h] = cov
        # PIT histogram (20 bins) from the quantile CDF, reliability tables
        pit = nx.cdf_from_q_vec(q, z)
        res["cov"][h]["pit_hist"] = np.histogram(pit, bins=20, range=(0, 1))[0].tolist()
        res["brier_up"][h]["reliability"] = reliability(C["pu"][idx, k], y_up)
        res["brier_tail"][h]["reliability"] = reliability(C["pt"][idx, k], y_t)
        res["brier_tail"][h]["reliability_b0"] = reliability(b0_tail(C, k, idx), y_t)
    # H-NNX-7 economics
    for k, h in ((1, 4), (2, 24)):
        hrs = (C["ts"] // HOUR) % 24
        grid = (hrs % 4 == 0) if h == 4 else (hrs == 0)
        m = seg_mask(C["ts"], h, seg) & np.isfinite(C["Z"][:, k]) & grid
        idx = np.nonzero(m)[0]
        z, ts, s = C["Z"][idx, k], C["ts"][idx], C["s"][idx]
        mean_z = C["qN"][idx, k].mean(1)
        out = {}
        for cname, cst in (("cost_9_5bp", COST), ("cost_15bp", COST_STRESS)):
            cz = cst / (np.sqrt(h) * s)
            trade = np.abs(mean_z) > cz
            R = np.where(trade, np.sign(mean_z) * z - cz, np.nan)
            spec = C["spec"][idx]
            tr_s = np.abs(np.nan_to_num(spec)) >= 0.30
            Rs = np.where(tr_s, np.sign(spec) * z - cz, np.nan)
            out[cname] = {"nnxq": econ_daily(R, ts), "spec_a": econ_daily(Rs, ts), "diff_nnxq_minus_spec": paired_econ(R, Rs, ts)}
        res["econ"][h] = out
    return res


def econ_daily(R: np.ndarray, ts: np.ndarray) -> dict:
    days = _day(ts)
    ud = np.unique(days)
    ok = np.isfinite(R)
    if ok.sum() == 0:
        return {"trades": 0}
    d_all, m = nx.per_day(R, days)
    full = np.zeros(len(ud))
    full[np.searchsorted(ud, d_all)] = m
    r = nx.nw(full, 5)
    r.update({"trades": int(ok.sum()), "trades_per_day": float(ok.sum() / len(ud)), "hit": float(np.mean(R[ok] > 0)),
              "mean_R_per_trade": float(np.nanmean(R)), "sharpe_ann": float(full.mean() / full.std() * np.sqrt(365)) if full.std() > 0 else float("nan")})
    return r


def paired_econ(R1, R2, ts) -> dict:
    days = _day(ts)
    ud = np.unique(days)
    f = []
    for R in (R1, R2):
        full = np.zeros(len(ud))
        if np.isfinite(R).any():
            d_, m_ = nx.per_day(R, days)
            full[np.searchsorted(ud, d_)] = m_
        f.append(full)
    return nx.nw(f[0] - f[1], 5)


def reliability(p: np.ndarray, y: np.ndarray, bins: int = 10) -> list:
    e = np.quantile(p, np.linspace(0, 1, bins + 1))
    e[0], e[-1] = -np.inf, np.inf
    b = np.clip(np.searchsorted(e, p, side="right") - 1, 0, bins - 1)
    return [{"p_mean": float(p[b == i].mean()), "y_mean": float(y[b == i].mean()), "n": int((b == i).sum())} for i in range(bins) if (b == i).any()]


def fc_pvals(R: dict) -> dict:
    """Registered-direction p (hp), opposite-direction p for 'contradicts' (cp), and the estimate side check."""
    q, bu, bt, cov, ec = R["qs"], R["brier_up"], R["brier_tail"], R["cov"], R["econ"]
    out = {}
    out["H-NNX-1"] = {"hp": max(q[1]["nnxq_minus_b0"]["p_lt"], q[4]["nnxq_minus_b0"]["p_lt"]),
                      "cp": min(1.0, 2 * min(q[1]["nnxq_minus_b0"]["p_gt"], q[4]["nnxq_minus_b0"]["p_gt"])),
                      "side": q[1]["nnxq_minus_b0"]["mean"] < 0 and q[4]["nnxq_minus_b0"]["mean"] < 0,
                      "est": {h: q[h]["nnxq_minus_b0"] for h in (1, 4)}}
    out["H-NNX-2"] = {"hp": q[24]["nnxq_minus_b0"]["p_lt"], "cp": q[24]["nnxq_minus_b0"]["p_gt"],
                      "side": q[24]["nnxq_minus_b0"]["mean"] < 0, "est": {24: q[24]["nnxq_minus_b0"]}}
    ps = {h: bu[h]["base_minus_model"]["p_gt"] for h in D.H}
    hb = min(ps, key=ps.get)
    out["H-NNX-3"] = {"hp": min(1.0, 3 * ps[hb]), "cp": max(bu[h]["base_minus_model"]["p_lt"] for h in D.H), "best_h": hb,
                      "side_by_h": {h: bu[h]["base_minus_model"]["mean"] > 0 for h in D.H}, "est": {h: bu[h]["base_minus_model"] for h in D.H}}
    out["H-NNX-4"] = {"hp": max(bt[1]["model_minus_b0"]["p_lt"], bt[4]["model_minus_b0"]["p_lt"]),
                      "cp": min(1.0, 2 * min(bt[1]["model_minus_b0"]["p_gt"], bt[4]["model_minus_b0"]["p_gt"])),
                      "side": bt[1]["model_minus_b0"]["mean"] < 0 and bt[4]["model_minus_b0"]["mean"] < 0,
                      "est": {h: bt[h]["model_minus_b0"] for h in (1, 4)}}
    out["H-NNX-5"] = {"hp": max(q[1]["nnxq_minus_b2"]["p_lt"], q[4]["nnxq_minus_b2"]["p_lt"]),
                      "cp": min(1.0, 2 * min(q[1]["nnxq_minus_b2"]["p_gt"], q[4]["nnxq_minus_b2"]["p_gt"])),
                      "side": q[1]["nnxq_minus_b2"]["mean"] < 0 and q[4]["nnxq_minus_b2"]["mean"] < 0,
                      "est": {h: q[h]["nnxq_minus_b2"] for h in (1, 4)}}
    tost = [cov[h][c]["p_tost"] for h in D.H for c in ("50", "80", "90")]
    outs = [cov[h][c]["p_outside"] for h in D.H for c in ("50", "80", "90")]
    devs = [abs(cov[h][c]["dev"]) for h in D.H for c in ("50", "80", "90")]
    out["H-NNX-6"] = {"hp": max(tost), "cp": min(1.0, 9 * min(outs)), "side": max(devs) <= 0.03,
                      "est": {h: {c: cov[h][c]["coverage"] for c in ("50", "80", "90")} for h in D.H}}
    pe = {h: ec[h]["cost_9_5bp"]["nnxq"].get("p_gt", float("nan")) for h in (4, 24)}
    he = min(pe, key=lambda x: pe[x] if np.isfinite(pe[x]) else 9)
    out["H-NNX-7"] = {"hp": min(1.0, 2 * pe[he]), "cp": max(ec[h]["cost_9_5bp"]["nnxq"].get("p_lt", float("nan")) for h in (4, 24)),
                      "best_h": he, "side_by_h": {h: ec[h]["cost_9_5bp"]["nnxq"].get("mean", 0) > 0 for h in (4, 24)},
                      "est": {h: ec[h]["cost_9_5bp"]["nnxq"] for h in (4, 24)}}
    return out


def verdicts(pv_in: dict, pv_ho: dict) -> dict:
    """RESEARCH_PROTOCOL 1 with Holm within nnx_fc per segment."""
    hin = nx.holm({k: v["hp"] for k, v in pv_in.items()})
    hho = nx.holm({k: v["hp"] for k, v in pv_ho.items()})
    out = {}
    for k in pv_ho:
        if k in ("H-NNX-3", "H-NNX-7"):
            side_in = pv_in[k]["side_by_h"][pv_ho[k]["best_h"]]
            side_in_self = pv_in[k]["side_by_h"][pv_in[k]["best_h"]]
        else:
            side_in = side_in_self = pv_in[k]["side"]
        v_in = "supports" if hin[k] < 0.05 and side_in_self else ("contradicts" if pv_in[k]["cp"] < 0.05 else "inconclusive")
        v_ho = "supports" if hho[k] < 0.05 and side_in else ("contradicts" if pv_ho[k]["cp"] < 0.05 else "inconclusive")
        out[k] = {"llm_in_sample": {"verdict": v_in, "p": pv_in[k]["hp"], "holm_p": hin[k], "p_contra": pv_in[k]["cp"]},
                  "clean_holdout": {"verdict": v_ho, "p": pv_ho[k]["hp"], "holm_p": hho[k], "p_contra": pv_ho[k]["cp"]}}
    return out


def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def evaluate(record: bool = False) -> dict:
    P = D.load_panel()
    for k in ("X", "B", "M"):
        P.pop(k)  # memory
    C = collect(P)
    R = {seg: fc_metrics(C, seg) for seg in SEGS}
    pv = {seg: fc_pvals(R[seg]) for seg in SEGS}
    V = verdicts(pv["llm_in_sample"], pv["clean_holdout"])
    out = _clean({"metrics": R, "pvals": pv, "verdicts": V, "quarters": C["quarters"]})
    (outdir() / "fc_results.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    plot_tables(C, R)
    if record:
        from ai_trader.research.hypotheses import record as rec

        for hid, v in V.items():
            for seg in SEGS:
                rec(hid, seg, v[seg]["verdict"], _clean({"p": v[seg]["p"], "holm_p": v[seg]["holm_p"], "p_contra": v[seg]["p_contra"],
                                                          "estimates": pv[seg][hid]["est"]}),
                    note="NNX stage 2, nnx_fc; Holm within nnx_fc per segment; daily paired differences, NW lag 5",
                    data="universe L 1h, nnx_data panel as of 2026-12-05 00:10 UTC; walk-forward quarterly 2022Q1-2026Q4")
    print(json.dumps({k: {s: v[s]["verdict"] for s in SEGS} for k, v in V.items()}, indent=1))
    return out


def plot_tables(C: dict, R: dict) -> None:
    """Small plot-ready files under data/research/nnx/out/."""
    import polars as pl

    rows = []
    for seg in SEGS:
        for h in D.H:
            for mname, v in R[seg]["qs"][h]["mean"].items():
                rows.append({"segment": seg, "h": h, "model": mname, "qs": v})
    pl.DataFrame(rows).write_parquet(outdir() / "fc_qs_by_horizon.parquet")
    rel = []
    for seg in SEGS:
        for h in D.H:
            for kind, key in (("p_up", "brier_up"), ("p_tail", "brier_tail")):
                for b in R[seg][key][h]["reliability"]:
                    rel.append({"segment": seg, "h": h, "prob": kind, "model": "nnxq", **b})
            for b in R[seg]["brier_tail"][h]["reliability_b0"]:
                rel.append({"segment": seg, "h": h, "prob": "p_tail", "model": "b0", **b})
    pl.DataFrame(rel).write_parquet(outdir() / "fc_reliability.parquet")
    cov = []
    for seg in SEGS:
        for h in D.H:
            for c in ("50", "80", "90"):
                d = R[seg]["cov"][h][c]
                cov.append({"segment": seg, "h": h, "interval": int(c), "coverage": d["coverage"], "b0_coverage": d["b0_coverage"]})
    pl.DataFrame(cov).write_parquet(outdir() / "fc_coverage.parquet")
    pit = [{"segment": seg, "h": h, "bin": i, "count": n} for seg in SEGS for h in D.H for i, n in enumerate(R[seg]["cov"][h]["pit_hist"])]
    pl.DataFrame(pit).write_parquet(outdir() / "fc_pit.parquet")
    # quarterly QS difference (NNX-Q - B0) per horizon: stability over time
    qrows = []
    for k, h in enumerate(D.H):
        m = np.isfinite(C["Z"][:, k]) & (C["ts"] + h * HOUR <= LABEL_END)
        idx = np.nonzero(m)[0]
        z = C["Z"][idx, k]
        d = nx.qs(z, C["qN"][idx, k]) - nx.qs(z, b0_q(C, k, idx))
        mon = C["ts"][idx].astype("datetime64[us]").astype("datetime64[M]").astype(str)
        for mo in np.unique(mon):
            sel = mon == mo
            qrows.append({"h": h, "month": mo, "qs_diff_nnxq_minus_b0": float(d[sel].mean()), "n": int(sel.sum())})
    pl.DataFrame(qrows).write_parquet(outdir() / "fc_monthly_qs_diff.parquet")


# ------------------------------------------------------------------ Tier B (H-NNX-8/9)

TB_START = datetime(2026, 5, 18, tzinfo=UTC)
TB_TEST = [datetime(2026, 9, 1, tzinfo=UTC), datetime(2026, 10, 1, tzinfo=UTC), datetime(2026, 11, 1, tzinfo=UTC), datetime(2026, 12, 1, tzinfo=UTC)]


def tierb(record: bool = False) -> dict:
    P = D.load_panel()
    for k in ("X", "M"):
        P.pop(k)  # memory
    C = collect(P)
    ti, ni = C["ti"].astype(np.int64), C["ni"].astype(np.int64)
    Bf = P["B"][ti, ni].astype(float)
    # mkt_timb_1 needs >= 5 symbols with flow_bars, which exist only from 2026-11-10 (BTC / ETH from 2026-05-11): it is
    # treated as optional (missing -> 0 after standardisation); a row needs the 6 own-symbol features (deviation, logged)
    okB = np.all(np.isfinite(Bf[:, :6]), axis=1) & (C["ts"] >= us(TB_START))
    idx = np.nonzero(okB)[0]
    ts = C["ts"][idx]
    qN = C["qN"][idx]
    Y = C["Z"][idx].astype(np.float32)
    raw0 = nx.raw_from_quantiles(qN).astype(np.float32)
    Qin = qN.reshape(len(idx), -1)
    Xb = Bf[idx]
    preds = {"ctrl": np.full(qN.shape, np.nan), "treat": np.full(qN.shape, np.nan)}
    pu = {"ctrl": np.full((len(idx), 3), np.nan), "treat": np.full((len(idx), 3), np.nan)}
    info = []
    for i, ms in enumerate(TB_TEST):
        me = TB_TEST[i + 1] if i + 1 < len(TB_TEST) else datetime.fromtimestamp(LABEL_END / 1e6, tz=UTC)
        tr = ts <= us(ms) - 2 * DAY
        te = (ts >= us(ms)) & (ts < us(me))
        fit, val = val_split(ts[tr])
        tri = np.nonzero(tr)[0]
        for arm in ("ctrl", "treat"):
            Xa = Qin if arm == "ctrl" else np.c_[Qin, Xb]
            st = Std(Xa[tri[fit]])
            qs_, pv_ = [], []
            for sd in SEEDS:
                f = nx.train("res", {"n_in": Xa.shape[1], "width": 32}, st(Xa[tri[fit]]), Y[tri[fit]], st(Xa[tri[val]]), Y[tri[val]],
                             seed=sd, Rf=raw0[tri[fit]], Rv=raw0[tri[val]])
                qs_.append(nx.predict(f, st(Xa[te]), raw0[te]))
                pv_.append(nx.predict(f, st(Xa[tri[val]]), raw0[tri[val]]))
                if i == len(TB_TEST) - 1:
                    import torch

                    torch.save({"state": f.state, "mu": st.mu, "sd": st.sd, "arm": arm, "seed": sd, "inputs": "nnxq21" + ("+tierB" if arm == "treat" else "")},
                               mdir() / f"tierb_{arm}_s{sd}.pt")
            preds[arm][te] = np.mean(qs_, 0)
            qv = np.mean(pv_, 0)
            puv, _ = _probs(qv)
            put, _ = _probs(preds[arm][te])
            Yv = Y[tri[val]].astype(float)
            ok = np.isfinite(Yv[:, 0])
            iso = nx.Iso(puv[ok, 0], (Yv[ok, 0] > 0).astype(float))
            pu[arm][te, 0] = iso(put[:, 0])
            if i == len(TB_TEST) - 1:
                import torch

                torch.save({"iso_x": iso.x, "iso_y": iso.y}, mdir() / f"tierb_{arm}_iso.pt")
            info.append({"month": ms.strftime("%Y-%m"), "arm": arm, "n_train": int(tr.sum()), "n_test": int(te.sum())})
    res = {}
    test = ts >= us(TB_TEST[0])
    for k, h in ((0, 1), (1, 4)):
        m = test & np.isfinite(Y[:, k]) & (ts + h * HOUR <= LABEL_END) & np.isfinite(preds["treat"][:, k, 0])
        z = Y[m, k].astype(float)
        d = nx.qs(z, preds["treat"][m, k]) - nx.qs(z, preds["ctrl"][m, k])
        d0 = nx.qs(z, qN[m, k]) - nx.qs(z, preds["ctrl"][m, k])
        res[h] = {"treat_minus_ctrl": paired(d, ts[m]), "base_nnxq_minus_ctrl": paired(d0, ts[m]), "n": int(m.sum()),
                  "qs_treat": float(nx.qs(z, preds["treat"][m, k]).mean()), "qs_ctrl": float(nx.qs(z, preds["ctrl"][m, k]).mean()),
                  "qs_nnxq": float(nx.qs(z, qN[m, k]).mean())}
    m = test & np.isfinite(Y[:, 0]) & (ts + HOUR <= LABEL_END) & np.isfinite(pu["treat"][:, 0])
    yu = (Y[m, 0] > 0).astype(float)
    bd = (pu["treat"][m, 0] - yu) ** 2 - (pu["ctrl"][m, 0] - yu) ** 2
    res["brier_1h"] = {"treat_minus_ctrl": paired(bd, ts[m]), "brier_treat": float(((pu["treat"][m, 0] - yu) ** 2).mean()),
                       "brier_ctrl": float(((pu["ctrl"][m, 0] - yu) ** 2).mean()), "n": int(m.sum())}
    p8 = max(res[1]["treat_minus_ctrl"]["p_lt"], res[4]["treat_minus_ctrl"]["p_lt"])
    c8 = min(1.0, 2 * min(res[1]["treat_minus_ctrl"]["p_gt"], res[4]["treat_minus_ctrl"]["p_gt"]))
    p9, c9 = res["brier_1h"]["treat_minus_ctrl"]["p_lt"], res["brier_1h"]["treat_minus_ctrl"]["p_gt"]
    hh = nx.holm({"H-NNX-8": p8, "H-NNX-9": p9})
    V = {"H-NNX-8": {"p": p8, "holm_p": hh["H-NNX-8"], "p_contra": c8}, "H-NNX-9": {"p": p9, "holm_p": hh["H-NNX-9"], "p_contra": c9}}
    for k, v in V.items():
        # the clean_holdout record alone cannot 'support' (needs the forward record too): pass -> inconclusive pending forward
        v["passes_historical"] = bool(v["holm_p"] < 0.05)
        v["verdict"] = "contradicts" if v["p_contra"] < 0.05 else "inconclusive"
    out = _clean({"metrics": res, "verdicts": V, "info": info})
    (outdir() / "tierb_results.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    if record:
        from ai_trader.research.hypotheses import record as rec

        for hid, v in V.items():
            rec(hid, "clean_holdout", v["verdict"], _clean({"p": v["p"], "holm_p": v["holm_p"], "p_contra": v["p_contra"], "passes_historical": v["passes_historical"],
                                                           "estimates": res if hid == "H-NNX-8" else res["brier_1h"]}),
                note="NNX stage 2, nnx_of historical record 2026-09-01..2026-12-04 (all post-cutoff); 'supports' needs the forward record "
                     "2026-12-05..2027-02-28 too, so a passing historical test is recorded inconclusive pending forward",
                data="flow_bars 1h (taker turnover, trades, largest print); residual heads on walk-forward NNX-Q, monthly refits")
    print(json.dumps(out["verdicts"], indent=1))
    return out


if __name__ == "__main__":
    cmd = sys.argv[1]
    rec_flag = "--record" in sys.argv
    {"search": lambda: print(json.dumps(search(), indent=1)), "walk": walk, "evaluate": lambda: evaluate(rec_flag),
     "tierb": lambda: tierb(rec_flag)}[cmd]()
