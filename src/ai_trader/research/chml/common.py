"""CHML shared pieces (IDEATION-24 2027-01-02c, commit 53d0c0d, programme 9 CHML, section 6 item 18 OSA-CHML-R72 and section 7 row
12 D-CHML-P; charter v4): the open-state feature panel (CHMOM's panel on EDGE20's frozen Binance universe-L stream plus CHREST's
cached zone series), the purged yearly walk-forward with model selection inside the training folds (logistic L2, ridge LPM,
LightGBM, a one-hidden-layer MLP over five seeds), the log-loss gain statistic with its CR1 t over 30-day state-time blocks, the
three no-signal families the whole pipeline is re-run in, lines, power, guarded writes, the RB-1 gate and the captured appends.

Ids: D-CHML-P (premise, descriptive), OSA-CHML-R72 ('X beyond Y', edge kind, prior 0.020) and, where the premise's holdout power is
below 0.5, OSA-CHML-R72-L (IP-1 later read).

Panel: chmom.panel.build (frozen) on edge20.book.stream / walk (closed + open trades): one row per 4h close of an open spec A
position >= 24 h old and before its own exit (OIEXH's states). Features known at the close t (every one from a frozen replica):
  a         round(side x s_t, 3), s = spec A's zoo_ew (the stream's signal)                         [M input]
  slope     round(a_t - a_{t-6 closes}, 3)                                                          [M input]
  stop_sig  |ln(stop / close_t)| / sigma_4h (the stream's sigma)                                    [M input]
  fund_side FCROWD's funding percentile (200 prints known by t) oriented to our side: pct (long) or 1 - pct (short)
  dln_oi    OIEXH's 24 h log OI change (Binance metrics known by t; NaN when not scored)
  fav24     OIEXH's fav_sig_24h = round(side x dln_px_24h / sigma_24h, 3)
  drv_gap   DRVEXT's BTC gap to its 72 h extreme in the position's favour, in sigma_24h (gap_up if fav_drv > 0 else gap_dn at BTC's
            grid index); NaN on BTC's own trades
  zone_d    CHREST's distance (sigma_1h) to the nearest SRZ zone ahead (d_near1_up for longs, d_near1_dn for shorts), clipped to
            [0, 10]; NaN where the zone series is not scored
  side      +1 long / -1 short
Target: 1[R72 < 0] (R72 in H-CH3D-1's unit: stop on 1h bars, own exit ignored; chmom.common.outcomes = oiexh.common.r72).
M_* score S_M = M_level + M_slope + M_stop (challenge3d.v1's points, 0 .. 5); the baseline is an L2 logistic on S_M alone.

Walk-forward: yearly origins 2022-01-01 .. 2026-01-01 (IS test states 2022-01-01 .. 2026-06-30: E1's second year, E2, E3) and
2026-07-01 (HO test states 2026-07-01 .. 12-27). Training rows: states with t + 72 h <= origin - 30 days (purge and embargo), thinned
to the 00:00 UTC close (one state per open trade per day; every test state is scored). Inside each training set the family is chosen
by log loss on its last 180 days (inner training rows end 30 days + 72 h before that window); the chosen family is refitted on the
whole training set. Features are winsorised at the training fold's 1st / 99th percentiles, NaN imputed with the fold's median,
standardised with the fold's mean / sd.
Statistic: per test state d_i = LL_i(baseline) - LL_i(model) (nats; positive = the model predicts better); the segment's mean d and
t = mean d / CR1 se over 30-day state-time blocks from the segment's start.
"""

from __future__ import annotations

import json
import math
import os
import tempfile
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from ai_trader.research.chmom import common as CM
from ai_trader.research.edge19 import common as E19
from ai_trader.research.edge20 import common as E20

jsonable = E19.jsonable
sha_file = E19.sha_file
holm = E19.holm
sidak = E19.sidak
origin_text = E19.origin_text
ms = E20.ms
iso = E20.iso

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "data" / "research" / "chml"
CAP = OUT / "append"
SCRATCH = Path(os.environ.get("CHML_SCRATCH") or (Path(tempfile.gettempdir()) / "chml_scratch"))
VERSION = "chml.v1"
PROGRAMME = "CHML"
SEED = 20270309
DAY, H1, H4 = E20.DAY, E20.H1, E20.H4
ERAS, CUT, BN_END = E20.ERAS, E20.CUT, E20.BN_END
H_R72 = 72
EMBARGO_D = 30                                   # purge and embargo (TW-1)
INNER_D = 180                                    # inner validation window at the end of each training set
ORIGINS_IS = (ms(2022, 1, 1), ms(2023, 1, 1), ms(2024, 1, 1), ms(2025, 1, 1), ms(2026, 1, 1))
ORIGIN_HO = CUT
IS_START, IS_END = ms(2022, 1, 1), CUT
HO_START, HO_END = CUT, BN_END
SEG_NAME = {"IS": "llm_in_sample", "HO": "clean_holdout"}
FEATS = ("a", "slope", "stop_sig", "fund_side", "dln_oi", "fav24", "drv_gap", "zone_d", "side")
M_FEATS = ("a", "slope", "stop_sig")
NONM = tuple(f for f in FEATS if f not in M_FEATS)
FAMILIES = ("logit", "ridge", "lgbm", "mlp")
LOGIT_C = 1.0
RIDGE_ALPHA = 1.0
RIDGE_CLIP = 0.01
P_CLIP = 1e-4
LGB_PARAMS = {"objective": "binary", "max_depth": 3, "num_leaves": 7, "learning_rate": 0.05, "min_child_samples": 40,
              "bagging_fraction": 0.8, "bagging_freq": 1, "feature_fraction": 0.8, "verbose": -1, "num_threads": 1}
LGB_TREES = 200
MLP_UNITS = 16
MLP_SEEDS = (0, 1, 2, 3, 4)
MLP_LR = 0.01
MLP_L2 = 1e-4
MLP_STEPS = 400
MLP_EVAL = 10
MLP_PATIENCE = 10                                # evaluations without a validation improvement
MLP_VAL = 0.10
SHIFT_MIN_D = 90                                 # no-signal shifts: >= 90 days between re-paired states (>= 95 % of them)
EFFECTS = (0.002, 0.005, 0.010)                  # planted log-loss gains (nats per state); 0.005 is the ideation's figure
EFFECT = 0.005
HAIRCUT = 0.5                                    # DCHK22's power haircut (dependence-heavy, joint design)
FAMILY = {"D-CHML-P": "DESKAUD", "OSA-CHML-R72": "ml_models", "OSA-CHML-R72-L": "ml_models"}
PRIOR = {"OSA-CHML-R72": 0.020, "OSA-CHML-R72-L": 0.020}


# ============================================================================ features (pure, unit-tested)
def fund_side(pct: np.ndarray, side: np.ndarray) -> np.ndarray:
    p = np.asarray(pct, float)
    return np.where(np.asarray(side) > 0, p, 1.0 - p)


def drv_gap(gap_up: np.ndarray, gap_dn: np.ndarray, gi: np.ndarray, fav: np.ndarray) -> np.ndarray:
    gi = np.asarray(gi, np.int64)
    ok = gi >= 0
    gu = np.where(ok, np.asarray(gap_up, float)[np.maximum(gi, 0)], np.nan)
    gd = np.where(ok, np.asarray(gap_dn, float)[np.maximum(gi, 0)], np.nan)
    return np.where(~ok, np.nan, np.where(np.asarray(fav) > 0, gu, gd))


def zone_d(d_up: np.ndarray, d_dn: np.ndarray, side: np.ndarray) -> np.ndarray:
    d = np.where(np.asarray(side) > 0, np.asarray(d_up, float), np.asarray(d_dn, float))
    return np.clip(d, 0.0, 10.0)


def s_m(ml: np.ndarray, msl: np.ndarray, mst: np.ndarray) -> np.ndarray:
    return (np.maximum(np.asarray(ml, np.int64), 0) + np.maximum(np.asarray(msl, np.int64), 0) + np.maximum(np.asarray(mst, np.int64), 0)).astype(float)


def train_mask(t: np.ndarray, origin: int, emb_d: int = EMBARGO_D) -> np.ndarray:
    """Rows whose 72 h label window ends at least emb_d days before the origin."""
    return np.asarray(t, np.int64) + H_R72 * H1 <= int(origin) - emb_d * DAY


def thin_mask(t: np.ndarray) -> np.ndarray:
    """One state per open trade per day: the 00:00 UTC close."""
    return np.asarray(t, np.int64) % DAY == 0


def inner_split(t: np.ndarray, tr: np.ndarray, origin: int) -> tuple[np.ndarray, np.ndarray]:
    """Inner validation = training rows in the last INNER_D days of the training span; inner training = training rows whose label
    ends >= EMBARGO_D days before that window."""
    t = np.asarray(t, np.int64)
    t_end = int(origin) - EMBARGO_D * DAY - H_R72 * H1
    v0 = t_end - INNER_D * DAY
    va = tr & (t >= v0)
    itr = tr & (t + H_R72 * H1 <= v0 - EMBARGO_D * DAY)
    return itr, va


def prep(Xtr: np.ndarray, Xte_list: list[np.ndarray]) -> tuple[np.ndarray, list[np.ndarray]]:
    """Winsorise at the training 1 / 99 percentiles, impute NaN with the training median, standardise with training mean / sd."""
    Xtr = np.asarray(Xtr, float)
    lo = np.nanpercentile(Xtr, 1, axis=0)
    hi = np.nanpercentile(Xtr, 99, axis=0)
    med = np.nanmedian(Xtr, axis=0)
    lo, hi, med = (np.where(np.isfinite(v), v, 0.0) for v in (lo, hi, med))

    def f(X):
        X = np.clip(np.asarray(X, float), lo, hi)
        return np.where(np.isfinite(X), X, med)

    A = f(Xtr)
    mu, sd = A.mean(0), A.std(0)
    sd = np.where(sd > 0, sd, 1.0)
    return (A - mu) / sd, [(f(X) - mu) / sd for X in Xte_list]


def logloss_i(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, float), P_CLIP, 1 - P_CLIP)
    y = np.asarray(y, float)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def cr1_t(d: np.ndarray, blk: np.ndarray) -> tuple[float, float, float]:
    """(mean d, CR1 se over blocks, t) on finite d."""
    d = np.asarray(d, float)
    ok = np.isfinite(d)
    d, b = d[ok], np.asarray(blk)[ok]
    n = len(d)
    if n < 2:
        return float("nan"), float("nan"), float("nan")
    m = float(d.mean())
    u, inv = np.unique(b, return_inverse=True)
    G = len(u)
    s = np.bincount(inv, weights=d - m, minlength=G)
    se = math.sqrt(G / max(G - 1, 1) * float((s * s).sum())) / n
    return m, se, (m / se if se > 0 else float("nan"))


def seg_blocks(t: np.ndarray, start: int) -> np.ndarray:
    return E20.block_ids(np.asarray(t, np.int64), start)


# ============================================================================ learners
def fit_predict(fam: str, Xtr: np.ndarray, ytr: np.ndarray, Xte: list[np.ndarray], seed: int = 0) -> dict:
    """Fit one family on standardised rows; return {'p': [test probabilities per Xte], 'seeds': per-seed list (MLP only)}."""
    if fam == "logit":
        from sklearn.linear_model import LogisticRegression

        m = LogisticRegression(C=LOGIT_C, max_iter=500)
        m.fit(Xtr, ytr)
        return {"p": [m.predict_proba(X)[:, 1] for X in Xte], "coef": m.coef_[0].tolist()}
    if fam == "ridge":
        from sklearn.linear_model import Ridge

        m = Ridge(alpha=RIDGE_ALPHA)
        m.fit(Xtr, ytr)
        return {"p": [np.clip(m.predict(X), RIDGE_CLIP, 1 - RIDGE_CLIP) for X in Xte]}
    if fam == "lgbm":
        import lightgbm as lgb

        ds = lgb.Dataset(Xtr, ytr, free_raw_data=False)
        m = lgb.train({**LGB_PARAMS, "seed": seed, "bagging_seed": seed, "feature_fraction_seed": seed}, ds, LGB_TREES)
        return {"p": [m.predict(X) for X in Xte]}
    if fam == "mlp":
        ps = mlp_fit_predict(Xtr, ytr, Xte, MLP_SEEDS)
        return {"p": [np.mean(p, axis=0) for p in ps], "seeds": ps}
    raise ValueError(fam)


def mlp_fit_predict(Xtr: np.ndarray, ytr: np.ndarray, Xte: list[np.ndarray], seeds=MLP_SEEDS) -> list[np.ndarray]:
    """Five independent one-hidden-layer nets (16 ReLU units, logistic output) trained jointly (batched over seeds) by full-batch
    Adam (lr 0.01, L2 1e-4 on weights, <= 400 steps), each with its own random 10 % validation split and early stopping (best
    validation weights, patience 10 evaluations of 10 steps). Returns per Xte an array (n_seeds, n) of probabilities."""
    import torch

    torch.set_num_threads(1)
    S = len(seeds)
    n, p = Xtr.shape
    X = torch.as_tensor(np.asarray(Xtr, np.float32))
    y = torch.as_tensor(np.asarray(ytr, np.float32))
    vm = np.zeros((S, n), bool)
    for k, s in enumerate(seeds):
        r = np.random.default_rng(1000 + int(s))
        vm[k, r.random(n) < MLP_VAL] = True
    VM = torch.as_tensor(vm)
    TM = ~VM
    W1 = torch.empty(S, p, MLP_UNITS)
    b1 = torch.zeros(S, MLP_UNITS)
    W2 = torch.empty(S, MLP_UNITS)
    b2 = torch.zeros(S)
    for k, s in enumerate(seeds):
        g = torch.Generator().manual_seed(int(s))
        W1[k] = torch.randn(p, MLP_UNITS, generator=g) * math.sqrt(2.0 / p)
        W2[k] = torch.randn(MLP_UNITS, generator=g) * math.sqrt(1.0 / MLP_UNITS)
    params = [W1, b1, W2, b2]
    for q in params:
        q.requires_grad_(True)
    opt = torch.optim.Adam(params, lr=MLP_LR)
    bce = torch.nn.functional.binary_cross_entropy_with_logits

    def logits(Xm):
        h = torch.relu(torch.einsum("np,sph->snh", Xm, W1) + b1[:, None, :])
        return torch.einsum("snh,sh->sn", h, W2) + b2[:, None]

    best = [float("inf")] * S
    best_state = [None] * S
    bad = [0] * S
    ntr = TM.sum(1).clamp(min=1).float()
    nva = VM.sum(1).clamp(min=1).float()
    for step in range(MLP_STEPS):
        opt.zero_grad()
        z = logits(X)
        L = bce(z, y.expand(S, n), reduction="none")
        loss = ((L * TM).sum(1) / ntr).sum() + MLP_L2 * ((W1 ** 2).sum() + (W2 ** 2).sum())
        loss.backward()
        opt.step()
        if step % MLP_EVAL == MLP_EVAL - 1:
            with torch.no_grad():
                Lv = (bce(logits(X), y.expand(S, n), reduction="none") * VM).sum(1) / nva
            for k in range(S):
                v = float(Lv[k])
                if v < best[k] - 1e-6:
                    best[k], bad[k] = v, 0
                    best_state[k] = [W1[k].detach().clone(), b1[k].detach().clone(), W2[k].detach().clone(), b2[k].detach().clone()]
                else:
                    bad[k] += 1
            if all(b >= MLP_PATIENCE for b in bad):
                break
    with torch.no_grad():
        for k in range(S):
            if best_state[k] is not None:
                W1[k], b1[k], W2[k], b2[k] = best_state[k]
        out = []
        for Xe in Xte:
            out.append(torch.sigmoid(logits(torch.as_tensor(np.asarray(Xe, np.float32)))).numpy().astype(float))
    return out


# ============================================================================ the pipeline
def pipeline(X: np.ndarray, y: np.ndarray, S: np.ndarray, t: np.ndarray, origins: list[tuple[int, int]], fams=FAMILIES,
             all_families: bool = False, lgb_seed: int = 0) -> dict:
    """The purged walk-forward. origins = [(origin, test_end)]. For each: fit the baseline (logistic on S_M) and choose the family by
    inner-validation log loss; refit the chosen family on the whole (thinned) training set; score every test state in
    [origin, test_end). Returns p_base, p_model (NaN outside the test windows), the chosen family per origin and, with
    all_families, every family's test probabilities (and the MLP's per-seed ones)."""
    n = len(y)
    fin = np.isfinite(y)
    th = thin_mask(t)
    p_base, p_model = np.full(n, np.nan), np.full(n, np.nan)
    fam_p = {f: np.full(n, np.nan) for f in fams} if all_families else {}
    mlp_seeds = np.full((len(MLP_SEEDS), n), np.nan) if all_families and "mlp" in fams else None
    chosen, inner_ll = [], []
    for o, o1 in origins:
        te = fin & (t >= o) & (t < o1)
        tr = fin & th & train_mask(t, o)
        if te.sum() == 0 or tr.sum() < 200:
            chosen.append(None)
            inner_ll.append(None)
            continue
        itr, va = inner_split(t, tr, o)
        # baseline on S_M (standardised inside the fold)
        sb_tr, (sb_te,) = prep(S[tr][:, None], [S[te][:, None]])
        p_base[te] = fit_predict("logit", sb_tr, y[tr], [sb_te])["p"][0]
        # inner selection
        lls = {}
        if itr.sum() >= 200 and va.sum() >= 50:
            Xi, (Xv,) = prep(X[itr], [X[va]])
            for f in fams:
                pv = fit_predict(f, Xi, y[itr], [Xv], seed=lgb_seed)["p"][0]
                lls[f] = float(logloss_i(y[va], pv).mean())
            best = min(lls, key=lls.get)
        else:
            best = "logit"
        chosen.append(best)
        inner_ll.append(lls)
        Xa, (Xt,) = prep(X[tr], [X[te]])
        if all_families:
            for f in fams:
                r = fit_predict(f, Xa, y[tr], [Xt], seed=lgb_seed)
                fam_p[f][te] = r["p"][0]
                if f == "mlp" and mlp_seeds is not None:
                    mlp_seeds[:, te] = r["seeds"][0]
            p_model[te] = fam_p[best][te]
        else:
            p_model[te] = fit_predict(best, Xa, y[tr], [Xt], seed=lgb_seed)["p"][0]
    return {"p_base": p_base, "p_model": p_model, "chosen": chosen, "inner_ll": inner_ll, "fam_p": fam_p, "mlp_seeds": mlp_seeds}


def all_origins() -> list[tuple[int, int]]:
    ends = list(ORIGINS_IS[1:]) + [IS_END]
    return [(o, e) for o, e in zip(ORIGINS_IS, ends, strict=True)] + [(ORIGIN_HO, HO_END)]


def seg_stats(y: np.ndarray, p_base: np.ndarray, p_model: np.ndarray, t: np.ndarray, mask: np.ndarray | None = None) -> dict:
    """Mean log-loss gain, CR1 se and t per segment (IS pooled, HO) and per era (E1 2022, E2, E3, HO)."""
    d = logloss_i(y, p_base) - logloss_i(y, p_model)
    ok = np.isfinite(d) & np.isfinite(y)
    if mask is not None:
        ok &= mask
    out = {}
    for nm, (a, b) in (("IS", (IS_START, IS_END)), ("HO", (HO_START, HO_END)), ("E1", (IS_START, ERAS["E1"][1])), ("E2", ERAS["E2"]),
                       ("E3", ERAS["E3"])):
        m = ok & (t >= a) & (t < b)
        mean, se, tt = cr1_t(d[m], seg_blocks(t[m], a))
        out[nm] = {"d": mean, "se": se, "t": tt, "n": int(m.sum()), "ll_base": float(logloss_i(y[m], p_base[m]).mean()) if m.any() else None,
                   "ll_model": float(logloss_i(y[m], p_model[m]).mean()) if m.any() else None}
    return out


# ============================================================================ no-signal worlds
def shift_perm(sym: np.ndarray, t: np.ndarray, rng, valid: np.ndarray | None = None, min_d: int = SHIFT_MIN_D, tries: int = 30) -> np.ndarray:
    """A permutation index: within each symbol, the time-ordered (valid) states rolled by a random offset so that >= 95 % of re-paired
    states are >= min_d days apart (circular over the symbol's states). Rows outside `valid` map to themselves."""
    n = len(t)
    perm = np.arange(n)
    valid = np.ones(n, bool) if valid is None else np.asarray(valid, bool)
    for s in np.unique(sym):
        ix = np.flatnonzero((sym == s) & valid)
        if len(ix) < 10:
            continue
        ix = ix[np.argsort(t[ix], kind="stable")]
        tt = t[ix]
        L = len(ix)
        for _ in range(tries):
            m = int(rng.integers(max(1, int(0.1 * L)), max(2, int(0.9 * L))))
            if (np.abs(np.roll(tt, -m) - tt) >= min_d * DAY).mean() >= 0.95:
                break
        perm[ix] = np.roll(ix, -m)
    return perm


def lines(fams: dict[str, np.ndarray], rw_key: str | None) -> dict:
    return CM.lines(fams, rw_key)


def power(d: np.ndarray, se: np.ndarray, hi: float, delta: float) -> float:
    d, se = np.asarray(d, float), np.asarray(se, float)
    ok = np.isfinite(d) & np.isfinite(se) & (se > 0)
    if not ok.any():
        return float("nan")
    return float(np.mean((d[ok] + delta) / se[ok] > hi))


def vif(X: np.ndarray) -> list[float]:
    X = X[np.all(np.isfinite(X), axis=1)]
    X = (X - X.mean(0)) / np.where(X.std(0) > 0, X.std(0), 1.0)
    out = []
    for j in range(X.shape[1]):
        o = np.delete(X, j, axis=1)
        A = np.c_[np.ones(len(o)), o]
        b = np.linalg.lstsq(A, X[:, j], rcond=None)[0]
        r = X[:, j] - A @ b
        r2 = 1 - r.var() / X[:, j].var() if X[:, j].var() > 0 else 1.0
        out.append(float(1 / max(1 - r2, 1e-12)))
    return out


# ============================================================================ the panel
def load_stream():
    from ai_trader.research.edge20 import book as B

    st = B.stream()
    closed, opened = B.walk(st)
    log(f"[stream] {len(st['symbols'])} symbols; closed {len(closed)}, open {len(opened)}")
    return st, closed, opened


def build_panel(st: dict, trades: list[dict]) -> tuple[dict, dict]:
    """CHMOM's panel (frozen build) plus the CHML feature matrix, targets and the M_* score. Returns (P, F)."""
    from ai_trader.research.chmom import panel as PN
    from ai_trader.research.chrest import premise as CRP

    syms = st["symbols"]
    G = PN.grids(st)
    P = PN.build(st, trades, G)
    ZG = CRP.zone_grids(st)
    n = len(P["t"])
    zd = np.full(n, np.nan)
    zon = np.zeros(n, np.int8)
    for n_s, s in enumerate(syms):
        q = P["sym"] == n_s
        if not q.any():
            continue
        ix, sd = P["idx"][q], P["side"][q]
        zd[q] = zone_d(ZG[s]["d_near1_up"][ix], ZG[s]["d_near1_dn"][ix], sd)
    Z = CRP.z_flags(P, ZG, syms)
    zon[:] = Z
    bs = G["btc"]
    F = {"a": P["a"], "slope": P["slope"], "stop_sig": P["stop_sig"], "fund_side": fund_side(P["pct"], P["side"]),
         "dln_oi": np.asarray(P["dln"], float), "fav24": np.asarray(P["fav"], float),
         "drv_gap": drv_gap(bs["gap_up"], bs["gap_dn"], P["gi"], P["fav_drv"]), "zone_d": zd, "side": P["side"].astype(float)}
    F["X"] = np.column_stack([F[k] for k in FEATS]).astype(float)
    F["S_M"] = s_m(P["M_level"], P["M_slope"], P["M_stop"])
    F["Z"] = zon
    R = P["R72"]
    F["y"] = np.where(np.isfinite(R), (R < 0).astype(float), np.nan)
    Fh = P["R72_fh"]
    F["y_fh"] = np.where(np.isfinite(Fh), (Fh < 0).astype(float), np.nan)
    Hd = P["hedged"]
    F["y_hed"] = np.where(np.isfinite(Hd), (Hd < 0).astype(float), np.nan)
    return P, F


def save_panel(P: dict, F: dict, name: str = "panel.npz") -> Path:
    SCRATCH.mkdir(parents=True, exist_ok=True)
    p = SCRATCH / name
    keep = {k: P[k] for k in ("t", "sym", "trade", "side", "idx", "era", "R72", "R72_fh", "hedged", "stop72", "F_M", "F_v1", "M_level", "M_slope",
                              "M_stop", "ds", "den")}
    np.savez_compressed(p, **{f"P_{k}": (np.asarray(v).astype(str) if np.asarray(v).dtype == object else np.asarray(v)) for k, v in keep.items()}, **{f"F_{k}": np.asarray(F[k]) for k in ("X", "S_M", "Z", "y", "y_fh", "y_hed")})
    return p


def load_panel(name: str = "panel.npz") -> tuple[dict, dict]:
    with np.load(SCRATCH / name, allow_pickle=False) as f:
        P = {k[2:]: f[k] for k in f.files if k.startswith("P_")}
        F = {k[2:]: f[k] for k in f.files if k.startswith("F_")}
    return P, F


# ============================================================================ IO, gate
def guard(p: Path) -> Path:
    s = str(Path(p).resolve()).replace("\\", "/")
    if "/data/lake" in s or "/research/desk" in s:
        raise PermissionError("never write to the lake or research/desk")
    if "/data/research/chml" not in s:
        raise PermissionError(f"refusing to write {p} (outputs go to data/research/chml/)")
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    return Path(p)


def save(name: str, obj) -> Path:
    p = guard(OUT / name)
    p.write_text(json.dumps(jsonable(obj), indent=1, default=str), encoding="utf-8", newline="\n")
    return p


def load(name: str):
    return json.loads((OUT / name).read_text(encoding="utf-8"))


def log(*a) -> None:
    print(datetime.now(UTC).strftime("%H:%M:%S"), *a, flush=True)


def gate() -> dict:
    p = OUT / "premise.json"
    if not p.is_file():
        raise SystemExit("CHML: premise.json missing (run D-CHML-P first; RB-1)")
    pr = json.loads(p.read_text(encoding="utf-8"))
    if not pr.get("all_pass"):
        raise SystemExit(f"CHML: premise checks did not pass (RB-1): {[k for k, v in pr.get('checks', {}).items() if not v]}")
    for rel, h in (pr.get("sha256") or {}).items():
        if sha_file(ROOT / rel) != h:
            raise SystemExit(f"CHML: input {rel} changed since the premise (RB-1)")
    return pr


def origin_registry(rev: str = "origin/main") -> dict:
    import yaml

    return yaml.safe_load(origin_text("research/hypotheses.yaml", rev)).get("hypotheses", {})


def _append(name: str, b: bytes) -> None:
    with guard(CAP / name).open("ab") as g:
        g.write(b.replace(b"\r\n", b"\n"))


def diary(kind: str, title: str, body: str, hyps=(), tags=("CHML",)) -> dict:
    """ai_trader.research.diary.entry, then only this entry's block and index line are captured (LF) for the commit on origin's blob."""
    from ai_trader.core.time import now
    from ai_trader.research import diary as DI

    d = ROOT / "research" / "diary"
    md = d / f"{now():%Y-%m-%d}.md"
    ix = d / "index.jsonl"
    s_md = md.stat().st_size if md.exists() else 0
    s_ix = ix.stat().st_size if ix.exists() else 0
    row = DI.entry(kind, title, body, tags=list(tags), hypotheses=list(hyps))
    md = d / f"{datetime.fromisoformat(row['ts']):%Y-%m-%d}.md"
    with md.open("rb") as f:
        f.seek(s_md if md.name == f"{now():%Y-%m-%d}.md" else 0)
        b_md = f.read()
    with ix.open("rb") as f:
        f.seek(s_ix)
        b_ix = f.read()
    head = f"## {row['ts'][11:16]} UTC [{kind}] {title}".encode()
    i = b_md.find(head)
    if i < 0:
        raise RuntimeError("diary capture: own entry not found; stop and rebuild by hand")
    j = b_md.find(b"\n## ", i + 1)
    blk = b_md[i:] if j < 0 else b_md[i:j + 1]
    lines_ = [ln for ln in b_ix.splitlines(keepends=True) if json.loads(ln).get("ts") == row["ts"] and json.loads(ln).get("title") == title]
    if len(lines_) != 1:
        raise RuntimeError("diary capture: own index line not found exactly once; stop and rebuild by hand")
    _append(f"{md.name}.append", blk)
    _append("index.jsonl.append", lines_[0])
    return row


def record(hid: str, segment: str, verdict: str, metrics: dict, note: str, data: str = "", registry: dict | None = None) -> dict:
    from ai_trader.research import hypotheses as H

    m = jsonable(metrics)
    m.setdefault("tier3a", False)
    m.setdefault("programme", PROGRAMME)
    m.setdefault("version", VERSION)
    reg = registry if registry is not None else origin_registry()
    old = H.registry
    H.registry = lambda: reg
    try:
        row = H.record(hid, segment, verdict, m, note=note, data=data)
    finally:
        H.registry = old
    _append("results.append", (json.dumps(row, default=float) + "\n").encode("utf-8"))
    return row


def ledger_root() -> Path:
    root = Path(os.environ.get("CHML_LEDGER_ROOT") or (Path(tempfile.gettempdir()) / "chml_ledger_root"))
    for rel in ("research/hypotheses.yaml", "research/hypotheses_results.jsonl", "research/ledger/trials.yaml",
                "research/ledger/forward_reads.yaml"):
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(origin_text(rel), encoding="utf-8", newline="\n")
    return root


def n_trials(family: str, as_of: str = "2027-01-02") -> int:
    from ai_trader.research import ledger as L

    return L.n_trials(family, as_of=as_of, root=ledger_root())


def ledger_family(label: str) -> str:
    from ai_trader.research import ledger as L

    return L.family_of(label, root=ledger_root())
