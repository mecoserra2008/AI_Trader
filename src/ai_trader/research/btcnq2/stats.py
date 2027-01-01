"""BTCNQ2 statistics (frozen at the premise commit).

TAIL BETA. beta_tail = OLS slope with intercept of z_B on z_N over days with |z_N| > 2; beta_body over days with |z_N| <= 1;
diff = beta_tail - beta_body; se = sqrt(se_tail^2 + se_body^2) with HC1 sandwich SEs (the two day sets are disjoint); t = diff
/ se. The contrast is on the slope, never the correlation (Forbes-Rigobon: conditioning on large |x| inflates a correlation
under a constant linear tie; the conditional OLS slope is unbiased under linearity). Registered lines come from null worlds
(premise PS-1(d)): t_pass = max q95 and t_contra = min q05 of the pooled t over every family and planted common beta; each
period's line = the max q05 of its t over the same worlds.

Null families (x = the real z_N throughout, so the real NQ vol path and tail days are kept):
  shift   y* = b0 x + z_B(d - 7k days), BTC's own z shifted by k whole weeks (circular over the data span): real fat tails and
          vol clustering, independent of x;
  hetero  as shift with the noise scaled by sqrt((1 + x^2) / 2) (noise variance rising with the NQ move);
  flip    y* = b0 x + eta_d z_B(d), eta iid +-1: the real joint BTC / NQ vol path kept day by day (common vol) with zero sign
          correlation at b0 = 0 (the Forbes-Rigobon world);
  raw     constant beta in raw returns with both real vol paths: r_B* = beta_raw r_N + eta r_B, z_B* re-standardised on its own
          trailing 60-row sd (beta_raw = b0 x median(s_B) / median(s_N)); b0 does not cancel here.

PAIRED RECALL (OSA-NQVAR-TAG). Joint moves J (|z_B| > 2, |z_N| > 2, same sign) on hours where both tags are defined; recall(T)
= share of J flagged by T; per trade day, d = #(J flagged by B only) - #(J flagged by A only); S = sum d; p_up = share of
N_FLIP day-level sign flips with S* >= S (plus one in numerator and denominator), p_dn likewise for S* <= S.
"""

from __future__ import annotations

import math

import numpy as np

from . import common as C


def slope_hc(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """OLS slope with intercept and HC1 SE; y may be 2-D (rows = worlds, same x)."""
    x = np.asarray(x, float)
    Y = np.atleast_2d(y)
    n = len(x)
    if n < 3:
        return np.full(Y.shape[0], np.nan), np.full(Y.shape[0], np.nan)
    xc = x - x.mean()
    sxx = float(xc @ xc)
    yc = Y - Y.mean(1, keepdims=True)
    b = yc @ xc / sxx
    e = yc - b[:, None] * xc[None, :]
    v = n / (n - 2) * ((e * e) @ (xc * xc)) / sxx ** 2
    return b, np.sqrt(v)


def tb(x: np.ndarray, y: np.ndarray) -> dict:
    """Tail - body contrast (y 1-D or 2-D)."""
    tail = np.abs(x) > C.TAIL
    body = np.abs(x) <= C.BODY
    Y = np.atleast_2d(y)
    bt, st = slope_hc(x[tail], Y[:, tail])
    bb, sb = slope_hc(x[body], Y[:, body])
    diff = bt - bb
    se = np.sqrt(st * st + sb * sb)
    return {"b_tail": bt, "b_body": bb, "se_tail": st, "se_body": sb, "diff": diff, "se": se, "t": diff / se,
            "n_tail": int(tail.sum()), "n_body": int(body.sum())}


def corr_tb(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Correlations on tail and body days (the Forbes-Rigobon companion; never the registered contrast)."""
    Y = np.atleast_2d(y)
    out = []
    for m in (np.abs(x) > C.TAIL, np.abs(x) <= C.BODY):
        xx = x[m] - x[m].mean()
        yy = Y[:, m] - Y[:, m].mean(1, keepdims=True)
        out.append((yy @ xx) / np.sqrt((xx @ xx) * (yy * yy).sum(1)))
    return out[0], out[1]


def one(c: dict) -> dict:
    """Scalar view of a 1-row tb() result."""
    return {k: (float(v[0]) if isinstance(v, np.ndarray) else v) for k, v in c.items()}


def noslope(x: np.ndarray, y: np.ndarray) -> float:
    """Slope through the origin (arm: one-sided tails)."""
    return float((x @ y) / (x @ x)) if len(x) else float("nan")


# ============================================================================ null worlds
def shift_src(od: np.ndarray, k_weeks: int, lo: int, L: int) -> np.ndarray:
    """Source ordinal day for a whole-week shift, circular inside [lo, lo + L)."""
    return lo + ((od - 7 * k_weeks - lo) % L)


def shift_values(od_eval: np.ndarray, od_all: np.ndarray, v_all: np.ndarray, ks: list[int]) -> np.ndarray:
    """(len(ks), len(od_eval)) matrix of v_all at the shifted dates (NaN where the source date has no value)."""
    lo = int(od_all.min())
    L = int(math.ceil((od_all.max() - lo + 1) / 7.0)) * 7
    lut = np.full(L, np.nan)
    lut[od_all - lo] = v_all
    out = np.empty((len(ks), len(od_eval)))
    for i, k in enumerate(ks):
        out[i] = lut[shift_src(od_eval, k, lo, L) - lo]
    return out


def shift_ks(od_all: np.ndarray, n: int) -> list[int]:
    span_w = int((od_all.max() - od_all.min()) // 7)
    cand = list(range(C.SHIFT_MIN_W, span_w - C.SHIFT_MIN_W))
    if len(cand) <= n:
        return cand
    idx = np.linspace(0, len(cand) - 1, n).round().astype(int)
    return sorted({cand[i] for i in idx})


def world_y(D: dict, fam: str, b0: float, ks: list[int], seed: int, delta: float = 0.0) -> np.ndarray:
    """(W, T) simulated z_B on D's full grid for one family; x = the real z_N (D['zb'] is the x side)."""
    x = D["zb"]
    od = D["od"]
    T = len(od)
    rng = np.random.default_rng(seed)
    W = len(ks)
    slope = b0 + delta * (np.abs(x) > C.TAIL)
    if fam in ("shift", "hetero"):
        fin = np.isfinite(D["za"])
        e = shift_values(od, od[fin], D["za"][fin], ks)
        if fam == "hetero":
            e = e * np.sqrt((1.0 + x * x) / 2.0)[None, :]
        return slope[None, :] * x[None, :] + e
    eta = rng.choice(np.array([-1.0, 1.0]), size=(W, T))
    if fam == "flip":
        return slope[None, :] * x[None, :] + eta * D["za"][None, :]
    if fam == "raw":
        sa, sb = D["sa"], D["sb"]
        braw = b0 * float(np.nanmedian(sa) / np.nanmedian(sb))
        rb = D["rb"]
        rstar = braw * rb[None, :] + eta * D["ra"][None, :]
        if delta:
            rstar = rstar + delta * float(np.nanmedian(sa) / np.nanmedian(sb)) * (np.abs(x) > C.TAIL)[None, :] * rb[None, :]
        from .data import zscore

        z, _ = zscore(rstar)
        return z
    raise ValueError(fam)


def eval_worlds(D: dict, Y: np.ndarray, masks: dict) -> dict:
    """{segment: tb() arrays} for each named mask over the worlds' y matrix (rows with NaN y are dropped per world)."""
    x = D["zb"]
    out = {}
    for name, m in masks.items():
        Ym = Y[:, m]
        xm = x[m]
        fin = np.isfinite(Ym).all(0)
        if fin.mean() > 0.97:                      # common support across worlds: drop the few NaN columns for all
            out[name] = tb(xm[fin], Ym[:, fin])
        else:                                      # per-world support
            rows = [tb(xm[np.isfinite(r)], r[np.isfinite(r)]) for r in Ym]
            out[name] = {k: np.array([float(np.ravel(rw[k])[0]) for rw in rows]) for k in ("diff", "se", "t", "b_tail", "b_body")}
            out[name] |= {"n_tail": rows[0]["n_tail"], "n_body": rows[0]["n_body"]}
    return out


# ============================================================================ registered rules
def tb_verdict_is(t: float, t_p: dict, lines: dict, n_tail: int, n_tail_p: dict) -> tuple[str, dict]:
    """IS: supports iff t > t_pass and every period's t_p >= its line (each with enough tail days); contradicts iff t < t_contra."""
    per_ok = {p: bool(n_tail_p[p] >= C.MIN_TAIL["P"] and t_p[p] >= lines["period_q05"][p]) for p in C.PERIODS}
    if n_tail < C.MIN_TAIL["IS"]:
        return "inconclusive", per_ok
    if t > lines["IS"]["pass"] and all(per_ok.values()):
        return "supports", per_ok
    if t < lines["IS"]["contra"]:
        return "contradicts", per_ok
    return "inconclusive", per_ok


def tb_verdict_one(t: float, lines: dict, n_tail: int, nmin: int) -> str:
    if n_tail < nmin or not np.isfinite(t):
        return "inconclusive"
    return "supports" if t > lines["pass"] else ("contradicts" if t < lines["contra"] else "inconclusive")


def p_cal(t: float, t_pass: float) -> float:
    """Calibrated one-sided p (BTCEQ's convention): norm_sf(t x 1.645 / t_pass)."""
    return 0.5 * math.erfc((t * 1.6448536269514722 / t_pass) / math.sqrt(2.0))


# ============================================================================ paired recall
def joint(x: np.ndarray, y: np.ndarray, z: float = C.JZ) -> np.ndarray:
    return (np.abs(x) > z) & (np.abs(y) > z) & (np.sign(x) == np.sign(y))


def recall_test(J: np.ndarray, A: np.ndarray, B: np.ndarray, td: np.ndarray, n_flip: int, seed: int) -> dict:
    """Paired day-cluster sign-flip test of recall(B) - recall(A) on joint moves J."""
    nJ = int(J.sum())
    if nJ == 0:
        return {"n_joint": 0, "recall_A": float("nan"), "recall_B": float("nan"), "diff": float("nan"), "p_up": 1.0, "p_dn": 1.0}
    rA, rB = float(A[J].mean()), float(B[J].mean())
    days = sorted(set(td[J].tolist()))
    pos = {d: i for i, d in enumerate(days)}
    di = np.array([pos[d] for d in td[J]])
    d = np.bincount(di, weights=(B[J] & ~A[J]).astype(float) - (A[J] & ~B[J]).astype(float), minlength=len(days))
    S = float(d.sum())
    rng = np.random.default_rng(seed)
    nz = d[d != 0]
    if len(nz) == 0:
        p_up = p_dn = 1.0
    else:
        sims = (rng.choice(np.array([-1.0, 1.0]), size=(n_flip, len(nz))) * nz[None, :]).sum(1)
        p_up = float((1 + (sims >= S - 1e-12).sum()) / (n_flip + 1))
        p_dn = float((1 + (sims <= S + 1e-12).sum()) / (n_flip + 1))
    return {"n_joint": nJ, "recall_A": rA, "recall_B": rB, "diff": rB - rA, "S": S, "n_B_only": int((B[J] & ~A[J]).sum()),
            "n_A_only": int((A[J] & ~B[J]).sum()), "n_both": int((A[J] & B[J]).sum()), "n_days_discordant": int(len(nz)),
            "p_up": p_up, "p_dn": p_dn, "rate_A": float(A.mean()), "rate_B": float(B.mean())}


def tag_verdict(c: dict, alpha: float = C.ALPHA, min_joint: int = 20) -> str:
    if c["n_joint"] < min_joint:
        return "inconclusive"
    if c["diff"] > 0 and c["p_up"] < alpha:
        return "supports"
    if c["diff"] < 0 and c["p_dn"] < alpha:
        return "contradicts"
    return "inconclusive"
