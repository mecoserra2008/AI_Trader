"""OSA-ALTBETA-CLAUSE: an alt-index beta clause beside btc_beta, against the live sector labels at equal blocking budget, on
CLUSTR's bn1h panel (redata.sect.load_panel, unchanged) and CLUSTR's month-start origins and eligible pairs (clustr.crypto's
origin conventions: labelled, 720 h of history, non-btc_beta, >= 300 outcome returns).

At origin o with the trailing 719 returns of [o - 720 h, o):
  alt index    a_t(-j) = equal-weight mean of the panel's returns at t over every column except BTCUSDT, ETHUSDT and coin j
               (leave-one-out; columns missing at t drop out), orthogonalised to BTC (OLS residual on r_btc over the window);
  alt beta     OLS slope of the coin's BTC-beta residual e_j = r_j - beta_j r_btc on that orthogonalised index (pairwise
               complete, >= 300 hours; NaN -> never in the block);
  clause       the m eligible coins with the highest alt beta form one block (every other coin alone), m with C(m, 2) closest
               to the labels' within-pair count at o (common.top_block; ties -> the smaller m): budget-matched as CLUSTR;
  outcome      CLUSTR's: Pearson of two residual series over [o, o + 720 h) (>= 300 complete hours).
D = Delta_altbeta - Delta_labels over the era's origins (clustr.common.diff_stat, NW lag 2).
Arms: the top tercile (unmatched); the union (label or alt block) vs labels; Delta_altbeta - Delta_clusters (CLUSTR's budget-
matched average-linkage clusters, clustr.common.cut_matched); a volume-weighted alt index (weights = each coin's trailing
720 h quote volume, known at o: the named proxy for 'cap-weighted', no market caps are on disk).
"""

from __future__ import annotations

import numpy as np

from ai_trader.research.clusx import common as C

VARIANTS = ("alt", "lab", "sm", "tercile", "union", "altvw")


def load_qv(P: dict) -> np.ndarray:
    """Quote volume per panel column on the panel's grid (stresscorr.data.build_panel('bn', ..)'s QV; NaN when absent)."""
    from ai_trader.research.stresscorr.data import build_panel

    t0, t1 = int(P["ts"][0]), int(P["ts"][-1]) + C.H1
    Q = build_panel("bn", P["symbols"][1:], t0, t1)
    ix = {s: j for j, s in enumerate(Q["symbols"])}
    out = np.full(P["R"].shape, np.nan, dtype=np.float32)
    for j, s in enumerate(P["symbols"]):
        if s in ix:
            out[:, j] = Q["QV"][:, ix[s]]
    return out


def alt_betas(Wm: np.ndarray, js: np.ndarray, beta: np.ndarray, idx_cols: np.ndarray, w: np.ndarray | None = None) -> np.ndarray:
    """Alt beta of each eligible column js on the trailing block Wm (rows = hours, column 0 = BTC)."""
    from ai_trader.research.deskaud2 import sect as DS

    X = Wm[:, idx_cols]
    F = np.isfinite(X)
    wt = np.ones(len(idx_cols)) if w is None else np.where(np.isfinite(w) & (w > 0), w, 0.0)
    Sx = np.where(F, X, 0.0) @ wt
    Sw = F.astype(float) @ wt
    pos = {c: k for k, c in enumerate(idx_cols)}
    rb = Wm[:, 0]
    out = np.full(len(js), np.nan)
    A = np.full((Wm.shape[0], len(js)), np.nan)
    for q, j in enumerate(js):
        s, sw = Sx.copy(), Sw.copy()
        if j in pos:
            k = pos[j]
            fj = F[:, k]
            s[fj] -= wt[k] * X[fj, k]
            sw[fj] -= wt[k]
        with np.errstate(invalid="ignore", divide="ignore"):
            A[:, q] = np.where(sw > 0, s / sw, np.nan)
    _, ba, _, _ = DS._corr_beta(A, rb, C.MIN_PAIR)
    Ao = A - ba[None, :] * rb[:, None]
    E = Wm[:, js] - beta[None, :] * rb[:, None]
    ok = np.isfinite(Ao) & np.isfinite(E)
    n = ok.sum(0).astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        ma = np.where(ok, Ao, 0).sum(0) / n
        me = np.where(ok, E, 0).sum(0) / n
        da = np.where(ok, Ao - ma, 0)
        de = np.where(ok, E - me, 0)
        out = (da * de).sum(0) / (da * da).sum(0)
    out[n < C.MIN_PAIR] = np.nan
    return out


def origin_block(P: dict, o: int, qv: np.ndarray | None = None, counts_only: bool = False) -> dict | None:
    from ai_trader.research.clustr import common as CC
    from ai_trader.research.deskaud2 import common as DC
    from ai_trader.research.deskaud2 import sect as DS

    ts, R = P["ts"], P["R"]
    i = int(np.searchsorted(ts, o))
    if i >= len(ts) or ts[i] != o or i - DC.CORR_W < 0:
        return None
    Wm = R[i - DC.CORR_W + 1:i]
    O = R[i:min(i + DC.CORR_W, len(ts))]
    r, b, _, _ = DS._corr_beta(Wm[:, 1:], Wm[:, 0], DC.CORR_MIN_OBS)
    hist = P["first"][1:] <= i - DC.CORR_W
    beta_cl = ~np.isfinite(r) | (r > DC.CORR_THR)
    nout = np.isfinite(O[:, 1:]).sum(0)
    elig = hist & ~beta_cl & (nout >= CC.MIN_PAIR)
    js = np.flatnonzero(elig) + 1
    if len(js) < max(CC.K_CLUS, 3):
        return {"origin": int(o), "n": int(len(js))}
    labs = P["sectors"][js].astype(str)
    tgt = CC.within_pairs(labs)
    bj = b[js - 1]
    idx_cols = np.array([j for j in range(1, len(P["symbols"])) if P["symbols"][j] != C.ETH])
    ab = alt_betas(Wm, js, bj, idx_cols)
    parts = {"lab": labs}
    parts["alt"], m_alt = C.top_block(ab, tgt)
    mt = int(np.ceil(len(js) / 3))
    parts["tercile"], _ = C.top_block(ab, mt * (mt - 1) / 2)
    from ai_trader.research.clustr import crypto as K

    rt = K._trail_corr(Wm, js, b)
    parts["sm"], k_sm = CC.cut_matched(rt, tgt, "average")
    if qv is not None:
        wv = np.nanmean(qv[i - DC.CORR_W:i][:, idx_cols], axis=0) if i - DC.CORR_W >= 0 else None
        abv = alt_betas(Wm, js, bj, idx_cols, w=wv)
        parts["altvw"], _ = C.top_block(abv, tgt)
    iu, ju = np.triu_indices(len(js), 1)
    within = {k: (np.asarray(v)[iu] == np.asarray(v)[ju]) for k, v in parts.items()}
    within["union"] = within["lab"] | within["alt"]
    out = {"origin": int(o), "n": int(len(js)), "syms": [P["symbols"][j] for j in js], "m_alt": int(m_alt), "k_sm": int(k_sm), "target": int(tgt),
           "pairs": int(len(iu)), "pairs_within": {k: int(v.sum()) for k, v in within.items()},
           "overlap_alt_lab": int((within["alt"] & within["lab"]).sum()), "overlap_alt_sm": int((within["alt"] & within["sm"]).sum()),
           "alt_block": [P["symbols"][js[q]] for q in np.flatnonzero(parts["alt"] == 1)],
           "alt_beta": {P["symbols"][js[q]]: (float(ab[q]) if np.isfinite(ab[q]) else None) for q in range(len(js))}}
    if counts_only:
        return out
    E = O[:, js] - bj[None, :] * O[:, [0]]
    rc, _ = DS.pair_corr(E, CC.MIN_PAIR)
    rp = rc[iu, ju]
    ok = np.isfinite(rp)
    out["sums"] = {k: CC.sums(rp[ok], w[ok]) for k, w in within.items()}
    out["pairs_scored"] = int(ok.sum())
    return out


def era_blocks(P: dict, era: str, qv=None, counts_only: bool = False) -> list[dict]:
    from ai_trader.research.clustr import crypto as K

    out = []
    for o in K.month_origins(era):
        b = origin_block(P, int(o), qv, counts_only)
        if b is not None and "syms" in b:
            out.append(b)
    return out


def era_stat(bl: list[dict], a: str = "alt", b: str = "lab", mult: float | None = None) -> dict:
    from ai_trader.research.clustr.common import CLUS_LAG, diff_stat

    bl = [x for x in bl if "sums" in x and a in x["sums"] and b in x["sums"]]
    if len(bl) < 3:
        return {"verdict": "inconclusive", "origins": len(bl), "D": None, "p": 1.0}
    return diff_stat(np.array([x["sums"][a] for x in bl]), np.array([x["sums"][b] for x in bl]), CLUS_LAG, mult)


def strip(bl: list[dict]) -> list[dict]:
    return [{k: v for k, v in x.items() if k not in ("syms", "alt_beta")} | {"origin": C.iso(x["origin"])} for x in bl]
