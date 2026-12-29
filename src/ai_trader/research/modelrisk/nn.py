"""MRA-NN-3 / MRA-NN-2 / MRA-NNV2: the BTC band the decision packet prints (live NN v1, data/journal/live_nn; read by
agent/decision.py live_line) and the parallel v2.1 shadow (data/journal/live_nn_v2).

Rows: the first journal line per id and the first scores row per (id, horizon) (D-MR-2 duplicates dropped); a scores row
with flag 'replay' or 'rerun' is not an issued forecast and is excluded. Parts are set by the line's as_of.
"""

from __future__ import annotations

import json
import math
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from ai_trader.research.modelrisk import common as C

V21_PIN = {"config_hash": "2d4ba801a6363fe9", "pnn_1h": ("e7c756d55281b7c0", "56ae1e478f50efbd"), "pnn_1d": ("0f22c2a234114985", "76037c1f8f01223c")}
SESSION_K = (4, 8, 12, 16, 20)
NN3_BAR = 0.75
NN2_MARGIN = -0.03
ALPHA_IS = 0.2


def _dt(s: str) -> datetime:
    t = datetime.fromisoformat(s.replace("Z", "+00:00"))
    return t if t.tzinfo else t.replace(tzinfo=UTC)


def _jl(p: Path) -> list[dict]:
    out = []
    if not p.is_file():
        return out
    for line in open(p, encoding="utf-8"):
        line = line.strip()
        if line:
            try:
                out.append(json.loads(line))
            except ValueError:
                pass
    return out


def load(root: Path) -> tuple[dict, dict]:
    first: dict = {}
    for f in sorted(root.glob("20*.jsonl")):
        for d in _jl(f):
            first.setdefault(d.get("id"), d)
    sc: dict = {}
    for r in _jl(root / "scores.jsonl"):
        sc.setdefault((r.get("id"), r.get("horizon")), r)
    return first, sc


def eligible(r: dict) -> bool:
    return not ({"replay", "rerun"} & set(r.get("flags") or []))


def rows(root: Path, horizon: str, window: tuple[datetime, datetime], pin: dict | None = None) -> list[dict]:
    first, sc = load(root)
    out = []
    for (i, h), r in sc.items():
        if h != horizon or not eligible(r):
            continue
        d = first.get(i)
        if d is None:
            continue
        if pin is not None and not pinned(d, pin):
            continue
        t = _dt(d["as_of"])
        if not (window[0] <= t < window[1]):
            continue
        net = (d.get("net") or {}).get(h) or {}
        aci = net.get("aci") or {}
        a80, a90 = aci.get("80") or {}, aci.get("90") or {}
        if r.get("r_pct") is None or "hit_aci80" not in r or "lo_pct" not in a80:
            continue
        out.append({"id": i, "t": t, "k": _dt(d["forecast_hour"]).hour if d.get("forecast_hour") else t.hour, "sigma": float(r.get("sigma_pct") or net.get("sigma_pct")),
                    "hit80": bool(r["hit_aci80"]), "hit90": bool(r.get("hit_aci90")) if "hit_aci90" in r else None, "r": float(r["r_pct"]),
                    "lo80": float(a80["lo_pct"]), "hi80": float(a80["hi_pct"]), "lo90": a90.get("lo_pct"), "hi90": a90.get("hi_pct"),
                    "pin7": r.get("pinball7"), "weekend": t.weekday() >= 5, "hour_key": i.split("-")[-1]})
    out.sort(key=lambda x: x["t"])
    return out


def pinned(d: dict, pin: dict) -> bool:
    m = d.get("models") or {}
    return (d.get("config_hash") == pin["config_hash"]
            and (m.get("pnn_1h", {}).get("pt_sha256"), m.get("pnn_1h", {}).get("frozen_json_sha256")) == pin["pnn_1h"]
            and (m.get("pnn_1d", {}).get("pt_sha256"), m.get("pnn_1d", {}).get("frozen_json_sha256")) == pin["pnn_1d"])


# ============================================================================ MRA-NN-3
def christoffersen(miss: np.ndarray) -> dict:
    m = np.asarray(miss, int)
    if len(m) < 3:
        return {"lr": None, "p": None}
    a, b = m[:-1], m[1:]
    n00, n01 = int(((a == 0) & (b == 0)).sum()), int(((a == 0) & (b == 1)).sum())
    n10, n11 = int(((a == 1) & (b == 0)).sum()), int(((a == 1) & (b == 1)).sum())

    def ll(k, n, p):
        return (k * math.log(p) if k else 0.0) + ((n - k) * math.log(1 - p) if n - k else 0.0)

    p01 = n01 / (n00 + n01) if n00 + n01 else 0.0
    p11 = n11 / (n10 + n11) if n10 + n11 else 0.0
    p = (n01 + n11) / (n00 + n01 + n10 + n11)
    if p in (0.0, 1.0):
        return {"lr": 0.0, "p": 1.0, "n": [n00, n01, n10, n11]}
    l0 = ll(n01 + n11, n00 + n01 + n10 + n11, p)
    l1 = ll(n01, n00 + n01, p01) if 0 < p01 < 1 else 0.0
    l1 += ll(n11, n10 + n11, p11) if 0 < p11 < 1 else 0.0
    lr = max(0.0, -2 * (l0 - l1))
    return {"lr": lr, "p": C.chi2_sf(lr, 1), "n": [n00, n01, n10, n11], "p01": p01, "p11": p11}


def nn3_part(R: list[dict], n_boot: int = C.B_BOOT, seed: int = C.SEED) -> dict:
    if len(R) < 30:
        return {"n": len(R), "pass": False, "fail": False, "p": 1.0, "p_analytic": 1.0, "note": "too few rows"}
    s = np.array([x["sigma"] for x in R])
    hit = np.array([x["hit80"] for x in R], float)
    q1, q2 = np.quantile(s, [1 / 3, 2 / 3])
    terc = np.where(s > q2, 2, np.where(s > q1, 1, 0))
    top = terc == 2
    c_top = float(hit[top].mean())
    rng = np.random.default_rng(seed)
    n = len(R)
    draws = np.empty(n_boot)
    for b in range(n_boot):
        w = C.block_weights(n, 24, rng)
        draws[b] = float((w * hit * top).sum() / (w * top).sum()) if (w * top).sum() > 0 else np.nan
    p = C.p_le_boot(draws, NN3_BAR)                   # H0 c >= 0.75
    x = top * (hit - c_top)
    v = C.nw_var_mean(x, 24) * n * n / top.sum() ** 2
    z = (NN3_BAR - c_top) / math.sqrt(v) if v > 0 else float("nan")
    p_an = C.norm_sf(z) if np.isfinite(z) else 1.0
    wk = np.array([x["weekend"] for x in R])
    cov = {f"tercile_{j}": float(hit[terc == j].mean()) for j in range(3)}
    arms = {"coverage_by_tercile": cov, "tercile_cuts_sigma_pct": [float(q1), float(q2)], "overall": float(hit.mean()),
            "weekend": float(hit[wk].mean()) if wk.any() else None, "weekday": float(hit[~wk].mean()) if (~wk).any() else None,
            "christoffersen": christoffersen(1 - hit.astype(int)), "n_weekend": int(wk.sum())}
    return {"n": n, "n_top": int(top.sum()), "c_top": c_top, "ci90": [float(np.nanquantile(draws, 0.05)), float(np.nanquantile(draws, 0.95))],
            "p": p, "p_analytic": p_an, "pass": bool(c_top < NN3_BAR and p < 0.05), "fail": bool(C.p_ge_boot(draws, NN3_BAR) < 0.05), "arms": arms}


# ============================================================================ MRA-NN-2
def nn2_part(R: list[dict], n_boot: int = C.B_BOOT, seed: int = C.SEED + 3) -> dict:
    by: dict = {}
    for x in R:
        if x["k"] == 0 or x["k"] in SESSION_K:
            by.setdefault(x["t"].date(), {}).setdefault(x["k"], x)
    days = sorted(d for d, v in by.items() if 0 in v and any(k in v for k in SESSION_K))
    if len(days) < 8:
        return {"days": len(days), "pass": False, "fail": False, "p": 1.0, "p_analytic": 1.0, "note": "too few days"}
    dc, dp, d90 = [], [], []
    for d in days:
        v = by[d]
        S = [v[k] for k in SESSION_K if k in v]
        dc.append(np.mean([x["hit80"] for x in S]) - float(v[0]["hit80"]))
        pins = [x["pin7"] for x in S if x["pin7"] is not None]
        dp.append(np.mean(pins) - v[0]["pin7"] if pins and v[0]["pin7"] is not None else np.nan)
        h90 = [x["hit90"] for x in S if x["hit90"] is not None]
        d90.append(np.mean(h90) - float(v[0]["hit90"]) if h90 and v[0]["hit90"] is not None else np.nan)
    dc, dp, d90 = np.array(dc, float), np.array(dp, float), np.array(d90, float)
    okp = np.isfinite(dp)
    rng = np.random.default_rng(seed)
    nd = len(days)
    bc, bp = np.empty(n_boot), np.empty(n_boot)
    for b in range(n_boot):
        w = C.block_weights(nd, 3, rng)
        bc[b] = float(w @ dc / w.sum())
        bp[b] = float((w * okp) @ np.nan_to_num(dp) / (w * okp).sum()) if (w * okp).sum() > 0 else np.nan
    mc, mp = float(dc.mean()), float(np.nanmean(dp))
    p_c = C.p_le_boot(bc, NN2_MARGIN)           # H0 D_cov >= -0.03
    p_p = C.p_ge_boot(bp, 0.0)                  # H0 D_pin <= 0
    se_c = math.sqrt(C.nw_var_mean(dc, 2))
    se_p = math.sqrt(C.nw_var_mean(dp[okp], 2))
    pa_c = C.norm_sf((NN2_MARGIN - mc) / se_c) if se_c > 0 else 1.0
    pa_p = C.norm_sf(mp / se_p) if se_p > 0 else 1.0
    return {"days": nd, "d_cov80": mc, "d_pin7": mp, "d_cov90": float(np.nanmean(d90)), "ci90_cov": [float(np.nanquantile(bc, 0.05)), float(np.nanquantile(bc, 0.95))],
            "cov80_k0": float(np.mean([by[d][0]["hit80"] for d in days])),
            "cov80_session": float(np.mean([np.mean([by[d][k]["hit80"] for k in SESSION_K if k in by[d]]) for d in days])),
            "p_cov": p_c, "p_pin": p_p, "p": max(p_c, p_p), "p_analytic": max(pa_c, pa_p),
            "pass": bool(mc < NN2_MARGIN and mp > 0 and max(p_c, p_p) < 0.05), "fail": bool(C.p_ge_boot(bc, NN2_MARGIN) < 0.05)}


# ============================================================================ MRA-NNV2
def interval_score(lo: np.ndarray, hi: np.ndarray, y: np.ndarray, alpha: float = ALPHA_IS) -> np.ndarray:
    return (hi - lo) + (2 / alpha) * np.maximum(lo - y, 0) + (2 / alpha) * np.maximum(y - hi, 0)


def nnv2_part(R1: list[dict], R2: list[dict], n_boot: int = C.B_BOOT, seed: int = C.SEED + 5) -> dict:
    m2 = {x["hour_key"]: x for x in R2}
    pairs = [(x, m2[x["hour_key"]]) for x in R1 if x["hour_key"] in m2]
    if len(pairs) < 50:
        return {"n": len(pairs), "pass": False, "fail": False, "p": 1.0, "p_analytic": 1.0, "note": "too few pairs"}
    y = np.array([a["r"] for a, _ in pairs])
    s1 = interval_score(np.array([a["lo80"] for a, _ in pairs]), np.array([a["hi80"] for a, _ in pairs]), y)
    s2 = interval_score(np.array([b["lo80"] for _, b in pairs]), np.array([b["hi80"] for _, b in pairs]), y)
    d = s2 - s1
    m = float(d.mean())
    se = math.sqrt(C.nw_var_mean(d, 24))
    t = m / se if se > 0 else float("nan")
    p = C.norm_sf(-t) if np.isfinite(t) else 1.0          # H1 mean d < 0 (v2.1 better)
    p_rev = C.norm_sf(t) if np.isfinite(t) else 1.0
    rng = np.random.default_rng(seed)
    n = len(d)
    bm = np.array([float(C.block_weights(n, 24, rng) @ d) / n for _ in range(n_boot)])
    return {"n": n, "is_v1": float(s1.mean()), "is_v21": float(s2.mean()), "mean_d": m, "rel": m / float(s1.mean()), "se_nw": se, "t": t,
            "p": p, "p_analytic": p, "p_boot": C.p_le_boot(bm, 0.0), "cov_v1": float(np.mean([a["hit80"] for a, _ in pairs])),
            "cov_v21": float(np.mean([b["hit80"] for _, b in pairs])), "max_abs_r_diff": float(np.max(np.abs(y - np.array([b["r"] for _, b in pairs])))),
            "pass": bool(m < 0 and p < 0.05), "fail": bool(p_rev < 0.05)}
