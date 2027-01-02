"""CHMOM shared pieces (IDEATION-24 2027-01-02c, commit 53d0c0d, programme 2 CHMOM; charter v4): the open-state panel with every
bar-replayable challenge point (challenge3d.v1's thresholds and verdict rule, checked against the frozen score_points / verdict_of),
the two flags F_M (momentum-only verdict) and F_v1 (the card over every replayable point), R72 with its stop / fixed-horizon / hedged
companions, the paired contrast and its CR1 t, the random-walk stop-geometry worlds, the placebo-shift worlds, lines, guarded writes,
the RB-1 gate and the captured appends.

Ids: D-CHMOM-P, D-CHCARD-CENSUS (descriptive), OSA-CHMOM-NI (own structural, prior 0.200: D_M - D_v1 < +0.05 R72, upper calibrated
bound, E2 and E3), MEC-CHMOM-R72 (mechanical, prior 0.233: D_M < 0 below the line, E2 and E3), OVL-CHMOM-ACT (overlay, prior 0.03:
scale out half at the first M_*-only 'reversal warning') and, where the premise's holdout power is below 0.5, MEC-CHMOM-R72-L.

Points (challenge.score_points as coded; a missing input scores 0):
  M_level   a = round(side x s, 3), s = spec A's zoo_ew at the 4h close (the stream's own signal): 2 if a < 0.15, 1 if a < 0.30.
  M_slope   slope = round(a_t - a_{t-6 closes}, 3): 2 if <= -0.30, 1 if <= -0.15.
  M_stop    stop_sig = |ln(stop / close_t)| / sigma_4h (the stream's sigma at t): 1 if < 1.5.
  P_funding FCROWD's replica (fcrowd.common.pct_at / crowded, Binance prints known by t): 1 if our side is crowded.
  P_oi      OIEXH's replica (oiexh.common.card_series / fav_of / klass, bn1h OI known by t): 1 if exhausting / covering / building.
  L_driver  DRVEXT's replica (drvext.common point + fading: BTC within 0.5 sigma_24h of its 72 h extreme in our favour, or BTC's spec A
            for us < 0.30 and fading): 1; not scored on BTC's own trades (its driver is QQQ, not on disk).
  L_zone is not rebuilt (D-LZONE-P has not built it); flow and news points are forward only. Both are left out of both flags.
verdict_of: S = sum of points; 'reversal warning' iff S >= 5 or (M_level = 2 and S >= 3); 'at risk' iff S >= 2; else 'continuation
intact'. F_X = verdict over X's keys != 'continuation intact'.
"""

from __future__ import annotations

import json
import math
import os
import tempfile
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from ai_trader.research.drvext import common as D
from ai_trader.research.edge19 import common as E19
from ai_trader.research.edge20 import common as E20
from ai_trader.research.fcrowd import common as FC
from ai_trader.research.oiexh import common as O

jsonable = E19.jsonable
sha_file = E19.sha_file
holm = E19.holm
sidak = E19.sidak
origin_text = E19.origin_text
block_ids = E20.block_ids
ms = E20.ms
iso = E20.iso
verdicts = E20.verdicts
contrast_blocks = O.contrast_blocks
contrast_t = O.contrast_t
centred = O.centred
era_of = O.era_of
era_blocks = D.era_blocks
shift_series = O.shift_series

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "data" / "research" / "chmom"
CAP = OUT / "append"
VERSION = "chmom.v1"
PROGRAMME = "CHMOM"
SEED = 20270205
DAY, H1, H4 = E20.DAY, E20.H1, E20.H4
ERAS, SEGS, CUT, BN_END = E20.ERAS, E20.SEGS, E20.CUT, E20.BN_END
IS = ("E2", "E3")
OVL_IS = ("E1", "E2", "E3")
BTC = "BTCUSDT"
H_R72 = 72
NI_MARGIN = 0.05
M_KEYS = ("M_level", "M_slope", "M_stop")
V1_KEYS = ("M_level", "M_slope", "M_stop", "P_funding", "P_oi", "L_driver")
INTACT, RISK, WARN = 0, 1, 2
OFF, ON = 1, 2                                  # flag codes (as OIEXH / DRVEXT's contrast)
N_PLACEBO = 40                                  # shifts resampled as whole blocks (family A)
N_RAW = 200                                     # raw placebo worlds (family C; the first N_PLACEBO are A's shifts)
N_BOOT_PLACEBO = 250
PLACEBO_MIN_D = 90
REPAIR_B = (30, 90)
N_REPAIR_GRID = 400
N_RW = 120                                      # random-walk stop-geometry worlds (family D)
RW_MIN_D = 90                                   # RW segments start >= 90 days from the trade's own time
EFFECTS_MEC = (0.10, 0.20, 0.30)
EFFECT_MEC = 0.20
EFFECTS_OVL = (0.05, 0.10, 0.25)
EFFECT_OVL = 0.05
SCALE_OUT = 0.5                                 # the card's action for M_level 2 / 'reversal warning': scale out (half)
TIGHT_SIG = 1.5                                 # arm: stop to 1.5 sigma_4h

FAMILY = {"D-CHMOM-P": "DESKAUD", "D-CHCARD-CENSUS": "DESKAUD", "OSA-CHMOM-NI": "DESKAUD", "MEC-CHMOM-R72": "DESKAUD",
          "MEC-CHMOM-R72-L": "DESKAUD", "OVL-CHMOM-ACT": "TRISK"}
LEDGER = {"DESKAUD": "FORECAST", "TRISK": "TREND_OVERLAY"}
PRIOR = {"OSA-CHMOM-NI": 0.200, "MEC-CHMOM-R72": 0.233, "MEC-CHMOM-R72-L": 0.233, "OVL-CHMOM-ACT": 0.03}


# ============================================================================ points and verdicts (vectorised replicas)
def r3(x: np.ndarray) -> np.ndarray:
    """Python round(x, 3) element-wise (as challenge._r); NaN stays NaN."""
    x = np.asarray(x, float)
    out = np.full(x.shape, np.nan)
    for k in np.flatnonzero(np.isfinite(x)):
        out.flat[k] = round(float(x.flat[k]), 3)
    return out


def m_points(a: np.ndarray, slope: np.ndarray, stop_sig: np.ndarray) -> dict:
    """M_level / M_slope / M_stop points (-1 = not scored) from the card's inputs (a and slope already rounded to 3)."""
    from ai_trader.desk import challenge as CH

    a, sl, st = (np.asarray(x, float) for x in (a, slope, stop_sig))
    with np.errstate(invalid="ignore"):
        ml = np.where(np.isfinite(a), np.where(a < CH.A_EXIT, 2, np.where(a < CH.A_WEAK, 1, 0)), -1)
        ms_ = np.where(np.isfinite(sl), np.where(sl <= CH.SLOPE_2, 2, np.where(sl <= CH.SLOPE_1, 1, 0)), -1)
        mt = np.where(np.isfinite(st), np.where(st < CH.STOP_NEAR_SIG, 1, 0), -1)
    return {"M_level": ml.astype(np.int8), "M_slope": ms_.astype(np.int8), "M_stop": mt.astype(np.int8)}


def verdict_codes(pts: dict, keys) -> np.ndarray:
    """challenge.verdict_of over `keys` (absent = -1 scores 0): INTACT / RISK / WARN codes."""
    from ai_trader.desk import challenge as CH

    n = len(next(iter(pts.values())))
    S = np.zeros(n, np.int64)
    for k in keys:
        S += np.maximum(np.asarray(pts[k], np.int64), 0)
    ml = np.maximum(np.asarray(pts["M_level"], np.int64), 0)
    warn = (S >= CH.WARN_S) | ((ml == 2) & (S >= CH.WARN_S_EXIT))
    return np.where(warn, WARN, np.where(S >= CH.RISK_S, RISK, INTACT)).astype(np.int8)


def flag(v: np.ndarray) -> np.ndarray:
    return np.where(np.asarray(v) != INTACT, ON, OFF).astype(np.int8)


def frozen_check(pts: dict, rng, n: int = 3000) -> dict:
    """The vectorised points / verdicts equal challenge.score_points / verdict_of on n random states (M from the inputs)."""
    from ai_trader.desk import challenge as CH

    N = len(pts["a"])
    ix = rng.choice(N, size=min(n, N), replace=False)
    eq_m = eq_vm = eq_v1 = 0
    labels = {INTACT: "continuation intact", RISK: "at risk", WARN: "reversal warning"}
    for i in ix:
        f = {"a": float(pts["a"][i]) if np.isfinite(pts["a"][i]) else None, "slope": float(pts["slope"][i]) if np.isfinite(pts["slope"][i]) else None,
             "stop_sig": float(pts["stop_sig"][i]) if np.isfinite(pts["stop_sig"][i]) else None, "side": int(pts["side"][i])}
        p = CH.score_points(f)
        mine = {k: int(pts[k][i]) for k in M_KEYS}
        eq_m += int(all((k in p and p[k]["pts"] == mine[k]) or (k not in p and mine[k] == -1) for k in M_KEYS))
        full = {k: {"pts": int(pts[k][i])} for k in V1_KEYS if pts[k][i] >= 0}
        eq_vm += int(CH.verdict_of(full, M_KEYS)[1] == labels[int(pts["v_M"][i])])
        eq_v1 += int(CH.verdict_of(full, V1_KEYS)[1] == labels[int(pts["v_v1"][i])])
    return {"n": int(len(ix)), "m_points_equal": eq_m, "verdict_M_equal": eq_vm, "verdict_v1_equal": eq_v1}


# ============================================================================ R72 and its companions
def outcomes(tr: dict, d: dict, idx: np.ndarray) -> dict:
    """At 4h closes idx: R72 exactly as oiexh.common.r72, the stop indicator within 72 h, the fixed-horizon R72 (side x ln(close of the
    last 1h bar ending by t + 72 h / P_t) / |ln(stop / entry)|, the stop ignored) and the real log stop distance ds = ln(stop / P_t)."""
    p = d["path"]
    ts = np.asarray(p["ts"], np.int64)
    end = ts + H1
    lo_, hi_, op, cl = (np.asarray(p[k], float) for k in ("l", "h", "o", "c"))
    side, e, st = int(tr["side"]), float(tr["entry"]), float(tr["stop"])
    den = abs(math.log(st / e))
    cm = np.asarray(d["close_ms"], np.int64)
    px = np.asarray(d["close"], float)
    n = len(idx)
    R, S, F = np.full(n, np.nan), np.zeros(n, bool), np.full(n, np.nan)
    last_end = int(end[-1]) if len(end) else -1
    for k, i in enumerate(np.asarray(idx, np.int64)):
        t = int(cm[i])
        t2 = t + H_R72 * H1
        if last_end < t2:
            continue
        i0 = int(np.searchsorted(ts, t, side="left"))
        i1 = int(np.searchsorted(end, t2, side="right"))
        if i1 <= i0:
            continue
        hit = np.flatnonzero(lo_[i0:i1] <= st) if side > 0 else np.flatnonzero(hi_[i0:i1] >= st)
        F[k] = side * (math.log(float(cl[i1 - 1])) - math.log(float(px[i]))) / den
        if len(hit):
            j = i0 + int(hit[0])
            gap = (side > 0 and op[j] < st) or (side < 0 and op[j] > st)
            x = float(op[j]) if gap else st
            S[k] = True
        else:
            x = float(cl[i1 - 1])
        R[k] = side * (math.log(x) - math.log(float(px[i]))) / den
    ds = np.log(st / px[np.asarray(idx, np.int64)]) if n else np.zeros(0)
    return {"R72": R, "stop72": S, "R72_fh": F, "ds": ds, "den": den}


# ============================================================================ random-walk stop-geometry worlds
def rw_world(P: dict, trades: list[dict], st: dict, rng) -> dict:
    """One random-walk world: for every trade, a contiguous block of the same symbol's real 1h bars starting >= 90 days away from the
    trade (circular over the symbol's 1h path), de-meaned (no drift), its sign flipped with probability 1/2 (highs and lows swapped)
    and scaled to the trade's own 1h volatility over its state span; each state keeps its real side, real stop distance ln(stop / P_t)
    and R72 unit. Returns R72, stop72 and R72_fh arrays aligned with the panel (NaN where the real R72 is NaN)."""
    n = len(P["t"])
    R, S, F = np.full(n, np.nan), np.zeros(n, bool), np.full(n, np.nan)
    order = P["_trade_rows"]
    for tn, rows in order.items():
        tr = trades[tn]
        d = st["data"][tr["symbol"]]
        p = d["path"]
        pts = np.asarray(p["ts"], np.int64)
        c = np.asarray(p["c"], float)
        N = len(pts)
        t = P["t"][rows]
        q = ((t - t[0]) // H1).astype(np.int64)
        L = int(q[-1]) + H_R72
        if N < L + 400:
            continue
        j0 = int(np.searchsorted(pts, int(t[0]), side="left"))
        k0 = max(j0 - 200, 1)
        real = np.diff(np.log(c[k0:min(N, j0 + L)]))
        sig_real = float(np.std(real[np.isfinite(real)], ddof=1)) if len(real) > 20 else np.nan
        for _ in range(50):
            u = int(rng.integers(1, N - L - 1))
            if abs(int(pts[u]) - int(t[0])) >= RW_MIN_D * DAY:
                break
        else:
            continue
        cp = c[u - 1:u + L]
        lo_ = np.asarray(p["l"], float)[u:u + L]
        hi_ = np.asarray(p["h"], float)[u:u + L]
        op = np.asarray(p["o"], float)[u:u + L]
        r = np.diff(np.log(cp))
        base = np.log(cp[:-1])
        hh, ll, oo = np.log(hi_) - base, np.log(lo_) - base, np.log(op) - base
        ok = np.isfinite(r) & np.isfinite(hh) & np.isfinite(ll) & np.isfinite(oo)
        if ok.mean() < 0.99:
            continue
        r, hh, ll, oo = (np.where(ok, x, 0.0) for x in (r, hh, ll, oo))
        mu = float(r.mean())
        sg = float(np.std(r, ddof=1))
        if not (sg > 0 and np.isfinite(sig_real)):
            continue
        sc = sig_real / sg
        r, hh, ll, oo = (r - mu) * sc, (hh - mu) * sc, (ll - mu) * sc, (oo - mu) * sc
        if rng.random() < 0.5:
            r, hh, ll, oo = -r, -ll, -hh, -oo
        X = np.r_[0.0, np.cumsum(r)]                  # X[k] = log level at the end of bar k - 1 (X[0] = start)
        Hk, Lk, Ok = X[:-1] + hh, X[:-1] + ll, X[:-1] + oo
        side = int(tr["side"])
        W = q[:, None] + np.arange(H_R72)[None, :]     # bar indices of each state's 72 h window
        base_s = X[q]
        lvl = base_s + P["ds"][rows]
        if side > 0:
            hit = Lk[W] <= lvl[:, None]
        else:
            hit = Hk[W] >= lvl[:, None]
        any_hit = hit.any(1)
        first = np.where(any_hit, hit.argmax(1), H_R72 - 1)
        jb = q + first
        gap = (Ok[jb] < lvl) if side > 0 else (Ok[jb] > lvl)
        x_hit = np.where(gap, Ok[jb], lvl)
        x_end = X[q + H_R72]
        x = np.where(any_hit, x_hit, x_end)
        den = P["den"][rows]
        fin = np.isfinite(P["R72"][rows])
        R[rows] = np.where(fin, side * (x - base_s) / den, np.nan)
        F[rows] = np.where(fin, side * (x_end - base_s) / den, np.nan)
        S[rows] = any_hit & fin
    return {"R72": R, "stop72": S, "R72_fh": F}


# ============================================================================ contrasts (single and paired)
def cb(blk: np.ndarray, lab: np.ndarray, y: np.ndarray, G: int) -> np.ndarray:
    return contrast_blocks(blk, lab, y, G, ON, OFF)


def contrast_z(c: np.ndarray):
    """(D, z) of one or many (…, 4, G) block-sum arrays: z_g the linearised influence (oiexh.common.contrast_t's)."""
    c = np.asarray(c, float)
    nA, sA, nB, sB = c[..., 0, :], c[..., 1, :], c[..., 2, :], c[..., 3, :]
    NA_, NB_ = nA.sum(-1), nB.sum(-1)
    with np.errstate(divide="ignore", invalid="ignore"):
        mA, mB = sA.sum(-1) / NA_, sB.sum(-1) / NB_
        z = (sA - mA[..., None] * nA) / NA_[..., None] - (sB - mB[..., None] * nB) / NB_[..., None]
    return mA - mB, z


def paired(cM: np.ndarray, cV: np.ndarray):
    """Delta = D_M - D_v1 on the same states and its CR1 se from the paired influence z_M - z_v1: (Delta, se, t, D_M, D_v1)."""
    DM, zM = contrast_z(cM)
    DV, zV = contrast_z(cV)
    z = zM - zV
    G = z.shape[-1]
    se = np.sqrt(G / max(G - 1, 1) * (z * z).sum(-1))
    dl = DM - DV
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(se > 0, dl / se, np.nan)
    return dl, se, t, DM, DV


def resample_pair(ccM: np.ndarray, ccV: np.ndarray, n_world: int, rng, dM: float = 0.0, dV: float = 0.0):
    """Block-resampled worlds of both flags' centred block sums (the same blocks drawn for both); dM / dV added to each flag's 'on'
    states (power / planted worlds). Returns paired() of the worlds."""
    G = ccM.shape[1]
    idx = rng.integers(0, G, size=(n_world, G))
    wM = np.stack([ccM[k][idx] for k in range(4)], axis=1)
    wV = np.stack([ccV[k][idx] for k in range(4)], axis=1)
    wM[:, 1, :] += dM * wM[:, 0, :]
    wV[:, 1, :] += dV * wV[:, 0, :]
    return paired(wM, wV)


def lines(fams: dict[str, np.ndarray], rw_key: str | None) -> dict:
    """lo = min(smallest q05, m_RW + smallest (q05 - median)); hi = max(largest q95, m_RW + largest (q95 - median)); m_RW = the median of
    the random-walk stop-geometry family (the mechanical centre under no information). Also the pivot spreads (for the NI bound)."""
    fin = {k: np.asarray(v, float)[np.isfinite(np.asarray(v, float))] for k, v in fams.items()}
    fin = {k: v for k, v in fin.items() if len(v)}
    q05 = {k: float(np.percentile(v, 5)) for k, v in fin.items()}
    q95 = {k: float(np.percentile(v, 95)) for k, v in fin.items()}
    med = {k: float(np.median(v)) for k, v in fin.items()}
    m = med.get(rw_key, 0.0) if rw_key else 0.0
    lo_piv = min(q05[k] - med[k] for k in fin)
    hi_piv = max(q95[k] - med[k] for k in fin)
    return {"lo": min(min(q05.values()), m + lo_piv), "hi": max(max(q95.values()), m + hi_piv), "centre_rw": m, "lo_pivot": lo_piv, "hi_pivot": hi_piv,
            "q05_q50_q95": {k: [q05[k], med[k], q95[k]] for k in fin}, "n": {k: int(len(v)) for k, v in fin.items()}}


def pvals(t: float, fams: dict) -> tuple[float, float]:
    vals = [np.asarray(v, float)[np.isfinite(np.asarray(v, float))] for v in fams.values()]
    vals = [v for v in vals if len(v)]
    ps = max(float((1 + np.sum(x <= t)) / (len(x) + 1)) for x in vals)
    pc = max(float((1 + np.sum(x >= t)) / (len(x) + 1)) for x in vals)
    return ps, pc


def repair_pair(t: np.ndarray, labM: np.ndarray, labV: np.ndarray, y: np.ndarray, blk: np.ndarray, G: int, B_days: float, dM: float = 0.0):
    """Circular re-pairing of y against both real flags (TSTOPX): per admissible shift, (t_M, Delta_t) with Delta = D_M - D_v1."""
    o = np.argsort(t, kind="stable")
    tt, lm, lv, yy, bb = t[o], labM[o], labV[o], y[o], blk[o]
    n = len(tt)
    if n < 10:
        return np.zeros(0), np.zeros(0)
    tm, td = [], []
    for m in np.unique(np.linspace(1, n - 1, min(N_REPAIR_GRID, n - 1)).astype(int)):
        if (np.abs(np.roll(tt, -m) - tt) >= B_days * DAY).mean() < 0.95:
            continue
        yk = np.roll(yy, -m) + dM * (lm == ON)
        cM, cV = cb(bb, lm, yk, G), cb(bb, lv, yk, G)
        tm.append(float(contrast_t(*cM)[1][0]))
        td.append(float(paired(cM, cV)[2]))
    return np.asarray(tm), np.asarray(td)


# ============================================================================ IO, gate
def guard(p: Path) -> Path:
    s = str(Path(p).resolve()).replace("\\", "/")
    if "/data/research/chmom" not in s:
        raise PermissionError(f"refusing to write {p} (outputs go to data/research/chmom/)")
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
        raise SystemExit("CHMOM: premise.json missing (run D-CHMOM-P first; RB-1)")
    pr = json.loads(p.read_text(encoding="utf-8"))
    if not pr.get("all_pass"):
        raise SystemExit(f"CHMOM: premise checks did not pass (RB-1): {[k for k, v in pr.get('checks', {}).items() if not v]}")
    for rel, h in (pr.get("sha256") or {}).items():
        if sha_file(ROOT / rel) != h:
            raise SystemExit(f"CHMOM: input {rel} changed since the premise (RB-1)")
    return pr


def origin_registry(rev: str = "origin/main") -> dict:
    import yaml

    return yaml.safe_load(origin_text("research/hypotheses.yaml", rev)).get("hypotheses", {})


def _append(name: str, b: bytes) -> None:
    with guard(CAP / name).open("ab") as g:
        g.write(b.replace(b"\r\n", b"\n"))


def diary(kind: str, title: str, body: str, hyps=(), tags=("CHMOM",)) -> dict:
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
    root = Path(os.environ.get("CHMOM_LEDGER_ROOT") or (Path(tempfile.gettempdir()) / "chmom_ledger_root"))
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
