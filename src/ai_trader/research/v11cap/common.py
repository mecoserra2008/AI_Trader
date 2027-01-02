"""V11CAP common layer (IDEATION-25 2027-01-02d, programme 8; spec research/ideation/2027-01-02d_candidates.md section 6 item 14,
section 1 PS-1(d) / RB-1 rows, section 8 row 8).

The claim (OVL-V11-EQCAP): V11's frozen engine (v11u.fastv11 on the official 46, V11U's OFFICIAL inputs, base costs) with the
equity class's total risk budget capped at 0.15 (vs its 1/n share of about 0.21), the excess spread pro rata over the other
classes, the IDM on weekly correlations, and tau re-fitted to V11's realised vol; D = net Sharpe(capped) - net Sharpe(V11).

Constructions (fixed in the premise, before any outcome of the real capped stream):
  * engine: v11hrp.common.setup (fastv11.precompute on U47, the official 46 in every year) and fastv11.signals; `simulate_c` is a
    line-by-line copy of fastv11.simulate (class_eq False) that accepts a risk-budget override W (V11HRP's simulate_w), an IDM
    override (V11VT's simulate_x), a tau multiplier and a cost multiplier; with none of them it equals fastv11.simulate (premise
    check), and with V11HRP's HRP budgets it reproduces V11HRP's stored HRP stream;
  * budgets: each session t, 1/n over the engine's universe uni[t] (fastv11's wcopy); the capped set's total share s_t; if
    s_t > CAP the set's budgets are scaled by CAP / s_t and every other live market's by (1 - CAP) / (1 - s_t) (pro rata; the
    budgets still sum to 1); otherwise unchanged;
  * IDM: min(4, 1 / sqrt(W' R W)) by the engine's formula on the capped budgets, R = V11VT's held weekly correlation pairs
    (v11hrp.common.trailing_corr 'weekly' at each W-FRI week's last session, 252 sessions, pairwise complete, < 40 common weeks ->
    the engine's EWM correlation, held until the next week end; entrants' pairs -> the engine's EWM pair);
  * tau re-fit: one scalar m on tau so that the stream's P1 (2010-18) realised daily-sampled vol equals V11's P1 realised vol
    (two ratio steps and a final run); every placebo world re-fits its own m the same way;
  * the capped set: the official equity class (ES, NQ, RTY, SXF, NIY, FDAX9, FESX9, LFT9, HSI, YAP4).

Segments: IS 2010-01-01 .. 2026-06-30 (P1 2010-18, P2 2019-22, P3 2023-26H1); HO 2026-07-01 .. 2026-12-22 (the frozen panel end).
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from ai_trader.research.v11u import common as VC
from ai_trader.research.v11u import fastv11 as F

ROOT = VC.ROOT
OUT = ROOT / "data" / "research" / "v11cap"
CAP_DIR = OUT / "append"
SCR = Path(os.environ.get("V11CAP_SCRATCH") or (Path(tempfile.gettempdir()) / "v11cap_scratch"))
VERSION = "v11cap.v1"
PROGRAMME = "V11CAP"
SEED = 20270108
SQ = math.sqrt(252.0)
IS0 = pd.Timestamp("2010-01-01")
IS1 = pd.Timestamp("2026-06-30")
CUT = pd.Timestamp("2026-07-01")
PERIODS = {"P1": (pd.Timestamp("2010-01-01"), pd.Timestamp("2018-12-31")),
           "P2": (pd.Timestamp("2019-01-01"), pd.Timestamp("2022-12-31")),
           "P3": (pd.Timestamp("2023-01-01"), pd.Timestamp("2026-06-30"))}
CELLS = ("IS", "P1", "P2", "P3", "HO")
EQ_CLASS = "Equity"
CAP = 0.15                                     # the spec's equity budget cap
ARM_CAPS = (0.12, 0.18)                        # arms: HRP's 0.12 and a milder 0.18
RB1_IS_SHARPE = 0.566                          # V11U OFFICIAL 2005-01-04 .. 2026-06-30
RB1_V11_2010 = 0.379                           # V11HRP premise: V11 net Sharpe IS 2010-26H1
RB1_V11_VOL = 0.1255                           # V11VT premise: V11 realised vol IS 12.55 %
RB1_SHA16 = "1392e4c88ee00ff1"                 # V11HRP registration: the official stream's sha256[:16]
RB1_HRP = {"vol": 0.150, "max_dd": 0.385, "v11_max_dd": 0.259, "Ags": (0.35, 0.23), "Equity": (0.12, 0.21)}
RB1_V11VT = {"VR5_IS": 0.966, "VR5_equity_IS": 1.128, "leadlag_b": 0.020, "leadlag_t": 3.8}
NONNA = ("HSI", "YAP4", "FESX9", "FDAX9", "LFT9")   # V11VT's non-North-American set (NIY is a US-session market)
BOOT_BLOCK_W = 13.0
N_BOOT = 2000
HAIRCUT = 0.5                                  # DCHK22
FAMILY = "V11U"                                # registry label (ledger: TREND)
FAM_D = "DESKAUD"                              # descriptive premise id (ledger: FORECAST; no trial count)
IDS = ("D-V11CAP-P", "OVL-V11-EQCAP", "OVL-V11-EQCAP-L")
PRIOR = {"OVL-V11-EQCAP": 0.030, "OVL-V11-EQCAP-L": 0.030}
SEG_NAME = {"IS": "llm_in_sample", "HO": "clean_holdout"}
N_IS_WEEKS, N_HO_WEEKS = 861, 26               # V11VT's counts (date-unit check: the cells must give exactly these)


def log(*a) -> None:
    from datetime import UTC, datetime

    print(datetime.now(UTC).strftime("%H:%M:%S"), *a, flush=True)


def guard(p: Path) -> Path:
    s = str(Path(p).resolve()).replace("\\", "/")
    if "/data/lake" in s:
        raise PermissionError("never write to the lake")
    if "/data/research/v11cap" not in s and not s.startswith(str(SCR.resolve()).replace("\\", "/")):
        raise PermissionError(f"refusing to write {p} (outputs go to data/research/v11cap/ or the scratch dir)")
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    return Path(p)


def jsonable(o):
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return [jsonable(v) for v in o.tolist()]
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, pd.Timestamp):
        return str(o.date())
    return o


def save(name: str, obj) -> Path:
    p = guard(OUT / name)
    p.write_text(json.dumps(jsonable(obj), indent=1, default=str), encoding="utf-8", newline="\n")
    return p


def load(name: str):
    return json.loads((OUT / name).read_text(encoding="utf-8"))


def q(a, p) -> float:
    a = np.asarray(a, float)
    a = a[np.isfinite(a)]
    return float(np.quantile(a, p)) if len(a) else float("nan")


def sha16(s: pd.Series) -> str:
    return hashlib.sha256(np.ascontiguousarray(s.to_numpy(float)).tobytes()).hexdigest()[:16]


# ============================================================================ engine
def base():
    """(pre, M, SIG): V11HRP's setup (V11U's OFFICIAL engine inputs) and V11's signals."""
    from ai_trader.research.v11hrp import common as H

    pre, M = H.setup()
    return pre, M, F.signals(pre, M)


def universe(pre: F.Pre, M: np.ndarray, SIG: np.ndarray) -> np.ndarray:
    sizeable = np.isfinite(SIG) & np.isfinite(pre.sigma) & (pre.sigma > 0) & np.isfinite(pre.fx)
    began = np.cumsum(sizeable, axis=0) >= 1
    return pre.tradable & began & pre.alive & (M > 0) & pre.ok


def cap_weights(uni: np.ndarray, members: np.ndarray, cap: float) -> np.ndarray:
    """(T, K) budgets: 1/n over uni; where the members' total share s > cap, members x cap / s and the other live markets x
    (1 - cap) / (1 - s) (pro rata); rows with no non-member live market, or s <= cap, keep 1/n."""
    uni = np.asarray(uni, bool)
    mem = np.asarray(members, bool)
    n = uni.sum(axis=1)
    W = np.where(uni, 1.0 / np.maximum(n, 1)[:, None], 0.0)
    s = (W * mem[None, :]).sum(axis=1)
    bind = (s > cap) & (s < 1.0 - 1e-12)
    a = np.where(bind, cap / np.where(s > 0, s, 1.0), 1.0)
    b = np.where(bind, (1.0 - cap) / np.where(s < 1.0, 1.0 - s, 1.0), 1.0)
    return W * np.where(mem[None, :], a[:, None], b[:, None])


def idm_of(pre: F.Pre, M: np.ndarray, uni: np.ndarray, W: np.ndarray, corr_pairs: np.ndarray | None = None) -> np.ndarray:
    """The engine's IDM formula on budgets W (T, K) with the engine's EWM pairs or a (T, P) override."""
    E = F.E
    T = W.shape[0]
    cf = np.where(uni, M, 0).astype(np.float64)
    n_act = cf.sum(axis=1)
    Wt = np.where(uni, W, 0.0) * cf
    cp = pre.corr if corr_pairs is None else corr_pairs
    wcw = (Wt * Wt).sum(axis=1) + 2.0 * (Wt[:, pre.iu] * Wt[:, pre.ju] * cp).sum(axis=1)
    wcw = np.where(n_act > 0, wcw, np.nan)
    idm = np.ones(T)
    g = np.isfinite(wcw) & (wcw > E.IDM_VAR_FLOOR)
    idm[g] = np.minimum(E.IDM_CAP, 1.0 / np.sqrt(wcw[g]))
    return idm


def weekly_pairs(pre: F.Pre, uni: np.ndarray) -> np.ndarray:
    """V11VT's held weekly correlation pairs (T, P), cached in the scratch dir (keyed by the panel's dates and names)."""
    from ai_trader.research.v11vt import common as VT

    key = hashlib.sha256((str(pre.dates[0]) + str(pre.dates[-1]) + str(len(pre.dates)) + ",".join(pre.names)
                          + str(int(uni.sum()))).encode()).hexdigest()[:12]
    p = SCR / f"weekly_pairs_{key}.npy"
    if p.is_file():
        return np.load(p)
    rows = VT.week_end_rows(pre.dates)
    mats = VT.weekly_mats(pre, uni, rows)
    wp = VT.pairs_of(mats, pre.iu, pre.ju)
    del mats
    hp = VT.held_pairs(len(pre.dates), rows, wp, pre.corr)
    guard(p)
    np.save(p, hp)
    return hp


def simulate_c(pre: F.Pre, M: np.ndarray, SIG: np.ndarray, W: np.ndarray | None = None, idm: np.ndarray | None = None,
               tau_mult: float = 1.0, cost_mult: float = 1.0) -> pd.Series:
    """fastv11.simulate (class_eq False, keep_inst False) line for line; W (T, K) overrides the per-market budget wcopy (used
    where the engine's universe holds), idm (T,) overrides the IDM (else the engine's formula on the budgets with the engine's
    EWM correlations), tau_mult scales tau, cost_mult scales the per-side costs. With all defaults it equals fastv11.simulate."""
    E = F.E
    cfg = pre.cfg
    T, K = SIG.shape
    U = M > 0
    sizeable = np.isfinite(SIG) & np.isfinite(pre.sigma) & (pre.sigma > 0) & np.isfinite(pre.fx)
    began = np.cumsum(sizeable, axis=0) >= 1
    uni = pre.tradable & began & pre.alive & U & pre.ok
    act = uni & sizeable
    cf = np.where(uni, M, 0).astype(np.float64)
    n_act = cf.sum(axis=1)
    if W is None:
        wcopy = np.where(uni, (1.0 / np.maximum(n_act, 1))[:, None], 0.0)
    else:
        wcopy = np.where(uni, W, 0.0)
    if idm is None:
        Wt = wcopy * cf
        wcw = (Wt * Wt).sum(axis=1) + 2.0 * (Wt[:, pre.iu] * Wt[:, pre.ju] * pre.corr).sum(axis=1)
        wcw = np.where(n_act > 0, wcw, np.nan)
        idm = np.ones(T)
        g = np.isfinite(wcw) & (wcw > E.IDM_VAR_FLOOR)
        idm[g] = np.minimum(E.IDM_CAP, 1.0 / np.sqrt(wcw[g]))
    else:
        idm = np.asarray(idm, float)
    gvol = np.where(np.isfinite(pre.gvol), pre.gvol, 1.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        k = (np.where(act, SIG, 0.0) / E.SIGNAL_PHI) * (cfg.tau * tau_mult * wcopy * idm[:, None]) / np.where(pre.sigma > 0, pre.sigma, np.nan)
        k = k * gvol
    k = np.where(np.isfinite(k) & act, k, 0.0)
    C_, O_ = E._ffill(pre.contc), E._ffill(pre.conto)
    hb = pre.has_bar
    gapP = np.zeros_like(C_)
    gapP[1:] = O_[1:] - C_[:-1]
    dayP = C_ - O_
    gapP = np.where(hb, np.nan_to_num(gapP), 0.0)
    dayP = np.where(hb, np.nan_to_num(dayP), 0.0)
    fx = E._ffill(pre.fx)
    ps = pre.mult
    rf = pre.rf_next
    Cm = M.astype(np.float64)
    cost_side = pre.cost_side * cost_mult
    nav = np.full(T, np.nan)
    pnl = np.zeros(T)
    cost = np.zeros(T)
    Npos = np.zeros((T, K))
    cumc = np.zeros((T + 1, K))
    gapN = np.zeros((T, K))
    own_last = np.zeros(K)
    own_prev = np.zeros(K)
    cost_pending = np.zeros(K)
    qprev = np.zeros(K)
    Nprev = np.zeros(K)
    E_ = cfg.nav0
    for t in range(T):
        nav[t] = E_
        if cfg.use_gdd and t >= 2:
            lo = max(0, t - 1 - E.GDD_LOOKBACK)
            span = (cumc[t - 1] - cumc[lo]) if (t - 1 - lo) == E.GDD_LOOKBACK else np.zeros(K)
            den = E_ * wcopy[t] * idm[t]
            dd = np.divide(span, den, out=np.zeros(K), where=np.isfinite(den) & (den > 0))
            gdd = 1.0 - (1.0 - E.GDD_FLOOR) / (1.0 + np.exp(-E.GDD_STEEPNESS * (E.GDD_THRESHOLD - dd)))
        else:
            gdd = np.ones(K)
        if E_ > 0:
            want = np.trunc(E_ * k[t] * gdd)
            want = np.where(np.abs(want - qprev) > E.BUFFER * np.abs(qprev), want, qprev)
            qq = np.where(act[t], want, np.where(U[t], qprev, 0.0))
            N = Cm[t] * qq
            traded = np.where(pre.rolled[t] & hb[t], np.abs(Nprev) + np.abs(N), np.abs(N - Nprev))
            c_t = traded * cost_side[t]
            c_t = np.where(np.isfinite(c_t), c_t, 0.0)
            Npos[t] = N
            qprev = qq
            Nprev = N
        else:
            c_t = np.zeros(K)
        b = hb[t]
        own_prev = np.where(b, own_last, own_prev)
        own_last = np.where(b, Npos[t], own_last)
        if t + 1 < T:
            gapN[t + 1] = own_prev
        cost_pending = cost_pending + c_t
        if t + 1 < T:
            fill = np.where(hb[t + 1], cost_pending, 0.0)
            cost[t + 1] = float(fill.sum())
            cost_pending = cost_pending - fill
            gi = (gapN[t + 1] * gapP[t + 1] + Npos[t] * dayP[t + 1]) * ps * fx[t + 1]
            gi = np.where(np.isfinite(gi), gi, 0.0)
            cumc[t + 1] = cumc[t] + gi / np.maximum(Cm[t], 1.0)
            pnl[t + 1] = float(gi.sum())
            E_ = E_ + pnl[t + 1] - cost[t + 1] + E_ * rf[t]
    base_ = np.where(np.isfinite(nav[:-1]) & (nav[:-1] > 0), nav[:-1], np.nan)
    net = np.zeros(T)
    net[1:] = (pnl[1:] - cost[1:]) / base_
    npos = (Npos != 0).sum(axis=1)
    held = np.flatnonzero(npos > 0)
    t0 = int(held[0]) + 1 if len(held) else T
    s = pd.Series(net, index=pre.dates).iloc[t0:]
    s.attrs["cost_frac"] = float(np.nansum(cost[t0:] / np.where(np.isfinite(nav) & (nav > 0), nav, np.nan)[t0:]))
    return s


def cell_mask(idx: pd.DatetimeIndex, cell: str, end: pd.Timestamp | None = None) -> np.ndarray:
    if cell == "IS":
        a, b = IS0, IS1
    elif cell == "HO":
        a, b = CUT, (end or pd.Timestamp("2100-01-01"))
    else:
        a, b = PERIODS[cell]
    return np.asarray((idx >= a) & (idx <= b))


def ann_vol(x: pd.Series) -> float:
    x = x.dropna()
    return float(x.std(ddof=1) * SQ)


def p1_vol(s: pd.Series) -> float:
    return ann_vol(s[cell_mask(s.index, "P1")])


def refit(pre, M, SIG, W, idm, target: float, steps: int = 2, cost_mult: float = 1.0) -> tuple[pd.Series, float]:
    """tau multiplier m with P1 realised daily-sampled vol = target: `steps` ratio updates, then the final run."""
    m = 1.0
    for _ in range(steps):
        v = p1_vol(simulate_c(pre, M, SIG, W=W, idm=idm, tau_mult=m, cost_mult=cost_mult))
        m *= target / v
    return simulate_c(pre, M, SIG, W=W, idm=idm, tau_mult=m, cost_mult=cost_mult), m


def capped_stream(pre, M, SIG, uni, members, cap, wpairs, target, refit_tau: bool = True, cost_mult: float = 1.0,
                  weekly_idm: bool = True):
    """(stream, m, W, idm): the capped book (budgets, IDM on weekly pairs or the engine's daily pairs, tau re-fit)."""
    W = cap_weights(uni, members, cap)
    idm = idm_of(pre, M, uni, W, wpairs if weekly_idm else None)
    if refit_tau:
        s, m = refit(pre, M, SIG, W, idm, target, cost_mult=cost_mult)
    else:
        s, m = simulate_c(pre, M, SIG, W=W, idm=idm, cost_mult=cost_mult), 1.0
    return s, m, W, idm


# ============================================================================ placebo sets
def eq_members(pre: F.Pre) -> np.ndarray:
    """The official equity class (YM is in U47 but never in the official mask; premise fix)."""
    off = set(VC.official_names(pre.names))
    return (np.asarray(pre.cls) == EQ_CLASS) & np.array([n in off for n in pre.names])


def placebo_pool(pre: F.Pre, uni: np.ndarray, min_live: float = 0.80) -> np.ndarray:
    """Non-equity official markets live in >= min_live of IS sessions (placebo sets are drawn from these)."""
    m = cell_mask(pre.dates, "IS")
    live = uni[m].mean(axis=0)
    return np.flatnonzero((np.asarray(pre.cls) != EQ_CLASS) & (live >= min_live))


def pre_is_corr(pre: F.Pre, cols: np.ndarray) -> np.ndarray:
    """Pairwise-complete correlation of the engine's daily returns over 2005-01 .. 2009-12 (before IS) among cols."""
    m = (pre.dates >= pd.Timestamp("2005-01-01")) & (pre.dates <= pd.Timestamp("2009-12-31"))
    R = pd.DataFrame(pre.ret[m][:, cols]).corr(min_periods=250).to_numpy()
    return np.where(np.isfinite(R), R, 0.0)


def draw_rcap(pool: np.ndarray, size: int, K: int, rng) -> np.ndarray:
    """RCAP: a random set of `size` markets from the pool."""
    mem = np.zeros(K, bool)
    mem[rng.choice(pool, size=size, replace=False)] = True
    return mem


def draw_rclus(pool: np.ndarray, Rp: np.ndarray, size: int, K: int, rng, near: int = 15) -> np.ndarray:
    """RCLUS: a random correlated cluster: a random seed market of the pool plus size - 1 markets drawn at random from its
    `near` most correlated pool markets (pre-IS daily correlations)."""
    i = int(rng.integers(len(pool)))
    order = [j for j in np.argsort(-Rp[i]) if j != i][:near]
    pick = rng.choice(order, size=size - 1, replace=False)
    mem = np.zeros(K, bool)
    mem[pool[[i, *pick]]] = True
    return mem


# ============================================================================ bookkeeping (captured appends)
def diary(kind: str, title: str, body: str, hyps=()) -> dict:
    from ai_trader.research.bystream import common as BS

    return BS.diary(kind, title, body, hyps=hyps, tags=(PROGRAMME,), cap_dir=CAP_DIR)


def record(hid: str, segment: str, verdict: str, metrics: dict, note: str, data: str = "") -> dict:
    from ai_trader.research.bystream import common as BS

    return BS.record(hid, segment, verdict, metrics, note, data=data, programme=PROGRAMME, version=VERSION, cap_dir=CAP_DIR)


def ledger_root() -> Path:
    from ai_trader.research.bystream import common as BS

    root = SCR / "ledger_root"
    for rel in ("research/hypotheses.yaml", "research/hypotheses_results.jsonl", "research/ledger/trials.yaml",
                "research/ledger/forward_reads.yaml"):
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(BS.origin_text(rel), encoding="utf-8", newline="\n")
    return root


def n_trials(family: str, as_of: str = "2027-01-02") -> int:
    from ai_trader.research import ledger as L

    return L.n_trials(family, as_of=as_of, root=ledger_root())


def ledger_family(label: str) -> str:
    from ai_trader.research import ledger as L

    return L.family_of(label, root=ledger_root())
