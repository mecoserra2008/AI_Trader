"""VIXST common layer (IDEATION-27 2027-01-02f, programme 5; spec research/ideation/2027-01-02f_candidates.md section 6 items 6
and 11, section 7 row 7).

Questions (on V11's frozen engine, v11u.fastv11 on the official 46 markets via v11hrp.common.setup, V11U's OFFICIAL run):
  * AUD-V11-VIXCAL: Delta = mean z (top ex-ante VIX tercile weeks) - mean z (bottom tercile weeks), z_w = log(RV_{w+1} / target_w);
  * OVL-V11-VIXSCALE: V11 with positions scaled by exp(-Delta_t / 2) in top-tercile weeks and exp(+Delta_t / 2) in bottom-tercile
    weeks (Delta_t the expanding, purged estimate of the audit's statistic); run only if the audit does not contradict.

Constructions fixed in the premise (before any outcome):
  * weeks: W-FRI periods of the engine's union session grid; the forecast row t_w = the last session of week w;
  * target_w = h(t_w) x n_{w+1}: h = V11VT's h_daily (x' R x / ppy with x = positions x sigma / NAV at t_w, R = the engine's EWM
    correlation pairs at t_w; v11vt.common.exante_var), n_{w+1} = the sessions of week w + 1 on the grid;
  * RV_{w+1} = sum over week w + 1's sessions of log(1 + r)^2, r = V11's official net daily book return;
  * state (point in time; premise fix): VIXCLS as of t_w 00:00 UTC by FRED effective_ts (= the previous US close, normally Thursday);
    the spec's Friday close is same-day for the five non-North-American markets (their Friday positions are set before the US
    close and their Monday returns start before it), so it is an arm ('vix_fri'); the value must be at most 5 calendar days old;
  * tercile: the state's rank within its own trailing 156 weekly values (w - 155 .. w, inclusive): top if > the window's 2/3
    quantile, bottom if <= its 1/3 quantile (np.quantile, linear); the weekly series starts 1996 so 2005 has a full window;
  * cells by the forecast date: IS 2005-01-01 .. 2026-06-30 with the target week ending by 2026-06-30; P1 2005-09, P2 2010-18,
    P3 2019-26H1; HO forecast dates 2026-07-01 .. with a fresh VIX (FRED ends 2026-12-03) and the target week inside the panel.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

import numpy as np
import pandas as pd

from ai_trader.research.v11u import common as VC

ROOT = VC.ROOT
OUT = ROOT / "data" / "research" / "vixst"
CAP = OUT / "append"
SCR = Path(os.environ.get("VIXST_SCRATCH") or (OUT / "scratch"))
VERSION = "vixst.v1"
PROGRAMME = "VIXST"
SEED = 20270103
SQ = math.sqrt(252.0)
IS0, IS1 = pd.Timestamp("2005-01-01"), pd.Timestamp("2026-06-30")
CUT = pd.Timestamp("2026-07-01")
PERIODS = {"P1": (pd.Timestamp("2005-01-01"), pd.Timestamp("2009-12-31")),
           "P2": (pd.Timestamp("2010-01-01"), pd.Timestamp("2018-12-31")),
           "P3": (pd.Timestamp("2019-01-01"), pd.Timestamp("2026-06-30"))}
OV0 = pd.Timestamp("2010-01-01")               # overlay evaluation start (2005-09 = burn-in)
CELLS = ("IS", "P1", "P2", "P3", "HO")
WIN_W = 156                                    # trailing weeks for the tercile cut-offs
MIN_SHIFT = 104                                # shifted-VIX family: >= 104 weeks
BLOCK_W = 8                                    # block bootstrap (weeks)
BLOCKZ_W = 52                                  # family (iv): z block-reordered in 52-week blocks (premise fix)
QLO, QHI = 0.025, 0.975                        # line quantiles (premise fix; one-sided 5 % lines were miscalibrated)
N_SHIFT_MAX = 2000
N_PLANT = 2000
N_BOOT = 2000
STALE_D = 5
HAIRCUT = 0.5                                  # DCHK22
RB1_IS_SHARPE = 0.566                          # V11U OFFICIAL 2005-01-04 .. 2026-06-30
RB1_V11_2010 = 0.379                           # V11 net Sharpe 2010-26H1
RB1_V11_VOL = 0.1255                           # V11 realised vol 2010-26H1 (12.55 %)
RB1_SHA16 = "1392e4c88ee00ff1"                 # the official stream's sha256[:16]
RB1_VR5 = 0.9659733758056199                   # AUD-V11-VOLCAL's recorded IS VR5 (2010-26H1)
FAM_V11 = "V11U"                               # registry label (ledger: TREND)
SEG_NAME = {"IS": "llm_in_sample", "HO": "clean_holdout"}


def log(*a) -> None:
    from datetime import UTC, datetime

    print(datetime.now(UTC).strftime("%H:%M:%S"), *a, flush=True)


def guard(p: Path) -> Path:
    s = str(Path(p).resolve()).replace("\\", "/")
    if "/data/lake" in s:
        raise PermissionError("never write to the lake")
    if "/data/research/vixst" not in s and not s.startswith(str(SCR.resolve()).replace("\\", "/")):
        raise PermissionError(f"refusing to write {p} (outputs go to data/research/vixst/ or the scratch dir)")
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


# ============================================================================ VIX (point in time) and terciles
def vix_frame() -> pd.DataFrame:
    from ai_trader.research.macrodec import common as MD

    return MD.fred_file("VIXCLS")


def asof_with_obs(d: pd.DataFrame, ts: pd.DatetimeIndex) -> tuple[np.ndarray, np.ndarray]:
    """(value, obs_date) known at each ts: the latest obs_date with effective_ts <= ts, at its latest revision <= ts."""
    from ai_trader.research.macrodec import common as MD

    val = MD.fred_asof(d, ts)
    eff = d["eff"].to_numpy("datetime64[ns]")
    obs = d["obs"].to_numpy("datetime64[ns]")
    tv = MD.ns_index(ts).to_numpy()
    cm = np.maximum.accumulate(obs)                          # rows sorted by eff: the max obs among rows with eff <= t
    k = np.searchsorted(eff, tv, side="right") - 1
    ob = np.where(k >= 0, cm[np.maximum(k, 0)], np.datetime64("NaT", "ns"))
    return val, ob


def tercile_labels(v: np.ndarray, win: int = WIN_W) -> np.ndarray:
    """+1 top / -1 bottom / 0 middle / NaN (window incomplete or v NaN): v[w] against the trailing window v[w-win+1 .. w]."""
    v = np.asarray(v, float)
    out = np.full(len(v), np.nan)
    for w in range(win - 1, len(v)):
        x = v[w - win + 1: w + 1]
        if not np.isfinite(v[w]) or np.isfinite(x).sum() < win:
            continue
        lo, hi = np.quantile(x, [1.0 / 3.0, 2.0 / 3.0])
        out[w] = 1.0 if v[w] > hi else (-1.0 if v[w] <= lo else 0.0)
    return out


def delta(z: np.ndarray, lab: np.ndarray) -> float:
    """mean z (lab == +1) - mean z (lab == -1); NaN if either side is empty."""
    z, lab = np.asarray(z, float), np.asarray(lab, float)
    t, b = (lab == 1) & np.isfinite(z), (lab == -1) & np.isfinite(z)
    if t.sum() == 0 or b.sum() == 0:
        return float("nan")
    return float(z[t].mean() - z[b].mean())


def delta_mat(Z: np.ndarray, L: np.ndarray) -> np.ndarray:
    """Row-wise delta for (B, n) arrays (Z or L may be 1-D and broadcast)."""
    Z = np.atleast_2d(np.asarray(Z, float))
    L = np.atleast_2d(np.asarray(L, float))
    t = (L == 1).astype(float)
    b = (L == -1).astype(float)
    Zt = np.nan_to_num(Z)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (Zt * t).sum(1) / t.sum(1) - (Zt * b).sum(1) / b.sum(1)


# ============================================================================ null families (per cell)
def fam_shift(z: np.ndarray, lab: np.ndarray, rng=None, nmax: int = N_SHIFT_MAX) -> np.ndarray:
    """(i) the cell's label series circularly shifted by s = MIN_SHIFT .. n - MIN_SHIFT weeks against z (every admissible s, or a
    random nmax of them): keeps z's clustering, the state's persistence and the tercile shares; destroys alignment."""
    n = len(z)
    ss = np.arange(MIN_SHIFT, n - MIN_SHIFT + 1)
    if len(ss) == 0:
        ss = np.arange(max(1, n // 4), n - max(1, n // 4) + 1)   # short cells (HO): the widest shifts available
    if len(ss) > nmax and rng is not None:
        ss = rng.choice(ss, nmax, replace=False)
    idx = (np.arange(n)[None, :] - ss[:, None]) % n
    return delta_mat(z, lab[idx])


def fam_plant(nw: np.ndarray, lab: np.ndarray, nu: float, rng, B: int = N_PLANT) -> np.ndarray:
    """(ii) planted calibrated worlds: daily returns = sqrt(h) x standardised t(nu) innovations, so z_w = log(mean of nw[w] squared
    innovations) (the forecast's level and path cancel): realised / forecast independent of VIX by construction."""
    nw = np.asarray(nw, int)
    n = len(nw)
    tot = int(nw.sum())
    sc = math.sqrt((nu - 2.0) / nu)
    out = np.empty(B)
    seg = np.r_[0, np.cumsum(nw)[:-1]]
    for lo in range(0, B, 250):
        m = min(250, B - lo)
        e = rng.standard_t(nu, (m, tot)) * sc
        s = np.add.reduceat(e * e, seg, axis=1) / nw[None, :]
        out[lo: lo + m] = delta_mat(np.log(s), lab)
    return out


def block_idx(n: int, B: int, block: int, rng) -> np.ndarray:
    """Circular moving-block bootstrap indices (B, n), fixed block length."""
    nb = int(math.ceil(n / block))
    st = rng.integers(0, n, (B, nb))
    idx = (st[:, :, None] + np.arange(block)[None, None, :]).reshape(B, nb * block)[:, :n] % n
    return idx


def fam_boot(z: np.ndarray, lab: np.ndarray, rng, B: int = N_BOOT, block: int = BLOCK_W) -> np.ndarray:
    """(iii) 8-week circular block bootstrap of the (z, label) pairs, centred on the cell's own delta: delta_b - delta_hat."""
    idx = block_idx(len(z), B, block, rng)
    d = delta_mat(z[idx], lab[idx])
    return d - delta(z, lab)


def centred(a: np.ndarray) -> np.ndarray:
    a = np.asarray(a, float)
    return a - np.nanmedian(a)


def fam_blockz(z: np.ndarray, lab: np.ndarray, rng, B: int = N_BOOT, L: int = BLOCKZ_W) -> np.ndarray:
    """(iv) premise fix: z cut into L-week blocks (random phase) whose order is permuted against the real labels: keeps z's
    within-year clustering, destroys the alignment beyond one block (the 8-week bootstrap alone falsely fires ~10 %)."""
    n = len(z)
    L = int(min(L, max(2, n // 3)))
    out = np.empty(B)
    nb = int(math.ceil(n / L))
    for b in range(B):
        zr = np.roll(z, -int(rng.integers(0, L)))
        order = rng.permutation(nb)
        zw = np.concatenate([zr[k * L: (k + 1) * L] for k in order])[:n]
        out[b] = delta(zw, lab)
    return out


def lines(fams: dict[str, np.ndarray]) -> dict:
    """Widest centred lines at QLO / QHI (premise fix: 2.5 % / 97.5 %; the one-sided 5 % lines falsely fired 5.7 %): lo = min over
    families of the QLO quantile, hi = max of the QHI quantile (shift, planted and blockz centred on their median; the bootstrap is
    already centred on the cell's delta)."""
    per = {k: (q(v, QLO), q(v, QHI)) for k, v in fams.items()}
    return {"lo": min(v[0] for v in per.values()), "hi": max(v[1] for v in per.values()),
            "per_family": {k: {"lo": v[0], "hi": v[1]} for k, v in per.items()}}


def pvals(d: float, fams: dict[str, np.ndarray]) -> dict:
    ph = max(float((np.asarray(v)[np.isfinite(v)] >= d).mean()) for v in fams.values())
    pl = max(float((np.asarray(v)[np.isfinite(v)] <= d).mean()) for v in fams.values())
    return {"p_hi": ph, "p_lo": pl}


def cell_families(z: np.ndarray, lab: np.ndarray, nw: np.ndarray, nu: float, rng, B: int = N_BOOT, nshift: int = N_SHIFT_MAX) -> dict:
    return {"shift": centred(fam_shift(z, lab, rng, nshift)),
            "plant": centred(fam_plant(nw, lab, nu, rng, B)),
            "boot": fam_boot(z, lab, rng, B),
            "blockz": centred(fam_blockz(z, lab, rng, B))}


def verdict_is(d_is: float, d_per: dict, ln: dict) -> str:
    if np.isfinite(d_is) and d_is > ln["hi"] and sum(1 for v in d_per.values() if np.isfinite(v) and v > 0) >= 2:
        return "supports"
    if np.isfinite(d_is) and d_is < ln["lo"]:
        return "contradicts"
    return "inconclusive"


def verdict_ho(v_is: str, d_ho: float, ln: dict) -> str:
    if v_is == "supports" and np.isfinite(d_ho) and d_ho > ln["hi"]:
        return "supports"
    if np.isfinite(d_ho) and d_ho < ln["lo"]:
        return "contradicts"
    return "inconclusive"


def nu_from_kurt(u: np.ndarray) -> float:
    """Student-t degrees of freedom matching the sample excess kurtosis (nu = 4 + 6 / ek; floor 4.1, cap 60)."""
    u = np.asarray(u, float)
    u = u[np.isfinite(u)]
    u = u - u.mean()
    ek = float((u ** 4).mean() / (u ** 2).mean() ** 2 - 3.0)
    return float(min(60.0, max(4.1, 4.0 + 6.0 / ek))) if ek > 0 else 60.0


# ============================================================================ overlay helpers
def expanding_delta(z: np.ndarray, lab: np.ndarray, valid: np.ndarray, min_each: int = 26) -> np.ndarray:
    """Delta_t at forecast row w from rows w' <= w - 2 only (row w' needs week w' + 1's realised variance, complete at row w' + 1;
    one more week is purged), valid rows only; NaN until each side has min_each rows."""
    n = len(z)
    out = np.full(n, np.nan)
    st = sb = ct = cb = 0.0
    for w in range(n):
        j = w - 2
        if j >= 0 and valid[j] and np.isfinite(z[j]):
            if lab[j] == 1:
                st += z[j]
                ct += 1
            elif lab[j] == -1:
                sb += z[j]
                cb += 1
        if ct >= min_each and cb >= min_each:
            out[w] = st / ct - sb / cb
    return out


def week_mult(lab: np.ndarray, dlt: np.ndarray, active: np.ndarray) -> np.ndarray:
    """exp(-Delta_t / 2) in top weeks, exp(+Delta_t / 2) in bottom weeks, 1 otherwise / before Delta_t exists / outside active."""
    m = np.ones(len(lab))
    g = active & np.isfinite(dlt) & np.isfinite(lab)
    m[g & (lab == 1)] = np.exp(-dlt[g & (lab == 1)] / 2.0)
    m[g & (lab == -1)] = np.exp(dlt[g & (lab == -1)] / 2.0)
    return m


def session_mult(T: int, rows: np.ndarray, mw: np.ndarray) -> np.ndarray:
    """Per session: the multiplier of the latest week-end row <= t (positions set at the week-end close carry it to the next)."""
    i = np.searchsorted(rows, np.arange(T), side="right") - 1
    return np.where(i >= 0, mw[np.maximum(i, 0)], 1.0)


def sharpe(x) -> float:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return float(x.mean() / x.std(ddof=1) * SQ) if len(x) > 20 and x.std() > 0 else float("nan")


def max_dd(x) -> float:
    eq = np.cumprod(1.0 + np.asarray(x, float))
    return float((1.0 - eq / np.maximum.accumulate(eq)).max())


def sb_daily_idx(n: int, B: int, block: float, rng) -> np.ndarray:
    from ai_trader.research.v11vt import common as VT

    return VT.sb_index(n, B, block, rng)


# ============================================================================ bookkeeping (captured appends)
def diary(kind: str, title: str, body: str, hyps=()) -> dict:
    from ai_trader.research.bystream import common as BS

    return BS.diary(kind, title, body, hyps=hyps, tags=(PROGRAMME,), cap_dir=CAP)


def record(hid: str, segment: str, verdict: str, metrics: dict, note: str, data: str = "") -> dict:
    from ai_trader.research.bystream import common as BS

    return BS.record(hid, segment, verdict, metrics, note, data=data, programme=PROGRAMME, version=VERSION, cap_dir=CAP)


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
