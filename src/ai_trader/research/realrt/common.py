"""REALRT common layer (IDEATION-27 2027-01-02f, programme 6; spec research/ideation/2027-01-02f_candidates.md section 6 item 8,
section 7 row 8, section 1 PS-1(d) / RB-1 rows).

Question (TRT-V11-RRBETA-XREG): is V11's loading on weekly real-rate changes a trait across regimes? Regression per cell
    v_k = a + b x_k + c1 es_k + c2 t_k + e_k
  * v_k  = V11's official net weekly log return (sum of log(1 + r) over week k's sessions) / sqrt(h_{k-1} x n_k): vol-standardised
           by the engine's ex-ante book variance at the previous week-end close (V11VT's h_daily = x' R x / ppy, as VIXST);
  * x_k  = weekly change of DFII10 (10-year TIPS real yield) by FRED effective_ts: value as of t_k 00:00 UTC minus value as of
           t_{k-1} 00:00 UTC (t = the week-end session; effective_ts = obs_date + 1 day 00:00 UTC, so this is the previous US close,
           normally Thursday to Thursday; a value at most 5 calendar days old at both ends);
  * es_k = ES's weekly log return over the same sessions (panel, has_bar); t_k = weekly change of T10YIE, as x;
  * every regressor is divided by its pooled IS standard deviation (a constant: b is per real-rate sd and no verdict depends on it).
  b is computed by Frisch-Waugh (x residualised on [1, es, t]).
Cells by the week-end session t_k: IS 2005-01-01 .. 2026-06-30 (periods P1 2005-09, P2 2010-18, P3 2019-26H1); HO 2026-07-01 ..
the last week with a fresh DFII10 (FRED ends 2026-12-03).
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
OUT = ROOT / "data" / "research" / "realrt"
CAP = OUT / "append"
SCR = Path(os.environ.get("REALRT_SCRATCH") or (OUT / "scratch"))
VERSION = "realrt.v1"
PROGRAMME = "REALRT"
SEED = 20270106
SQ = math.sqrt(252.0)
IS0, IS1 = pd.Timestamp("2005-01-01"), pd.Timestamp("2026-06-30")
CUT = pd.Timestamp("2026-07-01")
PERIODS = {"P1": (pd.Timestamp("2005-01-01"), pd.Timestamp("2009-12-31")),
           "P2": (pd.Timestamp("2010-01-01"), pd.Timestamp("2018-12-31")),
           "P3": (pd.Timestamp("2019-01-01"), pd.Timestamp("2026-06-30"))}
CELLS = ("IS", "P1", "P2", "P3", "HO")
FACTORS = ("DFII10", "T10YIE", "DGS10")
MIN_SHIFT = 104                                # shifted-factor family: >= 104 weeks
BLOCK_W = 8                                    # block bootstrap (weeks)
BLOCKZ_W = 52                                  # family (iv): the factor reordered in 52-week blocks
QLO, QHI = 0.025, 0.975                        # widest centred lines (today's lesson; the premise checks q05 / q95 too)
N_SHIFT_MAX = 2000
N_PLANT = 2000
N_BOOT = 2000
STALE_D = 5
HAIRCUT = 0.5                                  # DCHK22
RB1_IS_SHARPE = 0.566                          # V11U OFFICIAL 2005-01-04 .. 2026-06-30 (0.566309)
RB1_V11_2010 = 0.379                           # V11 net Sharpe 2010-26H1
RB1_V11_VOL = 0.1255                           # V11 realised vol 2010-26H1
RB1_SHA16 = "1392e4c88ee00ff1"                 # the official stream's sha256[:16]
RB1_MACRODEC_PC1 = 0.2351725547336434          # MACRODEC D-BOOK-MACROEXPO: v1c futures sleeve on the real-rates PC (2021-26H1)
FILE_SHA = {"futtail/v11_official.parquet": "ad42297d491488d7", "futtail/weeks_v1c.parquet": "9ebb76c909ec2f91"}
FAM_V11 = "V11U"                               # registry label (ledger: TREND)
FAM_D = "DESKAUD"
SEG_NAME = {"IS": "llm_in_sample", "HO": "clean_holdout"}


def log(*a) -> None:
    from datetime import UTC, datetime

    print(datetime.now(UTC).strftime("%H:%M:%S"), *a, flush=True)


def guard(p: Path) -> Path:
    s = str(Path(p).resolve()).replace("\\", "/")
    if "/data/lake" in s:
        raise PermissionError("never write to the lake")
    if "/data/research/realrt" not in s and not s.startswith(str(SCR.resolve()).replace("\\", "/")):
        raise PermissionError(f"refusing to write {p} (outputs go to data/research/realrt/ or the scratch dir)")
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


def fsha(p: Path) -> str:
    import hashlib

    return hashlib.sha256(Path(p).read_bytes()).hexdigest()[:16]


def weeks_sha(W: pd.DataFrame) -> str:
    import hashlib

    cols = ["row", "v", "ret", "es", "d_DFII10", "d_T10YIE", "d_DGS10"]
    return hashlib.sha256(pd.util.hash_pandas_object(W[cols], index=False).to_numpy().tobytes()).hexdigest()[:16]


# ============================================================================ regression (Frisch-Waugh)
def controls(n: int, *cols) -> np.ndarray:
    return np.column_stack([np.ones(n), *cols]) if cols else np.ones((n, 1))


def resid(x: np.ndarray, C: np.ndarray) -> np.ndarray:
    """x (n,) or (S, n) residualised on the columns of C (n, p)."""
    G = np.linalg.inv(C.T @ C)
    return x - (x @ C) @ G @ C.T


def slope(v: np.ndarray, x: np.ndarray, C: np.ndarray) -> np.ndarray | float:
    """b of x in v ~ x + C (x may be (S, n) rows: one b per row)."""
    xt = resid(x, C)
    if xt.ndim == 1:
        return float(xt @ v / (xt @ xt))
    return (xt @ v) / np.einsum("ij,ij->i", xt, xt)


def ols(y: np.ndarray, X: np.ndarray) -> np.ndarray:
    return np.linalg.lstsq(X, y, rcond=None)[0]


def nw_t(X: np.ndarray, y: np.ndarray, j: int, lags: int = 4) -> float:
    from ai_trader.research.macrodec import common as MD

    return MD.nw_t(X, y, j, lags)


# ============================================================================ null families (per cell)
def block_idx(n: int, B: int, block: int, rng) -> np.ndarray:
    nb = int(math.ceil(n / block))
    st = rng.integers(0, n, (B, nb))
    return (st[:, :, None] + np.arange(block)[None, None, :]).reshape(B, nb * block)[:, :n] % n


def shifts(n: int) -> np.ndarray:
    ss = np.arange(MIN_SHIFT, n - MIN_SHIFT + 1)
    if len(ss) == 0:
        ss = np.arange(max(1, n // 4), n - max(1, n // 4) + 1)    # short cells (HO): the widest shifts available
    return ss


def fam_shift(v, x, C, rng=None, nmax: int = N_SHIFT_MAX) -> np.ndarray:
    """(i) x circularly shifted by every admissible s in 104 .. n - 104 weeks against (v, C): keeps both series' autocorrelation and
    the controls' alignment with v; destroys x's alignment."""
    n = len(v)
    ss = shifts(n)
    if len(ss) > nmax and rng is not None:
        ss = rng.choice(ss, nmax, replace=False)
    idx = (np.arange(n)[None, :] - ss[:, None]) % n
    return slope(v, x[idx], C)


def fam_plant(v, x, C, rng, B: int = N_PLANT, block: int = BLOCK_W) -> np.ndarray:
    """(ii) planted zero-beta worlds: v* = C c_hat + e*, e = V11's residual after the controls (ES, the breakeven change), e* = e
    re-drawn in 8-week circular blocks from random positions (re-paired with x from a random block): the real design (x, C aligned),
    V11's control loadings kept, b = 0 by construction."""
    c = ols(v, C)
    e = v - C @ c
    xt = resid(x, C)
    idx = block_idx(len(v), B, block, rng)
    return (e[idx] @ xt) / (xt @ xt)


def boot_slopes(v, x, C, idx: np.ndarray, chunk: int = 250) -> np.ndarray:
    X = np.column_stack([x, C])
    out = np.empty(len(idx))
    for lo in range(0, len(idx), chunk):
        ii = idx[lo: lo + chunk]
        Xb = X[ii]
        XtX = np.einsum("mnp,mnq->mpq", Xb, Xb)
        Xty = np.einsum("mnp,mn->mp", Xb, v[ii])
        out[lo: lo + len(ii)] = np.linalg.solve(XtX, Xty[..., None])[:, 0, 0]
    return out


def fam_boot(v, x, C, rng, B: int = N_BOOT, block: int = BLOCK_W) -> np.ndarray:
    """(iii) 8-week circular block bootstrap of the rows (v, x, C), centred on the cell's b: b_boot - b_hat."""
    idx = block_idx(len(v), B, block, rng)
    return boot_slopes(v, x, C, idx) - slope(v, x, C)


def fam_blockz(v, x, C, rng, B: int = N_BOOT, L: int = BLOCKZ_W) -> np.ndarray:
    """(iv) x cut into L-week blocks (random phase) whose order is permuted against (v, C): keeps x's within-year clustering,
    destroys the alignment beyond one block."""
    n = len(v)
    L = int(min(L, max(2, n // 3)))
    nb = int(math.ceil(n / L))
    X = np.empty((B, n))
    for b in range(B):
        xr = np.roll(x, -int(rng.integers(0, L)))
        order = rng.permutation(nb)
        X[b] = np.concatenate([xr[k * L: (k + 1) * L] for k in order])[:n]
    return slope(v, X, C)


def centred(a) -> np.ndarray:
    a = np.asarray(a, float)
    return a - np.nanmedian(a)


def cell_families(v, x, C, rng, B: int = N_BOOT, nshift: int = N_SHIFT_MAX) -> dict:
    return {"shift": centred(fam_shift(v, x, C, rng, nshift)), "plant": centred(fam_plant(v, x, C, rng, B)),
            "boot": fam_boot(v, x, C, rng, B), "blockz": centred(fam_blockz(v, x, C, rng, B))}


def lines(fams: dict, qlo: float = QLO, qhi: float = QHI) -> dict:
    """Widest centred lines: lo = min over families of the qlo quantile, hi = max of the qhi quantile."""
    per = {k: (q(v, qlo), q(v, qhi)) for k, v in fams.items()}
    return {"lo": min(v[0] for v in per.values()), "hi": max(v[1] for v in per.values()),
            "per_family": {k: {"lo": v[0], "hi": v[1]} for k, v in per.items()}}


def pvals(b: float, fams: dict) -> dict:
    ph = max(float((np.asarray(v)[np.isfinite(v)] >= b).mean()) for v in fams.values())
    pl = max(float((np.asarray(v)[np.isfinite(v)] <= b).mean()) for v in fams.values())
    return {"p_hi": ph, "p_lo": pl}


def verdict_is(b_is: float, b_per: dict, ln: dict) -> str:
    if np.isfinite(b_is) and b_is > ln["hi"] and sum(1 for v in b_per.values() if np.isfinite(v) and v > 0) >= 2:
        return "supports"
    if np.isfinite(b_is) and b_is < ln["lo"]:
        return "contradicts"
    return "inconclusive"


def verdict_ho(v_is: str, b_ho: float, ln: dict) -> str:
    if v_is == "supports" and np.isfinite(b_ho) and b_ho > ln["hi"]:
        return "supports"
    if np.isfinite(b_ho) and b_ho < ln["lo"]:
        return "contradicts"
    return "inconclusive"


# ============================================================================ designs from the weekly table
def sds(W: pd.DataFrame) -> dict:
    """Pooled IS standard deviations of the regressors (the scaling constants)."""
    m = W["cell_IS"].to_numpy()
    cols = ["es", "d_DFII10", "d_T10YIE", "d_DGS10", "d_DFII10_fri", "d_T10YIE_fri", "d_DGS10_fri", "d_DGS2"]
    return {c: float(W.loc[m, c].std(ddof=1)) for c in cols if c in W}


def design(W: pd.DataFrame, cell: str, x: str = "d_DFII10", ctrl=("es", "d_T10YIE"), y: str = "v", sd: dict | None = None):
    """(v, x, C, mask) for a cell: rows with finite y, x and controls; regressors scaled by the pooled IS sd."""
    sd = sd or sds(W)
    m = W[f"cell_{cell}"].to_numpy() & np.isfinite(W[y].to_numpy()) & np.isfinite(W[x].to_numpy())
    for c in ctrl:
        m &= np.isfinite(W[c].to_numpy())
    v = W.loc[m, y].to_numpy(float)
    xx = W.loc[m, x].to_numpy(float) / sd.get(x, 1.0)
    C = controls(int(m.sum()), *[W.loc[m, c].to_numpy(float) / sd.get(c, 1.0) for c in ctrl])
    return v, xx, C, m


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
