"""DESC27 (IDEATION-27 2027-01-02f, 9f38253, section 7 rows 10-12 / section 8 step 7; registered 8b21dcc): three descriptive
checks with no programme.

- D-CORE-CAP (desc27.corecap): capacity curve of spec A's core (BETATR's BTCUSDT / ETHUSDT legs) in USD per trade under SCALE's
  square-root impact on flow_1m depth within 25 bp, and the notional where the mean round-trip cost is 0.1 x mean net R.
- D-RELEV-HALFLIFE (desc27.relev): after OI flushes (bn1h, 2021-26; Bybit 4h arm), Kaplan-Meier median days to half OI
  recovery and to funding's sign return.
- D-XSTS-DECOMP (desc27.xsts): V11's TS P&L proxy on V11SIG's panel split into class-mean (all-market + between-class) and
  within-class components per period; FUTHZ's sign regressors as an arm.

Outputs go to data/research/desc27/ (guarded, < 5 MB). Nothing is downloaded; no network call; no lake write. Result rows and
the diary entry are written through hypotheses.record / diary.entry and the appended bytes captured (bystream.common's
helpers) so the commit is built on origin's current blobs.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from ai_trader.research.bystream import common as BS

ROOT = BS.ROOT
OUT = ROOT / "data" / "research" / "desc27"
CAP = OUT / "append"
VERSION = "desc27.v1"
PROGRAMME = "DESC27"
IDS = ("D-CORE-CAP", "D-RELEV-HALFLIFE", "D-XSTS-DECOMP")
FAM = "DESKAUD"
DAY, H1 = 86_400_000, 3_600_000

log, jsonable, origin_text, ms = BS.log, BS.jsonable, BS.origin_text, BS.ms


def guard(p: Path) -> Path:
    s = str(Path(p).resolve()).replace("\\", "/")
    if "/data/lake" in s or "/data/raw" in s:
        raise PermissionError("never write to the lake or raw")
    if "/data/research/desc27/" not in s + "/":
        raise PermissionError(f"refusing to write {p} (outputs go to data/research/desc27/)")
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    return Path(p)


def save(name: str, obj) -> Path:
    p = guard(OUT / name)
    p.write_text(json.dumps(jsonable(obj), indent=1, default=str), encoding="utf-8", newline="\n")
    return p


def load(name: str):
    return json.loads((OUT / name).read_text(encoding="utf-8"))


def save_csv(name: str, df) -> Path:
    p = guard(OUT / name)
    df.to_csv(p, index=False, lineterminator="\n")
    return p


def diary(kind: str, title: str, body: str, hyps=()) -> dict:
    return BS.diary(kind, title, body, hyps=hyps, tags=(PROGRAMME,), cap_dir=CAP)


def record(hid: str, segment: str, verdict: str, metrics: dict, note: str, data: str = "") -> dict:
    m = jsonable(metrics)
    m.setdefault("tier3a_eligible", False)
    m.setdefault("descriptive", True)
    return BS.record(hid, segment, verdict, m, note, data=data, programme=PROGRAMME, version=VERSION, cap_dir=CAP)


# ============================================================================ pure helpers (unit-tested)
def ewma_sigma(r: np.ndarray, lam: float = 0.94, warm: int = 20) -> np.ndarray:
    """SCALE's pit sigma: EWMA of squared returns seeded with the mean of the first `warm` finite ones; value at i uses r[<= i]
    (callers shift by one for point in time). NaN until `warm` finite returns."""
    out = np.full(len(r), np.nan)
    v, n, seen = np.nan, 0, []
    for i, x in enumerate(np.asarray(r, float) ** 2):
        if np.isfinite(x):
            n += 1
            if n <= warm:
                seen.append(x)
                if n == warm:
                    v = float(np.mean(seen))
            else:
                v = lam * v + (1 - lam) * x
        out[i] = math.sqrt(v) if n >= warm else np.nan
    return out


def km_median(t: np.ndarray, event: np.ndarray) -> float:
    """Kaplan-Meier median of durations t with event flags (False = censored); NaN if survival never reaches 0.5."""
    t, e = np.asarray(t, float), np.asarray(event, bool)
    ok = np.isfinite(t)
    t, e = t[ok], e[ok]
    if len(t) == 0:
        return float("nan")
    order = np.lexsort((~e, t))                   # events before censorings at ties
    t, e = t[order], e[order]
    S, n = 1.0, len(t)
    for i in range(len(t)):
        if e[i]:
            S *= 1.0 - 1.0 / (n - i)
            if S <= 0.5:
                return float(t[i])
    return float("nan")


def nw_t(x: np.ndarray, lag: int = 13) -> float:
    """Newey-West t of the mean of x (Bartlett kernel)."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 3:
        return float("nan")
    u = x - x.mean()
    v = float(u @ u) / n
    for k in range(1, min(lag, n - 1) + 1):
        v += 2 * (1 - k / (lag + 1)) * float(u[k:] @ u[:-k]) / n
    return float(x.mean() / math.sqrt(v / n)) if v > 0 else float("nan")


def decompose(X: np.ndarray, Y: np.ndarray, cls: np.ndarray) -> dict:
    """Per row (week) of (W, K) arrays X, Y over cells where both are finite: total sum X Y = all-market + between-class +
    within-class (exact identity). Returns (W,) arrays of the components and the live count."""
    m = np.isfinite(X) & np.isfinite(Y)
    Xz, Yz = np.where(m, X, 0.0), np.where(m, Y, 0.0)
    n = m.sum(1).astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        xb = Xz.sum(1) / np.where(n > 0, n, np.nan)
        yb = Yz.sum(1) / np.where(n > 0, n, np.nan)
    tot = (Xz * Yz).sum(1)
    allm = np.where(n > 0, n * xb * yb, 0.0)
    betw = np.zeros(len(X))
    within = np.zeros(len(X))
    per_cls = {}
    for c in np.unique(cls):
        k = cls == c
        mc = m[:, k]
        nc = mc.sum(1).astype(float)
        with np.errstate(invalid="ignore", divide="ignore"):
            xc = Xz[:, k].sum(1) / np.where(nc > 0, nc, np.nan)
            yc = Yz[:, k].sum(1) / np.where(nc > 0, nc, np.nan)
        cm_c = np.where(nc > 0, nc * xc * yc, 0.0)
        tot_c = (Xz[:, k] * Yz[:, k]).sum(1)
        b_c = np.where(nc > 0, nc * (xc - xb) * (yc - yb), 0.0)
        betw += b_c
        within += tot_c - cm_c
        per_cls[str(c)] = {"cm": cm_c, "wc": tot_c - cm_c, "n": nc}
    return {"total": tot, "allm": allm, "between": betw, "cm": allm + betw, "within": within, "n": n, "per_cls": per_cls}
