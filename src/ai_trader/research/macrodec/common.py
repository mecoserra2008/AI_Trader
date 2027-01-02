"""MACRODEC common layer (IDEATION-26 2027-01-02e, programme 2; spec research/ideation/2027-01-02e_candidates.md section 6
items 2 (MEC-V11-SMILE) and 5 (MEC-V1C-MACROTAIL), section 7 rows 3 (D-SMILE-P) and 4 (D-BOOK-MACROEXPO), the section 1
PS-1(d) / RB-1 rows and section 8 row 2).

Constructions (fixed in the premise, before any outcome of either id is computed):

MEC-V11-SMILE
  * V11 = the official stream (v11u.fastv11.simulate on V11HRP's setup; sha16 1392e4c88ee00ff1; equal to
    futtail/v11_official.parquet); ES = the V11 panel's ES column (pre.ret, the engine's roll-cleaned daily return).
  * daily log returns l = log1p(r); calendar-month log return = sum over the series' own sessions in the month;
  * ex-ante sigma at a month's start: EWM variance of the series' daily log returns strictly before the month (halflife
    HL_D = 42 sessions, seeded by the variance of the first 60 returns; undefined before), times the month's session count;
    v_m = r_V11,m / sigma_V11,m and e_m = r_ES,m / sigma_ES,m; months with < 10 sessions of either are dropped;
  * statistic c = the OLS coefficient on e^2 in v = a + b e + c e^2 + u;
  * cells: IS 2005-04 .. 2026-06 (the V11 stream starts 2005-01-04; its sigma needs 60 returns), E05 2005-04 .. 2009-12,
    P1 2010-01 .. 2018-12, P23 2019-01 .. 2026-06; HO 2026-07 .. 2026-12 (to 12-22; descriptive).

MEC-V1C-MACROTAIL
  * weeks = futtail/weeks_v1c (Monday-indexed Mon..Sun weeks, the file's own convention; the spec's 'W-FRI' is read as the
    week whose FRED innovations run Friday close to Friday close, see below); x = contrib_CRYPTO, y = contrib_FUT, each divided
    by its ex-ante sigma (EWM of the weekly series strictly before the week, halflife HL_W = 13 weeks, seeded by the first 8
    weeks' mean square; undefined before);
  * macro innovations of week w (Monday m): FRED value as of the next Monday 00:00 UTC minus the value as of m 00:00 UTC (as
    of = the latest obs_date with effective_ts <= t, its latest revision with effective_ts <= t; FRED effective_ts is the day
    after obs_date, so this is Friday close to Friday close); log changes for VIX, DTWEXBGS, WTI (NaN if a level <= 0), plain
    changes for BAA10Y, DFII10, T10YIE, DGS2; ES and NQ = sums of the V11 panel's daily log returns dated m .. m + 6;
  * factor fit on IS weeks 2007-01-01 .. 2026-06-28 only: innovations standardised (fit mean / sd), Ward linkage on
    1 - |rho| (pairwise-complete correlations), k in 2..5 by the largest mean silhouette (precomputed distances), F = the first
    PC of the largest cluster (ties: the cluster holding ES), oriented so ES (else the sum of loadings) loads positive;
  * shock weeks = F in its top or bottom decile (cutoffs = the 10 % / 90 % quantiles of F over the study's IS weeks; HO uses
    the IS cutoffs); statistic gap = corr(x, y | shock) - corr(x, y | other) over the study's IS weeks.
Segments: IS 2021-01-04 .. weeks ending <= 2026-06-28; HO the file's HO weeks (2026-07-06 .. 12-07).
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

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "data" / "research" / "macrodec"
CAP_DIR = OUT / "append"
SCR = Path(os.environ.get("MACRODEC_SCRATCH") or (Path(tempfile.gettempdir()) / "macrodec_scratch"))
VERSION = "macrodec.v1"
PROGRAMME = "MACRODEC"
SEED = 20270126
HL_D, SEED_D = 42.0, 60
HL_W, SEED_W = 13.0, 8
MIN_SESS = 10
# smile cells (month starts)
M_IS0, M_IS1 = pd.Timestamp("2005-04-01"), pd.Timestamp("2026-06-30")
M_HO0, M_HO1 = pd.Timestamp("2026-07-01"), pd.Timestamp("2026-12-31")
SMILE_PERIODS = {"E05": (pd.Timestamp("2005-04-01"), pd.Timestamp("2009-12-31")),
                 "P1": (pd.Timestamp("2010-01-01"), pd.Timestamp("2018-12-31")),
                 "P23": (pd.Timestamp("2019-01-01"), pd.Timestamp("2026-06-30"))}
# macro factor fit window (weeks by Monday)
F_FIT0, F_FIT1 = pd.Timestamp("2007-01-01"), pd.Timestamp("2026-06-22")   # Mondays whose week ends <= 2026-06-28
W_IS_END = pd.Timestamp("2026-06-28")
INNOV = ("ES", "NQ", "VIX", "BAA10Y", "DFII10", "DTWEX", "T10YIE", "DGS2", "WTI")
FRED = {"VIX": ("VIXCLS", "log"), "BAA10Y": ("BAA10Y", "diff"), "DFII10": ("DFII10", "diff"), "DTWEX": ("DTWEXBGS", "log"),
        "T10YIE": ("T10YIE", "diff"), "DGS2": ("DGS2", "diff"), "WTI": ("DCOILWTICO", "log")}
SHOCK_Q = 0.10
EXC_Q = 0.20
RB1_IS_SHARPE = 0.5663                         # V11U OFFICIAL IS 2005-01-04 .. 2026-06-30
RB1_SHA16 = "1392e4c88ee00ff1"
RB1_V11_2010, RB1_V11_VOL = 0.379, 0.1255
FILE_SHA = {"futtail/v11_official.parquet": "ad42297d491488d7", "futtail/weeks_v1c.parquet": "9ebb76c909ec2f91",
            "bookv1/book_daily_v1c.parquet": "90d3ae500c360744", "v11u/streams.parquet": "69fb30a0c0fa86fe"}
HAIRCUT = 0.5                                  # DCHK22
FAM_SMILE = "V11U"                             # registry label (ledger TREND)
FAM_TAIL = "macro_models"                      # MACROPC's registry label (ledger FORECAST)
FAM_D = "DESKAUD"
IDS = ("D-SMILE-P", "D-BOOK-MACROEXPO", "MEC-V11-SMILE", "MEC-V1C-MACROTAIL", "MEC-V11-SMILE-L", "MEC-V1C-MACROTAIL-L")
PRIOR = {"MEC-V11-SMILE": 0.26, "MEC-V1C-MACROTAIL": 0.167, "MEC-V11-SMILE-L": 0.26, "MEC-V1C-MACROTAIL-L": 0.167}
N_BOOT = 2000
BLOCK_M = 6.0                                  # month-block (stationary) bootstrap, mean block months
BLOCK_W = 8.0                                  # week-block (stationary) bootstrap, mean block weeks
MIN_SHIFT_M = 24
LO_Q, HI_Q = 0.025, 0.975                      # premise fix: q05 / q95 lines falsely passed 5.7 % (smile, shifted) and 6.0 % (tail, t 0.25)


def log(*a) -> None:
    from datetime import UTC, datetime

    print(datetime.now(UTC).strftime("%H:%M:%S"), *a, flush=True)


def guard(p: Path) -> Path:
    s = str(Path(p).resolve()).replace("\\", "/")
    if "/data/lake" in s:
        raise PermissionError("never write to the lake")
    if "/data/research/macrodec" not in s and not s.startswith(str(SCR.resolve()).replace("\\", "/")):
        raise PermissionError(f"refusing to write {p} (outputs go to data/research/macrodec/ or the scratch dir)")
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


def fsha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()[:16]


def sha16(x) -> str:
    return hashlib.sha256(np.ascontiguousarray(np.asarray(x, float)).tobytes()).hexdigest()[:16]


def q(a, p) -> float:
    a = np.asarray(a, float)
    a = a[np.isfinite(a)]
    return float(np.quantile(a, p)) if len(a) else float("nan")


def ns_index(idx) -> pd.DatetimeIndex:
    """Date-unit normalisation (ms / us / ns and tz-aware -> naive ns). The panel is ms, weeks_v1c us, FRED us UTC."""
    idx = pd.DatetimeIndex(idx)
    if idx.tz is not None:
        idx = idx.tz_convert("UTC").tz_localize(None)
    return pd.DatetimeIndex(idx.astype("datetime64[ns]"))


# ============================================================================ panel and streams
def panel():
    """(pre, M, SIG, off): V11HRP's setup (V11U's OFFICIAL inputs), V11's signals and the official net stream."""
    from ai_trader.research.v11hrp import common as H
    from ai_trader.research.v11u import fastv11 as F

    pre, M = H.setup()
    SIG = F.signals(pre, M)
    off = F.simulate(pre, M, SIGNAL=SIG)["net"]
    return pre, M, SIG, off


def panel_series(pre, name: str) -> pd.Series:
    """A panel market's daily log return on its own sessions (has_bar and finite)."""
    i = list(pre.names).index(name)
    r = pre.ret[:, i]
    ok = np.isfinite(r) & pre.has_bar[:, i]
    return pd.Series(np.log1p(r[ok]), index=ns_index(pre.dates[ok]))


def ewm_var_before(x: np.ndarray, hl: float, seed: int) -> np.ndarray:
    """v[t] = EWM variance (mean square) of x[:t] (strictly before t), seeded by mean(x[:seed]^2); NaN for t < seed."""
    lam = 0.5 ** (1.0 / hl)
    n = len(x)
    v = np.full(n + 1, np.nan)
    if n < seed:
        return v[:n]
    cur = float(np.mean(x[:seed] ** 2))
    v[seed] = cur
    for t in range(seed, n):
        cur = lam * cur + (1 - lam) * x[t] ** 2
        v[t + 1] = cur
    return v[:n]


def monthly_std(l: pd.Series, freq: str = "M") -> pd.DataFrame:
    """Calendar months (or quarters, freq 'Q') of daily log returns: r (sum), n (sessions), sig (ex-ante sigma x sqrt(n)),
    z = r / sig."""
    l = l.dropna()
    v = ewm_var_before(l.to_numpy(float), HL_D, SEED_D)
    per = l.index.to_period(freq)
    df = pd.DataFrame({"l": l.to_numpy(float), "v": v, "m": per})
    g = df.groupby("m")
    out = pd.DataFrame({"r": g["l"].sum(), "n": g.size(), "v0": g["v"].first()})
    out["sig"] = np.sqrt(out["v0"] * out["n"])
    out["z"] = out["r"] / out["sig"]
    out.index = out.index.to_timestamp()
    return out[["r", "n", "sig", "z"]]


def smile_frame(v11: pd.Series, es: pd.Series, freq: str = "M", es_is_log: bool = True) -> pd.DataFrame:
    """Month frame v, e (vol-standardised) and raw log returns rv, re; months with both defined and >= MIN_SESS sessions.
    v11 is a simple-return stream (log1p applied); es a daily log-return series (es_is_log) or a simple-return stream."""
    a = monthly_std(np.log1p(v11.dropna()).set_axis(ns_index(v11.dropna().index)), freq)
    es = es.dropna()
    b = monthly_std((es if es_is_log else np.log1p(es)).set_axis(ns_index(es.index)), freq)
    j = pd.concat([a.add_suffix("_v"), b.add_suffix("_e")], axis=1, join="inner")
    ms = MIN_SESS if freq == "M" else 3 * MIN_SESS
    j = j[(j.n_v >= ms) & (j.n_e >= ms) & np.isfinite(j.z_v) & np.isfinite(j.z_e)]
    return pd.DataFrame({"v": j.z_v, "e": j.z_e, "rv": j.r_v, "re": j.r_e, "n": j.n_v})


def smile_cell(idx: pd.DatetimeIndex, cell: str) -> np.ndarray:
    if cell == "IS":
        a, b = M_IS0, M_IS1
    elif cell == "HO":
        a, b = M_HO0, M_HO1
    else:
        a, b = SMILE_PERIODS[cell]
    return np.asarray((idx >= a) & (idx <= b))


# ============================================================================ smile statistics
def quad_X(e: np.ndarray) -> np.ndarray:
    return np.column_stack([np.ones(len(e)), e, e * e])


def coef_c(v: np.ndarray, e: np.ndarray) -> float:
    X = quad_X(e)
    return float(np.linalg.lstsq(X, v, rcond=None)[0][2])


def coef_c_many(V: np.ndarray, e: np.ndarray) -> np.ndarray:
    """c for many v vectors (rows of V) against one e."""
    P = np.linalg.pinv(quad_X(e))
    return V @ P[2]


def coef_c_boot(v: np.ndarray, e: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """c for resampled rows idx (B, n)."""
    E, Vv = e[idx], v[idx]
    X = np.stack([np.ones_like(E), E, E * E], axis=2)
    XtX = np.einsum("bni,bnj->bij", X, X)
    Xty = np.einsum("bni,bn->bi", X, Vv)
    return np.linalg.solve(XtX + 1e-12 * np.eye(3), Xty[..., None])[..., 0][:, 2]


def sb_idx(n: int, B: int, block: float, rng) -> np.ndarray:
    """Stationary bootstrap index (B, n), mean block `block` (circular)."""
    p = 1.0 / block
    idx = np.empty((B, n), np.int64)
    idx[:, 0] = rng.integers(0, n, B)
    new = rng.random((B, n)) < p
    fresh = rng.integers(0, n, (B, n))
    for t in range(1, n):
        idx[:, t] = np.where(new[:, t], fresh[:, t], (idx[:, t - 1] + 1) % n)
    return idx


def nw_t(X: np.ndarray, y: np.ndarray, j: int, lags: int) -> float:
    """Newey-West HAC t of coefficient j (diagnostic only)."""
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    u = y - X @ b
    XtXi = np.linalg.inv(X.T @ X)
    Xu = X * u[:, None]
    S = Xu.T @ Xu
    for L in range(1, lags + 1):
        w = 1 - L / (lags + 1)
        G = Xu[L:].T @ Xu[:-L]
        S += w * (G + G.T)
    V = XtXi @ S @ XtXi
    return float(b[j] / math.sqrt(V[j, j])) if V[j, j] > 0 else float("nan")


def smile_verdict(c_is: float, c_per: dict, lo: float, hi: float) -> str:
    """Supports iff c_IS > hi and c > 0 in >= 2 of the 3 periods; contradicts iff c_IS < lo; inconclusive otherwise."""
    if c_is > hi and sum(1 for v in c_per.values() if v > 0) >= 2:
        return "supports"
    if c_is < lo:
        return "contradicts"
    return "inconclusive"


# ============================================================================ FRED (point in time) and macro innovations
def fred_file(sid: str) -> pd.DataFrame:
    d = pd.read_parquet(ROOT / "data" / "research" / "macro" / f"{sid}.parquet",
                        columns=["obs_date", "value", "effective_ts", "revision"]).dropna(subset=["value"])
    d["eff"] = ns_index(d["effective_ts"])
    d["obs"] = pd.to_datetime(d["obs_date"].astype(str))
    return d.sort_values(["eff", "obs", "revision"]).reset_index(drop=True)


def fred_asof(d: pd.DataFrame, ts: pd.DatetimeIndex) -> np.ndarray:
    """Value known at each t: the latest obs_date with effective_ts <= t, at its latest revision with effective_ts <= t."""
    ts = ns_index(ts)
    eff = d["eff"].to_numpy("datetime64[ns]")
    obs = d["obs"].to_numpy("datetime64[ns]")
    val = d["value"].to_numpy(float)
    out = np.full(len(ts), np.nan)
    # rows sorted by eff; for each t the candidate rows are eff <= t: pick max obs, then the last such row (latest eff)
    order_t = np.argsort(ts.to_numpy())
    best_obs = np.datetime64("NaT", "ns")
    best_val = np.nan
    j = 0
    n = len(d)
    tv = ts.to_numpy()
    for k in order_t:
        t = tv[k]
        while j < n and eff[j] <= t:
            if np.isnat(best_obs) or obs[j] >= best_obs:
                best_obs, best_val = obs[j], val[j]
            j += 1
        out[k] = best_val
    return out


def week_mondays(lo: pd.Timestamp, hi: pd.Timestamp) -> pd.DatetimeIndex:
    return pd.date_range(lo, hi, freq="W-MON")


def innovations(mondays: pd.DatetimeIndex, es: pd.Series, nq: pd.Series) -> pd.DataFrame:
    """Weekly innovations (index = Monday of the Mon..Sun week)."""
    mondays = ns_index(mondays)
    nxt = mondays + pd.Timedelta(days=7)
    out = {}
    for k, (sid, kind) in FRED.items():
        d = fred_file(sid)
        a, b = fred_asof(d, mondays), fred_asof(d, nxt)
        if kind == "log":
            with np.errstate(invalid="ignore", divide="ignore"):
                out[k] = np.where((a > 0) & (b > 0), np.log(np.where(b > 0, b, 1.0)) - np.log(np.where(a > 0, a, 1.0)), np.nan)
        else:
            out[k] = b - a
    for k, s in (("ES", es), ("NQ", nq)):
        wk = ns_index(s.index) - pd.to_timedelta(ns_index(s.index).day_of_week, unit="D")
        g = pd.Series(s.to_numpy(float), index=wk.normalize()).groupby(level=0).sum()
        out[k] = g.reindex(mondays).to_numpy(float)
    return pd.DataFrame(out, index=mondays)[list(INNOV)]


def silhouette(D: np.ndarray, lab: np.ndarray) -> float:
    n = len(lab)
    s = np.zeros(n)
    for i in range(n):
        same = (lab == lab[i])
        same[i] = False
        if same.sum() == 0:
            s[i] = 0.0
            continue
        a = D[i, same].mean()
        b = min(D[i, lab == c].mean() for c in set(lab) if c != lab[i])
        s[i] = (b - a) / max(a, b)
    return float(s.mean())


def fit_factor(Z: pd.DataFrame) -> dict:
    """Ward on 1 - |rho| of standardised innovations (fit rows only), k by silhouette, one PC per cluster; F = PC1 of the
    largest cluster. Returns the fit (means, sds, clusters, loadings) as plain lists."""
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import squareform

    Z = Z.dropna()
    mu, sd = Z.mean(), Z.std(ddof=1)
    S = (Z - mu) / sd
    R = S.corr().to_numpy()
    D = 1.0 - np.abs(R)
    np.fill_diagonal(D, 0.0)
    L = linkage(squareform(D, checks=False), method="ward")
    sil = {}
    labs = {}
    for k in range(2, 6):
        lab = fcluster(L, k, criterion="maxclust")
        labs[k] = lab
        sil[k] = silhouette(D, lab)
    k = max(sil, key=lambda kk: (sil[kk], -kk))
    lab = labs[k]
    names = list(Z.columns)
    clusters = {}
    for c in sorted(set(lab)):
        mem = [names[i] for i in range(len(names)) if lab[i] == c]
        Rc = S[mem].corr().to_numpy()
        w, V = np.linalg.eigh(Rc)
        v1 = V[:, -1]
        if "ES" in mem:
            v1 = v1 * np.sign(v1[mem.index("ES")] or 1.0)
        else:
            v1 = v1 * np.sign(v1.sum() or 1.0)
        clusters[str(int(c))] = {"members": mem, "loadings": v1.tolist(), "share": float(w[-1] / w.sum()), "sd_pc": float(math.sqrt(w[-1]))}
    sizes = {c: len(v["members"]) for c, v in clusters.items()}
    big = sorted(clusters, key=lambda c: (-sizes[c], 0 if "ES" in clusters[c]["members"] else 1, c))[0]
    Xs = S.to_numpy()
    vif = np.diag(np.linalg.inv(R)).tolist()
    cond = float(np.linalg.cond(Xs - Xs.mean(axis=0)))
    return {"names": names, "mu": mu.tolist(), "sd": sd.tolist(), "k": int(k), "silhouette": sil, "labels": lab.tolist(),
            "clusters": clusters, "largest": str(big), "vif": vif, "cond": cond, "corr": R.tolist(), "n_fit": int(len(Z)),
            "linkage": L.tolist()}


def factor_scores(Z: pd.DataFrame, fit: dict, which: int | None = None) -> pd.Series:
    """Cluster PC score (largest cluster by default) on any rows; NaN where a member is missing."""
    c = fit["clusters"][str(fit["largest"] if which is None else which)]
    mu = pd.Series(fit["mu"], index=fit["names"])
    sd = pd.Series(fit["sd"], index=fit["names"])
    S = (Z[c["members"]] - mu[c["members"]]) / sd[c["members"]]
    return pd.Series(S.to_numpy() @ np.asarray(c["loadings"]), index=Z.index)


# ============================================================================ v1c weeks and the tail statistic
def v1c_weeks() -> pd.DataFrame:
    w = pd.read_parquet(ROOT / "data" / "research" / "futtail" / "weeks_v1c.parquet")
    w.index = ns_index(w.index)
    return w


def week_std(x: pd.Series) -> pd.Series:
    v = ewm_var_before(x.to_numpy(float), HL_W, SEED_W)
    return pd.Series(x.to_numpy(float) / np.sqrt(v), index=x.index)


def corr(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 3:
        return float("nan")
    a = a - a.mean()
    b = b - b.mean()
    d = math.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / d) if d > 0 else float("nan")


def gap(x: np.ndarray, y: np.ndarray, shock: np.ndarray) -> float:
    return corr(x[shock], y[shock]) - corr(x[~shock], y[~shock])


def corr_rows(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """Row-wise Pearson correlation of (B, n) arrays."""
    Xc = X - X.mean(axis=1, keepdims=True)
    Yc = Y - Y.mean(axis=1, keepdims=True)
    return (Xc * Yc).sum(axis=1) / np.sqrt((Xc * Xc).sum(axis=1) * (Yc * Yc).sum(axis=1))


def gap_boot(x: np.ndarray, y: np.ndarray, shock: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """gap on stationary-bootstrap resamples of the week rows (the shock flag travels with its week)."""
    out = np.empty(len(idx))
    for b in range(len(idx)):
        i = idx[b]
        out[b] = gap(x[i], y[i], shock[i])
    return out


def vol_matched(x: np.ndarray, y: np.ndarray, shock: np.ndarray, state: np.ndarray, B: int, rng, nq: int = 5) -> np.ndarray:
    """Vol-matched placebo gaps: each draw replaces the shock set by as many non-shock weeks drawn from the shock weeks' own
    vol-state quintiles (without replacement; a short stratum borrows from the nearest one); gap = corr(placebo) - corr(the
    weeks neither shock nor placebo)."""
    edges = np.quantile(state, np.linspace(0, 1, nq + 1)[1:-1])
    st = np.searchsorted(edges, state, side="right")
    need = np.bincount(st[shock], minlength=nq)
    pools = [np.flatnonzero((~shock) & (st == s)) for s in range(nq)]
    rest_all = ~shock
    out = np.empty(B)
    for b in range(B):
        pick = []
        for s in range(nq):
            k = need[s]
            if k == 0:
                continue
            cand = list(pools[s])
            d = 1
            while len(cand) < k and d < nq:
                for s2 in (s - d, s + d):
                    if 0 <= s2 < nq:
                        cand += list(pools[s2])
                d += 1
            cand = np.array(sorted(set(cand) - set(pick)))
            pick += list(rng.choice(cand, size=min(k, len(cand)), replace=False))
        pl = np.zeros(len(x), bool)
        pl[np.array(pick, int)] = True
        rest = rest_all & ~pl
        out[b] = corr(x[pl], y[pl]) - corr(x[rest], y[rest])
    return out


def lines_of(fams: dict) -> dict:
    lo = min(q(v, LO_Q) for v in fams.values())
    hi = max(q(v, HI_Q) for v in fams.values())
    return {"lo": lo, "hi": hi, "per_family": {k: {"q025": q(v, LO_Q), "q05": q(v, 0.05), "q50": q(v, 0.5), "q95": q(v, 0.95), "q975": q(v, HI_Q), "n": int(np.isfinite(np.asarray(v, float)).sum())}
                                               for k, v in fams.items()}}


def p_hi(stat: float, fams: dict) -> float:
    """Most conservative one-sided upper p over the families."""
    return float(max((np.sum(np.asarray(v) >= stat) + 1) / (np.isfinite(np.asarray(v, float)).sum() + 1) for v in fams.values()))


def p_lo(stat: float, fams: dict) -> float:
    return float(max((np.sum(np.asarray(v) <= stat) + 1) / (np.isfinite(np.asarray(v, float)).sum() + 1) for v in fams.values()))


def tail_verdict(g: float, lo: float, hi: float) -> str:
    return "supports" if g > hi else ("contradicts" if g < lo else "inconclusive")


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
