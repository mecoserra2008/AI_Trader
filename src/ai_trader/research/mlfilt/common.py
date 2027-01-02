"""MLFILT shared pieces (IDEATION-23 2027-01-02b, commit 47a6c07, programme 7 MLFILT, section 6 id 13 OVL-MLFILT-BY and section 7
row 8 D-MLFILT-P; charter v4): constants, the point-in-time entry features on BYSTREAM's frozen Bybit-only stream, the purged monthly
walk-forward filter (logistic L2 primary; LightGBM, MLP and ridge LPM arms), the studentized difference D = mean net R (kept) - mean
net R (all candidates) with its CR1 se over 30-day entry blocks, the null families, guarded writes, the RB-1 gate and the captured
appends.

Ids: D-MLFILT-P (premise, descriptive), OVL-MLFILT-BY (overlay, edge kind, prior 0.03) and, where the premise's holdout power is
below 0.5, an IP-1 later read (blocked on a by1h refresh, a user decision).

Features (known at the entry's 4h close t = entry_ms; only bars closed by t are read):
  sig    |s| of spec A's zoo_ew signal at the entry close (captrue.data.coin_stream, frozen; the entry rule needs |s| >= 0.30)
  lsig   log of the stream's sigma (sigma4 at entry; the stop distance is 1 - exp(-3.96 sigma), so it is not a separate feature)
  liq    percentile rank of the trailing 30-day by1h quote volume (days D-30 .. D-1) among the stream coins valid that day
  young  the coin's first by1h bar is a listing inside the by1h window (after 2024-12-02) and less than 180 days before entry
  side   +1 long / -1 short
  brd    CLUSBR's cluster breadth B (0.5 where the trade does not qualify)
  btc    side x spec A's zoo_ew signal on BTCUSDT at the same 4h close (0 if BTC has no value there)
  beta   the coin's OLS beta of hourly log returns on BTC's over the 720 hours before t (>= 240 paired hours, else NaN, imputed
         with the training fold's median)

Inputs are read-only: BYSTREAM's frozen stream (bystream.common.gate / read_stream), casclong/by1h bars (specliq.common.read_bars),
captrue.data.coin_stream (frozen), SPECLIQ's features.npz (tercile, hedged R; sha-gated by specliq.common.gate) and CLUSBR's
features.npz (breadth; sha-gated by clusbr.common.gate). Derived data go to data/research/mlfilt/ (guarded, < 20 MB). Nothing is
downloaded or deleted; no lake write; config/, crates/, desk code, desk loops, the engine and gates are read at most. Principle 1: no
LLM decision is evaluated.
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import numpy as np

from ai_trader.research.bystream import common as BS
from ai_trader.research.specliq import common as SQ

ROOT = BS.ROOT
OUT = ROOT / "data" / "research" / "mlfilt"
CAP = OUT / "append"
VERSION = "mlfilt.v1"
PROGRAMME = "MLFILT"
SEED = 20270112
DAY, H1, H4 = BS.DAY, BS.H1, BS.H4
SEGS = BS.SEGS
SEG_LIST = ("IS", "HO")
INF = np.iinfo(np.int64).max
iso, ms, log, jsonable, sha_file, origin_text = BS.iso, BS.ms, BS.log, BS.jsonable, BS.sha_file, BS.origin_text

GRID_START = SQ.GRID_START                      # by1h files start 2024-12-01
EMBARGO_D = 30                                  # TW-1: training entries end 30 days before the origin; labels must close before it
MIN_TRAIN = 1000                                # the first origin is the first month start with >= 1,000 purged training trades
BETA_H = 720                                    # 30 days of hourly returns
BETA_MIN = 240                                  # paired hours needed for a beta
YOUNG_D = 180
LISTING_AFTER = GRID_START + DAY                # a first bar after 2024-12-02 00:00 is a listing inside the window (premise fix)
BLOCK_D = SQ.BLOCK_D                            # CR1 clusters: 30-day entry blocks from the segment start
FEATS = ("sig", "lsig", "liq", "young", "side", "brd", "btc", "beta")
LOGIT_C = 1.0                                   # sklearn default L2 strength, standardised features (pre-stated)
RIDGE_ALPHA = 1.0
LGB_PARAMS = {"objective": "binary", "max_depth": 3, "num_leaves": 7, "learning_rate": 0.05, "min_child_samples": 40,
              "bagging_fraction": 0.8, "bagging_freq": 1, "feature_fraction": 0.8, "verbose": -1, "num_threads": 1}
LGB_TREES = 200
MLP_UNITS = 16
SEEDS = (0, 1, 2, 3, 4)
N_WORLD = 1000                                  # logistic pipeline null worlds per family
N_WORLD_ARM = {"ridge": 1000, "lgbm": 100, "mlp": 100}   # arms' shuffled-label worlds (nominal lines; no verdict weight)
N_BOOT = 2000                                   # whole-block bootstrap worlds per skew
EFFECTS = (0.05, 0.10)                          # planted D (R per trade); 0.10 is the kept book's break-even against the stream's loss
HAIRCUT = 0.5                                   # DCHK22's power haircut for dependence-heavy by-stream rules (reported beside)
FAMS = ("perm_month", "shufm_real", "shufg_real", "blockboot+", "blockboot-")
FAMILY = {"D-MLFILT-P": "DESKAUD", "OVL-MLFILT-BY": "ml_models", "OVL-MLFILT-BY-L": "ml_models"}
PRIOR = {"OVL-MLFILT-BY": 0.03, "OVL-MLFILT-BY-L": 0.03}
SEG_NAME = {"IS": "llm_in_sample", "HO": "clean_holdout"}


# ============================================================================ features (pure, unit-tested)
def pct_rank(T: np.ndarray) -> np.ndarray:
    """Per day (column): (rank + 0.5) / n of the finite entries (ascending, ties by row order); NaN elsewhere."""
    out = np.full(T.shape, np.nan)
    for D in range(T.shape[1]):
        ok = np.flatnonzero(np.isfinite(T[:, D]))
        if len(ok) < 3:
            continue
        o = np.argsort(T[ok, D], kind="stable")
        r = np.empty(len(ok))
        r[o] = np.arange(len(ok))
        out[ok, D] = (r + 0.5) / len(ok)
    return out


def beta_at(r: np.ndarray, rb: np.ndarray, h_end: int, nh: int = BETA_H, nmin: int = BETA_MIN) -> float:
    """OLS beta of r on rb over hour indices [h_end - nh, h_end) (hour h = the bar opening at t0 + h H1; the bar h_end - 1 closes
    at t0 + h_end H1); NaN with fewer than nmin paired finite hours or zero BTC variance."""
    h0 = max(h_end - nh, 0)
    x, y = rb[h0:h_end], r[h0:h_end]
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < nmin:
        return float("nan")
    x, y = x[ok], y[ok]
    vx = np.var(x)
    if vx <= 0:
        return float("nan")
    return float(np.mean((x - x.mean()) * (y - y.mean())) / vx)


def young_flag(entry_ms: np.ndarray, first_ms: np.ndarray, after: int = LISTING_AFTER, days: int = YOUNG_D) -> np.ndarray:
    """A listing inside the by1h window (first bar after `after`) less than `days` days (UTC day numbers) before entry."""
    return (first_ms > after) & ((entry_ms // DAY - first_ms // DAY) < days)


def month_id(t: np.ndarray) -> np.ndarray:
    """Calendar month number (year * 12 + month - 1) of ms timestamps."""
    d = np.asarray(t, "datetime64[ms]").astype("datetime64[M]").astype(np.int64)
    return d


def month_start_ms(mid: int) -> int:
    return int(np.datetime64(int(mid), "M").astype("datetime64[ms]").astype(np.int64))


# ============================================================================ walk-forward (pure, unit-tested)
def origins(entry: np.ndarray, exit_: np.ndarray, closed: np.ndarray, end_ms: int, min_train: int = MIN_TRAIN, emb_d: int = EMBARGO_D) -> list[int]:
    """Monthly origins (month starts, ms) from the first one with >= min_train purged training trades to the last month with entries."""
    m0, m1 = int(month_id(entry.min())), int(month_id(np.asarray([end_ms - 1]))[0])
    out = []
    for m in range(m0 + 1, m1 + 1):
        o = month_start_ms(m)
        if (o >= end_ms) or not ((entry >= o) & (entry < month_start_ms(m + 1))).any():
            continue
        if out or train_mask(entry, exit_, closed, o, emb_d).sum() >= min_train:
            out.append(o)
    return out


def train_mask(entry: np.ndarray, exit_: np.ndarray, closed: np.ndarray, origin: int, emb_d: int = EMBARGO_D) -> np.ndarray:
    """Purged training set for an origin: closed trades that entered before origin - emb_d days and exited before the origin (no
    label ends inside the test month; a 30-day embargo between the last training entry and the test start)."""
    return closed & (entry < origin - emb_d * DAY) & (exit_ < origin)


def standardise(Xtr: np.ndarray, Xte: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fold-internal imputation (training medians) and standardisation (training mean / sd)."""
    med = np.nanmedian(Xtr, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    a = np.where(np.isfinite(Xtr), Xtr, med)
    b = np.where(np.isfinite(Xte), Xte, med)
    mu, sd = a.mean(0), a.std(0)
    sd = np.where(sd > 0, sd, 1.0)
    return (a - mu) / sd, (b - mu) / sd


def fit_predict(model: str, Xtr: np.ndarray, ytr: np.ndarray, Xte: np.ndarray, seed: int = 0, Rtr: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, object]:
    """Fit one learner on the (standardised) training rows; return (score on test, score on training, fitted object). logit: L2
    logistic (C 1); ridge: ridge linear-probability model on the 0/1 label (alpha 1); lgbm: LightGBM depth 3, 200 trees; mlp: one
    hidden layer of 16 ReLU units (adam, L2 1e-4, max 200 epochs, early stopping on a 10 % split)."""
    if model == "logit":
        from sklearn.linear_model import LogisticRegression

        m = LogisticRegression(C=LOGIT_C, max_iter=500)
        m.fit(Xtr, ytr)
        return m.predict_proba(Xte)[:, 1], m.predict_proba(Xtr)[:, 1], m
    if model == "ridge":
        from sklearn.linear_model import Ridge

        m = Ridge(alpha=RIDGE_ALPHA)
        m.fit(Xtr, ytr)
        return m.predict(Xte), m.predict(Xtr), m
    if model == "lgbm":
        import lightgbm as lgb

        ds = lgb.Dataset(Xtr, ytr, free_raw_data=False)
        m = lgb.train({**LGB_PARAMS, "seed": seed, "bagging_seed": seed, "feature_fraction_seed": seed}, ds, LGB_TREES)
        return m.predict(Xte), m.predict(Xtr), m
    if model == "mlp":
        from sklearn.neural_network import MLPClassifier

        m = MLPClassifier(hidden_layer_sizes=(MLP_UNITS,), alpha=1e-4, max_iter=200, early_stopping=True, validation_fraction=0.1,
                          n_iter_no_change=10, random_state=seed)
        m.fit(Xtr, ytr)
        return m.predict_proba(Xte)[:, 1], m.predict_proba(Xtr)[:, 1], m
    raise ValueError(model)


def walk(X: np.ndarray, R: np.ndarray, entry: np.ndarray, exit_: np.ndarray, closed: np.ndarray, orgs: list[int], model: str = "logit",
         seed: int = 0, keep_info: bool = False) -> dict:
    """The purged monthly walk-forward: for each origin, fit on the purged training set (label 1{R > 0}), score the month's closed
    test trades, keep those scoring above the training median. Returns per-trade score / kept (NaN / False outside the test months)."""
    n = len(R)
    score = np.full(n, np.nan)
    kept = np.zeros(n, bool)
    tested = np.zeros(n, bool)
    info = []
    y = (R > 0).astype(float)
    for k, o in enumerate(orgs):
        o1 = orgs[k + 1] if k + 1 < len(orgs) else INF
        te = closed & (entry >= o) & (entry < o1)
        tr = train_mask(entry, exit_, closed, o)
        if te.sum() == 0:
            continue
        a, b = standardise(X[tr], X[te])
        p_te, p_tr, m = fit_predict(model, a, y[tr], b, seed)
        thr = float(np.median(p_tr))
        score[te] = p_te
        kept[te] = p_te > thr
        tested[te] = True
        if keep_info:
            row = {"origin": iso(o), "n_train": int(tr.sum()), "n_test": int(te.sum()), "thr": thr, "keep_share": float(np.mean(p_te > thr))}
            if model in ("logit", "ridge"):
                row["coef"] = np.ravel(m.coef_).tolist()
            info.append(row)
    return {"score": score, "kept": kept, "tested": tested, "info": info}


# ============================================================================ the statistic and its nulls (pure, unit-tested)
def dstat(y: np.ndarray, kept: np.ndarray, allm: np.ndarray, blk: np.ndarray) -> dict:
    """D = mean y (kept) - mean y (all) with the linearised CR1 se over the blocks (specliq.common.wdiff; overlapping masks allowed)."""
    B, G = SQ.onehot(blk)
    D, se, t = SQ.wdiff(y, kept[None, :], allm[None, :], None, B)
    return {"D": float(D[0]), "se": float(se[0]), "t": float(t[0]), "nK": int(kept.sum()), "nA": int(allm.sum()), "G": int(G)}


def dstat_many(y: np.ndarray, K: np.ndarray, allm: np.ndarray, blk: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Row-wise dstat for a (k, n) stack of kept masks (y may be (n,) or (k, n))."""
    B, _ = SQ.onehot(blk)
    if np.ndim(y) == 1:
        A = np.broadcast_to(allm, K.shape)
        return SQ.wdiff(y, K, A, None, B)
    out = [SQ.wdiff(y[i], K[i:i + 1], allm[None, :], None, B) for i in range(len(K))]
    return tuple(np.concatenate([o[j] for o in out]) for j in range(3))


def centre_kept(y: np.ndarray, kept: np.ndarray) -> np.ndarray:
    """y minus its kept / not-kept group mean: a world with true D = 0 and the real noise (mean kept = mean all = 0)."""
    out = y.astype(float).copy()
    out[kept] -= y[kept].mean()
    out[~kept] -= y[~kept].mean()
    return out


def blockboot(y: np.ndarray, kept: np.ndarray, blk: np.ndarray, rng, k: int, sign: float) -> dict:
    """Whole-block bootstrap of the CR1 unit (specliq.common.blockboot) on kept / not-kept-centred y, one skew."""
    yc = centre_kept(y, kept) * sign
    allm = np.ones(len(y), bool)
    D, se, t = SQ.blockboot(yc, kept, allm, blk, rng, k)
    return {"D": D, "se": se, "t": t}


def perm_within(v: np.ndarray, blk: np.ndarray, rng) -> np.ndarray:
    return SQ.perm_within(v, blk, rng)


def lines(tn: dict) -> dict:
    """Registered lines: hi = the largest q95, lo = the smallest q05 of t* over the families."""
    return {"hi": float(max(np.nanpercentile(v, 95) for v in tn.values())), "lo": float(min(np.nanpercentile(v, 5) for v in tn.values()))}


def power(D: np.ndarray, se: np.ndarray, hi: float, delta: float) -> float:
    """P((D* - mean D* + delta) / se* > hi and D* - mean D* + delta > 0) on one family's worlds (centred first)."""
    ok = np.isfinite(D) & np.isfinite(se) & (se > 0)
    Dc = D[ok] - D[ok].mean()
    return float(np.mean(((Dc + delta) / se[ok] > hi) & (Dc + delta > 0)))


def t_cell(D: float, se: float, thr: dict, tn: dict) -> dict:
    return SQ.t_cell(D, se, thr, tn)


def seg_verdicts(cells: dict) -> dict:
    return SQ.seg_verdicts(cells)


def vif(X: np.ndarray) -> list[float]:
    """Variance inflation factors of the columns of X (rows with NaN dropped)."""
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


# ============================================================================ IO, gate
def guard(p: Path) -> Path:
    s = str(Path(p).resolve()).replace("\\", "/")
    if "/data/lake" in s:
        raise PermissionError("never write to the lake")
    if "/data/research/mlfilt" not in s:
        raise PermissionError(f"refusing to write {p} (outputs go to data/research/mlfilt/)")
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    return Path(p)


def save(name: str, obj) -> Path:
    p = guard(OUT / name)
    p.write_text(json.dumps(jsonable(obj), indent=1, default=str), encoding="utf-8", newline="\n")
    return p


def load(name: str):
    return json.loads((OUT / name).read_text(encoding="utf-8"))


def upstream_gate() -> None:
    """RB-1 upstream: BYSTREAM's gate (stream sha), SPECLIQ's and CLUSBR's premise gates (their features.npz unchanged)."""
    from ai_trader.research.clusbr import common as CB

    BS.gate()
    SQ.gate()
    CB.gate()


def gate() -> dict:
    """RB-1: the upstream gates, then MLFILT's premise all_pass with its inputs unchanged."""
    upstream_gate()
    p = OUT / "premise.json"
    if not p.is_file():
        raise SystemExit("MLFILT: premise.json missing (run mlfilt.premise first; RB-1)")
    pr = json.loads(p.read_text(encoding="utf-8"))
    if not pr.get("all_pass"):
        raise SystemExit(f"MLFILT: premise checks did not pass (RB-1): {[k for k, v in pr.get('checks', {}).items() if not v]}")
    for rel, h in (pr.get("sha256") or {}).items():
        if sha_file(ROOT / rel) != h:
            raise SystemExit(f"MLFILT: input {rel} changed since the premise (RB-1)")
    return pr


def design(S: dict) -> dict:
    """Per-trade design columns: segment, closed, 30-day block from the segment start, entry month."""
    e = S["entry_ms"].astype(np.int64)
    seg = np.where(e < BS.CUT, "IS", "HO")
    lo = np.where(seg == "IS", SEGS["IS"][0], SEGS["HO"][0]) // DAY
    blk = (e // DAY - lo) // BLOCK_D
    return {"seg": seg, "closed": S["exit_i"] < INF, "blk": blk, "month": month_id(e)}


def load_features() -> dict:
    f = np.load(OUT / "features.npz", allow_pickle=False)
    return {k: f[k] for k in f.files}


# ============================================================================ captured appends, ledger counts
def diary(kind: str, title: str, body: str, hyps=()) -> dict:
    return BS.diary(kind, title, body, hyps=hyps, tags=(PROGRAMME,), cap_dir=CAP)


def record(hid: str, segment: str, verdict: str, metrics: dict, note: str, data: str = "") -> dict:
    return BS.record(hid, segment, verdict, metrics, note, data=data, programme=PROGRAMME, version=VERSION, cap_dir=CAP)


def ledger_root() -> Path:
    root = Path(os.environ.get("MLFILT_LEDGER_ROOT") or (Path(tempfile.gettempdir()) / "mlfilt_ledger_root"))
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
