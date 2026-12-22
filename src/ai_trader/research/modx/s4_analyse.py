"""MODX stage 4, part 3: effect tests, walk-forward prediction, strategy and records (registered: H-MODX-41..56,
research/hypotheses_pending/MODX_S4.yaml).

    PY=".venv/Scripts/python.exe scripts/ops/governor.py run --mb 600 --slots light --name modx_s4 -- .venv/Scripts/python.exe"
    $PY -m ai_trader.research.modx.s4_analyse effects          # H-MODX-41..47, 51, 52 (IS and HO)
    $PY -m ai_trader.research.modx.s4_analyse wf lin|gbm|ord   # walk-forward predictions (B0/B1/M1/M2 | M3/M4 | O-base/O1)
    $PY -m ai_trader.research.modx.s4_analyse flowscore        # H-MODX-53 / 54
    $PY -m ai_trader.research.modx.s4_analyse concord          # H-MODX-55 (lake flow_1m vs Binance)
    $PY -m ai_trader.research.modx.s4_analyse predict          # H-MODX-48..50 tests
    $PY -m ai_trader.research.modx.s4_analyse strategy         # H-MODX-56
    $PY -m ai_trader.research.modx.s4_analyse record           # verdicts -> research/hypotheses_results.jsonl
"""

from __future__ import annotations

import gc
import json
import math
import sys
from datetime import UTC, datetime

import numpy as np
import polars as pl
from scipy import optimize, special, stats

from ai_trader.research.modx import data as D
from ai_trader.research.modx import harness as H
from ai_trader.research.modx import s4_events as E
from ai_trader.research.modx import s4_flow as F

EV = F.OUT / "events"
RES = F.OUT / "results"
PRED = F.OUT / "pred"
DAY_MS = 86_400_000
IS_START = E._ms(2022)
CUT = E._ms(2026, 7)
VAR = F.VARIANTS
N_S4 = 63
GROUPS = E.GROUPS
KM = [(k, m) for k in E.KS for m in E.MS_]

BASE_COLS = ["sym", "ts", "origin_ms", "touch_ms", "kind", "q", "side", "s", "w_sig", "conf", "ptests", "mv4", "tmin", "tres", "c4", "over4",
             "fill", "mtm24", "s_zoo", "tsmom", "volratio", "kal_drift", "msar_drift", "volstate", "fund_z", "oi24_z", "oi1_z", "xt", "A1h",
             "qv15", "atr_ratio"] + [f"g_{g}" for g in GROUPS] + [f"{v}_{s}" for v in VAR for s in ("p", "pers")]


def _j(o):
    return F._j(o)


# ====================================================================================================== data
def terciles() -> tuple[float, float]:
    """|s_zoo| tercile cut points from the pooled 4h bars of the 8 symbols closing before 2022-01-01 (registered)."""
    v = []
    for s in D.CRYPTO:
        d = D.load(s, "4h")
        a = d.filter(pl.col("close_ms") < IS_START)["s_zoo"].to_numpy()
        v.append(np.abs(a[np.isfinite(a)]))
    a = np.concatenate(v)
    return float(np.quantile(a, 1 / 3)), float(np.quantile(a, 2 / 3))


CACHE = F.OUT / "cache"


def build_cache(seg: str, kind: str) -> None:
    """Compact per-segment event table (one kind, float32) so analysis processes read one small file (600 MB cap)."""
    CACHE.mkdir(parents=True, exist_ok=True)
    keep64 = {"ts", "origin_ms", "touch_ms"}
    cols = list(dict.fromkeys(BASE_COLS + [f"code_{k}_{m}" for k, m in KM]))
    parts = []
    for s in D.CRYPTO:
        lf = pl.scan_parquet(EV / seg / f"{s}.parquet").filter(pl.col("kind") == kind).select(cols)
        sch = lf.collect_schema()
        lf = lf.with_columns([pl.col(c).cast(pl.Float32) for c, t in sch.items() if t == pl.Float64 and c not in keep64])
        parts.append(lf.collect())
        gc.collect()
    df = pl.concat(parts, how="diagonal_relaxed")
    df.write_parquet(CACHE / f"{seg}_{kind}.parquet")
    print("cache", seg, kind, df.shape, flush=True)


PLACEBO_COLS = ["sym", "ts", "origin_ms", "kind", "side", "w_sig", "s_zoo"] + [f"{v}_pers" for v in VAR]
_TERC: tuple[float, float] | None = None


def load(seg: str, kind: str = "zone", km: list[tuple[float, float]] | None = None, extra: list[str] | None = None,
         cols: list[str] | None = None) -> pl.DataFrame:
    """Lazy per-file scan with the kind filter pushed down and Float64 -> Float32 (memory cap 600 MB)."""
    global _TERC
    km = km or [(1.0, 1.0)]
    cols = (cols or BASE_COLS) + [f"code_{k}_{m}" for k, m in km] + (extra or [])
    cols = list(dict.fromkeys(cols))
    df = pl.read_parquet(CACHE / f"{seg}_{kind}.parquet", columns=cols)
    if _TERC is None:
        _TERC = terciles()
    q33, q67 = _TERC
    have = set(df.columns)
    ex = [(pl.col("origin_ms") // DAY_MS).alias("day"), (pl.col("s_zoo").sign() * pl.col("side")).alias("dir1"),
          (pl.col("s_zoo").abs() < 0.10).alias("neutral1"), (pl.col("side") * pl.col("s_zoo")).alias("u"),
          (pl.col("s_zoo").abs() >= q67).cast(pl.Float32).alias("terc_high")]
    if {"mv4", "s"} <= have:
        ex.append((pl.col("side") * pl.col("mv4") / (2 * pl.col("s"))).alias("speed"))
    if "fund_z" in have:
        ex.append((pl.col("side") * pl.col("fund_z")).alias("fund_side"))
    if "oi1_z" in have:
        ex.append(pl.when(pl.col("oi1_z").is_nan()).then(None).otherwise((pl.col("oi1_z") < -2).cast(pl.Float32)).alias("oi_flush"))
    for c, nm in (("tsmom", "dir2"), ("kal_drift", "dir3"), ("msar_drift", "dir4")):
        if c in have:
            ex.append((pl.col(c).sign() * pl.col("side")).alias(nm))
    df = df.with_columns(ex).with_columns(
        ((pl.col("dir1") > 0) & ~pl.col("neutral1")).cast(pl.Float32).alias("aligned1"),
        ((pl.col("dir1") < 0) & ~pl.col("neutral1")).cast(pl.Float32).alias("opposed1"),
        pl.col("neutral1").cast(pl.Float32).alias("neutral1f"),
    )
    if seg == "is":
        df = df.with_columns(pl.when(pl.col("origin_ms") >= IS_START).then(pl.lit("is")).otherwise(pl.lit("train_only")).alias("seg"))
    else:
        df = df.with_columns(pl.lit("ho").alias("seg"))
    return df


def outcome(df: pl.DataFrame, k: float = 1.0, m: float = 1.0) -> pl.DataFrame:
    c = pl.col(f"code_{k}_{m}")
    return df.with_columns(
        pl.when(c == E.HOLD).then(1.0).when(c == E.BREAK).then(0.0).otherwise(None).alias("y"),
        ((pl.col("w_sig") + m) / (pl.col("w_sig") + k + m)).alias("p0"),
    ).with_columns((pl.col("y") - pl.col("p0")).alias("e"))


# ====================================================================================================== inference
def cells_mean_cov(e: np.ndarray, cell: np.ndarray, day: np.ndarray, K: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Means of e in K disjoint cells (cell = -1 -> excluded) and their day-clustered covariance (CR1)."""
    ok = (cell >= 0) & np.isfinite(e)
    e, cell, day = e[ok], cell[ok], day[ok]
    n = np.bincount(cell, minlength=K).astype(float)
    mu = np.bincount(cell, weights=e, minlength=K) / np.maximum(n, 1)
    u = e - mu[cell]
    ud, di = np.unique(day, return_inverse=True)
    G = len(ud)
    S = np.zeros((G, K))
    np.add.at(S, (di, cell), u)
    V = (S.T @ S) / np.outer(np.maximum(n, 1), np.maximum(n, 1)) * (G / max(G - 1, 1))
    return mu, V, n


def contrast(e, cell, day, K, c) -> dict:
    mu, V, n = cells_mean_cov(np.asarray(e, float), np.asarray(cell, np.int64), np.asarray(day), K)
    c = np.asarray(c, float)
    if np.any(n[c != 0] < 30):
        return {"est": float("nan"), "se": float("nan"), "z": float("nan"), "p_lt0": float("nan"), "p_gt0": float("nan"),
                "means": mu.tolist(), "n": n.astype(int).tolist(), "note": "a contrast cell has < 30 events"}
    est = float(c @ mu)
    se = float(math.sqrt(max(c @ V @ c, 1e-300)))
    z = est / se
    return {"est": est, "se": se, "z": z, "p_lt0": float(stats.norm.cdf(z)), "p_gt0": float(stats.norm.sf(z)), "means": mu.tolist(),
            "n": n.astype(int).tolist()}


def b1_design(df: pl.DataFrame) -> tuple[np.ndarray, list[str]]:
    # confluence = sum of the 6 group indicators (exactly collinear with them): the registered B1 span is
    # const + 6 group indicators + side; conf adds nothing and makes the design singular, so it is not a column.
    names = ["const"] + [f"g_{g}" for g in GROUPS] + ["side"]
    X = np.column_stack([np.ones(df.height)] + [df[f"g_{g}"].to_numpy().astype(float) for g in GROUPS]
                        + [df["side"].to_numpy().astype(float)])
    return X, names


def logit_cluster(X: np.ndarray, y: np.ndarray, off: np.ndarray, groups: np.ndarray, iters: int = 30) -> tuple[np.ndarray, np.ndarray]:
    """Unpenalised logit MLE with offset by Newton-Raphson and the CR1 cluster-robust sandwich (as statsmodels GLM
    cov_type='cluster'): V = G/(G-1) (N-1)/(N-K) H^-1 (sum_g s_g s_g') H^-1. Light on memory (statsmodels GLM leaked
    ~20 MB per fit under the 600 MB cap)."""
    X = np.asarray(X, float)
    b = np.zeros(X.shape[1])
    for _ in range(iters):
        p = special.expit(X @ b + off)
        w = p * (1 - p)
        Hm = (X * w[:, None]).T @ X
        step = np.linalg.solve(Hm, X.T @ (y - p))
        b += step
        if np.max(np.abs(step)) < 1e-10:
            break
    p = special.expit(X @ b + off)
    Hm = (X * (p * (1 - p))[:, None]).T @ X
    Hi = np.linalg.inv(Hm)
    ug, gi = np.unique(groups, return_inverse=True)
    S = np.zeros((len(ug), X.shape[1]))
    np.add.at(S, gi, X * (y - p)[:, None])
    G, N, K = len(ug), len(y), X.shape[1]
    V = Hi @ (S.T @ S) @ Hi * (G / (G - 1)) * ((N - 1) / (N - K))
    return b, np.sqrt(np.diag(V))


def logit_effect(df: pl.DataFrame, terms: dict[str, np.ndarray]) -> dict:
    """Logit of hold with offset logit(p0), B1 intercepts and the given terms; day-clustered SE."""
    X0, names = b1_design(df)
    X = np.column_stack([X0] + [np.asarray(terms[k], float) for k in terms])
    del X0
    y = df["y"].to_numpy()
    p0 = df["p0"].to_numpy()
    ok = np.isfinite(y) & np.isfinite(X).all(1) & np.isfinite(p0)
    off = special.logit(np.clip(p0[ok], 1e-6, 1 - 1e-6))
    day = df["day"].to_numpy()[ok]
    Xo = X[ok]
    del X
    from scipy.linalg import qr

    keep = Xo.std(0) > 0
    keep[0] = True
    idx = np.flatnonzero(keep)
    _, Rq, piv = qr(Xo[:, idx] / np.maximum(np.abs(Xo[:, idx]).max(0), 1e-12), mode="economic", pivoting=True)
    dep = idx[piv[np.abs(np.diag(Rq)) < 1e-8 * abs(Rq[0, 0])]]      # linearly dependent columns (not identified)
    keep[dep] = False
    params, bse = logit_cluster(Xo[:, keep], y[ok].astype(float), off, day)
    nm = [n for n, kp in zip(names + list(terms), keep) if kp]
    out = {"n": int(ok.sum()), "n_days": int(len(np.unique(day))),
           "not_identified": [n for n, kp in zip(names + list(terms), keep) if not kp]}
    for k in terms:
        if k in nm:
            i = nm.index(k)
            b, se = float(params[i]), float(bse[i])
            out[k] = {"beta": b, "se": se, "z": b / se, "p_lt0": float(stats.norm.cdf(b / se)), "p_gt0": float(stats.norm.sf(b / se)),
                      "p_two": float(2 * stats.norm.sf(abs(b / se)))}
    return out


def verdict_one(is_p: float, ho_p: float, is_p_contra: float, ho_sign_ok: bool) -> str:
    if is_p < 0.05 and ho_sign_ok and ho_p < 0.05:
        return "supports"
    if is_p_contra < 0.05:
        return "contradicts"
    return "inconclusive"


# ====================================================================================================== effects
def persistent(df, v):
    return df[f"{v}_pers"].to_numpy()


def cell4(df, v, dcol="aligned1", ocol="opposed1"):
    """0 aligned & pers, 1 aligned & not, 2 opposed & pers, 3 opposed & not; -1 otherwise."""
    a, o = df[dcol].to_numpy(), df[ocol].to_numpy()
    p = persistent(df, v)
    c = np.full(df.height, -1, np.int64)
    okp = np.isfinite(p)
    c[(a == 1) & okp & (p == 1)] = 0
    c[(a == 1) & okp & (p == 0)] = 1
    c[(o == 1) & okp & (p == 1)] = 2
    c[(o == 1) & okp & (p == 0)] = 3
    return c


PRIMARY_C = [1, 0, 0, -1]                   # (aligned, persistent) - (opposed, not persistent)


CELL_COLS = ["sym", "ts", "origin_ms", "side", "w_sig", "s_zoo", "c4", "atr_ratio", "A1h"] + [f"g_{g}" for g in GROUPS] + [f"{v}_pers" for v in VAR]
LOGIT_COLS = ["origin_ms", "side", "w_sig", "s_zoo", "A1h", "volratio", "volstate", "fund_z", "oi24_z", "oi1_z", "mv4", "s", "tsmom", "kal_drift",
              "msar_drift"] + [f"g_{g}" for g in GROUPS] + [f"{v}_pers" for v in VAR]


def _merge_effects(seg: str, upd: dict) -> None:
    p = RES / f"effects_{seg}.json"
    cur = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    cur.update(_j(upd))
    p.write_text(json.dumps(cur, indent=1), encoding="utf-8")
    if all((RES / f"effects_{x}.json").exists() for x in ("is", "ho")):
        merged = {x: json.loads((RES / f"effects_{x}.json").read_text(encoding="utf-8")) for x in ("is", "ho")}
        (RES / "effects.json").write_text(json.dumps(merged, indent=1), encoding="utf-8")


def load_np(seg: str, cols: list[str]) -> dict[str, np.ndarray]:
    """pyarrow -> numpy loader with the derived columns of `load` (no polars arena; 600 MB cap). IS rows only from 2022."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    pa.set_memory_pool(pa.system_memory_pool())
    t = pq.read_table(CACHE / f"{seg}_zone.parquet", columns=cols, use_threads=False)
    A = {c: t.column(c).to_numpy(zero_copy_only=False) for c in cols}
    del t
    pa.default_memory_pool().release_unused()
    keep = A["origin_ms"] >= IS_START if seg == "is" else np.ones(len(A["origin_ms"]), bool)
    A = {c: v[keep] for c, v in A.items()}
    side = A["side"].astype(np.float64)
    code = A["code_1.0_1.0"]
    y = np.where(code == E.HOLD, 1.0, np.where(code == E.BREAK, 0.0, np.nan))
    w = A["w_sig"].astype(np.float64)
    q33, q67 = _TERC if _TERC is not None else terciles()
    sz = A["s_zoo"].astype(np.float64)
    Z = {"y": y, "p0": (w + 1.0) / (w + 2.0), "day": A["origin_ms"] // DAY_MS, "side": side}
    Z["dir1"] = np.sign(sz) * side
    neutral = np.abs(sz) < 0.10
    Z["aligned1"] = ((Z["dir1"] > 0) & ~neutral).astype(float)
    Z["neutral1f"] = neutral.astype(float)
    Z["u"] = side * sz
    for c, nm in (("tsmom", "dir2"), ("kal_drift", "dir3"), ("msar_drift", "dir4")):
        Z[nm] = np.sign(A[c].astype(np.float64)) * side
    Z["speed"] = side * A["mv4"].astype(np.float64) / (2 * A["s"].astype(np.float64))
    Z["fund_side"] = side * A["fund_z"].astype(np.float64)
    oi1 = A["oi1_z"].astype(np.float64)
    Z["oi_flush"] = np.where(np.isfinite(oi1), (oi1 < -2).astype(float), np.nan)
    for c in ("A1h", "volratio", "volstate", "oi24_z") + tuple(f"g_{g}" for g in GROUPS) + tuple(f"{v}_pers" for v in VAR):
        Z[c] = A[c].astype(np.float64)
    del A
    gc.collect()
    return Z


def effects(seg: str, part: str) -> None:
    """Parts run as separate processes (polars keeps its arena; 600 MB cap): placebo -> cells -> logit."""
    RES.mkdir(parents=True, exist_ok=True)
    R: dict = {}
    if part == "placebo":
        pl_ = load(seg, "placebo", [(1.0, 1.0)], cols=PLACEBO_COLS)
        if seg == "is":
            pl_ = pl_.filter(pl.col("seg") == "is")
        pp = outcome(pl_)
        np.savez(CACHE / f"plc_{seg}.npz", e=pp["e"].to_numpy().astype(np.float32), day=pp["day"].to_numpy().astype(np.int32),
                 **{v: cell4(pp, v).astype(np.int8) for v in VAR})
        print(seg, "placebo arrays", pp.height, flush=True)
        return
    if part == "cells":
        P = np.load(CACHE / f"plc_{seg}.npz")
        pe, pday = P["e"], P["day"]
        z = load(seg, "zone", KM, cols=CELL_COLS)
        if seg == "is":
            z = z.filter(pl.col("seg") == "is")
        zz = outcome(z)
        R["n_zone_events"] = int(z.height)
        R["n_resolved_11"] = int(zz["y"].is_not_null().sum())
        R["codes_11"] = {str(k): int(v) for k, v in zip(*np.unique(z["code_1.0_1.0"].to_numpy(), return_counts=True))}
        R["hold_rate"] = float(zz["y"].mean())
        R["p0_mean"] = float(zz.filter(pl.col("y").is_not_null())["p0"].mean())
        R["excess"] = float(zz["e"].mean())
        R["placebo_excess"] = float(np.nanmean(pe))
        R["atr_ratio_median"] = float(np.nanmedian(z["atr_ratio"].to_numpy()))
        R["flow_cov"] = float(np.isfinite(z["A1h"].to_numpy()).mean())
        R["share_aligned_D1"] = float(zz["aligned1"].mean())
        R["share_opposed_D1"] = float(zz["opposed1"].mean())
        R["share_persistent"] = {v: float(np.nanmean(zz[f"{v}_pers"].to_numpy())) for v in VAR}
        R["H41"], R["H42"], R["H51"] = {}, {}, {}
        e = zz["e"].to_numpy()
        day = zz["day"].to_numpy()
        lc4 = np.log(np.maximum(zz["c4"].to_numpy(), 1e-3))
        brk = (zz["y"].to_numpy() == 0) & np.isfinite(lc4)
        for v in VAR:
            c = cell4(zz, v)
            R["H41"][v] = contrast(e, c, day, 4, PRIMARY_C)
            R["H51"][v] = contrast(lc4, np.where(brk, c, -1), day, 4, PRIMARY_C)
            cp = P[v].astype(np.int64)
            R["H42"][v] = contrast(np.r_[e.astype(np.float32), pe], np.r_[c, np.where(cp >= 0, cp + 4, -1)], np.r_[day.astype(np.int32), pday], 8,
                                   PRIMARY_C + [-1, 0, 0, 1])
            R["H42"][v]["zone_delta"] = R["H41"][v]["est"]
            R["H42"][v]["placebo_delta"] = float(R["H42"][v]["means"][4] - R["H42"][v]["means"][7]) if R["H42"][v]["means"] else None
        R["H52"] = {}
        for k, m in KM:
            zk = outcome(z, k, m)
            R["H52"][f"{k}_{m}"] = contrast(zk["e"].to_numpy(), cell4(zk, "F-a1"), zk["day"].to_numpy(), 4, PRIMARY_C)
            R["H52"][f"{k}_{m}"]["hold_rate"] = float(zk["y"].mean())
            R["H52"][f"{k}_{m}"]["excess"] = float(zk["e"].mean())
            del zk
        lens = []
        for g in GROUPS:
            for al, nm in ((1, "aligned"), (0, "opposed")):
                for ps in (1, 0):
                    col = "aligned1" if al else "opposed1"
                    s = zz.filter((pl.col(f"g_{g}") == 1) & (pl.col(col) == 1) & (pl.col("F-a1_pers") == ps) & pl.col("y").is_not_null())
                    lens.append({"group": g, "context": nm, "persistent": ps, "n": s.height,
                                 "hold": float(s["y"].mean()) if s.height else None, "p0": float(s["p0"].mean()) if s.height else None,
                                 "excess": float(s["e"].mean()) if s.height else None,
                                 "c4_med": float(np.nanmedian(s.filter(pl.col("y") == 0)["c4"].to_numpy())) if s.height else None})
        R["lens"] = lens
        R["by_group"] = {g: {"n": int(zz.filter(pl.col(f"g_{g}") == 1)["y"].is_not_null().sum()),
                             "hold": float(zz.filter(pl.col(f"g_{g}") == 1)["y"].mean()),
                             "excess": float(zz.filter(pl.col(f"g_{g}") == 1)["e"].mean())} for g in GROUPS}
        _merge_effects(seg, R)
        print(seg, "cells done", flush=True)
        return
    if part == "logit":
        Z = load_np(seg, LOGIT_COLS + ["code_1.0_1.0"])
        gc.collect()
        fin = lambda c: np.isfinite(Z[c])  # noqa: E731
        R["H43"] = {}
        for dname, dc in (("D1", "dir1"), ("D2", "dir2"), ("D3", "dir3"), ("D4", "dir4")):
            d = Z[dc]
            if dname == "D1":
                msk = fin("dir1")
                terms = {"aligned": Z["aligned1"], "neutral": Z["neutral1f"]}
            else:
                msk = fin(dc) & (d != 0)
                terms = {"aligned": (d > 0).astype(float)}
            R["H43"][dname] = logit_effect_np(Z, msk, terms)
            R["H43"][dname]["share_aligned"] = float(np.mean(d[np.isfinite(d)] > 0)) if np.isfinite(d).any() else None
        R["H44"] = logit_effect_np(Z, fin("u"), {"u": Z["u"]})
        R["H45"] = {}
        for cov in ("volratio", "volstate", "fund_side", "oi24_z", "oi_flush", "speed"):
            R["H45"][cov] = logit_effect_np(Z, fin(cov), {cov: Z[cov]})
        R["H46"] = logit_effect_np(Z, fin("A1h"), {"A1h": Z["A1h"]})
        R["H47"] = {}
        for v in VAR:
            ps = Z[f"{v}_pers"]
            R["H47"][v] = logit_effect_np(Z, fin("A1h") & np.isfinite(ps), {"A1h": Z["A1h"], "pers": ps, "pers_x_A1h": ps * Z["A1h"]})
        _merge_effects(seg, R)
        print(seg, "logit done", flush=True)


def logit_effect_np(Z: dict, msk: np.ndarray, terms: dict[str, np.ndarray]) -> dict:
    """logit_effect on numpy arrays with a row mask (no frame copies)."""
    from scipy.linalg import qr

    names = ["const"] + [f"g_{g}" for g in GROUPS] + ["side"] + list(terms)
    ok = msk & np.isfinite(Z["y"]) & np.isfinite(Z["p0"])
    for t in terms.values():
        ok &= np.isfinite(t)
    n = int(ok.sum())
    X = np.empty((n, len(names)))
    X[:, 0] = 1.0
    for j, g in enumerate(GROUPS):
        X[:, 1 + j] = Z[f"g_{g}"][ok]
    X[:, 1 + len(GROUPS)] = Z["side"][ok]
    for j, t in enumerate(terms.values()):
        X[:, 2 + len(GROUPS) + j] = t[ok]
    off = special.logit(np.clip(Z["p0"][ok], 1e-6, 1 - 1e-6))
    day = Z["day"][ok]
    keep = X.std(0) > 0
    keep[0] = True
    idx = np.flatnonzero(keep)
    sc = np.maximum(np.abs(X[:, idx]).max(0), 1e-12)
    _, Rq, piv = qr(X[:, idx] / sc, mode="economic", pivoting=True)
    dep = idx[piv[np.abs(np.diag(Rq)) < 1e-8 * abs(Rq[0, 0])]]
    keep[dep] = False
    params, bse = logit_cluster(X[:, keep], Z["y"][ok], off, day)
    nm = [nme for nme, kp in zip(names, keep) if kp]
    out = {"n": n, "n_days": int(len(np.unique(day))), "not_identified": [nme for nme, kp in zip(names, keep) if not kp]}
    for k in terms:
        if k in nm:
            i = nm.index(k)
            b, se = float(params[i]), float(bse[i])
            out[k] = {"beta": b, "se": se, "z": b / se, "p_lt0": float(stats.norm.cdf(b / se)), "p_gt0": float(stats.norm.sf(b / se)),
                      "p_two": float(2 * stats.norm.sf(abs(b / se)))}
    return out


# ====================================================================================================== predictive models
def fit_logit_offset(X: np.ndarray, y: np.ndarray, off: np.ndarray, C: float = 1.0) -> np.ndarray:
    """L2 logistic with offset (column 0 = intercept, unpenalised); loss sum logloss + ||b[1:]||^2 / (2C)."""
    X = X.astype(np.float32, copy=False)
    yf = y.astype(np.float32)
    of = off.astype(np.float32)

    def fg(b):
        b32 = b.astype(np.float32)
        z = X @ b32 + of
        ll = float(np.sum(np.logaddexp(0, z) - yf * z))
        r = (special.expit(z) - yf).astype(np.float32)
        g = (X.T @ r).astype(np.float64)
        pen = b.copy()
        pen[0] = 0
        return ll + 0.5 / C * float(pen @ pen), g + pen / C

    b0 = np.zeros(X.shape[1])
    r = optimize.minimize(fg, b0, jac=True, method="L-BFGS-B", options={"maxiter": 500})
    return r.x


def predict_logit_offset(X, b, off):
    return special.expit(X.astype(np.float32) @ b.astype(np.float32) + off.astype(np.float32)).astype(np.float64)


M1_CONT = ["u", "P", "A1h", "volratio", "fund_side", "oi24_z", "speed"]


def features(df: pl.DataFrame) -> dict[str, np.ndarray]:
    f = {}
    for g in GROUPS:
        f[f"g_{g}"] = df[f"g_{g}"].to_numpy().astype(float)
    f["side"] = df["side"].to_numpy().astype(float)
    f["conf"] = df["conf"].to_numpy().astype(float)
    f["aligned"] = df["aligned1"].to_numpy()
    f["neutral"] = df["neutral1f"].to_numpy()
    f["u"] = df["u"].to_numpy()
    f["terc_high"] = df["terc_high"].to_numpy()
    f["pers"] = df["F-a1_pers"].to_numpy()
    f["P"] = df["F-a1_p"].to_numpy()
    f["A1h"] = df["A1h"].to_numpy()
    f["volratio"] = df["volratio"].to_numpy()
    f["fund_side"] = df["fund_side"].to_numpy()
    f["oi24_z"] = df["oi24_z"].to_numpy()
    f["oi_flush"] = df["oi_flush"].to_numpy()
    f["speed"] = df["speed"].to_numpy()
    f["w_sig"] = df["w_sig"].to_numpy().astype(float)
    f["abs_szoo"] = np.abs(df["s_zoo"].to_numpy())
    f = {k: np.nan_to_num(v.astype(np.float32), nan=0.0) if k not in ("A1h", "P", "u") else v.astype(np.float32) for k, v in f.items()}
    return f


def m1_matrix(f: dict, mu: dict | None = None, sd: dict | None = None):
    """Standardised continuous terms (training moments), NaN -> 0 after standardisation; interactions on raw flags."""
    cont = {k: f[k] for k in M1_CONT}
    if mu is None:
        mu = {k: float(np.nanmean(v)) for k, v in cont.items()}
        sd = {k: float(np.nanstd(v)) or 1.0 for k, v in cont.items()}
    zc = {k: np.nan_to_num((v - mu[k]) / sd[k], nan=0.0) for k, v in cont.items()}
    cols = [np.ones(len(f["side"]))] + [f[f"g_{g}"] for g in GROUPS] + [f["side"]]     # conf = sum of groups (collinear)
    names = ["const"] + [f"g_{g}" for g in GROUPS] + ["side"]
    b1n = len(cols)
    add = {"aligned": f["aligned"], "neutral": f["neutral"], "terc_high": f["terc_high"], "pers": f["pers"],
           "aligned_x_pers": f["aligned"] * f["pers"], "pers_x_A1h": f["pers"] * zc["A1h"], "aligned_x_terc": f["aligned"] * f["terc_high"],
           "oi_flush": f["oi_flush"]}
    for g in GROUPS:
        add[f"g_{g}_x_aligned"] = f[f"g_{g}"] * f["aligned"]
    add.update(zc)
    for k, v in add.items():
        cols.append(np.nan_to_num(v, nan=0.0))
        names.append(k)
    return np.column_stack(cols).astype(np.float32), names, b1n, mu, sd


def gam_matrix(f: dict, st=None, mu=None, sd=None):
    from sklearn.preprocessing import SplineTransformer

    cont = np.column_stack([np.nan_to_num(f[k], nan=0.0) for k in M1_CONT + ["w_sig"]])
    if st is None:
        st = SplineTransformer(n_knots=5, degree=3, include_bias=False, extrapolation="linear").fit(cont)
    X1, names, b1n, mu, sd = m1_matrix(f, mu, sd)
    keep = [i for i, n in enumerate(names) if n not in M1_CONT]
    ks = st.transform(cont[:2]).shape[1]
    out = np.empty((len(cont), len(keep) + ks), np.float32)        # preallocated; spline basis filled in chunks (600 MB cap)
    out[:, :len(keep)] = X1[:, keep]
    del X1
    for a in range(0, len(cont), 50_000):
        out[a:a + 50_000, len(keep):] = st.transform(cont[a:a + 50_000])
    return out, (st, mu, sd)


def months() -> list[int]:
    out = []
    for y in range(2022, 2027):
        for mo in range(1, 13):
            t = E._ms(y, mo)
            if t < CUT:
                out.append(t)
    return out


def _add_month(t: int) -> int:
    d = datetime.fromtimestamp(t / 1000, UTC)
    y, m = (d.year + (d.month // 12), d.month % 12 + 1)
    return E._ms(y, m)


class _S:
    def __init__(self, a):
        self.a = a

    def to_numpy(self):
        return self.a


class NpFrame:
    """Minimal column store with the few frame methods the walk-forward code uses (no polars arena; 600 MB cap)."""

    def __init__(self, d: dict[str, np.ndarray]):
        self.d = d

    def __getitem__(self, c):
        return _S(self.d[c])

    @property
    def height(self) -> int:
        return len(next(iter(self.d.values())))

    @property
    def columns(self) -> list[str]:
        return list(self.d)

    def select(self, *cols):
        cols = cols[0] if len(cols) == 1 and isinstance(cols[0], list) else cols
        return NpFrame({c: self.d[c] for c in cols})

    def to_polars(self) -> pl.DataFrame:
        return pl.DataFrame(self.d)


WF_COLS = ["sym", "ts", "origin_ms", "touch_ms", "side", "s", "w_sig", "conf", "s_zoo", "A1h", "F-a1_p", "F-a1_pers", "volratio", "fund_z",
           "oi24_z", "oi1_z", "mv4", "over4", "tres", "mtm24", "fill", "qv15", "code_1.0_1.0"] + [f"g_{g}" for g in GROUPS]


WF_DIR = F.OUT / "cache" / "wf"


def wf_frame() -> NpFrame:
    """Memory-mapped walk-forward frame (built once by `wfcache` in its own process; file-backed pages keep the
    analysis processes under the 600 MB cap)."""
    if not (WF_DIR / "done").exists():
        raise FileNotFoundError("run: s4_analyse wfcache")
    names = json.loads((WF_DIR / "done").read_text(encoding="utf-8"))
    d = {c: np.load(WF_DIR / f"{c}.npy", mmap_mode="r", allow_pickle=False) for c in names}
    syms = np.array(json.loads((WF_DIR / "syms.json").read_text(encoding="utf-8")), dtype=object)
    d["sym"] = syms[np.asarray(d.pop("sym_code"))]
    d["seg"] = np.array(["train_only", "is", "ho"])[np.asarray(d.pop("seg_code"))]
    return NpFrame(d)


def build_wf_cache() -> None:
    W = _wf_frame_build().d
    WF_DIR.mkdir(parents=True, exist_ok=True)
    syms = sorted(set(W["sym"].tolist()))
    W["sym_code"] = np.searchsorted(np.array(syms, dtype=object), W.pop("sym")).astype(np.int8)
    seg = W.pop("seg")
    W["seg_code"] = np.where(seg == "is", 1, np.where(seg == "ho", 2, 0)).astype(np.int8)
    for c, v in W.items():
        np.save(WF_DIR / f"{c}.npy", np.ascontiguousarray(v), allow_pickle=False)
    (WF_DIR / "syms.json").write_text(json.dumps(syms), encoding="utf-8")
    (WF_DIR / "done").write_text(json.dumps(list(W)), encoding="utf-8")
    print("wf cache", len(W["y"]), flush=True)


def _wf_frame_build() -> NpFrame:
    """Zone events with a resolved (1, 1) outcome and flow / signal present, IS (incl. 2021 training-only rows) + HO,
    sorted by (origin, symbol, side, ts) - deterministic, so separate processes line up row by row."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    parts = []
    for seg in ("is", "ho"):
        pa.set_memory_pool(pa.system_memory_pool())          # mimalloc keeps freed pages reserved (600 MB cap)
        t = pq.read_table(CACHE / f"{seg}_zone.parquet", columns=WF_COLS, use_threads=False)
        A = {c: t.column(c).to_numpy(zero_copy_only=False) for c in WF_COLS}
        del t
        A["seg"] = np.where(A["origin_ms"] >= IS_START, "is", "train_only") if seg == "is" else np.full(len(A["ts"]), "ho")
        parts.append(A)
    pa.default_memory_pool().release_unused()
    W = {c: np.concatenate([p[c] for p in parts]) for c in parts[0]}
    del parts
    code = W["code_1.0_1.0"]
    W["y"] = np.where(code == E.HOLD, 1.0, np.where(code == E.BREAK, 0.0, np.nan))
    ok = np.isfinite(W["y"]) & np.isfinite(W["A1h"]) & np.isfinite(W["F-a1_p"]) & np.isfinite(W["s_zoo"])
    syms = np.unique(W["sym"])
    sc = np.searchsorted(syms, W["sym"])
    order = np.lexsort((W["ts"], W["side"], sc, W["origin_ms"]))
    order = order[ok[order]]
    for c in list(W):
        W[c] = W[c][order]
    del order, ok, sc
    gc.collect()
    side = W["side"].astype(np.float64)
    w = W["w_sig"].astype(np.float64)
    sz = W["s_zoo"].astype(np.float64)
    q33, q67 = _TERC if _TERC is not None else terciles()
    W["p0"] = (w + 1.0) / (w + 2.0)
    W["day"] = W["origin_ms"] // DAY_MS
    neutral = np.abs(sz) < 0.10
    W["aligned1"] = ((np.sign(sz) * side > 0) & ~neutral).astype(float)
    W["neutral1f"] = neutral.astype(float)
    W["u"] = side * sz
    W["terc_high"] = (np.abs(sz) >= q67).astype(float)
    W["fund_side"] = side * W["fund_z"].astype(np.float64)
    oi1 = W["oi1_z"].astype(np.float64)
    W["oi_flush"] = np.where(np.isfinite(oi1), (oi1 < -2).astype(float), np.nan)
    W["speed"] = side * W["mv4"].astype(np.float64) / (2 * W["s"].astype(np.float64))
    for c in ("fund_z", "oi1_z", "mv4"):
        del W[c]
    for c, v in list(W.items()):
        if v.dtype == np.float64 and c not in ("y", "p0"):
            W[c] = v.astype(np.float32)
    gc.collect()
    return NpFrame(W)


def wf_splits(t: np.ndarray, seg: np.ndarray):
    """Yields (name, train idx, test idx, test-month start) for the monthly IS folds and the holdout fold (generator:
    the index arrays are not all held at once)."""
    for m0 in months():
        m1 = min(_add_month(m0), CUT)
        tr = np.flatnonzero(t + 2 * DAY_MS <= m0)
        te = np.flatnonzero((t >= m0) & (t < m1) & (seg == "is"))
        if len(te) and len(tr) > 2000:
            yield (datetime.fromtimestamp(m0 / 1000, UTC).strftime("%Y-%m"), tr, te, m0)
    tr = np.flatnonzero((t + 2 * DAY_MS <= CUT) & (seg != "ho"))
    te = np.flatnonzero(seg == "ho")
    yield ("holdout", tr, te, CUT)


def _inner(t: np.ndarray, tr: np.ndarray, m0: int):
    """Last 3 months of the training window as the inner block; fit rows purged 48 h before it."""
    vs = m0 - 91 * DAY_MS
    val = tr[t[tr] >= vs]
    fit = tr[t[tr] + 2 * DAY_MS <= vs]
    return fit, val


def wf(which: str) -> None:
    PRED.mkdir(parents=True, exist_ok=True)
    df = wf_frame()
    t = df["origin_ms"].to_numpy()
    seg = df["seg"].to_numpy()
    y = df["y"].to_numpy()
    p0 = df["p0"].to_numpy()
    off = special.logit(np.clip(p0, 1e-6, 1 - 1e-6))
    f = features(df)
    key = df.select("sym", "ts", "side", "origin_ms", "seg", "day", "y", "p0")
    preds = {}
    if which == "lin":
        preds = {k: np.full(df.height, np.nan) for k in ("B0", "B1", "M1", "M2")}
        preds["B0"] = p0.copy()
        for name, tr, te, m0 in wf_splits(t, seg):
            X1, names, b1n, mu, sd = m1_matrix({k: v[tr] for k, v in f.items()})
            Xt, *_ = m1_matrix({k: v[te] for k, v in f.items()}, mu, sd)
            bb1 = fit_logit_offset(X1[:, :b1n], y[tr], off[tr])
            preds["B1"][te] = predict_logit_offset(Xt[:, :b1n], bb1, off[te])
            bm1 = fit_logit_offset(X1, y[tr], off[tr])
            preds["M1"][te] = predict_logit_offset(Xt, bm1, off[te])
            del X1, Xt
            G1, (stf, gmu, gsd) = gam_matrix({k: v[tr] for k, v in f.items()})
            Gt, _ = gam_matrix({k: v[te] for k, v in f.items()}, stf, gmu, gsd)
            bg = fit_logit_offset(G1, y[tr], off[tr])
            preds["M2"][te] = predict_logit_offset(Gt, bg, off[te])
            if name == "holdout":
                (RES / "m1_coef_holdoutfit.json").write_text(json.dumps(dict(zip(names, bm1.tolist())), indent=1), encoding="utf-8")
            del G1, Gt
            gc.collect()
            print(which, name, len(tr), len(te), flush=True)
    elif which == "gbm":
        import lightgbm as lgb

        preds = {k: np.full(df.height, np.nan) for k in ("M3", "M4")}
        fn = [f"g_{g}" for g in GROUPS] + ["side", "conf", "aligned", "neutral", "u", "abs_szoo", "P", "pers", "A1h", "volratio",
                                            "fund_side", "oi24_z", "oi_flush", "speed", "w_sig"]
        Xa = np.column_stack([np.nan_to_num(f[k], nan=0.0) for k in fn]).astype(np.float32)
        params = {"objective": "binary", "max_depth": 2, "num_leaves": 4, "learning_rate": 0.03, "min_child_samples": 500,
                  "verbose": -1, "num_threads": 1, "seed": 20261222}
        best_iters = {}
        from sklearn.isotonic import IsotonicRegression

        for name, tr, te, m0 in wf_splits(t, seg):
            fit, val = _inner(t, tr, m0)
            dtr = lgb.Dataset(Xa[fit], y[fit], init_score=off[fit], feature_name=fn, free_raw_data=True)
            dva = lgb.Dataset(Xa[val], y[val], init_score=off[val], reference=dtr)
            bst = lgb.train(params, dtr, num_boost_round=300, valid_sets=[dva], callbacks=[lgb.early_stopping(30, verbose=False)])
            bi = bst.best_iteration or 300
            best_iters[name] = bi
            pt = special.expit(bst.predict(Xa[te], num_iteration=bi, raw_score=True) + off[te])
            pv = special.expit(bst.predict(Xa[val], num_iteration=bi, raw_score=True) + off[val])
            preds["M3"][te] = pt
            iso = IsotonicRegression(out_of_bounds="clip", y_min=1e-4, y_max=1 - 1e-4).fit(pv, y[val])
            preds["M4"][te] = iso.predict(pt)
            if name == "holdout":
                imp = dict(zip(fn, bst.feature_importance("gain").tolist()))
                (RES / "m3_importance_holdoutfit.json").write_text(json.dumps({"gain": imp, "best_iter": bi}, indent=1), encoding="utf-8")
            del dtr, dva, bst
            gc.collect()
            print(which, name, len(fit), len(val), len(te), bi, flush=True)
        (RES / "m3_best_iters.json").write_text(json.dumps(best_iters), encoding="utf-8")
    elif which == "ord":
        yo = np.where(y == 1, 0, np.where(df["over4"].to_numpy() >= 2, 2, 1)).astype(np.int64)
        okb = np.isfinite(df["over4"].to_numpy()) | (y == 1)
        preds = {f"{mdl}_c{j}": np.full(df.height, np.nan) for mdl in ("Obase", "O1") for j in range(3)}
        key.d["yo"] = yo
        for name, tr, te, m0 in wf_splits(t, seg):
            tr = tr[okb[tr]]
            X1, names, b1n, mu, sd = m1_matrix({k: v[tr] for k, v in f.items()})
            Xt, *_ = m1_matrix({k: v[te] for k, v in f.items()}, mu, sd)
            main = [i for i, n in enumerate(names) if n != "const" and "_x_" not in n]
            base = list(range(1, b1n))
            lp = off[:, None]
            for mdl, cols in (("Obase", base), ("O1", main)):
                A = np.column_stack([X1[:, cols], lp[tr]]).astype(np.float64)
                At = np.column_stack([Xt[:, cols], lp[te]]).astype(np.float64)
                sc = A.std(0)
                sc[sc == 0] = 1
                mu_ = A.mean(0)
                th = fit_ordered((A - mu_) / sc, yo[tr])
                P = predict_ordered((At - mu_) / sc, th)
                for j in range(3):
                    preds[f"{mdl}_c{j}"][te] = P[:, j]
            del X1, Xt
            gc.collect()
            print(which, name, len(tr), len(te), flush=True)
    out = key.to_polars().with_columns([pl.Series(k, v) for k, v in preds.items()])
    out.write_parquet(PRED / f"wf_{which}.parquet")


def fit_ordered(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Ordered logit, 3 classes: P(Y <= j) = sigma(theta_j - X b); theta_1 = theta_0 + exp(d). Analytic gradient, L-BFGS."""
    p = X.shape[1]

    def fg(par):
        b, t0, dl = par[:p], par[p], par[p + 1]
        t1 = t0 + math.exp(dl)
        eta = X @ b
        c0, c1 = t0 - eta, t1 - eta
        F0, F1 = special.expit(c0), special.expit(c1)
        f0, f1 = F0 * (1 - F0), F1 * (1 - F1)
        mid = np.maximum(F1 - F0, 1e-12)
        ll = np.where(y == 0, np.log(np.maximum(F0, 1e-12)), np.where(y == 2, np.log(np.maximum(1 - F1, 1e-12)), np.log(mid)))
        g0 = np.where(y == 0, 1 - F0, np.where(y == 1, -f0 / mid, 0.0))
        g1 = np.where(y == 2, -F1, np.where(y == 1, f1 / mid, 0.0))
        gb = -(X.T @ (g0 + g1))
        gt0 = (g0 + g1).sum()
        gd = math.exp(dl) * g1.sum()
        reg = 1e-6
        return -ll.sum() + reg * (b @ b), -np.r_[gb, gt0, gd] + np.r_[2 * reg * b, 0, 0]

    x0 = np.r_[np.zeros(p), special.logit(max(np.mean(y == 0), 1e-3)), math.log(1.0)]
    r = optimize.minimize(fg, x0, jac=True, method="L-BFGS-B", options={"maxiter": 500})
    return r.x


def predict_ordered(X: np.ndarray, par: np.ndarray) -> np.ndarray:
    p = X.shape[1]
    b, t0, dl = par[:p], par[p], par[p + 1]
    eta = X @ b
    F0, F1 = special.expit(t0 - eta), special.expit(t0 + math.exp(dl) - eta)
    return np.column_stack([F0, F1 - F0, 1 - F1])


# ====================================================================================================== prediction tests
def _ll(p, y):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def daily_dm(d: np.ndarray, day: np.ndarray) -> dict:
    ok = np.isfinite(d)
    ud, inv = np.unique(day[ok], return_inverse=True)
    dm = np.bincount(inv, weights=d[ok]) / np.bincount(inv)
    r = H.diebold_mariano(dm)
    r["n_events"] = int(ok.sum())
    r["mean_event"] = float(np.mean(d[ok])) if ok.any() else None
    return r


def predict_tests() -> dict:
    lin = pl.read_parquet(PRED / "wf_lin.parquet")
    gbm = pl.read_parquet(PRED / "wf_gbm.parquet").select("M3", "M4")
    df = pl.concat([lin, gbm], how="horizontal")
    grp = wf_frame().select([f"g_{g}" for g in GROUPS]).to_polars()
    df = pl.concat([df, grp], how="horizontal")
    out = {}
    for seg in ("is", "ho"):
        s = df.filter((pl.col("seg") == seg) & pl.col("B1").is_not_nan())
        y = s["y"].to_numpy()
        day = s["day"].to_numpy()
        llb1 = _ll(s["B1"].to_numpy(), y)
        llb0 = _ll(s["B0"].to_numpy(), y)
        R = {"n": s.height, "logloss": {m: float(np.mean(_ll(s[m].to_numpy(), y))) for m in ("B0", "B1", "M1", "M2", "M3", "M4")}}
        R["B1_vs_B0"] = daily_dm(llb0 - llb1, day)
        R["H48"] = {m: daily_dm(llb1 - _ll(s[m].to_numpy(), y), day) for m in ("M1", "M2", "M3", "M4")}
        R["reliability"] = {m: H.reliability(s[m].to_numpy(), y) for m in ("B1", "M1", "M3", "M4")}
        R["H49"] = {}
        llm1 = _ll(s["M1"].to_numpy(), y)
        for g in GROUPS:
            sel = s[f"g_{g}"].to_numpy() == 1
            R["H49"][g] = daily_dm(np.where(sel, llb1 - llm1, np.nan), day)
        out[seg] = R
    o = pl.read_parquet(PRED / "wf_ord.parquet")
    for seg in ("is", "ho"):
        s = o.filter((pl.col("seg") == seg) & pl.col("O1_c0").is_not_nan())
        yo = s["yo"].to_numpy()
        obs = np.column_stack([(yo <= 0), (yo <= 1)]).astype(float)

        def rps(m):
            c0 = s[f"{m}_c0"].to_numpy()
            c1 = c0 + s[f"{m}_c1"].to_numpy()
            return (c0 - obs[:, 0]) ** 2 + (c1 - obs[:, 1]) ** 2

        out[seg]["H50"] = daily_dm(rps("Obase") - rps("O1"), s["day"].to_numpy())
        out[seg]["H50"]["class_shares"] = np.bincount(yo, minlength=3).tolist()
    (RES / "predict.json").write_text(json.dumps(_j(out), indent=1), encoding="utf-8")
    return out


# ====================================================================================================== flow-state validity
def flowscore() -> dict:
    """Per-bar log-score differential vs AR-t, pooled across symbols per bar time (mean), then daily means; one symbol
    at a time into a global bar grid (600 MB cap)."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    pa.set_memory_pool(pa.system_memory_pool())
    info = {}
    g0, g1 = F.ms(datetime(2021, 1, 1, tzinfo=UTC)), F.ms(datetime(2027, 1, 1, tzinfo=UTC))
    nb = (g1 - g0) // F.BAR_MS
    acc = {seg: {v: (np.zeros(nb), np.zeros(nb)) for v in VAR} for seg in ("is", "ho")}
    tot = {seg: {v: [0.0, 0] for v in VAR} for seg in ("is", "ho")}
    for sym in D.CRYPTO:
        cols = ["bar_ms", "fold", "in_fit"] + [f"{v}_ls" for v in VAR + ("AR-t",)]
        t = pq.read_table(F.FITS / f"{sym}.parquet", columns=cols, use_threads=False)
        A = {c: t.column(c).to_numpy(zero_copy_only=False) for c in cols}
        del t
        keep = ~A["in_fit"].astype(bool)
        bi = ((A["bar_ms"][keep] - g0) // F.BAR_MS).astype(np.int64)
        fo = A["fold"][keep]
        base = A["AR-t_ls"][keep].astype(np.float64)
        for v in VAR:
            d = A[f"{v}_ls"][keep].astype(np.float64) - base
            for seg, m in (("is", fo != "holdout"), ("ho", fo == "holdout")):
                ok = m & np.isfinite(d)
                np.add.at(acc[seg][v][0], bi[ok], d[ok])
                np.add.at(acc[seg][v][1], bi[ok], 1.0)
                tot[seg][v][0] += float(d[ok].sum())
                tot[seg][v][1] += int(ok.sum())
        del A
        gc.collect()
        info[sym] = json.loads((F.FITS / f"{sym}.json").read_text(encoding="utf-8"))
    out = {}
    bar_day = (g0 + np.arange(nb) * F.BAR_MS) // DAY_MS
    for seg in ("is", "ho"):
        R = {}
        for v in VAR:
            sm_, ct = acc[seg][v]
            okb = ct > 0
            pb = sm_[okb] / ct[okb]
            ud, inv = np.unique(bar_day[okb], return_inverse=True)
            dd = np.bincount(inv, weights=pb) / np.bincount(inv)
            R[v] = H.diebold_mariano(dd)
            R[v]["mean_bar"] = tot[seg][v][0] / max(tot[seg][v][1], 1)
            R[v]["n_bars"] = tot[seg][v][1]
        out[seg] = R
    # H-54 identification card
    ident = {"is": {}, "ho": {}}
    for seg in ("is", "ho"):
        acc = {v: [] for v in ("F-a1", "F-a2", "F-b")}
        bnd, rg, nuf, conv = [], [], [], []
        for s, inf in info.items():
            for fo in inf["folds"]:
                if "models" not in fo or ((fo["fold"] == "holdout") != (seg == "ho")):
                    continue
                for v in acc:
                    mm = fo["models"].get(v, {})
                    if "phi" in mm:
                        ph = mm["phi"]
                        dur = mm["durations"][-1]
                        acc[v].append({"sym": s, "fold": fo["fold"], "dphi": ph[-1] - ph[0], "phi": ph, "dur_pers": dur,
                                       "ok": (ph[-1] - ph[0] >= 0.10) and dur >= 4})
                        if mm.get("restart_gain_first") is not None:
                            rg.append(mm["restart_gain_first"] > 1.0)
                        if v == "F-a1":
                            nuf.append(bool(mm.get("nu_at_floor")))
                            conv.append(bool(mm.get("converged")))
                c1 = fo["models"].get("F-c1", {})
                if "params" in c1:
                    bnd.append(not c1.get("boundary_phi", True))
        R = {v: {"share_ok": float(np.mean([a["ok"] for a in L])) if L else None, "n": len(L),
                 "dphi_median": float(np.median([a["dphi"] for a in L])) if L else None,
                 "dur_pers_median": float(np.median([a["dur_pers"] for a in L])) if L else None,
                 "phi_lo_median": float(np.median([a["phi"][0] for a in L])) if L else None,
                 "phi_hi_median": float(np.median([a["phi"][-1] for a in L])) if L else None} for v, L in acc.items()}
        R["F-c1_off_boundary_share"] = float(np.mean(bnd)) if bnd else None
        R["restart_gain_gt1_share"] = float(np.mean(rg)) if rg else None
        R["F-a1_nu_floor_share"] = float(np.mean(nuf)) if nuf else None
        R["F-a1_converged_share"] = float(np.mean(conv)) if conv else None
        ident[seg] = R
    out["H54"] = ident
    # input card summary (x~ of each training window)
    cards = []
    for s, inf in info.items():
        for fo in inf["folds"]:
            if "card" in fo:
                c = fo["card"]
                cards.append({"sym": s, "fold": fo["fold"], **{k: c.get(k) for k in ("adf_p", "kpss_p", "lb_p", "lb2_p", "arch_p", "jb_p", "skew",
                                                                                    "exkurt", "hill_alpha")}})
    out["cards"] = cards
    (RES / "flowscore.json").write_text(json.dumps(_j(out), indent=1), encoding="utf-8")
    return out


def concord() -> dict:
    from ai_trader.storage.lake import Lake

    lk = Lake()
    lk.con.execute("SET memory_limit = '250MB'")
    lk.con.execute("SET threads = 1")
    start, end = datetime(2026, 11, 7, tzinfo=UTC), datetime(2026, 12, 19, tzinfo=UTC)
    out = {}
    for s in D.CRYPTO:
        f = lk.read_asof("flow_1m", datetime(2026, 12, 22, tzinfo=UTC), symbols=[s], start=start, end=end, filters={"category": "linear"},
                         columns=["symbol", "event_ts", "buy_notional", "sell_notional"])
        if not f.height:
            out[s] = {"n": 0}
            continue
        f = (f.with_columns((pl.col("event_ts").dt.epoch("ms") // F.BAR_MS * F.BAR_MS).alias("bar_ms"))
             .group_by("bar_ms").agg(pl.col("buy_notional").cast(pl.Float64).sum().alias("b"), pl.col("sell_notional").cast(pl.Float64).sum().alias("se"),
                                     pl.len().alias("n")).filter(pl.col("n") >= 10)
             .with_columns(((pl.col("b") - pl.col("se")) / (pl.col("b") + pl.col("se"))).alias("xb")))
        bn = pl.read_parquet(F.FLOW / f"{s}.parquet", columns=["bar_ms", "x"])
        j = f.join(bn, on="bar_ms", how="inner").drop_nulls().filter(pl.col("x").is_not_nan() & pl.col("xb").is_not_nan())
        out[s] = {"n": j.height, "corr": float(np.corrcoef(j["x"].to_numpy(), j["xb"].to_numpy())[0, 1]) if j.height > 30 else None}
        print(s, out[s], flush=True)
    cs = [v["corr"] for v in out.values() if v.get("corr") is not None]
    out["median_corr"] = float(np.median(cs)) if cs else None
    (RES / "concord.json").write_text(json.dumps(_j(out), indent=1), encoding="utf-8")
    return out


# ====================================================================================================== strategy
COST = {"maker": 2.0, "taker": 5.5, "slip": 1.0}


def trades(df: pl.DataFrame, p: np.ndarray, tau: float, mode: str, pessimistic: bool = False) -> pl.DataFrame:
    """Sequential per symbol (one open position), entries at the touch, exits at the (1,1) barrier resolution."""
    out = []
    tm_all = df["touch_ms"].to_numpy()
    sym_all = df["sym"].to_numpy()
    for sym in sorted(set(sym_all.tolist())):
        idx = np.flatnonzero(sym_all == sym)
        order = idx[np.argsort(tm_all[idx], kind="stable")]
        s = df[order]
        ps = p[order]
        tm = s["touch_ms"].to_numpy()
        code = s["code_1.0_1.0"].to_numpy()
        tres = s["tres"].to_numpy()
        w = s["w_sig"].to_numpy().astype(float)
        sg = s["s"].to_numpy().astype(float)
        p0 = s["p0"].to_numpy()
        mtm = s["mtm24"].to_numpy().astype(float)
        fill = s["fill"].to_numpy()
        busy = -1
        for i in range(len(tm)):
            if tm[i] < busy or not np.isfinite(ps[i]):
                continue
            edge = ps[i] - p0[i]
            side = "fade" if edge > tau else ("follow" if edge < -tau else None)
            if side is None or (mode != "both" and side != mode):
                continue
            c = code[i]
            if c in (E.CENS_TOUCHMIN, E.CENS_GAP, E.CENS_NOTOUCH):
                continue
            if side == "fade" and pessimistic and not fill[i]:
                continue
            k, m = 1.0, 1.0
            if side == "fade":
                risk = (w[i] + m) * sg[i]                                   # log units
                entry_bp = COST["maker"]
                if c == E.HOLD:
                    g, exit_bp = k * sg[i] / risk, COST["maker"]
                elif c in (E.BREAK, E.CENS_SAME):
                    g, exit_bp = -1.0, COST["taker"] + COST["slip"]
                else:
                    g, exit_bp = -mtm[i] * sg[i] / risk, COST["taker"] + COST["slip"]
            else:
                risk = k * sg[i]
                entry_bp = COST["taker"] + COST["slip"]
                if c == E.BREAK:
                    g, exit_bp = (w[i] + m) * sg[i] / risk, COST["maker"]
                elif c in (E.HOLD, E.CENS_SAME):
                    g, exit_bp = -1.0, COST["taker"] + COST["slip"]
                else:
                    g, exit_bp = mtm[i] * sg[i] / risk, COST["taker"] + COST["slip"]
            cost_r = (entry_bp + exit_bp) * 1e-4 / risk
            dur = (tres[i] if tres[i] >= 0 else 1440) * 60_000
            busy = tm[i] + dur + 60_000
            out.append({"sym": sym, "touch_ms": int(tm[i]), "side": side, "gross": g, "net": g - cost_r, "cost_r": cost_r, "risk_bp": risk * 1e4,
                        "edge": edge})
    return pl.DataFrame(out) if out else pl.DataFrame(schema={"sym": pl.Utf8, "touch_ms": pl.Int64, "side": pl.Utf8, "gross": pl.Float64,
                                                             "net": pl.Float64, "cost_r": pl.Float64, "risk_bp": pl.Float64, "edge": pl.Float64})


def strategy(gate_passed: bool) -> dict:
    lin = pl.read_parquet(PRED / "wf_lin.parquet")
    gbm = pl.read_parquet(PRED / "wf_gbm.parquet").select("M3", "M4")
    pr = pl.concat([lin, gbm], how="horizontal")
    base = wf_frame().select("touch_ms", "code_1.0_1.0", "tres", "w_sig", "s", "mtm24", "fill", "qv15").to_polars()
    df = pl.concat([pr, base], how="horizontal")
    isd = df.filter(pl.col("seg") == "is")
    lls = {m: float(np.nanmean(_ll(isd[m].to_numpy(), isd["y"].to_numpy()))) for m in ("M1", "M2", "M3", "M4")}
    mstar = min(lls, key=lls.get)
    out = {"M_star": mstar, "is_logloss": lls, "gate_passed": gate_passed, "variants": {}}
    srs = {}
    for tau in (0.02, 0.05):
        for mode in ("fade", "follow", "both"):
            vid = f"tau{tau}_{mode}"
            R = {}
            for seg in ("is", "ho"):
                s = df.filter(pl.col("seg") == seg)
                tr = trades(s, s[mstar].to_numpy(), tau, mode)
                trp = trades(s, s[mstar].to_numpy(), tau, mode, pessimistic=True)
                if tr.height:
                    dayk = (tr["touch_ms"].to_numpy() // DAY_MS)
                    bb = H.block_bootstrap_mean(tr["net"].to_numpy(), dayk)
                    dd = tr.with_columns((pl.col("touch_ms") // DAY_MS).alias("d")).group_by("d").agg(pl.col("net").sum()).sort("d")
                    R[seg] = {"n": tr.height, "mean_net": float(tr["net"].mean()), "mean_gross": float(tr["gross"].mean()),
                              "mean_cost_r": float(tr["cost_r"].mean()), "median_risk_bp": float(tr["risk_bp"].median()),
                              "p_le0": bb["p_le0"], "ci95": bb.get("ci95"), "share_fade": float((tr["side"] == "fade").mean()),
                              "sharpe_trade": H.sharpe(tr["net"].to_numpy()),
                              "sharpe_daily_ann": H.sharpe(dd["net"].to_numpy()) * math.sqrt(365) if dd.height > 2 else None,
                              "pess_n": trp.height, "pess_mean_net": float(trp["net"].mean()) if trp.height else None,
                              "p_ge0": float(1 - bb["p_le0"]) if bb.get("p_le0") is not None else None}
                    if seg == "is":
                        srs[vid] = tr["net"].to_numpy()
                else:
                    R[seg] = {"n": 0}
            out["variants"][vid] = R
    # selection on IS mean net R; DSR with N = 63 and the cross-variant SR variance
    cand = {v: r["is"]["mean_net"] for v, r in out["variants"].items() if r["is"].get("n", 0) >= 30}
    sel = max(cand, key=cand.get) if cand else None
    out["selected"] = sel
    if sel:
        sr = [H.sharpe(x) for x in srs.values() if len(x) > 2]
        out["dsr"] = H.dsr(srs[sel], N_S4, float(np.var(sr)) if len(sr) > 1 else 1e-4)
        # capacity (information): 1 % of the median 15m Binance quote volume before the touch
        q = df.filter(pl.col("seg") == "is")["qv15"].to_numpy()
        out["capacity_usd_per_trade_1pct_15m"] = float(np.nanmedian(q) * 0.01)
    (RES / "strategy.json").write_text(json.dumps(_j(out), indent=1), encoding="utf-8")
    return out


# ====================================================================================================== verdicts
def _holm_family(is_p: dict, ho_p: dict, ho_ok: dict, is_contra_p: dict, n_contra: int) -> dict:
    """Registered rule: IS Holm p < 0.05; HO one-sided p < 0.05 (Holm over the IS passers) with the right sign;
    contradicts iff >= n_contra cells have IS Holm p(opposite) < 0.05."""
    hi = H.holm(is_p)
    passers = [k for k, v in hi.items() if v < 0.05]
    hh = H.holm({k: (ho_p[k] if ho_ok.get(k) else 1.0) for k in passers}) if passers else {}
    sup = [k for k, v in hh.items() if v < 0.05]
    hc = H.holm(is_contra_p)
    con = [k for k, v in hc.items() if v < 0.05]
    is_v = "supports" if passers else ("contradicts" if len(con) >= n_contra else "inconclusive")
    hyp = "supports" if sup else ("contradicts" if len(con) >= n_contra else "inconclusive")
    return {"is_verdict": is_v, "verdict": hyp, "is_holm": hi, "is_pass": passers, "ho_holm_passers": hh, "supporting": sup,
            "contra_holm": hc, "contradicting_is": con}


def _p(x) -> float:
    return 1.0 if x is None or not np.isfinite(x) else float(x)


def verdicts() -> dict:
    ef = json.loads((RES / "effects.json").read_text(encoding="utf-8"))
    pr = json.loads((RES / "predict.json").read_text(encoding="utf-8"))
    fs = json.loads((RES / "flowscore.json").read_text(encoding="utf-8"))
    I, O = ef["is"], ef["ho"]
    V = {}
    for hid, key, sgn in (("H-MODX-41", "H41", -1), ("H-MODX-51", "H51", +1)):
        pk, pc = ("p_lt0", "p_gt0") if sgn < 0 else ("p_gt0", "p_lt0")
        V[hid] = _holm_family({v: _p(I[key][v][pk]) for v in VAR}, {v: _p(O[key][v][pk]) for v in VAR},
                              {v: _p(O[key][v]["est"]) * sgn > 0 and np.isfinite(O[key][v]["est"] or np.nan) for v in VAR},
                              {v: _p(I[key][v][pc]) for v in VAR}, 3)
    V["H-MODX-42"] = _holm_family({v: (_p(I["H42"][v]["p_lt0"]) if (I["H41"][v]["est"] or 0) < 0 else 1.0) for v in VAR},
                                  {v: _p(O["H42"][v]["p_lt0"]) for v in VAR}, {v: (O["H42"][v]["est"] or 0) < 0 for v in VAR},
                                  {v: _p(I["H42"][v]["p_gt0"]) for v in VAR}, 3)
    V["H-MODX-43"] = _holm_family({d: I["H43"][d]["aligned"]["p_lt0"] for d in I["H43"]}, {d: O["H43"][d]["aligned"]["p_lt0"] for d in O["H43"]},
                                  {d: O["H43"][d]["aligned"]["beta"] < 0 for d in O["H43"]}, {d: I["H43"][d]["aligned"]["p_gt0"] for d in I["H43"]}, 3)
    V["H-MODX-47"] = _holm_family({v: I["H47"][v]["pers_x_A1h"]["p_lt0"] for v in VAR}, {v: O["H47"][v]["pers_x_A1h"]["p_lt0"] for v in VAR},
                                  {v: O["H47"][v]["pers_x_A1h"]["beta"] < 0 for v in VAR}, {v: I["H47"][v]["pers_x_A1h"]["p_gt0"] for v in VAR}, 3)
    for hid, key, term in (("H-MODX-44", "H44", "u"), ("H-MODX-46", "H46", "A1h")):
        a, b = I[key][term], O[key][term]
        is_v = "supports" if a["p_lt0"] < 0.05 else ("contradicts" if a["p_gt0"] < 0.05 else "inconclusive")
        hyp = "supports" if (a["p_lt0"] < 0.05 and b["beta"] < 0 and b["p_lt0"] < 0.05) else ("contradicts" if a["p_gt0"] < 0.05 else "inconclusive")
        V[hid] = {"is_verdict": is_v, "verdict": hyp, "is": a, "ho": b}
    hp = H.holm({c: I["H45"][c][c]["p_two"] for c in I["H45"] if c in I["H45"][c]})
    sup45 = []
    for c, ph in hp.items():
        if ph < 0.05 and c in O["H45"][c]:
            sg = np.sign(I["H45"][c][c]["beta"])
            b = O["H45"][c][c]
            if np.sign(b["beta"]) == sg and (b["p_lt0"] if sg < 0 else b["p_gt0"]) < 0.05:
                sup45.append(c)
    null45 = all(I["H45"][c][c]["p_two"] >= 0.20 for c in I["H45"] if c in I["H45"][c])
    V["H-MODX-45"] = {"is_verdict": "supports" if any(v < 0.05 for v in hp.values()) else ("contradicts" if null45 else "inconclusive"),
                      "verdict": "supports" if sup45 else ("contradicts" if null45 else "inconclusive"), "is_holm": hp, "supporting": sup45}
    pi, po = pr["is"], pr["ho"]
    V["H-MODX-48"] = _holm_family({m: pi["H48"][m]["p_gt0"] for m in pi["H48"]}, {m: po["H48"][m]["p_gt0"] for m in po["H48"]},
                                  {m: po["H48"][m]["mean"] > 0 for m in po["H48"]}, {m: pi["H48"][m]["p_lt0"] for m in pi["H48"]}, 4)
    V["H-MODX-49"] = _holm_family({g: _p(pi["H49"][g].get("p_gt0")) for g in GROUPS}, {g: _p(po["H49"][g].get("p_gt0")) for g in GROUPS},
                                  {g: (po["H49"][g].get("mean") or 0) > 0 for g in GROUPS}, {g: _p(pi["H49"][g].get("p_lt0")) for g in GROUPS}, 6)
    a, b = pi["H50"], po["H50"]
    V["H-MODX-50"] = {"is_verdict": "supports" if a["p_gt0"] < 0.05 else ("contradicts" if a["p_lt0"] < 0.05 else "inconclusive"),
                      "verdict": "supports" if (a["p_gt0"] < 0.05 and b["mean"] > 0 and b["p_gt0"] < 0.05) else ("contradicts" if a["p_lt0"] < 0.05 else "inconclusive"),
                      "is": a, "ho": b}
    g = I["H52"]
    hp52 = H.holm({k: _p(v["p_lt0"]) for k, v in g.items()})
    hc52 = H.holm({k: _p(v["p_gt0"]) for k, v in g.items()})
    n_neg = sum((v["est"] or 0) < 0 for v in g.values())
    n_pos = sum((v["est"] or 0) > 0 for v in g.values())
    n_sig = sum(v < 0.05 for v in hp52.values())
    n_csig = sum(v < 0.05 for v in hc52.values())
    go = O["H52"]
    ho_neg = sum((v["est"] or 0) < 0 for v in go.values())
    ho_sig = sum(_p(v["p_lt0"]) < 0.05 for v in go.values())
    is_ok = n_neg >= 7 and n_sig >= 5
    contra = n_pos >= 7 and n_csig >= 5
    V["H-MODX-52"] = {"is_verdict": "supports" if is_ok else ("contradicts" if contra else "inconclusive"),
                      "verdict": "supports" if (is_ok and ho_neg >= 7 and ho_sig >= 3) else ("contradicts" if contra else "inconclusive"),
                      "is_neg": n_neg, "is_pos": n_pos, "is_holm_sig": n_sig, "is_holm_contra_sig": n_csig, "ho_neg": ho_neg, "ho_sig": ho_sig,
                      "is_holm": hp52}
    fi, fo = fs["is"], fs["ho"]
    V["H-MODX-53"] = _holm_family({v: _p(fi[v]["p_gt0"]) for v in VAR}, {v: _p(fo[v]["p_gt0"]) for v in VAR},
                                  {v: (fo[v]["mean"] or 0) > 0 for v in VAR}, {v: _p(fi[v]["p_lt0"]) for v in VAR}, 5)
    for seg in ("is", "ho"):
        c = fs["H54"][seg]
        crit = [(c[v]["share_ok"] or 0) >= 0.75 for v in ("F-a1", "F-a2", "F-b")] + [(c["F-c1_off_boundary_share"] or 0) >= 0.5]
        V.setdefault("H-MODX-54", {})[seg] = {"criteria": crit, "verdict": "supports" if all(crit) else ("contradicts" if not any(crit) else "inconclusive")}
    cc = json.loads((RES / "concord.json").read_text(encoding="utf-8")) if (RES / "concord.json").exists() else {}
    mc = cc.get("median_corr")
    V["H-MODX-55"] = {"verdict": "inconclusive" if mc is None else ("supports" if mc >= 0.5 else ("contradicts" if mc < 0.3 else "inconclusive")),
                      "median_corr": mc}
    V["gate_passed"] = V["H-MODX-48"]["is_verdict"] == "supports" or V["H-MODX-41"]["is_verdict"] == "supports"
    (RES / "verdicts.json").write_text(json.dumps(_j(V), indent=1), encoding="utf-8")
    return V


def strategy_verdict(st: dict) -> dict:
    sel = st.get("selected")
    if not sel:
        return {"is_verdict": "inconclusive", "verdict": "inconclusive"}
    r = st["variants"][sel]
    a, b = r["is"], r.get("ho", {"n": 0})
    is_sup = a["mean_net"] > 0 and a["p_le0"] < 0.05 and (st.get("dsr", {}).get("dsr") or 0) >= 0.95
    contra = a["mean_net"] < 0 and a["p_ge0"] < 0.05
    ho_ok = b.get("n", 0) > 0 and b["mean_net"] > 0 and b["p_le0"] < 0.05
    hyp = "supports" if (st["gate_passed"] and is_sup and ho_ok) else ("contradicts" if contra else "inconclusive")
    return {"is_verdict": "supports" if (st["gate_passed"] and is_sup) else ("contradicts" if contra else "inconclusive"), "verdict": hyp}


def record_all() -> None:
    from ai_trader.research.hypotheses import record

    V = json.loads((RES / "verdicts.json").read_text(encoding="utf-8"))
    ef = json.loads((RES / "effects.json").read_text(encoding="utf-8"))
    pr = json.loads((RES / "predict.json").read_text(encoding="utf-8"))
    fs = json.loads((RES / "flowscore.json").read_text(encoding="utf-8"))
    st = json.loads((RES / "strategy.json").read_text(encoding="utf-8"))
    data = "data/research/modx/s4 (events, flowfits, pred, results); SRZ events; Binance 1m taker flow (relx); stage-1 pkl"
    note = "MODX stage 4 (geometry x reflexivity); report research/reports/modx_stage4_2026-12-22.md; N_S4 63"
    src = {"H-MODX-41": ("H41", ef), "H-MODX-42": ("H42", ef), "H-MODX-43": ("H43", ef), "H-MODX-44": ("H44", ef), "H-MODX-45": ("H45", ef),
           "H-MODX-46": ("H46", ef), "H-MODX-47": ("H47", ef), "H-MODX-51": ("H51", ef), "H-MODX-52": ("H52", ef),
           "H-MODX-48": ("H48", pr), "H-MODX-49": ("H49", pr), "H-MODX-50": ("H50", pr), "H-MODX-53": (None, fs)}
    for hid, (key, J) in src.items():
        v = V[hid]
        extra = {k: v[k] for k in v if k not in ("is_verdict", "verdict")}
        for seg, segname in (("is", "llm_in_sample"), ("ho", "clean_holdout")):
            m = {"hypothesis_verdict": v["verdict"], "rule": extra, "stats": (J[seg][key] if key else J[seg])}
            record(hid, segname, v["is_verdict"] if seg == "is" else v["verdict"], _j(m), note=note, data=data)
    for seg, segname in (("is", "llm_in_sample"), ("ho", "clean_holdout")):
        record("H-MODX-54", segname, V["H-MODX-54"][seg]["verdict"], _j({"criteria": V["H-MODX-54"][seg]["criteria"], "card": fs["H54"][seg]}),
               note=note, data=data)
    cc = json.loads((RES / "concord.json").read_text(encoding="utf-8"))
    record("H-MODX-55", "clean_holdout", V["H-MODX-55"]["verdict"], _j(cc), note=note, data=data)
    sv = strategy_verdict(st)
    for seg, segname in (("is", "llm_in_sample"), ("ho", "clean_holdout")):
        record("H-MODX-56", segname, sv["is_verdict"] if seg == "is" else sv["verdict"],
               _j({"hypothesis_verdict": sv["verdict"], "selected": st.get("selected"), "M_star": st.get("M_star"), "gate_passed": st["gate_passed"],
                   "dsr": st.get("dsr"), "variants": {k: r.get(seg) for k, r in st["variants"].items()},
                   "capacity_usd_per_trade_1pct_15m": st.get("capacity_usd_per_trade_1pct_15m")}), note=note, data=data)


if __name__ == "__main__":
    a = sys.argv[1:]
    cmd = a[0] if a else ""
    if cmd == "wfcache":
        build_wf_cache()
    elif cmd == "cache":
        build_cache(a[1], a[2])
    elif cmd == "effects":
        effects(a[1], a[2])
    elif cmd == "wf":
        wf(a[1])
    elif cmd == "predict":
        predict_tests()
    elif cmd == "flowscore":
        flowscore()
    elif cmd == "concord":
        concord()
    elif cmd == "verdicts":
        print(json.dumps({k: (v.get("verdict") if isinstance(v, dict) and "verdict" in v else v) for k, v in verdicts().items()}, indent=1))
    elif cmd == "strategy":
        g = json.loads((RES / "verdicts.json").read_text(encoding="utf-8"))["gate_passed"]
        st = strategy(gate_passed=bool(g))
        print(json.dumps(strategy_verdict(st)))
    elif cmd == "record":
        record_all()
    else:
        print(__doc__)
