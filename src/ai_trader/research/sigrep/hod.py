"""Hour-of-origin profile of the sigma-unit ratio (AUD-HOD-4H, REP-HOD-X; source MRA-SIG-2-HOD, modelrisk.sig).

Origins (modelrisk.sig, imported unchanged):
  1h unit: y = RV24 / (24 sigma_1h^2) at every 1h close (origins_1h, warm 1000 rows), sigma_1h = sigma_risk_next (robust_bc)
  4h unit: y = RV24 / (6 sigma_4h^2) at every 4h close (origins_4h, warm 500 rows), sigma_4h = the 4h frame's
           sigma_risk_next = trend_sleeves.stop_sigma_4h (the trend stop is close x exp(-side x STOP_K x sigma_4h))
  RV24 at origin t = sum of the next 24 squared 1h log returns (bars closing t+1h .. t+24h, no gap).
Origin hour = the UTC hour of the close. b_h = ln(sum y / count) over the origins of hour h (pooled over symbols / days).

Statistics on dense (day, symbol, hour) sum / count cells:
  Wald test of equal b_h (day-clustered, Newey-West lag 2; modelrisk.sig.hod_stat's formula, V = Cov(b));
  spread = max_h b_h - min_h b_h; bootstrap draws spread_b (day moving blocks of 5, x symbols iid when >= 10 symbols);
  bias correction of max - min (premise D-SIGREP-P: a permutation of hour labels within days is NOT a valid null here,
  because origins of one day share 23 of 24 hours of RV and are ordered, so their labels are not exchangeable):
    basic bootstrap: theta draws = 2 spread - spread_b; sc = 2 spread - mean(spread_b);
    p = (1 + #(2 spread - spread_b <= bar)) / (1 + B) (floor 1 / 2001);
    analytic companion: mu0_V = E[max - min] of N(0, V) (Monte Carlo, 4000 draws); z = (b_argmax - b_argmin - mu0_V - bar) / se,
    se from V; normal p (not floored).
  The within-day permutation mu0 is still computed and reported (descriptive only).
"""

from __future__ import annotations

import math

import numpy as np
import polars as pl

from ai_trader.research.sigrep import common as C

BLOCK_DAYS = 5
NW_LAG = 2


def origins(f1: pl.DataFrame, f4: pl.DataFrame | None = None) -> pl.DataFrame:
    """ts (close ms), y, hour. f4 None -> 1h unit; else 4h unit (sigma of the 4h frame at the same close)."""
    from ai_trader.research.modelrisk import sig as S

    o1 = S.origins_1h(f1.select("close_ts", "ret", "sigma_risk_next"))
    if f4 is None:
        return o1.select("ts", pl.col("y_rb").alias("y"), "hour")
    o4 = S.origins_4h(f4.select("close_ts", "sigma_risk_next"), o1)
    return o4.select("ts", pl.col("y_s6").alias("y"), pl.col("t").dt.hour().alias("hour"))


def sparse_cells(o: pl.DataFrame, lo_ms: int, hi_ms: int) -> pl.DataFrame:
    """(day, hour) -> sum y, count for origins with lo <= ts < hi."""
    d = o.filter((pl.col("ts") >= lo_ms) & (pl.col("ts") < hi_ms) & pl.col("y").is_finite())
    return (d.with_columns((pl.col("ts") // C.DAY).alias("day"))
            .group_by("day", "hour").agg(pl.col("y").sum().alias("s"), pl.len().alias("n")))


def dense(parts: dict[str, pl.DataFrame], hours: list[int]) -> tuple[np.ndarray, np.ndarray, list[int], list[str]]:
    """Stack per-symbol sparse cells into dense (days, symbols, hours) arrays over the days present."""
    parts = {k: v for k, v in parts.items() if v.height}
    if not parts:
        return np.zeros((0, 0, len(hours))), np.zeros((0, 0, len(hours))), [], []
    days = sorted(set().union(*[set(v["day"].to_list()) for v in parts.values()]))
    di = {x: i for i, x in enumerate(days)}
    hi = {h: i for i, h in enumerate(hours)}
    syms = sorted(parts)
    S = np.zeros((len(days), len(syms), len(hours)))
    N = np.zeros_like(S)
    for j, s in enumerate(syms):
        v = parts[s]
        ii = np.array([di[x] for x in v["day"].to_list()], int)
        hh = np.array([hi[int(x)] for x in v["hour"].to_list()], int)
        S[ii, j, hh] = v["s"].to_numpy()
        N[ii, j, hh] = v["n"].to_numpy()
    return S, N, days, syms


def _block_w(n: int, rng: np.random.Generator, block: int = BLOCK_DAYS) -> np.ndarray:
    if n <= 0:
        return np.zeros(0)
    k = int(math.ceil(n / block))
    starts = rng.integers(0, n, size=k)
    idx = (starts[:, None] + np.arange(block)[None, :]).ravel()[:n] % n
    return np.bincount(idx, minlength=n).astype(float)


def hod_stat(S: np.ndarray, N: np.ndarray, hours: list[int], n_boot: int = C.N_BOOT, n_perm: int = C.N_BOOT, seed: int = C.SEED,
             sym_boot: bool | None = None) -> dict:
    keep = np.flatnonzero(N.sum(axis=(0, 1)) > 0)
    S, N = S[:, :, keep], N[:, :, keep]
    hrs = [hours[i] for i in keep]
    H = len(hrs)
    nd, ns = S.shape[0], S.shape[1]
    Sh, Nh = S.sum(axis=(0, 1)), N.sum(axis=(0, 1))
    yh = Sh / Nh
    b = np.log(yh)
    Sd, Nd = S.sum(axis=1), N.sum(axis=1)
    psi = (Sd - yh[None, :] * Nd) / (yh * Nh)[None, :]
    e = psi - psi.mean(axis=0, keepdims=True)
    V = e.T @ e
    for k in range(1, NW_LAG + 1):
        G = e[k:].T @ e[:-k]
        V += (1 - k / (NW_LAG + 1)) * (G + G.T)
    V *= nd / (nd - 1)
    R = np.hstack([-np.ones((H - 1, 1)), np.eye(H - 1)])
    rb = R @ b
    W = float(rb @ np.linalg.solve(R @ V @ R.T, rb))
    from scipy.stats import chi2

    p_wald = float(chi2.sf(W, H - 1))
    spread = float(b.max() - b.min())
    ia, im = int(b.argmax()), int(b.argmin())
    sym_boot = (ns >= 10) if sym_boot is None else sym_boot
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot)
    for i in range(n_boot):
        wd = _block_w(nd, rng)
        ws = np.bincount(rng.integers(0, ns, size=ns), minlength=ns).astype(float) if sym_boot else np.ones(ns)
        sh = np.einsum("d,dsh,s->h", wd, S, ws)
        nh = np.einsum("d,dsh,s->h", wd, N, ws)
        with np.errstate(divide="ignore", invalid="ignore"):
            bb = np.log(sh / nh)
        boots[i] = np.nanmax(bb) - np.nanmin(bb)
    # permutation null: hour labels permuted within each day, the same permutation for every symbol
    rng2 = np.random.default_rng(seed + 101)
    nulls = np.empty(n_perm)
    base = np.tile(np.arange(H), (nd, 1))
    for i in range(n_perm):
        pi = rng2.permuted(base, axis=1)
        sp = np.take_along_axis(Sd, pi, axis=1).sum(axis=0)
        npp = np.take_along_axis(Nd, pi, axis=1).sum(axis=0)
        with np.errstate(divide="ignore", invalid="ignore"):
            bp = np.log(sp / npp)
        nulls[i] = np.nanmax(bp) - np.nanmin(bp)
    mu0 = float(np.mean(nulls))
    p_perm = float((1 + np.sum(nulls >= spread)) / (1 + n_perm))
    var_c = float(V[ia, ia] + V[im, im] - 2 * V[ia, im])
    se_c = math.sqrt(var_c) if var_c > 0 else float("nan")
    rng3 = np.random.default_rng(seed + 202)
    try:
        Lc = np.linalg.cholesky(V + 1e-14 * np.eye(H))
        zz = rng3.standard_normal((4000, H)) @ Lc.T
        mv = zz.max(axis=1) - zz.min(axis=1)
        mu0_v, mu0_v_p95 = float(mv.mean()), float(np.quantile(mv, 0.95))
    except np.linalg.LinAlgError:
        mu0_v, mu0_v_p95 = float("nan"), float("nan")
    sc = float(2 * spread - np.nanmean(boots))
    return {"b_hour": b.tolist(), "hours": hrs, "spread": spread, "argmax": hrs[ia], "argmin": hrs[im], "wald": W, "df": H - 1,
            "p_wald": p_wald, "boot": boots, "boot_mean": float(np.nanmean(boots)), "boot_se": float(np.nanstd(boots, ddof=1)),
            "sc": sc, "mu0_V": mu0_v, "mu0_V_p95": mu0_v_p95, "se_contrast": se_c, "b_se": np.sqrt(np.clip(np.diag(V), 0, None)).tolist(),
            "perm_mu0": mu0, "perm_p95": float(np.quantile(nulls, 0.95)), "perm_p": p_perm,
            "n": int(N.sum()), "days": nd, "symbols": ns, "sym_boot": bool(sym_boot)}


def rule(st: dict, bar: float, peak: tuple[int, ...], alpha: float = 0.05) -> dict:
    """Arm rule. pass: Wald p < alpha, sc >= bar, argmax in peak, basic-bootstrap p < alpha.
    fail: basic-bootstrap upper 95 % bound of the spread < bar."""
    if not st or st.get("n", 0) == 0:
        return {"pass": False, "fail": False, "p": None, "p_analytic": None, "empty": True}
    th = 2 * st["spread"] - np.asarray(st["boot"], float)
    th = th[np.isfinite(th)]
    p = C.p_ge_boot(th, bar)
    se = st["se_contrast"]
    z = (st["spread"] - st["mu0_V"] - bar) / se if se and np.isfinite(se) and se > 0 and np.isfinite(st["mu0_V"]) else float("nan")
    p_an = C.norm_sf(z) if np.isfinite(z) else None
    ub = float(np.quantile(th, 0.95))
    passed = bool(st["p_wald"] < alpha and st["sc"] >= bar and st["argmax"] in peak and p < alpha)
    return {"pass": passed, "fail": bool(ub < bar), "p": p, "p_analytic": p_an, "z": z, "sc_ub95": ub, "sc_lb95": float(np.quantile(th, 0.05)),
            "sc_analytic": st["spread"] - st["mu0_V"], "peak_ok": bool(st["argmax"] in peak),
            "source_rule_pass": bool(st["p_wald"] < alpha and st["spread"] >= bar)}


def slim(st: dict) -> dict:
    return {k: v for k, v in st.items() if k != "boot"}
