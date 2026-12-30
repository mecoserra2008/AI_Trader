"""REP-SECT-BN: H-AUD-SECT's Delta re-tested on Binance USD-M 1h perps 2021-2026 (frozen at the premise commit).

Statistic (deskaud2.sect, imported unchanged): at each Monday 00:00 UTC origin o, the live btc_corr classification on the
719 returns of [o - 720 h, o) (corr > 0.7 or < 300 pairs = btc_beta, fail closed), beta = OLS slope on BTC over the same
window, residuals e = r - beta r_btc over [o, o + 720 h); eligible coins = labelled, non-btc_beta, >= 300 finite outcome
returns; pair statistic = Pearson of two residual series (>= 300 complete hours); Delta = pooled within-sector mean minus
pooled cross-sector mean; Newey-West SE (lag 5 weekly origins) on the linearised per-origin terms, Student-t (T - 1 df).

Panel: Binance 1h from vovrep.data.bn_bars(sym, screen=True) (main + refresh after the main's last bar; bars opening before
2026-12-28; bars inside filler runs of >= 3 hours or with a non-positive close removed). Grid from 2021-01-01 00:00 UTC;
r_h = ln(c_h / c_{h-1}) when both closes exist. Labels: the live effective map (config/sectors.yaml, overrides > sectors),
'other', 'gold' and 'btc' excluded, BTCUSDT the factor, gold / pegged symbols excluded (vovrep's PEGGED).

Eras: an origin belongs to an era iff o >= lo and o + 720 h <= hi (common.SECT_ERAS); E1-E3 = llm_in_sample, HO =
clean_holdout. Rule per era (deskaud2.sect.rule at bar 0.03): supports iff Delta > 0.03 and the one-sided 95 % lower bound
> 0; contradicts iff the one-sided 95 % upper bound < 0.03.
"""

from __future__ import annotations

import math

import numpy as np

from ai_trader.research.redata import common as C


def effective_labels() -> dict[str, str]:
    from ai_trader.research.deskaud2 import common as DC

    m = DC.effective_sectors()
    return {s: v for s, v in m.items() if v and v not in C.EXCLUDED_SECTORS and s not in C.EXCLUDED_SYMBOLS and s != "BTCUSDT"}


def bn_symbols() -> list[str]:
    from ai_trader.research.vovrep import data as VD

    return [s for s in VD.bn_symbols() if s not in C.EXCLUDED_SYMBOLS]


def bn_closes(sym: str, screen: bool = True) -> tuple[np.ndarray, np.ndarray, dict]:
    from ai_trader.research.vovrep import data as VD

    df, info = VD.bn_bars(sym, screen=screen)
    return df["ts"].to_numpy().astype(np.int64), df["close"].to_numpy().astype(float), info


def unit_counts(symbols: list[str], labels: dict[str, str], screen: bool) -> dict:
    """Units per era = symbols with >= 2,000 bars opening inside the era (the ideation's pilot definition), all / labelled."""
    eras = {"2021-22": (C.ms(2021, 1, 1), C.ms(2023, 1, 1)), "2023-24H1": (C.ms(2023, 1, 1), C.ms(2024, 7, 1)),
            "2024H2-26H1": (C.ms(2024, 7, 1), C.ms(2026, 7, 1)), "HO": (C.ms(2026, 7, 1), C.ms(2026, 12, 28))}
    out = {k: {"all": 0, "labelled": 0} for k in eras}
    for s in symbols:
        t, _, _ = bn_closes(s, screen)
        for k, (lo, hi) in eras.items():
            n = int(((t >= lo) & (t < hi)).sum())
            if n >= C.MIN_UNIT_BARS:
                out[k]["all"] += 1
                out[k]["labelled"] += int(s in labels)
    return out


def load_panel(labels: dict[str, str] | None = None, screen: bool = True) -> dict:
    """deskaud2.sect's panel dict on Binance bn1h: symbols (BTC first), sectors, ts grid, R (log returns), first index."""
    from ai_trader.research.vovrep import common as VC

    lab = labels if labels is not None else effective_labels()
    have = set(bn_symbols())
    syms = ["BTCUSDT"] + sorted(s for s in lab if s in have)
    t0, t1 = C.ms(2021, 1, 1), VC.BN_END
    ts = np.arange(t0, t1, C.H1, dtype=np.int64)
    R = np.full((len(ts), len(syms)), np.nan)
    src = {}
    for j, s in enumerate(syms):
        t, c, info = bn_closes(s, screen)
        cl = np.full(len(ts), np.nan)
        idx = (t - t0) // C.H1
        ok = (idx >= 0) & (idx < len(ts)) & ((t - t0) % C.H1 == 0)
        cl[idx[ok]] = c[ok]
        with np.errstate(invalid="ignore", divide="ignore"):
            R[1:, j] = np.log(cl[1:] / cl[:-1])
        src[s] = {"bars": int(ok.sum()), "removed": info.get("removed"), "refresh": info.get("refresh")}
    fin = np.isfinite(R)
    first = np.where(fin.any(0), fin.argmax(0), len(ts))
    sec = np.array(["btc"] + [lab[s] for s in syms[1:]], dtype=object)
    return {"symbols": syms, "sectors": sec, "ts": ts, "R": R, "first": first, "source": src}


def subpanel(P: dict, keep) -> dict:
    """The panel restricted to BTC plus the symbols for which keep(symbol, sector) is true."""
    js = [0] + [j for j in range(1, len(P["symbols"])) if keep(P["symbols"][j], P["sectors"][j])]
    return {"symbols": [P["symbols"][j] for j in js], "sectors": P["sectors"][js], "ts": P["ts"], "R": P["R"][:, js],
            "first": P["first"][js], "source": {P["symbols"][j]: P["source"].get(P["symbols"][j]) for j in js}}


def era_origins(era: str) -> np.ndarray:
    from ai_trader.research.deskaud2 import common as DC

    lo, hi = C.SECT_ERAS[era]
    o = DC.mondays(lo, hi)
    return o[o + DC.CORR_W * C.H1 <= hi]


def era_blocks(P: dict, era: str, counts_only: bool = False) -> list[dict]:
    from ai_trader.research.deskaud2 import sect as S

    return [b for b in (S.origin_block(P, int(o), counts_only) for o in era_origins(era)) if b is not None]


def era_stat(bl: list[dict]) -> dict:
    """Pooled Delta with NW SE and the registered rule at bar 0.03 (deskaud2.sect.aggregate / rule, unchanged)."""
    from ai_trader.research.deskaud2 import sect as S

    st = S.aggregate(bl)
    r = S.rule(st, bar=C.SECT_BAR)
    return {**{k: v for k, v in st.items() if k != "costop"}, **r, "costop": st.get("costop")}


# ============================================================================ PS-1(d) simulator
def coin_params(P: dict) -> tuple[np.ndarray, np.ndarray]:
    """Full-sample OLS beta on BTC and residual sd per coin (pairwise complete); used only by the simulator."""
    R = P["R"]
    y = R[:, 0]
    betas, sds = np.full(R.shape[1], np.nan), np.full(R.shape[1], np.nan)
    for j in range(1, R.shape[1]):
        ok = np.isfinite(R[:, j]) & np.isfinite(y)
        if ok.sum() < 300:
            continue
        x, z = y[ok], R[ok, j]
        b = float(np.cov(z, x)[0, 1] / np.var(x, ddof=1))
        betas[j], sds[j] = b, float(np.std(z - b * x, ddof=1))
    return betas, sds


def simulate(P: dict, betas: np.ndarray, sds: np.ndarray, rng: np.random.Generator, delta: float = 0.0, alt: float = 0.25,
             vary: bool = True) -> dict:
    """A panel with the real BTC returns, the real presence mask and the real labels, coin returns = beta r_btc + s u.
    u = sqrt(1 - alt - rho_t) e + sqrt(alt) F_alt + sqrt(rho_t) F_sector, e / F Student-t(4) unit variance; rho_t = delta x a
    lognormal(sigma 1) multiplier with mean 1 per 4-week block (vary) so the sector factor's strength moves over time.
    delta = 0 is the one-factor null (plus a common alt factor that raises within and cross pairs alike)."""
    R = P["R"]
    T, N = R.shape
    secs = P["sectors"]
    codes = {s: i for i, s in enumerate(sorted(set(secs[1:])))}
    t4 = lambda shape: rng.standard_t(4, shape) / math.sqrt(2.0)   # noqa: E731
    F_alt = t4(T)
    F_sec = t4((T, len(codes)))
    if delta > 0 and not vary:
        rho = np.full(T, min(delta, 0.95 - alt))
    elif delta > 0:
        nb = T // (28 * 24) + 1
        mult = np.exp(rng.standard_normal(nb) - 0.5)
        rho = np.minimum(delta * np.repeat(mult, 28 * 24)[:T], 0.95 - alt)
    else:
        rho = np.zeros(T)
    S = np.full_like(R, np.nan)
    S[:, 0] = R[:, 0]
    rb = np.nan_to_num(R[:, 0])
    for j in range(1, N):
        if not np.isfinite(betas[j]):
            continue
        u = np.sqrt(1 - alt - rho) * t4(T) + math.sqrt(alt) * F_alt + np.sqrt(rho) * F_sec[:, codes[secs[j]]]
        x = betas[j] * rb + sds[j] * u
        S[:, j] = np.where(np.isfinite(R[:, j]), x, np.nan)
    return {**P, "R": S}


def sim_eras(P: dict, betas, sds, n: int, seed: int, delta: float) -> dict:
    """Pass / contradict rates and the mean Delta per era over n simulated panels."""
    rng = np.random.default_rng(seed)
    res = {e: {"delta": [], "pass": 0, "contra": 0} for e in C.SECT_ERAS}
    for _ in range(n):
        Q = simulate(P, betas, sds, rng, delta=delta)
        for e in C.SECT_ERAS:
            st = era_stat(era_blocks(Q, e))
            res[e]["delta"].append(st.get("delta"))
            res[e]["pass"] += st["verdict"] == "supports"
            res[e]["contra"] += st["verdict"] == "contradicts"
    out = {}
    for e, r in res.items():
        d = np.array([x for x in r["delta"] if x is not None and np.isfinite(x)])
        out[e] = {"n": n, "mean_delta": float(d.mean()) if len(d) else None, "sd_delta": float(d.std(ddof=1)) if len(d) > 1 else None,
                  "pass_rate": r["pass"] / n, "contra_rate": r["contra"] / n}
    ip = [out[e]["pass_rate"] for e in C.SECT_IS]
    out["joint_is_pass_if_independent"] = float(np.prod(ip))
    return out
