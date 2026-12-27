"""VOLMON crypto: spec A sizing uses of the vol forecasts on universe L20 (H-VOLMON-1..4, -7; registered 8ccdc7b).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/ops/governor.py run --mb 700 --slots light --threads 1 --name volmon_c -- \
        .venv/Scripts/python.exe -W ignore -m ai_trader.research.volmon.crypto      # -> data/research/volmon/crypto.json + daily.npz

Inputs (read-only): MODX stage-3b spec A frames / 1h paths (data/research/modx/stage3b/use, deployed trend_sleeves code on the
lake), ACFR p3 walk-forward forecasts (V2_g2, HAR_log, realised ly), RVX pred_24 (M2). The incumbent trades come from the
deployed trend_sleeves.walk with the 4 x robust_bc stop; every variant reuses those trades and changes only the size path.
"""

from __future__ import annotations

import json
import math
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import polars as pl

from ai_trader.core.config import load
from ai_trader.research.volmon import sizing as Z

ROOT = load().root
OUT = ROOT / "data" / "research" / "volmon"
FRAMES = ROOT / "data" / "research" / "modx" / "stage3b" / "use"
ACFR = ROOT / "data" / "research" / "acfr" / "p3"
RVX24 = ROOT / "data" / "research" / "rvx" / "pred_24.parquet"
DAY = Z.DAY
L20 = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "DOGEUSDT", "ADAUSDT", "LINKUSDT", "LTCUSDT", "BCHUSDT", "AVAXUSDT", "DOTUSDT",
       "BNBUSDT", "NEARUSDT", "FILUSDT", "UNIUSDT", "AAVEUSDT", "XLMUSDT", "SUIUSDT", "ENAUSDT", "HYPEUSDT"]
COINS6 = ["BTCUSDT", "ETHUSDT", "AVAXUSDT", "SOLUSDT", "ENAUSDT", "SUIUSDT"]
WALK_START = datetime(2023, 1, 1, tzinfo=UTC)
BOOK_WALK_START = datetime(2021, 1, 1, tzinfo=UTC)      # the H-VOLMON-6 coin streams need vol-scaling history before 2023-02
D_IS0 = int(datetime(2023, 2, 1, tzinfo=UTC).timestamp() * 1000) // DAY
D_CUT = int(datetime(2026, 7, 1, tzinfo=UTC).timestamp() * 1000) // DAY
D_END = int(datetime(2026, 12, 19, tzinfo=UTC).timestamp() * 1000) // DAY      # exclusive: book days through 2026-12-18
SEED, REPS, BLOCK, N_PLACEBO = 20261227, 4000, 20.0, 200
N_TRIALS = 33
FORECASTERS = ("ACFR", "M2", "HAR")


def costs() -> tuple[float, float, float, float]:
    from ai_trader.agent import trend_sleeves as T

    c = T._costs()
    return ((c["maker"] + c["peg_slip"]) / 1e4, (c["taker"] + c["slip"]) / 1e4, (c["taker"] + c["slip"]) / 1e4, (c["maker"] + c["peg_slip"]) / 1e4)


# ------------------------------------------------------------------------------------------------------------- forecasts
def hourly_forecasts(sym: str) -> dict[str, np.ndarray]:
    """Hourly origin grid (ACFR's) with sigma_hat per forecaster and the realised 24h variance label (ly)."""
    z = np.load(ACFR / f"{sym}.npz", allow_pickle=False)
    o = z["origin"].astype(np.int64)
    out = {"origin": o, "ACFR": np.sqrt(np.exp(z["h24_V2_g2"].astype(float))), "HAR": np.sqrt(np.exp(z["h24_HAR_log"].astype(float))),
           "ly": z["h24_ly"].astype(float)}
    z.close()
    r = (pl.scan_parquet(RVX24).filter(pl.col("sym") == sym)
         .select("origin", ((pl.col("m_M2").cast(pl.Float64) + pl.col("s2_M2").cast(pl.Float64) / 2).exp().sqrt()).alias("M2")).collect())
    m2 = np.full(len(o), np.nan)
    ro, rv = r["origin"].to_numpy(), r["M2"].to_numpy()
    pos = np.searchsorted(o, ro)
    ok = (pos < len(o)) & (o[np.minimum(pos, len(o) - 1)] == ro)
    m2[pos[ok]] = rv[ok]
    out["M2"] = m2
    for k in ("ACFR", "HAR", "M2"):
        out[k][~np.isfinite(out[k]) | (out[k] <= 0)] = np.nan
    return out


def align(origin: np.ndarray, vals: np.ndarray, cms: np.ndarray) -> np.ndarray:
    pos = np.searchsorted(origin, cms)
    out = np.full(len(cms), np.nan)
    ok = (pos < len(origin)) & (origin[np.minimum(pos, len(origin) - 1)] == cms)
    out[ok] = vals[pos[ok]]
    return out


def lagged(origin: np.ndarray, vals: np.ndarray, hours: int) -> np.ndarray:
    return align(origin, vals, origin - hours * 3_600_000)


# ------------------------------------------------------------------------------------------------------------- symbols
def symbol_data(sym: str, start: datetime = WALK_START) -> dict:
    from ai_trader.agent import trend_sleeves as T

    s_ms = int(start.timestamp() * 1000)
    fr = pl.read_parquet(FRAMES / f"{sym}_frame.parquet").filter(pl.col("close_ms") >= s_ms)
    p = pl.read_parquet(FRAMES / f"{sym}_path.parquet")
    path = {k: p[k].to_numpy() for k in p.columns}
    cms, cl, sg, s4 = fr["close_ms"].to_numpy(), fr["close"].to_numpy(), fr["s"].to_numpy(), fr["sigma4"].to_numpy().astype(float)
    w = T.walk(cms, cl, sg, s4, path)                       # the deployed spec A walk: stop 4 x sigma4 (robust_bc)
    hf = hourly_forecasts(sym)
    d = {"sym": sym, "cms": cms, "cl": cl, "trades": w["trades"], "open": w["open"], "BC": s4, "hourly": hf}
    for k in FORECASTERS:
        d[k] = align(hf["origin"], hf[k], cms)
        d[f"rho_{k}"] = align(hf["origin"], Z.spike_ratio(hf["origin"], hf[k]), cms)
        d[f"{k}_lag7"] = align(hf["origin"], lagged(hf["origin"], hf[k], 168), cms)
    return d


def regime_shuffle_sigma(d: dict, k: str, rng: np.random.Generator) -> np.ndarray:
    """P-shuffle: per symbol, the days' sigma_hat paths (all closes of a UTC day move together) are permuted within the
    tercile regime of the 60-day trailing mean of the daily 00:00 sigma_hat (full-sample cut points; a null construct)."""
    cms, sig = d["cms"], d[k]
    day = cms // DAY
    slot = (cms % DAY) // (4 * 3_600_000)
    days = np.unique(day)
    mid = np.full(len(days), np.nan)
    m0 = (cms % DAY) == 0
    mid[np.searchsorted(days, day[m0])] = sig[m0]
    tm = np.full(len(days), np.nan)
    cs = np.r_[0.0, np.cumsum(np.where(np.isfinite(mid), mid, 0.0))]
    cn = np.r_[0, np.cumsum(np.isfinite(mid))]
    for i in range(len(days)):
        a = max(0, i - 59)
        n = cn[i + 1] - cn[a]
        tm[i] = (cs[i + 1] - cs[a]) / n if n >= 20 else np.nan
    reg = np.full(len(days), -1)
    okt = np.isfinite(tm) & np.isfinite(mid)
    if okt.sum() >= 30:
        q1, q2 = np.quantile(tm[okt], [1 / 3, 2 / 3])
        reg[okt] = np.where(tm[okt] <= q1, 0, np.where(tm[okt] <= q2, 1, 2))
    perm = np.arange(len(days))
    for g in (0, 1, 2):
        ix = np.flatnonzero(reg == g)
        perm[ix] = ix[rng.permutation(len(ix))]
    di = np.searchsorted(days, day)
    grid = np.full((len(days), 6), -1, dtype=np.int64)
    grid[di, slot] = np.arange(len(cms))
    j = grid[perm[di], slot]
    out = np.full(len(cms), np.nan)
    out[j >= 0] = sig[j[j >= 0]]
    return out


# ------------------------------------------------------------------------------------------------------------- books
def variant_specs() -> dict[str, tuple[Z.Rule, str]]:
    """name -> (rule, sigma key). The registered trials (17) plus A0."""
    R = Z.Rule
    v = {"A0": (R("fixed"), "BC")}
    for k in FORECASTERS:
        v[f"U1-{k}"] = (R("const_risk", 0.5, 2.0), k)
        v[f"U3-{k}"] = (R("const_risk", 0.5, 1.0), k)
        v[f"U4-{k}"] = (R("spike", theta=1.5), k)
    v["U1-BC"] = (R("const_risk", 0.5, 2.0), "BC")
    v["U4-ACFR-t1.25"] = (R("spike", theta=1.25), "ACFR")
    v["U4-ACFR-t2.0"] = (R("spike", theta=2.0), "ACFR")
    v["U1-ACFR-cap1.5"] = (R("const_risk", 1 / 1.5, 1.5), "ACFR")
    v["U1-ACFR-cap3"] = (R("const_risk", 1 / 3.0, 3.0), "ACFR")
    v["U1-ACFR-buf0.1"] = (R("const_risk", 0.5, 2.0, buf=0.10), "ACFR")
    v["U1-ACFR-buf0.4"] = (R("const_risk", 0.5, 2.0, buf=0.40), "ACFR")
    v["U1-ACFR-4h"] = (R("const_risk", 0.5, 2.0, every_close=True), "ACFR")
    return v


def sym_daily(d: dict, rule: Z.Rule, sig: np.ndarray, rho: np.ndarray | None, c_rs: float, lo: int, hi: int) -> dict[str, np.ndarray]:
    c_in, c_out, _, _ = costs()
    bk = Z.trade_book(d["trades"], d["open"], d["cms"], d["cl"], c_in, c_out, c_rs, rule, sig, rho)
    days = np.arange(lo, hi)
    return {k: np.array([v.get(int(x), 0.0) for x in days]) for k, v in bk.items()}


def rule_inputs(d: dict, rule: Z.Rule, key: str, override: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray | None]:
    sig = override if override is not None else d[key]
    rho = None
    if rule.kind == "spike":
        rho = d[f"rho_{key}"]
    return sig, rho


def run() -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    _, _, c_rs, c_rs_maker = costs()
    specs = variant_specs()
    lo, hi = D_IS0, D_END
    nd = hi - lo
    per = {name: np.zeros((len(L20), nd)) for name in specs}
    turn = {name: np.zeros((len(L20), nd)) for name in specs}
    rsc = {name: np.zeros((len(L20), nd)) for name in specs}
    mexp = {name: np.zeros((len(L20), nd)) for name in specs}
    extra = {"U1-ACFR-maker": np.zeros((len(L20), nd)), "P-lag": np.zeros((len(L20), nd))}
    plac = np.zeros((N_PLACEBO, nd))
    rng = np.random.default_rng(SEED)
    ntr = {}
    for si, s in enumerate(L20):
        d = symbol_data(s)
        ntr[s] = {"is": sum(1 for t in d["trades"] if lo * DAY <= t["entry_ms"] < D_CUT * DAY),
                  "ho": sum(1 for t in d["trades"] if D_CUT * DAY <= t["entry_ms"] < hi * DAY)}
        for name, (rule, key) in specs.items():
            sig, rho = rule_inputs(d, rule, key)
            x = sym_daily(d, rule, sig, rho, c_rs, lo, hi)
            per[name][si], turn[name][si], rsc[name][si], mexp[name][si] = x["pnl"], x["turn"], x["rs_cost"], x["mexp"]
        r1 = specs["U1-ACFR"][0]
        extra["U1-ACFR-maker"][si] = sym_daily(d, r1, d["ACFR"], None, c_rs_maker, lo, hi)["pnl"]
        extra["P-lag"][si] = sym_daily(d, r1, d["ACFR_lag7"], None, c_rs, lo, hi)["pnl"]
        for p in range(N_PLACEBO):
            plac[p] += sym_daily(d, r1, regime_shuffle_sigma(d, "ACFR", rng), None, c_rs, lo, hi)["pnl"]
        print(s, "done", ntr[s], flush=True)
        del d
    np.savez_compressed(OUT / "crypto_daily.npz", days=np.arange(lo, hi), syms=np.array(L20),
                        **{f"pnl__{k}": v for k, v in per.items()}, **{f"turn__{k}": v for k, v in turn.items()},
                        **{f"rsc__{k}": v for k, v in rsc.items()}, **{f"mexp__{k}": v for k, v in mexp.items()},
                        **{f"pnl__{k}": v for k, v in extra.items()}, placebo=plac)
    return analyse()


def _segments(days: np.ndarray) -> dict[str, np.ndarray]:
    return {"llm_in_sample": (days >= D_IS0) & (days < D_CUT), "clean_holdout": (days >= D_CUT) & (days < D_END)}


def analyse() -> dict:
    z = np.load(OUT / "crypto_daily.npz", allow_pickle=False)
    days, syms = z["days"], list(z["syms"])
    names = [k.split("__", 1)[1] for k in z.files if k.startswith("pnl__")]
    tot = {n: z[f"pnl__{n}"].sum(0) for n in names}
    six = [syms.index(s) for s in COINS6]
    tot6 = {n: z[f"pnl__{n}"][six].sum(0) for n in names}
    segs = _segments(days)
    res = {"ts": datetime.now(UTC).isoformat(timespec="seconds"), "symbols": syms, "n_trials": N_TRIALS, "segments": {}}
    idxs = {seg: Z.sb_indices(int(m.sum()), REPS, BLOCK, SEED) for seg, m in segs.items()}
    pl_ = z["placebo"]
    for seg, m in segs.items():
        o = {"books": {n: Z.summary(tot[n][m]) for n in names}, "books6": {n: Z.summary(tot6[n][m]) for n in names}, "vs": {}, "vs6": {}}
        for n in names:
            o["books"][n]["vol_cv30"] = Z.rolling_vol_cv(tot[n][m])
            if n in [k.split("__", 1)[1] for k in z.files if k.startswith("turn__")]:
                t = z[f"turn__{n}"].sum(0)[m]
                rc = z[f"rsc__{n}"].sum(0)[m]
                o["books"][n].update({"turnover_per_day": float(t.mean()), "resize_cost_R": float(rc.sum()),
                                      "mean_m_exposure_bars": float(z[f"mexp__{n}"].sum(0)[m].mean())})
        idx = idxs[seg]
        for n in names:
            if n == "A0":
                continue
            o["vs"][n] = Z.paired(tot[n][m], tot["A0"][m], Z.sharpe, idx)
            o["vs"][n]["nw_t_diff"] = Z.nw_t(tot[n][m] / tot[n][m].std(ddof=1) - tot["A0"][m] / tot["A0"][m].std(ddof=1))
            o["vs6"][n] = Z.paired(tot6[n][m], tot6["A0"][m], Z.sharpe, idx)
        o["U1-ACFR_vs_U1-BC"] = Z.paired(tot["U1-ACFR"][m], tot["U1-BC"][m], Z.sharpe, idx)
        o["U1-ACFR_vs_P-lag"] = Z.paired(tot["U1-ACFR"][m], tot["P-lag"][m], Z.sharpe, idx)
        o["es_ratio_U1-ACFR_vs_A0"] = Z.paired(tot["U1-ACFR"][m], tot["A0"][m], Z.es_ratio, idx)   # diff < 0 = thinner tail
        o["vol_cv_U1-ACFR_vs_A0"] = Z.paired(tot["U1-ACFR"][m], tot["A0"][m], Z.rolling_vol_cv, idx[:1000])
        a0 = Z.sharpe(tot["A0"][m])
        pd_ = np.array([Z.sharpe(p[m]) - a0 for p in pl_])
        real = o["vs"]["U1-ACFR"]["diff"]
        o["placebo_shuffle"] = {"real_diff": real, "mean": float(pd_.mean()), "q85": float(np.quantile(pd_, 0.85)), "q95": float(np.quantile(pd_, 0.95)),
                                "p": float(np.mean(pd_ >= real)), "n": int(len(pd_))}
        o["placebo_lag_diff"] = o["vs"]["P-lag"]["diff"]
        # cost break-even (bp per resized notional) relative to A0
        be = {}
        for n in names:
            if n == "A0" or f"turn__{n}" not in z.files:
                continue
            t = z[f"turn__{n}"].sum(0)[m].sum()
            gross = tot[n][m].sum() + z[f"rsc__{n}"].sum(0)[m].sum() - tot["A0"][m].sum()
            be[n] = {"gross_dR": float(gross), "turnover": float(t), "c_star_bp": float(gross / t * 1e4) if t > 0 else None}
        o["break_even"] = be
        res["segments"][seg] = o
    # DSR of the primary (cross-variant Sharpe variance over the 17 crypto trials, daily units)
    m = segs["llm_in_sample"]
    trials = [n for n in names if n not in ("A0", "U1-ACFR-maker", "P-lag")]
    srs = np.array([tot[n][m].mean() / tot[n][m].std(ddof=1) for n in trials])
    from ai_trader.research.econ_gate import deflated_sharpe

    res["dsr_primary_is"] = deflated_sharpe(tot["U1-ACFR"][m], N_TRIALS, float(srs.var(ddof=1)), periods=365)
    res["dsr_A0_is"] = deflated_sharpe(tot["A0"][m], N_TRIALS, float(srs.var(ddof=1)), periods=365)
    res["per_year_sharpe"] = {n: {str(y): Z.sharpe(tot[n][(days >= _d(y)) & (days < _d(y + 1)) & (days < D_END)]) for y in range(2023, 2027)}
                              for n in ("A0", "U1-ACFR", "U1-BC", "U3-ACFR", "U4-ACFR")}
    res["verdicts"] = verdicts(res)
    (OUT / "crypto.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    return res


def _d(y: int) -> int:
    return int(datetime(y, 1, 1, tzinfo=UTC).timestamp() * 1000) // DAY


def verdicts(res: dict) -> dict:
    I, H = res["segments"]["llm_in_sample"], res["segments"]["clean_holdout"]
    out = {}
    v1 = Z.verdict_3a(I["vs"]["U1-ACFR"], H["vs"]["U1-ACFR"])
    gate = I["placebo_shuffle"]["p"] < 0.15 and I["vs"]["U1-ACFR"]["diff"] > I["placebo_lag_diff"]
    if v1["verdict"] == "supports" and not gate:
        v1 = dict(v1, verdict="inconclusive", note="section-3a test passed but the placebo gate failed")
    out["H-VOLMON-1"] = dict(v1, placebo_gate=gate)
    out["H-VOLMON-2"] = Z.verdict_3a(I["U1-ACFR_vs_U1-BC"], H["U1-ACFR_vs_U1-BC"])
    out["H-VOLMON-3"] = Z.verdict_3a(I["vs"]["U3-ACFR"], H["vs"]["U3-ACFR"])
    out["H-VOLMON-4"] = Z.verdict_3a(I["vs"]["U4-ACFR"], H["vs"]["U4-ACFR"])
    ei, eh = I["es_ratio_U1-ACFR_vs_A0"], H["es_ratio_U1-ACFR_vs_A0"]
    s7 = ei["diff"] < 0 and ei["p_ge0"] < 0.05 and eh["diff"] < 0
    c7 = ei["diff"] > 0 and ei["p_le0"] < 0.05
    out["H-VOLMON-7"] = {"verdict": "supports" if s7 else ("contradicts" if c7 else "inconclusive"),
                         "llm_in_sample": "supports" if (ei["diff"] < 0 and ei["p_ge0"] < 0.05) else ("contradicts" if c7 else "inconclusive"),
                         "clean_holdout": "supports" if (eh["diff"] < 0 and eh["p_ge0"] < 0.05) else ("contradicts" if (eh["diff"] > 0 and eh["p_le0"] < 0.05) else "inconclusive")}
    return out


if __name__ == "__main__":
    import sys

    r = analyse() if (len(sys.argv) > 1 and sys.argv[1] == "analyse") else run()
    I, H = r["segments"]["llm_in_sample"], r["segments"]["clean_holdout"]
    print(json.dumps({"verdicts": r["verdicts"], "IS": {n: (round(b["sharpe"], 3), round(b["max_dd"], 1)) for n, b in I["books"].items()},
                      "HO": {n: round(b["sharpe"], 3) for n, b in H["books"].items()},
                      "IS_vs": {n: (round(v["diff"], 3), round(v["p_le0"], 3)) for n, v in I["vs"].items()},
                      "HO_vs": {n: (round(v["diff"], 3), round(v["p_le0"], 3)) for n, v in H["vs"].items()},
                      "placebo": I["placebo_shuffle"], "dsr": r["dsr_primary_is"]}, indent=1, default=float))
