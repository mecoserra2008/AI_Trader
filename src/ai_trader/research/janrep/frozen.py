"""JANREP frozen statistics and data access (frozen at the JANREP premise commit, before any 2027 data exists).

AUD-TFSIG-SESS-L  Per stock / ETF 1h LAST bar (event_ts in the window): r = ln(C / O), sigma_h = the house 1h stop sigma known at
                  the bar's open (tfrisk.dchecks.house_sigma_series: robust_bc after market_frame's filters and burn-in, on the
                  symbol's full lake history), session = session_of(bar midpoint). Session sigma sigma_s^2 = f_session x
                  sigma_h^2 with f frozen in session_factors.json (TFRISK HO ratios). Per bar QLIKE difference
                  d = QLIKE(house) - QLIKE(session) = -ln f + (r^2 / sigma_h^2) (1 - 1 / f) nats (QLIKE = ln s^2 + r^2 / s^2).
                  Mean d over bars; symbol-day cluster bootstrap (B 2,000, seed 20261229): lb95 / ub95 = 5th / 95th
                  percentiles, p_dm = (1 + #{d* - d >= d}) / (B + 1); analytic Diebold-Mariano companion: ratio-estimator
                  delta SE over symbol-day clusters, normal p. Calibration: L_s = ln(sum r^2 / sum sigma_s^2) over us_cash bars
                  (tfrisk.stats.tfsess on sigma_s), TOST p = max(p(L > ln 0.8), p(L < ln 1.25)) from its centred bootstrap.
                  Supports iff mean d >= 0.05, lb95 > 0 and both Holm-adjusted p (p_dm, p_tost) < 0.05; contradicts iff
                  ub95 < 0; else inconclusive. Commodity arm (XAU, XAG, CL, BZ; commodity HO factors): reported.
AUD-ER-FUND-L     WS16 spec A + B trades on universe L walked by the live trend_sleeves.walk over the lake at 2027-08-01
                  00:00 UTC (pktaud.ermeas.symbol_trades with as_of), entries in [2027-01-01, 2027-07-01), closed by the read;
                  F_R by v1ccost.fund.funding_per_trade (AUD-ER-FUND's statistic unchanged); v1ccost.common.er_segment_test
                  (stationary bootstrap of entry weeks, mean block 4, B 2,000). Supports iff p(mean > 0) < 0.05 and mean >=
                  0.02 R; contradicts iff p(mean < 0.02) < 0.05. Long-side arm; open trades at the read counted (censored).
TRT-BASISSD-L     microrep.basissd's statistic with December 2026 snapshots as the base and January 2027 as the target (xs_files
                  first-seen, basis_values, crypto tokens with >= 100 prints in each part and finite turnover means):
                  v1ccost.common.trait_test(sd_base, sd_target, ln turnover base, target; rho_min 0.3).
TRT-RV4HL-L       Base = the frozen Nov-Dec pair means (rv4hl_base.json); target = January 2027 spikes of the XV statistic
                  (microrep.common.xv_events on 1-minute b_v from the xvenue journal, extracted by xv_extract_window, the
                  MICROREP extractor with its window as a parameter). Pairs with >= 10 spikes in both: microrep.common
                  .spearman_trait(base, target, 0.3, groups = venue). Tick-bound arm (XV_TICK_BOUND) and January per-venue
                  closure means reported.
TRT-*-L rule      supports iff p_perm < 0.05, rho >= 0.5 and the Fisher 90 % lower bound > 0.3; contradicts iff the Fisher
                  one-sided p of rho < 0.3 is < 0.05; else inconclusive.
"""

from __future__ import annotations

import json
import math
from datetime import UTC, datetime

import numpy as np
import polars as pl

from . import common as C

UNIVERSE_L = ("BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "DOGEUSDT", "ADAUSDT", "LINKUSDT", "LTCUSDT", "BCHUSDT", "AVAXUSDT", "DOTUSDT",
              "BNBUSDT", "TRXUSDT", "NEARUSDT", "ATOMUSDT", "ETCUSDT", "FILUSDT", "UNIUSDT", "AAVEUSDT", "XLMUSDT", "SUIUSDT", "ENAUSDT",
              "HYPEUSDT")                       # trend_sleeves.UNIVERSE_L at registration


# ============================================================================================ AUD-TFSIG-SESS-L
def panel_symbol(sym: str, lo_ms: int, hi_ms: int, read_as_of_ms: int) -> pl.DataFrame:
    from ai_trader.research.tfrisk.dchecks import burn_days_for, house_sigma_series, lake_bars

    b = lake_bars([sym], "1h", read_as_of_ms).filter(pl.col("event_ts") < datetime.fromtimestamp(hi_ms / 1000, UTC)).sort("event_ts")
    if b.height == 0:
        return pl.DataFrame()
    hs = house_sigma_series(b, burn_days_for(b["event_ts"].min().year))
    if hs.height < 2:
        return pl.DataFrame()
    t = hs["event_ts"].dt.epoch("ms").to_numpy().astype(np.int64)
    o, c = hs["open"].to_numpy().astype(float), hs["close"].to_numpy().astype(float)
    sig = np.r_[np.nan, hs["sig_next"].to_numpy().astype(float)[:-1]]
    keep = (t >= lo_ms) & (t < hi_ms)
    t, o, c, sig = t[keep], o[keep], c[keep], sig[keep]
    return pl.DataFrame({"symbol": [sym] * len(t), "ts": t, "r": np.log(c / o), "sig": sig,
                         "session": C.session_of(t + 30 * C.MIN).astype(str), "day": t // C.DAY})


def factor_column(session: np.ndarray, fac: dict) -> np.ndarray:
    return np.array([fac[s]["f"] for s in session], float)


def qlike_diff(r: np.ndarray, sig: np.ndarray, f: np.ndarray) -> np.ndarray:
    """QLIKE(house) - QLIKE(session) per bar, QLIKE(s^2) = ln s^2 + r^2 / s^2, session s^2 = f sigma^2."""
    r, sig, f = (np.asarray(x, float) for x in (r, sig, f))
    return -np.log(f) + (r * r) / (sig * sig) * (1.0 - 1.0 / f)


def cluster_mean_test(d: np.ndarray, cluster: np.ndarray, n_boot: int = C.N_BOOT, seed: int = C.SEED) -> dict:
    ok = np.isfinite(d)
    d, cluster = d[ok], cluster[ok]
    n = len(d)
    if n == 0:
        return {"n": 0, "mean": None, "pass_point": False}
    u, inv = np.unique(cluster, return_inverse=True)
    D = np.bincount(inv, weights=d)
    N = np.bincount(inv).astype(float)
    k = len(u)
    m = float(D.sum() / N.sum())
    rng = np.random.default_rng(seed)
    boot = np.empty(n_boot)
    for i in range(n_boot):
        w = np.bincount(rng.integers(0, k, k), minlength=k)
        boot[i] = float(D @ w) / float(N @ w)
    g = (D - m * N) / N.mean()
    se = float(np.sqrt(np.var(g, ddof=1) / k)) if k > 1 else float("nan")
    p_an = 0.5 * math.erfc((m / se) / math.sqrt(2)) if se and se > 0 else float("nan")
    p_dm = float((1 + np.sum(boot - m >= m)) / (n_boot + 1))
    return {"n": n, "clusters": k, "mean": m, "lb95": float(np.percentile(boot, 5)), "ub95": float(np.percentile(boot, 95)),
            "p_dm": p_dm, "se_an": se, "p_dm_analytic": p_an}


def calibration(r: np.ndarray, sig_s: np.ndarray, cluster: np.ndarray) -> dict:
    from ai_trader.research.tfrisk import stats as ST

    t = ST.tfsess(r, sig_s, cluster)
    if t.get("L") is None:
        return {"n": 0, "L": None, "p_tost": None}
    lo, hi = C.CAL_BAND
    p1, p2 = ST.p_upper(t["boot"], t["L"], lo), ST.p_lower(t["boot"], t["L"], hi)
    return {"n": t["n"], "clusters": t["clusters"], "L": t["L"], "ratio": math.exp(t["L"]), "lb95": float(np.nanpercentile(t["boot"], 5)),
            "ub95": float(np.nanpercentile(t["boot"], 95)), "p_gt_ln08": p1, "p_lt_ln125": p2, "p_tost": max(p1, p2), "in_band": bool(lo < t["L"] < hi)}


def holm(p: dict) -> dict:
    items = sorted((v, k) for k, v in p.items() if v is not None and np.isfinite(v))
    out, run = {}, 0.0
    for i, (v, k) in enumerate(items):
        run = max(run, min(1.0, (len(items) - i) * v))
        out[k] = run
    return {k: out.get(k) for k in p}


def tfsig_rule(q: dict, cal: dict) -> dict:
    h = holm({"dm": q.get("p_dm"), "tost": cal.get("p_tost")})
    passed = bool(q.get("mean") is not None and q["mean"] >= C.QLIKE_MATERIAL and q["lb95"] > 0 and h["dm"] is not None and h["dm"] < 0.05
                  and h["tost"] is not None and h["tost"] < 0.05)
    contra = bool(q.get("ub95") is not None and q["ub95"] < 0)
    return {"holm": h, "pass": passed, "contra": contra, "verdict": "supports" if passed else "contradicts" if contra else "inconclusive"}


def tfsig_panel(symbols, lo_ms: int, hi_ms: int, read_as_of_ms: int) -> pl.DataFrame:
    parts = [x for x in (panel_symbol(s, lo_ms, hi_ms, read_as_of_ms) for s in symbols) if x.height]
    if not parts:
        return pl.DataFrame()
    p = pl.concat(parts).filter(pl.col("sig").is_finite() & (pl.col("sig") > 0))
    return p.with_columns((pl.col("symbol") + "_" + pl.col("day").cast(pl.Utf8)).alias("cl"))


def tfsig_arm(p: pl.DataFrame, fac: dict) -> dict:
    if p.height == 0:
        return {"n": 0}
    ses = p["session"].to_numpy().astype(str)
    f = factor_column(ses, fac)
    r, sig, cl = p["r"].to_numpy(), p["sig"].to_numpy(), p["cl"].to_numpy()
    q = cluster_mean_test(qlike_diff(r, sig, f), cl)
    cash = ses == "us_cash"
    cal = calibration(r[cash], sig[cash] * np.sqrt(f[cash]), cl[cash])
    by = {s: {"n": int((ses == s).sum()), "mean_d": float(np.mean(qlike_diff(r[ses == s], sig[ses == s], f[ses == s]))) if (ses == s).any() else None}
          for s in ("us_cash", "extended", "closed_weekday", "weekend")}
    return {"qlike": q, "calibration": cal, "by_session": by, **tfsig_rule(q, cal)}


# ================================================================================================ AUD-ER-FUND-L
def symbol_trades(sym: str, as_of: datetime) -> tuple[list[dict], list[dict]]:
    """pktaud.ermeas.symbol_trades with the lake read time as a parameter; also returns the open trade per sleeve."""
    from ai_trader.agent import trend_sleeves as TS

    sg = TS.symbol_signals(sym, as_of)
    if not sg.warm:
        return [], []
    p = TS._path_from_bars(TS._lake().bars(sym, "1h", as_of))
    out, opened = [], []
    for name, spec in TS.SLEEVES.items():
        w = TS.walk(sg.close_ms, sg.close, sg.s[spec.signal], sg.sigma4, p, start_ms=None, peg=None)
        for tr in w["trades"]:
            out.append({"symbol": sym, "sleeve": name, "spec": spec.spec, "side": int(tr["side"]), "entry_ms": int(tr["entry_ms"]), "exit_ms": int(tr["exit_ms"]),
                        "entry": float(tr["entry"]), "stop": float(tr["stop"]), "exit": float(tr["exit"]), "why": tr["why"], "gap": bool(tr["gap"])})
        o = w.get("open")
        if o:
            g = o.get if isinstance(o, dict) else (lambda k, _o=o: getattr(_o, k, None))
            opened.append({"symbol": sym, "spec": spec.spec, "entry_ms": int(g("entry_ms") or 0), "side": int(g("side") or 0)})
    TS._SIG.clear()
    TS._PATH.clear()
    return out, opened


def er_priced(trades: pl.DataFrame, as_of: datetime) -> pl.DataFrame:
    from ai_trader.research.v1ccost import fund as FU

    by = FU.load_symbols(sorted(trades["symbol"].unique().to_list()), as_of)
    return FU.funding_per_trade(trades, by)


def er_test(d: pl.DataFrame, seed: int) -> dict:
    from ai_trader.research.v1ccost.common import er_segment_test

    t = er_segment_test(d["F_R"].to_numpy(), d["week"].to_numpy(), seed=seed, material=C.ER_MATERIAL)
    t["verdict"] = "supports" if t["pass"] else "contradicts" if t["contra"] else "inconclusive"
    return t


# ======================================================================================= TRT-BASISSD-L
def basis_trait(base_files, target_files, seed: int = C.SEED) -> dict:
    from ai_trader.research.microrep.premise import basis_values
    from ai_trader.research.v1ccost.common import trait_test

    vA, vB = basis_values(base_files), basis_values(target_files)
    elig = sorted(s for s in vA if s in vB and vA[s]["cls"] == "crypto" and len(vA[s]["b"]) >= 100 and len(vB[s]["b"]) >= 100
                  and np.isfinite(np.nanmean(vA[s]["lt"])) and np.isfinite(np.nanmean(vB[s]["lt"])))
    sdA = np.array([np.std(vA[s]["b"], ddof=1) for s in elig])
    sdB = np.array([np.std(vB[s]["b"], ddof=1) for s in elig])
    tA = np.array([np.nanmean(vA[s]["lt"]) for s in elig])
    tB = np.array([np.nanmean(vB[s]["lt"]) for s in elig])
    r = trait_test(sdA, sdB, tA, tB, seed=seed, rho_min=C.TRAIT_RHO_MIN)
    return {"test": r, "tokens": elig, "snapshots": {"base": len(base_files), "target": len(target_files)},
            **trait_rule(r.get("rho"), r.get("p_perm"), r.get("fisher_lo95"), r.get("p_lt_rho_min_fisher"))}


def trait_rule(rho, p_perm, lo90, p_lt) -> dict:
    passed = bool(rho is not None and p_perm is not None and p_perm < 0.05 and rho >= C.TRAIT_RHO_POINT and lo90 is not None and lo90 > C.TRAIT_RHO_MIN)
    contra = bool(p_lt is not None and p_lt < 0.05)
    return {"pass": passed, "contra": contra, "verdict": "supports" if passed else "contradicts" if contra else "inconclusive"}


# ========================================================================================= TRT-RV4HL-L
def xv_extract_window(t0_ms: int, t1_ms: int, days: list[str]) -> pl.DataFrame:
    """microrep.premise.xv_extract with the window and the day files as parameters (same parsing, same columns, same dedup)."""
    from ai_trader.research.microrep import common as M
    from ai_trader.research.microrep.premise import _xv_frame

    keys = ["ms", "coin", "mid_by", "mid_by_top", "by_ok", "n_by"] + [f"{p}_{v}" for v in M.VENUES_ALL for p in ("b", "braw", "n", "prem")]
    frames = []
    for day in days:
        f = M.XVJ / f"{day}.jsonl"
        if not f.is_file():
            continue
        rows: dict[str, list] = {k: [] for k in keys}
        with f.open("r", encoding="utf-8") as fh:
            for line in fh:
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                t = int(datetime.strptime(r["ts"], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=UTC).timestamp() * 1000) // M.MIN * M.MIN
                if t < t0_ms or t >= t1_ms or r.get("sym") not in M.COINS:
                    continue
                V = r.get("venues") or {}
                by = V.get("by") or {}
                mb = by.get("mid")
                ok_by = mb is not None and mb > 0 and by.get("err") is None
                rows["ms"].append(t)
                rows["coin"].append(r["sym"])
                rows["mid_by"].append(float(mb) if mb else np.nan)
                rows["mid_by_top"].append(float((r.get("bybit") or {}).get("mid") or np.nan))
                rows["by_ok"].append(bool(ok_by))
                rows["n_by"].append(int(((by.get("1m") or {}).get("n")) or 0) if by else -1)
                for v in M.VENUES_ALL:
                    d = V.get(v) or {}
                    mv = d.get("mid")
                    raw = 1e4 * math.log(mv / mb) if (mv and mb and mv > 0 and mb > 0) else np.nan
                    rows[f"braw_{v}"].append(raw)
                    rows[f"b_{v}"].append(raw if (ok_by and d.get("err") is None and np.isfinite(raw)) else np.nan)
                    rows[f"n_{v}"].append(int(((d.get("1m") or {}).get("n")) or 0) if d else -1)
                    pm = d.get("prem_mid_bp")
                    rows[f"prem_{v}"].append(float(pm) if pm is not None else np.nan)
        if rows["ms"]:
            frames.append(_xv_frame(rows))
        del rows
    if not frames:
        return pl.DataFrame()
    return pl.concat(frames).unique(["coin", "ms"], keep="last", maintain_order=True).sort(["coin", "ms"])


def coin_series_window(df: pl.DataFrame, coin: str, v: str, t0_ms: int, t1_ms: int) -> tuple[np.ndarray, np.ndarray]:
    """microrep.premise.coin_series on a given window (full 1-minute grid, NaN where missing)."""
    g = pl.DataFrame({"ms": np.arange(t0_ms, t1_ms, C.MIN, dtype=np.int64)})
    d = df.filter(pl.col("coin") == coin).select("ms", pl.col(f"b_{v}").cast(pl.Float64))
    j = g.join(d, on="ms", how="left").sort("ms")
    return j["ms"].to_numpy(), j[f"b_{v}"].fill_null(np.nan).to_numpy()


def window_events(df: pl.DataFrame, t0_ms: int, t1_ms: int, keep_from_ms: int) -> pl.DataFrame:
    from ai_trader.research.microrep import common as M

    rows = []
    for v in M.VENUES_ALL:
        for coin in M.COINS:
            t, b = coin_series_window(df, coin, v, t0_ms, t1_ms)
            if not np.isfinite(b).any():
                continue
            rows += [{"venue": v, "coin": coin, **e} for e in M.xv_events(t, b) if e["ms"] >= keep_from_ms]
    return pl.DataFrame(rows) if rows else pl.DataFrame(schema={"venue": pl.Utf8, "coin": pl.Utf8, "ms": pl.Int64, "Rc": pl.Float64})


def rv4hl_trait(base_pairs: list[dict], target: pl.DataFrame, seed: int = C.SEED) -> dict:
    from ai_trader.research.microrep import common as M

    B = pl.DataFrame(base_pairs).rename({"c": "c_base", "n": "n_base"})
    T = target.group_by(["venue", "coin"]).agg(pl.col("Rc").mean().alias("c_t"), pl.len().alias("n_t")) if target.height else \
        pl.DataFrame(schema={"venue": pl.Utf8, "coin": pl.Utf8, "c_t": pl.Float64, "n_t": pl.UInt32})
    w = B.join(T, on=["venue", "coin"], how="inner").filter((pl.col("n_base") >= 10) & (pl.col("n_t") >= 10)).sort(["venue", "coin"])
    tr = M.spearman_trait(w["c_base"].to_numpy(), w["c_t"].to_numpy(), C.TRAIT_RHO_MIN, seed=seed, groups=w["venue"].to_list())
    arms = {}
    for name, keep in (("tick_bound", True), ("not_tick_bound", False)):
        x = w.filter(pl.col("coin").is_in(list(C.XV_TICK_BOUND)) == keep)
        arms[name] = M.spearman_trait(x["c_base"].to_numpy(), x["c_t"].to_numpy(), C.TRAIT_RHO_MIN, seed=seed + 1) if x.height >= 5 else {"n": x.height}
    return {"test": tr, "pairs": w.to_dicts(), "arms": arms,
            **trait_rule(tr.get("rho"), tr.get("p_perm"), tr.get("fisher_lo90"), tr.get("p_lt_rho_min_fisher"))}


# ========================================================================================= pins
def pins() -> dict:
    """sha256 of the sources every later read depends on (checked at the read; a change refuses unless --allow-changed)."""
    from ai_trader.agent import trend_sleeves as TS
    from ai_trader.research.microrep import common as M
    from ai_trader.research.microrep import premise as MP
    from ai_trader.research.tfrisk import dchecks as TD
    from ai_trader.research.tfrisk import stats as ST
    from ai_trader.research.v1ccost import common as V
    from ai_trader.research.v1ccost import fund as FU

    fns = {"tfrisk.house_sigma_series": TD.house_sigma_series, "tfrisk.robust_bc": TD.robust_bc, "tfrisk.burn_days_for": TD.burn_days_for,
           "tfrisk.lake_bars": TD.lake_bars, "tfrisk.stats.tfsess": ST.tfsess, "tfrisk.stats.p_upper": ST.p_upper, "tfrisk.stats.p_lower": ST.p_lower,
           "v1ccost.fund.funding_per_trade": FU.funding_per_trade, "v1ccost.fund.SymbolFunding": FU.SymbolFunding, "v1ccost.fund.load_symbols": FU.load_symbols,
           "v1ccost.er_segment_test": V.er_segment_test, "v1ccost.funding_r": V.funding_r, "v1ccost.window_end": V.window_end,
           "v1ccost.trait_test": V.trait_test, "microrep.xs_files": MP.xs_files, "microrep.basis_values": MP.basis_values,
           "microrep.xv_events": M.xv_events, "microrep.spearman_trait": M.spearman_trait, "microrep._xv_frame": MP._xv_frame,
           "trend_sleeves.walk": TS.walk, "trend_sleeves.symbol_signals": TS.symbol_signals, "trend_sleeves._path_from_bars": TS._path_from_bars}
    out = {k: C.src_sha(f) for k, f in fns.items()}
    for name in ("panel_symbol", "qlike_diff", "cluster_mean_test", "calibration", "tfsig_rule", "symbol_trades", "er_priced", "er_test", "basis_trait",
                 "trait_rule", "xv_extract_window", "coin_series_window", "window_events", "rv4hl_trait"):
        out[f"janrep.{name}"] = C.src_sha(globals()[name])
    out["janrep.session_of"] = C.src_sha(C.session_of)
    return out


def house_sigma_live_report() -> dict:
    """Report-only: the live stop-sigma spec and the hashes of its files (AUD-TFSIG-SESS-L reports any later version)."""
    from ai_trader.risk import sigma as RS

    try:
        spec = RS.spec_in_force(datetime.now(UTC))
    except Exception as e:  # noqa: BLE001 - reported
        spec = f"error {type(e).__name__}"
    return {"spec_in_force": str(spec), "risk/sigma.py": C.sha_file(C.ROOT / "src" / "ai_trader" / "risk" / "sigma.py"),
            "features/vol_models.py": C.sha_file(C.ROOT / "src" / "ai_trader" / "features" / "vol_models.py")}
