"""TFRISK premise step D-TFRISK-P (charter v3 PS-1; before registration): comparators, proxy, mechanics, metric sanity
and power. Counts and mechanics only: no statistic of AUD-SIG-TFSESS / AUD-CORR-TF / AUD-D3-TFPX is computed on its
target (pilots use crypto placebos or counts that ignore the target split).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.tfrisk.premise [comparator proxy counts sanity power]
"""

from __future__ import annotations

import math
import sys
import time

import numpy as np
import polars as pl

from . import common as C
from . import data as DA
from . import stats as ST


# ============================================================================================== (a) comparators
def comparator() -> dict:
    from ai_trader.risk.sigma import sigma_risk

    out: dict = {"checks": {}}
    sf = C.load("D-TF-SIGFN.json")
    out["sigfn_cases"] = [{k: c[k] for k in ("symbol", "freq", "as_of", "sigma_risk", "reimpl", "rel_diff")} for c in sf["cases"]]
    # the TFSESS panel's sigma at three TradFi bar opens equals risk.sigma.sigma_risk (the in-force function)
    cases = [("MSTRUSDT", C.ms(2026, 6, 15, 15)), ("TSLAUSDT", C.ms(2026, 10, 15, 15)), ("NVDAUSDT", C.ms(2026, 12, 15, 15))]
    rep = []
    for sym, t in cases:
        p = DA.tfsess_symbol(sym)
        rs = sigma_risk(sym, "1h", C.dt(t))
        bar = int(rs.bar_start.timestamp() * 1000)
        row = p.filter(pl.col("ts") == bar)
        v = float(row["sig"][0]) if row.height else float("nan")
        rep.append({"symbol": sym, "as_of": C.iso(t), "bar_start": C.iso(bar), "sigma_risk": rs.sigma, "spec": rs.spec, "panel_sig": v,
                    "rel_diff": abs(v / rs.sigma - 1) if np.isfinite(v) and rs.sigma else None})
    out["tfsess_sigma"] = rep
    out["checks"]["sigma_reproduced"] = all(r["rel_diff"] is not None and r["rel_diff"] < 1e-9 for r in rep)
    # corr: the live arithmetic on lake bars reproduces the TradFi cache row (open < t, as the live cache's window)
    cr = C.load("D-TF-CORR.json")["cache_tradfi_rows"]
    btc = DA.btc_closes()
    reps = []
    for r in cr:
        t = int(C.ms(2026, 1, 1)) if r["ts"] is None else int(np.datetime64(r["ts"].replace("Z", "")).astype("datetime64[ms]").astype(np.int64))
        a = DA.lake_bars([r["symbol"]], "1h", DA.READ_AS_OF).select(pl.col("event_ts").dt.epoch("ms").alias("ts"), pl.col("close").alias("ca"))
        j = a.join(btc, on="ts").sort("ts")
        ts = j["ts"].to_numpy().astype(np.int64)
        rl, _, n, _ = ST.corr_pair(ts, j["ca"].to_numpy(), j["cb"].to_numpy(), np.zeros(len(ts), bool), t, 720 * C.H1)
        reps.append({"symbol": r["symbol"], "cache": r["cache_corr"], "stats_corr_pair": rl, "n": n, "abs_diff": abs(rl - r["cache_corr"]) if rl is not None else None})
    out["corr"] = reps
    out["checks"]["corr_reproduced"] = bool(reps) and all(x["abs_diff"] is not None and x["abs_diff"] < 0.03 for x in reps)
    # D3: the replayed BTC state against the live journal's BTC states (decisions that read BTCUSDT)
    from ai_trader.research.gateaud import d3 as GD

    from .dchecks import live_decisions, ts_ms_of
    lines = []
    for r in live_decisions():
        g = (r["decision"] or {}).get("gates") or {}
        if g.get("jump_symbol") == "BTCUSDT" and r["src"] == "journal" and (g.get("jump") or {}).get("ratio") is not None:
            lines.append({"ts": ts_ms_of(r["ts"]), "now_ms": g.get("now_ms"), "written_ms": g.get("written_ms"), "symbol": r["symbol"],
                          "live_ratio": g["jump"]["ratio"], "live_elevated": g["jump"].get("elevated"),
                          "live_reason": g["jump"].get("reason")})
    reps = []
    if lines:
        lo = min(x["written_ms"] or x["ts"] for x in lines) - 2 * C.DAY
        hi = max(x["written_ms"] or x["ts"] for x in lines) + C.H1
        m1 = GD.read_cache(lo - 95 * C.DAY, hi).filter(pl.col("symbol") == "BTCUSDT")
        liq, _ = GD.read_liq(lo - 2 * C.DAY, hi, ["BTCUSDT"])
        _, rp = GD.panel(m1, liq, GD.releases_ms(), ["BTCUSDT"], with_minutes=True)
        for x in lines:
            # the live file at decision time was written at written_ms for as_of = the minute before it (gates as_of)
            mn = int((x["written_ms"] or x["ts"]) // C.MIN)
            row = rp.filter((pl.col("symbol") == "BTCUSDT") & (pl.col("minute") <= mn)).sort("minute").tail(1)
            v = float(row["ratio"][0]) if row.height else None
            reps.append({**x, "replay_minute": C.iso(int(row["minute"][0]) * C.MIN) if row.height else None, "replay_ratio": v,
                         "rel_diff": abs(v / x["live_ratio"] - 1) if v else None,
                         "replay_elevated": bool(row["elevated"][0]) if row.height and row["elevated"][0] is not None else None})
    out["d3_btc"] = reps
    out["d3_note"] = "GATEAUD reproduced 18 / 18 live journal states with the same replay (gateaud.premise); here the BTC states read by TradFi / fallback decisions"
    # the model state (ratio >= THRESHOLD) must match; a live fail-closed reason (stale flow, no baseline) makes the live gate
    # elevated whatever the ratio: such minutes are not BTC information and are excluded from AUD-D3-TFPX (BTC state not ok)
    out["checks"]["d3_btc_reproduced"] = bool(reps) and all((r["rel_diff"] or 1) < 0.05 and (r["replay_elevated"] == r["live_elevated"] or r["live_reason"])
                                                           for r in reps)
    C.save("premise_comparator.json", out)
    return out


# ================================================================================================== (b) proxy
def proxy() -> dict:
    """TradFi minute validity is book_cov >= 0.85 on flow_1m (flow_1m has no 3 s candle count). On the POOL symbols the
    gate's own cache has n3: agreement of (book_cov >= 0.85) with (n3 >= 17) over 2026-12-01..12-07."""
    from ai_trader.live import gates as G
    from ai_trader.research.gateaud import d3 as GD

    lo, hi = C.ms(2026, 12, 1), C.ms(2026, 12, 8)
    cache = GD.read_cache(lo, hi).with_columns(pl.col("symbol").cast(pl.Utf8))
    fm = DA.flow_minutes(list(G.POOL), lo, hi)
    j = cache.join(fm.select("symbol", "minute", "book_cov", "valid"), on=["symbol", "minute"], how="inner")
    a = (j["n3"].to_numpy() >= 17)
    b = j["valid"].to_numpy()
    agree = float((a == b).mean()) if j.height else None
    out = {"rows": j.height, "agree": agree, "n3_valid": int(a.sum()), "bookcov_valid": int(b.sum()), "both": int((a & b).sum()),
           "cache_only_rows": cache.height - j.height,
           "checks": {"validity_proxy": agree is not None and agree >= 0.95}}
    C.save("premise_proxy.json", out)
    return out


# ============================================================================================ (c) counts / mechanics
def counts() -> dict:
    tf = C.tradfi_types()
    syms = sorted(s for s in tf)
    have = []
    per = []
    for s in syms:
        p = DA.tfsess_symbol(s)
        if p.height == 0:
            continue
        have.append(s)
        p = p.filter(pl.col("sig").is_finite())
        for seg, (lo, hi) in (("IS", DA.IS), ("HO", DA.HO)):
            q = p.filter((pl.col("ts") >= lo) & (pl.col("ts") < hi))
            for ses, n in q.group_by("session").len().rows():
                per.append({"symbol": s, "type": tf[s], "seg": seg, "session": ses, "bars": n, "days": int(q["day"].n_unique())})
    df = pl.DataFrame(per)
    arm = lambda s: ("commodity" if s in DA.COMMODITY else ("forex" if tf.get(s) == "forex" else "stock_etf"))  # noqa: E731
    df = df.with_columns(pl.col("symbol").map_elements(arm, return_dtype=pl.Utf8).alias("arm"))
    tfsess = df.group_by("arm", "seg", "session").agg(pl.col("bars").sum(), pl.col("symbol").n_unique().alias("symbols")).sort("arm", "seg", "session").to_dicts()
    # AUD-CORR-TF: origins with n >= 300 and n_cash >= 60 per symbol and part (no correlation printed)
    btc = DA.btc_closes()
    origins = np.arange(DA.CORR_A[0], DA.END, C.DAY, dtype=np.int64)
    corr_counts = []
    for s in DA.CRYPTO_LINKED + DA.CORR_CONTROL:
        d = DA.corr_symbol(s, btc, origins)
        for part, (lo, hi) in (("A", DA.CORR_A), ("B", DA.CORR_B)):
            q = d.filter((pl.col("origin") >= lo) & (pl.col("origin") < hi))
            corr_counts.append({"symbol": s, "part": part, "origins": q.height, "live_ok": int(q["rho_live"].is_not_null().sum()),
                                "both_ok": int((q["rho_live"].is_not_null() & q["rho_cash"].is_not_null()).sum()),
                                "n_cash_median": float(q["n_cash"].median()) if q.height else None})
    # AUD-D3-TFPX: valid 5m bins per symbol / part; BTC state counts (state only)
    flow_syms = sorted(set(C.duck().execute(
        f"SELECT DISTINCT symbol FROM read_parquet('{C.q(C.LAKE / 'flow_1m' / 'venue=bybit' / 'category=linear' / 'date=2026-12-28')}/*.parquet')").fetchnumpy()["symbol"].tolist()) & set(tf))
    m1 = DA.flow_minutes(flow_syms)
    d3 = []
    for s in flow_syms:
        j = DA.tradfi_jumps(m1, s)
        if j.height == 0:
            d3.append({"symbol": s, "part": "all", "bins_ok": 0})
            continue
        for part, (lo, hi) in (("A", DA.D3_A), ("B", DA.D3_B)):
            q = j.filter((pl.col("bin_ms") >= lo) & (pl.col("bin_ms") < hi))
            d3.append({"symbol": s, "part": part, "bins_ok": int(q["ok"].sum()), "days": int((q["bin_ms"] // C.DAY).n_unique())})
    bs = DA.btc_state()
    st = []
    for part, (lo, hi) in (("A", DA.D3_A), ("B", DA.D3_B)):
        q = bs.filter((pl.col("bin_ms") >= lo) & (pl.col("bin_ms") < hi) & pl.col("ok"))
        st.append({"part": part, "btc_ok_bins": q.height, "btc_elevated_bins": int(q["elevated"].sum()),
                   "elevated_share": float(q["elevated"].mean()) if q.height else None})
    out = {"tfsess_symbols": have, "tfsess": tfsess, "tfsess_per_symbol": per, "corr": corr_counts, "d3_flow_symbols": flow_syms,
           "d3_bins": d3, "btc_state": st,
           "checks": {"tfsess_is_stock_etf": any(r["arm"] == "stock_etf" and r["seg"] == "IS" and r["session"] == "us_cash" and r["bars"] >= 1000 for r in tfsess),
                      "tfsess_ho_stock_etf": any(r["arm"] == "stock_etf" and r["seg"] == "HO" and r["session"] == "us_cash" and r["bars"] >= 1000 for r in tfsess),
                      "corr_partA": any(r["part"] == "A" and r["both_ok"] >= 60 for r in corr_counts if r["symbol"] in DA.CRYPTO_LINKED),
                      "corr_partB": sum(r["part"] == "B" and r["both_ok"] >= 20 for r in corr_counts if r["symbol"] in DA.CRYPTO_LINKED) >= 3,
                      "d3_btc_state": all((x["btc_ok_bins"] or 0) >= 2000 for x in st)}}
    C.save("premise_counts.json", out)
    return out


# ================================================================================================ (d) metric sanity
def sanity() -> dict:
    z = np.zeros(100)
    s = np.full(100, 0.01)
    cl = np.repeat(np.arange(10), 10)
    a = ST.tfsess(z, s, cl, n_boot=50)                     # all-zero returns: ln(0) -> nan, never -inf
    b = ST.tfsess(np.full(100, np.nan), s, cl, n_boot=50)  # empty after filtering
    c = ST.tfsess(np.random.default_rng(0).normal(0, 0.01, 100), np.full(100, 1e-12), cl, n_boot=50)   # near-zero sigma
    rl = ST.pearson(np.ones(400), np.random.default_rng(1).normal(size=400), 300)   # constant leg
    rr = ST.rr_cells(np.zeros(50, bool), np.zeros(50, bool), np.zeros(50, np.int64))  # no elevated bins
    mh = ST.mh_rr(np.zeros(50, bool), np.ones(50, bool), np.zeros(50, np.int64))
    out = {"tfsess_zero_r": {"L": a["L"], "floor_mean": a["floor_mean"]}, "tfsess_empty": b["n"], "tfsess_tiny_sigma_L": c["L"],
           "pearson_constant": rl, "rr_no_elevated": rr, "mh_degenerate": mh}
    out["checks"] = {"zero_r_nan": a["L"] is None or not np.isfinite(a["L"]), "floor_finite": np.isfinite(a["floor_mean"]),
                     "empty_ok": b["n"] == 0, "constant_none": rl is None, "rr_nan": not np.isfinite(rr[0]), "mh_nan": not np.isfinite(mh[0])}
    out["note"] = ("near-zero sigma gives a huge finite L (no floor in the registered ratio-of-sums; house sigma has no zero: "
                   "robust_bc v >= its warm-up floor); the floor arm uses (0.1 sigma)^2")
    C.save("premise_sanity.json", out)
    return out


# ======================================================================================================= (e) power
def power() -> dict:
    from statistics import NormalDist

    nd = NormalDist()
    # AUD-SIG-TFSESS pilot: the same estimator on crypto placebos (BTC, ETH, SOL) with the US session labels
    pil = {}
    for seg, (lo, hi) in (("IS", DA.IS), ("HO", DA.HO)):
        parts = [DA.tfsess_symbol(s).filter((pl.col("ts") >= lo) & (pl.col("ts") < hi)) for s in ("BTCUSDT", "ETHUSDT", "SOLUSDT")]
        p = pl.concat(parts).filter(pl.col("session") == "us_cash")
        cl = (p["symbol"] + "_" + p["day"].cast(pl.Utf8)).to_numpy()
        r = ST.tfsess(p["r"].to_numpy(), p["sig"].to_numpy(), cl, n_boot=400)
        sd = float(np.nanstd(r["boot"]))
        pil[seg] = {"n": r["n"], "clusters": r["clusters"], "boot_sd": sd, "se_an": r["se_an"]}
    cnt = C.load("premise_counts.json")
    # scale the placebo SE by sqrt(placebo clusters / target clusters); power at a true L = ln 1.5 against h0 ln 1.2
    tg = {}
    for seg in ("IS", "HO"):
        days = sum(r["days"] for r in cnt["tfsess_per_symbol"] if r["seg"] == seg and r["session"] == "us_cash"
                   and r["symbol"] not in DA.COMMODITY and C.tradfi_types().get(r["symbol"]) != "forex")
        se = pil[seg]["boot_sd"] * math.sqrt(pil[seg]["clusters"] / max(days, 1))
        tg[seg] = {"target_clusters": days, "se": se, "power_at_ln1.5": nd.cdf((math.log(1.5) - math.log(1.2)) / se - 1.645) if se > 0 else None}
    # AUD-CORR-TF pilot: D on crypto placebo pairs (no target symbol), SE of the median by the same day-block bootstrap
    btc = DA.btc_closes()
    origins = np.arange(DA.CORR_A[0], DA.END, C.DAY, dtype=np.int64)
    cp = {}
    plc = pl.concat([DA.corr_symbol(s, btc, origins) for s in ("ETHUSDT", "SOLUSDT", "XRPUSDT", "DOGEUSDT", "ADAUSDT", "LINKUSDT")])
    plc = plc.drop_nulls(["rho_live", "rho_cash"]).with_columns((pl.col("rho_cash") - pl.col("rho_live")).alias("d"))
    for part, (lo, hi) in (("A", DA.CORR_A), ("B", DA.CORR_B)):
        q = plc.filter((pl.col("origin") >= lo) & (pl.col("origin") < hi))
        b = ST.block_boot_median((q["origin"] // C.DAY).to_numpy(), q["d"].to_numpy(), n_boot=400)
        cp[part] = {"rows": q.height, "boot_sd_median": float(np.std(b)) if len(b) else None, "placebo_median_d": None}
    pw_corr = {}
    for part in ("A", "B"):
        n_t = sum(r["both_ok"] for r in cnt["corr"] if r["part"] == part and r["symbol"] in DA.CRYPTO_LINKED)
        sd = cp[part]["boot_sd_median"]
        se = sd * math.sqrt(cp[part]["rows"] / max(n_t, 1)) if sd and n_t else None
        pw_corr[part] = {"target_rows": n_t, "se": se, "power_at_0.15": nd.cdf((0.15 - 0.05) / se - 1.645) if se else None}
    # AUD-D3-TFPX: from counts only (no split by BTC state): jumps per part ignoring the state, elevated share of BTC bins
    m1 = DA.flow_minutes(cnt["d3_flow_symbols"])
    jumps = {"A": 0, "B": 0}
    bins = {"A": 0, "B": 0}
    for s in cnt["d3_flow_symbols"]:
        if s in DA.CRYPTO_LINKED + DA.CRYPTO_LINKED_EXTRA:
            continue
        j = DA.tradfi_jumps(m1, s)
        if j.height == 0:
            continue
        for part, (lo, hi) in (("A", DA.D3_A), ("B", DA.D3_B)):
            q = j.filter((pl.col("bin_ms") >= lo) & (pl.col("bin_ms") < hi) & pl.col("ok"))
            jumps[part] += int(q["y"].sum())
            bins[part] += q.height
    pw_d3 = {}
    for x in cnt["btc_state"]:
        part, sh = x["part"], x["elevated_share"] or 0
        e = jumps[part] * sh                                     # expected elevated jumps at RR 1
        ne = jumps[part] * (1 - sh)
        se = math.sqrt((1 / e + 1 / ne) * 2.0) if e > 0 and ne > 0 else None   # design effect 2 (clustered jumps)
        pw_d3[part] = {"jumps_all_states": jumps[part], "bins": bins[part], "elevated_share": sh, "se_ln_rr": se,
                       "power_tost_at_rr1": nd.cdf(math.log(1.5) / se - 1.645) if se else None}
    out = {"tfsess_placebo": pil, "tfsess_target": tg, "corr_placebo": cp, "corr_target": pw_corr, "d3": pw_d3}
    out["checks"] = {"power_computed": True}
    C.save("premise_power.json", out)
    return out


RUN = {"comparator": comparator, "proxy": proxy, "counts": counts, "sanity": sanity, "power": power}

if __name__ == "__main__":
    for name in sys.argv[1:] or list(RUN):
        t0 = time.time()
        r = RUN[name]()
        C.log(name, r.get("checks"), f"{time.time() - t0:.0f}s")
