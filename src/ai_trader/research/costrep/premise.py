"""COSTREP premise step D-COSTREP-P (charter v3 PS-1; committed before the registration): the live comparators, the
published numbers this block reuses (COSTAUD's tier means, COSTTRT's rho), counts and mechanics (flow_1m coverage and its
minute convention, eligible units per arm and part, the TradFi peg rows in COSTAUD's frozen files, the spot data and the
missing spot tick / fee schedule), metric sanity on synthetic extremes, and power. Counts and mechanics only: no proxy
value, no TradFi or spot peg cost, no spot slip and no agreement statistic on the test window is computed. The taker
pilot runs on COSTAUD's partial 2026-12-29 pilot day (00:00-06:00 UTC), outside the test window.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -W ignore -m ai_trader.research.costrep.premise comparators|repro|counts|sanity|pilot|power|all
"""

from __future__ import annotations

import json
import math
import re
import sys

import numpy as np
import polars as pl
import yaml

from ai_trader.research.costaud import common as CA
from ai_trader.research.costrep import common as C

PUB_TAKER = {"liquid": 0.36, "mid": 1.46, "illiquid": 2.91}
PUB_PEG = {"liquid": 1.75, "mid": 3.32, "illiquid": 4.17}
PUB_RHO = 0.967


def _line(path, pattern: str) -> list[int]:
    txt = (C.ROOT / path).read_text(encoding="utf-8").splitlines()
    return [i + 1 for i, s in enumerate(txt) if re.search(pattern, s)]


def _load(kind: str, columns=None) -> pl.DataFrame:
    fs = sorted((C.MEAS / kind).glob("*.parquet"))
    return pl.concat([pl.read_parquet(f, columns=columns) for f in fs], how="diagonal_relaxed")


# ====================================================================== (a) comparators
def comparators() -> dict:
    fees = yaml.safe_load((C.ROOT / "config" / "fees.yaml").read_text(encoding="utf-8"))
    risk = yaml.safe_load((C.ROOT / "config" / "risk.yaml").read_text(encoding="utf-8"))
    ls = risk["live_small"]
    checks = {
        "crypto_slippage_2.0": fees["classes"]["crypto"]["slippage_bps"] == 2.0,
        "tradfi_slippage_2.0": fees["classes"]["tradfi"]["slippage_bps"] == 2.0,
        "no_symbol_overrides": not fees.get("symbols"),
        "no_spot_class": "spot" not in fees["classes"],
        "default_class_crypto": fees.get("default_class") == "crypto",
        "peg_slip_1.3": (ls["entry"]["slip_bps"], risk["paper_entry"]["slip_bps"]) == (1.3, 1.3),
        "peg_window_15": (ls["entry"]["window_min"], risk["paper_entry"]["window_min"]) == (15, 15),
        "costaud_constants_unchanged": (CA.SLIP_BPS, CA.PEG_SLIP_BPS, CA.PEG_WINDOW_C, CA.TAKER_BPS, CA.MAKER_BPS)
        == (2.0, 1.3, 300, {"crypto": 5.5, "tradfi": 2.75}, {"crypto": 2.0, "tradfi": 0.0}),
    }
    lines = {
        "config/fees.yaml default_class": _line("config/fees.yaml", r"^default_class: crypto"),
        "config/fees.yaml crypto slippage_bps": _line("config/fees.yaml", r"^\s+slippage_bps: 2\.0\s+# per market leg"),
        "config/fees.yaml tradfi slippage_bps": _line("config/fees.yaml", r"^\s+slippage_bps: 2\.0\s+# not yet measured"),
        "config/fees.yaml symbols": _line("config/fees.yaml", r"^symbols:"),
        "config/risk.yaml slip_bps 1.3": _line("config/risk.yaml", r"slip_bps: 1\.3"),
        "config/risk.yaml window_min 15": _line("config/risk.yaml", r"window_min: 15"),
        "crates/at-risk/src/live.rs entry_bps = maker + peg slip": _line("crates/at-risk/src/live.rs", r"entry_bps = maker \+ peg slip"),
        "crates/at-risk/src/fees.rs exit_bps": _line("crates/at-risk/src/fees.rs", r"fn exit_bps"),
        "config/settings.yaml spot streams": _line("config/settings.yaml", r"category: spot"),
    }
    out = {"checks": checks, "pass": all(checks.values()), "lines": lines,
           "values": {"fees_classes": fees["classes"], "default_class": fees.get("default_class"), "live_entry": ls["entry"],
                      "paper_entry": risk["paper_entry"]}}
    C.save("premise_comparators.json", out)
    return out


# ====================================================================== (a') published numbers reused
def repro() -> dict:
    T = _load("taker", ["symbol", "t", "i", "tier", "cls", "slip"])
    cr = T.filter((pl.col("cls") == "crypto") & pl.col("slip").is_not_nan())
    taker = {n: float(cr.filter(pl.col("tier") == k)["slip"].mean()) for k, n in enumerate(CA.TIER_NAMES)}
    taker_n = {n: int(cr.filter(pl.col("tier") == k).height) for k, n in enumerate(CA.TIER_NAMES)}
    P = _load("peg", ["symbol", "i", "side", "cost"]).join(T.select("symbol", "i", "tier", "cls"), on=["symbol", "i"], how="left")
    pc = P.filter((pl.col("cls") == "crypto") & pl.col("cost").is_not_nan())
    peg = {n: float(pc.filter(pl.col("tier") == k)["cost"].mean()) for k, n in enumerate(CA.TIER_NAMES)}
    peg_n = {n: int(pc.filter(pl.col("tier") == k).height) for k, n in enumerate(CA.TIER_NAMES)}
    sr = json.loads((CA.OUT / "stats_results.json").read_text(encoding="utf-8"))
    exact_t = all(abs(taker[n] - sr["H-AUD-SLIPT"]["desc"][n]["mean"]) < 1e-9 for n in CA.TIER_NAMES)
    exact_p = all(abs(peg[n] - sr["H-AUD-SLIPT-P"]["desc"][n]["mean_cost"]) < 1e-9 for n in CA.TIER_NAMES)
    # COSTTRT's H-TRT-TAKSLIP rho: symbol-tier units with >= 200 finite decisions in each part, unit means, Spearman
    u = cr.filter(pl.col("tier") >= 0).with_columns(pl.Series("part", C.part_of(cr.filter(pl.col("tier") >= 0)["t"].to_numpy())),
                                                     (pl.col("symbol") + "|" + pl.col("tier").cast(pl.Utf8)).alias("unit"))
    g = u.group_by("unit", "part").agg(pl.len().alias("n"), pl.col("slip").mean().alias("m"))
    a = g.filter((pl.col("part") == "A") & (pl.col("n") >= 200)).select("unit", pl.col("m").alias("a"))
    b = g.filter((pl.col("part") == "B") & (pl.col("n") >= 200)).select("unit", pl.col("m").alias("b"))
    j = a.join(b, on="unit")
    rho = C.spearman(j["a"].to_numpy(), j["b"].to_numpy())
    # per-symbol top list (COSTAUD report: AKE 11.4, MOVR 9.8, VELO 9.3, BERA 7.9, MON 7.0 bp)
    ps = (cr.filter(pl.col("tier") >= 0).group_by("symbol", "tier").agg(pl.len().alias("n"), pl.col("slip").mean().alias("mean"))
          .filter(pl.col("n") >= 200).sort("mean", descending=True).head(5))
    # three dates: per-day tier means from the meas files equal those from COSTTRT's independent compact table
    ct = pl.read_parquet(C.ROOT / "data" / "research" / "costtrt" / "taker.parquet")
    dates = {}
    for dd in ("2026-11-25", "2026-12-10", "2026-12-24"):
        d0 = CA.ms(__import__("datetime").datetime.fromisoformat(dd).replace(tzinfo=C.DAY0.tzinfo))
        x = cr.filter((pl.col("t") >= d0) & (pl.col("t") < d0 + C.MS_D) & (pl.col("tier") >= 0)).group_by("tier").agg(pl.col("slip").mean()).sort("tier")
        y = ct.filter((pl.col("t") >= d0) & (pl.col("t") < d0 + C.MS_D) & pl.col("slip").is_not_nan()).group_by("tier").agg(pl.col("slip").mean()).sort("tier")
        dates[dd] = {"meas": x.to_dicts(), "costtrt": y.to_dicts(),
                     "equal": x.height == y.height and bool(np.allclose(x["slip"].to_numpy(), y["slip"].to_numpy(), atol=1e-9))}
    checks = {
        "taker_tiers_published": all(abs(round(taker[n], 2) - PUB_TAKER[n]) < 1e-9 for n in CA.TIER_NAMES),
        "taker_tiers_exact": exact_t,
        "peg_tiers_published": all(abs(round(peg[n], 2) - PUB_PEG[n]) < 1e-9 for n in CA.TIER_NAMES),
        "peg_tiers_exact": exact_p,
        "costtrt_rho": abs(round(rho, 3) - PUB_RHO) < 1e-9 and j.height == 60,
        "three_dates": all(v["equal"] for v in dates.values()),
    }
    out = {"checks": checks, "pass": all(checks.values()), "taker": taker, "taker_n": taker_n, "peg": peg, "peg_n": peg_n,
           "costtrt_rho": rho, "costtrt_units": j.height, "per_symbol_top5": ps.to_dicts(), "dates": dates}
    C.save("premise_repro.json", out)
    return out


# ====================================================================== (c) counts and mechanics
def counts() -> dict:
    out = {}
    # flow_1m coverage and minute convention
    cov = []
    for d in sorted((C.ROOT / "data" / "lake" / "flow_1m" / "venue=bybit" / "category=linear").glob("date=*")):
        fs = sorted(d.glob("*.parquet"))
        s = pl.concat([pl.scan_parquet(f).select("symbol", "event_ts", "known_ts").collect() for f in fs])
        c3 = CA.C3 / f"{d.name[5:]}.parquet"
        nc3 = pl.scan_parquet(c3).select("symbol").unique().collect().height if c3.is_file() else None
        lag = (s["known_ts"] - s["event_ts"]).dt.total_milliseconds()
        cov.append({"day": d.name[5:], "files": len(fs), "rows": s.height, "symbols": s["symbol"].n_unique(), "c3_symbols": nc3,
                    "min_known_minus_event_ms": int(lag.min()), "minute_aligned": bool((s["event_ts"].dt.epoch("ms") % 60_000 == 0).all())})
        del s
    out["flow_1m"] = {"days": len(cov), "first": cov[0]["day"], "last": cov[-1]["day"], "per_day": cov,
                      "symbols_equal_c3": all(c["symbols"] == c["c3_symbols"] for c in cov if c["c3_symbols"] is not None),
                      "minute_start_label": all(c["minute_aligned"] and c["min_known_minus_event_ms"] >= 60_000 for c in cov)}
    # MEC-C1M eligible units per arm and part (truth side counts only)
    T = _load("taker", ["symbol", "t", "i", "tier", "cls", "slip"])
    T = T.filter(((pl.col("cls") == "crypto") & (pl.col("tier") >= 0)) | (pl.col("cls") == "tradfi"))
    T = T.with_columns(pl.Series("part", C.part_of(T["t"].to_numpy())),
                       pl.when(pl.col("cls") == "tradfi").then(pl.col("symbol") + "|tf").otherwise(pl.col("symbol") + "|" + pl.col("tier").cast(pl.Utf8)).alias("unit"))
    tk = T.filter(pl.col("slip").is_not_nan()).group_by("unit", "part").agg(pl.len().alias("n"))
    out["c1m_taker_units"] = {p: int(tk.filter((pl.col("part") == p) & (pl.col("n") >= C.MIN_DEC)).height) for p in ("A", "B")}
    P = _load("peg", ["symbol", "i", "side", "cost"])
    Pd = P.group_by("symbol", "i").agg(pl.col("cost").is_not_nan().sum().alias("k")).filter(pl.col("k") == 2)
    Pd = Pd.join(T.select("symbol", "i", "unit", "part", "cls"), on=["symbol", "i"], how="inner")
    pk = Pd.group_by("unit", "part").agg(pl.len().alias("n"))
    out["c1m_peg_units"] = {p: int(pk.filter((pl.col("part") == p) & (pl.col("n") >= C.MIN_DEC)).height) for p in ("A", "B")}
    S = _load("stop", ["symbol", "i", "j", "slip"]).filter((pl.col("j") >= 0) & pl.col("slip").is_not_nan())
    S = S.join(T.select("symbol", "i", "unit"), on=["symbol", "i"], how="inner")
    S = S.with_columns(pl.Series("part", C.part_of(CA.ms(CA.DAY0) + S["j"].to_numpy().astype(np.int64) * CA.S3)))
    sk = S.group_by("unit", "part").agg(pl.len().alias("n"))
    out["c1m_stop_units_truth"] = {p: int(sk.filter((pl.col("part") == p) & (pl.col("n") >= C.MIN_TRIG)).height) for p in ("A", "B")}
    # TradFi peg rows in COSTAUD's frozen files (never analysed: costaud.stats.slipt_p and costtrt.build filter crypto)
    tf = Pd.filter(pl.col("cls") == "tradfi")
    tfs = tf.group_by("unit", "part").agg(pl.len().alias("n"))
    out["tradfi_peg"] = {"symbols": tf["unit"].n_unique(), "decisions": {p: int(tf.filter(pl.col("part") == p).height) for p in ("A", "B")},
                         "symbols_ge_200": {p: int(tfs.filter((pl.col("part") == p) & (pl.col("n") >= C.MIN_TF_PEG)).height) for p in ("A", "B")},
                         "days": {p: int(tf.filter(pl.col("part") == p).join(T.select("symbol", "i", "t"), on=["symbol", "i"]).select((pl.col("t") // C.MS_D)).n_unique()) for p in ("A", "B")},
                         "excluded": list(C.TF_EXCLUDE)}
    # spot data in the lake
    sd = []
    for d in sorted((C.ROOT / "data" / "lake" / "flow_3s" / "venue=bybit" / "category=spot").glob("date=*")):
        fs = [f for f in sorted(d.glob("*.parquet"))]
        s = pl.concat([pl.scan_parquet(f).select("symbol").collect() for f in fs])
        sd.append({"day": d.name[5:], "files": len(fs), "rows": s.height, "symbols": s["symbol"].n_unique()})
    out["spot_flow_3s"] = {"days": len(sd), "first": sd[0]["day"], "last": sd[-1]["day"], "per_day": sd,
                           "tmp_files": len(list((C.ROOT / "data" / "lake" / "flow_3s" / "venue=bybit" / "category=spot").rglob("*.tmp")))}
    out["spot_instruments_in_lake"] = 0                    # instruments table: category linear only (checked by hand, 47,380 rows)
    C.save("premise_counts.json", out)
    return out


# ====================================================================== (d) metric sanity
def sanity() -> dict:
    res = {}
    # MARE floor: truth near zero does not explode
    e = C.level_stat([3.0, 0.1], [0.0, 0.0], "mare")
    res["mare_floor"] = bool(np.allclose(e, [0.6, 0.02]))
    # constant arrays: rho NaN, agreement does not crash
    a = C.agreement(np.ones(20), np.arange(20.0), "mae", 0.5, reps=200)
    res["constant_proxy"] = bool(a.get("degenerate") and not a["pass_point"])
    # empty sample
    res["empty"] = C.agreement([], [], "mae", 0.5, reps=10)["rho"] is None
    # identical proxy: rho 1, MAE 0, pass
    x = np.linspace(0.1, 8, 50)
    b = C.agreement(x, x, "mae", 0.5, reps=500)
    res["identical_pass"] = bool(b["pass_point"] and b["p_boot"] < 0.01 and not b["fail_flag"])
    # a 1 bp bias with perfect ranks: rho passes, MAE fails
    c = C.agreement(x + 1.0, x, "mae", 0.5, reps=500)
    res["bias_fails_mae"] = bool(not c["pass_point"] and c["fail_flag"])
    # analytic companions finite at rho = 1 (clipped)
    res["fisher_rho1"] = C.fisher_p_gt(1.0, 60, 0.85) is not None and C.fisher_p_gt(1.0, 60, 0.85) < 1e-6
    res["t_zero_sd"] = C.t_p_lt(np.zeros(10), 0.5) == 0.0
    # spot tick estimator
    res["tick"] = (C.tick_from_prices([100.01, 100.02, 100.05]) == 0.01, math.isnan(C.tick_from_prices([5.0])))
    res["pass"] = all(v if isinstance(v, bool) else all(v) for v in res.values())
    C.save("premise_sanity.json", res)
    return res


# ====================================================================== (e) taker pilot outside the test window
def _rollup_1m(d: pl.DataFrame) -> pl.DataFrame:
    """Minute rollup of a c3 symbol slice with storage.flow.rollup's rules (book_cov-weighted means, OHLC, last mid)."""
    cov = pl.col("book_cov")
    w = lambda c: ((pl.col(c) * cov).sum() / cov.filter(pl.col(c).is_not_null()).sum()).alias(c)  # noqa: E731
    return (d.with_columns((pl.col("ms") // C.MS_M * C.MS_M).alias("m")).group_by("symbol", "m").agg(
        pl.col("high").max(), pl.col("low").min(), pl.col("mid").drop_nulls().last(), w("spread_bps"), w("db25"), w("da25"),
        cov.mean().alias("book_cov")).sort("symbol", "m"))


def pilot() -> dict:
    """Taker arm on COSTAUD's pilot day (2026-12-29 00:00-06:00, outside every test window): the 3 s truth (costaud taker
    rule: next candle's half spread + walk at USD 50) vs the minute proxy from a rollup of the same candles. Gives the SE
    of the per-unit absolute error; symbols with >= 20 decisions."""
    d = pl.read_parquet(CA.C3 / "pilot_2026-12-29.parquet", columns=["symbol", "ms", "mid", "low", "high", "spread_bps", "db25", "da25", "book_cov"])
    m = _rollup_1m(d)
    rows = []
    for sym, g in d.group_by("symbol"):
        g = g.sort("ms")
        msv = g["ms"].to_numpy()
        dec = np.flatnonzero(((msv + C.S3) % (300 * C.S3)) == 0)
        nxt = dec + 1
        nxt = nxt[nxt < len(msv)]
        dec = dec[: len(nxt)]
        okn = (msv[nxt] - msv[dec]) == C.S3
        dec, nxt = dec[okn], nxt[okn]
        if len(dec) < 20:
            continue
        sp, db, da = (g[c].cast(pl.Float64).to_numpy() for c in ("spread_bps", "db25", "da25"))
        truth = sp[nxt] / 2 + 0.5 * (CA.walk_bp(1.0, da[nxt]) * 50 + CA.walk_bp(1.0, db[nxt]) * 50)
        mm = m.filter(pl.col("symbol") == sym[0])
        idx = {int(k): i for i, k in enumerate(mm["m"].to_list())}
        t_dec = msv[dec] + C.S3
        k = np.array([idx.get(int(t), -1) for t in t_dec])
        okk = k >= 0
        msp, mdb, mda = (mm[c].cast(pl.Float64).to_numpy() for c in ("spread_bps", "db25", "da25"))
        prox = np.full(len(k), np.nan)
        prox[okk] = msp[k[okk]] / 2 + 0.5 * (CA.walk_bp(1.0, mda[k[okk]]) * 50 + CA.walk_bp(1.0, mdb[k[okk]]) * 50)
        f = np.isfinite(truth) & np.isfinite(prox)
        if f.sum() >= 20:
            rows.append((sym[0], float(truth[f].mean()), float(prox[f].mean())))
    t = np.array([r[1] for r in rows])
    p = np.array([r[2] for r in rows])
    e = np.abs(p - t)
    out = {"window": "2026-12-29 00:00-06:00 UTC (COSTAUD pilot file; outside the test window)", "units": len(rows),
           "decisions_per_unit": 24, "abs_err_sd": float(e.std(ddof=1)), "se_mae_at_n60": float(e.std(ddof=1) / math.sqrt(60)),
           "se_mae_at_n150": float(e.std(ddof=1) / math.sqrt(150)), "note": "pilot units are noisier than test units (24 vs >= 200 decisions); the SE is an upper reading"}
    C.save("premise_pilot.json", out)
    return out


# ====================================================================== (e) power
def power() -> dict:
    from scipy.stats import norm

    cnt = C.load("premise_counts.json")
    pil = C.load("premise_pilot.json")
    z = norm.ppf(0.90)

    def p_rho(n, rho_true):
        se = C.spearman_se_bw(rho_true, n)
        return float(norm.cdf((math.atanh(rho_true) - math.atanh(C.RHO_LOW)) / se - z))

    def p_mae(n, mae_true, sd):
        return float(norm.cdf((C.MAE_BAR - mae_true) / (sd / math.sqrt(n)) - z))

    out = {}
    for arm in ("c1m_taker_units", "c1m_peg_units"):
        nA, nB = cnt[arm]["A"], cnt[arm]["B"]
        out[arm] = {"nA": nA, "nB": nB, "power_rho_0.95": p_rho(nA, 0.95) * p_rho(nB, 0.95), "power_rho_0.93": p_rho(nA, 0.93) * p_rho(nB, 0.93),
                    "power_mae_0.25_pilot_sd": p_mae(nA, 0.25, pil["abs_err_sd"]) * p_mae(nB, 0.25, pil["abs_err_sd"])}
    nA, nB = cnt["tradfi_peg"]["symbols_ge_200"]["A"], cnt["tradfi_peg"]["symbols_ge_200"]["B"]
    # REP-TFPEG: two-way SE guess 0.3-0.5 bp (COSTAUD crypto 0.16-0.37 with more symbols); MDE = 2.49 x SE above 1.3
    out["tfpeg"] = {"symbols_ge_200": [nA, nB], "se_guess_bp": [0.3, 0.5], "mde_above_1.3_bp": [0.75, 1.25]}
    ns = 20
    out["spot_trait"] = {"coins": ns, "power_rho_0.8": float(norm.cdf((math.atanh(0.8) - math.atanh(0.3)) / C.spearman_se_bw(0.8, ns) - z)),
                         "power_rho_0.6": float(norm.cdf((math.atanh(0.6) - math.atanh(0.3)) / C.spearman_se_bw(0.6, ns) - z))}
    C.save("premise_power.json", out)
    return out


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    fns = {"comparators": comparators, "repro": repro, "counts": counts, "sanity": sanity, "pilot": pilot, "power": power}
    for k in (fns if what == "all" else [what]):
        r = fns[k]()
        print(k, json.dumps(C.jsonable(r.get("checks", r.get("pass", ""))), default=str)[:1500])
