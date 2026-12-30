"""CRYSESS premise D-CRYSESS-P (charter v3 PS-1 / RB-1; committed alone before the registration). Counts, reproductions,
mechanics and power only: no coin's US-open |z| or US-session variance share is persisted across halves, and no partial,
correlation or reliability of either target is computed here.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/ops/governor.py run --mb 1000 --slots light --threads 1 \\
        --name crysess -- .venv/Scripts/python.exe -W ignore -m ai_trader.research.crysess.premise [a b c d e f assemble]

a  RB-1: TRT-SIGBIAS's partials (0.343171 / 0.511627, permutation p) rebuilt from SIGAUD's daily table (the b control's parent);
   TRT-TFGAP's partial (0.621730, n 203) rebuilt from TFTRAIT's stored tables with tftrait.premise.gap_units and halves_trait;
   the house 1h sigma of this module's pipeline equals SIGAUD's daily s1 / rv on three coins; the session-hour mapping equals
   tftrait.data.open_flags, janrep / tflate / costaud session_of on their calendars' ranges, DST and holiday spot checks, and
   the calendar equals features.seasonality.NYSE_HOLIDAYS and tflate's lists.
b  the by1h day / half tables (and the Binance arm's), panel QA.
c  counts per half for each id and arm; the later read's frozen universe (the lake's crypto 1h perps at registration) and its
   W1 counts.
d  metric sanity on synthetic / hand tables.
e  power from a counts-only pilot: placebo hours (the 03:00 ET bar; the 00:00 .. 05:00 ET block) on the same coins and days
   give the per-coin noise and between-coin variance of an hour-mean |z| and of a block's variance share; expected observed
   rho at stated true values; the IP-1 decision.
"""

from __future__ import annotations

import json
import math
import sys
from datetime import UTC, datetime

import numpy as np
import polars as pl

from ai_trader.research.crysess import common as C
from ai_trader.research.crysess import data as D

RB_COINS = ("BTCUSDT", "SOLUSDT", "HYPEUSDT")
LAKE_AS_OF = datetime(2026, 12, 30, 6, 0, tzinfo=UTC)
SHRINK = 2.0 / 3.0
TAU_OPEN = (0.05, 0.10, 0.15, 0.20)        # assumed residual between-coin SD of the true open-hour mean |z| (|z| units)
TAU_SHARE = (0.01, 0.02, 0.03)             # assumed residual between-coin SD of the true cash-hour variance share
STATED_TAU = 0.10                          # the stated power of TRT-USOPEN-CRY (and its later read): tau 0.10, kappa 2, true rho 0.41
STATED_KAPPA = 2.0                         # the open hour's |z| is larger than the placebo's, so its per-coin noise is taken as twice the placebo's


# ============================================================================ a. RB-1
def _sigaud_units() -> dict:
    from ai_trader.research.sigaud import common as SC
    from ai_trader.research.sigaud.run import MIN_ORIGINS_HALF, half_table

    F = pl.read_parquet(C.SIGAUD_OUT / "daily.parquet").with_columns(pl.col("age_d").fill_nan(None)).filter(pl.col("full") & pl.col("age_d").is_not_null())
    out = {}
    for seg, (h1, h2) in SC.HALVES.items():
        a, b = half_table(F, *h1), half_table(F, *h2)
        out[seg] = a.join(b, on="sym", suffix="_2").filter((pl.col("n") >= MIN_ORIGINS_HALF) & (pl.col("n_2") >= MIN_ORIGINS_HALF) & (pl.col("qv") > 0)
                                                            & (pl.col("qv_2") > 0) & (pl.col("age") > 0) & (pl.col("age_2") > 0))
    return out


def part_a() -> dict:
    from ai_trader.research.sigaud import common as SC
    from ai_trader.research.sigaud import stats as SS
    from ai_trader.research.sigaud.data import by1h_bars, house_series
    from ai_trader.research.tftrait import common as TC
    from ai_trader.research.tftrait.premise import gap_units

    res, checks = {}, {}
    # 1. TRT-SIGBIAS (the b control's parent)
    ref = json.loads((C.SIGAUD_OUT / "res_sigbias.json").read_text(encoding="utf-8"))["segments"]
    res["sigbias"] = {}
    for seg, j in _sigaud_units().items():
        X1 = np.column_stack([np.log(j["qv"].to_numpy()), j["lsig"].to_numpy(), np.log(j["age"].to_numpy())])
        X2 = np.column_stack([np.log(j["qv_2"].to_numpy()), j["lsig_2"].to_numpy(), np.log(j["age_2"].to_numpy())])
        p = SS.partial_spearman(j["b"].to_numpy(), X1, j["b_2"].to_numpy(), X2)
        r0 = ref[seg]["primary"]
        res["sigbias"][seg] = {"coins": j.height, "rho": p["rho"], "p_perm": p["p_perm"], "ref_rho": r0["rho"], "ref_p_perm": r0["p_perm"]}
        checks[f"a.sigbias_{seg}_exact"] = bool(p["rho"] == r0["rho"] and p["p_perm"] == r0["p_perm"] and j.height == ref[seg]["coins"])
    # 2. TRT-TFGAP (the open-hour trait on TradFi)
    tp = json.loads((C.TFTRAIT_OUT / "premise.json").read_text(encoding="utf-8"))
    g0 = json.loads((C.TFTRAIT_OUT / "res_gap.json").read_text(encoding="utf-8"))
    sp = int(tp["vov_gap_split_ms"])
    B = pl.read_parquet(C.TFTRAIT_OUT / "bars_screen.parquet")
    days = pl.read_parquet(C.TFTRAIT_OUT / "days_screen.parquet")
    j = gap_units(B, days, (TC.HO_LO, sp), (sp, TC.HO_HI)).sort("sym")
    X1 = np.column_stack([j["L_cash"].to_numpy(), j["lsig"].to_numpy()])
    X2 = np.column_stack([j["L_cash_2"].to_numpy(), j["lsig_2"].to_numpy()])
    t = TC.halves_trait(j["g"].to_numpy(), X1, j["g_2"].to_numpy(), X2, TC.GAP_TARGET, TC.CONTRA_BAR, lb_bar=TC.GAP_LB, seed=TC.SEED + 41)
    res["tfgap"] = {"n": t["n"], "rho": t["rho"], "boot_p_le_bar": t["boot"]["p_le_bar"], "boot_p10": t["boot"]["p10"], "ref_n": g0["primary"]["n"],
                    "ref_rho": g0["primary"]["rho"], "ref_boot_p_le_bar": g0["primary"]["boot"]["p_le_bar"], "pooled_h2_open_abs_z": float(j["g_2"].mean()),
                    "units_equal": j["sym"].to_list() == tp["gap_symbols"]}
    del B
    checks["a.tfgap_exact"] = bool(t["rho"] == g0["primary"]["rho"] and t["n"] == g0["primary"]["n"] and t["boot"]["p_le_bar"] == g0["primary"]["boot"]["p_le_bar"]
                                   and res["tfgap"]["units_equal"])
    # 3. the house 1h sigma of this pipeline = SIGAUD's frame (daily s1 at each origin, the 24 h RV of full windows)
    Dd = pl.read_parquet(C.SIGAUD_OUT / "daily.parquet")
    res["house"] = {}
    for s in RB_COINS:
        ref_rows = Dd.filter(pl.col("sym") == s).sort("t")
        h = house_series(by1h_bars(s))
        pos = {int(x): i for i, x in enumerate(h["ev"])}
        tt, s1, rv, full = ref_rows["t"].to_numpy(), ref_rows["s1"].to_numpy(), ref_rows["rv"].to_numpy(), ref_rows["full"].to_numpy()
        ds, dr, nf = [], [], 0
        for k, t0 in enumerate(tt):
            i = pos.get(int(t0))
            ds.append(abs(h["sig"][i] - s1[k]) if i is not None else np.inf)
            if full[k]:
                nf += 1
                dr.append(abs(float(np.sum(h["ret"][i:i + 24] ** 2)) - rv[k]))
        res["house"][s] = {"origins": len(tt), "full": nf, "max_abs_s1": float(max(ds)), "max_abs_rv": float(max(dr)) if dr else None}
        checks[f"a.house_{s}_equals_sigaud"] = bool(len(tt) > 300 and max(ds) == 0.0 and dr and max(dr) < 1e-15)
    # 4. session-hour mapping
    from ai_trader.features.seasonality import NYSE_HOLIDAYS
    from ai_trader.research.costaud import premise as CP
    from ai_trader.research.janrep import common as JC
    from ai_trader.research.tflate import common as LC
    from ai_trader.research.tftrait.data import open_flags

    h26 = np.arange(C.ms(2026, 1, 1), C.ms(2027, 1, 1), C.H1, dtype=np.int64)
    h27 = np.arange(C.ms(2026, 1, 1), C.ms(2027, 7, 1), C.H1, dtype=np.int64)
    hnd = np.arange(C.ms(2026, 11, 1), C.ms(2027, 1, 1), C.H1, dtype=np.int64)
    L26 = C.labels(h26)
    res["session"] = {"hours_2026": len(h26), "open_bars_2026": int(L26["open"].sum()), "cash_bars_2026": int(L26["cash"].sum())}
    checks["a.open_equals_tftrait_open_flags_2026"] = bool(np.array_equal(L26["open"], open_flags(h26)))
    checks["a.session_equals_janrep_2026"] = bool(np.array_equal(C.session_of(h26).astype(str), JC.session_of(h26).astype(str)))
    checks["a.session_equals_tflate_2026_2027H1"] = bool(np.array_equal(C.session_of(h27).astype(str), LC.session_of(h27).astype(str)))
    checks["a.session_equals_costaud_nov_dec_2026"] = bool(np.array_equal(C.session_of(hnd).astype(str), np.asarray(CP.session_of(hnd)).astype(str)))
    spots = {"2025-03-07 (EST)": (C.ms(2025, 3, 7, 14), True), "2025-03-10 (EDT)": (C.ms(2025, 3, 10, 13), True), "2025-03-10 14 UTC": (C.ms(2025, 3, 10, 14), False),
             "2025-10-31 (EDT)": (C.ms(2025, 10, 31, 13), True), "2025-11-03 (EST)": (C.ms(2025, 11, 3, 14), True), "2025-11-03 13 UTC": (C.ms(2025, 11, 3, 13), False),
             "2026-03-06 (EST)": (C.ms(2026, 3, 6, 14), True), "2026-03-09 (EDT)": (C.ms(2026, 3, 9, 13), True), "2025-01-09 closed": (C.ms(2025, 1, 9, 14), False),
             "2025-04-18 Good Friday": (C.ms(2025, 4, 18, 13), False), "2025-12-24 early (open still)": (C.ms(2025, 12, 24, 14), True),
             "2026-11-27 early (open still)": (C.ms(2026, 11, 27, 14), True), "2027-03-26 Good Friday": (C.ms(2027, 3, 26, 13), False),
             "2027-03-15 (EDT)": (C.ms(2027, 3, 15, 13), True), "2025-06-14 Saturday": (C.ms(2025, 6, 14, 13), False)}
    sp_ok = {k: bool(C.labels([t])["open"][0] == want) for k, (t, want) in spots.items()}
    res["session"]["open_spots"] = sp_ok
    checks["a.open_dst_holiday_spots"] = all(sp_ok.values())
    early = C.labels(np.arange(C.ms(2025, 7, 3, 13), C.ms(2025, 7, 3, 21), C.H1, dtype=np.int64))
    res["session"]["early_2025_07_03_cash_et_hours"] = early["et_hour"][early["cash"]].tolist()
    checks["a.early_close_cash_bars"] = early["et_hour"][early["cash"]].tolist() == [10, 11, 12]
    seas = {d.isoformat() for d in NYSE_HOLIDAYS if "2024-07-01" <= d.isoformat() <= "2027-12-31"}
    res["session"]["holidays_vs_seasonality"] = {"crysess_only": sorted(C.HOLIDAYS - seas), "seasonality_only": sorted(seas - C.HOLIDAYS)}
    checks["a.holidays_equal_seasonality_2024H2_2027"] = C.HOLIDAYS == seas
    lc = {d for d in LC.HOLIDAYS}
    checks["a.holidays_equal_tflate_2026_2027H1"] = {d for d in C.HOLIDAYS if "2026-01-01" <= d <= "2027-06-30"} == lc
    checks["a.early_equal_tflate_2026"] = {d for d in C.EARLY if d.startswith("2026")} == set(LC.EARLY)
    res["checks"] = checks
    C.save("premise_a.json", res)
    return res


# ============================================================================ b. tables and QA
def part_b() -> dict:
    res, checks = {}, {}
    U = D.universe()
    by = {p.stem for p in C.BY1H.glob("*.parquet")}
    res["universe"] = {"coins": len(U), "by1h_files": len(by), "pegged_in_by1h": sorted(C.PEGGED & by), "excluded_in_by1h": sorted(C.EXCLUDED & by)}
    checks["b.universe_in_by1h"] = set(U) <= by
    info = D.build_by1h()
    res["by1h"] = info
    Dy = D.load(D.DAYS)
    Hv = D.load(D.HALVES_T)
    res["qa"] = {"day_rows": Dy.height, "coins": int(Dy["sym"].n_unique()),
                 "first_day": C.iso(int(Dy["d_lo"].min())), "last_day": C.iso(int(Dy["d_lo"].max())),
                 "day_n_24_share": float((Dy["day_n"] == 24).mean()), "open_valid_share": float(Dy["open_z"].is_not_nan().mean()),
                 "early_days": int(Dy.filter(pl.col("early"))["eday"].n_unique()), "nyse_days": int(Dy["eday"].n_unique()),
                 "cash_n_values_full_days": Dy.filter((pl.col("day_n") == 24) & ~pl.col("early"))["cash_n"].unique().sort().to_list(),
                 "halves_rows": Hv.height}
    checks["b.full_day_cash_bars_6"] = res["qa"]["cash_n_values_full_days"] == [6]
    checks["b.coins_ge_700"] = res["qa"]["coins"] >= 700
    binfo = D.build_bn()
    res["bn"] = binfo
    vp = json.loads((C.VOVREP_OUT / "premise.json").read_text(encoding="utf-8"))
    res["bn"]["vovrep_bn_daily_sha_equal"] = C.sha_file(C.VOVREP_OUT / "bn_daily.parquet") == vp["bn_daily_sha256"]
    checks["b.vovrep_bn_daily_frozen"] = res["bn"]["vovrep_bn_daily_sha_equal"]
    checks["b.bn_coins_ge_150"] = binfo["coins_with_days"] >= 150
    res["checks"] = checks
    C.save("premise_b.json", res)
    return res


# ============================================================================ c. counts
def _bn_frame() -> pl.DataFrame:
    return pl.read_parquet(C.VOVREP_OUT / "bn_daily.parquet").with_columns(pl.col("age_d").fill_nan(None)).filter(
        pl.col("full") & pl.col("age_d").is_not_null() & ~pl.col("sym").is_in(sorted(C.PEGGED | C.EXCLUDED)))


def _cnt(j: pl.DataFrame, cols: tuple[str, ...]) -> dict:
    o = {"units": j.height}
    for c in cols:
        if c in j.columns and j.height:
            o[f"median_{c}"] = [float(j[c].median()), float(j[f"{c}_2"].median())]
            o[f"min_{c}"] = [int(j[c].min()), int(j[f"{c}_2"].min())]
    return o


def lake_crypto_1h() -> dict:
    """Crypto perps (instruments symbol_type '' or innovation as of LAKE_AS_OF; pegged tokens and SPYUSDT out) with Bybit LAST
    1h bars in the lake opening on or after 2026-12-01: the later read's frozen universe candidates."""
    from ai_trader.storage.lake import Lake

    lk = Lake()
    lk.con.execute("SET memory_limit = '400MB'")
    lk.con.execute("SET threads = 1")
    inst = lk.read_asof("instruments", LAKE_AS_OF, columns=["symbol", "category", "symbol_type"]).filter(pl.col("category") == "linear")
    ty = dict(zip(inst["symbol"].to_list(), inst["symbol_type"].to_list(), strict=True))
    b = lk.read_asof("bars", LAKE_AS_OF, start=datetime(2026, 12, 1, tzinfo=UTC), filters={"venue": "bybit", "price_type": "last", "freq": "1h"},
                     columns=["symbol", "event_ts"])
    per = b.group_by("symbol").agg(pl.len().alias("n"), pl.col("event_ts").max().alias("last")).sort("symbol")
    out = {"lake_1h_symbols_dec": per.height, "types": {}}
    keep = []
    for s, n, _last in per.iter_rows():
        t = ty.get(s)
        out["types"][str(t)] = out["types"].get(str(t), 0) + 1
        if t in ("", "innovation") and s not in C.PEGGED and s not in C.EXCLUDED:
            keep.append(s)
    out["crypto"] = keep
    return out


def part_c() -> dict:
    res, checks = {}, {}
    Dy, Hv, F = D.load(D.DAYS), D.load(D.HALVES_T), D.sigaud_frame()
    for seg in ("IS", "HO"):
        jo = D.units(Dy, Hv, F, seg)
        js = D.units(Dy, Hv, F, seg, share=True)
        jm = jo.filter((pl.col("n_mon") >= C.MIN_MONDAYS) & (pl.col("n_mon_2") >= C.MIN_MONDAYS))
        ja = jo.filter((pl.col("n_asia") >= C.MIN_ASIA) & (pl.col("n_asia_2") >= C.MIN_ASIA))
        res[seg] = {"usopen": _cnt(jo, ("n", "n_open")), "ushrvar": _cnt(js, ("n", "n_open", "n_days")), "monday_arm": _cnt(jm, ("n_mon",)),
                    "asia_arm": _cnt(ja, ("n_asia",)), "young_arm_units": int((jo["age"] < C.YOUNG_D).sum()),
                    "halves": [[C.iso(x) for x in h] for h in C.HALVES[seg]],
                    "nyse_days_per_half": [int(Dy.filter((pl.col("d_lo") >= lo) & (pl.col("d_hi") <= hi))["eday"].n_unique()) for lo, hi in C.HALVES[seg]]}
        checks[f"c.{seg}_usopen_units_ge_100"] = jo.height >= 100
        checks[f"c.{seg}_ushrvar_units_ge_100"] = js.height >= 100
    # Binance arm (SIGAUD's halves; controls from VOVREP's frozen bn_daily)
    Db, Hb, Fb = D.load(D.DAYS_BN), D.load(D.HALVES_BN), _bn_frame()
    res["bn_arm"] = {seg: _cnt(D.units(Db, Hb, Fb, seg), ("n", "n_open")) for seg in ("IS", "HO")}
    # later read: the frozen universe = the lake's crypto 1h perps at registration that are in by1h; W1 counts
    lc = lake_crypto_1h()
    U = set(D.universe())
    lu = sorted(s for s in lc["crypto"] if s in U)
    w1 = D.half_stats(Dy, Hv, F, "LW1", *C.L_W1).filter(pl.col("sym").is_in(lu))
    w1e = w1.filter((pl.col("n") >= C.MIN_ORIGINS_HALF) & (pl.col("qv") > 0) & (pl.col("age") > 0) & (pl.col("n_open") >= C.MIN_OPENS) & pl.col("g").is_finite())
    launch = {}
    Dd = pl.read_parquet(C.SIGAUD_OUT / "daily.parquet").with_columns(pl.col("age_d").fill_nan(None)).filter(pl.col("sym").is_in(lu) & pl.col("age_d").is_not_null())
    for s, g in Dd.group_by("sym"):
        launch[s[0]] = int(np.round(np.median(g["t"].to_numpy() - g["age_d"].to_numpy() * C.DAY)))
    res["later"] = {"lake": {k: v for k, v in lc.items() if k != "crypto"}, "lake_crypto": lc["crypto"], "not_in_by1h_universe": sorted(set(lc["crypto"]) - U),
                    "universe": lu, "universe_n": len(lu), "w1_eligible": w1e["sym"].to_list(), "w1_eligible_n": w1e.height,
                    "w1_median_opens": float(w1e["n_open"].median()) if w1e.height else None, "launch_ms": launch,
                    "w2_nyse_days": int(np.sum(C.labels(np.arange(C.L_W2[0], C.L_W2[1], C.H1, dtype=np.int64))["open"]))}
    checks["c.later_universe_ge_30"] = len(lu) >= 30
    res["checks"] = checks
    C.save("premise_c.json", res)
    return res


# ============================================================================ d. metric sanity
def part_d() -> dict:
    res, checks = {}, {}
    # hand days table: coin A, three NYSE days in [0, 3 d) style windows
    d0 = C.ms(2025, 3, 10)                                  # a Monday; ET date starts 04:00 UTC (EDT)
    Lb = C.labels(np.arange(d0, d0 + 3 * C.DAY, C.H1, dtype=np.int64))
    ev = np.arange(d0, d0 + 3 * C.DAY, C.H1, dtype=np.int64)
    z = np.full(len(ev), 0.5)
    z[Lb["open"]] = np.array([2.0, -1.0, 3.0])[: int(Lb["open"].sum())]
    ret = z * 0.01
    s = {"ev": ev, "ret": ret, "z": z, "valid": np.ones(len(ev), bool)}
    dd, hh = D.coin_tables("A", s, {"W": (d0, d0 + 3 * C.DAY)})
    oh = D.open_half(dd, hh, "W", d0, d0 + 3 * C.DAY).row(0, named=True)
    res["hand_open"] = {"n_open": oh["n_open"], "g": oh["g"], "g_mon": oh["g_mon"], "other": oh["other"]}
    want_g = float(np.mean(np.abs(z[Lb["open"]])))
    checks["d.hand_open_mean_abs_z"] = bool(abs(oh["g"] - want_g) < 1e-12 and oh["n_open"] == int(Lb["open"].sum()) and abs(oh["other"] - 0.5) < 1e-12
                                            and abs(oh["g_mon"] - 2.0) < 1e-12)
    sh = D.share_half(dd, d0 - C.DAY, d0 + 4 * C.DAY)
    full = dd.filter(pl.col("day_n") == 24)
    want_u = float(((full["cash_r2"]) / full["day_r2"]).mean()) if full.height else float("nan")
    res["hand_share"] = {"full_days": full.height, "u": float(sh["u"][0]) if sh.height else None, "want": want_u, "flat_share": 6 / 24}
    checks["d.hand_share"] = bool(sh.height == 1 and abs(float(sh["u"][0]) - want_u) < 1e-12)
    # a flat day (zero variance) is not scored
    s2 = dict(s)
    s2["ret"] = np.where(Lb["eday"] == Lb["eday"][-1], 0.0, ret)
    dz, _ = D.coin_tables("A", s2, {"W": (d0, d0 + 3 * C.DAY)})
    checks["d.zero_variance_day_dropped"] = int(D.share_half(dz, d0 - C.DAY, d0 + 4 * C.DAY)["n_days"][0]) == full.height - (1 if full.filter(pl.col("eday") == int(Lb["eday"][-1])).height else 0)
    # the rule and the trait test on planted / null synthetic traits
    rng = np.random.default_rng(C.SEED + 40)
    n = 400
    trait = rng.standard_normal(n)
    X1, X2 = rng.standard_normal((n, 4)), rng.standard_normal((n, 4))
    t_on = C.trait_test(trait + rng.standard_normal(n) + X1 @ [0.5, 0.2, 0, 0], X1, trait + rng.standard_normal(n) + X2 @ [0.5, 0.2, 0, 0], X2, reps=300, n_perm=300)
    t_off = C.trait_test(rng.standard_normal(n), X1, rng.standard_normal(n), X2, reps=300, n_perm=300)
    res["synthetic"] = {"planted_rho": t_on["rho"], "planted_pass": t_on["pass"], "null_rho": t_off["rho"], "null_fail": t_off["fail"]}
    checks["d.planted_passes"] = bool(t_on["pass"])
    checks["d.null_does_not_pass"] = bool(not t_off["pass"])
    small = C.trait_test(np.arange(8.0), np.ones((8, 1)), np.arange(8.0), np.ones((8, 1)), reps=50, n_perm=50)
    checks["d.small_n_no_verdict"] = small.get("rho") is None and not small["pass"] and not small["fail"]
    checks["d.rule_cases"] = bool(C.rule({"rho": 0.25, "boot": {"p_le_bar": 0.05, "p95": 0.4}, "fisher_lb": {"p_le_bar": 0.02}, "fisher_contra": {"ub95": 0.4}})["pass"]
                                  and not C.rule({"rho": 0.19, "boot": {"p_le_bar": 0.01, "p95": 0.4}, "fisher_lb": {"p_le_bar": 0.01}, "fisher_contra": {"ub95": 0.4}})["pass"]
                                  and C.rule({"rho": 0.0, "boot": {"p_le_bar": 0.9, "p95": 0.09}, "fisher_lb": {"p_le_bar": 0.9}, "fisher_contra": {"ub95": 0.09}})["fail"]
                                  and not C.rule({"rho": 0.0, "boot": {"p_le_bar": 0.9, "p95": 0.11}, "fisher_lb": {"p_le_bar": 0.9}, "fisher_contra": {"ub95": 0.09}})["fail"])
    checks["d.two_part_cases"] = bool(C.two_part(True, False, True, False) == ("supports", "supports", "supports")
                                      and C.two_part(False, False, True, False) == ("inconclusive", "inconclusive", "inconclusive")
                                      and C.two_part(True, False, False, True) == ("supports", "contradicts", "contradicts"))
    res["checks"] = checks
    C.save("premise_d.json", res)
    return res


# ============================================================================ e. power (placebo pilot)
def _placebo_open(Dy: pl.DataFrame, lo: int, hi: int) -> pl.DataFrame:
    d = Dy.filter((pl.col("d_lo") + C.PLACEBO_ET_HOUR * C.H1 >= lo) & (pl.col("d_lo") + C.PLACEBO_ET_HOUR * C.H1 < hi) & pl.col("plc_z").is_not_nan())
    return d.group_by("sym").agg(pl.len().alias("np"), pl.col("plc_z").mean().alias("m"), pl.col("plc_z").var().alias("w"))


def _placebo_share(Dy: pl.DataFrame, lo: int, hi: int) -> pl.DataFrame:
    d = Dy.filter((pl.col("d_lo") >= lo) & (pl.col("d_hi") <= hi) & (pl.col("day_n") == 24) & ~pl.col("early") & (pl.col("day_r2") > 0))
    d = d.with_columns((pl.col("pb_r2") / pl.col("day_r2")).alias("x"))
    return d.group_by("sym").agg(pl.len().alias("np"), pl.col("x").mean().alias("m"), pl.col("x").var().alias("w"))


def _rel(m: np.ndarray, w: np.ndarray, n: np.ndarray, X: np.ndarray | None) -> dict:
    """Between-coin variance of the coin-half placebo mean (raw, or OLS-residualised on X), its mean sampling variance w / n,
    and the reliability (between - noise) / between."""
    from ai_trader.research.tftrait.common import resid

    y = resid(m, X) if X is not None else m - m.mean()
    tot = float(np.var(y, ddof=1 + (X.shape[1] if X is not None else 0)))
    noise = float(np.mean(w / n))
    return {"between_var": tot, "noise_var": noise, "within_var": float(np.mean(w)), "trait_var": max(tot - noise, 1e-12), "reliability": max(tot - noise, 1e-12) / tot}


def part_e() -> dict:
    res, checks = {}, {}
    Dy, Hv, F = D.load(D.DAYS), D.load(D.HALVES_T), D.sigaud_frame()
    tf = C.load("premise_a.json")["tfgap"]["rho"]
    scen = {"0.30": 0.30, "tfgap_shrunk_0.41": SHRINK * tf, "ideation_0.50": 0.50}
    for hid, share in (("TRT-USOPEN-CRY", False), ("TRT-USHRVAR-CRY", True)):
        res[hid] = {}
        for seg in ("IS", "HO"):
            j = D.units(Dy, Hv, F, seg, share=share)
            rels = {"raw": [], "resid": []}
            for k, (lo, hi) in enumerate(C.HALVES[seg]):
                p = (_placebo_share if share else _placebo_open)(Dy, lo, hi)
                sfx = "" if k == 0 else "_2"
                cc = ("b", "qv", "lsig", "age", "other")
                q = j.select("sym", *[f"{c}{sfx}" for c in cc]).rename({f"{c}{sfx}": c for c in cc} if sfx else {})
                q = q.join(p, on="sym", how="inner").filter((pl.col("np") >= 10) & pl.col("w").is_not_null())
                X = np.column_stack([np.log(q["qv"].to_numpy()), q["lsig"].to_numpy(), np.log(q["age"].to_numpy())] + ([] if share else [q["b"].to_numpy(), q["other"].to_numpy()]))
                m, w, n = q["m"].to_numpy(), q["w"].to_numpy(), q["np"].to_numpy().astype(float)
                rels["raw"].append(_rel(m, w, n, None))
                rels["resid"].append(_rel(m, w, n, X))
            units = j.height
            kx = 4 if share else 5
            out = {"units": units, "k_controls": kx, "placebo": rels, "power": {}}
            for kind in ("raw", "resid"):
                r = math.sqrt(rels[kind][0]["reliability"] * rels[kind][1]["reliability"])
                out["power"][kind] = {name: {"rho_true": v, "rho_obs_expected": v * r, "power": C.power_trait(v * r, units, kx)} for name, v in scen.items()}
            # trait-SD grid: the placebo gives the per-coin noise of a coin-half mean; the target's own between-coin trait SD is
            # unknown before the test, so the power is stated at assumed residual trait SDs tau (noise x kappa allows for a
            # noisier target hour than the placebo)
            grid = {}
            for tau in (TAU_SHARE if share else TAU_OPEN):
                for kap in (1.0, 2.0):
                    rel = [tau ** 2 / (tau ** 2 + kap * h["noise_var"]) for h in rels["resid"]]
                    r = math.sqrt(rel[0] * rel[1])
                    grid[f"tau{tau}_kappa{kap:g}"] = {"reliability": rel, **{name: {"rho_obs_expected": v * r, "power": C.power_trait(v * r, units, kx)}
                                                                             for name, v in scen.items()}}
            out["power_tau_grid"] = grid
            out["power_at_observed"] = {str(x): C.power_trait(x, units, kx) for x in (0.2, 0.25, 0.3, 0.4)}
            out["fisher_se_z"] = math.sqrt(1.06 / (units - 3 - kx)) if units > 3 + kx else None
            res[hid][seg] = out
    # later read: W1 (by1h, ~ 370 NYSE days) vs W2 (2027-01-04 .. 06-25); noise from the HO placebo, the units from part c
    c = C.load("premise_c.json")["later"]
    nU = c["w1_eligible_n"]
    ho = res["TRT-USOPEN-CRY"]["HO"]["placebo"]["resid"]
    W = float(np.mean([h["within_var"] for h in ho]))
    n1, n2 = (c["w1_median_opens"] or 0.0), 0.9 * c["w2_nyse_days"]
    gl = {}
    for tau in TAU_OPEN:
        for kap in (1.0, 2.0):
            rel = [tau ** 2 / (tau ** 2 + kap * W / n1) if n1 else 0.0, tau ** 2 / (tau ** 2 + kap * W / n2)]
            r = math.sqrt(rel[0] * rel[1])
            gl[f"tau{tau}_kappa{kap:g}"] = {"reliability": rel, **{name: {"rho_obs_expected": v * r, "power": C.power_trait(v * r, nU, 5)} for name, v in scen.items()}}
    res["TRT-USOPEN-CRY-L"] = {"units_assumed": nU, "opens_assumed": [n1, n2], "within_var_placebo_HO": W, "power_tau_grid": gl,
                               "power_at_observed": {str(x): C.power_trait(x, nU, 5) for x in (0.2, 0.3, 0.4)}}
    st = f"tau{STATED_TAU}_kappa{STATED_KAPPA:g}"
    hoP = res["TRT-USOPEN-CRY"]["HO"]["power_tau_grid"][st]["tfgap_shrunk_0.41"]["power"]
    res["stated"] = {"tau": STATED_TAU, "kappa": STATED_KAPPA, "rho_true": "tfgap_shrunk_0.41",
                     "TRT-USOPEN-CRY": {s: res["TRT-USOPEN-CRY"][s]["power_tau_grid"][st]["tfgap_shrunk_0.41"]["power"] for s in ("IS", "HO")},
                     "TRT-USHRVAR-CRY": {s: res["TRT-USHRVAR-CRY"][s]["power"]["resid"]["tfgap_shrunk_0.41"]["power"] for s in ("IS", "HO")},
                     "TRT-USOPEN-CRY-L": gl[st]["tfgap_shrunk_0.41"]["power"]}
    res["ip1"] = {"TRT-USOPEN-CRY_HO_power_stated": hoP, "later_read": bool(hoP < 0.5),
                  "TRT-USHRVAR-CRY_HO_power_stated": res["stated"]["TRT-USHRVAR-CRY"]["HO"]}
    res["priors"] = {"TRT-USOPEN-CRY": min(0.4 / 3, 0.15), "TRT-USHRVAR-CRY": min(0.35 / 3, 0.15), "TRT-USOPEN-CRY-L": min(0.4 / 3, 0.15)}
    checks["e.power_computed"] = all(np.isfinite(res[h][s]["power"]["resid"]["tfgap_shrunk_0.41"]["power"]) for h in ("TRT-USOPEN-CRY", "TRT-USHRVAR-CRY") for s in ("IS", "HO"))
    res["checks"] = checks
    C.save("premise_e.json", res)
    return res


# ============================================================================ assemble
def frozen_pins() -> dict:
    from ai_trader.research.crysess import later as LT
    from ai_trader.research.crysess import run as R
    from ai_trader.research.sigaud import data as SD
    from ai_trader.research.sigaud import run as SR
    from ai_trader.research.stresscorr import data as SCD
    from ai_trader.research.tailx import data as TD
    from ai_trader.research.tftrait import common as TC
    from ai_trader.research.vovrep import data as VD

    fns = {"sigaud.data.house_series": SD.house_series, "sigaud.data.by1h_bars": SD.by1h_bars, "sigaud.run.half_table": SR.half_table,
           "tailx.data.house_frame": TD.house_frame, "tailx.data.standardise": TD.standardise, "tftrait.common.halves_trait": TC.halves_trait,
           "tftrait.common.boot_summary": TC.boot_summary, "tftrait.common.fisher": TC.fisher, "tftrait.common.resid": TC.resid,
           "tftrait.common.spearman": TC.spearman, "tftrait.common.perm_p": TC.perm_p, "vovrep.data.bn_bars": VD.bn_bars,
           "vovrep.data.coin_daily_from_bars": VD.coin_daily_from_bars, "stresscorr.data.read_bn1h": SCD.read_bn1h, "stresscorr.data.valid_bars": SCD.valid_bars,
           "crysess.common.labels": C.labels, "crysess.common._hour_label": C._hour_label, "crysess.common.eday_start_ms": C.eday_start_ms,
           "crysess.common.trait_test": C.trait_test, "crysess.common.rule": C.rule, "crysess.common.two_part": C.two_part, "crysess.common.holm": C.holm,
           "crysess.data.coin_tables": D.coin_tables, "crysess.data.open_half": D.open_half, "crysess.data.share_half": D.share_half,
           "crysess.data.half_stats": D.half_stats, "crysess.data.units": D.units, "crysess.data.X_open": D.X_open, "crysess.data.X_share": D.X_share,
           "crysess.data.sigaud_frame": D.sigaud_frame, "crysess.data.controls_half": D.controls_half,
           "crysess.run.usopen_segment": R.usopen_segment, "crysess.run.ushrvar_segment": R.ushrvar_segment, "crysess.run.usopen": R.usopen,
           "crysess.run.ushrvar": R.ushrvar, "crysess.run.verdicts": R.verdicts, "crysess.run.breakeven_open": R.breakeven_open,
           "crysess.run.breakeven_share": R.breakeven_share, "crysess.run.bn_arm": R.bn_arm, "crysess.later.read": LT.read, "crysess.later.lake_w2": LT.lake_w2}
    out = {k: C.src_sha(f) for k, f in fns.items()}
    out["constants"] = C.src_sha(C)
    for name, p in (("days", D.DAYS), ("halves", D.HALVES_T), ("days_bn", D.DAYS_BN), ("halves_bn", D.HALVES_BN)):
        out[f"file.{name}"] = C.sha_file(p)
    out["file.sigaud_daily"] = C.sha_file(C.SIGAUD_OUT / "daily.parquet")
    out["file.vovrep_bn_daily"] = C.sha_file(C.VOVREP_OUT / "bn_daily.parquet")
    out["manifest.by1h"] = C.manifest(C.BY1H)
    return out


def assemble() -> dict:
    parts = {q: C.load(f"premise_{q}.json") for q in "abcde"}
    checks = {}
    for q in "abcde":
        checks |= parts[q]["checks"]
    c, e = parts["c"], parts["e"]
    pr = {"all_pass": all(checks.values()), "checks": checks, "pins": frozen_pins(), "built": datetime.now(UTC).isoformat(timespec="seconds"),
          "ip1": e["ip1"], "later_universe": c["later"]["universe"], "later_launch_ms": c["later"]["launch_ms"],
          "units": {"TRT-USOPEN-CRY": {s: c[s]["usopen"]["units"] for s in ("IS", "HO")}, "TRT-USHRVAR-CRY": {s: c[s]["ushrvar"]["units"] for s in ("IS", "HO")}},
          "days_sha256": C.sha_file(D.DAYS), "halves_sha256": C.sha_file(D.HALVES_T), "days_bn_sha256": C.sha_file(D.DAYS_BN),
          "halves_bn_sha256": C.sha_file(D.HALVES_BN)}
    C.save("premise.json", pr)
    return pr


def main(argv: list[str]) -> None:
    todo = argv or ["all"]
    if todo == ["all"]:
        todo = list("abcde") + ["assemble"]
    fn = {"a": part_a, "b": part_b, "c": part_c, "d": part_d, "e": part_e, "assemble": assemble}
    for q in todo:
        C.log("premise", q)
        r = fn[q]()
        C.log(q, json.dumps(C.jsonable(r.get("checks", r)), default=str)[:3000])


if __name__ == "__main__":
    main(sys.argv[1:])
