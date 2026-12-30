"""D-DESKXR-P: the DESKXR premise step (charter v4 PS-1 / PS-1(d) / RB-1 / IP-1). Counts, mechanics, reproductions, null
simulations and power only: no REP-MRASIG-BN statistic (no RV24 or y on Binance is read; the panel keeps sigma and the origin
grid) and no AUD-STOPGAP-XR share is computed here.

    G=".venv/Scripts/python.exe scripts/ops/governor.py run --mb 1000 --slots light --threads 1 --name deskxr --"
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.deskxr.premise [a b c d e]

a  RB-1 MRA-SIG-2: modelrisk.sig's frozen sha; B, n, days, symbols and the bootstrap ci95 of both segments rebuilt exactly on
   the lake as of 2026-12-29 00:00 UTC; the DESKXR builder (market_frame's code path on given bars) equals market_frame's
   sigma_risk_next on three coins (the Bybit arm's code).
b  bn1h: READAUD / STRESSCORR's filler rule reproduced (VOVREP's totals 3,870,647 bars / 12,617 removed over the 180 files);
   the coins with removed filler bars equal D-BN1H-QA's six; per-segment counts of origins, days and coins (primary and arms).
c  RB-1 stop tables: STOPTAPE's per-tier part tables (n, mean, p99, shares > 25 / 35 / 45 / 60 bp) and PKTAUD's STOP_MEAN
   (LIQALL's per-tier stop slip input) rebuilt from events_slim.parquet; er_fund's stop-exit counts by tier and era equal the
   ideation's; fill mechanics (non-gap stop exits fill at the stop, gap exits beyond it), pooled booleans only.
d  PS-1(d) null simulations: N1 the printed-sigma null on the real Binance origin grid (RV24 replaced by sigma^2 x a unit-
   variance Student-t(5) sum with a common factor rho 0.5): B centred at 0, 90 % interval coverage; N2 robust_bc's own bias
   on a flat-variance Student-t(5) path through the full builder; N3 the 1h-bar gap rule on trend_sleeves.walk with known
   slips (gap at the open recovered exactly; an intrabar cross fills at the stop: the lower bound); N4 the no-slip null (fills
   at the stop) gives share 0 in every era, and the era rule's false-pass rate on a 1 % world.
e  IP-1 power: REP-MRASIG-BN from MRA-SIG-2's published SEs with its effect shrunk by a third (META3); AUD-STOPGAP-XR by
   simulation on the real rows and exit hours (iid and exit-hour-clustered gap-throughs) at 3 % and 2.33 %.
Then premise.json with every check, the pins and all_pass.
"""

from __future__ import annotations

import json
import sys

import numpy as np
import polars as pl

from ai_trader.research.deskxr import common as C
from ai_trader.research.deskxr import data as D


# ============================================================================ a: RB-1 MRA-SIG-2
def part_a() -> dict:
    from ai_trader.research.frame import market_frame
    from ai_trader.research.modelrisk import common as MC
    from ai_trader.research.modelrisk import sig as S

    res: dict = {"checks": {}}
    sha16 = C.sha_lf(C.ROOT / "src" / "ai_trader" / "research" / "modelrisk" / "sig.py")[:16]
    res["modelrisk_sig_sha16"] = sha16
    res["checks"]["a.modelrisk_sig_frozen"] = sha16 == C.MODELRISK_SIG_SHA16
    parts, same = [], {}
    for sym in MC.UNIVERSE_L:
        f = market_frame(sym, "1h", MC.READ_AS_OF, funding=False, oi=False).select("close_ts", "ret", "sigma_risk_next")
        o = S.origins_1h(f)
        parts.append(o.with_columns(pl.lit(sym).alias("symbol")).select("symbol", "ts", "t", "hour", "y_rb"))
        if sym in ("BTCUSDT", "SOLUSDT", "HYPEUSDT"):
            g = D.bybit_frame(sym, MC.READ_AS_OF).select("close_ts", pl.col("sigma_risk_next").alias("s2"))
            j = f.join(g, on="close_ts", how="full", coalesce=True)
            a, b = j["sigma_risk_next"].to_numpy(), j["s2"].to_numpy()
            both = np.isfinite(a) & np.isfinite(b)
            rel = float(np.nanmax(np.abs(a[both] / b[both] - 1))) if both.any() else None
            same[sym] = {"rows_mf": f.height, "rows_dx": g.height, "joined": j.height, "max_rel": rel,
                         "only_one_side": int((np.isfinite(a) ^ np.isfinite(b)).sum())}
        del f
        C.log("a", sym, o.height)
    p = pl.concat(parts).filter(pl.col("t") <= MC.READ_AS_OF - __import__("datetime").timedelta(hours=24))
    rep = {}
    for seg in ("IS", "HO"):
        st = S.logmean_stat(S.segment(p, seg), "y_rb")
        pub = C.MRASIG2_PUB[seg]
        rep[seg] = {k: st[k] for k in ("B", "n", "days", "symbols", "ci95", "se_analytic", "se_boot")}
        ok = (abs(st["B"] - pub["B"]) < 1e-12 and st["n"] == pub["n"] and st["days"] == pub["days"] and st["symbols"] == pub["symbols"]
              and max(abs(st["ci95"][i] - pub["ci95"][i]) for i in (0, 1)) < 1e-12 and abs(st["se_analytic"] - pub["se_analytic"]) < 1e-12)
        res["checks"][f"a.mrasig2_{seg}_reproduced"] = bool(ok)
    res["mrasig2"] = rep
    res["same_code"] = same
    res["checks"]["a.same_code_equals_market_frame"] = all(v["max_rel"] is not None and v["max_rel"] < 1e-12 and v["only_one_side"] == 0
                                                           and v["rows_mf"] == v["rows_dx"] for v in same.values())
    return res


# ============================================================================ b: bn1h QA and counts
def seg_counts(p: pl.DataFrame) -> dict:
    out = {}
    for name, (lo, hi) in {"IS": C.MRASIG_IS, "HO": (C.CUT, None), "arm_2122": C.MRASIG_ARM_2122, "arm_is_parent": C.MRASIG_ARM_IS_PARENT}.items():
        x = D.seg(p, lo, hi)
        per = x.group_by("symbol").len()
        out[name] = {"origins": x.height, "days": int(x["t"].dt.date().n_unique()) if x.height else 0, "coins": per.height,
                     "coins_ge_2000": int((per["len"] >= 2000).sum()), "coins_ge_1000": int((per["len"] >= 1000).sum()),
                     "first": str(x["t"].min()) if x.height else None, "last": str(x["t"].max()) if x.height else None}
    return out


def part_b() -> dict:
    from ai_trader.research.modelrisk import common as MC
    from ai_trader.research.vovrep import common as VC
    from ai_trader.research.vovrep import data as VD

    res: dict = {"checks": {}}
    files = sorted(p.stem for p in VC.BN1H.glob("*.parquet"))
    rows = removed = 0
    with_removed = []
    for s in files:
        _, info = VD.bn_bars(s, screen=True)
        rows += int(info["rows"])
        removed += int(info.get("removed", 0))
        if info.get("removed", 0) > 0:
            with_removed.append(s)
    res["bn1h"] = {"files": len(files), "rows": rows, "removed": removed, "coins_with_removed": with_removed}
    res["checks"]["b.filler_rule_totals_equal_vovrep"] = bool(len(files) == 180 and rows == 3870647 and removed == 12617)
    res["checks"]["b.filler_coins_equal_d_bn1h_qa"] = sorted(with_removed) == sorted(C.FILLER_COINS)
    coins = D.bn_coins(primary=False)
    p, qa = D.bn_panel(coins, keep_y=False)
    res["checks"]["b.no_y_read"] = "y_rb" not in p.columns and "rv24" not in p.columns
    prim = p.filter(~pl.col("symbol").is_in(list(C.FILLER_COINS)))
    res["counts_primary"] = seg_counts(prim)
    res["counts_with_filler_coins"] = seg_counts(p)
    res["counts_universe_L_on_binance"] = seg_counts(prim.filter(pl.col("symbol").is_in(list(MC.UNIVERSE_L))))
    res["universe_L_on_binance"] = sorted(set(prim["symbol"].unique().to_list()) & set(MC.UNIVERSE_L))
    res["coins_primary"] = len(D.bn_coins(primary=True))
    res["qa"] = qa
    res["burn_in_coins"] = sum(1 for q in qa if q["burn_in"])
    res["checks"]["b.primary_IS_HO_nonempty"] = bool(res["counts_primary"]["IS"]["coins"] >= 30 and res["counts_primary"]["HO"]["coins"] >= 100)
    by = D.by_panel(MC.UNIVERSE_L, keep_y=False)
    res["counts_bybit_same_code"] = seg_counts(by)
    del by
    # the design (the origin grid only: symbol, origin close time) for the N1 null in part d
    prim.select(pl.col("symbol").cast(pl.Categorical), "ts").write_parquet(C.guard(C.OUT / "design_bn.parquet"), compression="zstd")
    return res


# ============================================================================ c: stop tables and er_fund counts
def part_c() -> dict:
    from ai_trader.research.pktaud import common as PC
    from ai_trader.research.stoptape import common as SC

    res: dict = {"checks": {}}
    ev = pl.read_parquet(C.STOPTAPE / "events_slim.parquet")
    tabs, ok = {}, True
    for name, code, fn in (("mid", SC.MID, "res_mid.json"), ("illiquid", SC.ILL, "res_il.json")):
        pub = json.loads((C.STOPTAPE / fn).read_text(encoding="utf-8"))
        for part in SC.PARTS:
            x = ev.filter((pl.col("tier") == code) & (pl.col("part") == part))["S"].to_numpy()
            x = x[np.isfinite(x)]
            got = {"n": len(x), "mean": float(x.mean()), "p99": float(np.quantile(x, 0.99)), "share_gt25": float((x > 25).mean()),
                   "share_gt35": float((x > 35).mean()), "share_gt45": float((x > 45).mean()), "share_gt60": float((x > 60).mean())}
            want = pub["parts"][part]["desc"]
            eq = got["n"] == want["n"] and all(abs(got[k] - want[k]) < 1e-9 for k in got if k != "n")
            ok &= eq
            tabs[f"{name}_{part}"] = got | {"equal": eq}
    res["stoptape_tables"] = tabs
    res["checks"]["c.stoptape_tier_tables_reproduced"] = bool(ok)
    sm = {}
    for name, code in (("mid", SC.MID), ("illiquid", SC.ILL)):
        x = ev.filter(pl.col("tier") == code)["S"].to_numpy()
        sm[name] = float(np.nanmean(x))
    res["stop_mean"] = {"rebuilt": sm, "pktaud": {k: PC.STOP_MEAN[k] for k in ("mid", "illiquid")}}
    res["checks"]["c.pktaud_stop_mean_reproduced"] = all(abs(sm[k] - PC.STOP_MEAN[k]) < 1e-9 for k in sm)
    res["stop_p99_tape"] = PC.STOP_P99_TAPE
    res["checks"]["c.stop_p99_tape_equals_stoptape_dec"] = abs(PC.STOP_P99_TAPE["mid"] - round(tabs["mid_B"]["p99"], 2)) < 1e-9 \
        and abs(PC.STOP_P99_TAPE["illiquid"] - round(tabs["illiquid_B"]["p99"], 2)) < 1e-9
    d = pl.read_parquet(C.ER_FUND)
    res["er_fund_sha256"] = C.sha_file(C.ER_FUND)
    res["checks"]["c.er_fund_4941"] = d.height == 4941
    s = D.stop_rows(d)
    cnt = {t: {e: int(s.filter((pl.col("tier") == t) & (pl.col("era") == e)).height) for e in ("E2122", "E2324", "E2526", "HO")} for t in C.STOPGAP_COUNTS}
    res["stop_counts"] = cnt
    res["stop_counts_pre2021"] = int(s.filter(pl.col("era") == "pre").height)
    res["checks"]["c.stop_counts_equal_ideation"] = cnt == C.STOPGAP_COUNTS
    ng, g = s.filter(~pl.col("gap")), s.filter(pl.col("gap"))
    res["checks"]["c.nongap_stops_fill_at_stop"] = bool((ng["exit"] == ng["stop"]).all())
    res["checks"]["c.gap_stops_fill_beyond"] = bool((g["slip_bp"] > 0).all())
    # exit-hour clusters (co-stops) per era: a mechanics count used by the power simulation
    mid = s.filter(pl.col("tier") == "mid")
    res["mid_exit_hours"] = {e: int(mid.filter(pl.col("era") == e)["exit_ms"].n_unique()) for e in ("E2122", "E2324", "E2526", "HO")}
    res["mid_exit_weeks"] = {e: int(mid.filter(pl.col("era") == e)["xweek"].n_unique()) for e in ("E2122", "E2324", "E2526", "HO")}
    return res


# ============================================================================ d: PS-1(d) null simulations
def _t5(rng, size) -> np.ndarray:
    return rng.standard_t(5, size) / np.sqrt(5.0 / 3.0)


def null_n1(reps: int = 20, boot_reps: int = 5, rho: float = 0.5) -> dict:
    """Printed-sigma null on the real Binance origin grid: y = mean of 24 squared unit-variance draws on the coin's hourly grid
    (common factor rho); B through modelrisk.sig's cells / analytic / two-way bootstrap."""
    from ai_trader.research.modelrisk import sig as S

    des = pl.read_parquet(C.OUT / "design_bn.parquet").with_columns(pl.col("symbol").cast(pl.String),
                                                                      pl.from_epoch("ts", time_unit="ms").dt.replace_time_zone("UTC").alias("t"))
    t0 = C.ms(C.MRASIG_IS[0])
    t_end = int(des["ts"].max()) + 25 * C.H1
    nh = (t_end - t0) // C.H1 + 1
    syms = sorted(des["symbol"].unique().to_list())
    si = {s: i for i, s in enumerate(syms)}
    sidx = np.array([si[s] for s in des["symbol"].to_list()], dtype=np.int32)
    hidx = ((des["ts"].to_numpy() - t0) // C.H1).astype(np.int64)
    out = {"IS": [], "HO": []}
    cover = {"IS": [], "HO": []}
    rng = np.random.default_rng(C.SEED + 41)
    for r in range(reps):
        f = _t5(rng, nh)
        ys = np.empty(len(des))
        for j in range(len(syms)):
            z = np.sqrt(rho) * f + np.sqrt(1 - rho) * _t5(rng, nh)
            cs = np.r_[0.0, np.cumsum(z * z)]
            m = sidx == j
            h = hidx[m]
            ys[m] = (cs[h + 25] - cs[h + 1]) / 24.0          # bars closing t+1h .. t+24h are grid hours h+1 .. h+24
        df = des.select("symbol", "t").with_columns(pl.Series("y_rb", ys))
        for seg, (lo, hi) in (("IS", C.MRASIG_IS), ("HO", (C.CUT, None))):
            x = D.seg(df, lo, hi)
            Sx, Nx, _, _ = S.cells(x, "y_rb")
            an = S.analytic_logmean(Sx, Nx)
            out[seg].append(an["B"])
            if r < boot_reps:
                dr = S.boot_logmean(Sx, Nx, n_boot=400, seed=C.SEED + 100 + r)
                cover[seg].append(bool(np.nanquantile(dr, 0.05) <= 0.0 <= np.nanquantile(dr, 0.95)))
        C.log("N1 rep", r, out["IS"][-1], out["HO"][-1])
    res = {}
    for seg in ("IS", "HO"):
        b = np.array(out[seg])
        res[seg] = {"mean_B": float(b.mean()), "sd_B": float(b.std(ddof=1)), "max_abs_B": float(np.abs(b).max()), "cover90": cover[seg]}
    res["rho"] = rho
    res["reps"] = reps
    return res


def null_n2(coins: int = 8, hours: int = 24 * 365 * 3) -> dict:
    """robust_bc's own bias on a flat-variance Student-t(5) path (sigma 1 % per hour) through the DESKXR builder."""
    from datetime import timedelta

    from ai_trader.research.modelrisk import sig as S

    rng = np.random.default_rng(C.SEED + 42)
    parts = []
    for k in range(coins):
        r = 0.01 * _t5(rng, hours)
        c = 100.0 * np.exp(np.cumsum(r))
        o = np.r_[100.0, c[:-1]]
        ev = [C.BN_FILE_START + timedelta(hours=i) for i in range(hours)]
        bars = pl.DataFrame({"event_ts": ev, "open": o, "high": np.maximum(o, c), "low": np.minimum(o, c), "close": c}).with_columns(
            pl.col("event_ts").dt.cast_time_unit("ms").dt.replace_time_zone("UTC")).with_columns(
            (pl.col("event_ts") + pl.duration(hours=1)).alias("close_ts"))
        f = D.frame_from_bars(bars, False)
        parts.append(D.origins(f, f"SYN{k}"))
    p = pl.concat(parts)
    st = S.logmean_stat(p, "y_rb")
    return {"B": st["B"], "ci90": st["ci90"], "n": st["n"], "coins": coins, "hours": hours, "sigma_true": 0.01,
            "mean_sigma_ratio": float((p["sigma_1h"] / 0.01).mean())}


def null_n3() -> dict:
    """The 1h-bar gap rule on trend_sleeves.walk with known slips (long and short)."""
    from ai_trader.agent import trend_sleeves as TS

    cases = []
    for side in (1, -1):
        for x_bp in (5.0, 20.0, 35.0, 35.5, 60.0, 150.0):
            for kind in ("gap", "intrabar"):
                sig = 0.01
                close_ms = np.array([0, 4 * C.H1, 8 * C.H1, 12 * C.H1], dtype=np.int64)
                close = np.array([100.0, 100.0, 100.0, 100.0])
                s = np.array([side * 1.0, side * 1.0, side * 1.0, side * 1.0])
                sigma = np.full(4, sig)
                stop = 100.0 * np.exp(-side * TS.STOP_K * sig)
                ts = np.arange(0, 12 * C.H1, C.H1, dtype=np.int64)
                o = np.full(len(ts), 100.0)
                h = np.full(len(ts), 100.2)
                lo = np.full(len(ts), 99.8)
                i = 6
                beyond = stop * (1 - side * x_bp / 1e4)
                if kind == "gap":
                    o[i] = beyond
                else:
                    o[i] = stop * (1 + side * 0.001)        # opens inside, trades through intrabar to `beyond`
                h[i] = max(o[i], beyond) + 0.01 if side < 0 else max(o[i], stop) + 0.01
                lo[i] = min(o[i], beyond) - 0.01 if side > 0 else min(o[i], stop) - 0.01
                w = TS.walk(close_ms, close, s, sigma, {"ts": ts, "o": o, "h": h, "l": lo})
                tr = [t for t in w["trades"] if t["why"] == "stop"]
                got = float(C.gap_slip_bp(np.array([tr[0]["side"]]), np.array([tr[0]["stop"]]), np.array([tr[0]["exit"]]))[0]) if tr else None
                want = x_bp if kind == "gap" else 0.0
                cases.append({"side": side, "x_bp": x_bp, "kind": kind, "measured": got, "want": want, "gap_flag": bool(tr[0]["gap"]) if tr else None,
                              "ok": bool(tr and abs(got - want) < 1e-6 and tr[0]["gap"] == (kind == "gap"))})
    return {"cases": cases, "all_ok": all(c["ok"] for c in cases)}


def null_n4(sims: int = 500) -> dict:
    """No-slip null and the era rule's false-pass rate on a 1 % world (iid), real mid rows and exit weeks."""
    s = D.stop_rows()
    mid = s.filter(pl.col("tier") == "mid")
    noslip = {}
    for e in ("E2122", "E2324", "E2526", "HO"):
        x = mid.filter(pl.col("era") == e)
        slip0 = C.gap_slip_bp(x["side"].to_numpy(), x["stop"].to_numpy(), x["stop"].to_numpy())
        noslip[e] = float((slip0 > C.TIER_THR["mid"]).mean())
    rng = np.random.default_rng(C.SEED + 44)
    fp = {}
    for e in ("E2122", "E2324", "E2526"):
        x = mid.filter(pl.col("era") == e)
        wk = x["xweek"].to_numpy()
        k = 0
        for i in range(sims):
            ee = (rng.random(x.height) < C.SHARE_BAR).astype(float)
            r = C.share_rule(ee, wk, seed=C.SEED + 1000 + i, n_boot=400)
            k += int(r["pass"])
        fp[e] = k / sims
    return {"noslip_share": noslip, "false_pass_1pct": fp}


def part_d() -> dict:
    res: dict = {"checks": {}}
    n1 = null_n1()
    res["N1"] = n1
    res["checks"]["d.N1_B_centred"] = all(abs(n1[s]["mean_B"]) < 0.02 for s in ("IS", "HO"))
    res["checks"]["d.N1_coverage"] = sum(n1["IS"]["cover90"] + n1["HO"]["cover90"]) >= 8
    n2 = null_n2()
    res["N2"] = n2
    res["checks"]["d.N2_reported"] = n2["B"] is not None and np.isfinite(n2["B"])
    n3 = null_n3()
    res["N3"] = n3
    res["checks"]["d.N3_gap_rule_exact"] = n3["all_ok"]
    n4 = null_n4()
    res["N4"] = n4
    res["checks"]["d.N4_noslip_zero"] = all(v == 0.0 for v in n4["noslip_share"].values())
    res["checks"]["d.N4_false_pass_le_0.10"] = all(v <= 0.10 for v in n4["false_pass_1pct"].values())
    return res


# ============================================================================ e: power
def part_e(sims: int = 400) -> dict:
    res: dict = {}
    pub = C.MRASIG2_PUB
    eff = {s: pub[s]["B"] * 2 / 3 for s in ("IS", "HO")}
    pw = {}
    for name, b_is, b_ho in (("shrunk_third", eff["IS"], eff["IS"]), ("spec_0.15", 0.15, 0.15), ("bybit_point", pub["IS"]["B"], pub["HO"]["B"])):
        se_is, se_ho = pub["IS"]["se_boot"], pub["HO"]["se_boot"]
        p_is = C.norm_cdf((b_is - (C.NULL_EDGE + 1.959964 * se_is)) / se_is) if b_is - (C.NULL_EDGE + 1.959964 * se_is) > -10 else 0.0
        thr_ho = max(C.BAR, C.NULL_EDGE + 1.644854 * se_ho)
        p_ho = C.norm_cdf((b_ho - thr_ho) / se_ho)
        pw[name] = {"B_true": [b_is, b_ho], "power_IS": p_is, "power_HO": p_ho, "joint": p_is * p_ho}
    res["mrasig_bn"] = {"planning_se": {"IS": pub["IS"]["se_boot"], "HO": pub["HO"]["se_boot"]},
                        "note": "MRA-SIG-2's two-way bootstrap SEs (23 Bybit coins); Binance has 5-7x the coins but the day component dominates (se_day 0.025 / 0.074), so these are conservative",
                        "power": pw, "ho_power_lt_0.5_at_spec_effect": pw["spec_0.15"]["power_HO"] < 0.5}
    s = D.stop_rows()
    mid = s.filter(pl.col("tier") == "mid")
    rng = np.random.default_rng(C.SEED + 45)
    out = {}
    for p_true in (0.03, 0.0233):
        per, per_cl = {}, {}
        for e in ("E2122", "E2324", "E2526", "HO"):
            x = mid.filter(pl.col("era") == e)
            wk = x["xweek"].to_numpy()
            hr = x["exit_ms"].to_numpy()
            uh, inv = np.unique(hr, return_inverse=True)
            k_iid = k_cl = 0
            for i in range(sims):
                ee = (rng.random(x.height) < p_true).astype(float)
                k_iid += int(C.share_rule(ee, wk, seed=C.SEED + 2000 + i, n_boot=400)["pass"])
                eh = (rng.random(len(uh)) < p_true)[inv].astype(float)   # every stop exiting in the same hour gaps together
                k_cl += int(C.share_rule(eh, wk, seed=C.SEED + 3000 + i, n_boot=400)["pass"])
            per[e], per_cl[e] = k_iid / sims, k_cl / sims
        out[str(p_true)] = {"iid": per, "exit_hour_clustered": per_cl,
                            "joint_iid": float(np.prod([per[e] for e in ("E2122", "E2324", "E2526")])),
                            "joint_clustered": float(np.prod([per_cl[e] for e in ("E2122", "E2324", "E2526")]))}
    res["stopgap"] = out
    res["stopgap_ho_power_lt_0.5"] = out["0.03"]["exit_hour_clustered"]["HO"] < 0.5
    return res


# ============================================================================ pins
FROZEN_SRC = ("src/ai_trader/research/deskxr/common.py", "src/ai_trader/research/deskxr/data.py", "src/ai_trader/research/deskxr/run.py",
              "src/ai_trader/research/deskxr/later.py", "src/ai_trader/research/modelrisk/sig.py", "src/ai_trader/research/modelrisk/common.py",
              "src/ai_trader/research/vovrep/data.py", "src/ai_trader/research/vovrep/common.py", "src/ai_trader/research/stresscorr/data.py",
              "src/ai_trader/research/frame.py", "src/ai_trader/features/vol_models.py", "src/ai_trader/agent/trend_sleeves.py",
              "src/ai_trader/research/pktaud/ermeas.py", "src/ai_trader/research/pktaud/common.py")
FROZEN_DATA = ("data/research/v1ccost/er_fund.parquet", "data/research/stoptape/events_slim.parquet")


def pins() -> dict:
    out = {p: C.sha_lf(C.ROOT / p) for p in FROZEN_SRC}
    out |= {p: C.sha_file(C.ROOT / p) for p in FROZEN_DATA}
    return out


def main(parts: list[str]) -> None:
    fn = {"a": part_a, "b": part_b, "c": part_c, "d": part_d, "e": part_e}
    for k in parts:
        C.log("part", k)
        C.save(f"premise_{k}.json", fn[k]())
    if all(C.exists(f"premise_{k}.json") for k in fn):
        checks = {}
        for k in fn:
            checks |= C.load(f"premise_{k}.json").get("checks", {})
        pr = {"checks": checks, "all_pass": all(checks.values()), "pins": pins(), "version": C.VERSION}
        pr["n_pins"] = len(pr["pins"])
        C.save("premise.json", pr)
        C.log("all_pass", pr["all_pass"], [k for k, v in checks.items() if not v])


if __name__ == "__main__":
    main(sys.argv[1:] or ["a", "b", "c", "d", "e"])
