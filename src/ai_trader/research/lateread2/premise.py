"""D-LATEREAD2-P: the LATEREAD2 premise step (charter v3 PS-1 / RB-1), before registration and before any 2027 data exists.
Reproductions, code-path equality checks, mechanics and pilot powers only; no statistic on any 2027 target.

    G=".venv/Scripts/python.exe scripts/ops/governor.py run --mb 1000 --slots light --threads 1 --name ideation12chk --"
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.lateread2.premise <step>
    steps: rv4 rv4x basis as1 as1x pegt pegtx pegty tfopen tfopenx surf surfx summary

Each step writes data/research/ideation12/lateread2/premise_<step>.json with `checks` (every one must pass, RB-1); `summary`
merges them into premise.json (all_pass, pins, powers)."""

from __future__ import annotations

import json
import math
import sys
from datetime import UTC, datetime, timedelta

import numpy as np
import polars as pl
from scipy.stats import norm

from . import common as C
from . import frozen as F

R = C.ROOT / "data" / "research"
TOL = 1e-9


def _eq(a, b, tol=TOL) -> bool:
    if a is None or b is None:
        return a is None and b is None
    return abs(float(a) - float(b)) <= tol * max(1.0, abs(float(b)))


def frame_diff(A: pl.DataFrame, B: pl.DataFrame, keys: list[str], cols: list[str]) -> dict:
    """Row-set and per-column max |diff| (NaN == NaN) of two frames joined on keys."""
    j = A.select(keys + cols).join(B.select(keys + cols), on=keys, how="full", suffix="_b", coalesce=True)
    out = {"rows_a": A.height, "rows_b": B.height, "joined": j.height}
    md = {}
    for c in cols:
        x = j[c].cast(pl.Float64).to_numpy()
        y = j[f"{c}_b"].cast(pl.Float64).to_numpy()
        both = np.isnan(x) & np.isnan(y)
        d = np.where(both, 0.0, np.abs(x - y))
        md[c] = float(np.nanmax(d)) if len(d) else 0.0
        if np.isnan(d).any():
            md[c] = float("inf")
    out["max_abs_diff"] = md
    out["equal"] = bool(A.height == B.height == j.height and all(v <= TOL for v in md.values()))
    return out


def power_rule(true: float, se: float, h0: float, mat: float) -> float:
    """P(mean_hat >= mat and the one-sided 5 % test of mean > h0 rejects), mean_hat ~ N(true, se)."""
    if not se or se <= 0:
        return float("nan")
    cut = max(mat, h0 + norm.isf(0.05) * se)
    return float(norm.sf((cut - true) / se))


# ============================================================================================ MEC-RV4-LEG
def step_rv4() -> dict:
    from ai_trader.research.microrep import common as MC
    from ai_trader.research.xvbasis import common as X

    res_leg = json.loads((R / "xvbasis" / "res_leg.json").read_text(encoding="utf-8"))
    Ls = pl.read_parquet(R / "xvbasis" / "leg_events.parquet")
    Xs = Ls.filter(pl.col("venue").is_in(list(X.VENUES_XV7)))
    rp = F.rv4_parts(Xs, "C_by_rel_60", X.SEED)
    stat_ok = all(_eq(rp[p]["mean"], res_leg["pooled"][p]["mean"]) and _eq(rp[p]["p_gt"], res_leg["pooled"][p]["p_gt"]) and
                  _eq(rp[p]["p_lt_mat"], res_leg["pooled"][p]["p_lt_mat"]) for p in ("A", "B"))
    df = pl.read_parquet(MC.OUT / "xv_minutes.parquet")
    E = pl.read_parquet(MC.OUT / "xv_events.parquet")
    L2 = F.leg_table(df, E, C.ms(MC.XV_START), C.ms(MC.XV_END))
    del df
    cols = [c for c in Ls.columns if c.split("_")[0] in ("C", "closure", "n") and c in L2.columns]
    td = frame_diff(L2, Ls, ["venue", "coin", "ms"], cols)
    # pilot powers: Part B (December) and Part A (November) bootstrap sd scaled to January's coin-days (11 coins x 31 days)
    gj = 11 * 31
    pw = {}
    for p in ("A", "B"):
        sd = res_leg["pooled"][p]["boot_sd"]
        se = sd * math.sqrt(res_leg["pooled"][p]["G"] / gj)
        pw[p] = {"pilot_boot_sd": sd, "coin_days_pilot": res_leg["pooled"][p]["G"], "se_january": se,
                 **{f"power_at_{t}": power_rule(t, se, C.RV4_H0, C.RV4_MAT) for t in (2.06, 2.5, 3.19)}}
    out = {"parent": {p: {"mean": rp[p]["mean"], "p_gt": rp[p]["p_gt"], "lb95": rp[p]["lb95"], "ub95": rp[p]["ub95"], "G": rp[p]["G"]} for p in ("A", "B")},
           "table": td, "power": pw,
           "checks": {"rv4_statistic_reproduced": stat_ok, "rv4_leg_table_equal": td["equal"]}}
    C.save("premise_rv4.json", out)
    return out


def step_rv4x() -> dict:
    """Extractor and spike equality on 2026-12-27 (one day; JANREP checked 2026-12-20)."""
    from ai_trader.research.microrep import common as MC

    day = datetime(2026, 12, 27, tzinfo=UTC)
    lo, hi = day - timedelta(hours=24), day + timedelta(days=1, hours=1, minutes=1)   # the registered 24 h warm-up
    df, ev = F.rv4_extract_events(lo, hi, (day, day + timedelta(days=1)), ["2026-12-26", "2026-12-27", "2026-12-28"])
    ref = pl.read_parquet(MC.OUT / "xv_minutes.parquet").filter((pl.col("ms") >= C.ms(day)) & (pl.col("ms") < C.ms(day + timedelta(days=1))))
    mine = df.filter((pl.col("ms") >= C.ms(day)) & (pl.col("ms") < C.ms(day + timedelta(days=1))))
    num = [c for c in ref.columns if c not in ("ms", "coin", "by_ok") and ref[c].dtype.is_numeric()]
    md = frame_diff(mine.with_columns(pl.col("by_ok").cast(pl.Float64)), ref.with_columns(pl.col("by_ok").cast(pl.Float64)), ["coin", "ms"], num + ["by_ok"])
    from ai_trader.research.janrep import frozen as JF

    t0, t1 = C.ms(lo), C.ms(hi)
    ref_win = pl.read_parquet(MC.OUT / "xv_minutes.parquet").filter((pl.col("ms") >= t0) & (pl.col("ms") < t1))
    ev_ref_win = JF.window_events(ref_win, t0, t1, C.ms(day))
    ev_ref_win = ev_ref_win.filter(pl.col("ms") < C.ms(day + timedelta(days=1)))
    ed = frame_diff(ev, ev_ref_win, ["venue", "coin", "ms"], ["exc_bp", "R"]) if ev.height else {"equal": False, "rows_a": 0}
    # against the stored continuous run (spikes since 2026-11-15): the 60-minute separation chain can differ after a 2 h warm-up
    Eref = pl.read_parquet(MC.OUT / "xv_events.parquet").filter((pl.col("ms") >= C.ms(day)) & (pl.col("ms") < C.ms(day + timedelta(days=1))))
    k = ["venue", "coin", "ms"]
    only_w = ev.join(Eref, on=k, how="anti")
    only_c = Eref.join(ev, on=k, how="anti")
    cont = {"events_window": ev.height, "events_continuous": Eref.height, "only_window": only_w.height, "only_continuous": only_c.height,
            "first_diff_minute_utc": C.iso(min(only_w["ms"].min() if only_w.height else 10**15, only_c["ms"].min() if only_c.height else 10**15))
            if (only_w.height or only_c.height) else None,
            "share_differing": (only_w.height + only_c.height) / max(Eref.height, 1)}
    out = {"day": day.date().isoformat(), "minutes": md, "events_same_window": ed, "vs_continuous_run": cont,
           "checks": {"rv4_extractor_equal_2026-12-27": md["equal"], "rv4_events_equal_same_window_2026-12-27": ed["equal"]}}
    C.save("premise_rv4x.json", out)
    return out


# ============================================================================================ TRT-BASISCTR
def step_basis() -> dict:
    from ai_trader.research.costsess import common as CS
    from ai_trader.research.xvbasis import common as X
    from ai_trader.research.xvbasis import ctr as XC

    res = json.loads((R / "xvbasis" / "res_ctr.json").read_text(encoding="utf-8"))
    A, B, _, _ = XC.read_parts()
    r = F.basisctr_trait(A, B, seed=X.SEED)
    ok = _eq(r["test"]["rho"], res["test"]["rho"]) and _eq(r["test"]["p_perm"], res["test"]["p_perm"]) and r["n_tokens"] == res["n_tokens"]
    from ai_trader.research.microrep.premise import xs_files

    base = xs_files(*C.BASIS_BASE)
    pw = {f"rho_{x}": CS.power_trait(x, res["n_tokens"]) for x in (0.6, 0.7, 0.881)}
    out = {"parent": {"rho": r["test"]["rho"], "p_perm": r["test"]["p_perm"], "fisher_lo90": r["test"]["fisher_lo90"], "n": r["n_tokens"]},
           "base_snapshots_so_far": len(base), "base_first": base[0][1] if base else None, "power_n37": pw,
           "note": "the December base overlaps the parent's Part B (12-18 .. 12-29); the January target is new",
           "checks": {"basisctr_statistic_reproduced": ok}}
    C.save("premise_basis.json", out)
    return out


# ============================================================================================ REP-AS1-SPOT
def step_as1() -> dict:
    from ai_trader.research.microrep import common as MC

    res = json.loads((R / "microrep" / "res_as1.json").read_text(encoding="utf-8"))["REP-AS1-SPOT"]["h30"]
    Hs = pl.read_parquet(MC.OUT / "as1_spot.parquet")
    rp = F.as1_spot_parts(Hs, MC.SEED)
    ok = all(_eq(rp[p]["mean"], res[p]["mean"]) and _eq(rp[p]["p_gt"], res[p]["p_gt"]) for p in ("A", "B"))
    gj = 20 * 31
    pw = {}
    for p in ("A", "B"):
        se = res[p]["boot_sd"] * math.sqrt(res[p]["G"] / gj)
        pw[p] = {"se_january": se, **{f"power_at_{t}": power_rule(t, se, C.AS1_H0, C.AS1_MAT) for t in (0.25, 0.3, 0.375)}}
    out = {"parent": {p: {"mean": rp[p]["mean"], "lb95": rp[p]["lb95"], "ub95": rp[p]["ub95"], "G": rp[p]["G"]} for p in ("A", "B")}, "power": pw,
           "checks": {"as1_spot_statistic_reproduced": ok}}
    C.save("premise_as1.json", out)
    return out


def step_as1x() -> dict:
    """AS1Stream re-run on spot 2026-12-26 .. 12-27 (12-26 = warm-up) against the stored symbol-hours of 12-27."""
    from ai_trader.research.microrep import common as MC
    from ai_trader.research.microrep import flow as MF
    from ai_trader.storage.lake import Lake

    lakes = [MF.lake()]
    arch = C.ROOT / "data" / "archive"
    if (arch / "flow_3s").is_dir():
        la = Lake(root=arch)
        la.con.execute("SET memory_limit = '400MB'")
        la.con.execute("SET threads = 1")
        lakes.append(la)
    d0 = datetime(2026, 12, 27, tzinfo=UTC)
    H = F.as1_spot_hours([d0 - timedelta(days=1), d0], d0 + timedelta(days=1), MC.AS_OF, lakes)
    lo, hi = C.ms(d0) // C.H1, C.ms(d0 + timedelta(days=1)) // C.H1
    mine = H.filter((pl.col("hour") >= lo) & (pl.col("hour") < hi))
    ref = pl.read_parquet(MC.OUT / "as1_spot.parquet").filter((pl.col("hour") >= lo) & (pl.col("hour") < hi))
    num = [c for c in ref.columns if c not in ("symbol", "hour") and ref[c].dtype.is_numeric()]
    # the last hours of 12-27 hold markouts that complete after midnight (stored run continued); compare hours before 23:00
    hi2 = hi - 1
    d = frame_diff(mine.filter(pl.col("hour") < hi2), ref.filter(pl.col("hour") < hi2), ["symbol", "hour"], num)
    dl = frame_diff(mine, ref, ["symbol", "hour"], num)
    out = {"day": d0.date().isoformat(), "hours_00_23": d, "all_hours": dl, "checks": {"as1_spot_stream_equal_2026-12-27": d["equal"]}}
    C.save("premise_as1x.json", out)
    return out


# ============================================================================================ AUD-PEGT
def step_pegt() -> dict:
    from ai_trader.research.costsess import common as CS
    from ai_trader.research.costsess import pegt as CP

    res = json.loads((R / "costsess" / "aud_pegt.json").read_text(encoding="utf-8"))
    P = pl.concat([pl.read_parquet(f) for f in sorted((R / "costsess" / "pegt_rows").glob("*.parquet"))], how="diagonal_relaxed")
    out = {"parent": {}, "power": {}}
    ok = True
    for k, nm in enumerate(("post", "asof", "m9", "m39", "m60")):
        J = CP.pair_table(P, nm)
        cmp = CP.comparison(J, CS.SEED + 1000 + 100 * k)
        for p in ("A", "B"):
            for comp in ("fill", "cost"):
                a, b = cmp["parts"][p][comp], res[nm]["parts"][p][comp]
                ok &= _eq(a["mean"], b["mean"]) and _eq(a["p_gt"], b["p_gt"])
        out["parent"][nm] = {p: {"pairs": cmp["parts"][p]["pairs"], "y_cost": cmp["parts"][p]["cost"]["mean"], "y_fill": cmp["parts"][p]["fill"]["mean"],
                                 "cost_boot_sd": cmp["parts"][p]["cost"]["boot_sd"], "fill_boot_sd": cmp["parts"][p]["fill"]["boot_sd"]} for p in ("A", "B")}
    # pilot: the m9 arm (every close, the nearest synthetic offset) scaled to January's pairs (23 coins x 186 closes)
    nj = 23 * 186
    for p in ("A", "B"):
        e = out["parent"]["m9"][p]
        se_c = e["cost_boot_sd"] * math.sqrt(e["pairs"] / nj)
        se_f = e["fill_boot_sd"] * math.sqrt(e["pairs"] / nj)
        out["power"][p] = {"se_cost_january": se_c, "se_fill_january": se_f,
                           **{f"power_cost_at_{t}": CS.power_bar(t, se_c, C.PEGT_COST_BAR) for t in (0.46, 0.65, 0.8, 1.0)},
                           **{f"power_fill_at_{t}": CS.power_bar(t, se_f, C.PEGT_FILL_BAR) for t in (0.023, 0.05)}}
    out["sign_note"] = "y_fill = fill(close) - fill(anchor) > 0 means fewer fills when posting late; the parent's post arm is +0.015 / +0.023 (the ideation wrote -0.015 / -0.023)"
    out["checks"] = {"pegt_statistic_reproduced_all_anchors": bool(ok)}
    C.save("premise_pegt.json", out)
    return out


def step_pegtx() -> dict:
    """The frozen January builder and simulator on 2026-12-20 for BTC / LINK / HYPE against COSTAUD's c3 cache and peg4h rows;
    the lake instruments' ticks against MICRO's PIT file for the 23 coins."""
    from ai_trader.research.costaud import common as CA
    from ai_trader.research.costaud import measure as M
    from ai_trader.research.costsess import common as CS
    from ai_trader.research.forward_tests import _flow_lake

    day = datetime(2026, 12, 20, tzinfo=UTC)
    syms = ["BTCUSDT", "LINKUSDT", "HYPEUSDT"]
    lake = _flow_lake(None, "300MB")
    lake.con.execute("SET threads = 1")
    cdir = C.OUT / "c3_check"
    b = F.c3_build_day(lake, day, syms, cdir, CA.AS_OF)
    mine = pl.read_parquet(cdir / f"{day.date().isoformat()}.parquet")
    ref = pl.concat([pl.scan_parquet(CA.C3 / f"{day.date().isoformat()}.parquet").filter(pl.col("symbol") == s).collect() for s in syms])
    num = [c for c in ref.columns if c not in ("symbol", "ms") and ref[c].dtype.is_numeric()]
    c3d = frame_diff(mine.with_columns(pl.col("late").cast(pl.Float64)), ref.with_columns(pl.col("late").cast(pl.Float64)), ["symbol", "ms"], num + ["late"])
    inst_m = M.instruments()
    closes = np.arange(C.ms(day) + 4 * C.H1, C.ms(day + timedelta(days=1)), 4 * C.H1, dtype=np.int64)
    anc = {"close": (closes, closes.copy())}
    sim = {}
    for s in syms:
        P = F.pegt_symbol(s, cdir, day, day + timedelta(days=1), anc, inst_m)
        f = pl.read_parquet(CA.MEAS / "full" / "peg4h" / f"{s}.parquet").filter(pl.col("t").is_in(closes.tolist()))
        sim[s] = frame_diff(P.select("t", "side", "filled", "w", "cost", "slip_fill", "chase").with_columns(pl.col("filled").cast(pl.Float64)),
                            f.select("t", "side", "filled", "w", "cost", "slip_fill", "chase").with_columns(pl.col("filled").cast(pl.Float64)),
                            ["t", "side"], ["filled", "w", "cost", "slip_fill", "chase"])
    il = F.instruments_hist(datetime(2026, 12, 29, 6, 30, tzinfo=UTC))
    t_probe = np.array([C.ms(day)], np.int64)
    ticks = {}
    for s in CS.universe_l():
        _, a = M.sym_meta(inst_m, s, t_probe)
        _, b2 = M.sym_meta(il, s, t_probe)
        ticks[s] = [float(a[0]), float(b2[0])]
    tick_ok = all(np.isfinite(v[0]) and _eq(v[0], v[1]) for v in ticks.values())
    out = {"build": b, "c3": c3d, "sim_close_rows": sim, "ticks_micro_vs_lake": ticks,
           "checks": {"pegt_c3_builder_equal_2026-12-20": c3d["equal"], "pegt_sim_equal_peg4h_2026-12-20": all(v["equal"] for v in sim.values()),
                      "pegt_lake_ticks_equal_micro": bool(tick_ok)}}
    C.save("premise_pegtx.json", out)
    return out


# ============================================================================================ MEC-TFOPEN-SLIP
def step_tfopen() -> dict:
    from ai_trader.research.tfrep import common as TC
    from ai_trader.research.tfrep import slip as TS

    res = json.loads((R / "tfrep" / "res_slip.json").read_text(encoding="utf-8"))["open"]["pooled"]
    tf, cnt = TS.tradfi_sample()
    d = TS.stock_etf(TS.label(tf))
    cash = d.filter(pl.col("session") == "us_cash")
    r = TS.ratio_cell(cash["S"].to_numpy(), TS.window_mask(cash, TS.OPEN, "us_cash"), cash["dayi"].to_numpy(), TC.SEED + 500, min_in=100, min_days=10)
    ok = _eq(r["ratio"], res["ratio"]) and _eq(r["lb95"], res["lb95"]) and _eq(r["ub95"], res["ub95"]) and _eq(r["p"], res["p"])
    mine = F.tfopen_label(tf)
    j = mine.select("t_trig", "symbol", "session", "et_min").with_row_index("k").join(
        d.select("t_trig", "symbol", "session", "et_min").with_row_index("k"), on="k", suffix="_p")
    lab_ok = bool(mine.height == d.height and (j["session"] == j["session_p"]).all() and (j["et_min"] == j["et_min_p"]).all())
    r2 = F.tfopen_stat(mine, seed=TC.SEED + 500)
    ok2 = _eq(r2["ratio"], res["ratio"]) and _eq(r2["lb95"], res["lb95"]) and _eq(r2["p"], res["p"])
    days_jf = 38            # NYSE trading days 2027-01-01 .. 02-28 (closures 01-01, 01-18, 02-15)
    se = res["boot_sd_ln"] * math.sqrt(res["days_in"] / days_jf)
    pw = {f"power_at_R_{x}": float(norm.sf((max(math.log(C.TF_RATIO_MIN), norm.isf(0.05) * se) - math.log(x)) / se)) for x in (1.41, 2.0, 2.5)}
    out = {"parent": {k: r[k] for k in ("ratio", "lb95", "ub95", "p", "p99_in", "p99_out", "n_in", "n_out", "days_in")}, "sample_counts": cnt,
           "power": {"se_ln_janfeb": se, "trading_days_janfeb": days_jf, **pw},
           "feed": {"mstape_2027_dir_exists": C.MSTAPE_2027.is_dir(), "note": "the extraction is the user's decision (TFREP / data gap 4)"},
           "checks": {"tfopen_statistic_reproduced": bool(ok), "tfopen_frozen_label_equal_2026": lab_ok, "tfopen_frozen_stat_equal": bool(ok2)}}
    C.save("premise_tfopen.json", out)
    return out


# ============================================================================================ SURF
def step_surf() -> dict:
    from ai_trader.research.surf import data as SDt
    from ai_trader.research.surf import run as SR
    from ai_trader.research.surf import scoring as SS

    res = json.loads((C.SURF_FC / "results.json").read_text(encoding="utf-8"))
    frames = {x: pl.read_parquet(C.SURF_FC / f"fc_{x}_1d.parquet") for x in SDt.ASSETS}
    t = {s: SS.dm_one_sided(SR.date_avg(frames, "ls_MIX", "ls_HAR-t", s), 1) for s in ("is", "ho")}
    ref = res["info"]["1d|MIX vs HAR-t"]
    ok = all(_eq(t[s]["t"], ref[s]["t"]) and _eq(t[s]["mean"], ref[s]["mean"]) for s in ("is", "ho"))
    pdf = F.pool_diff(frames, C.ms(SDt.CUTOFF), C.ms(datetime(2030, 1, 1, tzinfo=UTC)))
    eq_pool = bool(np.allclose(pdf["v"].to_numpy(), SR.date_avg(frames, "ls_MIX", "ls_HAR-t", "ho"), rtol=0, atol=1e-12))
    params = {f"{x}|1d": res["params"][f"{x}|1d"] for x in SDt.ASSETS}
    C.SURF_PARAMS_FILE.write_text(json.dumps(params, indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    # power: holdout pilot (180 dates) and the in-sample effect, at about 181 origins in 2027-H1
    n27 = 181
    ho = t["ho"]
    se_ho = ho["mean"] / ho["t"]
    se27 = se_ho * math.sqrt(ho["n"] / n27)
    tcrit = 1.653
    pw = {"power_at_HO_effect": float(norm.sf(tcrit - ho["mean"] / se27)), "power_at_IS_effect": float(norm.sf(tcrit - t["is"]["mean"] / se27)),
          "se_2027": se27}
    out = {"parent": {s: {k: t[s][k] for k in ("n", "mean", "sd", "t", "p_gt", "lag")} for s in ("is", "ho")}, "power": pw,
           "params_file_sha256": C.sha_file(C.SURF_PARAMS_FILE),
           "lag_note": "the parent's DM uses surf.scoring.nw_lag(n, 1) (lag 8 at n 2,342, 4 at 180); the ideation's 'NW lag 5' is replaced by the parent's rule",
           "checks": {"surf_dm_reproduced": bool(ok), "surf_pool_diff_equals_date_avg": eq_pool}}
    C.save("premise_surf.json", out)
    return out


def step_surfx() -> dict:
    """surf_frames at SURF's own read time against the stored 1d forecasts and parameters (the forward read's code path)."""
    from ai_trader.research.surf import data as SDt

    res = json.loads((C.SURF_FC / "results.json").read_text(encoding="utf-8"))
    frames, params = F.surf_frames(SDt.AS_OF)
    out = {"assets": {}}
    ok = True
    for x, f in frames.items():
        s = pl.read_parquet(C.SURF_FC / f"fc_{x}_1d.parquet").select("o", "ok", "ls_HAR-t", "ls_MIX", "ls_RND*")
        d = frame_diff(f.select("o", "ls_HAR-t", "ls_MIX", "ls_RND*"), s.select("o", "ls_HAR-t", "ls_MIX", "ls_RND*"), ["o"], ["ls_HAR-t", "ls_MIX", "ls_RND*"])
        pd_ = F.surf_params_diff({"p": params[x]}, {"p": res["params"][f"{x}|1d"]})
        out["assets"][x] = {"forecasts": d, "params_max_abs_diff": pd_, "ok_rows": int(f["ok"].sum())}
        ok &= d["max_abs_diff"]["ls_MIX"] <= 1e-9 and d["max_abs_diff"]["ls_HAR-t"] <= 1e-9 and pd_ is not None and pd_ <= 1e-9
    out["checks"] = {"surf_frames_equal_stored_1d": bool(ok)}
    C.save("premise_surfx.json", out)
    return out


def step_pegty() -> dict:
    """Functional run of the January posting / anchor / one-part code on December 2026 (counts and the parent's own pairs)."""
    from ai_trader.research.costsess import common as CS
    from ai_trader.research.costsess import pegt as CP

    lo, hi = datetime(2026, 12, 1, tzinfo=UTC), datetime(2026, 12, 29, tzinfo=UTC)
    posts = F.pegt_posts(lo, hi)
    parent = [p for p in CP.posting_times() if C.ms(lo) <= p["close_ms"] < C.ms(hi)]
    same = [(p["close_ms"], p["post_ms"]) for p in posts] == [(p["close_ms"], p["post_ms"]) for p in parent]
    anc = F.pegt_anchors(datetime(2027, 1, 1, tzinfo=UTC), datetime(2027, 2, 1, tzinfo=UTC), [])
    P = pl.concat([pl.read_parquet(f) for f in sorted((R / "costsess" / "pegt_rows").glob("*.parquet"))], how="diagonal_relaxed")
    J = CP.pair_table(P, "m9").filter(pl.col("part") == "B")
    r = F.pegt_one_part(J)
    ref = CS.mean_vs_bar(J["y_cost"].to_numpy(), J["symbol"].to_numpy(), J["day"].to_numpy(), C.PEGT_COST_BAR, seed=C.SEED + 42)
    out = {"posts_dec": len(posts), "parent_posts_dec": len(parent), "january_anchor_counts": {k: int(len(v[0])) for k, v in anc.items()},
           "one_part_on_parent_m9_partB": {"verdict": r["verdict"], "cost_mean": r["cost"]["mean"], "fill_mean": r["fill"]["mean"], "pairs": r["pairs"]},
           "checks": {"pegt_posts_rule_equal_parent_dec": bool(same and len(posts) > 0), "pegt_one_part_runs": bool(_eq(r["cost"]["mean"], ref["mean"]) and _eq(r["cost"]["p_gt"], ref["p_gt"])),
                      "pegt_january_closes_186": bool(len(anc["close"][0]) == 186 and len(anc["m13"][0]) == 186)}}
    C.save("premise_pegty.json", out)
    return out


def step_tfopenx() -> dict:
    """The 2027 event path on the 2026 TradFi MSTAPE files: each file plus COSTAUD's class (stoptape.data._cls) copied to a
    scratch directory, then tfopen_events -> tfopen_label -> tfopen_stat must reproduce MEC-TFOPEN-SLIP."""
    from ai_trader.research.stoptape import common as SC
    from ai_trader.research.stoptape import data as SD
    from ai_trader.research.tfrep import common as TC
    from ai_trader.research.tfrep import slip as TS

    res = json.loads((R / "tfrep" / "res_slip.json").read_text(encoding="utf-8"))["open"]["pooled"]
    d = C.OUT / "tfopen_check"
    syms = TS.tf_mstape_symbols()
    for s in syms:
        e = pl.read_parquet(SC.MSTAPE / f"{s}.parquet").join(SD._cls(s), on="i", how="left")
        e.write_parquet(C.guard(d / f"{s}.parquet"))
    ev = F.tfopen_events(d, 0, 10**15)
    lab = F.tfopen_label(ev)
    r = F.tfopen_stat(lab, seed=TC.SEED + 500)
    ok = _eq(r["ratio"], res["ratio"]) and _eq(r["lb95"], res["lb95"]) and _eq(r["ub95"], res["ub95"]) and _eq(r["p"], res["p"])
    out = {"symbols": len(syms), "events": ev.height, "stock_etf": lab.height, "ratio": r["ratio"], "lb95": r["lb95"], "ub95": r["ub95"], "p": r["p"],
           "checks": {"tfopen_2027_path_reproduces_parent": bool(ok)}}
    C.save("premise_tfopenx.json", out)
    return out


# ============================================================================================ summary
def summary() -> dict:
    steps = ("rv4", "rv4x", "basis", "as1", "as1x", "pegt", "pegtx", "pegty", "tfopen", "tfopenx", "surf", "surfx")
    checks, parts = {}, {}
    for s in steps:
        p = C.OUT / f"premise_{s}.json"
        if not p.is_file():
            checks[f"{s}_ran"] = False
            continue
        d = json.loads(p.read_text(encoding="utf-8"))
        parts[s] = {k: v for k, v in d.items() if k != "checks"}
        checks.update(d["checks"])
    feeds = json.loads((C.ROOT / "data" / "research" / "ideation12" / "D-LATE-FEEDS.json").read_text(encoding="utf-8"))
    out = {"ts": datetime.now(UTC).isoformat(timespec="seconds"), "checks": checks, "all_pass": bool(checks) and all(checks.values()),
           "pins": F.pins(), "late_feeds": {"floor_date": feeds["disk"]["floor_date"], "reads_at_risk": feeds["reads_at_risk"], "rate_text": feeds["rate_text"]},
           "parts": parts, "surf_params_sha256": C.sha_file(C.SURF_PARAMS_FILE) if C.SURF_PARAMS_FILE.is_file() else None}
    C.save("premise.json", out)
    return out


STEPS = {"rv4": step_rv4, "rv4x": step_rv4x, "basis": step_basis, "as1": step_as1, "as1x": step_as1x, "pegt": step_pegt, "pegtx": step_pegtx,
         "pegty": step_pegty, "tfopen": step_tfopen, "tfopenx": step_tfopenx, "surf": step_surf, "surfx": step_surfx, "summary": summary}

if __name__ == "__main__":
    for s in sys.argv[1:]:
        r = STEPS[s]()
        print(s, json.dumps(C.jsonable(r.get("checks", {})), default=str), flush=True)
