"""FUNDDECAY premise step D-FUNDDECAY-P (charter v3 PS-1 / RB-1; before registration). Reproductions, data QA, restated
counts, synthetic metric checks, pilot powers and code pins only: no statistic on any FUNDDECAY target (no realised funding
of an allperp Bybit origin and no Deribit realised / decay-cost ratio is read).

    G=".venv/Scripts/python.exe scripts/ops/governor.py run --mb 800 --slots light --threads 1 --name funddecay --"
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.funddecay.premise [parts]

parts: repro (a), qa (b/c), synth (d), pilot (e), pins (f), merge. Each writes data/research/funddecay/premise_<part>.json;
merge writes premise.json (all_pass = every check of every part).
"""

from __future__ import annotations

import gc
import json
import math
import sys

import numpy as np
import polars as pl

from . import common as C
from . import data as D

PARTS = ("repro", "qa", "synth", "pilot", "pins")
READAUD = C.ROOT / "data" / "research" / "readaud"
DESKAUD2 = C.ROOT / "data" / "research" / "deskaud2" / "out"
DBTFUND = C.ROOT / "data" / "research" / "dbtfund"
IDEA14 = C.ROOT / "data" / "research" / "ideation14"


def _close(a, b, tol=1e-9) -> bool:
    return a is not None and b is not None and abs(float(a) - float(b)) <= tol * max(1.0, abs(float(b)))


def _save(part: str, checks: dict, info: dict) -> dict:
    out = {"part": part, "checks": {k: bool(v) for k, v in checks.items()}, "all_pass": all(checks.values()), **info}
    C.save(f"premise_{part}.json", out)
    C.log(part, "all_pass", out["all_pass"], {k: v for k, v in checks.items() if not v})
    return out


def fphiqa_segment(t):
    """D-FPHI-QA's origin windows (IS 2025-03-01 .. 2026-06-29, HO 2026-07-01 .. 12-21), for its reproduction only."""
    return C.segment(t, C.IS_FIRST, C.ms(2026, 6, 29), C.HO_FIRST, C.HO_LAST)


# ================================================================================================ (a) reproductions (RB-1)
def part_repro() -> dict:
    from ai_trader.desk import xs as XS
    from ai_trader.research.deskaud2 import decay as DD
    from ai_trader.research.readaud import fread as F

    checks, info = {}, {}
    # R1 decay identity on READAUD's stored origins (every row with a decay7) + named symbol-origins
    fo = pl.read_parquet(READAUD / "fread_origins.parquet")
    z = fo.filter(pl.col("decay7").is_finite())
    last, mu, iv, d7 = (z[c].to_numpy() for c in ("last", "mean_90", "interval_h", "decay7"))
    desk7 = np.array([XS.decay_cost(a, b, c, 168.0) for a, b, c in zip(last, mu, iv, strict=True)])
    rel = np.abs(desk7 - d7) / np.maximum(np.abs(d7), 1e-300)
    vec7 = C.decay_sum(last, mu, iv, 168.0, C.PHI_DESK)
    rng = np.random.default_rng(C.SEED)
    pick = rng.choice(len(z), size=min(2000, len(z)), replace=False)
    desk24 = np.array([XS.decay_cost(last[i], mu[i], iv[i], 24.0) for i in pick])
    vec24 = C.decay_sum(last[pick], mu[pick], iv[pick], 24.0, C.PHI_DESK)
    vphi = rng.uniform(0.01, 0.99, len(pick))
    deskphi = np.array([XS.decay_cost(last[i], mu[i], iv[i], 24.0, float(p)) for i, p in zip(pick, vphi, strict=True)])
    vecphi = C.decay_sum(last[pick], mu[pick], iv[pick], 24.0, vphi)
    named = []
    for want in ("BTCUSDT", 1.0, 4.0, 8.0):
        m = (z["symbol"] == want).to_numpy() if isinstance(want, str) else (iv == want)
        if m.any():
            k = int(np.flatnonzero(m)[0])
            named.append({"symbol": z["symbol"][k], "t": C.iso(z["t"][k]), "interval_h": float(iv[k]), "decay7_readaud": float(d7[k]),
                          "decay_cost_desk": float(desk7[k])})
    checks["R1 desk.xs.decay_cost(168 h) = readaud decay7 on every stored origin"] = bool(len(z) > 1000 and rel.max() <= 1e-12)
    checks["R1 >= 3 named symbol-origins equal"] = bool(len(named) >= 3 and all(_close(x["decay7_readaud"], x["decay_cost_desk"], 1e-12) for x in named))
    checks["R1 decay_sum = xs.decay_cost (168 h, 24 h, random phi)"] = bool(np.max(np.abs(vec7 - desk7) / np.maximum(np.abs(desk7), 1e-300)) <= 1e-12
                                                                        and np.max(np.abs(vec24 - desk24) / np.maximum(np.abs(desk24), 1e-300)) <= 1e-12
                                                                        and np.max(np.abs(vecphi - deskphi) / np.maximum(np.abs(deskphi), 1e-300)) <= 1e-12)
    info["R1"] = {"rows": int(len(z)), "max_rel": float(rel.max()), "named": named, "phi_desk": XS.FUNDING_PHI_8H, "readaud_phi": F.PHI_8H}
    checks["R1 desk phi = READAUD phi = 0.85"] = XS.FUNDING_PHI_8H == F.PHI_8H == C.PHI_DESK
    # R2 READAUD's overstatement numbers (H-AUD-FREAD-24H and the descriptive decay-adjusted 7 d) from its stored origins
    fj = json.loads((READAUD / "fread.json").read_text(encoding="utf-8"))
    el = F.eligible(fo)
    r2 = {}
    for arm in ("7D_DECAY", "24H_LAST"):
        for sg in ("IS", "HO"):
            y, g = F.arm_values(el.filter(pl.col("seg") == sg), arm)
            t = F.test_median(y, g)
            ref = fj[arm][sg]
            ok = t["n"] == ref["n"] and _close(t["median"], ref["median"], 1e-12) and _close(t["p_reg"], ref["p_reg"], 1e-12) and \
                all(_close(a, b, 1e-12) for a, b in zip(t["ci90"], ref["ci90"], strict=True))
            r2[f"{arm}_{sg}"] = {"n": t["n"], "median": t["median"], "ratio": t["ratio_median"], "ci90": t["ci90"], "p_reg": t["p_reg"], "equal": ok}
            checks[f"R2 READAUD {arm} {sg} reproduced (n, median, ci90, p_reg)"] = ok
    info["R2"] = r2
    # R3 H-AUD-DECAY (Binance) from its stored rows, and three symbols rebuilt from the raw Binance files
    rd = json.loads((DESKAUD2 / "run_decay.json").read_text(encoding="utf-8"))
    hr = D.haud_rows_stored()
    r3 = {}
    for sg in ("IS", "HO"):
        x = DD.eligible(hr.filter(pl.col("seg") == sg))
        y, g, dropped = DD.values(x)
        t = DD.test(y, g)
        ref = rd[sg]
        ok = t["n"] == ref["n"] and _close(t["median"], ref["median"], 1e-12) and _close(t["p_reg"], ref["p_reg"], 1e-12) and \
            _close(t["p_companion"], ref["p_companion"], 1e-9) and dropped == ref["expected_nonpositive_dropped"]
        r3[sg] = {"n": t["n"], "median": t["median"], "ratio": t["ratio_median"], "ci90": t["ci90"], "p_reg": t["p_reg"], "p_companion": t["p_companion"], "equal": ok}
        checks[f"R3 H-AUD-DECAY {sg} reproduced from its rows (n, median, p_reg, companion, dropped)"] = ok
    rb = {}
    for sym in ("BTCUSDT", "WIFUSDT", "ONDOUSDT"):
        a = DD.build(sym)
        ts, kt, r = DD.series(sym)
        b = D.haud_build(sym, ts, kt, r)
        same = a.height == b.height and all(np.array_equal(a[c].to_numpy(), b[c].to_numpy(), equal_nan=a[c].dtype.is_float())
                                            for c in a.columns)
        sa = DD.eligible(a.with_columns(pl.Series("seg", DD.segment_of(a["t"].to_numpy()))).filter(pl.col("seg") != ""))
        st = DD.eligible(hr.filter(pl.col("symbol") == sym))
        stored = sa.height == st.height and np.allclose(sa.sort("t")["real24"].to_numpy(), st.sort("t")["real24"].to_numpy(), rtol=0, atol=0)
        rb[sym] = {"rows": a.height, "generic_equals_build": same, "eligible": sa.height, "stored_eligible": st.height, "stored_equal": stored}
        checks[f"R3 funddecay.data.haud_build = deskaud2.decay.build ({sym})"] = same
        checks[f"R3 rebuilt eligible rows = stored decay_rows ({sym})"] = stored
    info["R3"] = {"tests": r3, "rebuild": rb}
    # R4 D-FPHI-QA's restated extreme counts and interval cells (its windows, every type)
    q = json.loads((IDEA14 / "D-FPHI-QA.json").read_text(encoding="utf-8"))
    p4, _ = D.panel(realised=False, seg_fn=fphiqa_segment)
    ext = {sg: int(p4.filter(pl.col("seg") == sg).height) for sg in ("IS", "HO")}
    cells = {}
    for sg in ("IS", "HO"):
        for ivk in (1.0, 2.0, 4.0, 8.0):
            cells[f"{sg}|{int(ivk)}"] = int(p4.filter((pl.col("seg") == sg) & (pl.col("interval_h") == ivk)).height)
    ref_cells = {k.rsplit("|", 1)[0]: v["origins"] for k, v in q["cells"].items() if k.endswith("|extreme")}
    checks["R4 D-FPHI-QA extremes reproduced (IS 29,379 / HO 12,071)"] = ext == q["extreme_origins"] == {"IS": 29379, "HO": 12071}
    checks["R4 D-FPHI-QA interval cells reproduced"] = all(cells[k] == ref_cells.get(k) for k in cells)
    info["R4"] = {"extremes": ext, "cells": cells, "reference_cells": ref_cells}
    # R5 DBTFUND's frozen Deribit F8 inputs equal a fresh lake build on DBTFUND's cut
    S, chk = D.dbt_series(check_lake=True)
    checks["R5 DBTFUND F8 inputs = lake rebuild (BTC, ETH)"] = bool(chk) and all(chk.values())
    info["R5"] = {"inputs_unchanged": chk, "f8_rows": {e: int(len(v[0])) for e, v in S.items()}, "last": {e: C.iso(v[0][-1]) for e, v in S.items()}}
    # R6 REP-FREAD-DBT's published 24 h run-rate arm (Deribit) from DBTFUND's stored origins (pilot SE source)
    from ai_trader.research.dbtfund import data as DBD

    dj = json.loads((DBTFUND / "res_fread.json").read_text(encoding="utf-8"))
    dfo = pl.read_parquet(DBTFUND / "fread_origins.parquet")
    del_ = F.eligible(dfo)
    r6 = {}
    for sg in ("IS", "HO"):
        t = DBD.fread_test(del_, "24H_LAST", sg)
        ref = dj["arms"]["24H_LAST"][sg]
        ok = t["n"] == ref["n"] and _close(t["median"], ref["median"], 1e-12) and _close(t["p_reg"], ref["p_reg"], 1e-12)
        r6[sg] = {"n": t["n"], "median": t["median"], "ci90": t["ci90"], "p_reg": t["p_reg"], "equal": ok}
        checks[f"R6 REP-FREAD-DBT 24H_LAST {sg} reproduced"] = ok
    info["R6"] = r6
    del fo, el, hr, p4
    gc.collect()
    return _save("repro", checks, info)


# ================================================================================================ (b/c) QA, mechanics, counts
def part_qa() -> dict:
    checks, info = {}, {}
    man = D.manifest()
    info["manifest"] = man
    uni = D.universe()
    info["universe"] = {"symbols": len(uni), "crypto": sum(D.kind_of(u) == "crypto" for u in uni.values()),
                        "tradfi": sum(D.kind_of(u) == "tradfi" for u in uni.values()),
                        "innovation": sum((u.get("type") or "") == "innovation" for u in uni.values()),
                        "closed": sum(u.get("end_ms") is not None or u.get("status") != "Trading" for u in uni.values())}
    checks["allperp: 1,127 files"] = man["files"] == 1127
    P, cnt = D.panel(realised=False)
    P = D.with_s(P)
    P.write_parquet(C.guard(C.OUT / "premise_panel_noreal.parquet"))   # features known at t only; no realised column
    checks["premise panel holds no realised column"] = not any(c in P.columns for c in ("real24", "real7", "decay7"))
    E = D.eligible(P)
    info["origins"] = cnt
    tab = {}
    for kd in ("crypto", "tradfi"):
        for sg in ("IS", "HO"):
            x = P.filter((pl.col("kind") == kd) & (pl.col("seg") == sg))
            e = E.filter((pl.col("kind") == kd) & (pl.col("seg") == sg))
            es = e.filter(pl.col("E085") > 0)
            dphi = {}
            for ph in (0.3, 0.5, 0.67, 0.85):
                if e.height:
                    s_ = np.sign(e["last"].to_numpy())
                    e1 = s_ * C.decay_sum(e["last"].to_numpy(), e["mean_90"].to_numpy(), e["interval_h"].to_numpy(), 24.0, ph)
                    dphi[str(ph)] = int(C.in_pop(e["E085"].to_numpy(), e1).sum())
            tab[f"{kd}|{sg}"] = {"extreme": x.height, "eligible": e.height, "eligible_D085": es.height, "D_phi_rows": dphi,
                                 "eligible_S": e.filter(pl.col("in_S")).height, "share_S": e.filter(pl.col("in_S")).height / e.height if e.height else None,
                                 "symbols_D085": es["symbol"].n_unique() if es.height else 0, "days_D085": int(len(np.unique(es["t"].to_numpy() // C.DAY))) if es.height else 0,
                                 "top_D085": es.filter(pl.col("pct") >= 0.9).height, "bottom_D085": es.filter(pl.col("pct") <= 0.1).height,
                                 "closed_D085": es.filter(pl.col("closed")).height,
                                 "interval_D085": {str(k): v for k, v in zip(*np.unique(es["interval_h"].to_numpy(), return_counts=True), strict=True)} if es.height else {},
                                 "last_zero": x.filter(pl.col("last") == 0).height,
                                 "excluded_switch_or_missing": x.filter((pl.col("last") != 0) & ((pl.col("switch_ts") != 0) | (pl.col("n7_act_ts") != pl.col("n7_exp_ts"))
                                                                                                 | (pl.col("n24_act_ts") != pl.col("n24_exp_ts")))).height}
    info["counts"] = tab
    c_is, c_ho = tab["crypto|IS"], tab["crypto|HO"]
    checks["crypto D(0.85) rows >= 5,000 IS and >= 2,000 HO"] = c_is["eligible_D085"] >= 5000 and c_ho["eligible_D085"] >= 2000
    checks["HO D(0.85) rows span >= 150 days and >= 200 symbols"] = c_ho["days_D085"] >= 150 and c_ho["symbols_D085"] >= 200
    # PIT: origins and windows (every IS outcome window closes by the cutoff; every HO window by the data cut)
    checks["IS outcome windows close by the cutoff"] = C.IS_LAST + C.WEEK <= C.CUT
    checks["HO 7 d windows close before the data cut"] = C.HO_LAST + C.WEEK < C.FP_CUT
    # the 1 h / 2 h cell (pooled) and the TradFi zero share at extremes
    info["thin_cells"] = {sg: E.filter((pl.col("kind") == "crypto") & (pl.col("seg") == sg) & (pl.col("interval_h") < 4) & (pl.col("E085") > 0)).height for sg in ("IS", "HO")}
    info["tradfi_last_zero_share_at_extremes"] = {sg: (P.filter((pl.col("kind") == "tradfi") & (pl.col("seg") == sg) & (pl.col("last") == 0)).height
                                                       / max(1, P.filter((pl.col("kind") == "tradfi") & (pl.col("seg") == sg)).height)) for sg in ("IS", "HO")}
    # S: the 90-day mean on the payer's side (rows outside S have a decay cost whose sign depends on phi)
    e_c = E.filter(pl.col("kind") == "crypto")
    s = np.sign(e_c["last"].to_numpy())
    info["outside_S"] = {"rows": int((~e_c["in_S"]).sum()), "share": float((~e_c["in_S"]).mean()),
                         "share_with_E085_positive": float(((~e_c["in_S"].to_numpy()) & (e_c["E085"].to_numpy() > 0)).mean()),
                         "payer_side_mean_share_in_S": float(np.mean((s * e_c["mean_90"].to_numpy() > 0)[e_c["in_S"].to_numpy()]))}
    # later read OSA-FPHI-REFIT-L: lake coverage (Bybit funding, crypto) and the lake-symbol subset of the HO counts
    from datetime import UTC, datetime

    ser, li = D.lake_series(datetime(2026, 12, 30, 0, 0, tzinfo=UTC), C.ms(2026, 6, 1))
    lake_syms = sorted(ser)
    lastp = {s: int(v[0][-1]) for s, v in ser.items() if len(v[0])}
    info["lake"] = li | {"last_print_min": C.iso(min(lastp.values())) if lastp else None, "last_print_max": C.iso(max(lastp.values())) if lastp else None,
                         "symbols_reaching_2026-12-29": sum(v >= C.ms(2026, 12, 29) for v in lastp.values())}
    lk = E.filter((pl.col("kind") == "crypto") & (pl.col("E085") > 0) & (pl.col("seg") == "HO") & pl.col("symbol").is_in(lake_syms))
    info["lake_subset_HO_D085"] = {"rows": lk.height, "symbols": lk["symbol"].n_unique() if lk.height else 0,
                                "days": int(len(np.unique(lk["t"].to_numpy() // C.DAY))) if lk.height else 0}
    checks["lake: >= 50 crypto Bybit symbols with funding to 2026-12-29"] = info["lake"]["symbols_reaching_2026-12-29"] >= 50
    # Deribit (REP-DECAY-DBT): H-AUD-DECAY rows without realised, counts and the decay cost / run-rate ratio known at t
    from ai_trader.research.deskaud2 import decay as DD

    S, _ = D.dbt_series(check_lake=False)
    dr = D.dbt_rows(S, counts_only=True)
    checks["Deribit premise rows hold no realised column"] = "real24" not in dr.columns
    de = DD.eligible(dr)
    dcount = {}
    for sg in ("IS", "HO"):
        x = de.filter(pl.col("seg") == sg)
        sg_ = np.sign(x["last"].to_numpy())
        e = sg_ * x["decay24"].to_numpy()
        rr = np.abs(x["last"].to_numpy()) * 24 / x["interval_h"].to_numpy()
        dcount[sg] = {"rows": dr.filter(pl.col("seg") == sg).height, "extreme_eligible": x.height, "expected_positive": int((e > 0).sum()),
                      "weeks": int(len(np.unique(x["t"].to_numpy() // C.WEEK))), "median_cost_over_runrate": float(np.median(e[e > 0] / rr[e > 0])) if (e > 0).any() else None,
                      "in_S": int(C.in_scored_set(x["last"].to_numpy(), x["mu"].to_numpy(), x["interval_h"].to_numpy()).sum())}
    info["deribit"] = dcount
    checks["Deribit: >= 30 eligible extremes in each segment"] = dcount["IS"]["expected_positive"] >= 30 and dcount["HO"]["expected_positive"] >= 30
    del P, E
    gc.collect()
    return _save("qa", checks, info)


# ================================================================================================ (d) synthetic metric checks
def _ar1_panel(rng, n_sym=200, n_or=150, phi=0.6, noise=0.5, recv=0.25, iv=8.0) -> pl.DataFrame:
    """Synthetic extremes: last ~ +-lognormal, mu small on the payer side; realised = decay_sum(phi) x lognormal noise, with a
    share recv of rows where the payer received (realised < 0)."""
    n = n_sym * n_or
    s = rng.choice([-1.0, 1.0], n)
    last = s * np.exp(rng.normal(np.log(5e-4), 0.5, n))
    mu = s * np.abs(last) * rng.uniform(0.05, 0.3, n)
    e = s * C.decay_sum(last, mu, np.full(n, iv), 24.0, phi)
    real = e * np.exp(rng.normal(0, noise, n))
    flip = rng.random(n) < recv
    real[flip] = -np.abs(real[flip]) * rng.uniform(0.1, 1.0, flip.sum())
    return pl.DataFrame({"symbol": np.repeat(np.arange(n_sym), n_or).astype(str), "t": np.tile(np.arange(n_or) * C.DAY, n_sym) + C.ms(2025, 3, 1),
                         "last": last, "mean_90": mu, "interval_h": np.full(n, iv), "real24": s * real})


def part_synth() -> dict:
    from . import run as R

    checks, info = {}, {}
    rng = np.random.default_rng(C.SEED + 3)
    # 1. weighted bootstrap medians = concatenated medians (same draws)
    ok = True
    for _ in range(30):
        n = int(rng.integers(5, 60))
        v = rng.normal(size=n)
        v[rng.random(n) < 0.2] = -np.inf
        g = rng.integers(0, int(rng.integers(2, 12)), n)
        _, inv = np.unique(g, return_inverse=True)
        G = int(inv.max()) + 1
        seed = int(rng.integers(1e9))
        D2 = C.cluster_boot([v], g, B=20, seed=seed)
        rng3 = np.random.default_rng(seed)
        for b in range(20):
            k = rng3.integers(0, G, G)
            cat = np.concatenate([v[inv == c] for c in k])
            ok &= bool((np.median(cat) == D2[b, 0]) or (np.isinf(np.median(cat)) and np.isinf(D2[b, 0])))
    checks["cluster_boot medians = np.median of the concatenated draws"] = bool(ok)
    # 2. the refit recovers a true phi under median-calibrated noise (25 % payer-received rows)
    rec = {}
    for true in (0.3, 0.6, 0.85):
        P = _ar1_panel(rng, phi=true, recv=0.0)
        f = R.fit(P)
        rec[str(true)] = f["phi"]
    checks["median-calibration fit recovers phi 0.3 / 0.6 / 0.85 (+- 0.03) without payer-received rows"] = all(abs(rec[k] - float(k)) <= 0.03 for k in rec)
    info["recovery"] = rec
    # 3. with payer-received rows the registered fit calibrates the median; the ideation's LMS objective does not
    P = _ar1_panel(rng, phi=0.6, recv=0.25)
    fm, fl = R.fit(P), R.fit(P, rule="lms")
    ym, yl = R.y_at(P, fm["phi"]), R.y_at(P, fl["phi"])
    info["lms_vs_median"] = {"phi_median_rule": fm["phi"], "phi_lms": fl["phi"], "median_y_median_rule": float(np.median(ym)), "median_y_lms": float(np.median(yl))}
    checks["median rule: |median y| < 0.02 with 25 % payer-received rows"] = abs(np.median(ym)) < 0.02
    checks["median rule is closer to median calibration than the ideation's LMS objective"] = abs(np.median(ym)) <= abs(np.median(yl))
    # 4. band / gain test: true calibration passes, the desk's overstatement does not
    P = _ar1_panel(rng, phi=0.5, recv=0.1)
    seg = R.osa_segment(P, 0.5, False, C.SEED + 5, B=400)
    seg85 = R.osa_segment(P, 0.85, False, C.SEED + 6, B=400)
    info["synthetic_test"] = {"true_phi": seg["part"], "phi_085": seg85["part"]}
    checks["synthetic: the true phi passes the OSA rule"] = seg["part"]["pass"]
    checks["synthetic: phi 0.85 on a phi-0.5 world fails the band (contradicts)"] = (not seg85["part"]["pass"]) and seg85["part"]["contra"]
    # 5. degenerate inputs: empty sample, > 50 % payer-received, all-zero expected
    e = R.osa_segment(P.head(10), 0.5, False, C.SEED)
    checks["fewer than 30 rows: neither pass nor contradict"] = (not e["part"]["pass"]) and (not e["part"]["contra"])
    Pm = _ar1_panel(rng, phi=0.5, recv=0.7)
    m = R.osa_segment(Pm, 0.5, False, C.SEED + 7, B=200)
    checks["> 50 % payer-received: no pass (gain undefined)"] = not m["part"]["pass"]
    f0 = C.fit_phi(-np.ones(50), np.full(50, 1e-3), np.full(50, 1e-4), np.full(50, 8.0))
    checks["all payer-received: the fit returns no phi"] = f0["phi"] is None or f0["objective"] is None or not np.isfinite(f0["objective"])
    # 6. S: rows with the mean on the receiver's side are excluded; inside S every grid cost is positive
    last = np.array([1e-3, 1e-3, -1e-3, -1e-3, 1e-4])
    mu = np.array([1e-4, -1e-4, -1e-4, 1e-4, 1e-3])
    iv = np.array([8.0, 8.0, 4.0, 4.0, 8.0])
    ins = C.in_scored_set(last, mu, iv)
    allpos = all((np.sign(last[i]) * C.decay_sum(last[i:i + 1], mu[i:i + 1], iv[i:i + 1], 24.0, p) > 0).all() for i in np.flatnonzero(ins) for p in C.PHI_GRID)
    checks["S excludes receiver-side means and keeps payer-side ones"] = list(ins) == [True, False, True, False, True] and allpos
    # 7. timestamp eligibility = fread's on synthetic series with a switch and a gap
    from ai_trader.research.readaud import fread as F

    ts = np.r_[np.arange(0, 200 * C.DAY, 8 * C.H1), 200 * C.DAY + np.arange(0, 60 * C.DAY, 4 * C.H1)].astype(np.int64)
    ts = np.delete(ts, 700)
    r = rng.normal(1e-4, 1e-4, len(ts))
    o = F.origins(ts)
    a = F.origin_features(ts, r, o, realised=True)
    b = C.eligibility_ts(ts, o)
    checks["eligibility_ts = fread.origin_features (switch, n7_exp, n7_act, n24_act)"] = all(
        np.array_equal(np.nan_to_num(a[k], nan=-9), np.nan_to_num(b[k], nan=-9)) for k in ("switch", "n7_exp", "n7_act", "n24_act", "interval_h"))
    return _save("synth", checks, info)


# ================================================================================================ (e) pilot power
def part_pilot() -> dict:
    """OSA: Binance H-AUD-DECAY rows (published by DESKAUD-2; seen): the registered refit on Binance IS, read on Binance HO,
    gives the IS -> HO drift and the SEs, scaled to the allperp HO S count. REP-DECAY-DBT: the SE of the 24 h median from
    REP-FREAD-DBT's published Deribit arm, the expected shift from the decay cost / run-rate ratio known at t."""
    from . import run as R

    checks, info = {}, {}
    qa = C.load("premise_qa.json")
    repro = C.load("premise_repro.json")
    bn = D.haud_rows_stored().rename({"mu": "mean_90"})
    bi, bh = bn.filter(pl.col("seg") == "IS"), bn.filter(pl.col("seg") == "HO")
    f = R.fit(bi)
    s_is = R.osa_segment(bi, f["phi"], f["edge"], C.SEED + 30)
    s_ho = R.osa_segment(bh, f["phi"], f["edge"], C.SEED + 31)
    keys = ("median", "median_085", "ci90", "boot_se", "gain", "gain_se", "nae_085", "nae_refit", "nae_gain", "mae_log_085", "mae_log_refit", "share_payer_received")
    info["binance_pilot"] = {"phi": f["phi"], "edge": f["edge"], "IS_rows": s_is["rows"], "HO_rows": s_ho["rows"], "IS_sign_flips": s_is["refit_sign_flips"],
                             "HO_sign_flips": s_ho["refit_sign_flips"],
                             "IS": s_is["part"] | {"day": {k: s_is["day"][k] for k in keys}, "sym": {k: s_is["symbol"][k] for k in keys}},
                             "HO": s_ho["part"] | {"day": {k: s_ho["day"][k] for k in keys}, "sym": {k: s_ho["symbol"][k] for k in keys}},
                             "lms_phi": R.fit(bi, rule="lms")["phi"], "mean_rule_phi": R.fit(bi, rule="mean")["phi"],
                             "IS_mean_bias": s_is["mean_bias"], "HO_mean_bias": s_ho["mean_bias"]}
    n_ap = qa["counts"]["crypto|HO"]["eligible_D085"]
    nb = s_ho["rows"]
    se_med = max(s_ho["day"]["boot_se"], s_ho["symbol"]["boot_se"]) * math.sqrt(nb / n_ap)
    se_gain = max(s_ho["day"]["gain_se"], s_ho["symbol"]["gain_se"]) * math.sqrt(nb / n_ap)
    drift_bn = s_ho["day"]["median"]
    r2 = repro["R2"]
    drift_ra = r2["7D_DECAY_HO"]["median"] - r2["7D_DECAY_IS"]["median"]
    gain = s_ho["day"]["gain"]
    pw = {}
    for nm, dl in (("binance_drift", drift_bn), ("readaud_7d_drift", drift_ra), ("zero", 0.0), ("ln1.1_low", -math.log(1.1))):
        pb = C.power_band(dl, se_med)
        pg = C.power_one_sided(gain, se_gain) if gain is not None else float("nan")
        pw[nm] = {"delta": dl, "power_band": pb, "power_gain": pg, "power_joint": pb * pg}
    info["osa_power"] = {"se_median_allperp_HO": se_med, "se_gain_allperp_HO": se_gain, "n_allperp_HO_D085": n_ap, "binance_HO_rows": nb, "scenarios": pw,
                         "stated": pw["binance_drift"]["power_joint"]}
    # later read on the lake symbols (one half-year, the lake-symbol subset of the HO count)
    nl = qa["lake_subset_HO_D085"]["rows"]
    se_l = max(s_ho["day"]["boot_se"], s_ho["symbol"]["boot_se"]) * math.sqrt(nb / max(nl, 1))
    seg_l = max(s_ho["day"]["gain_se"], s_ho["symbol"]["gain_se"]) * math.sqrt(nb / max(nl, 1))
    info["osa_l_power"] = {"rows_proxy": nl, "se_median": se_l, "scenarios": {nm: C.power_band(dl, se_l) * C.power_one_sided(gain, seg_l)
                                                                               for nm, dl in (("binance_drift", drift_bn), ("zero", 0.0), ("readaud_7d_drift", drift_ra))}}
    # REP-DECAY-DBT
    r6 = repro["R6"]
    dq = qa["deribit"]
    pdbt = {}
    for sg in ("IS", "HO"):
        ci = r6[sg]["ci90"]
        se = (ci[1] - ci[0]) / (2 * 1.6449)
        se *= math.sqrt(r6[sg]["n"] / max(dq[sg]["expected_positive"], 1))
        shift = -math.log(dq[sg]["median_cost_over_runrate"])          # ln(RR / E): realised / E = realised / RR x RR / E
        exp_med = r6[sg]["median"] + shift
        pdbt[sg] = {"se": se, "expected_median": exp_med, "expected_ratio": math.exp(exp_med), "power": C.power_one_sided(C.LO - exp_med, se)}
    info["dbt_power"] = pdbt | {"joint": pdbt["IS"]["power"] * pdbt["HO"]["power"]}
    checks["pilot powers computed"] = all(np.isfinite(v["power_joint"]) for v in pw.values()) and all(np.isfinite(pdbt[s]["power"]) for s in pdbt)
    return _save("pilot", checks, info)


# ================================================================================================ (f) code pins
def pins() -> dict:
    from ai_trader.desk import xs as XS
    from ai_trader.research.deskaud2 import common as DC
    from ai_trader.research.deskaud2 import decay as DD
    from ai_trader.research.readaud import fread as F

    from . import later as L
    from . import run as R

    fns = {"readaud.origins": F.origins, "readaud.origin_features": F.origin_features, "desk.decay_cost": XS.decay_cost, "desk.pct_rank": XS.pct_rank,
           "deskaud2.eligible": DD.eligible, "deskaud2.values": DD.values, "deskaud2.test": DD.test, "deskaud2.boot_median": DD.boot_median,
           "deskaud2.segment_of": DD.segment_of, "deskaud2.week_of": DC.week_of, "deskaud2.norm_sf": DC.norm_sf,
           "funddecay.decay_sum": C.decay_sum, "funddecay.in_scored_set": C.in_scored_set, "funddecay.log_ratio": C.log_ratio,
           "funddecay.eligibility_ts": C.eligibility_ts, "funddecay.window_mean": C.window_mean, "funddecay.cost_matrix": C.cost_matrix,
           "funddecay.in_pop": C.in_pop, "funddecay.nae": C.nae, "funddecay.mean_p": C.mean_p, "funddecay.run.mean_bias": R.mean_bias, "funddecay.run.costs": R.costs, "funddecay.run._inputs": R._inputs,
           "funddecay.fit_phi": C.fit_phi, "funddecay._median_from_weights": C._median_from_weights, "funddecay.cluster_boot": C.cluster_boot,
           "funddecay.share_p": C.share_p, "funddecay.band_gain": C.band_gain, "funddecay.osa_part": C.osa_part, "funddecay.dbt_part": C.dbt_part,
           "funddecay.one_read_verdict": C.one_read_verdict, "funddecay.eligible": D.eligible, "funddecay.with_s": D.with_s,
           "funddecay.haud_build": D.haud_build, "funddecay.dbt_rows": D.dbt_rows, "funddecay.lake_series": D.lake_series,
           "funddecay.panel_from_series": D.panel_from_series, "funddecay.allperp_map": D.allperp_map,
           "funddecay.series": D.series, "funddecay.panel": D.panel, "funddecay.later.refit_l": L.refit_l, "funddecay.later.dbt_l": L.dbt_l,
           "funddecay.later.parent_phi": L.parent_phi, "funddecay.run.y_at": R.y_at, "funddecay.run.osa_segment": R.osa_segment,
           "funddecay.later.refit_l_segment": L.refit_l_segment, "funddecay.later.dbt_l_rows": L.dbt_l_rows}
    from ai_trader.research.dbtfund import common as DBC
    from ai_trader.research.dbtfund import data as DBD

    fns |= {"dbtfund.funding_1h": DBD.funding_1h, "dbtfund.build_f8": DBC.build_f8}
    return {k: C.src_sha(f) for k, f in fns.items()} | {
        "constants": f"PHI_DESK={C.PHI_DESK};GRID={C.PHI_GRID[0]}..{C.PHI_GRID[-1]}/{len(C.PHI_GRID)};LO={C.LO};HI={C.HI};B={C.N_BOOT};SEED={C.SEED};"
                     f"TRADFI={','.join(C.TRADFI)};WIN90={C.WIN90};WIN30={C.WIN30};desk_phi={XS.FUNDING_PHI_8H};readaud_hi_lo={F.DECILE_HI},{F.DECILE_LO}",
        "deskaud2.constants": f"THR={DD.THR};HI={DD.HI};B={DD.B_BOOT};KNOWN_LAG={DD.KNOWN_LAG};SEED={DC.SEED};CUT={DC.CUT}"}


def part_pins() -> dict:
    from . import later as L

    now = pins()
    diff = sorted(k for k in set(now) | set(L.PINS) if now.get(k) != L.PINS.get(k))
    return _save("pins", {"later.PINS equal the code at the premise": not diff}, {"pins": now, "diff": diff})


def merge() -> dict:
    parts = {p: C.load(f"premise_{p}.json") for p in PARTS}
    checks = {f"{p}.{k}": v for p, x in parts.items() for k, v in x["checks"].items()}
    out = {"all_pass": all(checks.values()), "checks": checks, "parts": list(PARTS), "manifest": parts["qa"]["manifest"]}
    C.save("premise.json", out)
    C.log("premise all_pass", out["all_pass"])
    return out


FN = {"repro": part_repro, "qa": part_qa, "synth": part_synth, "pilot": part_pilot, "pins": part_pins, "merge": merge}

if __name__ == "__main__":
    for p in sys.argv[1:] or [*PARTS, "merge"]:
        FN[p]()
        gc.collect()
