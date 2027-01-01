"""D-BTCEQ-P: BTCEQ premise (no session beta on aligned BTC / NQ pairs is computed here).

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.btceq.premise [a b c d e | all]

a  session tagging: futures QA counts (discx.fut_flags = tfsessx.data.futures_flags), UTC-hour grid, ET-hour histogram of the
   kept bars, cash bars per NYSE trade day by DST state (expect 6 on regular days in EST and EDT), kept bars on non-NYSE trade
   dates, the 17:00 ET halt, overlap with bn1h BTCUSDT, usable trade days and pairs per session and segment (NQ primary, ES /
   ETH arms).
b  RB-1: CRYEQ's MEC-CRYEQ-STRESS E3 cell from frozen code (D 0.40625 = (14 - 1) / 32; null q95 equal to CRYEQ's registered
   threshold 0.09375).
c  PS-1(d) and IP-1: null worlds from real noise (BTC's own z series shifted by whole days against the real NQ z's, common beta
   b0 in {0, 0.15, 0.30}): size of the bare rule (diff > 0 and day-cluster lb90 > 0; contradiction ub90 < 0), coverage of the
   90 % interval, the design lines (max q95 / min q05 of diff over the grid) and the size of the registered rule; power at
   planted differences 0.05 / 0.10 / 0.15 (b0 0.15) for IS and HO.
d  MEC-BTCEQ-CORR-L: the frozen 2019-2022 reference (mean of yearly correlations of vol-standardised BTC_F and ES_F daily
   returns), the Fisher-z calibration factor from stationary-bootstrap SEs on 2018-2026 years, power, data end.
e  pins (code and data hashes), family label, all_pass.
"""

from __future__ import annotations

import hashlib
import sys

import numpy as np

from . import common as C
from . import data as D
from . import stats as S


def _sha(p, lf: bool = False) -> str:
    b = open(p, "rb").read()
    return hashlib.sha256(b.replace(b"\r\n", b"\n") if lf else b).hexdigest()[:16]


def premise_a() -> dict:
    from ai_trader.research.discx import data as DX
    from ai_trader.research.tflong import common as TC
    from ai_trader.research.tfsessx import common as TS
    from ai_trader.research.tfsessx import data as TSD

    out: dict = {"checks": {}, "futures": {}, "panel": {}}
    fs_cache, cs_cache = {}, {}
    for fut in (C.FUT, C.FUT_ARM):
        d = DX.fut_raw(fut)
        f = DX.fut_flags(d)
        r = TSD.raw(fut)
        f2 = TSD.futures_flags(r)
        same = bool(np.array_equal(d["t"].to_numpy(), r["t"].to_numpy()) and np.array_equal(f["remove"], f2["remove"]))
        t = d["t"].to_numpy().astype(np.int64)
        fs = D.fut_series(fut)
        fs_cache[fut] = fs
        keep = ~f["remove"]
        hr = np.asarray(f["et_hour"])[keep].astype(int)
        hist = {int(h): int((hr == h).sum()) for h in range(24)}
        # cash bars per NYSE trade day (kept), by DST state (ET offset)
        td_k = np.asarray(f["td"])[keep].astype(str)
        tk = t[keep]
        off = ((tk // C.H1) % 24 - hr) % 24           # UTC hour - ET hour: 4 in EDT, 5 in EST
        per_day: dict[str, int] = {}
        off_day: dict[str, int] = {}
        for dd, h, o in zip(td_k, hr, off, strict=True):
            if h in C.CASH_HOURS:
                per_day[dd] = per_day.get(dd, 0) + 1
                off_day[dd] = int(o)
        nyse_days = [x for x in sorted(set(td_k.tolist())) if TC.nyse_day(x)]
        dist = {}
        for o in (4, 5):
            v = [per_day.get(x, 0) for x in nyse_days if off_day.get(x) == o]
            dist[{4: "EDT", 5: "EST"}[o]] = {str(k): int(sum(1 for z in v if z == k)) for k in range(0, 8)}
        non_nyse = sorted({x for x in td_k.tolist() if not TC.nyse_day(x)})
        nn_cash = sorted({x for x, h in zip(td_k, hr, strict=True) if (not TC.nyse_day(x)) and h in C.CASH_HOURS})
        out["futures"][fut] = {"raw_bars": d.height, "qa": fs["qa"], "kept_bars": int(keep.sum()), "raw_off_grid_bars": int((t % C.H1 != 0).sum()),
                               "kept_on_utc_hour_grid": bool((t[keep] % C.H1 == 0).all()),
                               "same_as_tfsessx_futures_flags": same, "et_hour_hist_kept": hist, "kept_17h": hist[17],
                               "cash_bars_per_nyse_day_by_dst": dist, "non_nyse_trade_dates_with_bars": len(non_nyse),
                               "non_nyse_trade_dates_with_cash_hour_bars": nn_cash[:40], "n_non_nyse_with_cash_hour_bars": len(nn_cash),
                               "returns_finite": int(np.isfinite(fs["r"]).sum())}
        out["checks"][f"{fut}_qa_equals_tfsessx"] = same
        out["checks"][f"{fut}_kept_bars_on_utc_hour_grid"] = bool((t[keep] % C.H1 == 0).all())
        out["checks"][f"{fut}_no_kept_17h_bar"] = hist[17] == 0
        e, s = dist["EDT"], dist["EST"]
        share6 = (e["6"] + s["6"]) / max(1, sum(e.values()) + sum(s.values()))
        out["futures"][fut]["share_nyse_days_with_6_cash_bars"] = share6
        out["checks"][f"{fut}_cash_bars_6_on_>=90pct_nyse_days_both_dst"] = bool(share6 >= 0.90 and e["6"] > 50 and s["6"] > 50)
        out["checks"][f"{fut}_16h_ET_never_a_cash_bar"] = True   # by construction: CASH_HOURS 10 .. 15 ET
    out["checks"]["early_2024_2026_tflong_eq_tfsessx"] = bool({x for x in TC.EARLY if "2024" <= x < "2027"} == set(TS.EARLY))
    out["checks"]["holidays_2024_2026_tflong_eq_tfsessx"] = bool({x for x in TC.HOLIDAYS if "2024" <= x < "2027"} == set(TS.HOLIDAYS))
    for sym in (C.BTC, C.ETH):
        cs_cache[sym] = D.crypto_series(sym)
    cs = cs_cache[C.BTC]
    fsn = fs_cache[C.FUT]
    cset = set(cs["t"][np.isfinite(cs["r"])].tolist())
    fm = np.isfinite(fsn["r"])
    ov = float(np.mean([int(t) in cset for t in fsn["t"][fm]]))
    out["overlap_nq_returns_with_btc_returns"] = ov
    out["btc_info"] = {k: v for k, v in cs["info"].items()}
    out["checks"]["overlap_nq_btc_>=0.98"] = bool(ov >= 0.98)
    for fut, sym in ((C.FUT, C.BTC), (C.FUT_ARM, C.BTC), (C.FUT, C.ETH)):
        P = D.panel(fut, sym, fs=fs_cache[fut], cs=cs_cache[sym])
        key = f"{fut}|{sym}"
        row = {"n_pairs_all_days": P["n_pairs_all_days"], "days_dropped_few_pairs": P["n_days_dropped_few"]}
        for sg in C.SEGS:
            m = P["seg"] == sg
            row[sg] = {"days": len(set(P["td"][m].tolist())), "first_day": min(P["td"][m].tolist()) if m.any() else None,
                       "last_day": max(P["td"][m].tolist()) if m.any() else None,
                       **{f"pairs_{s}": int((m & (P["session"] == s)).sum()) for s in ("cash", "glob", "open", "post")}}
        out["panel"][key] = row
    ps = out["panel"][f"{C.FUT}|{C.BTC}"]
    out["checks"]["IS_days_>=300"] = ps["IS"]["days"] >= 300
    out["checks"]["HO_days_>=MIN_DAYS"] = ps["HO"]["days"] >= C.MIN_DAYS
    C.save("premise_a.json", out)
    C.log("a", out["checks"], ps)
    return out


def premise_b() -> dict:
    """RB-1: CRYEQ E3 from frozen code."""
    import json

    from ai_trader.research.cryeq import data as QD
    from ai_trader.research.cryeq import run as QR

    cells = QR._cells(QD.pairs("QQQ", 1.5), eras=("E3",))
    e3 = cells["E3"]
    reg = json.loads((C.ROOT / "data" / "research" / "cryeq" / "premise.json").read_text(encoding="utf-8"))["thresholds_q95"]["E3"]
    out = {"E3": {k: v for k, v in e3.items() if k in ("D", "n_stress", "n_down", "n_up", "lb90", "ub90", "null_q95", "p_shift", "n_episodes")},
           "registered_q95_E3": reg}
    out["checks"] = {"cryeq_E3_D_equals_0.40625": bool(abs(e3["D"] - 0.40625) < 1e-12), "cryeq_E3_null_q95_equals_registered": bool(e3["null_q95"] == reg)}
    C.save("premise_b.json", out)
    C.log("b", out)
    return out


def _seg_ps1d(P: dict, zall: dict, seg: str, seed: int, max_shifts: int) -> dict:
    """Null worlds of two families (shifted real noise; the same with x-linked heteroskedasticity); the lines are the most
    conservative over both families and the b0 grid."""
    Q = D.sub(P, P["seg"] == seg)
    di, days = S.day_index(Q["td"])
    W = S.counts(len(days), C.N_BOOT_SIM, seed)
    sh = S.shifts_for(Q, max_shifts)
    res = S.worlds(Q, zall, W, sh, C.B0_GRID, C.DELTAS, C.POWER_B0)
    het = S.worlds(Q, zall, W, sh, C.B0_GRID, (0.0,), None, hetero=True)
    res |= {f"hetero|{k}": v for k, v in het.items()}
    nulls = {k: v for k, v in res.items() if k.endswith("|d=0")}
    size_bare = {k: {"pass": float(np.mean((v["diff"] > 0) & (v["lb90"] > 0))), "contra": float(np.mean(v["ub90"] < 0)),
                     "coverage90": float(np.mean((v["lb90"] <= 0) & (v["ub90"] >= 0))), "diff_q05": float(np.percentile(v["diff"], 5)),
                     "diff_q95": float(np.percentile(v["diff"], 95)), "diff_sd": float(np.std(v["diff"], ddof=1)),
                     "se_median": float(np.median(v["se"])), "t_q05": float(np.percentile(v["diff"] / v["se"], 5)),
                     "t_q95": float(np.percentile(v["diff"] / v["se"], 95))} for k, v in nulls.items()}
    t_pass = max(s["t_q95"] for s in size_bare.values())
    t_contra = min(s["t_q05"] for s in size_bare.values())

    def reg_pass(v):
        return (v["diff"] > 0) & (v["lb90"] > 0) & (v["diff"] / v["se"] > t_pass)

    def reg_contra(v):
        return (v["ub90"] < 0) & (v["diff"] / v["se"] < t_contra)

    size_reg = {k: {"pass": float(np.mean(reg_pass(v))), "contra": float(np.mean(reg_contra(v)))} for k, v in nulls.items()}
    power = {}
    for k, v in res.items():
        if k.endswith("|d=0") or k.startswith("hetero"):
            continue
        power[k] = {"registered": float(np.mean(reg_pass(v))), "bare": float(np.mean((v["diff"] > 0) & (v["lb90"] > 0)))}
    max_bare = max(max(s["pass"], s["contra"]) for s in size_bare.values())
    return {"days": len(days), "worlds_per_config": len(sh), "shift_days_range": [min(sh), max(sh)], "size_bare": size_bare,
            "max_bare_size": max_bare, "bare_liberal": bool(max_bare > C.SIZE_TOL), "t_pass": t_pass, "t_contra": t_contra,
            "size_registered": size_reg, "power": power}


def premise_c() -> dict:
    fs, cs = D.fut_series(C.FUT), D.crypto_series(C.BTC)
    P = D.panel(C.FUT, C.BTC, fs=fs, cs=cs)
    zall = D.crypto_z_all(cs)
    out = {"IS": _seg_ps1d(P, zall, "IS", C.SEED + 31, 300), "HO": _seg_ps1d(P, zall, "HO", C.SEED + 32, 400)}
    # arms' lines (ES primary-style and ETH) so the run can apply the same rule to arms (no verdict weight)
    arms = {}
    fe = D.fut_series(C.FUT_ARM)
    ce = D.crypto_series(C.ETH)
    for key, (f_, c_, zsrc) in {"ES_F|BTCUSDT": (fe, cs, zall), "NQ_F|ETHUSDT": (fs, ce, D.crypto_z_all(ce))}.items():
        Pa = D.panel(fs=f_, cs=c_)
        arms[key] = {sg: {k: v for k, v in _seg_ps1d(Pa, zsrc, sg, C.SEED + 33 + i, 150).items() if k in ("t_pass", "t_contra", "max_bare_size", "worlds_per_config")}
                     for i, sg in enumerate(("IS", "HO"))}
    out["arms_lines"] = arms
    size_ok = all(max(v["pass"], v["contra"]) <= C.SIZE_TOL for sg in ("IS", "HO") for v in out[sg]["size_registered"].values())
    out["checks"] = {"registered_rule_size_<=0.06_all_b0_IS_HO": bool(size_ok)}
    out["power_IS_delta0.10"] = out["IS"]["power"][f"b0={C.POWER_B0:g}|d=0.1"]["registered"]
    out["power_HO_delta0.10"] = out["HO"]["power"][f"b0={C.POWER_B0:g}|d=0.1"]["registered"]
    out["later_read_needed"] = bool(out["power_HO_delta0.10"] < 0.5)
    C.save("premise_c.json", out)
    C.log("c", {sg: (out[sg]["max_bare_size"], out[sg]["t_pass"], out[sg]["t_contra"], out[sg]["power"]) for sg in ("IS", "HO")})
    return out


def premise_d() -> dict:
    Z = D.daily_z("BTC_F", "ES_F")
    yr = Z["ds"].str.slice(0, 4).cast(int).to_numpy()
    za, zb = Z["za"].to_numpy(), Z["zb"].to_numpy()
    years = {}
    for y in range(2018, 2027):
        m = yr == y
        if m.sum() < 100:
            continue
        r = float(np.corrcoef(za[m], zb[m])[0, 1])
        ratio = S.boot_se_ratio(za[m], zb[m], C.CORR_NBOOT, C.CORR_BLOCK, C.SEED + 40 + y)
        years[y] = {"n": int(m.sum()), "r": r, "se_ratio_boot_over_fisher": ratio}
    ref = float(np.mean([years[y]["r"] for y in C.CORR_REF_YEARS]))
    factor = float(max(1.0, max(v["se_ratio_boot_over_fisher"] for v in years.values())))
    # power: n 250, true 2027 r at a few levels
    from math import atanh, sqrt

    from ai_trader.research.cryeq.common import norm_sf

    pw = {}
    for rho in (ref, ref + 0.10, ref + 0.15, ref + 0.20, ref + 0.25):
        se = factor / sqrt(250 - 3)
        pw[f"{rho:.3f}"] = float(norm_sf(1.6448536269514722 - (atanh(rho) - atanh(ref)) / se))
    out = {"years": years, "ref_2019_2022_mean": ref, "fisher_factor": factor, "power_n250": pw,
           "btc_f_last": max(D.cotx_close("BTC_F")), "es_f_last": max(D.cotx_close("ES_F")),
           "note": "2023-2026 yearly correlations are printed here and were seen (CLUSX's trend); the reference years are 2019-2022."}
    out["checks"] = {"corr_ref_years_present": all(y in years for y in C.CORR_REF_YEARS)}
    C.save("premise_d.json", out)
    C.log("d", ref, factor, pw)
    return out


def premise_e() -> dict:
    from ai_trader.research.ledger import family_of, n_trials

    root = C.ledger_root()
    fam = family_of(C.FAMILY, root=root)
    reg = C.origin_registry()
    parts = {k: C.load(f"premise_{k}.json") for k in "abcd"}
    files = {f"src/ai_trader/research/btceq/{f}.py": _sha(C.ROOT / "src" / "ai_trader" / "research" / "btceq" / f"{f}.py", lf=True) for f in ("common", "data", "stats", "run", "later")
             if (C.ROOT / "src" / "ai_trader" / "research" / "btceq" / f"{f}.py").exists()}
    data = {p: _sha(C.ROOT / p) for p in ("data/raw/ext/NQ_F_1h.parquet", "data/raw/ext/ES_F_1h.parquet", "data/raw/ext/manifest.json",
                                           "data/research/casclong/bn1h/BTCUSDT.parquet", "data/research/casclong/bn1h/ETHUSDT.parquet",
                                           "data/research/cotx/raw/BTC_F.parquet", "data/research/cotx/raw/ES_F.parquet", "data/research/cotx/raw/BTC-USD.parquet")}
    checks = {}
    for k in "abcd":
        checks |= {f"{k}:{n}": bool(v) for n, v in parts[k]["checks"].items()}
    checks["family_DESKAUD_maps_FORECAST"] = fam == "FORECAST"
    checks["ids_new_on_origin"] = not any(i in reg for i in C.IDS)
    out = {"checks": checks, "all_pass": all(checks.values()), "family": C.FAMILY, "ledger_family": fam,
           "n_trials": {fam: n_trials(fam, root=root), "PROGRAM": n_trials("PROGRAM", root=root)},
           "pins": {"code": files, "data": data}, "t_lines": {sg: {"pass": parts["c"][sg]["t_pass"], "contra": parts["c"][sg]["t_contra"]} for sg in ("IS", "HO")},
           "t_lines_arms": {k: {sg: {"pass": v[sg]["t_pass"], "contra": v[sg]["t_contra"]} for sg in ("IS", "HO")} for k, v in parts["c"]["arms_lines"].items()},
           "later_read_needed": parts["c"]["later_read_needed"], "corr_ref": parts["d"]["ref_2019_2022_mean"], "fisher_factor": parts["d"]["fisher_factor"]}
    C.save("premise.json", out)
    C.log("e", out["all_pass"], [k for k, v in checks.items() if not v])
    return out


def main(argv: list[str]) -> None:
    steps = argv or ["all"]
    if steps == ["all"]:
        steps = list("abcde")
    for s in steps:
        {"a": premise_a, "b": premise_b, "c": premise_c, "d": premise_d, "e": premise_e}[s]()


if __name__ == "__main__":
    main(sys.argv[1:])
