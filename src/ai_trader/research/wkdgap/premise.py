"""WKDGAP premise D-WKDGAP-P (RB-1 / PS-1 / PS-1(d) / IP-1), run BEFORE registration. No Sunday, Friday or Monday gap and no
WKLEARN regression coefficient is computed on the real series: coverage counts only value presence and matched counts; the
gap null checks run on relabelled ordinary Tuesdays / Thursdays (their own gaps, demeaned); the WKLEARN checks run on worlds
whose D is 0 by construction (block-resampled realised series, real y against the realised series shifted by >= 52 weeks).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.wkdgap.premise [a b c d e]
      -> data/research/wkdgap/premise.json (+ premise_a .. _e.json)

a  coverage: usable Sunday / Friday / Monday / relabel rows with both w1 and RV_08 and >= 2 matched, excluded release Fridays,
   ETH Sundays / Fridays, the WKLEARN weekly grid (weeks with y, with r, with xb and xf both).
b  RB-1: WKIEV's stored Sunday and Friday levs (per period and n) and the Saturday gap -0.63 / -0.52 / -0.07 (HO -0.15)
   rebuilt from frozen wkiev code; HOLOPT's pooled lev -0.15966 / OPTREL's event levs / the ledger family via WKIEV's frozen
   part_b; O6FOMC -> OPTIONS on origin's trials.yaml.
c  PS-1(d) / IP-1 for the gap rules: worlds = relabelled-Tuesday gaps (cells demeaned) in 26-week blocks (HO 4-week) with the
   B family from Thursdays; Thursday worlds with B from Tuesdays; dispersion-mismatch worlds (Thursday gaps x 1.5 against the
   unscaled Tuesday B). Lines recomputed in every world (HO at the registered 0.025 / 0.975 quantiles, the 0.05 lines kept
   as the before-fix disclosure); size of every single family, of WKIEV's 1.645 pooled S and of the
   registered rule; power at planted -0.10 / -0.20 / -0.30 (IS joint rule and HO); DCHK22's 0.5 haircut reported beside.
d  PS-1(d) / IP-1 for WKLEARN: D = 0 worlds (K: realised series resampled in 26-week circular blocks, y = c m_sym + y's own
   demeaned values in 26-week blocks, c 0 / 0.5; H: real y against the realised series circularly shifted by 52 .. n-52 weeks);
   lines (F1, F2, F3) recomputed in every world; size of each family and of the rule; power at planted learning
   y += beta xb (beta 0.25 / 0.5 / 1.0) and the contradiction rate at y += beta xf.
e  pins (sha256[:16] of inputs and code, LF bytes).
"""

from __future__ import annotations

import hashlib
import json
import sys
from datetime import date

import numpy as np

from . import common as C
from . import stats as S

EFF = (-0.10, -0.20, -0.30)
BETA = (0.25, 0.5, 1.0)
BLOCK_CHECK = 26
N_LW = 200                                    # WKLEARN check worlds per construction
N_LS = 200                                    # surrogates per family inside one check world


def sha(p) -> str:
    return hashlib.sha256(open(p, "rb").read().replace(b"\r\n", b"\n")).hexdigest()[:16]


def sha_raw(p) -> str:
    return hashlib.sha256(open(p, "rb").read()).hexdigest()[:16]


# ============================================================================ a
def part_a() -> dict:
    b = C.base()
    out: dict = {"checks": {}, "coverage": {}}
    for kind in ("sun", "fri", "mon", "tue", "thu"):
        ev = S.gap_rows(kind, b, read_event=False)
        out["coverage"][kind] = {s: {"usable": sum(1 for x in ev if x["seg"] == s),
                                     "matched_mean": float(np.mean([x["n_matched"] for x in ev if x["seg"] == s])) if any(x["seg"] == s for x in ev) else None}
                                 for s in C.SEGS_ALL}
    from ai_trader.research.wkiev import stats as WS

    fr = WS.anchors("fri")
    out["release_fridays_excluded"] = {s: sum(1 for d, _ in fr if d in b["rel"] and C.seg_of(d) == s) for s in C.SEGS_ALL}
    out["holiday_fridays_kept"] = {s: sum(1 for d, _ in fr if d in b["hol"] and d not in b["rel"] and C.seg_of(d) == s) for s in C.SEGS_ALL}
    be = C.base(C.ROWS_ETH, "ETHUSDT")
    out["eth"] = {k: {s: sum(1 for x in S.gap_rows(k, be, read_event=False, start=C.ETH_START) if x["seg"] == s) for s in ("E3", "HO")}
                  for k in ("sun", "fri")}
    wk = S.weekly(b)
    y_ok, r_ok = np.isfinite(wk["y"]), np.isfinite(wk["r"])
    xb, xf = S.windows(np.where(r_ok, 0.0, np.nan)[None, :], wk["ho"])      # presence only (values replaced by 0)
    both = y_ok & np.isfinite(xb[0]) & np.isfinite(xf[0])
    out["learn"] = {"weeks": len(wk["dates"]), "y_usable": int(y_ok.sum()), "r_usable": int(r_ok.sum()),
                    "rows_IS": int((both & ~wk["ho"]).sum()), "rows_HO": int((both & wk["ho"]).sum()),
                    "first": str(wk["dates"][0]), "last": str(wk["dates"][-1])}
    cv = out["coverage"]
    out["checks"]["sun_usable_ge_40_every_period"] = all(cv["sun"][s]["usable"] >= 40 for s in C.GAP_SEGS)
    out["checks"]["fri_usable_ge_40_every_period"] = all(cv["fri"][s]["usable"] >= 40 for s in C.GAP_SEGS)
    out["checks"]["sun_fri_HO_ge_15"] = cv["sun"]["HO"]["usable"] >= 15 and cv["fri"]["HO"]["usable"] >= 15
    out["checks"]["tue_thu_usable_ge_30_every_period"] = all(cv[k][s]["usable"] >= 30 for k in ("tue", "thu") for s in C.GAP_SEGS)
    out["checks"]["learn_rows_IS_ge_200"] = out["learn"]["rows_IS"] >= 200
    return out


# ============================================================================ b
def part_b() -> dict:
    from ai_trader.research.wkiev import common as WC
    from ai_trader.research.wkiev import premise as WP
    from ai_trader.research.wkiev import stats as WS

    out: dict = {"checks": {}}
    st = json.loads(C.WKIEV_RES.read_text(encoding="utf-8"))["arms"]
    hol, cal = set(WC.holidays()), WC.calendar()
    near = WC.near_rel(cal)
    w1 = WC.rows(WC.ROWS_BTC, "w1")
    rv = WC.rv08("BTCUSDT")
    ratio = {d: rv[d] / w1[d] for d in w1 if d in rv}
    got = {}
    for kind in ("sun", "fri"):
        ev = WS.lev(WS.anchors(kind), w1, hol, near)
        got[kind] = {s: (float(np.mean([e["x"] for e in ev if e["seg"] == s])), sum(1 for e in ev if e["seg"] == s)) for s in WC.SEGS}
    ev = WS.lev(WS.anchors("sat"), ratio, hol, near)
    got["gap_sat"] = {s: (float(np.mean([e["x"] for e in ev if e["seg"] == s])), sum(1 for e in ev if e["seg"] == s)) for s in ("E1", "E2", "E3", "HO")}
    stored = {"sun": st["sun"]["level"], "fri": st["fri"]["level"], "gap_sat": st["gap_rv08_over_w1"]}
    diffs = {}
    for k, g in got.items():
        diffs[k] = {s: abs(g[s][0] - stored[k]["means"][s]) for s in g if s in stored[k]["means"]}
        out[f"{k}_rebuilt"] = {s: g[s][0] for s in g}
        out[f"{k}_n"] = {s: g[s][1] for s in g}
        out[f"{k}_stored"] = stored[k]["means"]
        out["checks"][f"wkiev_{k}_means_equal_1e-12"] = all(v < 1e-12 for v in diffs[k].values()) and len(diffs[k]) >= 4
        out["checks"][f"wkiev_{k}_n_equal"] = all(g[s][1] == stored[k]["n"][s] for s in diffs[k])
    out["checks"]["gap_sat_rounds_-0.63_-0.52_-0.07"] = [round(got["gap_sat"][s][0], 2) for s in ("E1", "E2", "E3")] == [-0.63, -0.52, -0.07]
    wb = WP.part_b()
    out["wkiev_part_b"] = {k: v for k, v in wb.items() if k != "checks"}
    out["checks"] |= {f"wkiev_part_b.{k}": v for k, v in wb["checks"].items()}
    return out


# ============================================================================ c
def _panel(kind: str, b: dict, segs) -> dict:
    return S.cells(S.gap_rows(kind, b), segs)


def part_c() -> dict:
    b = C.base()
    rng = np.random.default_rng(C.SEED)
    segs = C.GAP_SEGS + ("HO",)
    tue = _panel("tue", b, segs)
    thu = _panel("thu", b, segs)
    dm = lambda p: {s: p[s]["x"] - p[s]["x"].mean() for s in segs}  # noqa: E731
    tc, hc = dm(tue), dm(thu)
    n_t = {s: len(tc[s]) for s in segs}
    out: dict = {"checks": {}, "n_tue": n_t, "n_thu": {s: len(hc[s]) for s in segs},
                 "sd_tue": {s: float(np.std(tc[s], ddof=1)) for s in segs}, "sd_thu": {s: float(np.std(hc[s], ddof=1)) for s in segs}}
    designs = {"tue_worlds_B_thu": (tc, hc, 1.0), "thu_worlds_B_tue": (hc, tc, 1.0), "thu_x1.5_worlds_B_tue": (hc, tc, 1.5)}
    for name, (Wv, Bv, k) in designs.items():
        worlds = {s: k * Wv[s][S.WS.mbb_idx(len(Wv[s]), BLOCK_CHECK if s != "HO" else C.BLOCK_LEVEL, C.N_WORLD, rng)] for s in segs}
        r0 = S.world_rule({s: worlds[s] for s in C.GAP_SEGS}, {s: Bv[s] for s in C.GAP_SEGS}, rng)
        h0 = S.world_rule_ho(worlds["HO"], Bv["HO"], rng)
        d = {"size": r0, "ho_size": h0, "ho_size_q05_before_fix": S.world_rule_ho(worlds["HO"], Bv["HO"], rng, q=0.05),
             "power": {}, "ho_power": {}}
        for e in EFF:
            d["power"][str(e)] = S.world_rule({s: worlds[s] for s in C.GAP_SEGS}, {s: Bv[s] for s in C.GAP_SEGS}, rng, eff=e)["pass"]
            d["ho_power"][str(e)] = S.world_rule_ho(worlds["HO"], Bv["HO"], rng, eff=e)["pass"]
        out[name] = d
        C.log("c", name, r0["pass"], r0["contra"], d["power"], d["ho_power"])
    D = [out[k] for k in designs]
    out["max_size_pass"] = max(x["size"]["pass"] for x in D)
    out["max_size_contra"] = max(x["size"]["contra"] for x in D)
    out["max_ho_size"] = max(max(x["ho_size"]["pass"], x["ho_size"]["fail"]) for x in D)
    out["min_power"] = {str(e): min(x["power"][str(e)] for x in D) for e in EFF}
    out["min_ho_power"] = {str(e): min(x["ho_power"][str(e)] for x in D) for e in EFF}
    out["power_dchk22_haircut"] = {e: 0.5 * v for e, v in out["min_power"].items()}
    out["liberal_single_families"] = sorted({f"{k}:{f}" for k, x in zip(designs, D, strict=True)
                                             for f, v in x["size"]["single_family_pass"].items() if v > C.SIZE_TOL}
                                            | {f"{k}:HO:{f}" for k, x in zip(designs, D, strict=True)
                                               for f, v in x["ho_size"]["single_family_pass"].items() if v > C.SIZE_TOL})
    out["checks"]["gap_size_pass_le_tol"] = out["max_size_pass"] <= C.SIZE_TOL
    out["checks"]["gap_size_contra_le_tol"] = out["max_size_contra"] <= C.SIZE_TOL
    out["checks"]["gap_ho_size_le_tol"] = out["max_ho_size"] <= C.SIZE_TOL
    out["checks"]["gap_power_at_-0.30_gt_0.5"] = out["min_power"]["-0.3"] > 0.5
    return out


# ============================================================================ d
def _learn_world_rates(Y: np.ndarray, R: np.ndarray, ho: np.ndarray, rows: np.ndarray, rng) -> dict:
    """Apply the registered WKLEARN rule (lines recomputed per world) to every world (rows of Y, R)."""
    pas, con, single = [], [], {"F1": [], "F2": [], "F3": []}
    single_c = {"F1": [], "F2": [], "F3": []}
    for i in range(len(Y)):
        st = S.learn_stat(Y[i], R[i], ho, rows)
        ln = S.learn_null(Y[i], R[i], ho, rows, N_LS, rng)
        rr = S.learn_rule(st, ln)
        pas.append(rr["pass"])
        con.append(rr["contra"])
        for f, (lo, hi) in ln["families"].items():
            single[f].append(st["D"] > hi and st["b_back"] > 0)
            single_c[f].append(st["D"] < lo)
    return {"pass": float(np.mean(pas)), "contra": float(np.mean(con)), "single_family_pass": {k: float(np.mean(v)) for k, v in single.items()},
            "single_family_contra": {k: float(np.mean(v)) for k, v in single_c.items()}, "worlds": len(Y)}


def part_d() -> dict:
    b = C.base()
    rng = np.random.default_rng(C.SEED + 4)
    wk = S.weekly(b)
    y, r, ho = wk["y"], wk["r"], wk["ho"]
    n = len(y)
    my, mr = np.isfinite(y), np.isfinite(r)
    rows_is = ~ho
    out: dict = {"checks": {}, "n_weeks": n}
    yz = np.where(my, y - np.nanmean(y), np.nan)
    # K worlds: block-resampled realised, y = c m_sym + y's own demeaned values in 26-week blocks (independent of r)
    def kworlds(c: float, beta: float = 0.0, fwd: bool = False, nw: int = N_LW):
        iR = S.WS.mbb_idx(n, BLOCK_CHECK, nw, rng)
        iY = S.WS.mbb_idx(n, BLOCK_CHECK, nw, rng)
        R = np.where(mr[None, :], np.where(np.isfinite(r[iR]), r[iR], np.nanmean(r)), np.nan)
        E = np.where(np.isfinite(yz[iY]), yz[iY], 0.0)
        ms = S.sym_mean(R, ho)
        xb, xf = S.windows(R, ho)
        Y = np.nanmean(y) + c * np.where(np.isfinite(ms), ms - np.nanmean(ms), 0.0) + E
        if beta:
            X = xf if fwd else xb
            Y = Y + beta * np.where(np.isfinite(X), X - np.nanmean(X), 0.0)
        Y[:, ~my] = np.nan
        return Y, R
    # H worlds: real y against the realised series circularly shifted by 52 .. n-52 weeks (real structure, no alignment)
    def hworlds(beta: float = 0.0, fwd: bool = False, nw: int = N_LW):
        ks = rng.integers(52, n - 52, size=nw)
        R = np.stack([np.roll(r, k) for k in ks])
        Y = np.repeat(y[None, :], nw, 0)
        if beta:
            xb, xf = S.windows(R, ho)
            X = xf if fwd else xb
            Y = Y + beta * np.where(np.isfinite(X), X - np.nanmean(X), 0.0)
            Y[:, ~my] = np.nan
        return Y, R
    size = {}
    for name, (Y, R) in {"K_c0": kworlds(0.0), "K_c0.5": kworlds(0.5), "H_shift": hworlds()}.items():
        size[name] = _learn_world_rates(Y, R, ho, rows_is, rng)
        C.log("d size", name, size[name]["pass"], size[name]["contra"], size[name]["single_family_pass"])
    out["size"] = size
    pw, pc = {}, {}
    for beta in BETA:
        Y, R = kworlds(0.5, beta=beta)
        Yh, Rh = hworlds(beta=beta)
        pw[str(beta)] = {"K": _learn_world_rates(Y, R, ho, rows_is, rng)["pass"], "H": _learn_world_rates(Yh, Rh, ho, rows_is, rng)["pass"]}
        Y, R = kworlds(0.5, beta=beta, fwd=True)
        pc[str(beta)] = {"K_contra": _learn_world_rates(Y, R, ho, rows_is, rng)["contra"]}
        C.log("d power", beta, pw[str(beta)], pc[str(beta)])
    out["power_learning"] = pw
    out["contra_rate_forecasting"] = pc
    # HO: rows = HO weeks (xb may reach into IS), lines from the same families
    Yh, Rh = kworlds(0.5, beta=1.0, nw=100)
    out["ho_power_beta1"] = _learn_world_rates(Yh, Rh, ho, ho, rng)["pass"]
    Y0, R0 = kworlds(0.0, nw=100)
    out["ho_size"] = _learn_world_rates(Y0, R0, ho, ho, rng)
    out["max_size_pass"] = max(v["pass"] for v in size.values())
    out["max_size_contra"] = max(v["contra"] for v in size.values())
    out["liberal_single_families"] = sorted(f"{k}:{f}" for k, v in size.items() for f, x in v["single_family_pass"].items() if x > C.SIZE_TOL)
    out["min_power"] = {k: min(v.values()) for k, v in pw.items()}
    out["checks"]["learn_size_pass_le_tol"] = out["max_size_pass"] <= C.SIZE_TOL
    out["checks"]["learn_size_contra_le_tol"] = out["max_size_contra"] <= C.SIZE_TOL
    return out


# ============================================================================ e
def part_e() -> dict:
    from .later import pins_now

    C.save("pins_later.json", pins_now())
    files = ["src/ai_trader/research/wkdgap/common.py", "src/ai_trader/research/wkdgap/stats.py", "src/ai_trader/research/wkdgap/premise.py",
             "src/ai_trader/research/wkdgap/run.py", "src/ai_trader/research/wkdgap/later.py",
             "src/ai_trader/research/wkiev/common.py", "src/ai_trader/research/wkiev/stats.py",
             "src/ai_trader/research/holopt/common.py", "src/ai_trader/research/holopt/stats.py"]
    pins = {f: sha(C.ROOT / f) for f in files}
    pins |= {"optrel/days_BTC.parquet": sha_raw(C.ROWS_BTC), "ethopt/days_ETH.parquet": sha_raw(C.ROWS_ETH),
             "wkiev/res.json": sha_raw(C.WKIEV_RES), "holopt/res.json": sha_raw(C.HOLOPT_RES)}
    return {"pins": pins, "checks": {"optrel_rows_pin_matches_ideation": pins["optrel/days_BTC.parquet"] == "724e9f248ba41f96"}}


def assemble() -> dict:
    checks = {}
    for k in "abcde":
        p = C.OUT / f"premise_{k}.json"
        if p.exists():
            checks |= {f"{k}.{n}": v for n, v in C.load(f"premise_{k}.json")["checks"].items()}
    pr = {"checks": checks, "all_pass": bool(checks) and all(checks.values()) and all((C.OUT / f"premise_{k}.json").exists() for k in "abcde"),
          "n_checks": len(checks), "n_pass": sum(checks.values())}
    C.save("premise.json", pr)
    return pr


if __name__ == "__main__":
    parts = sys.argv[1:] or list("abcde")
    for k in parts:
        C.log("part", k)
        C.save(f"premise_{k}.json", {"a": part_a, "b": part_b, "c": part_c, "d": part_d, "e": part_e}[k]())
    print(json.dumps(assemble(), indent=1))
