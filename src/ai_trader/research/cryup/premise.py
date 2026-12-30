"""CRYUP premise D-CRYUP-P (charter v4 PS-1 / PS-1(d) / RB-1 / IP-1), before registration. Counts, reproductions, null
simulations and power only: no statistic of a MEC-CRYEQ-UP target is computed here (no ETF outcome on a BTC up-stress day is
counted). The shift null uses the ETF's outcomes on ordinary days only (neither up- nor down-stress); the power simulations are
parametric on the real up-stress counts and episode structure.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/ops/governor.py run --mb 600 --slots light --threads 1 \
        --name cryup -- .venv/Scripts/python.exe -W ignore -m ai_trader.research.cryup.premise [a b c assemble | all]

a  Counts: BTC up-stress days per era at +1.5 / +2 sd paired with QQQ days (and down-stress at -1.5, the ideation pilot's
   53 / 33 / 60 / HO 10, 27 / 16 / 31 / 8, 45 / 45 / 32 / 11), episodes, weekend share; arms' counts (IVV, IWM, ETH on the lake,
   the 16:00 ET alignment, the union arm, the QQQUSDT perp in HO); overlap of up- and down-stress episodes.
b  RB-1: MEC-CRYEQ-STRESS's down-side numbers from CRYEQ's frozen code (cryeq.run._cells on cryeq.data.pairs('QQQ', 1.5)) equal
   data/research/cryeq/res_stress.json's primary cells exactly (D, counts, lb90, ub90, null q95 per era: 0.178 / 0.533 / 0.406 /
   GAP 0.455 / HO 0.545), and the registered CRYEQ thresholds.
c  PS-1(d) and IP-1: (1) a synthetic zero-correlation world with a common vol factor (Forbes-Rigobon): co-exceedance inflated on
   up-stress days, D_up centred at 0, false-pass rates; (2) the real design: the ordinary-day shift null per era (its q95 is the
   threshold to register), the parent-style null, and the false-pass rates on the null's pseudo sets of (i) the ideation's day-
   bootstrap rule (D_up > 0, day lb90 > 0), (ii) the episode-bootstrap rule, (iii) the calibrated rule, on every pseudo set
   (first run: a 1-in-5 subsample and 300 synthetic worlds; disclosed in the premise report); (3) power of the
   calibrated rule at D_up 0.10 / 0.15 / 0.20 / 0.30 (tail mass T 0.32 / 0.40 / 0.50) on the real up-stress counts and episodes,
   per era, joint and HO.
"""

from __future__ import annotations

import json
import sys
from datetime import UTC, date, datetime

import numpy as np
import polars as pl

from . import common as C
from . import data as D
from . import stats as S


def _era_counts(p: pl.DataFrame) -> dict:
    out = {}
    for e in C.SEGS:
        x = p.filter(pl.col("era") == e)
        su = x.filter(pl.col("ustress"))["ds"].to_list()
        sdn = x.filter(pl.col("dstress"))["ds"].to_list()
        out[e] = {"paired_days": x.height, "up_stress_days": len(su), "up_episodes": int(C.episodes(su).max() + 1) if su else 0,
                  "down_stress_days": len(sdn), "first": x["ds"].min(), "last": x["ds"].max()}
    return out


# ============================================================================ a
def part_a() -> dict:
    res: dict = {"part": "a", "checks": {}}
    res["pairs"] = {}
    for nm, fn in (("QQQ_1.5", lambda: D.pairs("QQQ", 1.5)), ("QQQ_2.0", lambda: D.pairs("QQQ", 2.0)), ("IVV_1.5", lambda: D.pairs("IVV", 1.5)),
                   ("IWM_1.5", lambda: D.pairs("IWM", 1.5)), ("QQQ_ETHlake_1.5", lambda: D.pairs_eth(1.5)),
                   ("QQQ_union_1.5", lambda: D.pairs_union("QQQ", 1.5)), ("QQQ_exact_1.5", lambda: D.pairs_exact(1.5)),
                   ("QQQUSDT_HO_1.5", lambda: D.pairs_perp("QQQUSDT", 1.5))):
        res["pairs"][nm] = _era_counts(fn())
    from ai_trader.research.cryeq import data as CD

    bd = CD.btc_daily(1.5)
    rb, sd = bd["r_b"].to_numpy(), bd["sd_b"].to_numpy()
    ok = np.isfinite(rb) & np.isfinite(sd)
    us = ok & (rb > 1.5 * np.where(ok, sd, 0))
    era = np.array([C.era_of(x) for x in bd["ds"].to_list()], dtype=object)
    wd = np.array([date.fromisoformat(x).isoweekday() for x in bd["ds"].to_list()])
    res["up_stress_calendar"] = {e: {"calendar_days": int((era == e).sum()), "up_stress": int((us & (era == e)).sum()),
                                     "weekend_share": float((wd[us & (era == e)] >= 6).mean()) if (us & (era == e)).any() else None} for e in C.SEGS}
    # overlap: up-stress days within 3 days of a down-stress day (V-shaped episodes)
    p = D.pairs("QQQ", 1.5)
    ds = p["ds"].to_list()
    o = [date.fromisoformat(x).toordinal() for x in ds]
    dn = {o[i] for i in range(len(ds)) if p["dstress"][i]}
    near = {}
    for e in C.SEGS:
        idx = [i for i in range(len(ds)) if p["era"][i] == e and p["ustress"][i]]
        near[e] = int(sum(any(abs(o[i] - t) <= 3 for t in dn) for i in idx))
    res["up_days_within_3d_of_down_stress"] = near
    pilot = {"up_1.5": {"E1": 53, "E2": 33, "E3": 60, "HO": 10}, "up_2.0": {"E1": 27, "E2": 16, "E3": 31, "HO": 8},
             "down_1.5": {"E1": 45, "E2": 45, "E3": 32, "HO": 11}}
    got = {"up_1.5": {e: res["pairs"]["QQQ_1.5"][e]["up_stress_days"] for e in pilot["up_1.5"]},
           "up_2.0": {e: res["pairs"]["QQQ_2.0"][e]["up_stress_days"] for e in pilot["up_2.0"]},
           "down_1.5": {e: res["pairs"]["QQQ_1.5"][e]["down_stress_days"] for e in pilot["down_1.5"]}}
    res["pilot"] = {"want": pilot, "got": got}
    res["checks"]["a.pilot_counts_exact"] = bool(got == pilot)
    res["checks"]["a.up_days_per_is_era_ge_25"] = bool(all(res["pairs"]["QQQ_1.5"][e]["up_stress_days"] >= 25 for e in C.IS_ERAS))
    C.save("premise_a.json", res)
    C.log("a", got, near)
    return res


# ============================================================================ b
def part_b() -> dict:
    res: dict = {"part": "b", "checks": {}}
    from ai_trader.research.cryeq import common as CQ
    from ai_trader.research.cryeq import data as CD
    from ai_trader.research.cryeq import run as CR

    cells = C.jsonable(CR._cells(CD.pairs("QQQ", CQ.K_STRESS)))
    ref = json.loads((CQ.OUT / "res_stress.json").read_text(encoding="utf-8"))["primary"]
    keys = ("n_days", "n_stress", "episodes", "down", "up", "D", "lb90", "ub90", "null_q05", "null_q50", "null_q95", "p_shift", "p_boot", "pass", "contra")
    diff = {e: [k for k in keys if cells[e].get(k) != ref[e].get(k)] for e in ref}
    res["cryeq_down_side"] = {e: {k: cells[e].get(k) for k in ("n_stress", "down", "up", "D", "lb90", "null_q95", "pass")} for e in cells}
    res["cryeq_diff_keys"] = diff
    res["checks"]["b.cryeq_down_side_exact"] = bool(all(not v for v in diff.values()))
    reg = {"E1": 0.11161616161616143, "E2": 0.07117940199335542, "E3": 0.09375, "GAP": 0.09523809523809523, "HO": 0.199090909090909}
    res["checks"]["b.cryeq_registered_thresholds_exact"] = bool(all(cells[e]["null_q95"] == reg[e] for e in reg))
    want_d = {"E1": 0.178, "E2": 0.533, "E3": 0.406, "GAP": 0.455, "HO": 0.545}
    res["checks"]["b.cryeq_reported_D_3dp"] = bool(all(round(cells[e]["D"], 3) == v for e, v in want_d.items()))
    C.save("premise_b.json", res)
    C.log("b", res["checks"], res["cryeq_down_side"])
    return res


# ============================================================================ c
def _trailing_sd(r: np.ndarray, w: int) -> np.ndarray:
    n = len(r)
    out = np.full(n, np.nan)
    c1 = np.r_[0, np.cumsum(r)]
    c2 = np.r_[0, np.cumsum(r * r)]
    t = np.arange(w, n)
    s1 = c1[t] - c1[t - w]
    s2 = c2[t] - c2[t - w]
    out[t] = np.sqrt(np.maximum(s2 - s1 * s1 / w, 0) / (w - 1))
    return out


def synth_world(rng: np.random.Generator, n: int, phi: float = 0.985, sd_h: float = 0.5) -> dict:
    """Zero correlation, common vol factor (CRYEQ's world): r_B = 0.035 e^h t4 / sqrt 2, r_Q = 0.012 e^h t4' / sqrt 2."""
    burn = 200
    e = rng.standard_normal(n + burn) * sd_h * np.sqrt(1 - phi * phi)
    h = np.zeros(n + burn)
    for t in range(1, n + burn):
        h[t] = phi * h[t - 1] + e[t]
    v = np.exp(h)
    rb = 0.035 * v * rng.standard_t(4, n + burn) / np.sqrt(2)
    rq = 0.012 * v * rng.standard_t(4, n + burn) / np.sqrt(2)
    sb, sq = _trailing_sd(rb, 60), _trailing_sd(rq, 60)
    k = slice(burn, None)
    rb, rq, sb, sq = rb[k], rq[k], sb[k], sq[k]
    z = rq / sq
    return {"ustress": rb > C.K_UP * sb, "dstress": rb < -C.K_UP * sb, "down": z <= -1, "up": z >= 1, "absz": np.abs(z)}


def _eps_of_idx(idx: np.ndarray) -> np.ndarray:
    return np.r_[0, np.cumsum(np.diff(idx) > C.EPISODE_GAP)] if len(idx) else np.zeros(0, np.int64)


def part_c(n_synth: int = 1000, n_pow: int = 400) -> dict:
    res: dict = {"part": "c", "checks": {}}
    rng = np.random.default_rng(C.SEED + 1)
    # (1) synthetic common-vol, zero-correlation world (era length 750 paired days)
    Ds, coex, coex_o, day_pass, cal_pass, contra = [], [], [], 0, 0, 0
    for i in range(n_synth):
        w = synth_world(rng, 750)
        f, x = w["ustress"], w["dstress"]
        idx = np.nonzero(f)[0]
        ep = _eps_of_idx(idx)
        a, b = w["up"][f], w["down"][f]
        d = S.d_stat(a, b)
        bt = S.boot_d(a, b, ep, 1000, C.SEED + 100 + i)
        btd = S.boot_d(a, b, np.arange(len(a)), 1000, C.SEED + 400 + i)
        nul = S.shift_null(f, w["up"], w["down"], x)[::3]
        lb, ub = np.nanquantile(bt, 0.05), np.nanquantile(bt, 0.95)
        Ds.append(d)
        coex.append(float((w["absz"][f] > 1).mean()))
        coex_o.append(float((w["absz"][~f & ~x] > 1).mean()))
        day_pass += int(d > 0 and np.nanquantile(btd, 0.05) > 0)
        ok, ct = S.up_rule(d, lb, ub, float(np.quantile(nul, 0.95)))
        cal_pass += int(ok)
        contra += int(ct)
    res["synthetic"] = {"sims": n_synth, "mean_D_up": float(np.mean(Ds)), "sd_D_up": float(np.std(Ds)), "tail_rate_up_stress_days": float(np.mean(coex)),
                        "tail_rate_ordinary_days": float(np.mean(coex_o)), "false_pass_day_rule": day_pass / n_synth, "false_pass_calibrated": cal_pass / n_synth,
                        "false_contra_ub90": contra / n_synth}
    res["checks"]["c.synth_D_up_centred"] = bool(abs(np.mean(Ds)) < 0.01)
    res["checks"]["c.synth_coexceedance_trap_shown"] = bool(np.mean(coex) > np.mean(coex_o) + 0.03)
    res["checks"]["c.synth_false_pass_calibrated_le_0.06"] = bool(cal_pass / n_synth <= 0.06)
    # (2) real design: ordinary-day shift null per era (registered thresholds), parent-style null, false-pass rates on pseudo sets
    p = D.pairs("QQQ", C.K_UP)
    res["real"] = {}
    thr = {}
    for e in C.SEGS:
        x = p.filter(pl.col("era") == e)
        f, xs = x["ustress"].to_numpy(), x["dstress"].to_numpy()
        up, dn = x["up"].to_numpy(), x["down"].to_numpy()
        nul = S.shift_null(f, up, dn, xs)
        nul_p = S.shift_null(f, up, dn, None)
        sets = S.shift_sets(f, xs)
        days = x["ds"].to_list()
        q95 = float(np.quantile(nul, 0.95))
        dp = ep_p = cp = ct = 0
        sub = sets                                  # every pseudo set (a 1-in-5 subsample gave 0.067 / 0.071 by sampling noise)
        for j, g in enumerate(sub):
            sd = [days[i] for i in np.nonzero(g)[0]]
            ep = C.episodes(sd)
            d = S.d_stat(up[g], dn[g])
            bt = S.boot_d(up[g], dn[g], ep, 1000, C.SEED + 2000 + j)
            btd = S.boot_d(up[g], dn[g], np.arange(int(g.sum())), 1000, C.SEED + 3000 + j)
            lb, ub = np.nanquantile(bt, 0.05), np.nanquantile(bt, 0.95)
            dp += int(d > 0 and np.nanquantile(btd, 0.05) > 0)
            ep_p += int(d > 0 and lb > 0)
            ok, c = S.up_rule(d, lb, ub, q95)
            cp += int(ok)
            ct += int(c)
        thr[e] = q95
        k = max(len(sub), 1)
        res["real"][e] = {"null_n": len(nul), "null_q05": float(np.quantile(nul, 0.05)), "null_q50": float(np.quantile(nul, 0.5)), "null_q95": q95,
                          "null_mean": float(nul.mean()), "parent_null_q50": float(np.quantile(nul_p, 0.5)), "parent_null_q95": float(np.quantile(nul_p, 0.95)),
                          "pseudo_sets_checked": len(sub), "false_pass_day_rule": dp / k, "false_pass_episode_rule": ep_p / k,
                          "false_pass_calibrated": cp / k, "false_contra_ub90": ct / k}
    res["thresholds_q95"] = thr
    res["checks"]["c.real_false_pass_calibrated_le_0.06"] = bool(all(res["real"][e]["false_pass_calibrated"] <= 0.06 for e in ("E1", "E2", "E3", "HO")))
    # (3) power of the calibrated rule (parametric tail outcomes on the real up-stress counts and episodes)
    pw: dict = {}
    for e in C.SEGS:
        x = p.filter((pl.col("era") == e) & pl.col("ustress"))
        ep = C.episodes(x["ds"].to_list())
        n = x.height
        pw[e] = {"n": n, "episodes": int(ep.max() + 1)}
        for T in (0.32, 0.40, 0.50):
            for Dd in (0.0, 0.10, 0.15, 0.20, 0.30):
                ok = ct = okd = 0
                for s in range(n_pow):
                    u = rng.random(n)
                    a = u < (T + Dd) / 2
                    b = (u >= (T + Dd) / 2) & (u < T)
                    d = S.d_stat(a, b)
                    bt = S.boot_d(a, b, ep, 1000, C.SEED + 5000 + s)
                    btd = S.boot_d(a, b, np.arange(n), 1000, C.SEED + 6000 + s)
                    lb, ub = np.nanquantile(bt, 0.05), np.nanquantile(bt, 0.95)
                    o, c = S.up_rule(d, lb, ub, thr[e])
                    ok += int(o)
                    ct += int(c)
                    okd += int(d > 0 and np.nanquantile(btd, 0.05) > 0)
                pw[e][f"T{T}_D{Dd}"] = {"pass": ok / n_pow, "contra": ct / n_pow, "pass_day_rule": okd / n_pow}
    for T in (0.32, 0.40, 0.50):
        for Dd in (0.10, 0.15, 0.20, 0.30):
            pw.setdefault("joint_IS", {})[f"T{T}_D{Dd}"] = float(np.prod([pw[e][f"T{T}_D{Dd}"]["pass"] for e in C.IS_ERAS]))
    res["power"] = pw
    res["later_read_needed"] = bool(pw["HO"]["T0.4_D0.15"]["pass"] < 0.5)
    C.save("premise_c.json", res)
    C.log("c", thr, {e: res["real"][e]["false_pass_day_rule"] for e in res["real"]}, pw["joint_IS"])
    return res


# ============================================================================ assemble
INPUTS = ("data/research/cotx/raw/BTC-USD.parquet", "data/research/cotx/raw/QQQ.parquet", "data/research/cotx/raw/IVV.parquet",
          "data/research/cotx/raw/IWM.parquet", "data/research/cryeq/res_stress.json")


def frozen_pins() -> dict:
    from ai_trader.research.cryeq import data as CD
    from ai_trader.research.cryeq import record as CR
    from ai_trader.research.cryeq import stats as SQ

    from . import later as LT
    from . import run as RN

    fns = [RN._cells, RN.verdicts_of, RN.run_up, LT.read_up_l, D.with_flags, D.pairs, D.pairs_eth, D.pairs_exact, D.pairs_perp, D.pairs_union,
           S.shift_null, S.shift_sets, S.up_rule, S.up_cell, CD.pairs, CD.btc_daily, CD.crypto_frame, CD.etf_daily, CD.pairs_exact,
           CD.btc_1600et, CD.perp_1600_pairs, CR.eth_lake_pairs, SQ.d_stat, SQ.boot_d, SQ.episode_sums]
    return {f"{f.__module__}.{f.__qualname__}": C.src_sha(f) for f in fns}


def assemble() -> dict:
    parts = {k: C.load(f"premise_{k}.json") for k in "abc"}
    checks = {k: v for p in parts.values() for k, v in p["checks"].items()}
    pr = {"all_pass": bool(all(checks.values())), "checks": checks, "built": datetime.now(UTC).isoformat(),
          "sha256": {rel: C.sha_file(C.ROOT / rel) for rel in INPUTS}, "pins": frozen_pins(),
          "thresholds_q95": parts["c"]["thresholds_q95"], "later_reads": {"MEC-CRYEQ-UP-L": parts["c"]["later_read_needed"]},
          "as_of": C.AS_OF.isoformat()}
    C.save("premise.json", pr)
    C.log("premise all_pass", pr["all_pass"], {k: v for k, v in checks.items() if not v})
    return pr


def main(argv: list[str]) -> None:
    steps = argv or ["all"]
    if steps == ["all"]:
        steps = ["a", "b", "c", "assemble"]
    for s in steps:
        C.log("premise part", s)
        {"a": part_a, "b": part_b, "c": part_c, "assemble": assemble}[s]()


if __name__ == "__main__":
    main(sys.argv[1:])
