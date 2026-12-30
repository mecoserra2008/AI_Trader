"""CRYEQ premise D-CRYEQ-P (charter v4 PS-1 / PS-1(d) / RB-1 / IP-1), before registration. Counts, reproductions, null
simulations and power only: no statistic of a MEC-CRYEQ-STRESS or MEC-TFPERP-WKBTC target is computed here (no ETF outcome on
a BTC stress day, no perp beta to BTC in any window). The shift null uses the ETF's outcomes on NON-stress days only; the
weekend-beta simulations use real BTC returns, the real week / window design and the perp's per-window variance (not its beta).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/ops/governor.py run --mb 1000 --slots light --threads 1 \
        --name cryeq -- .venv/Scripts/python.exe -W ignore -m ai_trader.research.cryeq.premise [a b c d assemble | all]

a  Counts: BTC-USD rows and gaps; ETF used rows per era; BTC stress days per era at -1.5 / -2 sd (calendar days, NYSE-paired
   days, weekend share, episodes); arms' counts (IVV, IWM, ETH, the 16:00 ET alignment from 2020-04, the union arm, the HO perps);
   the hourly panel: bars per segment and window, weeks, zero-volume shares, BTC's own weekend / off-hours variance ratio.
b  RB-1: (i) the ideation pilot's -2 sd stress-day counts 29 / 27 / 25 / HO 8; (ii) STRESSCORR's D-STRESS-HRS counts on the lake
   (H-AUD-CORR's stress clock: 456 / 934 / 174 / 337 per half); (iii) COSTOPX's D-COSTOP-CAP replay (spec A live 1,440 kept, stress
   w 1.0 1,309, 177 blocked; spec B 1,792 / 1,667 / 168) through costopx.run's frozen replay.
c  PS-1(d) and IP-1 for MEC-CRYEQ-STRESS: (1) a synthetic zero-correlation world with a common vol factor (Forbes-Rigobon's trap):
   co-exceedance inflated, D centred at 0, false-pass rates of the bootstrap-only and the calibrated rule; (2) the real design:
   the shift null per era (its q95 is the registered threshold), the bootstrap-only rule's false-pass rate on the null's pseudo
   sets; (3) power of the calibrated rule at D 0.10 / 0.15 / 0.20 / 0.30 with stress-day tail mass T 0.32 / 0.40 / 0.50 on the
   real stress-day counts and episode structure, per era, joint and HO.
d  PS-1(d) and IP-1 for MEC-TFPERP-WKBTC: a placebo perp y = beta x + e on the real BTC hours and design (equal beta in both windows,
   t(4) noise at the perp's per-window variance): Delta's null centre, the rule's false-pass rate, the correlation trap; power at
   Delta 0.10 / 0.20 / 0.30.
"""

from __future__ import annotations

import sys
from datetime import UTC, datetime

import numpy as np
import polars as pl

from . import common as C
from . import data as D
from . import stats as S

SEGS_STRESS = ("E1", "E2", "E3", "GAP", "HO")


# ============================================================================ a
def _era_counts(p: pl.DataFrame) -> dict:
    out = {}
    for e in SEGS_STRESS:
        x = p.filter(pl.col("era") == e)
        sd = x.filter(pl.col("stress"))["ds"].to_list()
        out[e] = {"paired_days": x.height, "stress_days": len(sd), "episodes": int(C.episodes(sd).max() + 1) if sd else 0,
                  "first": x["ds"].min(), "last": x["ds"].max()}
    return out


def union_pairs(etf: str = C.ETF_PRIMARY, k: float = C.K_STRESS) -> pl.DataFrame:
    """Arm: an ETF row is a stress row if any BTC calendar day in (previous used row, d] is a stress day (weekend / holiday
    stress days are carried to the next ETF row)."""
    q = D.etf_daily(etf)
    b = D.btc_daily(k)
    sdays = set(b.filter(pl.col("stress"))["ds"].to_list())
    okd = set(b.filter(pl.col("sd_b").is_finite())["ds"].to_list())
    ds = q["ds"].to_list()
    st = np.zeros(len(ds), bool)
    ok = np.zeros(len(ds), bool)
    from datetime import date, timedelta

    for i in range(1, len(ds)):
        a, d = date.fromisoformat(ds[i - 1]), date.fromisoformat(ds[i])
        span = [(a + timedelta(days=j)).isoformat() for j in range(1, (d - a).days + 1)]
        ok[i] = ds[i] in okd
        st[i] = any(x in sdays for x in span)
    j = q.with_columns(pl.Series("stress", st), pl.Series("ok", ok)).filter(pl.col("ok") & pl.col("sig_q").is_finite())
    j = j.with_columns((pl.col("r_q") / pl.col("sig_q")).alias("z"))
    return j.with_columns((pl.col("z") <= -1.0).alias("down"), (pl.col("z") >= 1.0).alias("up"),
                          pl.col("ds").map_elements(C.era_of, return_dtype=pl.Utf8).alias("era")).sort("ds")


def part_a() -> dict:
    res: dict = {"part": "a", "checks": {}}
    b = pl.read_parquet(C.COTX / "BTC-USD.parquet")
    ds = b["date"].dt.strftime("%Y-%m-%d").to_list()
    from datetime import date

    gaps = [(ds[i - 1], ds[i]) for i in range(1, len(ds)) if (date.fromisoformat(ds[i]) - date.fromisoformat(ds[i - 1])).days != 1]
    res["btc_usd"] = {"rows": b.height, "first": ds[0], "last": ds[-1], "gaps": gaps[:20], "n_gaps": len(gaps)}
    res["btc_stress_calendar"] = {str(k): D.stress_days_by_era(k) for k in (C.K_STRESS, C.K_ARM)}
    res["pairs"] = {}
    for nm, fn in (("QQQ_1.5", lambda: D.pairs("QQQ", 1.5)), ("QQQ_2.0", lambda: D.pairs("QQQ", 2.0)), ("IVV_1.5", lambda: D.pairs("IVV", 1.5)),
                   ("IWM_1.5", lambda: D.pairs("IWM", 1.5)), ("QQQ_ETH_1.5", lambda: D.pairs("QQQ", 1.5, crypto="ETH")),
                   ("QQQ_union_1.5", lambda: union_pairs("QQQ", 1.5))):
        res["pairs"][nm] = _era_counts(fn())
    px = D.btc_1600et()
    res["btc_1600et"] = {"days": len(px), "first": min(px), "last": max(px)}
    res["pairs"]["QQQ_exact_1.5"] = _era_counts(D.pairs_exact("QQQ", 1.5, px))
    for perp in ("QQQUSDT", "NVDAUSDT"):
        res["pairs"][f"{perp}_HO_1.5"] = _era_counts(D.perp_1600_pairs(perp, 1.5))
    # weekend share of BTC stress days (calendar) per era at 1.5
    bd = D.btc_daily(1.5).with_columns(pl.col("ds").map_elements(C.era_of, return_dtype=pl.Utf8).alias("era"))
    wd = np.array([date.fromisoformat(x).isoweekday() for x in bd["ds"].to_list()])
    bd = bd.with_columns(pl.Series("wkend", wd >= 6))
    res["weekend_share_of_stress"] = {e: float(bd.filter((pl.col("era") == e) & pl.col("stress"))["wkend"].mean() or 0) for e in SEGS_STRESS}
    # hourly panel (no beta: counts, zero-volume shares and BTC's own variance ratio)
    perps = [C.PERP_PRIMARY, *C.PERP_ARMS]
    lb = D.lake_1h([C.BTC, *perps], datetime(2026, 5, 1, tzinfo=UTC))
    res["hourly"] = {}
    for perp in perps:
        for s, (lo, hi) in {**C.WK_SEG, **{f"part_{k}": v for k, v in C.WK_PARTS.items()}}.items():
            P = D.wk_panel(perp, lb, lo, hi)
            a, o = P["win"] == "weekend", P["win"] == "off"
            res["hourly"][f"{perp}|{s}"] = {"hours": len(P["ts"]), "weekend_h": int(a.sum()), "off_h": int(o.sum()),
                                            "weeks_any": len(np.unique(P["week"][a | o])), "weeks_weekend": len(np.unique(P["week"][a])),
                                            "zero_vol_weekend": float(P["zero_vol"][a].mean()) if a.any() else None,
                                            "zero_vol_off": float(P["zero_vol"][o].mean()) if o.any() else None,
                                            "btc_var_ratio_wk_off": float(np.var(P["x"][a]) / np.var(P["x"][o])) if a.sum() > 2 and o.sum() > 2 else None,
                                            "perp_var_ratio_wk_off": float(np.var(P["y"][a]) / np.var(P["y"][o])) if a.sum() > 2 and o.sum() > 2 else None}
    q = res["pairs"]["QQQ_1.5"]
    res["checks"]["a.stress_days_per_is_era_ge_25"] = bool(all(q[e]["stress_days"] >= 25 for e in ("E1", "E2", "E3")))
    res["checks"]["a.wk_weeks_ok"] = bool(res["hourly"][f"{C.PERP_PRIMARY}|IS"]["weeks_weekend"] >= 6 and res["hourly"][f"{C.PERP_PRIMARY}|HO"]["weeks_weekend"] >= 20)
    C.save("premise_a.json", res)
    return res


# ============================================================================ b
def part_b() -> dict:
    res: dict = {"part": "b", "checks": {}}
    # (i) the ideation pilot's -2 sd counts
    got = D.stress_days_by_era(C.K_ARM)
    pilot = {"E1": 29, "E2": 27, "E3": 25, "HO": 8}
    res["pilot_2sd"] = {"pilot": pilot, "got": {e: got[e]["stress_calendar"] for e in pilot}}
    res["checks"]["b.pilot_2sd_exact"] = bool(all(got[e]["stress_calendar"] == v for e, v in pilot.items()))
    # (ii) STRESSCORR's D-STRESS-HRS on the lake (H-AUD-CORR's clock), at STRESSCORR's as-of
    from ai_trader.research.stresscorr import common as SC
    from ai_trader.research.stresscorr import data as SD

    lts, lr = SD.lake_btc_returns()
    lf = SD.stress_from_returns(lr)
    got2 = []
    for seg in ("IS", "HO"):
        for lo, hi in SC.TRT_HALVES[seg]:
            m = (lts >= lo) & (lts < hi)
            got2.append(int(lf[m].sum()))
    ref = SC.load("premise_c.json")["bybit"]["haudcorr_lake_btc"]
    want = [x["stress"] for seg in ("IS", "HO") for x in ref[seg]]
    res["stresscorr_hours"] = {"want": want, "got": got2}
    res["checks"]["b.stresscorr_hours_exact"] = bool(got2 == want == [456, 934, 174, 337])
    # (iii) COSTOPX's D-COSTOP-CAP replay
    from ai_trader.research.costopx import data as XD
    from ai_trader.research.costopx import run as XR

    er = XD.er_fund().sort("entry_ms")
    ts, st = XD.btc_stress_hours()
    beta = XR.class_at_entry(er)
    s1 = XR.stress_at_entry(er, ts, st, 1)
    rep = {}
    for spec in ("A", "B"):
        m = (er["spec"] == spec).to_numpy()
        x = er.filter(pl.Series(m))
        kl = XR.replay(x, beta[m], s1[m], None, True)
        ks = XR.replay(x, beta[m], s1[m], 1.0, True)
        rep[spec] = {"live_kept": int(kl.sum()), "stress_w1_kept": int(ks.sum()), "blocked_vs_live": int((kl & ~ks).sum())}
    res["costopx_cap"] = {"got": rep, "want": {"A": {"live_kept": 1440, "stress_w1_kept": 1309, "blocked_vs_live": 177},
                                               "B": {"live_kept": 1792, "stress_w1_kept": 1667, "blocked_vs_live": 168}}}
    res["checks"]["b.costopx_cap_exact"] = bool(rep == res["costopx_cap"]["want"])
    C.save("premise_b.json", res)
    return res


# ============================================================================ c
def _trailing_sd(r: np.ndarray, w: int) -> np.ndarray:
    """sd (ddof 1) of r[t-w .. t-1] (all finite) for each t."""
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
    """Zero correlation, common vol factor: r_B = 0.035 e^h t4 / sqrt 2, r_Q = 0.012 e^h t4' / sqrt 2 (independent t's)."""
    burn = 200
    e = rng.standard_normal(n + burn) * sd_h * np.sqrt(1 - phi * phi)
    h = np.zeros(n + burn)
    for t in range(1, n + burn):
        h[t] = phi * h[t - 1] + e[t]
    v = np.exp(h)
    rb = 0.035 * v * rng.standard_t(4, n + burn) / np.sqrt(2)
    rq = 0.012 * v * rng.standard_t(4, n + burn) / np.sqrt(2)
    sb, sq = _trailing_sd(rb, C.W_BTC), _trailing_sd(rq, C.W_Q)
    k = slice(burn, None)
    rb, rq, sb, sq = rb[k], rq[k], sb[k], sq[k]
    stress = rb < -C.K_STRESS * sb
    z = rq / sq
    return {"stress": stress, "down": z <= -1, "up": z >= 1, "absz": np.abs(z)}


def part_c(n_synth: int = 300, n_pow: int = 400) -> dict:
    res: dict = {"part": "c", "checks": {}}
    rng = np.random.default_rng(C.SEED + 1)
    # (1) synthetic common-vol, zero-correlation world (era length 750 paired days)
    Ds, coex, coex_all, boot_pass, cal_pass, contra = [], [], [], 0, 0, 0
    for i in range(n_synth):
        w = synth_world(rng, 750)
        f = w["stress"]
        idx = np.nonzero(f)[0]
        ep = np.r_[0, np.cumsum(np.diff(idx) > C.EPISODE_GAP)] if len(idx) else np.zeros(0, np.int64)
        dn, up = w["down"][f], w["up"][f]
        d = S.d_stat(dn, up)
        bt = S.boot_d(dn, up, ep, 1000, C.SEED + 100 + i)
        nul = S.shift_null(f, w["down"], w["up"])[::3]
        lb, ub = np.nanquantile(bt, 0.05), np.nanquantile(bt, 0.95)
        Ds.append(d)
        coex.append(float((w["absz"][f] > 1).mean()))
        coex_all.append(float((w["absz"][~f] > 1).mean()))
        boot_pass += int(d > 0 and lb > 0)
        ok, ct = S.stress_rule(d, lb, ub, float(np.quantile(nul, 0.95)))
        cal_pass += int(ok)
        contra += int(ct)
    res["synthetic"] = {"sims": n_synth, "mean_D": float(np.mean(Ds)), "sd_D": float(np.std(Ds)), "tail_rate_stress_days": float(np.mean(coex)),
                        "tail_rate_other_days": float(np.mean(coex_all)), "false_pass_boot_only": boot_pass / n_synth, "false_pass_calibrated": cal_pass / n_synth,
                        "false_contra_ub90": contra / n_synth}
    res["checks"]["c.synth_D_centred"] = bool(abs(np.mean(Ds)) < 0.01)
    res["checks"]["c.synth_coexceedance_trap_shown"] = bool(np.mean(coex) > np.mean(coex_all) + 0.03)
    res["checks"]["c.synth_false_pass_calibrated_le_0.06"] = bool(cal_pass / n_synth <= 0.06)
    # (2) real design: the shift null per era (registered thresholds) and the bootstrap-only rule on its pseudo sets
    p = D.pairs("QQQ", C.K_STRESS)
    res["real"] = {}
    thr = {}
    for e in SEGS_STRESS:
        x = p.filter(pl.col("era") == e)
        f = x["stress"].to_numpy()
        dn, up = x["down"].to_numpy(), x["up"].to_numpy()
        nul = S.shift_null(f, dn, up)
        sets = S.shift_sets(f)
        days = x["ds"].to_list()
        bp = cp = ct = 0
        q95 = float(np.quantile(nul, 0.95))
        sub = sets[::5]
        for j, g in enumerate(sub):
            sd = [days[i] for i in np.nonzero(g)[0]]
            ep = C.episodes(sd)
            d = S.d_stat(dn[g], up[g])
            bt = S.boot_d(dn[g], up[g], ep, 1000, C.SEED + 2000 + j)
            lb, ub = np.nanquantile(bt, 0.05), np.nanquantile(bt, 0.95)
            bp += int(d > 0 and lb > 0)
            ok, c = S.stress_rule(d, lb, ub, q95)
            cp += int(ok)
            ct += int(c)
        thr[e] = q95
        res["real"][e] = {"null_n": len(nul), "null_q05": float(np.quantile(nul, 0.05)), "null_q50": float(np.quantile(nul, 0.5)), "null_q95": q95,
                          "null_mean": float(nul.mean()), "pseudo_sets_checked": len(sub), "false_pass_boot_only": bp / max(len(sub), 1),
                          "false_pass_calibrated": cp / max(len(sub), 1), "false_contra_ub90": ct / max(len(sub), 1)}
    res["thresholds_q95"] = thr
    res["checks"]["c.real_false_pass_calibrated_le_0.06"] = bool(all(res["real"][e]["false_pass_calibrated"] <= 0.06 for e in ("E1", "E2", "E3", "HO")))
    # (3) power of the calibrated rule (parametric tail outcomes on the real stress-day counts and episodes)
    pw: dict = {}
    for e in SEGS_STRESS:
        x = p.filter((pl.col("era") == e) & pl.col("stress"))
        ep = C.episodes(x["ds"].to_list())
        n = x.height
        pw[e] = {"n": n, "episodes": int(ep.max() + 1)}
        for T in (0.32, 0.40, 0.50):
            for Dd in (0.0, 0.10, 0.15, 0.20, 0.30):
                ok = ct = 0
                for s in range(n_pow):
                    u = rng.random(n)
                    dn = u < (T + Dd) / 2
                    up = (u >= (T + Dd) / 2) & (u < T)
                    d = S.d_stat(dn, up)
                    bt = S.boot_d(dn, up, ep, 1000, C.SEED + 5000 + s)
                    lb, ub = np.nanquantile(bt, 0.05), np.nanquantile(bt, 0.95)
                    o, c = S.stress_rule(d, lb, ub, thr[e])
                    ok += int(o)
                    ct += int(c)
                pw[e][f"T{T}_D{Dd}"] = {"pass": ok / n_pow, "contra": ct / n_pow}
    for T in (0.32, 0.40, 0.50):
        for Dd in (0.10, 0.15, 0.20, 0.30):
            pw.setdefault("joint_IS", {})[f"T{T}_D{Dd}"] = float(np.prod([pw[e][f"T{T}_D{Dd}"]["pass"] for e in ("E1", "E2", "E3")]))
    res["power"] = pw
    res["later_read_needed"] = bool(pw["HO"]["T0.4_D0.2"]["pass"] < 0.5)
    C.save("premise_c.json", res)
    return res


# ============================================================================ d
def part_d(n_sim: int = 400) -> dict:
    res: dict = {"part": "d", "checks": {}}
    rng = np.random.default_rng(C.SEED + 3)
    lb = D.lake_1h([C.BTC, C.PERP_PRIMARY], datetime(2026, 5, 1, tzinfo=UTC))
    beta0 = 0.15
    for s, (lo, hi) in {**C.WK_SEG, **{f"part_{k}": v for k, v in C.WK_PARTS.items()}}.items():
        P = D.wk_panel(C.PERP_PRIMARY, lb, lo, hi)
        x, win, wk = P["x"], P["win"], P["week"]
        a, o = win == "weekend", win == "off"
        sd_w = {}
        for nm, m in (("weekend", a), ("off", o)):
            vy, vx = np.var(P["y"][m]), np.var(x[m])
            sd_w[nm] = float(np.sqrt(max(vy - beta0 ** 2 * vx, 0.05 * vy)))
        out = {"sd_resid_used": sd_w}
        for dl in (0.0, 0.10, 0.20, 0.30):
            ok = ct = 0
            dels, dc = [], []
            for i in range(n_sim):
                e = rng.standard_t(4, len(x)) / np.sqrt(2)
                y = np.where(a, (beta0 + dl) * x + sd_w["weekend"] * e, beta0 * x + sd_w["off"] * e)
                c = S.wk_cell(x, y, win, wk, C.SEED + 7000 + i, B=1000)
                ok += int(c["pass"])
                ct += int(c["contra"])
                dels.append(c["delta"])
                dc.append(c["corr_weekend"] - c["corr_off"])
            out[f"delta_{dl}"] = {"pass": ok / n_sim, "contra": ct / n_sim, "mean_delta": float(np.mean(dels)), "mean_corr_diff": float(np.mean(dc))}
        res[s] = out
    res["checks"]["d.null_false_pass_le_0.06"] = bool(all(res[s]["delta_0.0"]["pass"] <= 0.06 for s in ("IS", "HO")))
    res["checks"]["d.null_delta_centred"] = bool(all(abs(res[s]["delta_0.0"]["mean_delta"]) < 0.02 for s in ("IS", "HO")))
    res["later_read_needed"] = bool(res["HO"]["delta_0.2"]["pass"] < 0.5)
    C.save("premise_d.json", res)
    return res


# ============================================================================ assemble
INPUTS = ("data/research/cotx/raw/BTC-USD.parquet", "data/research/cotx/raw/QQQ.parquet", "data/research/cotx/raw/IVV.parquet",
          "data/research/cotx/raw/IWM.parquet", "data/research/bookxr/eth_spot_daily.parquet", "data/research/v1ccost/er_fund.parquet")


def frozen_pins() -> dict:
    from . import cap as CP
    from . import common as CC
    from . import later as LT
    from . import run as RN

    fns = [RN._cells, RN.stress_verdicts, RN.stress, RN._wk, RN.wkbtc, RN.wk_verdicts, RN.verdicts, LT.read_stress_l, LT.read_wk_l,
           CP.tf_universe, CP.bars_1h, CP.walk_tf, CP.session_of, CP.desk, CP.live_class_tf, CP.replay_w, CP.replay,D.btc_daily, D.crypto_frame, D.eth_daily, D.etf_daily, D.pairs, D.lake_1h, D.hourly_returns, D.wk_panel, D.btc_1600et, D.pairs_exact,
           D.perp_1600_pairs, S.d_stat, S.episode_sums, S.boot_d, S.shift_null, S.stress_rule, S.stress_cell, S.ols_beta, S.cluster_moments,
           S.beta_from_moments, S.wk_cell, CC.window_of, CC.week_key, CC.episodes, CC.era_of, union_pairs]
    return {f"{f.__module__}.{f.__qualname__}": C.src_sha(f) for f in fns}


def assemble() -> dict:
    parts = {k: C.load(f"premise_{k}.json") for k in "abcd"}
    checks = {k: v for p in parts.values() for k, v in p["checks"].items()}
    pr = {"all_pass": bool(all(checks.values())), "checks": checks, "built": datetime.now(UTC).isoformat(),
          "sha256": {rel: C.sha_file(C.ROOT / rel) for rel in INPUTS}, "pins": frozen_pins(),
          "thresholds_q95": parts["c"]["thresholds_q95"], "later_reads": {"MEC-CRYEQ-STRESS-L": parts["c"]["later_read_needed"],
                                                                         "MEC-TFPERP-WKBTC-L": parts["d"]["later_read_needed"]},
          "as_of": C.AS_OF.isoformat()}
    C.save("premise.json", pr)
    C.log("premise all_pass", pr["all_pass"], {k: v for k, v in checks.items() if not v})
    return pr


def main(argv: list[str]) -> None:
    steps = argv or ["all"]
    if steps == ["all"]:
        steps = ["a", "b", "c", "d", "assemble"]
    for s in steps:
        C.log("premise part", s)
        {"a": part_a, "b": part_b, "c": part_c, "d": part_d, "assemble": assemble}[s]()


if __name__ == "__main__":
    main(sys.argv[1:])
