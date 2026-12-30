"""FUNDVEN premise step D-FUNDVEN-P (charter v4 PS-1 / PS-1(d) / RB-1 / IP-1), committed alone before the registration.

    G=".venv/Scripts/python.exe scripts/ops/governor.py run --mb 1000 --slots light --threads 1 --name fundven --"
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.fundven.premise

(a) RB-1: FUNDTOT's phi_T 0.58 (total fit on Bybit IS D(0.85)), its verdict segments' L and 90 % intervals (Binance EARLY / HO),
    its Bybit HO arm, the 8 h cell phi 0.66, the 7-day total phi 0.81 and the per-venue total fits (0.76 / 0.73 / 0.73 / 0.64)
    rebuilt exactly with FUNDTOT's frozen code and seeds; input hashes as FUNDTOT's premise.
(b) Counts only (no realised funding is read): rows, months and symbols per segment; the table's cell / side / venue fallback use
    (computed with the cost column standing in for the outcome); later-read coverage today (allperp / lake / Binance archive).
(c) PS-1(d): on the real rows (real last prints, means, intervals, dates, symbols), realised 24 h payer funding drawn as the AR(1)
    expectation at a known phi(t) times day / symbol / month / row log-normal noise; noise sds calibrated to FUNDTOT's published
    day- and symbol-cluster interval widths. Worlds: constant phi (Bybit 0.58, Binance 0.75), slow drift (Binance 0.77 -> 0.73
    over 2021-04 .. 2026-11, Bybit 0.56 -> 0.64 over 2025-03 .. 2026-12), and month-effect sensitivities. The table's L, its pass /
    contra rates per segment and jointly (the stated power), and the lag bias under drift.
(d) Power of the later reads (fundtot.common.power_band at the published SEs) and IP-1.
(e) The later reads' pins.
"""

from __future__ import annotations

import math
import sys

import numpy as np
import polars as pl

from . import common as C
from . import data as D

S_SIM = 120


# ============================================================================ (a) RB-1
def part_a() -> dict:
    from ai_trader.research.funddecay import data as FDD
    from ai_trader.research.fundtot import common as FC
    from ai_trader.research.fundtot import data as FD
    from ai_trader.research.fundtot import run as FR

    ref = FC.load("res_total.json")
    BY = FD.bybit().filter(pl.col("E085") > 0)
    IS, HOb = BY.filter(pl.col("seg") == "IS"), BY.filter(pl.col("seg") == "HO")
    f = FR.fit(IS)
    BN = FD.binance().filter(pl.col("E085") > 0)
    EA, HO, MID = (BN.filter(pl.col("seg") == s) for s in ("EARLY", "HO", "MID"))
    se = FR.seg_eval(EA, f["phi"], f["edge"], FC.SEED + 10)
    sh = FR.seg_eval(HO, f["phi"], f["edge"], FC.SEED + 20)
    sb = FR.seg_eval(HOb, f["phi"], f["edge"], FC.SEED + 32)
    f8 = FR.fit(IS.filter(pl.col("interval_h") == 8))
    f7 = FR.fit(IS, hours=168.0, real_col="real7")
    own = {nm: FR.fit(x)["phi"] for nm, x in (("binance_EARLY", EA), ("binance_HO", HO), ("binance_MID", MID), ("bybit_HO", HOb))}
    rs = ref["segments"]

    def eq(a, b):
        return a is not None and b is not None and abs(a - b) < 1e-12

    out = {"phi_T": [f["phi"], ref["phi_T"]], "edge": [f["edge"], ref["edge"]],
           "EARLY": {"L": [se["part"]["L"], rs["EARLY"]["part"]["L"]], "ci_day": [se["day"]["ci90"], rs["EARLY"]["day"]["ci90"]],
                     "ci_sym": [se["symbol"]["ci90"], rs["EARLY"]["symbol"]["ci90"]], "rows": [se["rows"], rs["EARLY"]["rows"]]},
           "HO": {"L": [sh["part"]["L"], rs["HO"]["part"]["L"]], "ci_day": [sh["day"]["ci90"], rs["HO"]["day"]["ci90"]],
                  "ci_sym": [sh["symbol"]["ci90"], rs["HO"]["symbol"]["ci90"]], "rows": [sh["rows"], rs["HO"]["rows"]]},
           "bybit_HO_arm": {"L": [sb["part"]["L"], ref["arms"]["bybit_HO_seen"]["part"]["L"]], "ci_day": [sb["day"]["ci90"], ref["arms"]["bybit_HO_seen"]["day"]["ci90"]]},
           "phi_8h_cell": [f8["phi"], ref["arms"]["interval"]["8h"]["phi_cell"]], "phi_7d": [f7["phi"], ref["arms"]["h7d"]["phi_7d_fit"]],
           "own_fits": {k: [v, ref["arms"]["own_total_fit"][k]["phi"]] for k, v in own.items()}}
    ok = (eq(f["phi"], ref["phi_T"]) and f["edge"] == ref["edge"] and eq(f8["phi"], 0.66) and eq(f7["phi"], 0.81)
          and all(eq(*out[s]["L"]) and out[s]["rows"][0] == out[s]["rows"][1] and all(eq(a, b) for a, b in zip(out[s]["ci_day"][0], out[s]["ci_day"][1], strict=True))
                  and all(eq(a, b) for a, b in zip(out[s]["ci_sym"][0], out[s]["ci_sym"][1], strict=True)) for s in ("EARLY", "HO"))
          and eq(*out["bybit_HO_arm"]["L"]) and all(eq(*v) for v in out["own_fits"].values()))
    out["ok"] = bool(ok)
    out["inputs"] = {"allperp_manifest": FDD.manifest(), "eligible_sha256": FC.file_sha(FD.FD / "eligible.parquet"),
                     "bn_origins_sha256": FC.file_sha(FD.BN_ORIGINS), "dbt_rows_sha256": FC.file_sha(FD.FD / "dbt_rows.parquet"),
                     "er_fund_sha256": FC.file_sha(FD.ER_FUND), "res_total_sha256": FC.file_sha(FC.OUT / "res_total.json")}
    fpr = FC.load("premise.json")
    out["inputs_equal_fundtot_premise"] = all(out["inputs"][k] == fpr["inputs"][k] for k in fpr["inputs"] if k in out["inputs"])
    C.log("[a] RB-1", ok, out["phi_T"], out["EARLY"]["L"], out["HO"]["L"], out["phi_8h_cell"], out["phi_7d"], out["own_fits"], out["inputs_equal_fundtot_premise"])
    return out


# ============================================================================ (b) counts
def frames(realised: bool = True) -> dict:
    return {v: D.venue_rows(v, realised) for v in ("bn", "by")}


def interval_counts(a: dict, ml) -> dict:
    m = (a["t"] >= ml[0][0]) & (a["t"] < ml[-1][1])
    u, n = np.unique(a["iv"][m], return_counts=True)
    return {str(k): int(v) for k, v in zip(u, n, strict=True)}


def part_b() -> dict:
    F = frames(realised=False)
    out = {}
    for sg, (v, ml) in C.SEG.items():
        a = D.arrays(F[v])
        tab = C.table_rows(a["t"], a["sym"], a["side"], a["iv"], a["cost"], a["cost"], ml)   # cost stands in for the outcome (counts only)
        out[sg] = {"venue": v, "months": len(ml), "from": C.iso(ml[0][0]), "to": C.iso(ml[-1][1]), "counts": tab["counts"],
                   "symbols": int(len(np.unique(tab["symbol"]))) if len(tab["symbol"]) else 0,
                   "rows_by_interval": interval_counts(a, ml)}
    # later-read coverage today
    from ai_trader.research.funddecay import data as FDD
    _, ai = FDD.allperp_map(C.ms(2027, 7, 1), C.ms(2027, 6, 30))
    out["coverage_today"] = {"allperp_reaching_2027_06_30": ai["reaching"], "allperp_crypto_files": ai["crypto_files"]}
    C.log("[b] counts", {k: (v["months"], v["counts"]["rows"], v["counts"]["level"]) for k, v in out.items() if k in C.SEG})
    return out


# ============================================================================ (c) PS-1(d)
TARGET_SE = {"EARLY": (0.04749, 0.05179), "HO_bn": (0.04288, 0.06104), "HO_by": (0.02666, 0.03198)}   # FUNDTOT res_total (published) day / symbol


def phi_path(venue: str, t: np.ndarray, world: str) -> np.ndarray:
    t = np.asarray(t, np.int64)
    if world == "constant":
        return np.full(len(t), 0.75 if venue == "bn" else 0.58)
    if venue == "bn":
        a, b, p0, p1 = C.ms(2021, 4, 1), C.ms(2026, 11, 30), 0.77, 0.73
    else:
        a, b, p0, p1 = C.ms(2025, 3, 1), C.ms(2026, 12, 21), 0.56, 0.64
    w = np.clip((t - a) / (b - a), 0, 1)
    return p0 + w * (p1 - p0)


def expected_payer(df: pl.DataFrame, phi: np.ndarray) -> np.ndarray:
    """s x decay_sum(last, mu, iv, 24 h, phi) row by row with a row-specific phi (grouped on rounded phi for speed)."""
    from ai_trader.research.fundtot import common as FC

    last, mu, iv = (df[c].to_numpy() for c in ("last", "mean_90", "interval_h"))
    q = np.round(phi, 3)
    out = np.empty(len(q))
    for v in np.unique(q):
        m = q == v
        out[m] = FC.cost(last[m], mu[m], iv[m], 24.0, float(v))
    return out


def effects(keys: np.ndarray, sd: float, rng: np.random.Generator) -> np.ndarray:
    u, inv = np.unique(keys, return_inverse=True)
    return rng.normal(0, sd, len(u))[inv] if sd > 0 else np.zeros(len(keys))


def sim_num(df: pl.DataFrame, venue: str, world: str, sd: dict, rng: np.random.Generator, base: dict) -> np.ndarray:
    t = df["t"].to_numpy()
    e = base[(venue, world)]
    mon = (pl.from_epoch(df["t"], time_unit="ms").dt.year() * 12 + pl.from_epoch(df["t"], time_unit="ms").dt.month()).to_numpy()
    z = (effects(t // C.DAY, sd["day"], rng) + effects(df["symbol"].to_numpy(), sd["sym"], rng) + effects(mon, sd["month"], rng)
         + rng.normal(0, sd["row"], len(t)))
    var = sd["day"] ** 2 + sd["sym"] ** 2 + sd["month"] ** 2 + sd["row"] ** 2
    return e * np.exp(z - var / 2)


def calibrate(F: dict, base: dict, rng: np.random.Generator, sims: int = 6) -> dict:
    """Noise sds (row 1.0 fixed; day, symbol on a grid) whose constant-phi FUNDTOT-design SEs (L at the true phi on EARLY, Binance
    HO and Bybit HO; day and symbol cluster bootstraps, B 300) best match the published SEs (mean squared log ratio)."""
    from ai_trader.research.fundtot import common as FC

    segs = {"EARLY": ("bn", (C.ms(2021, 4, 1), C.ms(2022, 12, 31) + 1)), "HO_bn": ("bn", (C.CUT, C.ms(2026, 11, 23) + 1)),
            "HO_by": ("by", (C.CUT, C.ms(2026, 12, 21) + 1))}
    tab = {}
    for sdd in (0.1, 0.2, 0.3, 0.45):
        for sds in (0.1, 0.2, 0.3, 0.45):
            sd = {"day": sdd, "sym": sds, "month": 0.0, "row": 1.0}
            acc = {k: ([], []) for k in segs}
            for s in range(sims):
                for k, (v, (lo, hi)) in segs.items():
                    df = F[v]
                    m = ((df["t"] >= lo) & (df["t"] < hi)).to_numpy()
                    num = sim_num(df, v, "constant", sd, rng, base)[m]
                    den = base[(v, "constant")][m]
                    x = df.filter(pl.Series(m))
                    a = FC.band_test(num, den, x["t"].to_numpy() // C.DAY, B=300, seed=C.SEED + s)
                    b = FC.band_test(num, den, x["symbol"].to_numpy(), B=300, seed=C.SEED + s + 1)
                    acc[k][0].append(a["boot_se"])
                    acc[k][1].append(b["boot_se"])
            se = {k: (float(np.mean(v[0])), float(np.mean(v[1]))) for k, v in acc.items()}
            loss = float(np.mean([math.log(se[k][i] / TARGET_SE[k][i]) ** 2 for k in segs for i in (0, 1)]))
            tab[f"{sdd}_{sds}"] = {"se": se, "loss": loss}
    best = min(tab, key=lambda q: tab[q]["loss"])
    d, s = (float(x) for x in best.split("_"))
    return {"grid": tab, "best": {"day": d, "sym": s, "row": 1.0}, "target": TARGET_SE}


def part_c() -> dict:
    F = frames(realised=False)
    rng = np.random.default_rng(C.SEED + 30)
    base = {(v, w): expected_payer(F[v], phi_path(v, F[v]["t"].to_numpy(), w)) for v in ("bn", "by") for w in ("constant", "drift")}
    cal = calibrate(F, base, rng)
    C.log("[c] noise calibrated:", cal["best"], {k: round(v["loss"], 3) for k, v in cal["grid"].items()})
    out = {"calibration": cal}
    for world, msd in (("constant", 0.10), ("drift", 0.10), ("constant_m0", 0.0), ("constant_m20", 0.20), ("drift_m20", 0.20)):
        w = world.split("_")[0]
        sd = cal["best"] | {"month": msd}
        acc = {sg: [] for sg in C.SEG}
        for s in range(S_SIM):
            nums = {v: sim_num(F[v], v, w, sd, rng, base) for v in ("bn", "by")}
            for k, (sg, (v, ml)) in enumerate(C.SEG.items()):
                a = D.arrays(F[v])
                tab = C.table_rows(a["t"], a["sym"], a["side"], a["iv"], nums[v], a["cost"], ml)
                r = C.seg_test(tab, C.SEED + 100 * s + k, B=300)
                p = r["part"]
                acc[sg].append((p["L"], p["pass"], p["contra"], r["month"].get("boot_se"), r["symbol"].get("boot_se")))
        cells = {sg: {"mean_L": float(np.nanmean([x[0] for x in v])), "sd_L": float(np.nanstd([x[0] for x in v])), "pass": float(np.mean([x[1] for x in v])),
                      "contra": float(np.mean([x[2] for x in v])), "se_month": float(np.nanmean([np.nan if x[3] is None else x[3] for x in v])),
                      "se_symbol": float(np.nanmean([np.nan if x[4] is None else x[4] for x in v]))} for sg, v in acc.items()}
        isj = float(np.mean([all(acc[sg][s][1] for sg in C.IS_SEGS) for s in range(S_SIM)]))
        hoj = float(np.mean([all(acc[sg][s][1] for sg in C.HO_SEGS) for s in range(S_SIM)]))
        allj = float(np.mean([all(acc[sg][s][1] for sg in C.SEG) for s in range(S_SIM)]))
        anyc = float(np.mean([any(acc[sg][s][2] for sg in C.SEG) for s in range(S_SIM)]))
        out[world] = {"month_sd": msd, "cells": cells, "is_joint": isj, "ho_joint": hoj, "overall": allj, "any_contra": anyc}
        C.log(f"[c] {world}: IS joint {isj:.3f}, HO joint {hoj:.3f}, overall {allj:.3f}, any contra {anyc:.3f}",
              {k: (round(v["mean_L"], 3), v["pass"], round(v["se_month"], 3)) for k, v in cells.items()})
    out["sims"] = S_SIM
    return out


# ============================================================================ (d) later-read power and IP-1
def part_d(c: dict) -> dict:
    from ai_trader.research.fundtot import common as FC

    se8 = (0.25987006334051255 - 0.11221760666391435) / (2 * 1.6449)      # FUNDTOT 8 h cell arm, Bybit HO (day clusters, 2,750 rows)
    se7 = (0.0598125255783366 + 0.05592366406468941) / (2 * 1.6449)       # FUNDTOT 7-day arm at 0.81, Bybit HO (8,699 rows)
    sebn = 0.06104                                                         # FUNDTOT Binance HO, symbol clusters (2,895 rows)
    scale = math.sqrt(146 / 171)                                            # 2026-07 .. 12-21 HO days -> 2027-01-04 .. 06-23 origin days
    out = {"OSA-FPHI-8H-L": {"se": se8 * scale, "power_at_0": FC.power_band(0.0, se8 * scale), "power_at_seen_bybit_HO_0.190": FC.power_band(0.18977695320904803, se8 * scale)},
           "OSA-FPHI-7D-L": {"se": se7 * scale, "power_at_0": FC.power_band(0.0, se7 * scale), "power_at_0.10": FC.power_band(0.10, se7 * scale)},
           "OSA-FPHI-BN-L": {"se": sebn * scale, "power_at_0_with_data": FC.power_band(0.0, sebn * scale), "power_at_0.10_with_data": FC.power_band(0.10, sebn * scale),
                             "power_without_refresh": 0.0},
           "OSA-FUNDTAB-ROLL-L": {"power_bybit_ho_like_constant": c["constant"]["cells"]["BYHO"]["pass"], "power_bybit_ho_like_drift": c["drift"]["cells"]["BYHO"]["pass"],
                                  "note": "six months (2027-01-04 .. 06-23) against the five-month Bybit HO segment's simulated pass rate"}}
    hop = c["constant"]["ho_joint"]
    out["ip1"] = {"OSA-FUNDTAB-ROLL_ho_power": hop, "later_read_registered": True,
                  "note": "OSA-FUNDTAB-ROLL-L is registered whatever the holdout power (the ideation lists it); IP-1 is met"}
    C.log("[d] power", out)
    return out


# ============================================================================ (e) pins
def pins() -> dict:
    from ai_trader.desk import xs
    from ai_trader.research.funddecay import common as FDC
    from ai_trader.research.funddecay import data as FDD
    from ai_trader.research.fundtot import common as FC
    from ai_trader.research.fundtot import data as FD
    from ai_trader.research.fundtot import run as FR
    from ai_trader.research.readaud import fread as F

    from . import later as L

    fns = {"fundven.common.table_rows": C.table_rows, "fundven.common.seg_test": C.seg_test, "fundven.data.arrays": D.arrays,
           "fundven.data.segment_table": D.segment_table, "fundven.data.bybit_later": D.bybit_later, "fundven.data.with_e168": D.with_e168,
           "fundven.data.bn_series": D.bn_series, "fundven.data.binance_later": D.binance_later, "fundven.later.read": L.read,
           "fundven.later.bybit_run_ok": L.bybit_run_ok, "fundtot.data.later_panel": FD.later_panel, "fundtot.data.with_e085": FD.with_e085,
           "fundtot.data.eligible24": FD.eligible24, "fundtot.data.filler_infos": FD.filler_infos, "fundtot.data.bn_tradfi": FD.bn_tradfi,
           "fundtot.run.seg_eval": FR.seg_eval, "fundtot.run._num_den": FR._num_den, "fundtot.common.cost": FC.cost, "fundtot.common.band_test": FC.band_test,
           "fundtot.common.ratio_boot": FC.ratio_boot, "fundtot.common.delta_se": FC.delta_se, "fundtot.common.total_part": FC.total_part,
           "fundtot.common.log_total": FC.log_total, "fundtot.common.cluster_sums": FC.cluster_sums, "funddecay.decay_sum": FDC.decay_sum,
           "funddecay.data.panel_from_series": FDD.panel_from_series, "funddecay.data.eligible": FDD.eligible, "funddecay.data.lake_series": FDD.lake_series,
           "funddecay.data.allperp_map": FDD.allperp_map, "funddecay.data.series": FDD.series, "readaud.origins": F.origins,
           "readaud.origin_features": F.origin_features, "readaud.eligible": F.eligible, "desk.decay_cost": xs.decay_cost}
    p = {k: C.src_sha(f) for k, f in fns.items()}
    p["constants"] = (f"L_ORIGINS={C.L_ORIGINS};L_TABLE_FROM={C.L_TABLE_FROM};L_READ={C.L_READ};L_MONTHS={C.L_MONTHS};WINDOW_D={C.WINDOW_D};"
                      f"MIN_CELL={C.MIN_CELL};PHI_8H={C.PHI_8H};PHI_7D={C.PHI_7D};PHI_BN={C.PHI_BN};LO={C.LO};HI={C.HI};MIN_ROWS_L={C.MIN_ROWS_L};"
                      f"MIN_ROWS_L8={C.MIN_ROWS_L8};MIN_DAYS_L={C.MIN_DAYS_L};BN_REACH={C.BN_REACH};SEED={C.SEED};B={C.N_BOOT};desk_phi={xs.FUNDING_PHI_8H};"
                      f"readaud_hi_lo={F.DECILE_HI},{F.DECILE_LO}")
    return p


def run() -> dict:
    a = part_a()
    C.save("premise_a.json", a)
    b = part_b()
    C.save("premise_b.json", b)
    c = part_c()
    C.save("premise_c.json", c)
    d = part_d(c)
    C.save("premise_d.json", d)
    pn = pins()
    C.save("premise_e.json", {"pins": pn})
    checks = {
        "a_rb1_fundtot_exact": a["ok"],
        "a_inputs_equal_fundtot_premise": a["inputs_equal_fundtot_premise"],
        "b_months_per_segment_as_registered": [b[s]["months"] for s in C.SEG] == [18, 42, 13, 5, 5],
        "b_every_segment_scored_all_months": all(b[s]["counts"]["scored_months"] == b[s]["months"] for s in C.SEG),
        "c_constant_world_mean_L_within_0.075": all(abs(v["mean_L"]) < 0.075 for v in c["constant"]["cells"].values()),   # a third of the band's half-width; the mix bias is stated
        "c_constant_world_any_contra_le_0.10": c["constant"]["any_contra"] <= 0.10,
        "c_calibration_loss_lt_0.10": min(v["loss"] for v in c["calibration"]["grid"].values()) < 0.10,
    }
    pr = {"id": "D-FUNDVEN-P", "checks": checks, "all_pass": all(checks.values()), "inputs": a["inputs"], "pins": pn, "power": d}
    C.save("premise.json", pr)
    C.log("[premise] all_pass", pr["all_pass"], {k: v for k, v in checks.items() if not v})
    return pr


if __name__ == "__main__":
    run()
    sys.exit(0)
