"""D-CAPTRUE-P: the CAPTRUE premise (charter v4 PS-1 / PS-1(d) / RB-1 / IP-1). No MAE quantile of a Bybit-only coin, no shadow
cap path on real data and no Bybit universe-L full-segment truth is computed here.

    G=".venv/Scripts/python.exe scripts/ops/governor.py run --mb 1200 --slots light --threads 1 --name captrue --"
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.captrue.premise a | b | c | assemble

a2 Shadow designs for every common.SH_SEGS segment (IS eras flat; HO = the last IS replay continued, marked from CUT): the
   as-coded path at the marks, each 6-sigma shadow walk's exit time / win flag / entry time and the target winners' entry times
   (no MAE).
a  RB-1. Binance: stopbn.data.bn_stream and stopbn.run.cell(.., 'exit', 0.05, with_truth=True) per era (frozen at e92fcc1) must
   reproduce STOPBN's era-end caps and 6-sigma truth q90s (data/research/stopbn/res.json) to 1e-12. Bybit universe L (lake as
   of 2026-12-29): killmon.stopcap.load_stream_per_symbol + replay_variant must reproduce GATEAUD's 4.9411991389389005 /
   5.209386428219681. Kept for part c (design only): the as-coded weekly cap paths (Binance E1 .. HO; Bybit IS / HO, already
   implied by the reported caps) and, per segment, the shadow design of the as-coded entries: each 6-sigma walk's exit time
   and win flag (MAE dropped unread for the Bybit segments; the Binance truths are STOPBN's reported numbers).
b  Bybit-only design (captrue.data.coins_panel, with_mae=False): new coins and the overlap control; per segment (IS 2024-07-01
   .. 2026-07-01, HO 2026-07-01 .. 2026-12-29, by entry): warm units, signal closes, trades under stop_k(4.0), 6-sigma and
   5-sigma winners and their entry days, young-coin (< 365 days listed) winners, 6-sigma walk resolution lags; the stand-in
   4h closes vs casclong/by4h `c`.
c  PS-1(d) and IP-1 with the real designs:
   truth   lognormal MAE laws with a known q90 on the real entry-day structure (log-sd 0.6 / 0.9; day random effect sd 0 / 0.3):
           recovery, interval coverage, P(pass) / P(contra) at true q90 3.6 .. 5.0.
   shadow  simulated 6-sigma winners (lognormal, known q90; log-sd 0.6 / 0.9) on the real resolution design of every segment,
           worlds drawn jointly over the IS segments and over the HO segments; per world the shadow path at the real marks, the
           target from the simulated winners and the contest against the real as-coded path: P(pool pass), P(every segment
           passes) (the ideation's rule), per-segment pass, at the STOPBN / GATEAUD truths (power) and at a true q90 of 4.0 (false
           support); the shadow cap's fixed point and convergence on a long stationary stream; the as-coded floor drift
           reproduced (stopbn.premise's law B large-sample cap under the 0.05 floor).
assemble  checks, sha256 pins of inputs and functions -> premise.json.
"""

from __future__ import annotations

import gc
import sys

import numpy as np
import polars as pl

from . import common as C
from . import core as K

N_SIM = 200
N_SIM_SH = 100
N_BOOT_SIM = 200


# ============================================================================ a: RB-1 and the as-coded designs
def _design(st: dict, rp: dict, lo: int) -> dict:
    """Shadow design of the as-coded entries (exit time, win flag, entry time; no MAE) and the target winners' entry times."""
    from ai_trader.research.gateaud import cap as GC

    tr = rp["trades"].filter(pl.col("entry_ms") >= lo) if rp["trades"].height else rp["trades"]
    t6 = GC.truth_walk(st, tr).drop("mae6_sigma") if tr.height else pl.DataFrame()
    fin = rp["final"]["monday_ms"]
    if not t6.height:
        return {"exit6_ms": [], "win": [], "entry_ms": [], "target_entry_ms": [], "lag_days_q": None}
    tgt = t6.filter((pl.col("entry_ms") < fin) & (pl.col("net_r6") > 0))
    lag = ((t6["exit6_ms"] - t6["entry_ms"]) / C.DAY).to_numpy()
    return {"exit6_ms": t6["exit6_ms"].to_list(), "win": (t6["net_r6"] > 0).cast(pl.Int8).to_list(), "entry_ms": t6["entry_ms"].to_list(),
            "target_entry_ms": tgt["entry_ms"].to_list(), "n_target": tgt.height,
            "lag_days_q": {q: float(np.quantile(lag, q)) for q in (0.1, 0.5, 0.9, 0.99)}, "lag_days_max": float(lag.max())}


def part_a() -> dict:
    import json

    from ai_trader.research.gateaud import common as G
    from ai_trader.research.killmon import stopcap as KS
    from ai_trader.research.stopbn import data as SD
    from ai_trader.research.stopbn import run as SR

    ref = json.loads(C.STOPBN_RES.read_text(encoding="utf-8"))["primary"]
    st = SD.bn_stream()
    C.log(f"[a] bn stream {len(st['symbols'])} symbols")
    bn, designs, paths = {}, {}, {}
    for e, (lo, _hi) in C.BN_ERAS.items():
        c, rp = SR.cell(st, e, "exit", 0.05, with_truth=True)
        bn[e] = {"cap": c["cap"], "truth": c["truth_q90_6sigma"], "truth_n": c["truth_n"], "n": c["n"], "last_monday": c["last_monday"],
                 "cap_exact": bool(abs(c["cap"] - ref[e]["cap"]) < 1e-12), "truth_exact": bool(abs(c["truth_q90_6sigma"] - ref[e]["truth_q90_6sigma"]) < 1e-12),
                 "ref_cap": ref[e]["cap"], "ref_truth": ref[e]["truth_q90_6sigma"]}
        designs[f"bn:{e}"] = _design(st, rp, lo)
        paths[f"bn:{e}"] = [{"monday_ms": p["monday_ms"], "cap": p["cap"], "n": p["n_winners"]} for p in rp["path"]]
        C.log(f"[a] bn {e}: cap {c['cap']:.6f} (ref {ref[e]['cap']:.6f}) truth {c['truth_q90_6sigma']:.6f} (ref {ref[e]['truth_q90_6sigma']:.6f})")
    del st
    gc.collect()
    from ai_trader.research.stopbn import core as SK

    sy = KS.load_stream_per_symbol()
    C.log(f"[a] bybit universe-L stream {len(sy['symbols'])} symbols")
    is_ = KS.replay_variant(sy, G.CAP_IS[0], G.CAP_IS[1], "exit", 0.05)
    hit = next((p for p in is_["path"] if p["n_winners"] >= G.CAP_N), is_["path"][-1])
    ho = KS.replay_variant(sy, G.CAP_HO[0], G.CAP_HO[1], "exit", 0.05)
    byl = {"IS_cap": hit["cap"], "IS_monday": C.iso(hit["monday_ms"]), "IS_winners": hit["n_winners"], "HO_cap": ho["path"][-1]["cap"],
           "IS_exact": bool(abs(hit["cap"] - KS.GATEAUD_IS_CAP) < 1e-9), "HO_exact": bool(abs(ho["path"][-1]["cap"] - KS.GATEAUD_HO_CAP) < 1e-9), "symbols": sy["symbols"]}
    same = {}
    for seg, (lo, hi) in C.BYL_SEGS.items():
        rp = SK.era_replay(sy, lo, hi, "exit", 0.05)
        refp = is_["path"] if seg == "IS" else ho["path"]
        same[seg] = bool(len(refp) == len(rp["path"]) and all(abs(x["cap"] - y["cap"]) < 1e-12 for x, y in zip(refp, rp["path"], strict=True)))
        designs[f"byL:{seg}"] = _design(sy, rp, lo)
        paths[f"byL:{seg}"] = [{"monday_ms": p["monday_ms"], "cap": p["cap"], "n": p["n_winners"]} for p in rp["path"]]
    byl["era_replay_equals_replay_variant"] = same
    C.log("[a] bybit L", {k: v for k, v in byl.items() if k != "symbols"})
    out = {"bn": bn, "byL": byl, "designs": designs, "coded_paths": paths}
    C.save("premise_a.json", out)
    return out


def part_a2() -> dict:
    """Shadow designs and as-coded paths for every common.SH_SEGS segment (HO = the last IS replay continued, marked from CUT).
    Only exit times, win flags and entry times are kept (no MAE)."""
    from ai_trader.research.killmon import stopcap as KS
    from ai_trader.research.stopbn import core as SK
    from ai_trader.research.stopbn import data as SD

    designs, paths = {}, {}
    for stream in ("bn", "byL"):
        st = SD.bn_stream() if stream == "bn" else KS.load_stream_per_symbol()
        for key, (sname, lo, hi, m0) in C.SH_SEGS.items():
            if sname != stream:
                continue
            rp = SK.era_replay(st, lo, hi, "exit", C.FLOOR_CODED)
            designs[key] = _design(st, rp, lo) | {"target_entry_ms": _design(st, rp, m0)["target_entry_ms"]}
            designs[key]["n_target"] = len(designs[key]["target_entry_ms"])
            paths[key] = [{"monday_ms": p["monday_ms"], "cap": p["cap"], "n": p["n_winners"]} for p in rp["path"] if p["monday_ms"] >= m0]
            C.log(f"[a2] {key}: shadow entries {len(designs[key]['exit6_ms'])}, target winners {designs[key]['n_target']}, weeks {len(paths[key])}, "
                  f"lag q50 / q90 {designs[key]['lag_days_q'][0.5]:.1f} / {designs[key]['lag_days_q'][0.9]:.1f} d")
        del st
        gc.collect()
    out = {"designs": designs, "coded_paths": paths}
    C.save("premise_a2.json", out)
    return out


# ============================================================================ b: Bybit-only design counts
def _seg_counts(tr: pl.DataFrame, info: dict, lst: dict) -> dict:
    out = {}
    for seg, (lo, hi) in C.BY_SEGS.items():
        warm = [s for s, i in info.items() if i.get("warm") and i["first_warm_ms"] < hi and i["last_close_ms"] >= lo]
        sig = sum(i["signal_closes"][seg] for i in info.values() if i.get("warm"))
        t = tr.filter((pl.col("entry_ms") >= lo) & (pl.col("entry_ms") < hi)) if tr.height else tr
        w6 = t.filter(pl.col("net_r6").is_not_null() & (pl.col("net_r6") > 0)) if t.height else t
        w5 = t.filter(pl.col("net_r5").is_not_null() & (pl.col("net_r5") > 0)) if t.height else t
        unres = int(t["net_r6"].is_null().sum()) if t.height else 0
        days = (w6["entry_ms"] // C.DAY).to_numpy() if w6.height else np.zeros(0, np.int64)
        ud, cnt = np.unique(days, return_counts=True)
        young = 0
        if w6.height:
            lt = np.asarray([lst.get(s, (None, ""))[0] or -1 for s in w6["symbol"].to_list()], np.int64)
            young = int(((lt > 0) & (w6["entry_ms"].to_numpy() - lt < C.AGE_YOUNG_D * C.DAY)).sum())
        lag = ((t["exit6_ms"] - t["entry_ms"]) / C.DAY).drop_nulls().to_numpy() if t.height else np.zeros(0)
        out[seg] = {"warm_units": len(warm), "signal_closes": sig, "trades": int(t.height), "stopped_share_4": float((t["why"] == "stop").mean()) if t.height else None,
                    "winners6": int(w6.height), "winner6_days": int(len(ud)), "winners6_per_day": cnt.tolist(), "winners5": int(w5.height),
                    "winner_units": int(w6["symbol"].n_unique()) if w6.height else 0, "young_winners6": young, "unresolved6": unres,
                    "max_winners_per_day": int(cnt.max()) if len(cnt) else 0,
                    "lag6_days_q": {q: float(np.quantile(lag, q)) for q in (0.1, 0.5, 0.9, 0.99)} if len(lag) else None}
    return out


def part_b() -> dict:
    new, ov, uinfo = D_universe()
    from . import data as D

    tr, info = D.coins_panel(new, with_mae=False, check_close=True, tag="b new")
    first = {s: i.get("first_ms") for s, i in info.items()}
    lst = D.listing(new, first)
    cc = [i["close_check"] for i in info.values() if i.get("close_check")]
    counts = _seg_counts(tr, info, lst)
    for seg, c in counts.items():
        C.log(f"[b] new {seg}: warm {c['warm_units']}, trades {c['trades']}, 6-sigma winners {c['winners6']} on {c['winner6_days']} days "
              f"({c['winner_units']} units; young {c['young_winners6']}), 5-sigma {c['winners5']}, unresolved {c['unresolved6']}")
    del tr
    gc.collect()
    tro, info_o = D.coins_panel(ov, with_mae=False, tag="b overlap")
    lst_o = D.listing(ov, {s: i.get("first_ms") for s, i in info_o.items()})
    counts_o = _seg_counts(tro, info_o, lst_o)
    for seg, c in counts_o.items():
        C.log(f"[b] overlap {seg}: warm {c['warm_units']}, trades {c['trades']}, 6-sigma winners {c['winners6']} on {c['winner6_days']} days")
    out = {"universe": uinfo, "new": new, "overlap": ov, "counts": counts, "counts_overlap": counts_o,
           "close_check": {"coins": len(cc), "matched": sum(x.get("matched", 0) for x in cc), "equal": sum(x.get("equal", 0) for x in cc)},
           "errors": {s: i["error"] for s, i in {**info, **info_o}.items() if "error" in i},
           "not_warm": sorted(s for s, i in info.items() if not i.get("warm")), "burn_in_coins": sum(1 for i in info.values() if i.get("burn_in")),
           "listing_sources": {k: sum(1 for v in lst.values() if v[1] == k) for k in {v[1] for v in lst.values()}},
           "first_ms": first, "listing_ms": {s: v[0] for s, v in lst.items()}}
    C.save("premise_b.json", out)
    return out


def D_universe():
    from . import data as D

    return D.universe()


# ============================================================================ c: PS-1(d) and IP-1
def _lognorm(q90: float, sd: float):
    from scipy import stats

    mu = float(np.log(q90) - stats.norm.ppf(0.9) * sd)
    return mu


def _sim_truth(per_day: np.ndarray, q90: float, sd: float, day_sd: float, rng, n_sim: int = N_SIM, n_boot: int = N_BOOT_SIM) -> dict:
    """Winners on the real entry-day structure; log MAE = mu + day effect + e, scaled so the population q90 = q90."""
    from scipy import stats

    tot = float(np.hypot(sd, day_sd))
    mu = float(np.log(q90) - stats.norm.ppf(0.9) * tot)
    nd = len(per_day)
    idx = np.repeat(np.arange(nd), per_day)
    g = [np.flatnonzero(idx == k) for k in range(nd)]
    pts, lbs, ubs, cover = np.empty(n_sim), np.empty(n_sim), np.empty(n_sim), np.empty(n_sim, bool)
    for i in range(n_sim):
        x = np.exp(mu + rng.normal(0, day_sd, nd)[idx] + rng.normal(0, sd, len(idx)))
        pts[i] = np.quantile(x, 0.9)
        qs = np.empty(n_boot)
        for b in range(n_boot):
            pick = rng.integers(0, nd, nd)
            qs[b] = np.quantile(x[np.concatenate([g[k] for k in pick])], 0.9)
        lbs[i], ubs[i] = np.quantile(qs, 0.05), np.quantile(qs, 0.95)
        cover[i] = lbs[i] <= q90 <= ubs[i]
    ps = (C.BAND[0] <= lbs) & (ubs <= C.BAND[1])
    pc = (lbs > C.BAND[1]) | (ubs < C.BAND[0])
    return {"q90_true": q90, "sd": sd, "day_sd": day_sd, "median_q90": float(np.median(pts)), "median_width": float(np.median(ubs - lbs)),
            "coverage90": float(cover.mean()), "p_pass": float(ps.mean()), "p_contra": float(pc.mean())}


def _sim_seg(des: dict, path: list[dict], T: float, sd: float, rng, n_boot: int, n0: int = C.SH_N0) -> dict:
    """One simulated world for one segment: shadow winners' MAE drawn from a lognormal with population q90 T on the real design;
    the shadow path at the real marks; the target T* from the simulated target winners; the contest with draws."""
    mu = _lognorm(T, sd)
    ex = np.asarray(des["exit6_ms"], np.int64)
    win = np.asarray(des["win"], float)
    ent = np.asarray(des["entry_ms"], np.int64)
    tgt = set(int(t) for t in des["target_entry_ms"])
    is_t = np.asarray([int(e) in tgt for e in ent]) & (win > 0)
    mons = [p["monday_ms"] for p in path]
    coded = np.asarray([p["cap"] for p in path], float)
    mae = np.exp(rng.normal(mu, sd, len(ex)))
    sh = np.asarray(K.shadow_path_from(list(zip(ex, win, mae, strict=True)), mons, n0), float)
    tm = mae[is_t]
    Tst = float(np.quantile(tm, 0.9)) if len(tm) >= 10 else T
    r = K.contest(sh, coded, Tst, ent[is_t], tm, n_boot=n_boot, seed=int(rng.integers(1 << 31)), draws=True)
    r["shadow_end"] = float(sh[-1])
    return r


def _sim_joint(a2: dict, keys, T_map: dict, sd: float, rng, n_sim: int, n_boot: int = N_BOOT_SIM) -> dict:
    pp, pc, d1s, d2s = [], [], [], []
    segp, segc, ends = ({k: [] for k in keys} for _ in range(3))
    for _ in range(n_sim):
        cells = {k: _sim_seg(a2["designs"][k], a2["coded_paths"][k], T_map[k], sd, rng, n_boot) for k in keys}
        po = K.pooled(cells, keys)
        pp.append(po["pass"])
        pc.append(po["contra"] or any(cells[k]["contra"] for k in keys))
        d1s.append(po["D1"])
        d2s.append(po["D2"])
        for k in keys:
            segp[k].append(cells[k]["pass"])
            segc[k].append(cells[k]["contra"])
            ends[k].append(cells[k]["shadow_end"])
    return {"keys": list(keys), "T": {k: T_map[k] for k in keys}, "sd": sd, "n_sim": n_sim, "p_pool_pass": float(np.mean(pp)), "p_contra": float(np.mean(pc)),
            "median_D1": float(np.median(d1s)), "median_D2": float(np.median(d2s)), "seg_pass": {k: float(np.mean(v)) for k, v in segp.items()},
            "seg_contra": {k: float(np.mean(v)) for k, v in segc.items()}, "median_shadow_end": {k: float(np.median(v)) for k, v in ends.items()},
            "p_every_seg_pass": float(np.mean(np.logical_and.reduce([np.asarray(segp[k]) for k in keys])))}


def part_c() -> dict:
    from ai_trader.research.stopbn import core as SK
    from ai_trader.research.stopbn import premise as SP

    a, b, a2 = C.load("premise_a.json"), C.load("premise_b.json"), C.load("premise_a2.json")
    rng = np.random.default_rng(C.SEED + 3)
    res: dict = {"n_sim": N_SIM, "n_boot_sim": N_BOOT_SIM}
    # ---- truth (MEC-STOPTRUTH-BYNEW)
    res["truth"] = {}
    for seg in ("IS", "HO"):
        per = np.asarray(b["counts"][seg]["winners6_per_day"], int)
        if per.sum() < 10:
            res["truth"][seg] = {"skipped": "fewer than 10 winners"}
            continue
        cells = []
        for sd, dsd in ((0.6, 0.0), (0.9, 0.0), (0.6, 0.3), (0.9, 0.3)):
            for q in (3.6, 3.8, 4.0, 4.3, 4.6, 4.8, 5.0):
                cells.append(_sim_truth(per, q, sd, dsd, rng))
        res["truth"][seg] = cells
        C.log(f"[c] truth {seg}: " + "; ".join(f"q{c['q90_true']} sd{c['sd']}/{c['day_sd']} pass {c['p_pass']:.2f} cov {c['coverage90']:.2f} w {c['median_width']:.2f}"
                                             for c in cells if c["q90_true"] in (4.3, 4.8)))
    # ---- shadow (OSA-STOPCAP-SHADOW): joint worlds over the IS segments and over the HO segments
    T_seen = {f"bn:{e}": a["bn"][e]["ref_truth"] for e in C.BN_ERAS} | {"byL:IS": 4.30, "byL:HO": 4.28}
    res["T_seen"] = T_seen
    res["shadow"] = {}
    for grp, keys in (("IS", C.SH_IS), ("HO", C.SH_HO)):
        for sd in (0.6, 0.9):
            r1 = _sim_joint(a2, keys, T_seen, sd, rng, N_SIM_SH)
            r0 = _sim_joint(a2, keys, {k: 4.0 for k in keys}, sd, rng, 2 * N_SIM_SH)
            res["shadow"][f"{grp}_sd{sd}_Tseen"] = r1
            res["shadow"][f"{grp}_sd{sd}_T4"] = r0
            C.log(f"[c] shadow {grp} sd {sd}: T seen pool pass {r1['p_pool_pass']:.2f} (every-segment rule {r1['p_every_seg_pass']:.2f}; per segment "
                  + ", ".join(f"{k} {v:.2f}" for k, v in r1["seg_pass"].items()) + f"), median D1 {r1['median_D1']:.3f} D2 {r1['median_D2']:.3f}, contra {r1['p_contra']:.2f}; "
                  f"T 4.0 pool pass {r0['p_pool_pass']:.3f} contra {r0['p_contra']:.2f}")
    for sd in (0.6, 0.9):
        res[f"shadow_joint_IS_power_sd{sd}"] = res["shadow"][f"IS_sd{sd}_Tseen"]["p_pool_pass"]
        res[f"shadow_joint_HO_power_sd{sd}"] = res["shadow"][f"IS_sd{sd}_Tseen"]["p_pool_pass"] * res["shadow"][f"HO_sd{sd}_Tseen"]["p_pool_pass"]
        res[f"shadow_every_segment_IS_power_sd{sd}"] = res["shadow"][f"IS_sd{sd}_Tseen"]["p_every_seg_pass"]
    # convergence on a long stationary stream (150 winners a year, 5 years, T 4.4): the fixed point (n T + n0 4) / (n + n0)
    conv = []
    for _ in range(100):
        n = 750
        ex = np.sort(rng.integers(0, 5 * 52 * C.WEEK, n))
        mae = np.exp(rng.normal(_lognorm(4.4, 0.6), 0.6, n))
        conv.append(K.shadow_path_from(list(zip(ex, np.ones(n), mae, strict=True)), [5 * 52 * C.WEEK])[0])
    res["convergence"] = {"T": 4.4, "per_year": 150, "median_end": float(np.median(conv)), "q05": float(np.quantile(conv, 0.05)), "q95": float(np.quantile(conv, 0.95)),
                          "fixed_point": (150 * 4.4 + C.SH_N0 * 4.0) / (150 + C.SH_N0)}
    # the as-coded floor drift (STOPBN PS-1(d)): law B rescaled to q90 4.0, large sample, floor 0.05
    pool = SP.bybit_pool()
    poolB = pool * (4.0 / float(np.quantile(pool, 0.9)))
    res["floor_drift_lawB_q90_4"] = {str(fl): SK.cap_fast(np.log(np.maximum(poolB, fl))) for fl in (0.05, 0.25, 0.5)}
    C.log("[c] convergence", res["convergence"], "floor drift", res["floor_drift_lawB_q90_4"])
    C.save("premise_c.json", res)
    return res


# ============================================================================ assemble
def assemble() -> dict:
    import json

    from ai_trader.agent import trend_sleeves as TS
    from ai_trader.research.cryeq import cap as CQC
    from ai_trader.research.gateaud import cap as GC
    from ai_trader.research.killmon import stopcap as KS
    from ai_trader.research.sighar import data as SHD
    from ai_trader.research.stopbn import core as SK
    from ai_trader.research.stopbn import data as SD
    from ai_trader.research.stopbn import run as SR
    from ai_trader.research.stresscorr import data as STD
    from ai_trader.risk import stop_posterior as SP

    from . import data as D

    a, b, c, a2 = C.load("premise_a.json"), C.load("premise_b.json"), C.load("premise_c.json"), C.load("premise_a2.json")
    sp_c = json.loads((C.ROOT / "data/research/stopbn/premise_c.json").read_text(encoding="utf-8"))["large_sample_cap_lawB_floor"]
    truth_is = c["truth"]["IS"]
    lawA = [x for x in truth_is if x["day_sd"] == 0.0]
    checks = {
        "rb1_bn_caps_exact": all(a["bn"][e]["cap_exact"] for e in C.BN_ERAS),
        "rb1_bn_truths_exact": all(a["bn"][e]["truth_exact"] for e in C.BN_ERAS),
        "rb1_bybitL_gateaud_exact": a["byL"]["IS_exact"] and a["byL"]["HO_exact"],
        "era_replay_equals_replay_variant_bybitL": all(a["byL"]["era_replay_equals_replay_variant"].values()),
        "by_stand_in_4h_close_equals_by4h": b["close_check"]["matched"] > 0 and b["close_check"]["equal"] / b["close_check"]["matched"] >= 0.999,
        "by_new_no_frame_errors": not b["errors"],
        "by_new_IS_winners_ge_300": b["counts"]["IS"]["winners6"] >= 300,
        "truth_sim_coverage_ge_0.80_iid": all(x["coverage90"] >= 0.80 for x in lawA),
        "truth_sim_false_pass_le_0.10_at_band_edges_iid": all(x["p_pass"] <= 0.10 for x in lawA if x["q90_true"] in (3.6, 5.0)),
        "shadow_pool_false_support_le_0.10_at_T4": all(v["p_pool_pass"] <= 0.10 for k, v in c["shadow"].items() if k.endswith("_T4")),
        "shadow_convergence_to_fixed_point_0.10": abs(c["convergence"]["median_end"] - c["convergence"]["fixed_point"]) < 0.10,
        "floor_drift_reproduced_stopbn": all(abs(c["floor_drift_lawB_q90_4"][k] - sp_c[k]) < 1e-12 for k in sp_c),
    }
    pins_in = [f"data/research/casclong/by1h/{s}.parquet" for s in b["new"] + b["overlap"]]
    pins_in += [f"data/research/casclong/bn1h/{s}.parquet" for s in json.loads((C.ROOT / "data/research/stopbn/premise.json").read_text(encoding="utf-8"))["bn"]["symbols"]]
    pins_in += [p for p in (f"data/research/casclong/bn1h_refresh/{s}.parquet" for s in json.loads((C.ROOT / "data/research/stopbn/premise.json").read_text(encoding="utf-8"))["bn"]["symbols"])
                if (C.ROOT / p).exists()]
    pins_in += ["data/research/gateaud/cap_trades_IS.parquet", "data/research/stopbn/res.json"]
    sha = {p: C.sha_file(C.ROOT / p) for p in pins_in}
    fns = {"stop_posterior.prior": SP.prior, "stop_posterior.update": SP.update, "stop_posterior.bounds": SP.bounds, "trend_sleeves.walk": TS.walk,
           "trend_sleeves.stop_k": TS.stop_k, "trend_sleeves.net_r": TS.net_r, "trend_sleeves.signals_from_frame": TS.signals_from_frame,
           "gateaud.cap.Stepper": GC.Stepper, "gateaud.cap.truth_walk": GC.truth_walk, "killmon.stopcap.select": KS.select, "killmon.stopcap.cap_from": KS.cap_from,
           "killmon.stopcap.replay_variant": KS.replay_variant, "killmon.stopcap.load_stream_per_symbol": KS.load_stream_per_symbol, "cryeq.cap._Stand": CQC._Stand,
           "stopbn.data.bn_stream": SD.bn_stream, "stopbn.data.path_1h": SD.path_1h, "stopbn.core.era_replay": SK.era_replay, "stopbn.run.cell": SR.cell,
           "sighar.data.by_new_coins": SHD.by_new_coins, "sighar.data.listing_ms": SHD.listing_ms, "stresscorr.data.read_by1h": STD.read_by1h,
           "stresscorr.data.valid_bars": STD.valid_bars, "captrue.data.coin_walk": D.coin_walk, "captrue.data.coin_stream": D.coin_stream,
           "captrue.data.walk_stream": D.walk_stream, "captrue.data.frame_4h": D.frame_4h, "captrue.data.bars_1h": D.bars_1h,
           "captrue.core.truth_boot": K.truth_boot, "captrue.core.truth_verdict": K.truth_verdict, "captrue.core.shadow_cap": K.shadow_cap,
           "captrue.core.shadow_replay": K.shadow_replay, "captrue.core.truth_target": K.truth_target, "captrue.core.contest": K.contest,
           "captrue.core.contest_segments": K.contest_segments}
    fsha = {k: C.src_sha(f) for k, f in fns.items()}
    t_is = next(x for x in truth_is if x["q90_true"] == 4.3 and x["sd"] == 0.9 and x["day_sd"] == 0.3)
    t_ho = next((x for x in c["truth"].get("HO", []) if isinstance(x, dict) and x.get("q90_true") == 4.3 and x["sd"] == 0.9 and x["day_sd"] == 0.3), None)
    out = {"id": "D-CAPTRUE-P", "checks": checks, "all_pass": all(checks.values()), "sha256": sha, "function_sha256": fsha,
           "rb1": {"bn": a["bn"], "byL": {k: v for k, v in a["byL"].items() if k != "symbols"}},
           "by": {"universe": b["universe"], "n_new": len(b["new"]), "n_overlap": len(b["overlap"]), "counts": {s: {k: v for k, v in x.items() if k != "winners6_per_day"}
                                                                                                         for s, x in b["counts"].items()},
                  "counts_overlap": {s: {k: v for k, v in x.items() if k != "winners6_per_day"} for s, x in b["counts_overlap"].items()},
                  "close_check": b["close_check"], "errors": b["errors"], "not_warm": len(b["not_warm"]), "burn_in_coins": b["burn_in_coins"],
                  "listing_sources": b["listing_sources"]},
           "shadow_design": {s: {"n_shadow_entries": len(d["exit6_ms"]), "n_target": d.get("n_target"), "lag_days_q": d.get("lag_days_q"), "lag_days_max": d.get("lag_days_max"),
                                 "weeks": len(a2["coded_paths"][s]), "coded_end": a2["coded_paths"][s][-1]["cap"] if a2["coded_paths"][s] else None}
                             for s, d in a2["designs"].items()},
           "ps1d": {"truth": c["truth"], "shadow": c["shadow"], "convergence": c["convergence"], "floor_drift_lawB_q90_4": c["floor_drift_lawB_q90_4"], "T_seen": c["T_seen"]},
           "ip1": {"truth_IS_power_q4.3_sd0.9_day0.3": t_is["p_pass"], "truth_HO_power_q4.3_sd0.9_day0.3": t_ho["p_pass"] if t_ho else None,
                   "shadow_joint_IS_power": {k: c[k] for k in c if k.startswith("shadow_joint_IS")},
                   "shadow_every_segment_IS_power": {k: c[k] for k in c if k.startswith("shadow_every_segment_IS")},
                   "shadow_joint_HO_power": {k: c[k] for k in c if k.startswith("shadow_joint_HO")}}}
    out["ip1"]["truth_later_read_needed"] = bool(t_ho is None or t_ho["p_pass"] < 0.5)
    out["ip1"]["shadow_later_read_needed"] = bool(min(out["ip1"]["shadow_joint_HO_power"].values()) < 0.5)
    C.save("premise.json", out)
    C.log("[assemble] checks", checks, "all_pass", out["all_pass"])
    return out


if __name__ == "__main__":
    for step in sys.argv[1:] or ["a", "b", "c", "assemble"]:
        {"a": part_a, "a2": part_a2, "b": part_b, "c": part_c, "assemble": assemble}[step]()
