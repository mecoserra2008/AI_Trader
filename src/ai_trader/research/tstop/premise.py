"""D-TSTOP-P: the TSTOP premise (descriptive; run before registration, RB-1 / PS-1 / PS-1(d) / IP-1).

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.tstop.premise a b c assemble

a         RB-1 on Binance: STOPBN's frozen era replay (stopbn.core.era_replay, exit order, floor 0.05) gives its winner counts
          155 / 114 / 171 / 48; the constant-4.0 Stepper equals trend_sleeves.walk on every symbol; bar-time checks; counts per
          era (trades, winners, losers, open at the data end, censoring-rule additions); the real-noise design null per era.
b         RB-1 on Bybit-only coins: captrue.data.walk_stream's 6-sigma winners 2,660 / 528 (CAPTRUE); this module's closed
          trades equal CAPTRUE's coin by coin; bar-time checks; counts; the design null for IS / HO.
c         Recovery on a synthetic stream with planted hold times (through the same Stepper / enrich / cell_sample code) and the
          block bootstrap's coverage on synthetic iid-day lognormal sets with a known share.
assemble  checks, the interval rule chosen by the pre-stated calibration rule, power at P_ALT, IP-1, sha256 pins -> premise.json.

The premise never writes or prints a hold time, a share of holds above any threshold, a hold quantile, an MFE or an R. The
design null uses the winners' entry days and the RANKS of their holds (uniform scores, ties broken at random): it carries the
real cross-sectional and serial dependence of the holds without any location.

PS-1(d) calibration rule (fixed here before the null was run): candidate intervals = block bootstrap over 1 (the ideation's
entry-day bootstrap), 7 and 30 consecutive entry days; worlds = circular block resamples of the real calendar in blocks of
30 and 90 days at a true share 0.5; the registered interval is the smallest candidate whose false-pass rate (q05 > 0.5) and
false-contradiction rate (q95 < 0.5) are both <= 0.06 (0.05 + one Monte Carlo SE at 500 worlds) in every cell and both world
lengths. If no candidate qualifies the premise check fails and the programme stops (no registration on a miscalibrated rule).

AMENDMENT 1 (after the first null run, before registration and before any share was computed): no candidate qualified (the
entry-day bootstrap false-passes up to 0.26 and falsely contradicts up to 0.30; 30-day blocks still up to 0.10 / 0.21: the
holds' day-level rank ICC is 0.40-0.69 and the dependence runs across weeks). The bootstrap rule is replaced by the design
null itself: per cell, hi = the larger of the 30- and 90-day worlds' q95 of the share at a true 0.5, lo = the smaller q05;
pass iff share > hi, contradict iff share < lo. Verified out of design on 60-day worlds (false pass and false contradiction
<= 0.06 required); power = the smaller of the 30- / 90-day worlds' P(share > hi) at P_ALT (0.70 descriptive). The bootstrap
table is kept in premise.json as the finding.
"""

from __future__ import annotations

import sys

import numpy as np

from . import common as C
from . import core as K

CANDIDATES = (1, 7, 30)
WORLDS = (30, 90)
WORLD_CHECK = 60                                 # amendment 1: out-of-design verification world length
P_DESC = 0.70                                    # amendment 1: descriptive power point
FP_MAX = 0.06
N_WORLD = 500
N_BOOT_NULL = 500


def _null(entry_ms: np.ndarray, hold: np.ndarray, seed0: int) -> dict:
    out = {}
    for j, wd in enumerate(WORLDS + (WORLD_CHECK,)):
        for p in ((C.P0, C.P_ALT, P_DESC) if wd != WORLD_CHECK else (C.P0,)):
            out[f"w{wd}|p{p}"] = K.world_null(entry_ms, hold, p_true=p, world_days=wd, block_days=CANDIDATES, n_world=N_WORLD, n_boot=N_BOOT_NULL,
                                              seed=seed0 + 10 * j + int(p * 100))
    return out


def _counts(s: dict) -> dict:
    ent = s["entry_ms"]
    days = np.unique(ent // C.DAY)
    per_day = np.bincount(np.unique(ent // C.DAY, return_inverse=True)[1]) if len(ent) else np.asarray([0])
    return {"winners": int(len(ent)), "closed_winners": s["n_closed_winners"], "losers": s["n_losers"], "open_at_end": s["n_open"],
            "open_added_by_rule": s["n_open_added"], "open_excluded": s["n_open_excluded"], "entry_days": int(len(days)),
            "max_winners_one_day": int(per_day.max()), "units": int(len({t["symbol"] for t in s["winners"]}))}


def _icc_rank(s: dict, seed: int) -> float | None:
    rng = np.random.default_rng(seed)
    u = K.rank_scores(s["hold_h"], rng)
    return K.within_day_icc((u > 0.5).astype(float), s["entry_ms"])


# ============================================================================ a: Binance
def part_a() -> dict:
    from ai_trader.agent import trend_sleeves as TS

    from ai_trader.research.stopbn import core as SK

    from . import data as D

    closed, opened, info = D.bn_trades()
    st = info.pop("stream")
    C.log(f"[a] bn stream {len(st['symbols'])} symbols; closed {len(closed)} open {len(opened)}")
    # RB-1: STOPBN's era replay winner counts
    rb1 = {}
    for e in C.SEGS:
        lo, hi = C.BN_ERAS[e]
        rp = SK.era_replay(st, lo, hi, "exit", 0.05)
        rb1[e] = len(rp["final"]["winners"])
        del rp
    C.log("[a] STOPBN winners", rb1)
    # constant-4.0 Stepper == trend_sleeves.walk (from the first warm close)
    walk_eq = {}
    for s in st["symbols"]:
        d = st["data"][s]
        sv = np.nan_to_num(np.asarray(d["s"], float))
        ref = TS.walk(d["close_ms"], d["close"], sv, d["sigma"], d["path"], stop_k_=C.BN_K)["trades"]
        mine = [(t["entry_ms"], t["exit_ms"], t["why"]) for t in closed if t["symbol"] == s]
        theirs = [(int(r["entry_ms"]), int(r["exit_ms"]), r["why"]) for r in ref]
        walk_eq[s] = {"ok": theirs[: len(mine)] == mine and len(theirs) - len(mine) in (0, 1), "n_walk": len(theirs), "n_mine": len(mine)}
    chk = D.entry_exit_checks(closed, opened)
    cells, nulls, icc = {}, {}, {}
    for i, e in enumerate(C.SEGS):
        lo, hi = C.BN_ERAS[e]
        s = K.cell_sample(closed, opened, lo, hi)
        cells[e] = _counts(s)
        icc[e] = _icc_rank(s, C.SEED + 900 + i)
        nulls[e] = _null(s["entry_ms"], s["hold_h"], C.SEED + 1000 * (i + 1))
        C.log(f"[a] {e}: {cells[e]}; null done")
    out = {"symbols": st["symbols"], "absent": info["absent"], "rb1_stopbn_winners": rb1, "walk_equal": walk_eq, "bar_checks": chk, "cells": cells,
           "icc_rank_day": icc, "null": nulls}
    C.save("premise_a.json", out)
    return out


# ============================================================================ b: Bybit-only coins
def part_b() -> dict:
    from . import data as D

    syms = D.by_universe()
    closed, opened, info = D.by_trades(syms, rb1=True, tag="b")
    C.log(f"[b] coins {len(syms)}; closed {len(closed)} open {len(opened)}; rb1 6-sigma {info['rb1_6sigma']}; same {info['rb1_same_trades']} diff {info['rb1_diff_trades']}")
    chk = D.entry_exit_checks(closed, opened)
    cells, nulls, icc = {}, {}, {}
    for i, (seg, (lo, hi)) in enumerate(C.BY_SEGS.items()):
        s = K.cell_sample(closed, opened, lo, hi)
        cells[seg] = _counts(s)
        icc[seg] = _icc_rank(s, C.SEED + 950 + i)
        nulls[seg] = _null(s["entry_ms"], s["hold_h"], C.SEED + 10000 * (i + 1))
        C.log(f"[b] {seg}: {cells[seg]}; null done")
    out = {"coins": len(syms), "warm": sum(1 for v in info["coins"].values() if v["warm"]), "errors": info["errors"], "rb1_captrue_6sigma": info["rb1_6sigma"],
           "rb1_same_trades": info["rb1_same_trades"], "rb1_diff_trades": info["rb1_diff_trades"], "bar_checks": chk, "cells": cells, "icc_rank_day": icc,
           "null": nulls}
    C.save("premise_b.json", out)
    return out


# ============================================================================ c: recovery and algorithm coverage
def synthetic_stream(holds_4h: list[int], open_tail_4h: int = 0, gap_4h: int = 3) -> tuple[dict, list[float]]:
    """A one-symbol stream whose spec A signal is +0.5 for exactly holds_4h[j] closes after entry j (then -0.1 for gap_4h
    closes), prices rising 0.2 % per hour (every long wins); an optional last entry left open for open_tail_4h closes."""
    H4 = 4 * C.H1
    t0 = C.ms(2022, 1, 3)
    s = []
    for h in holds_4h:
        s += [0.5] * h + [-0.1] * gap_4h
    s += [0.5] * open_tail_4h if open_tail_4h else [-0.1]
    n = len(s)
    close_ms = t0 + H4 * np.arange(1, n + 1, dtype=np.int64)
    ts = t0 + C.H1 * np.arange(0, 4 * (n + 1), dtype=np.int64)
    px = 100.0 * np.exp(0.002 * np.arange(len(ts)))
    path = {"ts": ts, "o": px, "h": px * 1.0005, "l": px * 0.9995, "c": px}
    close = px[np.searchsorted(ts, close_ms - C.H1)]
    d = {"close_ms": close_ms, "close": close, "sigma": np.full(n, 0.02), "s": np.asarray(s, float), "path": path}
    return d, [4.0 * h for h in holds_4h]


def part_c() -> dict:
    holds = [2, 12, 18, 19, 30, 50, 6, 24]            # 8, 48, 72, 76, 120, 200, 24, 96 h
    d, planted = synthetic_stream(holds, open_tail_4h=25)
    tr, op = K.walk_symbol("SYN", d, 4.0, 0, int(d["close_ms"][-1]) + 10 * C.DAY)
    closed = [K.enrich(t, d) for t in tr]
    opened = [K.enrich_open(op, d)] if op else []
    got = [t["hold_h"] for t in closed]
    s = K.cell_sample(closed, opened, 0, 2**62)
    share = float((s["hold_h"] > C.TS_H).mean())
    truth_share = (sum(h > C.TS_H for h in planted) + 1) / (len(planted) + 1)
    rec = {"planted_h": planted, "recovered_h": got, "exact": got == planted, "open_added": s["n_open_added"], "share": share, "share_truth": truth_share,
           "share_exact": abs(share - truth_share) < 1e-12, "t80_all_finite": all(t["t80_h"] is not None for t in closed),
           "r72_only_beyond_72": all((t["r72"] is not None) == (t["hold_h"] > C.TS_H) for t in closed)}
    # algorithm coverage on iid-day sets (the bootstrap itself, no dependence beyond days)
    rng = np.random.default_rng(C.SEED + 5)
    cov = {}
    for n, nd in ((150, 90), (500, 120), (2600, 400)):
        hit = fp = 0
        for _ in range(300):
            e, h = K.lognormal_check(n, nd, 0.5, rng=rng)
            ind = (h > C.TS_H).astype(float)
            b = K.boot_share(ind, e, 1, n_boot=500, seed=int(rng.integers(0, 2**31 - 1)))
            hit += int(b["q05"] <= 0.5 <= b["q95"])
            fp += int(b["q05"] > 0.5)
        cov[f"n{n}_d{nd}"] = {"coverage": hit / 300, "false_pass": fp / 300}
    out = {"recovery": rec, "iid_day_coverage": cov}
    C.save("premise_c.json", out)
    C.log("[c]", out)
    return out


# ============================================================================ assemble
def choose_interval(nulls: dict[str, dict]) -> dict:
    """The pre-stated calibration rule over every cell (keys 'bn:E1' ..) and world length."""
    table = {}
    for b in CANDIDATES:
        fp = max(nulls[c][f"w{w}|p{C.P0}"][f"b{b}"]["p_pass"] for c in nulls for w in WORLDS)
        fc = max(nulls[c][f"w{w}|p{C.P0}"][f"b{b}"]["p_contra"] for c in nulls for w in WORLDS)
        table[b] = {"max_false_pass": fp, "max_false_contra": fc, "ok": bool(fp <= FP_MAX and fc <= FP_MAX)}
    ok = [b for b in CANDIDATES if table[b]["ok"]]
    return {"table": table, "chosen_block_days": ok[0] if ok else None, "entry_day_ok": table[1]["ok"]}


def thresholds(nulls: dict) -> dict:
    """Amendment 1: per cell hi / lo from the design null at a true 0.5, verified on the 60-day worlds; power at P_ALT / P_DESC."""
    out = {}
    for c, v in nulls.items():
        hi = max(v[f"w{w}|p{C.P0}"]["share_q95"] for w in WORLDS)
        lo = min(v[f"w{w}|p{C.P0}"]["share_q05"] for w in WORLDS)
        fp = {w: float(np.mean(np.asarray(v[f"w{w}|p{C.P0}"]["shares"]) > hi)) for w in WORLDS + (WORLD_CHECK,)}
        fc = {w: float(np.mean(np.asarray(v[f"w{w}|p{C.P0}"]["shares"]) < lo)) for w in WORLDS + (WORLD_CHECK,)}
        pw = {p: min(float(np.mean(np.asarray(v[f"w{w}|p{p}"]["shares"]) > hi)) for w in WORLDS) for p in (C.P_ALT, P_DESC)}
        out[c] = {"hi": round(hi, 5), "lo": round(lo, 5), "false_pass": fp, "false_contra": fc, "power": pw,
                  "ok": bool(max(fp.values()) <= FP_MAX and max(fc.values()) <= FP_MAX)}
    return out


def power(nulls: dict, b: int) -> dict:
    """P(pass) at P_ALT per cell: the minimum over the two world lengths (the heavier dependence) and each world length."""
    return {c: {"min": min(nulls[c][f"w{w}|p{C.P_ALT}"][f"b{b}"]["p_pass"] for w in WORLDS),
                **{f"w{w}": nulls[c][f"w{w}|p{C.P_ALT}"][f"b{b}"]["p_pass"] for w in WORLDS}} for c in nulls}


def assemble() -> dict:
    from ai_trader.agent import trend_sleeves as TS
    from ai_trader.research.captrue import data as CD
    from ai_trader.research.cryeq import cap as CQC
    from ai_trader.research.gateaud import cap as GC
    from ai_trader.research.sighar import data as SHD
    from ai_trader.research.stopbn import core as SK
    from ai_trader.research.stopbn import data as SD
    from ai_trader.research.stresscorr import data as STD
    from ai_trader.research.vovrep import data as VD

    from . import data as D

    a, b, c = C.load("premise_a.json"), C.load("premise_b.json"), C.load("premise_c.json")
    nulls = {**{f"bn:{e}": a["null"][e] for e in C.SEGS}, **{f"by:{s}": b["null"][s] for s in C.BY_SEGS}}
    ch = choose_interval(nulls)
    thr = thresholds(nulls)
    pw = {c: {"min": t["power"][C.P_ALT], "p0.7": t["power"][P_DESC]} for c, t in thr.items()}
    joint_is = float(np.prod([pw[f"bn:{e}"]["min"] for e in C.IS_ERAS]))
    joint_is_07 = float(np.prod([pw[f"bn:{e}"]["p0.7"] for e in C.IS_ERAS]))
    checks = {
        "rb1_stopbn_winners_155_114_171_48": a["rb1_stopbn_winners"] == C.RB1["stopbn_winners"],
        "rb1_captrue_6sigma_2660_528": b["rb1_captrue_6sigma"] == C.RB1["captrue_6sigma_winners"],
        "by_trades_equal_captrue_every_coin": b["rb1_diff_trades"] == 0 and b["rb1_same_trades"] > 0,
        "bn_stepper_equals_trend_sleeves_walk": all(v["ok"] for v in a["walk_equal"].values()),
        "bar_times_bn": all(a["bar_checks"][k] for k in ("entries_on_4h_close", "signal_exits_on_4h_close", "stop_exits_on_1h_end", "exit_after_entry",
                                                          "winners_all_signal_exits")),
        "bar_times_by": all(b["bar_checks"][k] for k in ("entries_on_4h_close", "signal_exits_on_4h_close", "stop_exits_on_1h_end", "exit_after_entry",
                                                          "winners_all_signal_exits")),
        "recovery_exact": c["recovery"]["exact"] and c["recovery"]["share_exact"] and c["recovery"]["open_added"] == 1,
        "iid_day_coverage_0.85_0.95": all(0.85 <= v["coverage"] <= 0.95 for v in c["iid_day_coverage"].values()),
        "design_null_thresholds_calibrated_incl_60d_check": all(t["ok"] for t in thr.values()),
        "bn_winners_ge_100_each_IS_era": all(a["cells"][e]["winners"] >= 100 for e in C.IS_ERAS),
    }
    pins = [f"data/research/casclong/bn1h/{s}.parquet" for s in a["symbols"]]
    pins += [f"data/research/casclong/bn1h_refresh/{s}.parquet" for s in a["symbols"] if (C.ROOT / "data/research/casclong/bn1h_refresh" / f"{s}.parquet").exists()]
    pins += ["data/research/captrue/premise_b.json"]
    pins += [f"data/research/casclong/by1h/{s}.parquet" for s in D.by_universe() if (C.ROOT / "data/research/casclong/by1h" / f"{s}.parquet").exists()]
    sha = {p: C.sha_file(C.ROOT / p) for p in pins}
    fns = {"trend_sleeves.walk": TS.walk, "trend_sleeves.stop_k": TS.stop_k, "trend_sleeves.net_r": TS.net_r, "trend_sleeves.signals_from_frame": TS.signals_from_frame,
           "gateaud.cap.Stepper": GC.Stepper, "gateaud.cap.truth_walk": GC.truth_walk, "stopbn.data.bn_stream": SD.bn_stream, "stopbn.data.frame_4h": SD.frame_4h,
           "stopbn.core.era_replay": SK.era_replay, "captrue.data.coin_stream": CD.coin_stream, "captrue.data.walk_stream": CD.walk_stream,
           "captrue.data.bars_1h": CD.bars_1h, "sighar.data.by_new_coins": SHD.by_new_coins, "stresscorr.data.read_by1h": STD.read_by1h,
           "stresscorr.data.valid_bars": STD.valid_bars, "vovrep.data.bn_bars": VD.bn_bars, "cryeq.cap._Stand": CQC._Stand,
           "tstop.core.walk_symbol": K.walk_symbol, "tstop.core.enrich": K.enrich, "tstop.core.enrich_open": K.enrich_open, "tstop.core.cell_sample": K.cell_sample,
           "tstop.core.boot_share": K.boot_share, "tstop.core.segment_verdicts": K.segment_verdicts, "tstop.data.bn_trades": D.bn_trades, "tstop.data.by_trades": D.by_trades}
    fsha = {k: C.src_sha(f) for k, f in fns.items()}
    ip1 = {"bn_HO_power": pw.get("bn:HO", {}).get("min"), "by_HO_power": pw.get("by:HO", {}).get("min"),
           "bn_later_read_needed": bool(pw["bn:HO"]["min"] < 0.5), "by_later_read_needed": bool(pw["by:HO"]["min"] < 0.5)}
    out = {"id": "D-TSTOP-P", "checks": checks, "all_pass": all(checks.values()), "sha256": sha, "function_sha256": fsha,
           "rb1": {"stopbn_winners": a["rb1_stopbn_winners"], "captrue_6sigma": b["rb1_captrue_6sigma"], "captrue_same_trade_coins": b["rb1_same_trades"]},
           "bn": {"symbols": a["symbols"], "absent": a["absent"], "cells": a["cells"], "bar_checks": a["bar_checks"], "icc_rank_day": a["icc_rank_day"]},
           "by": {"coins": b["coins"], "warm": b["warm"], "errors": len(b["errors"]), "cells": b["cells"], "bar_checks": b["bar_checks"], "icc_rank_day": b["icc_rank_day"]},
           "ps1d": {"bootstrap_calibration_failed": ch, "thresholds": thr, "recovery": c["recovery"], "iid_day_coverage": c["iid_day_coverage"],
                    "nulls_summary": {k: {w: {kk: vv for kk, vv in x.items() if kk != "shares"} for w, x in v.items()} for k, v in nulls.items()}},
           "ip1": {"p_alt": C.P_ALT, "p_desc": P_DESC, "power": pw, "joint_IS_power_bn": joint_is, "joint_IS_power_bn_p0.7": joint_is_07, **ip1}}
    C.save("premise_nulls.json", {k: {w: x["shares"] for w, x in v.items()} for k, v in nulls.items()})
    C.save("premise.json", out)
    C.log("[assemble] checks", checks, "all_pass", out["all_pass"], "joint IS", joint_is, joint_is_07, "ip1", ip1)
    return out


if __name__ == "__main__":
    for step in sys.argv[1:] or ["a", "b", "c", "assemble"]:
        {"a": part_a, "b": part_b, "c": part_c, "assemble": assemble}[step]()
