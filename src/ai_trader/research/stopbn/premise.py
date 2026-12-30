"""D-STOPBN-P: the STOPBN premise (charter v4 PS-1 / PS-1(d) / RB-1 / IP-1). No era-end cap, bootstrap or MAE statistic of a
Binance stream is computed here.

    G=".venv/Scripts/python.exe scripts/ops/governor.py run --mb 1200 --slots light --threads 1 --name stopbn --"
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.stopbn.premise a | b | c | assemble

a  RB-1 on Bybit: killmon.stopcap.load_stream_per_symbol (the lake as of 2026-12-29, one symbol at a time) and
   killmon.stopcap.replay_variant(.., 'exit', 0.05): the IS cap at the first Monday with >= 150 winners and the HO cap at
   the last Monday must equal GATEAUD's 4.9411991389389005 / 5.209386428219681 exactly (1e-9).
b  Binance design counts (stopbn.data.bn_stream): the stand-in's 4h closes vs casclong/bn4h `c`; the constant-stop Stepper
   reproduces trend_sleeves.walk on every symbol; per era: warm units, signal closes (|s| >= 0.30), trades and winners under
   the prior's 4.0 stop (gateaud.cap.walk_constant restarted per era; winners = net R > 0 closed before the era's last
   Monday), winners' entry days. The MAE column is dropped unread.
c  PS-1(d) null simulations and IP-1 power with the real per-era winner counts and entry days (part b):
   law A   MAE / sigma lognormal, log-sd 0.5, population q90 4.0 (the H-STOP1 prior's law): recovery and false support;
   law A-t law A truncated at the 4.0 stop (a winner never reached its stop): bias;
   law B   GATEAUD's Bybit IS winners' MAE / sigma (already reported) rescaled to population q90 4.0 (keeps the near-zero
           mass): bias of the pinned cap under the 0.05 floor (and 0.25 / 0.5) and its false-support rate;
   power   law B rescaled so the pinned cap on the whole pool equals T (T_EFFECT = GATEAUD's 4.94 shrunk by a third toward
           4.0 = 4.627; also 4.94, 5.21): P(lb90 > 4.0) per era, joint IS, HO.
assemble  checks, sha256 pins of inputs and functions -> premise.json.
"""

from __future__ import annotations

import sys

import numpy as np
import polars as pl

from . import common as C
from . import core as K

N_SIM = 300
N_BOOT_SIM = 300


# ============================================================================ a: RB-1 on Bybit
def part_a() -> dict:
    from ai_trader.research.gateaud import common as G
    from ai_trader.research.killmon import stopcap as KS

    st = KS.load_stream_per_symbol()
    C.log(f"[a] bybit stream {len(st['symbols'])} symbols")
    is_ = KS.replay_variant(st, G.CAP_IS[0], G.CAP_IS[1], "exit", 0.05)
    hit = next((p for p in is_["path"] if p["n_winners"] >= G.CAP_N), is_["path"][-1])
    ho = KS.replay_variant(st, G.CAP_HO[0], G.CAP_HO[1], "exit", 0.05)
    out = {"symbols": st["symbols"], "IS_cap": hit["cap"], "IS_monday": C.iso(hit["monday_ms"]), "IS_winners": hit["n_winners"],
           "IS_end_cap": is_["path"][-1]["cap"], "HO_cap": ho["path"][-1]["cap"], "HO_monday": C.iso(ho["path"][-1]["monday_ms"]),
           "HO_winners": ho["path"][-1]["n_winners"], "gateaud": C.GATEAUD}
    out["IS_exact"] = bool(abs(out["IS_cap"] - C.GATEAUD["IS"]) < 1e-9)
    out["HO_exact"] = bool(abs(out["HO_cap"] - C.GATEAUD["HO"]) < 1e-9)
    # the vectorised cap equals the pinned one on the replay's own winners (MAE already reported by GATEAUD)
    w = [t["mae_sigma"] for t in KS.select([t for t in is_["trades"].iter_rows(named=True)], [], hit["monday_ms"], "exit")]
    out["cap_fast_equal"] = bool(abs(K.cap_fast(np.log(np.maximum(np.asarray(w, float), 0.05))) - KS.cap_from(w, 0.05)[0]) < 1e-12)
    C.save("premise_a.json", out)
    C.log("[a]", {k: v for k, v in out.items() if k != "symbols"})
    return out


# ============================================================================ b: Binance design counts
def _walk_equal(st: dict, lo: int) -> dict:
    from ai_trader.agent.trend_sleeves import walk
    from ai_trader.research.gateaud import cap as GC

    res = {}
    for s in st["symbols"]:
        d = st["data"][s]
        i0 = int(np.searchsorted(d["close_ms"], lo, side="left"))
        sv = np.nan_to_num(np.asarray(d["s"], float)).copy()
        ref = walk(d["close_ms"][i0:], d["close"][i0:], sv[i0:], d["sigma"][i0:], d["path"], stop_k_=4.0)["trades"]
        sp = GC.Stepper(s, d, lo)
        sp.advance(C.BN_END + 10 * C.DAY, lambda _t: 4.0)
        mine = sp.trades
        ok = len(ref) == len(mine) and all(r["entry_ms"] == m["entry_ms"] and r["exit_ms"] == m["exit_ms"] and abs(r["exit"] - m["exit"]) <= 1e-9 * abs(r["exit"])
                                           and r["why"] == m["why"] for r, m in zip(ref, mine, strict=False))
        res[s] = {"ok": bool(ok), "n_ref": len(ref), "n_mine": len(mine)}
    return res


def _close_check(st: dict) -> dict:
    res = {}
    for s in st["symbols"]:
        p = C.ROOT / "data" / "research" / "casclong" / "bn4h" / f"{s}.parquet"
        if not p.exists():
            res[s] = {"bn4h": False}
            continue
        b4 = pl.read_parquet(p, columns=["close_ms", "c"]).filter(pl.col("c").is_not_null() & pl.col("c").is_not_nan())
        f = st["frames"][s].select(pl.col("close_ts").dt.epoch("ms").alias("close_ms"), pl.col("close").alias("mine"))
        j = f.join(b4, on="close_ms", how="inner")
        eq = int((((j["mine"] - j["c"]).abs()) <= 1e-12 * j["c"].abs()).sum())
        res[s] = {"bn4h": True, "matched": j.height, "equal": eq, "mine_bars": f.height, "bn4h_bars": b4.height}
    return res


def part_b() -> dict:
    from ai_trader.research.gateaud import cap as GC
    from ai_trader.research.gateaud import common as G

    st = data_stream(keep_frames=True)
    C.log(f"[b] bn stream {len(st['symbols'])} symbols")
    closes = _close_check(st)
    walks = _walk_equal(st, C.ERAS["E1"][0])
    eras = {}
    for e, (lo, hi) in C.ERAS.items():
        mons = G.mondays(lo, hi + 1)
        last_mon = int(mons[-1])
        warm = [s for s in st["symbols"] if st["data"][s]["first_warm_ms"] is not None and st["data"][s]["first_warm_ms"] < hi and int(st["data"][s]["close_ms"][-1]) >= lo]
        sig = 0
        for s in warm:
            d = st["data"][s]
            m = (d["close_ms"] >= lo) & (d["close_ms"] < hi)
            sig += int(np.sum(np.abs(np.nan_to_num(np.asarray(d["s"], float)[m])) >= 0.30))
        tr = GC.walk_constant(st, 4.0, lo, hi)
        tr = tr.drop("mae_sigma") if tr.height else tr                       # unread
        n_tr = int(tr.filter(pl.col("entry_ms") >= lo).height) if tr.height else 0
        w = tr.filter((pl.col("entry_ms") >= lo) & (pl.col("exit_ms") < last_mon) & (pl.col("net_r") > 0)) if tr.height else tr
        days = (w["entry_ms"] // C.DAY).to_numpy() if w.height else np.zeros(0, np.int64)
        ud, cnt = np.unique(days, return_counts=True)
        eras[e] = {"warm_units": len(warm), "warm_symbols": warm, "signal_closes": sig, "trades": n_tr,
                   "stopped_share": float((tr["why"] == "stop").mean()) if tr.height else None, "winners": int(w.height), "winner_days": int(len(ud)),
                   "winners_per_day": cnt.tolist(), "last_monday": C.iso(last_mon),
                   "winners_by_symbol": dict(zip(*np.unique(w["symbol"].to_numpy(), return_counts=True))) if w.height else {}}
        eras[e]["winners_by_symbol"] = {str(k): int(v) for k, v in eras[e]["winners_by_symbol"].items()}
        C.log(f"[b] {e}: warm {len(warm)}, signal closes {sig}, trades {n_tr}, winners {w.height} on {len(ud)} days")
    info = {s: {k: v for k, v in i.items()} for s, i in st["info"].items()}
    out = {"symbols": st["symbols"], "absent": [s for s, i in st["info"].items() if i.get("absent")], "info": info, "close_check": closes,
           "walk_equal": walks, "eras": eras}
    C.save("premise_b.json", out)
    return out


def data_stream(keep_frames: bool = False) -> dict:
    from . import data as D

    return D.bn_stream(keep_frames=keep_frames)


# ============================================================================ c: PS-1(d) and IP-1
def bybit_pool() -> np.ndarray:
    t = pl.read_parquet(C.ROOT / "data" / "research" / "gateaud" / "cap_trades_IS.parquet")
    w = t.filter((pl.col("net_r") > 0) & pl.col("mae_sigma").is_finite())
    return w["mae_sigma"].to_numpy().astype(float)


def _sim_era(draw, per_day: np.ndarray, floor: float, rng, n_sim: int, n_boot: int) -> dict:
    """Simulated winners on the era's real entry-day structure; per sim the point cap and the day-bootstrap q05 / q95."""
    nd = len(per_day)
    idx = np.repeat(np.arange(nd), per_day)
    groups = [np.flatnonzero(idx == k) for k in range(nd)]
    pts, lbs, ubs = np.empty(n_sim), np.empty(n_sim), np.empty(n_sim)
    for i in range(n_sim):
        x = np.log(np.maximum(draw(len(idx), rng), floor))
        pts[i] = K.cap_fast(x)
        caps = np.empty(n_boot)
        for b in range(n_boot):
            pick = rng.integers(0, nd, nd)
            caps[b] = K.cap_fast(x[np.concatenate([groups[k] for k in pick])])
        lbs[i], ubs[i] = np.quantile(caps, 0.05), np.quantile(caps, 0.95)
    return {"cap_median": float(np.median(pts)), "cap_mean": float(pts.mean()), "cap_q05_q95": [float(np.quantile(pts, 0.05)), float(np.quantile(pts, 0.95))],
            "pass_lb90_gt4": (lbs > C.PRIOR_CAP), "contra_ub90_lt4": (ubs < C.PRIOR_CAP)}


def _summ(cells: dict) -> dict:
    out = {e: {k: v for k, v in c.items() if k not in ("pass_lb90_gt4", "contra_ub90_lt4")} | {"p_pass": float(c["pass_lb90_gt4"].mean()),
                                                                                         "p_contra": float(c["contra_ub90_lt4"].mean())} for e, c in cells.items()}
    if all(e in cells for e in C.IS_ERAS):
        joint = np.logical_and.reduce([cells[e]["pass_lb90_gt4"] for e in C.IS_ERAS])
        out["joint_IS_pass"] = float(joint.mean())
        out["any_IS_contra"] = float(np.logical_or.reduce([cells[e]["contra_ub90_lt4"] for e in C.IS_ERAS]).mean())
    return out


def part_c() -> dict:
    from scipy import stats

    b = C.load("premise_b.json")
    per = {e: np.asarray(b["eras"][e]["winners_per_day"], int) for e in C.SEGS}
    pool = bybit_pool()
    q90 = float(np.quantile(pool, 0.9))
    z = float(stats.norm.ppf(0.9))
    mu_a = float(np.log(4.0) - z * 0.5)
    rng = np.random.default_rng(C.SEED + 3)

    def law_a(n, r):
        return np.exp(r.normal(mu_a, 0.5, n))

    def law_at(n, r):
        out = np.empty(0)
        while len(out) < n:
            v = np.exp(r.normal(mu_a, 0.5, 2 * n))
            out = np.r_[out, v[v < 4.0]]
        return out[:n]

    poolB = pool * (4.0 / q90)

    def law_b_scaled(f):
        return lambda n, r: r.choice(poolB, n, replace=True) * f

    def solve_f(target: float) -> float:
        lo, hi = 0.5, 3.0
        for _ in range(60):
            m = 0.5 * (lo + hi)
            c = K.cap_fast(np.log(np.maximum(poolB * m, C.FLOOR)))
            lo, hi = (m, hi) if c < target else (lo, m)
        return 0.5 * (lo + hi)

    res: dict = {"pool": {"n": int(len(pool)), "q90": q90, "share_lt_0.05": float((pool < 0.05).mean()), "share_lt_0.25": float((pool < 0.25).mean()),
                          "share_lt_0.5": float((pool < 0.5).mean()), "source": "data/research/gateaud/cap_trades_IS.parquet winners (GATEAUD, reported)"},
                 "lawA": {"mu": mu_a, "sd": 0.5, "q90": 4.0}, "n_sim": N_SIM, "n_boot_sim": N_BOOT_SIM}
    res["large_sample_cap_lawB_floor"] = {str(fl): K.cap_fast(np.log(np.maximum(poolB, fl))) for fl in (0.05, 0.25, 0.5)}
    for name, draw, fl in (("A_floor0.05", law_a, 0.05), ("At_floor0.05", law_at, 0.05), ("B_floor0.05", law_b_scaled(1.0), 0.05),
                           ("B_floor0.25", law_b_scaled(1.0), 0.25), ("B_floor0.5", law_b_scaled(1.0), 0.5)):
        cells = {e: _sim_era(draw, per[e], fl, rng, N_SIM, N_BOOT_SIM) for e in C.SEGS}
        res[name] = _summ(cells)
        C.log(f"[c] {name}: " + ", ".join(f"{e} med {res[name][e]['cap_median']:.2f} pass {res[name][e]['p_pass']:.3f} contra {res[name][e]['p_contra']:.3f}" for e in C.SEGS)
              + f"; joint IS pass {res[name].get('joint_IS_pass')}")
    res["power"] = {}
    for T in (round(C.T_EFFECT, 4), 4.94, 5.21):
        f = solve_f(T)
        cells = {e: _sim_era(law_b_scaled(f), per[e], C.FLOOR, rng, N_SIM, N_BOOT_SIM) for e in C.SEGS}
        res["power"][str(T)] = _summ(cells) | {"f": f}
        C.log(f"[c] power T {T}: " + ", ".join(f"{e} {res['power'][str(T)][e]['p_pass']:.3f}" for e in C.SEGS) + f"; joint IS {res['power'][str(T)]['joint_IS_pass']:.3f}")
    C.save("premise_c.json", res)
    return res


# ============================================================================ assemble
def assemble() -> dict:
    from ai_trader.agent import trend_sleeves as TS
    from ai_trader.research.cryeq import cap as CQC
    from ai_trader.research.gateaud import cap as GC
    from ai_trader.research.killmon import stopcap as KS
    from ai_trader.research.stresscorr import data as SD
    from ai_trader.research.vovrep import data as VD
    from ai_trader.risk import stop_posterior as SP

    from . import data as D
    from . import later as LT

    a, b, c = C.load("premise_a.json"), C.load("premise_b.json"), C.load("premise_c.json")
    cc = b["close_check"]
    matched = sum(v.get("matched", 0) for v in cc.values())
    equal = sum(v.get("equal", 0) for v in cc.values())
    pT = c["power"][str(round(C.T_EFFECT, 4))]
    checks = {
        "rb1_IS_exact_4.9412": a["IS_exact"], "rb1_HO_exact_5.2094": a["HO_exact"], "rb1_IS_monday_2023-06-26_154": a["IS_monday"] == "2023-06-26T00:00:00Z" and a["IS_winners"] == 154,
        "cap_fast_equals_pinned": a["cap_fast_equal"],
        "bn_stand_in_4h_close_equals_bn4h": matched > 0 and equal / matched >= 0.999,
        "bn_stepper_equals_trend_sleeves_walk": all(v["ok"] for v in b["walk_equal"].values()),
        "bn_universe_ge_18_of_23": len(b["symbols"]) >= 18,
        "bn_winners_ge_100_each_IS_era": all(b["eras"][e]["winners"] >= 100 for e in C.IS_ERAS),
        "lawA_recovers_cap_within_0.15": all(abs(c["A_floor0.05"][e]["cap_median"] - 4.0) < 0.15 for e in C.SEGS),
        "lawA_false_support_le_0.10_each_era": all(c["A_floor0.05"][e]["p_pass"] <= 0.10 for e in C.SEGS),
    }
    pins_in = [f"data/research/casclong/bn1h/{s}.parquet" for s in b["symbols"]]
    pins_in += [f"data/research/casclong/bn1h_refresh/{s}.parquet" for s in b["symbols"] if (C.ROOT / "data/research/casclong/bn1h_refresh" / f"{s}.parquet").exists()]
    pins_in += ["data/research/gateaud/cap_trades_IS.parquet"]
    sha = {p: C.sha_file(C.ROOT / p) for p in pins_in}
    fns = {"stop_posterior.prior": SP.prior, "stop_posterior.update": SP.update, "stop_posterior.bounds": SP.bounds, "stop_posterior.NIG.quantile": SP.NIG.quantile,
           "trend_sleeves.walk": TS.walk, "trend_sleeves.stop_k": TS.stop_k, "trend_sleeves.net_r": TS.net_r, "trend_sleeves.signals_from_frame": TS.signals_from_frame,
           "trend_sleeves.compute_signals": TS.compute_signals, "gateaud.cap.Stepper": GC.Stepper, "gateaud.cap.walk_constant": GC.walk_constant,
           "gateaud.cap.truth_walk": GC.truth_walk, "killmon.stopcap.select": KS.select, "killmon.stopcap.cap_from": KS.cap_from,
           "killmon.stopcap.replay_variant": KS.replay_variant, "killmon.stopcap.load_stream_per_symbol": KS.load_stream_per_symbol,
           "vovrep.data.bn_bars": VD.bn_bars, "stresscorr.data.read_bn1h": SD.read_bn1h, "stresscorr.data.valid_bars": SD.valid_bars, "cryeq.cap._Stand": CQC._Stand,
           "stopbn.data.bn_stream": D.bn_stream, "stopbn.data.frame_4h": D.frame_4h, "stopbn.data.bn_bars_1h": D.bn_bars_1h, "stopbn.core.era_replay": K.era_replay,
           "stopbn.core.cap_fast": K.cap_fast, "stopbn.core.boot_days": K.boot_days, "stopbn.core.segment_verdicts": K.segment_verdicts,
           "stopbn.later.stream_until": LT.stream_until, "stopbn.later.read": LT.read}
    fsha = {k: C.src_sha(f) for k, f in fns.items()}
    out = {"id": "D-STOPBN-P", "checks": checks, "all_pass": all(checks.values()), "sha256": sha, "function_sha256": fsha,
           "rb1": {k: a[k] for k in ("IS_cap", "IS_monday", "IS_winners", "IS_end_cap", "HO_cap", "HO_monday", "HO_winners")},
           "bn": {"symbols": b["symbols"], "absent": b["absent"], "close_check": {"matched": matched, "equal": equal},
                  "eras": {e: {k: v for k, v in b["eras"][e].items() if k not in ("winners_per_day", "warm_symbols")} for e in C.SEGS},
                  "filler_removed": {s: b["info"][s].get("removed") for s in b["symbols"]}, "refresh": [s for s in b["symbols"] if b["info"][s].get("refresh")]},
           "ps1d": {k: c[k] for k in ("pool", "lawA", "large_sample_cap_lawB_floor", "A_floor0.05", "At_floor0.05", "B_floor0.05", "B_floor0.25", "B_floor0.5")},
           "ip1": {"T_effect": round(C.T_EFFECT, 4), "power": c["power"], "HO_power_T": pT["HO"]["p_pass"], "joint_IS_power_T": pT["joint_IS_pass"],
                   "later_read_needed": bool(pT["HO"]["p_pass"] < 0.5)}}
    C.save("premise.json", out)
    C.log("[assemble] checks", checks, "all_pass", out["all_pass"])
    return out


if __name__ == "__main__":
    for step in sys.argv[1:] or ["a", "b", "c", "assemble"]:
        {"a": part_a, "b": part_b, "c": part_c, "assemble": assemble}[step]()
