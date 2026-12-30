"""EDGE18 premise D-WICKFADE-P (charter v4 PS-1 / PS-1(d) / RB-1 / IP-1). No MNT-WICKFADE-BTC statistic: no P&L, gross or
net return, hit rate or exit price of a real fill is computed here (on real data the premise reads counts, fill offsets,
ticks and fees only; the IP-1 noise proxy uses day-sign-randomised post-fill returns that start at the fill bar's close,
so its mean is zero by construction and only the dispersion enters).

    G=".venv/Scripts/python.exe scripts/ops/governor.py run --mb 1000 --slots light --threads 1 --name edge18 --"
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.edge18.premise all

a  RB-1: the BTC 5m grid read one year at a time equals D-WICK-PATH's (682,771 bars, first / last, no gap or duplicate);
   MEC-WICK-XR's origins, crossing units and days per era (k 4 and 2.5) and its stored real shares at +15 min rebuilt with
   the frozen redata.wick code; its stored martingale means (100 Brownian-bridge paths, seed REDATA SEED + 100) rebuilt.
b  D-WICKFADE-P counts: tick size by month inferred from the price grid (and the lake's Bybit instruments snapshot), the fee
   schedule (config/fees.yaml and its history), crossings and trade-through fills per era and side (k 4; arms k 2.5 and
   touch fills), fill offsets after the crossing.
c  PS-1(d): the registered rule on N_NULL Brownian-bridge paths with the real 5m vol path (MEC-WICK-XR's null), same origins,
   sigma, ticks and fees: the null mean net per era (expected -(maker + taker + 1 tick)), the rule's false pass / contradict
   rates, and power at a true mean net of +2 / +5 / +10 bp (shifted null draws, and the real-noise proxy).
assemble  checks, pins, all_pass -> premise.json.
"""

from __future__ import annotations

import json
import sys

import numpy as np
import polars as pl

from ai_trader.research.edge18 import common as C
from ai_trader.research.edge18 import fade as F

TICKS = (0.5, 0.1, 0.01)


# ============================================================================ shared load
def load_all() -> dict:
    from ai_trader.research.redata import wick as W

    b = F.bars_5m()
    g = W.grid(b, C.M5)
    s1 = W.sigma_1h("BTCUSDT", "bybit", C.AS_OF)
    org = W.origins(g, s1, C.HZ_BARS, C.EXTRA)
    C.log(f"loaded {b.height} bars, {len(org['o'])} origins")
    return {"b": b, "g": g, "s1": s1, "org": org}


def _era_fn(o):
    from ai_trader.research.redata import common as RC
    from ai_trader.research.redata import wick as W

    return {e: W.era_mask(o, e, C.HZ_BARS * C.M5, C.EXTRA * C.M5, RC.WICK_ERAS) for e in RC.WICK_ERAS}


# ============================================================================ a
def part_a(D: dict, null_draws: int = 100) -> dict:
    from ai_trader.research.redata import common as RC
    from ai_trader.research.redata import wick as W

    b, g, org = D["b"], D["g"], D["org"]
    pb = json.loads((C.REDATA / "premise_b.json").read_text(encoding="utf-8"))["btc_5m"]
    rw = json.loads((C.REDATA / "res_wick.json").read_text(encoding="utf-8"))
    t = b["event_ts"].dt.epoch("ms").to_numpy()
    grid = {"rows": int(b.height), "grid": int(g["n"]), "first": C.iso(t.min()), "last": C.iso(t.max()),
            "duplicates": int(b.height - len(np.unique(t))), "missing_bars": int(g["n"] - len(np.unique(t))),
            "known_after_as_of": int((b["known_ts"].dt.epoch("ms").to_numpy() > int(C.AS_OF.timestamp() * 1000)).sum()),
            "per_year": {int(y): int(((t >= C.ms(y, 1, 1)) & (t < C.ms(y + 1, 1, 1))).sum()) for y in C.YEARS}}
    lH, lL, lC = np.log(g["H"]), np.log(g["L"]), np.log(g["Cl"])
    D["logs"] = (lH, lL, lC)
    u = W.crossings(lH, lL, lC, org, np.log(org["E"]), C.K, C.HZ_BARS, (0, 1, 3, 6))
    em = _era_fn(u["o"])
    om = _era_fn(org["o"])
    eras = {}
    for e, m in em.items():
        day = W.unit_day(u["tc"][m], g)
        eras[e] = {"origins": int(om[e].sum()), "units": int(m.sum()), "units_long": int((m & (u["side"] == 1)).sum()),
                   "units_short": int((m & (u["side"] == -1)).sum()), "crossing_days": int(len(np.unique(day))),
                   "share_h3": float(u["safe3"][m].mean()), "days_h3": int(len(np.unique(day)))}
    u25 = W.crossings(lH, lL, lC, org, np.log(org["E"]), C.K_ARM, C.HZ_BARS, (3,))
    em25 = _era_fn(u25["o"])
    k25 = {e: int(m.sum()) for e, m in em25.items()}
    # MEC-WICK-XR's stored martingale means: the parent's exact call (seed REDATA SEED + 100, outs (0, 1, 3, 6), M 0, 100 draws)
    ns = W.null_shares(g, org, C.K, C.HZ_BARS, null_draws, RC.SEED + 100, RC.NULL_M, _era_fn, outs=(0, 1, 3, 6))
    null = {e: W.summarise_null(ns["draws"], e, 3) for e in RC.WICK_ERAS}
    par = {e: {"n": rw["k4"][e]["h3"]["n"], "days": rw["k4"][e]["h3"]["days"], "share": rw["k4"][e]["h3"]["share"],
               "null": rw["k4"][e]["h3"]["null"], "null_mc_se": rw["k4"][e]["h3"]["null_mc_se"]} for e in RC.WICK_ERAS}
    ok_grid = all(grid[k] == pb[k] for k in ("rows", "grid", "first", "last", "duplicates", "missing_bars", "known_after_as_of"))
    ok_units = all(eras[e][k] == pb["eras"][e][k] for e in RC.WICK_ERAS for k in ("origins", "units", "units_long", "units_short", "crossing_days"))
    pbk25 = json.loads((C.REDATA / "premise_b.json").read_text(encoding="utf-8")).get("btc_units_k25") or {}
    ok_k25 = (all(k25[e] == pbk25[e] for e in RC.WICK_ERAS) if pbk25 else None)
    ok_share = all(eras[e]["units"] == par[e]["n"] and eras[e]["days_h3"] == par[e]["days"] and abs(eras[e]["share_h3"] - par[e]["share"]) < 1e-12
                   for e in RC.WICK_ERAS)
    ok_null = all(abs(null[e]["mean"] - par[e]["null"]) < 1e-12 and abs(null[e]["mc_se"] - par[e]["null_mc_se"]) < 1e-12 for e in RC.WICK_ERAS) \
        if null_draws == 100 else None
    out = {"grid": grid, "grid_parent": {k: pb[k] for k in ("rows", "grid", "first", "last", "duplicates", "missing_bars", "known_after_as_of")},
           "eras_k4": eras, "k25_units": k25, "k25_units_parent": pbk25, "null_rebuilt": null, "parent_res_wick_h3": par,
           "checks": {"a_grid_equal": bool(ok_grid), "a_units_equal": bool(ok_units), "a_k25_units_equal": ok_k25,
                      "a_share_equal": bool(ok_share), "a_null_equal": ok_null}}
    C.save("premise_a.json", out)
    C.log("part a", out["checks"])
    return out


# ============================================================================ b
def tick_table(b: pl.DataFrame) -> tuple[list, dict]:
    """Tick by month: the largest of 0.5 / 0.1 / 0.01 on whose grid >= 99.9 % of the month's O / H / L / C prices lie."""
    mo = b.select(pl.col("event_ts").dt.strftime("%Y-%m").alias("m"), "open", "high", "low", "close")
    rows, months = [], {}
    for (m,), part in mo.group_by(["m"], maintain_order=True):
        x = np.concatenate([part[c].to_numpy().astype(float) for c in ("open", "high", "low", "close")])
        sh = {}
        for tk in TICKS:
            q = x / tk
            sh[str(tk)] = float((np.abs(q - np.round(q)) < 1e-6).mean())
        tick = next((tk for tk in TICKS if sh[str(tk)] >= 0.999), None)
        months[m] = {"tick": tick, "on_grid": sh, "n_prices": int(len(x))}
    table = []
    for m in sorted(months):
        tk = months[m]["tick"]
        if tk is None:
            continue
        if not table or table[-1][1] != tk:
            y, mm = int(m[:4]), int(m[5:])
            table.append([C.ms(y, mm, 1), tk])
    return table, months


def instruments_tick() -> dict:
    from ai_trader.storage.lake import Lake

    lk = Lake()
    lk.con.execute("SET threads = 1")
    try:
        x = lk.read_asof("instruments", C.AS_OF, symbols=["BTCUSDT"], filters={"venue": "bybit"},
                         columns=["symbol", "category", "tick_size", "event_ts", "known_ts"])
    except Exception as ex:  # noqa: BLE001
        return {"error": repr(ex)}
    x = x.filter(pl.col("category") == "linear") if "category" in x.columns and x.height else x
    return {"rows": int(x.height), "tick_size": sorted(set(float(v) for v in x["tick_size"].to_list())) if x.height else [],
            "first_snapshot": str(x["event_ts"].min()) if x.height else None}


def fees_info() -> dict:
    import subprocess

    import yaml

    p = C.ROOT / "config" / "fees.yaml"
    y = yaml.safe_load(p.read_text(encoding="utf-8"))
    hist = subprocess.run(["git", "log", "--format=%h %ad", "--date=short", "--", "config/fees.yaml"], cwd=C.ROOT, capture_output=True, text=True).stdout.split("\n")
    return {"crypto": y["classes"]["crypto"], "symbols": y.get("symbols"), "dated_schedule": False, "git_history": [h for h in hist if h],
            "sha256": C.sha_file(p), "used": {"maker_bp": C.MAKER_BP, "taker_bp": C.TAKER_BP}}


def fill_counts(u: dict, label: str) -> dict:
    out = {}
    for e in C.SEGS:
        m = u["era"] == e
        fm = m & u["has_fill"]
        d = (u["f"][fm].astype(int) - u["j"][fm].astype(int))
        out[e] = {"crossings": int(m.sum()), "fills": int(fm.sum()), "fill_rate": float(fm.sum() / max(1, m.sum())),
                  "fills_long": int((fm & (u["side"] == 1)).sum()), "fills_short": int((fm & (u["side"] == -1)).sum()),
                  "fill_days": int(len(np.unique(u["day"][fm]))), "fill_in_crossing_bar": float((d == 0).mean()) if len(d) else None,
                  "fill_delay_bars_median": float(np.median(d)) if len(d) else None, "fill_delay_bars_p90": float(np.quantile(d, 0.9)) if len(d) else None,
                  "f_before_j": int((d < 0).sum()),
                  "fills_per_fill_day_median": float(np.median(np.bincount(np.unique(u["day"][fm], return_inverse=True)[1]))) if fm.any() else None}
    C.log(f"fills {label}", {e: (out[e]["crossings"], out[e]["fills"]) for e in C.SEGS})
    return out


def part_b(D: dict) -> dict:
    b, g, org = D["b"], D["g"], D["org"]
    table, months = tick_table(b)
    D["tick_table"] = table
    inst = instruments_tick()
    fees = fees_info()
    logs = D.get("logs")
    u4 = F.design(g, org, table, C.K, logs)
    D["u4"] = u4
    u25 = F.design(g, org, table, C.K_ARM, logs)
    ut = F.design(g, org, table, C.K, logs, through_ticks=0)
    dt = F.tick_frac(org["o"], org["E"], table)
    tick_bp = {}
    for e, m in _era_fn(org["o"]).items():
        tick_bp[e] = {"median": float(np.median(dt[m]) * 1e4), "max": float(np.max(dt[m]) * 1e4)} if m.any() else None
    out = {"tick_table": [[C.iso(a), t] for a, t in table], "tick_table_ms": table, "months": months, "instruments": inst, "fees": fees,
           "tick_bp_per_era": tick_bp, "fills_k4": fill_counts(u4, "k4"), "fills_k25": fill_counts(u25, "k2.5"),
           "fills_touch_k4": fill_counts(ut, "touch")}
    last_tick = table[-1][1] if table else None
    snap = inst.get("tick_size") or []
    out["checks"] = {
        "b_tick_every_month": all(v["tick"] is not None for v in months.values()),
        "b_tick_consistent_with_snapshot": bool(snap) and last_tick is not None and all(abs(last_tick / s - round(last_tick / s)) < 1e-9 for s in snap),
        "b_fees_single_schedule": fees["crypto"]["maker_bps"] == C.MAKER_BP and fees["crypto"]["taker_bps"] == C.TAKER_BP and not fees["symbols"],
        "b_fills_ge_300_per_era": all(out["fills_k4"][e]["fills"] >= 300 for e in C.SEGS),
        "b_fill_never_before_cross": all(out["fills_k4"][e]["f_before_j"] == 0 for e in C.SEGS),
    }
    C.save("premise_b.json", out)
    C.log("part b", out["checks"])
    return out


# ============================================================================ c
def _shift_power(y: np.ndarray, day: np.ndarray, shift: float, seed: int) -> dict:
    """The rule on y + shift: y keeps its own sampling error (a null draw re-centred by the across-draw null mean, or the
    day-sign-randomised proxy), so the pass rate over draws is the power at the shifted true mean."""
    r = F.era_test(y + shift, day, seed=seed)
    return {"pass": r["verdict"] == "supports", "contra": r["verdict"] == "contradicts", "se": r.get("se_cluster")}


def part_c(D: dict, n_draw: int = C.N_NULL) -> dict:
    from ai_trader.research.redata import wick as W

    g, org, table, u4 = D["g"], D["org"], D["tick_table"], D["u4"]
    var = W.local_var(g["H"], g["L"])
    var[~(np.isfinite(g["H"]) & np.isfinite(g["L"]) & np.isfinite(g["Cl"]))] = np.nan
    rng = np.random.default_rng(C.SEED + 10)
    dt = F.tick_frac(org["o"], org["E"], table)
    exp_net = {}
    for e, m in _era_fn(org["o"]).items():
        exp_net[e] = -(C.MAKER_BP + C.TAKER_BP + float(np.median(dt[m])) * 1e4) if m.any() else None
    draws = []
    keep = {e: [] for e in C.SEGS}
    for d in range(n_draw):
        H, L, Cl = W.sim_path(var, rng, 0)
        logE = Cl[org["i"] - 1]
        u = F.fills(H, L, org, logE, dt, C.K)
        era = np.full(len(u["o"]), "", dtype=object)
        for e, m in _era_fn(u["o"]).items():
            era[m] = e
        fb = u["i"] + np.maximum(u["f"], 0).astype(np.int64)
        day = F.unit_day(fb, g)
        rec = {}
        for e in C.SEGS:
            m = (era == e) & u["has_fill"]
            y = F.pnl_bp(Cl, fb[m], u["lim"][m], u["side"][m], C.OUT_BAR)
            gross = F.pnl_bp(Cl, fb[m], u["lim"][m], u["side"][m], C.OUT_BAR, 0.0, 0.0)
            r = F.era_test(y, day[m], seed=C.SEED + 1000 * d + 7)
            keep[e].append((y, day[m]))
            rec[e] = {"n": int(m.sum()), "crossings": int((era == e).sum()), "mean_net": r.get("mean_bp"), "mean_gross": float(gross.mean()) if len(gross) else None,
                      "verdict": r["verdict"], "se": r.get("se_cluster")}
        draws.append(rec)
        C.log(f"null draw {d + 1}/{n_draw}", {e: round(rec[e]["mean_net"], 3) for e in C.SEGS})
    # power on the null draws: each draw re-centred by the across-draw null mean (its own deviation kept) and shifted to mu
    pow_sim = {}
    for e in C.SEGS:
        nm = float(np.mean([d[e]["mean_net"] for d in draws]))
        pow_sim[e] = {str(mu): float(np.mean([_shift_power(y, dd, mu - nm, C.SEED + 1000 * i + 11)["pass"] for i, (y, dd) in enumerate(keep[e])]))
                      for mu in C.EFFECTS_BP}
    del keep
    # real-noise proxy: post-fill returns from the fill bar's close to the exit close, sign-randomised per day (mean 0 by construction)
    lC = D["logs"][2]
    proxy = {}
    prng = np.random.default_rng(C.SEED + 20)
    for e in C.SEGS:
        m = (u4["era"] == e) & u4["has_fill"]
        fb, day = u4["fbar"][m], u4["day"][m]
        z = 1e4 * (lC[fb + C.OUT_BAR] - lC[fb])
        ud, inv = np.unique(day, return_inverse=True)
        res = {str(mu): [] for mu in C.EFFECTS_BP}
        ses = []
        for s in range(C.N_PROXY):
            sg = np.where(prng.random(len(ud)) < 0.5, -1.0, 1.0)[inv]
            y = z * sg
            for mu in C.EFFECTS_BP:
                r = _shift_power(y, day, mu, C.SEED + 5000 + s)
                res[str(mu)].append(r["pass"])
                if mu == C.EFFECTS_BP[0]:
                    ses.append(r["se"])
        proxy[e] = {"power": {k: float(np.mean(v)) for k, v in res.items()}, "se_mean": float(np.mean(ses))}
    summ = {}
    for e in C.SEGS:
        mn = np.array([d[e]["mean_net"] for d in draws], float)
        gr = np.array([d[e]["mean_gross"] for d in draws], float)
        summ[e] = {"null_mean_net": float(mn.mean()), "null_sd_across_paths": float(mn.std(ddof=1)), "null_mean_gross": float(gr.mean()),
                   "expected_net": exp_net[e], "fills_mean": float(np.mean([d[e]["n"] for d in draws])),
                   "false_pass": float(np.mean([d[e]["verdict"] == "supports" for d in draws])),
                   "contradict": float(np.mean([d[e]["verdict"] == "contradicts" for d in draws])),
                   "se_mean": float(np.nanmean([d[e]["se"] for d in draws])),
                   "power_sim": pow_sim[e],
                   "power_analytic": {str(mu): C.norm_cdf(mu / float(mn.std(ddof=1)) - 1.6448536269514722) for mu in C.EFFECTS_BP},
                   "power_proxy": proxy[e]["power"], "se_proxy": proxy[e]["se_mean"]}
        summ[e]["power"] = {k: min(summ[e]["power_sim"][k], summ[e]["power_proxy"][k]) for k in summ[e]["power_sim"]}
    joint = {k: float(np.prod([summ[e]["power"][k] for e in C.IS_ERAS])) for k in summ["E1"]["power"]}
    ho_pow = summ["HO"]["power"][str(C.POWER_EFFECT)]
    out = {"n_draw": n_draw, "eras": summ, "joint_is_power": joint, "ip1": {"holdout_power_at_5bp": ho_pow, "later_read": bool(ho_pow < 0.5)},
           "draws": draws}
    tol = {e: 3 * summ[e]["null_sd_across_paths"] / np.sqrt(n_draw) + 0.5 for e in C.SEGS}
    out["checks"] = {
        "c_null_loses_fee": all(summ[e]["null_mean_net"] < 0 and abs(summ[e]["null_mean_net"] - summ[e]["expected_net"]) < tol[e] for e in C.SEGS),
        "c_false_pass_le_10pct": all(summ[e]["false_pass"] <= 0.10 for e in C.SEGS),
    }
    C.save("premise_c.json", out)
    C.log("part c", out["checks"], {e: (round(summ[e]["null_mean_net"], 2), summ[e]["power"]) for e in C.SEGS})
    return out


# ============================================================================ assemble
PIN_FILES = ("src/ai_trader/research/edge18/common.py", "src/ai_trader/research/edge18/fade.py", "src/ai_trader/research/edge18/premise.py",
             "src/ai_trader/research/edge18/run.py", "src/ai_trader/research/edge18/later.py", "src/ai_trader/research/redata/wick.py",
             "src/ai_trader/research/redata/common.py", "config/fees.yaml", "data/research/redata/res_wick.json", "data/research/redata/premise_b.json")


def assemble() -> dict:
    a, b, c = C.load("premise_a.json"), C.load("premise_b.json"), C.load("premise_c.json")
    checks = {**{k: v for k, v in a["checks"].items() if v is not None}, **b["checks"], **c["checks"]}
    pins = {"functions": C.fn_pins(), "files": {p: C.sha_file(C.ROOT / p) for p in PIN_FILES if (C.ROOT / p).exists()},
            "tick_table_ms": b["tick_table_ms"]}
    counts = {e: {"origins": a["eras_k4"][e]["origins"], "crossings": b["fills_k4"][e]["crossings"], "fills": b["fills_k4"][e]["fills"],
                  "fill_days": b["fills_k4"][e]["fill_days"]} for e in C.SEGS}
    out = {"all_pass": all(bool(v) for v in checks.values()), "checks": checks, "pins": pins, "counts": counts,
           "power": {"per_era": {e: c["eras"][e]["power"] for e in C.SEGS}, "joint_is": c["joint_is_power"], "ip1": c["ip1"]},
           "null": {e: {k: c["eras"][e][k] for k in ("null_mean_net", "null_sd_across_paths", "null_mean_gross", "expected_net", "false_pass", "contradict")}
                    for e in C.SEGS}}
    C.save("premise.json", out)
    C.log("assemble", out["all_pass"], [k for k, v in checks.items() if not v])
    return out


def main(parts) -> None:
    if any(p in parts for p in ("a", "b", "c", "all")):
        D = load_all()
        if any(p in parts for p in ("a", "all")):
            part_a(D)
        else:
            from ai_trader.research.redata import wick as W  # noqa: F401

            D["logs"] = (np.log(D["g"]["H"]), np.log(D["g"]["L"]), np.log(D["g"]["Cl"]))
        if any(p in parts for p in ("b", "c", "all")):
            part_b(D)
        if any(p in parts for p in ("c", "all")):
            part_c(D)
    if any(p in parts for p in ("assemble", "all")):
        assemble()


if __name__ == "__main__":
    main(sys.argv[1:] or ["all"])
