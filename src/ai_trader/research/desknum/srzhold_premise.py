"""DESKNUM part 2 premise D-SRZHOLD-P (frozen at its commit; run before the registration). Counts, mechanics, reproductions,
null simulations and power only: no touch event on Binance is resolved (no realised hold is computed on any Binance coin).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.desknum.srzhold_premise build <shard> <n_shards>
    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.desknum.srzhold_premise [a b c d e f]

build  per coin: zones (frozen srz.build.symbol_rows on bn1h), touch events (rank 0, fh = 1) on the selected days and the
       printed hold (srz-card-v1) -> data/research/desknum2/events/<sym>.parquet / .json (no outcome)
a  identity: the 23 fit symbols (FPT / NNE in-sample panel), the frozen model (card_v1.json hold block: names, coefficients,
   n) and sha256 pins of the srz code, the card model and the inputs used
b  RB-1 on Bybit: srz.fit.h3 on the stored in-sample events (H-SRZ-3 llm_in_sample zone_hold 0.5021627400189137, n_zone
   972,840, stat mean -0.005580560917342179) from the frozen code; the printed-p replicate (this module's printed_hold equals
   srz.card.hold_prob_X on srz.fit.hold_design's matrix); the fit sample's own calibration of the printed hold by era
   (in-sample, the fitted data) and its coin-day design effect (the null's target)
c  adapter check on Bybit: the house desk sigma (tailx.house_frame robust_bc) on lake Bybit 1h bars vs the stored rows' s,
   and srz.build.symbol_rows through this module's window_inputs on lake bars vs the stored rows_is (one fit symbol, one
   month)
d  bn1h vs the 1m klines (OHLC of the hourly aggregate) and 1m coverage of event hours (presence only)
e  counts per group and era: coins, origins, zone rows, events, clusters; printed p and p_null distributions
f  PS-1(d) null: holds simulated from the printed p on the real event design with a cluster shock calibrated to the fit
   sample's design effect; the registered rule's pass / fail rates per era at delta 0, +-0.03, +-0.05, +-0.08; IP-1 HO power
"""

from __future__ import annotations

import hashlib
import json
import math
import sys

import numpy as np
import polars as pl

from . import srzhold as S


def _sha(p) -> str:
    return hashlib.sha256(open(p, "rb").read()).hexdigest()[:16]


def coin_groups() -> list[tuple[str, str]]:
    f23 = set(S.FIT23)
    return [(c, "fit" if c in f23 else "out") for c in S.bn_coins()]


def build(shard: int, n: int) -> None:
    model = S.card_model()
    cg = coin_groups()
    # cost order (bars before 2024-07 first), round-robin over shards
    def cost(c):
        b = pl.read_parquet(S.ROOT / "data" / "research" / "casclong" / "bn1h" / f"{c[0]}.parquet", columns=["ts"])["ts"]
        k = S.K_FIT if c[1] == "fit" else S.K_OUT_IS
        return -(int((b < S.ms(2024, 7, 1)).sum()) / k + int((b >= S.CUT).sum()) / (S.K_FIT if c[1] == "fit" else S.K_OUT_HO))
    cg = sorted(cg, key=cost)
    mine = [c for i, c in enumerate(cg) if i % n == shard]
    for sym, grp in mine:
        info = S.build_coin(sym, grp, model)
        S.log(sym, grp, info.get("events"), [(w.get("era"), w.get("origins"), w.get("events")) for w in info.get("windows", [])])


# ======================================================================================================== a
SRZ_FILES = ("zones.py", "build.py", "outcomes.py", "card.py", "fit.py")
RB1 = {"zone_hold": 0.5021627400189137, "n_zone": 972840, "stat_mean": -0.005580560917342179, "weekend_coef": 0.013532585805998547}


def step_a() -> dict:
    from ai_trader.research.srz import card as CD
    from ai_trader.research.srz import outcomes as O
    from ai_trader.research.srz import zones as Z

    model = S.card_model()
    panel = S.fit23()
    src = S.ROOT / "src" / "ai_trader" / "research"
    pins = {f"srz/{f}": _sha(src / "srz" / f) for f in SRZ_FILES}
    pins["card_v1.json"] = _sha(CD.model_path())
    pins["desknum/srzhold.py"] = _sha(src / "desknum" / "srzhold.py")
    pins["stageA.json"] = _sha(S.ROOT / "data" / "research" / "srz" / "out" / "stageA.json")
    coins = S.bn_coins()
    stage = json.loads((S.ROOT / "data" / "research" / "srz" / "out" / "stageA.json").read_text())["hold_model"]
    out = {"fit23": panel, "fit23_on_binance": [c for c in panel if c in coins], "fit23_absent_on_binance": [c for c in panel if c not in coins],
           "bn_coins": len(coins), "out_of_universe": len([c for c in coins if c not in set(panel)]),
           "model_version": model["version"], "hold_names": model["hold"]["names"], "hold_coef": model["hold"]["coef"], "hold_n": model["hold"]["n"],
           "fitted_on": model.get("fitted_on"), "pins": pins,
           "params": {"B_SIG": O.B_SIG, "HORIZON_MIN": O.HORIZON_MIN, "GAP": Z.GAP, "MAX_W": Z.MAX_W, "WARM_D": S.WARM_D,
                      "MIN_WARM_BARS": S.MIN_WARM_BARS, "K": [S.K_OUT_IS, S.K_OUT_HO, S.K_FIT],
                      "eras": {k: [S.iso(a), S.iso(b)] for k, (a, b) in S.ERAS.items()}}}
    out["checks"] = {"fit23_equals_constant": tuple(panel) == S.FIT23, "card_coef_equal_stageA": model["hold"]["coef"] == stage["coef"],
                     "hold_n_972840": model["hold"]["n"] == 972840,
                     "frozen_params": O.B_SIG == 1.0 and O.HORIZON_MIN == 1440 and Z.GAP == 0.25 and Z.MAX_W == 1.0}
    S.save("premise_a.json", out)
    return out


# ======================================================================================================== b
def step_b() -> dict:
    from ai_trader.research.srz import card as CD
    from ai_trader.research.srz import fit as F

    model = S.card_model()
    ev = F.load_events("is")
    r3 = F.h3(ev)
    X, y, off, cl, names, z = F.hold_design(ev, "is")
    del ev
    fit = F.logit_cluster(X, y, off, cl, names)
    pc = CD.hold_prob_X(model, X, off, names)
    zz = z.select("ts", "s", "side", "width", "mv4", "conf", "ptests", "d_near")
    v0 = z["v0vol"].to_numpy().astype(float)
    pm, _ = S.printed_hold(zz, v0, model)
    dpm = np.abs(pm - np.round(pc, 3))
    # the fit sample's own calibration of the printed hold (in-sample, fitted data), coin-day clusters, by era
    t_ms = z["ts"].to_numpy() // 1000
    era = np.array([S.era_of(int(t)) or ("E3" if S.ms(2024, 7, 1) <= t < S.CUT else "x") for t in t_ms])
    cl_cd = np.char.add(np.char.add(z["sym"].to_numpy().astype(str), "|"), (t_ms // S.DAY).astype(str))
    e = y - np.round(pc, 3)
    cal = {}
    for k in ("E1", "E2", "E3"):
        m = era == k
        cal[k] = S.cluster_mean(e[m], cl_cd[m]) | {"day_clusters": S.cluster_mean(e[m], (t_ms // S.DAY)[m]), "mean_p": float(pc[m].mean()),
                                                  "mean_y": float(y[m].mean())}
    cal["pooled"] = S.cluster_mean(e, cl_cd)
    sd = z["side"].to_numpy()
    by_side = {str(s_): S.cluster_mean(e[sd == s_], cl_cd[sd == s_]) for s_ in (1, -1)}
    out = {"h3": r3, "hold_fit_weekend": fit["coef"]["weekend"], "hold_fit_coef": fit["coef"], "hold_fit_n": fit["n"],
           "printed_replicate_max_abs": float(dpm.max()), "printed_replicate_share_equal": float((dpm < 5e-4).mean()), "n_events": int(len(y)),
           "fit_sample_calibration": cal, "fit_sample_by_side": by_side,
           "deff_target": float(np.mean([cal["E1"]["deff"], cal["E2"]["deff"]]))}
    out["checks"] = {"rb1_h3_zone_hold": r3["zone_hold"] == RB1["zone_hold"], "rb1_h3_n_zone": r3["n_zone"] == RB1["n_zone"],
                     "rb1_h3_stat_mean": r3["stat"]["mean"] == RB1["stat_mean"],
                     "rb1_weekend_coef_1e9": abs(fit["coef"]["weekend"] - RB1["weekend_coef"]) < 1e-9,
                     "printed_replicate": out["printed_replicate_share_equal"] > 0.999}
    S.save("premise_b.json", out)
    return out


# ======================================================================================================== c
def step_c(sym: str = "BTCUSDT", lo: int = S.ms(2023, 3, 1), hi: int = S.ms(2023, 4, 1)) -> dict:
    """Adapter check on Bybit (lake read only): house sigma vs the stored rows' s; symbol_rows through window_inputs vs rows_is."""
    from datetime import UTC, datetime

    from ai_trader.research.srz import build as B

    end = datetime.fromtimestamp((hi + 26 * S.H1) / 1000, UTC)
    start = datetime.fromtimestamp((lo - S.HOUSE_LOOKBACK_D * S.DAY) / 1000, UTC)
    lb = B.lake_1h(sym, end, start)
    bars = lb.select((pl.col("t") // 1000).alias("ts"), *[pl.col(c).cast(pl.Float64) for c in ("open", "high", "low", "close")])
    vol = lb.select((pl.col("t") // 1000).alias("ts"), pl.col("volume").cast(pl.Float64))
    hs = S.house(bars)
    stored = pl.read_parquet(B.sub("rows_is") / f"{sym}.parquet").filter((pl.col("ts") >= lo * 1000) & (pl.col("ts") < hi * 1000))
    st_s = stored.unique("ts").select("ts", pl.col("s").alias("s_st"))
    bb, lab = S.window_inputs(bars, hs, vol, lo, hi)
    j = lab.select("ts", "s").join(st_s, on="ts", how="inner")
    rel = np.abs(j["s"].to_numpy().astype(float) / j["s_st"].to_numpy().astype(float) - 1)
    rows = B.symbol_rows(sym, lab.drop("v0"), bb)
    both = rows.join(stored, on=["ts", "side", "rank"], how="inner", suffix="_st")
    same = both.filter((pl.col("near_log") - pl.col("near_log_st")).abs() < 1e-9)
    out = {"sym": sym, "window": [S.iso(lo), S.iso(hi)], "origins_mine": lab.height, "origins_stored": st_s.height, "origins_joined": j.height,
           "sigma_rel_diff": {"q50": float(np.median(rel)), "q99": float(np.quantile(rel, 0.99)), "max": float(rel.max())},
           "rows_mine": rows.height, "rows_stored": stored.height, "rows_both": both.height, "rows_same_near_edge": same.height,
           "share_same_near_edge": same.height / max(1, both.height),
           "fh_agree": float((both["fh"] == both["fh_st"]).mean()) if both.height else None,
           "conf_agree_same_zone": float((same["conf"] == same["conf_st"]).mean()) if same.height else None,
           "d_near_max_abs_diff_same_zone": float((same["d_near"] - same["d_near_st"]).abs().max()) if same.height else None}
    out["checks"] = {"adapter_sigma_q99_1e-3": out["sigma_rel_diff"]["q99"] < 1e-3, "adapter_same_near_edge_0.99": out["share_same_near_edge"] >= 0.99,
                     "adapter_origins_cover_0.95": j.height >= 0.95 * st_s.height}
    S.save("premise_c.json", out)
    return out


# ======================================================================================================== d / e (counts)
def _events() -> pl.DataFrame:
    fs = sorted(S.EVD.glob("*.parquet"))
    return pl.concat([pl.read_parquet(f) for f in fs], how="vertical_relaxed") if fs else pl.DataFrame()


def _infos() -> list[dict]:
    return [json.loads(p.read_text(encoding="utf-8")) for p in sorted(S.EVD.glob("*.json"))]


def with_groups(ev: pl.DataFrame) -> pl.DataFrame:
    f23 = set(S.FIT23)
    return ev.with_columns(pl.when(pl.col("sym").is_in(list(f23))).then(pl.lit("fit")).otherwise(pl.lit("out")).alias("group"),
                           (pl.col("sym") + "|" + pl.col("day").cast(pl.Utf8)).alias("cl"), pl.col("day").alias("dcl"))


def step_d(syms=("AXSUSDT", "BTCUSDT", "0GUSDT")) -> dict:
    """bn1h vs the 1m aggregate (high / low equality share) for three coins, one month each; 1m coverage of event hours."""
    out = {"ohlc": {}, "coverage": {}}
    for sym in syms:
        bars, _ = S.coin_bars(sym)
        lo = max(int(bars["ts"].min()) + 40 * S.DAY, S.ms(2022, 6, 1)) // S.H1 * S.H1
        hi = lo + 30 * S.DAY
        m = S.minutes(sym, lo, hi)
        agg = (m.with_columns((pl.col("ts") // S.H1 * S.H1).alias("h")).group_by("h")
               .agg(pl.col("high").max().alias("h1"), pl.col("low").min().alias("l1")).rename({"h": "ts"}))
        j = bars.filter((pl.col("ts") >= lo) & (pl.col("ts") < hi)).join(agg, on="ts", how="inner")
        out["ohlc"][sym] = {"hours": j.height, "high_equal": float((np.abs(j["high"] - j["h1"]) <= 1e-9 * j["high"].abs()).mean()),
                            "low_equal": float((np.abs(j["low"] - j["l1"]) <= 1e-9 * j["low"].abs()).mean())}
    ev = _events()
    for key, g in ev.group_by("sym"):
        sym = key[0] if isinstance(key, tuple) else key
        hrs = np.unique(g["ts"].to_numpy() // 1000)
        m = S.minutes(sym, int(hrs.min()), int(hrs.max()) + S.H1)
        mm = m.filter(~pl.col("fill")).with_columns((pl.col("ts") // S.H1 * S.H1).alias("h")).group_by("h").agg(pl.len().alias("n"))
        full = set(mm.filter(pl.col("n") == 60)["h"].to_list())
        out["coverage"][sym] = float(np.mean([int(h) in full for h in hrs]))
        del m, mm
    cv = np.array(list(out["coverage"].values())) if out["coverage"] else np.array([1.0])
    out["coverage_q"] = {"min": float(cv.min()), "q10": float(np.quantile(cv, 0.1)), "median": float(np.median(cv)),
                         "coins_below_0.9": sorted(k for k, v in out["coverage"].items() if v < 0.9)}
    out["checks"] = {"bn1h_equals_1m_aggregate": all(v["high_equal"] > 0.99 and v["low_equal"] > 0.99 for v in out["ohlc"].values()),
                     "event_hour_1m_coverage_median_0.95": out["coverage_q"]["median"] >= 0.95}
    S.save("premise_d.json", out)
    return out


def step_e() -> dict:
    ev = with_groups(_events())
    infos = _infos()
    out = {"coins_built": len(infos), "groups": {}, "windows": {}}
    for (g, e), d in ev.group_by(["group", "era"]):
        out["groups"][f"{g}|{e}"] = {"coins": d["sym"].n_unique(), "events": d.height, "coin_days": d["cl"].n_unique(), "days": d["day"].n_unique(),
                                     "events_per_coin_day": d.height / max(1, d["cl"].n_unique()),
                                     "p_mean": float(d["p"].mean()), "p_q05_50_95": [float(d["p"].quantile(q)) for q in (0.05, 0.5, 0.95)],
                                     "p_null_mean": float(d["p_null"].mean()), "side_up_share": float((d["side"] > 0).mean()),
                                     "conf_ge2_share": float((d["conf"] >= 2).mean()), "first_share": float((d["ptests"] == 0).mean()),
                                     "coins_list": sorted(d["sym"].unique().to_list()) if g == "out" and e != "HO" else None}
    for i in infos:
        for w in i.get("windows", []):
            o = out["windows"].setdefault(f"{i['group']}|{w.get('era')}", {"origins": 0, "zone_rows": 0, "events": 0})
            for f in ("origins", "zone_rows", "events"):
                o[f] += int(w.get(f) or 0)
    G = out["groups"]
    out["checks"] = {f"out_{e}_coins_ge_{S.MIN_COINS}": G.get(f"out|{e}", {}).get("coins", 0) >= S.MIN_COINS for e in ("E1", "E2")}
    out["checks"] |= {f"out_{e}_clusters_ge_{S.MIN_CLUSTERS}": G.get(f"out|{e}", {}).get("coin_days", 0) >= S.MIN_CLUSTERS for e in ("E1", "E2", "HO")}
    out["checks"]["all_coins_built"] = len(infos) == len(S.bn_coins())
    S.save("premise_e.json", out)
    return out


# ======================================================================================================== f
DELTAS = (0.0, 0.03, -0.03, 0.05, -0.05, 0.08, -0.08)


def step_f(n_sim: int = 200) -> dict:
    ev = with_groups(_events())
    deff = S.load("premise_b.json")["deff_target"]
    out = {"deff_target": deff, "n_sim": n_sim, "eras": {}}
    for i, e in enumerate(("E1", "E2", "HO")):
        d = ev.filter((pl.col("group") == "out") & (pl.col("era") == e))
        p = d["p"].to_numpy().astype(float)
        cl = d["cl"].to_numpy()
        cal = S.calibrate_tau(p, cl, deff, S.SEED + 100 + i)
        out["eras"][e] = {"events": len(p), "clusters": int(len(np.unique(cl))), "tau": cal,
                          "rates": S.sim_rates(p, cl, DELTAS, cal["tau"], n_sim, S.SEED + 200 + i)}
    E = out["eras"]
    both0 = E["E1"]["rates"]["+0.000"]["pass"] * E["E2"]["rates"]["+0.000"]["pass"]
    fs = max(E[e]["rates"][k]["pass"] for e in ("E1", "E2") for k in ("+0.080", "-0.080"))
    fs5 = max(E[e]["rates"][k]["pass"] for e in ("E1", "E2") for k in ("+0.050", "-0.050"))
    fc0 = max(E[e]["rates"]["+0.000"]["fail"] for e in ("E1", "E2"))
    out["summary"] = {"is_power_both_eras_delta0": both0, "false_support_at_0.08_max_era": fs, "support_at_margin_0.05_max_era": fs5,
                      "false_contradiction_delta0_max_era": fc0, "ho_power_delta0": E["HO"]["rates"]["+0.000"]["pass"],
                      "ho_power_delta0.03": min(E["HO"]["rates"]["+0.030"]["pass"], E["HO"]["rates"]["-0.030"]["pass"])}
    out["checks"] = {"null_false_support_0.08_le_0.05": fs <= 0.05, "null_support_at_margin_le_0.10": fs5 <= 0.10,
                     "null_false_contradiction_le_0.05": fc0 <= 0.05}
    S.save("premise_f.json", out)
    return out


def finish() -> dict:
    P = {k: S.load(f"premise_{k}.json") for k in "abcdef"}
    checks = {f"{k}.{c}": bool(v) for k in "abcdef" for c, v in P[k]["checks"].items()}
    out = {"version": S.VERSION, "checks": checks, "all_pass": all(checks.values())}
    S.save("premise.json", out)
    return out


if __name__ == "__main__":
    if sys.argv[1] == "build":
        build(int(sys.argv[2]), int(sys.argv[3]))
    else:
        for st in sys.argv[1:]:
            r = finish() if st == "finish" else {"a": step_a, "b": step_b, "c": step_c, "d": step_d, "e": step_e, "f": step_f}[st]()
            S.log(st, json.dumps(S.jsonable(r.get("checks", r)), default=str)[:2000])
