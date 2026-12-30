"""TFLATE2 premise D-TFLATE2-P, run before registration (no 2027 bar exists; no statistic of a TFLATE2 target is computable).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/ops/governor.py run --mb 1000 --slots light --threads 1 \
        --name wkcarry -- .venv/Scripts/python.exe -W ignore -m ai_trader.research.tflate2.premise [a b c d e f combine]

a  RB-1 AUD-SIG-TFSESS: TFRISK's stock / ETF cash ratios (2.5004 IS / 2.0513 HO) rebuilt from SESSIG's cached panel with
   tfrisk.stats; tflate.common.session_of at the bar midpoint equals the panel's session on every 2026 bar; the frozen later
   path (tflate2.later.cash_panel + tfsess_rule) on the lake for 2026 HO bars of the 30-symbol universe equals the cached
   panel on the same symbols (the later read's parent value on its own universe).
b  RB-1 TRT-TFPREMKT: the parent's rho rebuilt exactly with tflate's frozen code, and again through tflate2.later.premkt_win /
   pair / _trait on TFTRAIT's halves (the later path equals the parent's path).
c  counts: W1 eligibility of the 30-symbol universe for TRT-TFPREMKT-L; the lake's TradFi coverage today; the 2027 H1 NYSE
   calendar in tflate.common (closures 01-01, 01-18, 02-15, 03-26, 05-31, 06-18).
d  power: AUD-SIG-TFSESS-L from the 2026 HO pilot SE on the universe scaled to about 120 NYSE days; TRT-TFPREMKT-L from
   tftrait.common.power_trait (n = W1-eligible, k 3, lower 10 % bound).
e  PS-1(d) null simulations with the real design: bars with no session seasonality (r = sigma x t(5) scaled, on the 2026 HO
   universe's cash bars and sigmas, symbol-day clusters) give ratio 1 and never pass; ratio 1.5 (the boundary) passes <= 5 %;
   a day-level vol-clustering null gives the same; TRT-TFPREMKT-L with independent W2 values passes <= 10 %.
f  later-read pins (tflate2.later.PINS).
"""

from __future__ import annotations

import json
import math
import sys

import numpy as np
import polars as pl

from ai_trader.research.tflate import common as TFC
from ai_trader.research.tflate import data as TFD
from ai_trader.research.tflate2 import later as L
from ai_trader.research.wkcarry import common as WC

HO = (TFC.ms(2026, 7, 1), TFC.ms(2026, 12, 29))
IS = (TFC.ms(2026, 3, 9), TFC.ms(2026, 7, 1))


def _cached_panel() -> pl.DataFrame:
    from ai_trader.research.sessig import data as SD

    p = SD.all_1h().filter(pl.col("arm") == "stock_etf")
    return p.with_columns(np.log(pl.col("close") / pl.col("open")).alias("r"), (pl.col("symbol") + "_" + pl.col("day").cast(pl.Utf8)).alias("cl"))


def step_a() -> dict:
    from ai_trader.research.sessig import common as SC
    from ai_trader.research.tfrisk import stats as TS

    ref = json.loads((WC.ROOT / "data" / "research" / "tfrisk" / "res_tfsess.json").read_text(encoding="utf-8"))
    p = _cached_panel()
    out, ok = {}, True
    for seg, (lo, hi) in (("IS", IS), ("HO", HO)):
        b = p.filter((pl.col("ts") >= lo) & (pl.col("ts") < hi) & (pl.col("ses_mid") == "us_cash") & pl.col("sig").is_finite())
        r = TS.tfsess_rule(TS.tfsess(b["r"].to_numpy(), b["sig"].to_numpy(), b["cl"].to_numpy()), math.log(1.2), math.log(1.5), "up")
        rr = ref["segments"][seg]["stock_etf:cash"]
        m = abs(r["L"] - rr["L"]) < 1e-9 and r["n"] == rr["n"] and abs(r["lb95"] - rr["lb95"]) < 1e-9
        out[seg] = {"L": r["L"], "ratio": r["ratio"], "n": r["n"], "clusters": r["clusters"], "lb95": r["lb95"], "ub95": r["ub95"], "se_an": r["se_an"],
                    "ref_L": rr["L"], "match": bool(m)}
        ok &= bool(m)
    t = p["ts"].to_numpy().astype(np.int64)
    s_tfl = TFC.session_of(t + 30 * 60_000).astype(str)
    s_ref = p["ses_mid"].to_numpy().astype(str)
    out["session_equal_share"] = float(np.mean(s_tfl == s_ref))
    ok &= out["session_equal_share"] == 1.0
    # the frozen later path on the lake (2026 HO, the 30 universe) vs the cached panel on the same symbols
    P = L.cash_panel(TFC.LATER_UNIVERSE, SC.READ_AS_OF, SC.END, *HO)
    lr = L.tfsess_rule(P)
    b = p.filter((pl.col("ts") >= HO[0]) & (pl.col("ts") < HO[1]) & (pl.col("ses_mid") == "us_cash") & pl.col("sig").is_finite()
                 & pl.col("symbol").is_in(list(TFC.LATER_UNIVERSE)))
    rc = TS.tfsess(b["r"].to_numpy(), b["sig"].to_numpy(), b["cl"].to_numpy())
    m = abs(lr["L"] - rc["L"]) < 1e-9 and lr["n"] == rc["n"]
    out["later_path_HO_universe"] = {"L": lr["L"], "ratio": lr["ratio"], "n": lr["n"], "clusters": lr["clusters"], "symbols": lr["symbols"],
                                     "lb95": lr["lb95"], "ub95": lr["ub95"], "se_an": lr["se_an"], "rule_verdict_at_1.5x": lr["verdict"],
                                     "cached_L": rc["L"], "match": bool(m)}
    ok &= bool(m)
    res = {"pass": bool(ok), "rows": out}
    L.save("premise_a.json", res)
    return res


def step_b() -> dict:
    from ai_trader.research.tflate import run as TR

    ref = json.loads((TFC.OUT / "res_premkt.json").read_text(encoding="utf-8"))
    B, days, h1, h2 = TR.load_inputs()
    j = TFD.premkt_units(B, days, h1, h2)
    prim = TR.trait(j, "p", TR.PREMKT_CONTROLS, TFC.SEED + 11)
    m1 = abs(prim["rho"] - ref["primary"]["rho"]) < 1e-12 and prim["n"] == ref["primary"]["n"]
    jj = TFD.pair(L.premkt_win(B, days, *h1), L.premkt_win(B, days, *h2), j["sym"].to_list())
    t = L._trait(jj, "p", L.PREMKT_CONTROLS, TFC.SEED + 11)
    m2 = jj["sym"].to_list() == j["sym"].to_list() and abs(t["test"]["rho"] - ref["primary"]["rho"]) < 1e-12 and abs(t["test"]["boot"]["p10"] - ref["primary"]["boot"]["p10"]) < 1e-12
    res = {"parent_rho": ref["primary"]["rho"], "parent_n": ref["primary"]["n"], "parent_boot_p10": ref["primary"]["boot"]["p10"], "rebuilt_rho": prim["rho"],
           "later_path_rho": t["test"]["rho"], "later_path_units": jj.height, "pooled_parent": ref["arms"]["pooled"], "match_frozen": bool(m1),
           "match_later_path": bool(m2), "pass": bool(m1 and m2)}
    L.save("premise_b.json", res)
    return res


def step_c() -> dict:
    W1 = TFD.tftrait_w1()
    w1 = L.premkt_win(W1["B"], W1["days"], *TFC.W1)
    u = sorted(set(TFC.LATER_UNIVERSE) - TFC.EXCLUDED)
    el = w1.filter(pl.col("sym").is_in(u))
    from ai_trader.research.sessig import common as SC

    tf = SC.tradfi_types()
    lake_stock_etf = sorted(s for s, t in tf.items() if t in ("stock", "ETF"))
    hol27 = sorted(h for h in TFC.HOLIDAYS if h.startswith("2027"))
    res = {"universe": u, "n_universe": len(u), "w1_eligible": el["sym"].to_list(), "n_w1_eligible": el.height,
           "w1_median_n_pre": float(el["n_pre"].median()) if el.height else None, "lake_stock_etf_now": lake_stock_etf,
           "universe_in_lake_now": bool(set(u) <= set(lake_stock_etf)), "holidays_2027": hol27,
           "calendar_ok": hol27 == ["2027-01-01", "2027-01-18", "2027-02-15", "2027-03-26", "2027-05-31", "2027-06-18"],
           "w2": [TFC.iso(TFC.W2[0]), TFC.iso(TFC.W2[1])], "read_from": TFC.iso(TFC.LATER_READ)}
    res["pass"] = bool(res["n_w1_eligible"] >= L.MIN_SYMBOLS and res["universe_in_lake_now"] and res["calendar_ok"])
    L.save("premise_c.json", res)
    return res


def step_d() -> dict:
    from scipy.stats import norm

    from ai_trader.research.tftrait.common import power_trait

    a = L.load("premise_a.json")["rows"]["later_path_HO_universe"]
    days_2026 = a["clusters"]
    days_2027 = 30 * 119                     # 30 symbols x about 119 NYSE days in 2027-01-04 .. 06-25
    se27 = a["se_an"] * math.sqrt(days_2026 / days_2027)
    pw = {}
    for name, ratio in (("parent_2.05x", 2.0513), ("shrunk_1.8x", 1.8), ("shrunk_1.65x", 1.65)):
        z = (math.log(ratio) - L.CASH_BAR) / se27
        pw[name] = float(norm.cdf(z - 1.6449))
    n = L.load("premise_c.json")["n_w1_eligible"]
    pt = {f"rho_{r}": power_trait(r, n, TFC.TARGET, TFC.LB_BAR, z_lb=1.2816, k=3) for r in (0.48, 0.41, 0.35, 0.29)}
    res = {"AUD-SIG-TFSESS-L": {"pilot_se_2026HO": a["se_an"], "pilot_clusters": days_2026, "assumed_clusters_2027": days_2027, "se_2027": se27,
                                "power": pw},
           "TRT-TFPREMKT-L": {"n": n, "k": 3, "power": pt}, "pass": True}
    L.save("premise_d.json", res)
    return res


def step_e(reps: int = 200) -> dict:
    from ai_trader.research.sessig import common as SC

    rng = np.random.default_rng(L.SEED + 100)
    P = L.cash_panel(TFC.LATER_UNIVERSE, SC.READ_AS_OF, SC.END, *HO)
    P = P.filter(pl.col("sig").is_finite())
    sig = P["sig"].to_numpy()
    _, day_ix = np.unique(P["cl"].to_numpy(), return_inverse=True)
    out = {}
    df = 5
    sc = math.sqrt(df / (df - 2))
    for name, ratio, cluster in (("null_1x", 1.0, False), ("null_1x_dayvol", 1.0, True), ("boundary_1.5x", 1.5, False), ("parent_2.05x", 2.05, False)):
        v = {"supports": 0, "contradicts": 0, "inconclusive": 0}
        Ls = []
        for k in range(reps):
            eps = rng.standard_t(df, len(sig)) / sc
            if cluster:
                f = np.exp(rng.normal(0, 0.5, day_ix.max() + 1))
                f = f / np.sqrt(np.mean(f ** 2))
                eps = eps * f[day_ix]
            sim = P.with_columns(pl.Series("r", sig * math.sqrt(ratio) * eps))
            r = L.tfsess_rule(sim, n_boot=400, seed=L.SEED + 1000 + k)
            Ls.append(r["L"])
            v[r["verdict"]] += 1
        out[name] = {"mean_ratio": float(np.exp(np.mean(Ls))), "rates": {k2: c / reps for k2, c in v.items()}}
    # TRT-TFPREMKT-L: W1 real, W2 independent of W1 (null), reduced bootstrap / permutation counts for speed (disclosed)
    W1 = TFD.tftrait_w1()
    w1 = L.premkt_win(W1["B"], W1["days"], *TFC.W1).filter(pl.col("sym").is_in(list(TFC.LATER_UNIVERSE)))
    passes = 0
    nr = 200
    for k in range(nr):
        w2 = w1.with_columns(pl.Series("p", rng.permutation(w1["p"].to_numpy()) + rng.normal(0, 0.02, w1.height)))
        j = TFD.pair(w1, w2, TFC.LATER_UNIVERSE)
        t = L._trait(j, "p", L.PREMKT_CONTROLS, L.SEED + 5000 + k, reps=400, n_perm=200)
        passes += int(t["verdict"] == "supports")
    out["premkt_null_pass_rate"] = passes / nr
    checks = {"null_ratio_near_1": abs(out["null_1x"]["mean_ratio"] - 1) < 0.05, "null_never_passes": out["null_1x"]["rates"]["supports"] == 0,
              "dayvol_null_never_passes": out["null_1x_dayvol"]["rates"]["supports"] == 0,
              "boundary_size_le_5pct": out["boundary_1.5x"]["rates"]["supports"] <= 0.05, "premkt_null_le_10pct": out["premkt_null_pass_rate"] <= 0.10}
    res = {"sims": out, "checks": checks, "pass": bool(all(checks.values())), "reps": reps, "design": "2026 HO cash bars of the 30-symbol universe; t(5) shocks"}
    L.save("premise_e.json", res)
    return res


def step_f() -> dict:
    got = L.pins()
    res = {"pins": got, "n_pins": len(got), "frozen_in_code": L.PINS == got, "pass": True}
    L.save("premise_f.json", res)
    return res


STEPS = {"a": step_a, "b": step_b, "c": step_c, "d": step_d, "e": step_e, "f": step_f}


def combine() -> dict:
    parts = {k: L.load(f"premise_{k}.json") for k in STEPS}
    checks = {f"premise_{k}": bool(v.get("pass")) for k, v in parts.items()}
    checks["pins_frozen_in_code"] = bool(parts["f"]["frozen_in_code"])
    out = {"checks": checks, "all_pass": bool(all(checks.values())), "n_pins": parts["f"]["n_pins"]}
    L.save("premise.json", out)
    return out


if __name__ == "__main__":
    for n in sys.argv[1:] or list(STEPS):
        if n == "combine":
            print(json.dumps(combine(), indent=1))
            continue
        WC.log(n, "start")
        r = STEPS[n]()
        WC.log(n, "pass" if r.get("pass") else "FAIL")
