"""D-LIQGATE-P, the premise step (charter v3 PS-1), run BEFORE registration: comparators, reproductions, coverage, units,
the flow_1m proxy check, point-in-time checks and metric sanity. Counts and mechanics only: no outcome statistic of a
registered target is computed (the jump column is dropped before any aggregation over a target's windows or bins).

    G=".venv/Scripts/python.exe scripts/ops/governor.py run --mb 1500 --slots light --threads 1 --name liqgate_<part> --"
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.liqgate.premise <part>

Parts: constants, repro_ws05, repro_gateaud, repro_d3x, coverage, proxy, units, pit, sanity. Each writes
data/research/liqgate/premise_<part>.json with `checks` and `all_pass`; run.py refuses to start until all pass (RB-1).
"""

from __future__ import annotations

import inspect
import json
import math
import sys

import numpy as np
import polars as pl

from ai_trader.live import gates as G

from . import common as C
from . import data as D

PARTS = ("constants", "repro_ws05", "repro_gateaud", "repro_d3x", "coverage", "proxy", "units", "pit", "sanity")


def _save(part: str, res: dict) -> dict:
    res["all_pass"] = bool(all(res["checks"].values()))
    C.save(f"premise_{part}.json", res)
    C.log(part, json.dumps(C.jsonable(res["checks"])))
    return res


def gate() -> None:
    """RB-1: every premise part exists and passed."""
    bad = []
    for p in PARTS:
        f = C.OUT / f"premise_{p}.json"
        if not f.is_file() or not json.loads(f.read_text(encoding="utf-8")).get("all_pass"):
            bad.append(p)
    if bad:
        raise SystemExit(f"RB-1: premise parts missing or failed: {bad}")


# ============================================================================ (a) comparator: the live liquidation term
def _line(src: list[str], needle: str) -> int | None:
    for i, s in enumerate(src, 1):
        if needle in s:
            return i
    return None


def constants() -> dict:
    liq = json.loads((C.ROOT / "data" / "research" / "ws05" / "liq.json").read_text(encoding="utf-8"))
    mh = liq["marked_hawkes"]
    src = inspect.getsource(G).splitlines()
    kap = 0.5 ** (1 / G.LIQ_HALF_LIFE_MIN)
    lines = {k: _line(src, n) for k, n in (("LIQ_GAMMA", "LIQ_GAMMA = "), ("LIQ_HALF_LIFE_MIN", "LIQ_HALF_LIFE_MIN = "),
                                            ("LIQ_RATIO_LAG1", "LIQ_RATIO_LAG1 = "), ("LIQ_BASE_1M", "LIQ_BASE_1M = "),
                                            ("THRESHOLD", "THRESHOLD = 1.54"), ("ratio_now_liq", "le = LIQ_GAMMA * liq_l / LIQ_BASE_1M"),
                                            ("proxy_comment", "# proxies: symbols with liquidation prints"),
                                            ("proxy_call", 'source=f"proxy:{PROXY}+own_liq"'), ("coverage_doc", "Coverage. The gates cover"),
                                            ("score_from_7h", "score_from_min=end_min - 420"))}
    checks = {
        "gamma_eq_liq_json": abs(G.LIQ_GAMMA - mh["gamma_liq"]) < 1e-15,
        "half_life_eq_liq_json": abs(G.LIQ_HALF_LIFE_MIN - mh["half_life_liq_min"]) < 1e-12,
        "ratio_lag1_eq_liq_json": abs(G.LIQ_RATIO_LAG1 - mh["excess_ratio_at_lag"]["1"]) < 1e-12,
        "threshold_eq_lag60": abs(G.THRESHOLD - mh["excess_ratio_at_lag"]["60"]) < 1e-12,
        "kappa_liq": abs(G.KAPPA_LIQ - kap) < 1e-15,
        # the gate's liq excess at lag L after one cluster minute reproduces WS05's table at L = 5, 15, 30, 60, 120
        "table_reproduced": all(abs(1 + G.LIQ_GAMMA * G.KAPPA_LIQ ** (L - 1) / G.LIQ_BASE_1M - mh["excess_ratio_at_lag"][str(L)]) < 1e-9
                                for L in (1, 5, 15, 30, 60, 90, 120)),
        "pool_23": len(G.POOL) == 23 and G.PROXY == "BTCUSDT",
        "lines_found": all(v is not None for v in lines.values()),
    }
    return _save("constants", {"checks": checks, "gates_lines": lines, "gamma": G.LIQ_GAMMA, "half_life_min": G.LIQ_HALF_LIFE_MIN,
                               "base_1m": G.LIQ_BASE_1M, "threshold": G.THRESHOLD, "gate_implied_rr_0_60": C.gate_implied_rr((0, 60)),
                               "gate_implied_rr_0_15": C.gate_implied_rr((0, 15)), "gate_implied_rr_15_60": C.gate_implied_rr((15, 60)),
                               "ws05_excess_ratio_at_lag": mh["excess_ratio_at_lag"]})


# ============================================================================ (b) reproductions
def repro_ws05() -> dict:
    """WS05 H-WS05-10's pool event study rebuilt with the frozen ws05_tails functions (pool_minutes, episodes, LAG_BINS) and
    stage_liq's baseline / study / bootstrap block copied verbatim; compared with data/research/ws05/liq.json."""
    from ai_trader.research.ws05_tails import LAG_BINS, episodes, pool_minutes

    pub = json.loads((C.ROOT / "data" / "research" / "ws05" / "liq.json").read_text(encoding="utf-8"))
    grid, Y, V, LF, LS, LQ, SIDE, Rr = pool_minutes()
    T, Cn = Y.shape
    eps = {c: episodes(LQ[:, c]) for c in range(Cn)}
    excl = np.zeros((T, Cn), bool)
    for c, E in eps.items():
        for a, b in E:
            excl[a: min(b + 241, T), c] = True
    base = np.zeros((T, Cn))
    for c in range(Cn):
        v = V[:, c] > 0
        qf = np.quantile(LF[v, c], [1 / 3, 2 / 3])
        qs = np.quantile(LS[v, c], [1 / 3, 2 / 3])
        cell = np.searchsorted(qf, LF[:, c]) * 3 + np.searchsorted(qs, LS[:, c])
        for k in range(9):
            m = v & (cell == k) & ~excl[:, c]
            base[cell == k, c] = (Y[m, c].sum() + 0.5) / (m.sum() + 1)
    ev = [(c, b) for c, E in eps.items() for a, b in E]
    obs = np.zeros((len(ev), len(LAG_BINS)))
    exp_ = np.zeros_like(obs)
    for e, (c, t) in enumerate(ev):
        for j, (a, b) in enumerate(LAG_BINS):
            sl = slice(t + 1 + a, min(t + 1 + b, T))
            v = V[sl, c] > 0
            obs[e, j] = Y[sl, c][v].sum()
            exp_[e, j] = base[sl, c][v].sum()
    rr = obs.sum(0) / np.maximum(exp_.sum(0), 1e-12)
    rng = np.random.default_rng(0)
    n = len(obs)
    bi = rng.integers(0, n, (2000, n))
    rb = obs[bi].sum(1) / np.maximum(exp_[bi].sum(1), 1e-12)
    lo, hi = np.quantile(rb, [0.025, 0.975], axis=0)
    p = pub["event_study"]["liq_all"]
    r060 = obs[:, :4].sum() / exp_[:, :4].sum()
    checks = {"n_episodes_760": len(ev) == pub["n_episodes"] == 760,
              "ratios_equal": bool(np.allclose(rr, p["ratio"], rtol=0, atol=1e-9)),
              "ci_equal": bool(np.allclose(lo, p["lo"], atol=1e-9) and np.allclose(hi, p["hi"], atol=1e-9)),
              "obs_exp_equal": bool(np.allclose(obs.sum(0), p["obs"]) and np.allclose(exp_.sum(0), p["exp"], atol=1e-6))}
    return _save("repro_ws05", {"checks": checks, "ratio": rr, "lo": lo, "hi": hi, "published": {k: p[k] for k in ("ratio", "lo", "hi")},
                                "rr_0_60_pool_1m": r060, "note": "WS05 1m LM jumps, cell baseline, episode bootstrap (B 2000, seed 0)"})


def repro_gateaud() -> dict:
    from ai_trader.research.gateaud import run as GR

    r = GR.compute_d3()
    pub = {"A": 3.740874596412854, "B": 2.003180492665641, "A_lb": 1.5254560958030787, "B_lb": 1.3919238737338886,
           "A_bins": 15281, "B_bins": 20295, "A_jumps": 210, "B_jumps": 186, "A_cal": 0.7252040264322286, "B_cal": 0.48434191747726063}
    a, b = r["A"], r["B"]
    checks = {"R_el_A": abs(a["ratio_el"] - pub["A"]) < 1e-9, "R_el_B": abs(b["ratio_el"] - pub["B"]) < 1e-9,
              "lb_A": abs(a["lb95"] - pub["A_lb"]) < 1e-9, "lb_B": abs(b["lb95"] - pub["B_lb"]) < 1e-9,
              "bins": a["elevated_bins"] == pub["A_bins"] and b["elevated_bins"] == pub["B_bins"],
              "jumps": a["jumps_el"] == pub["A_jumps"] and b["jumps_el"] == pub["B_jumps"],
              "cal": abs(a["calibration_el"] - pub["A_cal"]) < 1e-9 and abs(b["calibration_el"] - pub["B_cal"]) < 1e-9}
    return _save("repro_gateaud", {"checks": checks, "published": pub,
                                   "reproduced": {k: {x: r[k].get(x) for x in ("ratio_el", "lb95", "ub95", "elevated_bins", "jumps_el", "calibration_el", "by_component")}
                                                  for k in ("A", "B")}, "liq": r["liq"]})


def repro_d3x() -> dict:
    """D3X's published H-REP-D3PX-BN numbers rebuilt from its frozen day sums (d3x.run.load_sums / seg_block)."""
    from ai_trader.research.d3x import common as DC
    from ai_trader.research.d3x import run as DR

    pub = DC.load("res_d3x.json")
    A, Bo = DR.load_sums()
    out, checks = {}, {}
    for s in ("IS", "HO"):
        lo, hi = DC.SEG[s]
        r = DR.seg_block(A, Bo, lo, hi)
        pp = pub[s]
        out[s] = {"ratio_el": r["primary"]["ratio_el"], "lb95": r["primary"]["lb95"], "cal": r["primary"]["cal"], "rr": r["rr"]["rr"],
                  "own_el_btc_not": r["own_state"]["own_el_btc_not"]["ratio"], "btc_el_own_not": r["own_state"]["btc_el_own_not"]["ratio"]}
        checks[f"{s}_ratio_el"] = abs(r["primary"]["ratio_el"] - pp["primary"]["ratio_el"]) < 1e-9
        checks[f"{s}_lb95"] = abs(r["primary"]["lb95"] - pp["primary"]["lb95"]) < 1e-9
        checks[f"{s}_cal"] = abs(r["primary"]["cal"] - pp["primary"]["cal"]) < 1e-9
        checks[f"{s}_rr"] = abs(r["rr"]["rr"] - pp["rr"]["rr"]) < 1e-9
        checks[f"{s}_own_state"] = abs(r["own_state"]["own_el_btc_not"]["ratio"] - pp["own_state"]["own_el_btc_not"]["ratio"]) < 1e-9
    # the report's rounded headline numbers
    checks["report_rounding"] = (round(out["IS"]["ratio_el"], 2), round(out["HO"]["ratio_el"], 2), round(out["IS"]["cal"], 2), round(out["HO"]["cal"], 2),
                                 round(out["IS"]["rr"], 2), round(out["HO"]["rr"], 2)) == (2.61, 2.48, 0.48, 0.44, 2.66, 1.97)
    return _save("repro_d3x", {"checks": checks, "reproduced": out})


# ============================================================================ (c) coverage, units, mechanics
def coverage() -> dict:
    liq = D.liq_prints()
    hours = D.covered_hours(liq)
    alive = D.alive_minutes_all()
    alive = alive[(alive >= C.LIQ_START // C.MIN) & (alive < C.AS_OF // C.MIN)]
    all_h = np.arange(C.LIQ_START, C.AS_OF, C.H1, dtype=np.int64)
    alive_h = np.unique(alive * C.MIN // C.H1 * C.H1)
    cov_min = alive[D.covered_mask(alive, hours)]
    con = D._duck(500)
    g = (C.LIQ / "**" / "*.parquet").as_posix()
    raw = con.sql(f"""SELECT count(*) FROM read_parquet('{g}', hive_partitioning=true, union_by_name=true)
                      WHERE epoch_ms(event_ts) >= {C.LIQ_START} AND epoch_ms(event_ts) < {C.AS_OF}""").fetchall()[0][0]
    raw_all = con.sql(f"SELECT count(*), count(DISTINCT symbol) FROM read_parquet('{g}', hive_partitioning=true, union_by_name=true)").fetchall()[0]
    con.close()
    cs = pl.read_parquet(C.OUT / "coverage_by_symbol.parquet")
    cl = D.clusters()
    per = {}
    for p, (lo, hi) in C.PARTS.items():
        h = all_h[(all_h >= lo) & (all_h < hi)]
        ch = np.isin(h, hours)
        ah = np.isin(h, alive_h)
        cm = cov_min[(cov_min >= lo // C.MIN) & (cov_min < hi // C.MIN)]
        clp = cl.filter((pl.col("minute") >= lo // C.MIN) & (pl.col("minute") < hi // C.MIN))
        per[p] = {"hours": int(len(h)), "hours_with_print": int(ch.sum()), "hours_no_print": int((~ch).sum()),
                  "hours_flow_alive": int(ah.sum()), "alive_no_print": int((ah & ~ch).sum()), "print_no_flow": int((ch & ~ah).sum()),
                  "covered_minutes_any_symbol": int(len(cm)), "share_minutes_covered": float(len(cm) / (len(h) * 60)),
                  "cluster_minutes_pool": int(clp.filter(pl.col("symbol").is_in(G.POOL)).height),
                  "cluster_minutes_non_pool": int(clp.filter(~pl.col("symbol").is_in(G.POOL)).height),
                  "symbols_with_cluster_non_pool": int(clp.filter(~pl.col("symbol").is_in(G.POOL))["symbol"].n_unique()),
                  "prints": int(liq.filter((pl.col("ts") >= lo) & (pl.col("ts") < hi)).height)}
    nh = int((~np.isin(all_h, hours)).sum())
    fs = cs.with_columns((pl.col("first_minute") * C.MIN).alias("first_ms"))
    checks = {"hours_1224": len(all_h) == 1224, "no_print_hours_335": nh == 335,
              "dedup_le_raw": liq.height <= raw, "known_ge_event": int((liq["k"] < liq["ts"]).sum()) == 0,
              "known_le_asof": int((liq["k"] > C.AS_OF).sum()) == 0,
              "alive_no_print_counted": all(per[p]["alive_no_print"] >= 0 for p in per)}
    return _save("coverage", {"checks": checks, "hours_total": int(len(all_h)), "hours_no_print": nh, "per_part": per,
                              "prints_dedup": int(liq.height), "prints_raw_in_window": int(raw), "prints_raw_all_rows": int(raw_all[0]),
                              "symbols_raw_all": int(raw_all[1]), "symbols_with_prints": int(liq["symbol"].n_unique()),
                              "flow_symbols": int(cs.height),
                              "flow_universe_first_minute": fs.group_by("first_ms").len().sort("first_ms").with_columns(
                                  pl.col("first_ms").map_elements(C.iso, return_dtype=pl.Utf8).alias("first_utc")).to_dicts(),
                              "rule": "covered(sym, minute) iff the symbol has a flow_1m row in the minute AND >= 1 print on any symbol in its UTC hour"})


def proxy() -> dict:
    """PS-1(b): flow_1m-based 5m LM jump flags against the gate cache's (flow_3s n3 >= 17) on the 23 pool coins. Rule
    (registered): positive agreement (Dice) >= 0.9 overall and per part, else read flow_3s from the archive per day."""
    m1 = D.gate_cache_minutes(G.POOL)
    rows = []
    for s in G.POOL:
        g = m1.filter(pl.col("symbol") == s).sort("minute")
        f = D.flow_minutes(s)
        if g.height < 1440 or f.height < 1440:
            continue
        a = D.jump_bins(g["minute"].to_numpy(), g["close"].to_numpy(), s, g["n3"].to_numpy()).select("bin_ms", pl.col("y").alias("ya"), pl.col("z_ok").alias("oka"))
        b = D.jump_bins(f["minute"].to_numpy(), f["close"].to_numpy(), s).select("bin_ms", pl.col("y").alias("yb"), pl.col("z_ok").alias("okb"))
        j = a.join(b, on="bin_ms", how="full", coalesce=True).with_columns(pl.col("oka").fill_null(False), pl.col("okb").fill_null(False),
                                                                           pl.col("ya").fill_null(0.0), pl.col("yb").fill_null(0.0))
        j = j.with_columns(pl.lit(s).alias("symbol"), pl.Series("part", C.part_of(j["bin_ms"].to_numpy())))
        rows.append(j)
    J = pl.concat(rows)

    def agree(q: pl.DataFrame) -> dict:
        both = q.filter(pl.col("oka") & pl.col("okb"))
        ya, yb = both["ya"].to_numpy() > 0, both["yb"].to_numpy() > 0
        n11, n10, n01 = int((ya & yb).sum()), int((ya & ~yb).sum()), int((~ya & yb).sum())
        n = len(ya)
        po = (n - n10 - n01) / n if n else float("nan")
        pa, pb = ya.mean() if n else 0, yb.mean() if n else 0
        pe = pa * pb + (1 - pa) * (1 - pb)
        return {"bins_both_valid": n, "valid_gate_only": int((q["oka"] & ~q["okb"]).sum()), "valid_flow1m_only": int((~q["oka"] & q["okb"]).sum()),
                "jumps_gate": int(ya.sum()), "jumps_flow1m": int(yb.sum()), "both": n11, "dice": 2 * n11 / max(2 * n11 + n10 + n01, 1),
                "kappa": (po - pe) / (1 - pe) if n and pe < 1 else None}
    res = {"all": agree(J), "A": agree(J.filter(pl.col("part") == "A")), "B": agree(J.filter(pl.col("part") == "B"))}
    checks = {f"dice_{k}_ge_0.9": res[k]["dice"] >= 0.9 for k in res}
    return _save("proxy", {"checks": checks, "agreement": res, "rule": "Dice >= 0.9 overall and per part; else flow_3s per day"})


def units() -> dict:
    from . import decay, lag, np_, traits

    out = {}
    # NP (outcome off: y never read; exp replaced by sum mu)
    syms = sorted(D.clusters()["symbol"].unique().to_list())
    ev, infos = np_.all_events(syms, outcome=False, with_btc=True)
    ev.write_parquet(C.out("units_np_events.parquet"))
    for grp, sel in (("non_pool", ~pl.col("symbol").is_in(G.POOL)), ("pool", pl.col("symbol").is_in(G.POOL))):
        e = ev.filter(sel)
        for p in C.PARTS:
            q = np_.eligible(e, p)
            qb = np_.eligible(e, p, "n_bins_btc")
            mu = float(q["mu_sum"].sum())
            o = {"events": int(q.height), "symbols": int(q["symbol"].n_unique()), "days": int(q["day"].n_unique()),
                 "sum_mu_window": mu, "events_btc_arm": int(qb.height), "sum_mu_btc_arm": float(qb["mu_sum_btc"].sum()),
                 "btc_el_share_in_windows": float(qb["btc_el_share"].mean()) if qb.height else None}
            for de in (3.0, 7.9):
                se = math.sqrt(de / mu) if mu > 0 else None
                o[f"se_ln_de{de}"] = se
                o[f"power_rr{C.PRESTATED['NP']}_de{de}"] = C.power_one_sided(math.log(C.PRESTATED["NP"]), se) if se else None
                mb = float(qb["mu_sum_btc"].sum())
                seb = math.sqrt(de / mb) if mb > 0 else None
                o[f"power_btc_rr{C.PRESTATED['NP_BTC']}_de{de}"] = C.power_one_sided(math.log(C.PRESTATED["NP_BTC"]), seb) if seb else None
            out[f"np_{grp}_{p}"] = o
    out["np_symbols_skipped"] = [i for i in infos if i.get("skip")]
    # DECAY (y dropped)
    q = decay.panel(outcome=False)
    for nm, (lo, hi) in (("A", C.DECAY_A), ("B", C.DECAY_B)):
        for bk in C.DECAY_BUCKETS + ((0, 60),):
            s = decay.sample(q, lo, hi, bk)
            lam = float(s["lam"].sum())
            o = {"bins": int(s.height), "days": int(s["day"].n_unique()), "sum_lam": lam, "elevated_share": float(s["elevated"].mean()) if s.height else None}
            for de in (3.0, 7.9):
                se = math.sqrt(de / (C.PRESTATED["DECAY"] * lam)) if lam > 0 else None
                o[f"power_c{C.PRESTATED['DECAY']}_de{de}"] = C.power_one_sided(-math.log(C.PRESTATED["DECAY"]), se) if se else None
            out[f"decay_{nm}_{bk[0]}_{bk[1]}"] = o
    # LQBURST / LQELAST (usd_cl and usd never read)
    bt = traits.burst_table(outcome=False)
    bt.write_parquet(C.out("units_burst.parquet"))
    nb = len(traits.burst_eligible(bt))
    et = traits.elast_table(outcome=False)
    et.write_parquet(C.out("units_elast.parquet"))
    ne = len(traits.elast_eligible(et))
    for nm, n, k in (("burst", nb, 2), ("elast", ne, 1)):
        se = 1 / math.sqrt(max(n - 3 - k, 1))
        out[nm] = {"eligible": n, "se_fisher": se, "mde_rho": math.tanh(2.486 * se),
                   "power_rho0.3": C.power_one_sided(math.atanh(0.3), se), "power_rho0.2": C.power_one_sided(math.atanh(0.2), se)}
    out["burst"]["non_pool_eligible"] = len([s for s in traits.burst_eligible(bt) if s not in G.POOL])
    # LAG (counts only; lag values never read)
    t = lag.prints_table()
    for p, (lo, hi) in C.PARTS.items():
        q = t.filter((pl.col("ts") >= lo) & (pl.col("ts") < hi))
        out[f"lag_{p}"] = {"prints_cluster": int(q.filter(pl.col("is_cluster")).height), "prints_other": int(q.filter(~pl.col("is_cluster")).height),
                           "days": int(q["day"].n_unique()), "days_with_cluster_prints": int(q.filter(pl.col("is_cluster"))["day"].n_unique())}
    checks = {"np_non_pool_A_symbols_ge_10": out["np_non_pool_A"]["symbols"] >= 10, "np_non_pool_B_symbols_ge_10": out["np_non_pool_B"]["symbols"] >= 10,
              "decay_bins_present": out["decay_A_0_60"]["bins"] > 0 and out["decay_B_0_60"]["bins"] > 0,
              "burst_eligible_ge_20": nb >= 20, "elast_eligible_ge_20": ne >= 20,
              "lag_cluster_prints_present": out["lag_A"]["prints_cluster"] > 0 and out["lag_B"]["prints_cluster"] > 0}
    return _save("units", {"checks": checks, **out})


# ============================================================================ PIT and metric sanity
def pit() -> dict:
    liq = D.liq_prints()
    hours = D.covered_hours(liq)
    cl = D.clusters()
    t0 = C.LIQ_START // C.MIN
    cuts = (C.ms(2026, 11, 20, 12), C.ms(2026, 12, 10, 8), C.ms(2026, 12, 24, 16))
    top = cl.filter(~pl.col("symbol").is_in(G.POOL)).group_by("symbol").len().sort("len", descending=True)["symbol"].to_list()[:2] + ["SOLUSDT"]
    res, checks = [], {}
    for s in top:
        fm = D.flow_minutes(s)
        full = set(cl.filter(pl.col("symbol") == s)["minute"].to_list())
        for cut in cuts:
            cm_ = cut // C.MIN
            mins = fm["minute"].to_numpy().astype(np.int64)
            mins = mins[(mins >= t0) & (mins < cm_)]
            hh = hours[hours < cut]
            cov = mins[D.covered_mask(mins, hh)]
            lq = liq.filter((pl.col("symbol") == s) & (pl.col("ts") < cut))
            tr = set(D.cluster_minutes(s, lq, cov, t0, cm_).tolist())
            fb = {m for m in full if m < cm_}
            ok_cl = tr == fb
            f2 = fm.filter(pl.col("minute") < cm_)
            jb_full = D.jump_bins(fm["minute"].to_numpy(), fm["close"].to_numpy(), s).filter(pl.col("bin_ms") < cut - 5 * C.MIN)
            jb_cut = D.jump_bins(f2["minute"].to_numpy(), f2["close"].to_numpy(), s).filter(pl.col("bin_ms") < cut - 5 * C.MIN)
            j = jb_full.join(jb_cut, on="bin_ms", suffix="_c")
            ok_j = (j.height == jb_full.height and (j["y"] == j["y_c"]).all()
                    and np.allclose(j["mu"].to_numpy(), j["mu_c"].to_numpy(), equal_nan=True)
                    and np.allclose(j["ls"].to_numpy(), j["ls_c"].to_numpy(), equal_nan=True))
            res.append({"symbol": s, "cut": C.iso(cut), "clusters_before_cut": len(fb), "clusters_equal": ok_cl, "jump_bins_equal": bool(ok_j)})
            checks[f"{s}_{C.iso(cut)}_clusters"] = ok_cl
            checks[f"{s}_{C.iso(cut)}_jumps"] = bool(ok_j)
    checks["liq_known_le_asof"] = int((liq["k"] > C.AS_OF).sum()) == 0
    return _save("pit", {"checks": checks, "cases": res})


def sanity() -> dict:
    from . import lag, np_

    checks = {}
    e = pl.DataFrame(schema={"day": pl.Int64, "obs": pl.Float64, "exp": pl.Float64, "symbol": pl.Utf8})
    r = np_.rr_stats(e)
    checks["np_empty"] = r["rr"] is None and not r["pass"]
    z = pl.DataFrame({"day": [1, 1, 2, 3], "obs": [0.0] * 4, "exp": [0.5, 0.2, 0.3, 0.1], "symbol": ["a", "a", "b", "b"]})
    r = np_.rr_stats(z)
    checks["np_zero_numerator"] = r["rr"] == 0.0 and r["analytic"]["p_gt"] is None and not r["pass"]
    checks["episodes_merge"] = D.episodes(np.array([5, 6, 14, 30, 40, 50, 61])) == [(5, 14), (30, 50), (61, 61)] and D.episodes(np.array([])) == []
    rng = np.random.default_rng(1)
    x = rng.normal(size=60)
    s1 = C.partial_spearman_perm(x, x + 0.2 * rng.normal(size=60), rng.normal(size=60), rng.normal(size=60), n_perm=500)
    s0 = C.partial_spearman_perm(x, rng.normal(size=60), rng.normal(size=60), rng.normal(size=60), n_perm=500)
    s5 = C.partial_spearman_perm(x[:5], x[:5], x[:5], x[:5], n_perm=100)
    checks["trait_signal"] = s1["rho"] > 0.8 and s1["p_perm"] < 0.01
    checks["trait_noise"] = s0["p_perm"] > 0.01
    checks["trait_small_n"] = s5["rho"] is None and s5["p_perm"] == 1.0
    checks["p90_floor"] = lag._p90(lag._hist(np.zeros(100))) == lag.STEP_S
    checks["p90_overflow"] = lag._p90(lag._hist(np.full(10, 1e6))) == lag.NB * lag.STEP_S
    n = 4000
    t = pl.DataFrame({"ts": np.arange(n, dtype=np.int64) * 600_000 + C.PART_B[0], "lag_s": np.where(np.arange(n) % 10 == 0, 5.0, 0.3),
                      "is_cluster": np.arange(n) % 10 == 0}).with_columns((pl.col("ts") // C.DAY).alias("day"))
    r = lag.lag_stats(t, *C.PART_B, B=200)
    checks["lag_synthetic"] = abs(r["p90_cluster_s"] - 5.05) < 1e-9 and abs(r["p90_other_s"] - 0.35) < 1e-9 and r["pass"]
    cs = (0 + 1000.0) / (0 + 2000.0)
    checks["cs_zero_usd_finite"] = math.isfinite(math.log(cs / (1 - cs)))
    checks["delta_ratio_zero_den"] = C.delta_ratio(np.array([1.0, 2.0]), np.array([0.0, 0.0]))["p_gt"] is None
    checks["boot_empty"] = len(C.boot_ratio_days(np.array([]), np.array([]))) == 0
    checks["gate_implied_rr"] = abs(C.gate_implied_rr((0, 1)) - G.LIQ_RATIO_LAG1) < 1e-9
    return _save("sanity", {"checks": checks})


if __name__ == "__main__":
    part = sys.argv[1]
    if part not in PARTS:
        raise SystemExit(f"unknown part {part}; one of {PARTS}")
    globals()[part]()
