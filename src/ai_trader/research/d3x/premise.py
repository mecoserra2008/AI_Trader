"""D3X premise step D-D3X-P and reproductions D-D3X-0 (charter v3 PS-1 / RB-1). Counts, mechanics, comparators and
reproductions only: no statistic of a D3X target is computed (no alt jump is counted in any bin; the jump column is dropped
before anything is aggregated).

    G=".venv/Scripts/python.exe scripts/ops/governor.py run --mb 1200 --slots light --threads 1 --name d3x_premise --"
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.d3x.premise repro proxy btc liq pilot pit

Each part writes data/research/d3x/premise_<part>.json = {"checks": {...}, "all_pass": bool, "counts": {...}}.
"""

from __future__ import annotations

import json
import re
import sys
import time

import numpy as np
import polars as pl

from ai_trader.live import gates as G
from ai_trader.research.d3x import common as C
from ai_trader.research.d3x import core as K
from ai_trader.research.repl2 import common as R2
from ai_trader.research.repl2 import d3bn

RNG = np.random.default_rng(C.SEED)


def _save(part: str, checks: dict, counts: dict) -> dict:
    r = {"part": part, "checks": {k: bool(v) for k, v in checks.items()}, "all_pass": bool(all(checks.values())), "counts": counts}
    C.save(f"premise_{part}.json", r)
    return r


# ============================================================================ (b) reproductions: REPL-2 and GATEAUD numbers
def part_repro() -> dict:
    checks, counts = {}, {}
    # REPL-2's published H-REP-D3SE-BN / -CAL numbers from its frozen day sums with d3bn.seg_stats
    agg = pl.read_parquet(R2.OUT / "d3_agg.parquet")
    pub = json.loads((R2.OUT / "res_d3.json").read_text(encoding="utf-8"))
    keys = ("ratio_el", "lb95", "ub95", "p_le1", "jumps_el", "elevated_bins", "cal", "cal_ub95", "ratio_non_el")
    diff = {}
    for s, (lo, hi) in (("IS", R2.D3_IS), ("HO", R2.D3_HO)):
        r = d3bn.seg_stats(agg, lo, hi)
        for k in keys:
            diff[f"{s}.{k}"] = abs(float(r[k]) - float(pub[s][k]))
        counts[f"repl2_{s}"] = {k: r[k] for k in keys}
    counts["repl2_max_abs_diff"] = max(diff.values())
    checks["repl2_published_exact"] = max(diff.values()) <= 1e-12
    # the coin pass's builder rebuilds REPL-2's day sums for two coins from raw klines (code and filler rule unchanged)
    rel = K.releases()
    eq = []
    for sym in ("ETHUSDT", "HYPEUSDT"):
        m1, _ = R2.read_klines(sym)
        p = d3bn.build(m1, rel, R2.D3_IS[0], R2.D3_HO[1], sym)
        mine = d3bn.day_agg(p, sym).sort("day", "elevated", "rel_on")
        ref = agg.filter(pl.col("symbol") == sym).sort("day", "elevated", "rel_on")
        ok = mine.height == ref.height and all(np.allclose(mine[c].to_numpy(), ref[c].to_numpy(), rtol=0, atol=1e-9) for c in ("n", "y", "mu", "lam"))
        eq.append(bool(ok))
        counts[f"rebuild_{sym}_rows"] = [mine.height, ref.height]
        del m1, p
    checks["repl2_day_sums_rebuilt"] = all(eq)
    # GATEAUD's published H-AUD-D3 (Bybit pool, liquidation term on) with gateaud.d3.panel / part_stats on the gate cache
    from ai_trader.research.gateaud import d3 as GD

    gpub = json.loads((C.ROOT / "data" / "research" / "gateaud" / "res_d3.json").read_text(encoding="utf-8"))
    m1 = GD.read_cache(hi_ms=C.ms(2026, 12, 29))
    lo, hi = int(m1["minute"].min()) * C.MIN, (int(m1["minute"].max()) + 1) * C.MIN
    liq, _ = GD.read_liq(lo - 31 * C.H1, hi, G.POOL)
    p = GD.panel(m1, liq, rel, G.POOL)
    gd = {}
    for part in ("A", "B"):
        r = GD.part_stats(p, *gpub[part]["window"])
        for k in ("ratio_el", "lb95", "ub95", "jumps_el", "calibration_el"):
            gd[f"{part}.{k}"] = abs(float(r[k]) - float(gpub[part][k]))
        counts[f"gateaud_{part}"] = {k: r[k] for k in ("ratio_el", "lb95", "ub95", "jumps_el", "elevated_bins")}
    counts["gateaud_max_abs_diff"] = max(gd.values())
    checks["gateaud_published_exact"] = max(gd.values()) <= 1e-9
    return _save("repro", checks, counts)


# ============================================================================ (a) comparator: the live fallback / proxy path
class _CacheFlow:
    """Stand-in for gates.FlowCache that serves the gate's own 1m cache (complete days) point in time; never writes."""

    def __init__(self, m1: pl.DataFrame):
        self.m1 = m1

    def minutes(self, as_of: int) -> pl.DataFrame:
        lo = (as_of // G.D_MS - G.HISTORY_DAYS) * G.D_MS
        return self.m1.filter((pl.col("minute") * G.M_MS >= lo) & (pl.col("minute") * G.M_MS < as_of))


def part_proxy() -> dict:
    """gates.jump_states (live code) at >= 3 historical minutes on the gate cache + lake liquidations: every proxy entry's
    release + self components equal BTC's own entry's, and equal the D3X BTC builder (d3bn.build, liquidation term 0) on
    the same cache minutes. Plus the Rust fallback and the live gates.json (one current snapshot)."""
    from ai_trader.research.gateaud import d3 as GD

    checks, counts = {}, {"dates": []}
    src = (C.ROOT / "crates" / "at-risk" / "src" / "live.rs").read_text(encoding="utf-8")
    checks["rust_fallback_symbol_btc"] = bool(re.search(r'pub const GATE_FALLBACK_SYMBOL: &str = "BTCUSDT";', src))
    checks["rust_fallback_branch"] = "None => (GATE_FALLBACK_SYMBOL, f.jump.get(GATE_FALLBACK_SYMBOL))" in src
    checks["gates_proxy_is_btc"] = G.PROXY == "BTCUSDT"
    m1 = GD.read_cache(hi_ms=C.ms(2026, 12, 29))
    flow = _CacheFlow(m1)
    rel = K.releases()
    btc_m = m1.filter(pl.col("symbol") == G.PROXY).sort("minute").select("minute", "close", (pl.col("n3") >= 17).alias("valid"))
    lo, hi = int(btc_m["minute"].min()) * C.MIN, (int(btc_m["minute"].max()) + 1) * C.MIN
    mine = d3bn.build(btc_m, rel, lo, hi, G.PROXY, window_days=None)
    lc = G.LiqCache()
    n_cmp, n_ok, n_mine_ok = 0, 0, 0
    for t in (C.ms(2026, 11, 20, 14) + 7 * C.MIN, C.ms(2026, 12, 5, 16) + 23 * C.MIN, C.ms(2026, 12, 20, 13) + 41 * C.MIN,
              C.ms(2026, 12, 27, 9) + 2 * C.MIN):
        rl = G.known_releases(G.load_events(), t)["release_ms"].to_numpy().astype(np.int64)
        js = G.jump_states(t, list(G.POOL), rl, flow, lc.read)
        b = js.get(G.PROXY, {})
        bc = b.get("components") or {}
        prox = {s: j for s, j in js.items() if str(j.get("source", "")).startswith("proxy:")}
        rows = []
        bb = mine.filter(pl.col("bin_ms") == t // G.B_MS * G.B_MS)
        mine_v = float(bb["rel"][0] + bb["self_rel"][0]) if bb.height else None
        mine_ok = mine_v is not None and bc and abs(mine_v - (bc["release"] + bc["self"])) <= 1e-4
        n_mine_ok += int(bool(mine_ok))
        for s, j in prox.items():
            c = j.get("components") or {}
            ok = bool(c and bc and abs((c["release"] + c["self"]) - (bc["release"] + bc["self"])) <= 1e-9 and j["baseline"] == b["baseline"])
            rows.append({"symbol": s, "ratio": j["ratio"], "liq": c.get("liq"), "ok": ok})
            n_cmp += 1
            n_ok += int(ok)
        counts["dates"].append({"t": C.iso(t), "btc": {"ratio": b.get("ratio"), "components": bc}, "builder_release_plus_self": mine_v,
                                "builder_equals_btc_entry": bool(mine_ok), "proxy_entries": len(prox), "proxies": rows[:12]})
    checks["proxy_entries_on_3_dates"] = sum(1 for d in counts["dates"] if d["proxy_entries"] >= 3) >= 3
    checks["proxy_release_self_equal_btc"] = n_cmp > 0 and n_ok == n_cmp
    checks["builder_equals_btc_entry"] = n_mine_ok == len(counts["dates"])
    counts["compared"] = {"proxy_entries": n_cmp, "equal": n_ok}
    # the live file (one current snapshot): every proxy entry carries BTC's release + self and BTC's baseline
    g = json.loads((C.ROOT / "data" / "live" / "gates.json").read_text(encoding="utf-8"))
    bj = g["jump"].get(G.PROXY, {})
    bc = bj.get("components") or {}
    live = [s for s, j in g["jump"].items() if str(j.get("source", "")).startswith("proxy:")]
    lok = [s for s in live if (g["jump"][s].get("components") and bc and abs((g["jump"][s]["components"]["release"] + g["jump"][s]["components"]["self"])
                                                                            - (bc["release"] + bc["self"])) <= 1e-9)]
    counts["live_gates_json"] = {"written_utc": g.get("written_utc"), "fallback_symbol": g.get("jump_model", {}).get("fallback_symbol"),
                                 "proxy_entries": len(live), "equal": len(lok), "own_entries": sum(1 for j in g["jump"].values() if j.get("source") == "own")}
    checks["live_gates_json_proxies_equal_btc"] = len(live) > 0 and len(lok) == len(live)
    return _save("proxy", checks, counts)


# ============================================================================ (b) BTC state: Binance vs the Bybit cache; counts
def part_btc() -> dict:
    from ai_trader.research.gateaud import d3 as GD

    checks, counts = {}, {}
    rel = K.releases()
    t0 = time.time()
    btc = K.btc_state(rel)
    btc.write_parquet(C.out("btc_state.parquet"))
    counts["build_seconds"] = round(time.time() - t0, 1)
    for nm, (lo, hi) in (("IS", C.SEG["IS"]), ("HO", C.SEG["HO"]), ("R21", C.R21)):
        q = btc.filter((pl.col("bin_ms") >= lo) & (pl.col("bin_ms") < hi))
        okq = q.filter(pl.col("b_ok"))
        e = okq.sort("bin_ms")["b_ratio"].to_numpy() >= K.THR
        counts[nm] = {"bins": q.height, "ok_bins": okq.height, "ok_share": okq.height / max(q.height, 1), "elevated_bins": int(e.sum()),
                      "elevated_share": float(e.mean()) if len(e) else None, "episodes": int(((e[1:]) & (~e[:-1])).sum() + (e[0] if len(e) else 0)),
                      "release_elevated": int(okq.filter((pl.col("b_ratio") >= K.THR) & (pl.col("b_rel") > 1))["bin_ms"].len())}
    checks["btc_ok_share_high"] = all(counts[s]["ok_share"] > 0.95 for s in ("IS", "HO"))
    # Binance BTC state vs the Bybit cache BTC state on 2026-11-07 .. 12-19 (both series started 11-07, liquidation term 0)
    m1 = GD.read_cache(hi_ms=C.BN_END)
    cb = m1.filter(pl.col("symbol") == G.PROXY).sort("minute").select("minute", "close", (pl.col("n3") >= 17).alias("valid"))
    lo, hi = int(cb["minute"].min()) * C.MIN, C.BN_END
    by = d3bn.build(cb, rel, lo, hi, G.PROXY, window_days=None)
    bk, _ = R2.read_klines(G.PROXY, lo_ms=lo)
    bn = d3bn.build(bk, rel, lo, hi, G.PROXY, window_days=None)
    j = by.join(bn, on="bin_ms", suffix="_bn").filter(pl.col("ok") & pl.col("ok_bn") & (pl.col("bin_ms") >= lo + 2 * C.DAY))
    a, b = j["elevated"].to_numpy(), j["elevated_bn"].to_numpy()
    po = float(np.mean(a == b))
    pe = float(a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean()))
    counts["overlap_btc"] = {"bins": j.height, "agree": po, "kappa": (po - pe) / (1 - pe) if pe < 1 else None, "share_bybit": float(a.mean()),
                             "share_binance": float(b.mean())}
    checks["overlap_btc_kappa_ge_0_6"] = counts["overlap_btc"]["kappa"] is not None and counts["overlap_btc"]["kappa"] >= 0.6
    return _save("btc", checks, counts)


# ============================================================================ (c) universe, coverage, liquidity terciles, kline timing
def part_liq() -> dict:
    checks, counts = {}, {}
    uni = C.universe()
    counts["universe"] = len(uni)
    qvs, cov = [], []
    off_grid = dup = 0
    import gc

    for s in uni:
        d = R2.read_raw(s)
        ts = d["ts"].to_numpy()
        off_grid += int(np.sum(ts % C.MIN != 0))
        dup += int(len(ts) - len(np.unique(ts)))
        mask, cnt = R2.filler_mask(ts, d["open"].to_numpy(), d["high"].to_numpy(), d["low"].to_numpy(), d["close"].to_numpy(),
                                   d["volume"].to_numpy(), d["n_trades"].to_numpy(), d["quote_vol"].to_numpy())
        d = d.filter(~pl.Series(mask)).select("ts", "quote_vol", "n_trades")
        del mask, ts
        cov.append({"symbol": s, "first": C.iso(int(d["ts"].min())) if d.height else None, "last": C.iso(int(d["ts"].max())) if d.height else None,
                    "rows": d.height, "valid_rows": int((d["n_trades"] > 0).sum()), "filler_rows": cnt.get("filler_rows", 0)})
        qvs.append(d.select(pl.from_epoch("ts", time_unit="ms").dt.strftime("%Y-%m").alias("month"), pl.col("quote_vol").cast(pl.Float64))
                   .group_by("month").agg(pl.col("quote_vol").sum().alias("qv")).with_columns(pl.lit(s).alias("symbol")).select("symbol", "month", "qv"))
        del d
        gc.collect()
    qv = pl.concat(qvs)
    qv.write_parquet(C.out("monthly_qv.parquet"))
    tc = K.terciles(qv)
    tc.write_parquet(C.out("terciles.parquet"))
    counts["coverage"] = cov
    counts["listed_by_year"] = {str(y): sum(1 for c in cov if c["first"] and c["first"][:4] == str(y)) for y in range(2019, 2027)}
    counts["ending_before_2026_12_19"] = [c["symbol"] for c in cov if c["last"] and c["last"] < "2026-12-19"]
    counts["filler_rows_total"] = int(sum(c["filler_rows"] for c in cov))
    counts["tercile_months"] = tc["month"].n_unique()
    counts["tercile_sizes_2026_06"] = tc.filter(pl.col("month") == "2026-06").group_by("terc").len().sort("terc").to_dicts()
    checks["no_off_grid_or_dup"] = off_grid == 0 and dup == 0
    checks["tercile_uses_previous_month"] = bool((tc["rank_month"] < tc["month"]).all())
    checks["universe_160"] = len(uni) == 160
    return _save("liq", checks, counts)


# ============================================================================ (c, e) pilot: state-only counts and power
def part_pilot(step: int = 10) -> dict:
    """Every 10th universe coin: BTC-elevated ok bins, sum mu and sum lam per segment and tercile (the jump column is
    dropped inside core.coin_bins before any aggregation), and the seconds per coin."""
    btc = pl.read_parquet(C.OUT / "btc_state.parquet")
    tc = pl.read_parquet(C.OUT / "terciles.parquet")
    rel = K.releases()
    uni = C.universe()
    pick = uni[::step]
    rows, secs = [], []
    for s in pick:
        t0 = time.time()
        p = K.coin_bins(s, btc, rel, tc, outcome=False)
        assert "y" not in p.columns
        a, b = K.day_sums(p, s)
        secs.append(time.time() - t0)
        for nm, (lo, hi) in (("IS", C.SEG["IS"]), ("HO", C.SEG["HO"])):
            q = a.filter((pl.col("day") >= lo) & (pl.col("day") < hi))
            qb = b.filter((pl.col("day") >= lo) & (pl.col("day") < hi))
            el = q.filter(pl.col("el_b"))
            rows.append({"symbol": s, "seg": nm, "ok_bins": int(q["n"].sum()), "el_b_bins": int(el["n"].sum()), "sum_mu_el": float(el["mu"].sum()),
                         "sum_mu_ne": float(q.filter(~pl.col("el_b"))["mu"].sum()), "sum_lam_el": float(el["lam_b"].sum()),
                         "sum_mu_el_bottom": float(el.filter(pl.col("terc") == 0)["mu"].sum()),
                         "el_own_bins": int(qb.filter(pl.col("el_own"))["n"].sum()),
                         "both_el_bins": int(qb.filter(pl.col("el_own") & pl.col("el_b"))["n"].sum()), "days": int(q["day"].n_unique())})
        C.log(s, round(secs[-1], 1))
        del p, a, b
    df = pl.DataFrame(rows)
    scale = len(uni) / len(pick)
    counts = {"coins": pick, "seconds_per_coin": float(np.mean(secs)), "scale_to_universe": scale}
    for nm in ("IS", "HO"):
        q = df.filter(pl.col("seg") == nm)
        mu_el = float(q["sum_mu_el"].sum()) * scale
        mu_ne = float(q["sum_mu_ne"].sum()) * scale
        mu_bot = float(q["sum_mu_el_bottom"].sum()) * scale
        res = {"ok_bins": int(q["ok_bins"].sum() * scale), "el_b_share": float(q["el_b_bins"].sum() / max(q["ok_bins"].sum(), 1)),
               "own_el_share": float(q["el_own_bins"].sum() / max(q["ok_bins"].sum(), 1)),
               "own_el_given_btc_el": float(q["both_el_bins"].sum() / max(q["el_b_bins"].sum(), 1)),
               "expected_jumps_el_at_R1": mu_el, "expected_jumps_ne_at_R1": mu_ne, "expected_jumps_el_bottom_at_R1": mu_bot,
               "sum_lam_el": float(q["sum_lam_el"].sum()) * scale}
        pw = {}
        from scipy.stats import norm

        for deff in (3.0, 7.9):
            se_r = deff / np.sqrt(max(mu_el * C.PRESTATED["R_el"], 1e-9))
            se_bot = deff / np.sqrt(max(mu_bot * C.PRESTATED["LIQ"], 1e-9))
            se_rr = deff * np.sqrt(1 / max(mu_el * C.PRESTATED["RR"], 1e-9) + 1 / max(mu_ne, 1e-9))
            se_c = deff / np.sqrt(max(res["sum_lam_el"] * C.PRESTATED["CAL"], 1e-9))
            pw[str(deff)] = {"se_ln_R": se_r, "power_R": float(norm.cdf((np.log(C.PRESTATED["R_el"]) - np.log(G.THRESHOLD)) / se_r)
                                                                  * norm.cdf(np.log(C.PRESTATED["R_el"]) / se_r - 1.645)),
                             "se_ln_LIQ": se_bot, "power_LIQ": float(norm.cdf((np.log(C.PRESTATED["LIQ"]) - np.log(G.THRESHOLD)) / se_bot)
                                                                      * norm.cdf(np.log(C.PRESTATED["LIQ"]) / se_bot - 1.645)),
                             "se_ln_RR": se_rr, "power_RR": float(norm.cdf(np.log(C.PRESTATED["RR"]) / se_rr - 1.645)),
                             "se_ln_CAL": se_c, "power_CAL": float(norm.cdf(-np.log(C.PRESTATED["CAL"]) / se_c - 1.645))}
        res["power"] = pw
        counts[nm] = res
    counts["per_coin"] = rows
    checks = {"pilot_ran": len(rows) == 2 * len(pick), "denominators_far_from_zero": all(counts[s]["expected_jumps_el_at_R1"] > 100 for s in ("IS", "HO"))}
    return _save("pilot", checks, counts)


# ============================================================================ PIT and timing checks (>= 10 per source)
def part_pit(k: int = 12) -> dict:
    from ai_trader.research.readaud import common as RC

    checks, counts = {}, {}
    uni = C.universe()
    rel = K.releases()
    # releases: every schedule known at or before the release
    ev = G.load_events()
    used = ev.filter((pl.col("release_ms") >= C.SERIES_LO) & (pl.col("release_ms") < C.BN_END) & pl.col("release_ms").is_in(rel.tolist()))
    counts["releases"] = {"used": used.height, "known_after_release_in_used": int((used["known_ms"] > used["release_ms"]).sum()),
                          "dropped_known_after_release_all": int(ev.filter(pl.col("known_ms") > pl.col("release_ms")).height),
                          "in_IS": int(((rel >= C.SEG["IS"][0]) & (rel < C.SEG["IS"][1])).sum()), "in_HO": int(((rel >= C.SEG["HO"][0]) & (rel < C.SEG["HO"][1])).sum())}
    checks["releases_known_before"] = used.height >= 10 and counts["releases"]["known_after_release_in_used"] == 0
    # bn1h hourly close = the hour's last 1m kline close (12 random non-pool perp-hours; REPL-2's check on new coins)
    rows = []
    cands = [u for u in uni if (R2.BN1H / f"{u}.parquet").is_file()]
    for s in RNG.permutation(cands):
        if len(rows) == k:
            break
        h = pl.read_parquet(R2.BN1H / f"{s}.parquet", columns=["ts", "close"]).filter(pl.col("ts") < C.ms(2026, 12, 1))
        if h.height < 24 * 200 + 48:
            continue
        t0 = int(h["ts"][int(RNG.integers(24 * 200, h.height - 24))])
        m1, _ = R2.read_klines(str(s), lo_ms=t0, hi_ms=t0 + C.H1)
        last = m1.filter(pl.col("minute") == (t0 + 59 * C.MIN) // C.MIN)
        c1 = float(h.filter(pl.col("ts") == t0)["close"][0])
        rows.append(bool(last.height == 1 and abs(float(last["close"][0]) - c1) <= 1e-9 * max(1.0, c1)))
    counts["bn1h_close_eq_last_1m"] = {"checked": len(rows), "ok": int(sum(rows))}
    checks["bn1h_close_eq_last_1m"] = len(rows) >= 10 and all(rows)
    # close-time convention vs Bybit lake 1h last bars (non-pool coins on both venues): the Binance close of minute hh:59
    # (shift 0) is closest to Bybit's hh close, against minutes hh:58 and hh+1:00
    bars = RC.lake_bars("last", None, RC.utc(2026, 11, 1), as_of=RC.utc(2026, 12, 29, 7), end=RC.utc(2026, 12, 19))
    both = sorted(set(bars["symbol"].unique().to_list()) & set(uni))
    sh = []
    for s in RNG.choice(both, min(k, len(both)), replace=False):
        b = bars.filter(pl.col("symbol") == s)
        m1, _ = R2.read_klines(str(s), lo_ms=C.ms(2026, 11, 1), hi_ms=C.ms(2026, 12, 19))
        mm = dict(zip(m1["minute"].to_list(), m1["close"].to_list(), strict=True))
        e = b["event_ts"].dt.epoch("ms").to_numpy()
        cl = b["close"].to_numpy()
        med = {}
        for shift in (-1, 0, 1):
            dd = [abs(np.log(mm[(t + C.H1) // C.MIN - 1 + shift] / c)) for t, c in zip(e, cl, strict=True) if ((t + C.H1) // C.MIN - 1 + shift) in mm]
            med[shift] = float(np.median(dd)) if dd else float("inf")
        sh.append({"symbol": str(s), "best_shift": min(med, key=med.get), "median_absdiff": med})
    counts["close_convention"] = sh
    checks["close_convention_shift0"] = len(sh) >= 10 and all(x["best_shift"] == 0 for x in sh)
    # point in time: the state and baseline at bin b are unchanged when every minute after b's first minute is removed
    btc_full = pl.read_parquet(C.OUT / "btc_state.parquet")
    bm, _ = R2.read_klines(G.PROXY)
    okb = btc_full.filter(pl.col("b_ok") & (pl.col("bin_ms") >= C.ms(2021, 6, 1)))["bin_ms"].to_numpy()
    rows = []
    for b in RNG.choice(okb, k, replace=False):
        b = int(b)
        tr = bm.filter(pl.col("minute") <= b // C.MIN)
        d0 = b // C.DAY * C.DAY
        p = d3bn.build(tr, rel, d0, d0 + C.DAY, G.PROXY).filter(pl.col("bin_ms") == b)
        f = btc_full.filter(pl.col("bin_ms") == b)
        rows.append(bool(p.height == 1 and abs(float(p["ratio"][0]) - float(f["b_ratio"][0])) <= 1e-9 * max(1.0, float(f["b_ratio"][0]))
                         and abs(float(p["mu"][0]) - float(f["b_mu"][0])) <= 1e-12 * max(1.0, float(f["b_mu"][0]))))
    counts["btc_state_truncation"] = {"checked": len(rows), "ok": int(sum(rows))}
    checks["btc_state_truncation"] = len(rows) >= 10 and all(rows)
    del bm
    rows = []
    for s in RNG.choice(uni, k, replace=False):
        m1, _ = R2.read_klines(str(s))
        if m1.height < 288 * 30:
            continue
        mn = m1["minute"].to_numpy()
        lo_ok = int(mn[0]) * C.MIN + 30 * C.DAY
        cand = mn[(mn * C.MIN >= lo_ok) & (mn * C.MIN < C.BN_END - C.DAY) & (mn % 5 == 0)]
        b = int(RNG.choice(cand)) * C.MIN
        d0 = b // C.DAY * C.DAY
        full = d3bn.build(m1, rel, d0, d0 + C.DAY, str(s)).filter(pl.col("bin_ms") == b)
        tr = d3bn.build(m1.filter(pl.col("minute") <= b // C.MIN), rel, d0, d0 + C.DAY, str(s)).filter(pl.col("bin_ms") == b)
        rows.append(bool(full.height == 1 and tr.height == 1 and np.isfinite(full["mu"][0])
                         and abs(float(tr["mu"][0]) - float(full["mu"][0])) <= 1e-12 * max(1.0, float(full["mu"][0]))
                         and abs(float(tr["ratio"][0]) - float(full["ratio"][0])) <= 1e-9 * max(1.0, float(full["ratio"][0]))))
        del m1
    counts["coin_baseline_truncation"] = {"checked": len(rows), "ok": int(sum(rows))}
    checks["coin_baseline_truncation"] = len(rows) >= 10 and all(rows)
    # metric sanity: an empty BTC-elevated set gives no ratio and no pass; analytic helpers on degenerate input
    e = d3bn.seg_stats(pl.DataFrame(schema={"day": pl.Int64, "elevated": pl.Boolean, "rel_on": pl.Boolean, "n": pl.UInt32, "y": pl.Float64,
                                            "mu": pl.Float64, "lam": pl.Float64, "symbol": pl.Utf8}), 0, 1)
    checks["empty_sample_safe"] = e["ratio_el"] is None and e["pass"] is False and C.delta_ratio(np.zeros(3), np.ones(3))["z"] is None
    return _save("pit", checks, counts)


PARTS = {"repro": part_repro, "proxy": part_proxy, "btc": part_btc, "liq": part_liq, "pilot": part_pilot, "pit": part_pit}


def gate(parts=tuple(PARTS)) -> None:
    """RB-1: refuse unless every premise part exists with all checks passed."""
    for p in parts:
        f = C.OUT / f"premise_{p}.json"
        if not f.is_file() or not json.loads(f.read_text(encoding="utf-8")).get("all_pass"):
            raise SystemExit(f"RB-1: premise part {p} missing or failed")


if __name__ == "__main__":
    for p in sys.argv[1:]:
        r = PARTS[p]()
        print(json.dumps(C.jsonable({"part": p, "checks": r["checks"], "all_pass": r["all_pass"]})), flush=True)
