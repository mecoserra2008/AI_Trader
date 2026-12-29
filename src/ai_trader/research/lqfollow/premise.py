"""D-LQFOLLOW-P, the premise step (charter v3 PS-1), run BEFORE registration: the comparator (file:line, the live liq_map
replayed against every printed map whose inputs are on disk, the LQ2 cache convention on its refreshed span), the
reproductions (LIQMAP's 2,114 / 2,114 replay on LIQMAP's horizon, H-REP-LQ4F's +0.789, LIQMAP's deduplicated print count,
D-LQPX-MMR's proxy-vs-risk-limit count), counts and power, point-in-time checks and metric sanity. Counts and mechanics
only: no liquidation USD is summed over any target hour of a map version (hours.attach_d and hours.y_table are not
called; the placebo match uses ln excursion only). The H-REP-LQ4F reproduction recomputes a published number on the
printed map with READAUD's frozen code; it computes nothing on a margin version.

    G=".venv/Scripts/python.exe scripts/ops/governor.py run --mb 1200 --slots light --threads 1 --name lqfollow --"
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.lqfollow.premise <part>

Parts: comparator, repro, counts, pit, sanity. Each writes data/research/lqfollow/premise_<part>.json with `checks`;
run.py refuses to start until all pass (RB-1).
"""

from __future__ import annotations

import json
import math
import sys
from datetime import UTC, datetime

import numpy as np
import polars as pl
from scipy.stats import norm

from . import common as C
from . import data as D
from . import hours as Hr
from . import maps as M

PIN = "aff21eb"                 # the desk code that printed the archive to AS_OF (LIQMAP premise)
SIGMA_D = 1.53                  # REP-LQ4F's per-event sd of d times sqrt(design effect) (LIQMAP premise, DECAY's MDE)
LIQMAP_HORIZON = C.ms(2026, 12, 9, 14)   # the LQ2 cache's last bar when LIQMAP replayed it (refreshed on 12-29 17:14 UTC)


def liqmap_horizon(sym: str, tab: dict) -> int | None:
    """A symbol's cache end when LIQMAP replayed it (before the 12-29 refresh): the last bar of the latest pre-refresh LQ2
    build that listed it (site_lq3: as_of 12-09 15:00 -> bar 14:00; site: as_of 11-29 06:00 -> bar 05:00); None if neither."""
    ends = [v["as_of"] - C.H1 for k, v in tab.items() if k in ("site", "site_lq3") and sym in v["symbols"]]
    return max(ends) if ends else None


def _save(part: str, res: dict) -> dict:
    res["all_pass"] = bool(all(res["checks"].values()))
    res["computed_at"] = datetime.now(UTC).isoformat()
    C.save(f"premise_{part}.json", res)
    C.log(part, json.dumps(C.jsonable(res["checks"])))
    return res


def _lines(text: str, needles: dict[str, str]) -> dict:
    src = text.splitlines()
    return {k: next((i for i, s in enumerate(src, 1) if nd in s), None) for k, nd in needles.items()}


def _func_text(text: str, name: str) -> str:
    src = text.splitlines()
    i = next(i for i, s in enumerate(src) if s.startswith(f"def {name}("))
    j = next((k for k in range(i + 1, len(src)) if src[k].startswith(("def ", "# ----"))), len(src))
    return "\n".join(src[i:j]).rstrip()


CITES = {
    "src/ai_trader/desk/geometry.py": {
        "docstring: one mmr 0.5 % for every symbol": "split 50 / 50 long / short, at 10x / 25x / 50x (equal weights), maintenance margin 0.5%",
        "LIQ_LEVERAGE": "LIQ_LEVERAGE = (10.0, 25.0, 50.0)", "LIQ_MMR": "LIQ_MMR = 0.005", "def liq_map": "def liq_map(",
        "long liq price": "pl_ = tp[i] * (1 - 1 / L + mmr)", "short liq price": "ps_ = tp[i] * (1 + 1 / L - mmr)",
        "call (default mmr)": 'out["liq_map"] = liq_map(bars["1h"], oi, as_of, price)'},
    "src/ai_trader/research/lq2.py": {
        "LQ2 docstring: mmr = lowest risk tier": "mmr = the symbol's lowest risk tier",
        "risk-limit fetch": 'tiers = get("risk-limit", {"category": "linear", "symbol": u["symbol"]})["list"]',
        "mmr / max_lev from the lowest tier": 'u["mmr"], u["max_lev"] = float(low["maintenanceMargin"]), float(low["maxLeverage"])',
        "lev_eff caps leverage": "return np.minimum(GRID, max(1.0, max_lev))",
        "simulate long liq": "lp = np.concatenate([lp, e * (1 - 1 / lev + mmr)])"},
    "scripts/lq2_build.py": {"per-symbol mmr into simulate": 'sim = lq2.simulate(d, meta["mmr"], meta["max_lev"], gamma)',
                             "mmr in the site data": '"mmr": meta["mmr"], "max_lev": meta["max_lev"]'},
}


# ============================================================================ (a) comparator
def comparator() -> dict:
    cites, live = {}, {}
    for path, nd in CITES.items():
        cites[path] = _lines(C.origin_text(path, "origin/main"), nd)
    g_pin, g_cur = C.origin_text("src/ai_trader/desk/geometry.py", PIN), C.origin_text("src/ai_trader/desk/geometry.py", "origin/main")
    same_fn = _func_text(g_pin, "liq_map") == _func_text(g_cur, "liq_map")
    consts_same = all(_lines(g_pin, {k: v})[k] is not None for k, v in (("a", "LIQ_MMR = 0.005"), ("b", "LIQ_LEVERAGE = (10.0, 25.0, 50.0)"),
                                                                         ("c", "LIQ_BIN_FRAC = 0.0025")))
    wt = (C.ROOT / "src/ai_trader/desk/geometry.py").read_bytes().replace(b"\r\n", b"\n").decode("utf-8")
    live["geometry_liq_map_working_tree_equals_origin"] = _func_text(wt, "liq_map") == _func_text(g_cur, "liq_map")
    B, P = M.build()
    P = Hr.changed_flags(P)
    by = P.group_by("source").agg(pl.len().alias("pairs"), pl.col("flat_exact").sum().alias("exact")).sort("source").to_dicts()
    n, ex = P.height, int(P["flat_exact"].sum())
    bad = P.filter(~pl.col("flat_exact")).select("symbol", "snap", "flat_status").head(10).with_columns(
        pl.col("snap").map_elements(C.iso, return_dtype=pl.Utf8)).to_dicts()
    span = P.with_columns(pl.Series("part", C.part_of(P["snap"].to_numpy()))).group_by("part").agg(
        pl.len().alias("pairs"), pl.col("flat_exact").sum().alias("exact"), pl.col("symbol").n_unique().alias("symbols")).sort("part").to_dicts()
    # the refreshed LQ2 cache's OI convention (BTC against the lake 1h OI), before and after LIQMAP's horizon
    from ai_trader.research.liqmap import data as LD

    cb = D.cache("BTCUSDT")
    lk = LD.oi("1h", ["BTCUSDT"], start_ms=C.ms(2026, 10, 1)).select(pl.col("t").alias("ts"), pl.col("oi").alias("oi_l"))
    j = cb.with_columns((pl.col("ts") + C.H1).alias("ts")).join(lk, on="ts").with_columns((pl.col("oi") / pl.col("oi_l")).alias("q"))
    conv = {}
    for k, f in (("to_liqmap_horizon", pl.col("ts") <= LIQMAP_HORIZON + C.H1), ("after_liqmap_horizon", pl.col("ts") > LIQMAP_HORIZON + C.H1)):
        q = j.filter(f)["q"].to_numpy()
        conv[k] = {"hours": int(len(q)), "median": float(np.median(q)) if len(q) else None, "sd": float(np.std(q)) if len(q) else None}
    man = D.freeze_inputs()
    res = {"pin": PIN, "cites_origin_main": cites, "liq_map_same_as_pin": same_fn, "pin_constants": consts_same, **live,
           "replay": {"pairs": n, "exact": ex, "share": ex / n if n else None, "by_source": by, "by_part": span, "mismatch_examples": bad,
                      "symbols": P["symbol"].n_unique()},
           "lq2_cache_oi_convention_btc": conv, "frozen_inputs": {"files": len(man["files"]), "liqmap_files_sha256": man["liqmap_files_sha256"]},
           "which_map_is_flat": "geometry.liq_map (geometry.json, the challenge card's oi_model_7d): LIQ_MMR 0.005 for every symbol; the LQ2 / "
                                "LQ3 map already uses each symbol's lowest-tier mmr from Bybit's risk-limit endpoint and caps leverage (lev_eff)"}
    res["checks"] = {"cites_found": all(v is not None for d in cites.values() for v in d.values()), "liq_map_same_as_pin": same_fn,
                     "pin_constants": consts_same, "replay_share_ge_0_99": bool(n and ex / n >= 0.99),
                     "replay_both_parts": all(s["exact"] >= 100 for s in span if s["part"] in ("A", "B")) and len([s for s in span if s["part"] in ("A", "B")]) == 2,
                     "cache_half_to_horizon": abs((conv["to_liqmap_horizon"]["median"] or 0) - 0.5) < 0.01,
                     "cache_half_after_horizon": abs((conv["after_liqmap_horizon"]["median"] or 0) - 0.5) < 0.01}
    return _save("comparator", res)


# ============================================================================ (b) reproductions
def repro() -> dict:
    from ai_trader.desk.geometry import liq_map
    from ai_trader.research.liqmap import cal
    from ai_trader.research.readaud import lq4f

    D.freeze_inputs()
    D.build_maps()
    # (1) LIQMAP's comparator replay on LIQMAP's horizon: every token-snapshot before AS_OF - 1 h (any status), BTC from
    #     the lake, other symbols from the cache when the snapshot is <= 2 h after min(cache end, the cache end of the
    #     latest pre-refresh LQ2 build that listed the symbol); a symbol in no pre-refresh build was not in the cache
    mp, tk = D.maps(), D.tokens().filter(pl.col("snap") < C.AS_OF - C.H1)
    printed: dict[tuple[str, int], list] = {}
    for r in mp.iter_rows(named=True):
        printed.setdefault((r["symbol"], r["snap"]), []).append((r["side"], r["rank"], r["center"], r["est"]))
    btc = D.btc_source()
    tab = D.site_mmr()
    n = ex = 0
    by = {"btc_lake": [0, 0], "lq2_cache": [0, 0]}
    for sym in sorted(tk["symbol"].unique().to_list()):
        last = D.cache_last(sym)
        hz = liqmap_horizon(sym, tab)
        if sym != "BTCUSDT" and (last is None or hz is None):
            continue
        src = D.full_source(sym, btc)
        b, o = cal.frames_from_source(src)
        g = tk.filter(pl.col("symbol") == sym)
        for snap, price in zip(g["snap"].to_list(), g["price"].to_list(), strict=True):
            if not D.replayable(sym, snap, last, cache_end=hz):
                continue
            lm = liq_map(b, o, datetime.fromtimestamp(snap / 1000, UTC), price)
            ok = M.same_bins(printed.get((sym, int(snap)), []), M.bins_of(lm))
            k = "btc_lake" if sym == "BTCUSDT" else "lq2_cache"
            by[k][0] += 1
            by[k][1] += int(ok)
            n += 1
            ex += int(ok)
    liqmap_pub = C.LIQMAP_OUT / "premise_comparator.json"
    pub = json.loads(liqmap_pub.read_text(encoding="utf-8"))["replay"] if liqmap_pub.is_file() else {}
    # (2) H-REP-LQ4F with READAUD's frozen code (lq4f.json redirected to data/research/lqfollow/)
    orig_save = lq4f.C.save
    lq4f.C.save = lambda name, obj: C.save(f"repro_{name}", obj)
    try:
        r = lq4f.study(B=4000)
    finally:
        lq4f.C.save = orig_save
    # (3) LIQMAP's deduplicated prints (LIQGATE's rule) and its frozen files
    liq = D.liq_prints()
    shas = D.check_liqmap_files()
    # (4) D-LQPX-MMR: proxy 1 / (2 max_lev) vs the risk-limit mmr of the 27-symbol LQ2 universe (site_20261229 = universe.json)
    tab = D.site_mmr()["site_20261229"]["symbols"]
    pt = [abs(1e4 / (2 * v["max_lev"]) - 1e4 * v["mmr"]) <= 1 for v in tab.values() if v.get("mmr") and v.get("max_lev")]
    sites = D.site_mmr()
    stable = {}
    for sym in set().union(*[set(v["symbols"]) for v in sites.values()]):
        vals = {s: v["symbols"][sym]["mmr"] for s, v in sites.items() if sym in v["symbols"]}
        if len(vals) > 1:
            stable[sym] = len(set(vals.values())) == 1
    res = {"liqmap_replay": {"pairs": n, "exact": ex, "by_source": by, "published": {k: pub.get(k) for k in ("pairs", "exact", "by_source")}},
           "lq4f": {"published": {"matched": 276, "mean": 0.789, "first": 0.67, "second": 0.86},
                    "reproduced": {"matched": r["matched"], "mean": r["mean"], "ci95": r["ci95"], "first": r["halves"]["first"]["mean"],
                                   "second": r["halves"]["second"]["mean"], "days": r["days"]}},
           "liqmap_prints": {"rows": liq.height, "published": 483834, "sha256_match": shas},
           "d_lqpx_mmr": {"proxy_eq_risklimit_1bp": int(sum(pt)), "n": len(pt), "published": "17 / 27"},
           "site_mmr_stable_across_snapshots": {"symbols_in_2plus_sites": len(stable), "identical": int(sum(stable.values()))}}
    res["checks"] = {"liqmap_replay_2114": n == 2114 and ex == 2114, "lq4f_276": r["matched"] == 276, "lq4f_0_789": abs(r["mean"] - 0.789) < 0.0006,
                     "lq4f_halves": abs(r["halves"]["first"]["mean"] - 0.67) < 0.006 and abs(r["halves"]["second"]["mean"] - 0.86) < 0.006,
                     "liqmap_prints_483834": liq.height == 483834, "liqmap_files_sha": all(shas.values()),
                     "d_lqpx_mmr_17_of_27": int(sum(pt)) == 17 and len(pt) == 27}
    return _save("repro", res)


# ============================================================================ (c) counts and power
def power(se: float | None, material: float = C.MATERIAL) -> dict:
    """P(pass) under a true Delta for the registered rule (lb95 > 0, p < 0.05, Delta >= material) with a normal Delta-hat."""
    if not se or not np.isfinite(se):
        return {}
    thr = max(material, 1.645 * se)
    return {f"delta_{x:g}": float(1 - norm.cdf((thr - x) / se)) for x in (0.10, 0.20, 0.30)} | {"mde_2_49_se": 2.49 * se, "pass_threshold": thr}


def counts() -> dict:
    df, skips = Hr.build()
    res = {"hours": {}, "arms": {}, "skips_total": {k: int(sum(s[k] for s in skips.values())) for k in next(iter(skips.values()))}}
    flat = df.filter(pl.col("version") == "flat")
    res["hours"]["all_replayed"] = {p: {"rows": flat.filter(pl.col("part") == p).height, "events": int(flat.filter(pl.col("part") == p)["event"].sum()),
                                        "symbols": flat.filter(pl.col("part") == p)["symbol"].n_unique(),
                                        "days": flat.filter(pl.col("part") == p)["day"].n_unique()} for p in ("A", "B")}
    for arm, v in Hr.ARMS.items():
        s = Hr.sample(df, arm)
        m = Hr.match(s)
        m.write_parquet(C.out(f"matched_{arm}.parquet"))
        disc = Hr.discordance(m, v)
        a = {"discordance": disc, "power": {}, "by_part": {}}
        for p in ("A", "B"):
            sp = s.filter(pl.col("part") == p)
            ev = {ver: int(sp.filter(pl.col("version") == ver)["event"].sum()) for ver in (v, "flat")}
            a["by_part"][p] = {"rows_per_version": sp.filter(pl.col("version") == "flat").height, "events": ev,
                               "matched": {ver: m.filter((pl.col("version") == ver) & (pl.col("part") == p)).height for ver in (v, "flat")},
                               "symbols": sp["symbol"].n_unique(), "days": sp["day"].n_unique(),
                               "by_lev_group": sp.filter(pl.col("version") == "flat").group_by("lev_group").agg(
                                   pl.len().alias("rows"), pl.col("symbol").n_unique().alias("symbols")).sort("lev_group").to_dicts(),
                               "symbols_list": sorted(sp["symbol"].unique().to_list())}
            dd = disc[p]
            nbar = (dd["n_v"] + dd["n_flat"]) / 2
            n_disc = dd["only_v"] + dd["only_flat"] + dd["both_diff_placebo"]
            se = SIGMA_D * math.sqrt(n_disc) / nbar if nbar > 0 else None
            a["power"][p] = {"n_disc": n_disc, "nbar": nbar, "se_approx": se, **power(se)}
        res["arms"][arm] = a
    pa = res["arms"]["own"]["power"]
    res["checks"] = {"primary_matched_ge_30_per_version_part": all(min(res["arms"]["own"]["by_part"][p]["matched"].values()) >= 30 for p in ("A", "B")),
                     "primary_days_ge_5": all(res["arms"]["own"]["by_part"][p]["days"] >= 5 for p in ("A", "B")),
                     "primary_discordant": all(pa[p]["n_disc"] > 0 for p in ("A", "B"))}
    return _save("counts", res)


# ============================================================================ (d) point in time
def pit() -> dict:
    B, P = M.build()
    df, _ = Hr.build()
    tab = D.site_mmr()
    ins = D.build_instruments()
    own_ok = all(tab[s]["built"] <= snap for s, snap in zip(P["own_source"].to_list(), P["snap"].to_list(), strict=True) if s is not None)
    ins_ok = int(ins["known_ms"].max()) <= C.AS_OF
    liq = D.liq_prints()
    tk = D.tokens()
    lag = (tk["snap"] % C.MIN)  # as_of seconds inside the minute (snapshots are first-seen at as_of)
    res = {"hours_min_age_ms": int((df["h"] - df["snap"]).min()), "hours_max_age_ms": int((df["h"] - df["snap"]).max()),
           "hours_last_end": C.iso(int(df["h"].max()) + C.H1), "prints_max_ts": C.iso(int(liq["ts"].max())), "prints_max_known": C.iso(int(liq["k"].max())),
           "own_mmr_sites_built_before_snapshot": own_ok, "instruments_known_by_as_of": ins_ok,
           "own_source_counts": P.group_by("own_source").len().sort("own_source").to_dicts(), "snap_seconds_in_minute_max": int(lag.max()) // 1000}
    res["checks"] = {"map_before_hour": res["hours_min_age_ms"] >= 0, "map_at_most_60min": res["hours_max_age_ms"] <= C.MAP_MAX_AGE_MS,
                     "hours_end_by_as_of": int(df["h"].max()) + C.H1 <= C.AS_OF, "prints_before_as_of": int(liq["ts"].max()) < C.AS_OF and int(liq["k"].max()) <= C.AS_OF,
                     "own_mmr_pit": own_ok, "instruments_pit": ins_ok}
    return _save("pit", res)


# ============================================================================ (e) metric sanity
def sanity() -> dict:
    rng = np.random.default_rng(7)
    day = np.repeat(np.arange(12), 20)
    d0 = rng.normal(0.8, 1.5, len(day))
    same = C.paired_diff(d0, day, d0, day)
    up = C.paired_diff(d0 + 0.6, day, d0, day)
    down = C.paired_diff(d0 - 0.6, day, d0, day)
    few = C.paired_diff(d0[:20], day[:20], d0[:20], day[:20])
    small = C.paired_diff(d0 + 0.03, day, d0, day)
    from . import maps as Mm

    chk = {"identical_versions_fail_not_pass": (not same["pass"]) and same["fail"] and abs(same["delta"]) < 1e-12,
           "shift_up_passes": up["pass"] and not up["fail"], "shift_down_fails": down["fail"] and not down["pass"],
           "too_few_no_verdict": (not few["pass"]) and (not few["fail"]), "immaterial_gain_fails": small["fail"] and not small["pass"],
           "proxy_100x_is_flat": abs(C.proxy_mmr(100.0) - C.FLAT_MMR) < 1e-15, "proxy_none": C.proxy_mmr(None) is None and C.proxy_mmr(0.0) is None,
           "cap_25x": C.capped_leverage(25.0) == (10.0, 25.0, 25.0), "cap_150x_unchanged": C.capped_leverage(150.0) == C.LEVERAGE,
           "flat_args": Mm.version_args("flat", 0.02, 0.02, 25.0) == (C.FLAT_MMR, C.LEVERAGE),
           "own_has_no_proxy_fallback": Mm.version_args("own", None, 0.01, 50.0) is None,
           "own_unknown_none": Mm.version_args("own", None, None, None) is None,
           "parts": list(C.part_of([C.ms(2026, 12, 18, 23, 59), C.ms(2026, 12, 19)])) == ["A", "B"]}
    # the live liq_map with the default margin equals an explicit mmr = 0.005 call (no hidden state)
    from ai_trader.desk.geometry import liq_map
    from ai_trader.research.liqmap import cal

    src = D.full_source("BTCUSDT", D.btc_source())
    b, o = cal.frames_from_source(src)
    a = datetime(2026, 12, 20, 12, 40, tzinfo=UTC)
    px = float(b.filter(pl.col("event_ts") < a)["close"][-1])
    chk["live_default_equals_explicit_flat"] = liq_map(b, o, a, px) == liq_map(b, o, a, px, leverage=C.LEVERAGE, mmr=C.FLAT_MMR)
    chk["own_margin_moves_bins"] = liq_map(b, o, a, px) != liq_map(b, o, a, px, mmr=1 / 300)
    res = {"cases": {"identical": same, "up": {k: up[k] for k in ("delta", "lb95", "p", "pass")}, "down": {k: down[k] for k in ("delta", "ub95", "fail")},
                     "small": {k: small[k] for k in ("delta", "ub95", "fail")}}, "checks": chk}
    return _save("sanity", res)


PARTS = {"comparator": comparator, "repro": repro, "counts": counts, "pit": pit, "sanity": sanity}

if __name__ == "__main__":
    for p in sys.argv[1:] or list(PARTS):
        PARTS[p]()
