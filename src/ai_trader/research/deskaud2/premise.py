"""DESKAUD-2 premise step D-DESKAUD2-P (charter v3 PS-1): comparators reproduced from live code, proxies checked, mechanics
counted, power from pilots outside the test segments. Counts and mechanics only: no target statistic of a registered id.

    .venv/Scripts/python.exe scripts/ops/governor.py run --mb 900 --slots light --threads 1 --name deskaud2_p_<item> -- \\
        .venv/Scripts/python.exe -W ignore -m ai_trader.research.deskaud2.premise <sect|fld|tier|decay>
"""

from __future__ import annotations

import json
import math
import sys
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl

from . import common as C


# ====================================================================== AUD-SECT
def journal_sectors() -> dict:
    """Every journaled live risk decision's 'sector:<s>' label against the effective map and the base map."""
    eff, base = C.effective_sectors(), C.base_sectors()
    rows = []
    for f in sorted((C.ROOT / "data" / "journal" / "live").glob("*/risk_decision.jsonl")):
        for ln in f.read_text(encoding="utf-8").splitlines():
            try:
                x = json.loads(ln)
            except json.JSONDecodeError:
                continue
            d = x.get("decision") or {}
            if "clusters" not in d:
                continue
            sym = d.get("symbol") or (x.get("intent") or {}).get("symbol")
            js = [c.split(":", 1)[1] for c in d["clusters"] if c.startswith("sector:")]
            rows.append({"file": f.parent.name, "symbol": sym, "journal": js[0] if js else None,
                         "effective": eff.get(sym), "base": base.get(sym), "btc_beta": "btc_beta" in d["clusters"]})

    def lab(v):
        return None if (v is None or v in C.IGNORE_SECTORS) else v
    eq_eff = sum(1 for r in rows if r["journal"] == lab(r["effective"]))
    eq_base = sum(1 for r in rows if r["journal"] == lab(r["base"]))
    return {"decisions": len(rows), "match_effective": eq_eff, "match_base": eq_base,
            "by_symbol": dict(Counter(f"{r['symbol']}:{r['journal']}" for r in rows)),
            "mismatch_base_examples": [r for r in rows if r["journal"] != lab(r["base"])][:6]}


def corr_cache_repro() -> dict:
    from ai_trader.research.gateaud.corr import corr_at

    cache = json.loads((C.ROOT / "data" / "live" / "corr_cache.json").read_text(encoding="utf-8"))
    out = []
    for s, v in cache.items():
        if v.get("corr") is None:
            continue
        r, n = corr_at(s, int(v["ts_ms"]))
        out.append({"symbol": s, "ts": C.iso(v["ts_ms"]), "live": v["corr"], "repro": r, "n": n,
                    "abs_diff": None if r is None else abs(r - v["corr"])})
    ok = [o for o in out if o["abs_diff"] is not None]
    return {"values": out, "reproduced": len(ok), "max_abs_diff": max((o["abs_diff"] for o in ok), default=None),
            "no_lake_bars": [o["symbol"] for o in out if o["repro"] is None]}


def k5_vs_lake(P: dict | None = None) -> dict:
    """Source check: 1h closes from the 5m klines (bar at hh:55) against lake 1h closes on the overlap."""
    from .sect import k5_hourly, labelled, lake_hourly

    lab = labelled()
    syms = sorted(lab)
    lk = lake_hourly(syms)
    res, tot, eq = [], 0, 0
    for s in syms:
        g = lk.filter(pl.col("symbol") == s)
        k = k5_hourly(s)
        if g.height == 0 or k.height == 0:
            continue
        j = g.join(k, on="ts", suffix="_k5")
        if j.height == 0:
            continue
        d = np.abs(np.log(j["close_k5"].to_numpy() / j["close"].to_numpy()))
        tot += j.height
        eq += int((d < 1e-9).sum())
        res.append({"symbol": s, "overlap_hours": j.height, "share_equal": float((d < 1e-9).mean()), "max_abs_log_diff": float(d.max())})
    return {"symbols": len(res), "overlap_hours": tot, "share_equal": eq / tot if tot else None,
            "worst": sorted(res, key=lambda r: r["share_equal"])[:5]}


def sect() -> dict:
    from . import sect as S

    eff, base = C.effective_sectors(), C.base_sectors()
    import yaml

    y = yaml.safe_load((C.ROOT / "config" / "sectors.yaml").read_text(encoding="utf-8"))
    ov = y.get("overrides") or {}
    out = {"map": {"base_entries": len(base), "override_entries": len(ov), "overrides_differing_from_base": sum(1 for k, v in ov.items() if base.get(k) != v),
                   "overrides_not_in_base": sorted(k for k in ov if k not in base), "effective_entries": len(eff),
                   "BTCUSDT_base": base.get(C.BTC), "BTCUSDT_effective": eff.get(C.BTC),
                   "effective_by_sector": dict(Counter(eff.values())), "updated": y.get("updated"),
                   "meme_effective": sorted(k for k, v in eff.items() if v == "meme"),
                   "labelled_non_btc": len(S.labelled())}}
    out["journal"] = journal_sectors()
    out["corr_cache"] = corr_cache_repro()
    out["k5_vs_lake"] = k5_vs_lake()
    P = S.load_panel()
    out["panel"] = {"symbols": len(P["symbols"]), "hours": int(len(P["ts"])), "source": P["source"]}
    for name, (lo, hi) in {"IS": S.IS, "HO": S.HO}.items():
        bl = S.blocks(P, lo, hi, counts_only=True)
        out[f"counts_{name}"] = S.pair_counts(bl)
        out[f"counts_{name}"]["first_origin"] = C.iso(bl[0]["origin"]) if bl else None
        out[f"counts_{name}"]["last_origin"] = C.iso(bl[-1]["origin"]) if bl else None
        yrs = Counter(C.dt(b["origin"]).year for b in bl if b.get("pairs_within", 0) > 0)
        out[f"counts_{name}"]["origins_with_within_by_year"] = dict(sorted(yrs.items()))
        wy = Counter()
        for b in bl:
            wy[C.dt(b["origin"]).year] += b.get("pairs_within", 0)
        out[f"counts_{name}"]["pairs_within_by_year"] = dict(sorted(wy.items()))
    # metric sanity: constant series, all-NaN, fewer than 300 pairs
    X = np.column_stack([np.ones(400), np.r_[np.random.default_rng(1).standard_normal(400)], np.full(400, np.nan)])
    r, n = S.pair_corr(X)
    out["sanity"] = {"constant_series_corr_is_nan": bool(np.isnan(r[0, 1])), "all_nan_corr_is_nan": bool(np.isnan(r[1, 2])),
                     "ratio_diff_empty": S.ratio_diff([], [], [], []).get("delta")}
    return out


# ====================================================================== AUD-FLD
def fld() -> dict:
    from . import fld as F

    out = {}
    for name in (F.LIVE_FIELD, F.CUTOFF_FIELD):
        m = json.loads((F.FIELD_DIR / name).read_text(encoding="utf-8"))["meta"]
        out[f"meta_{name}"] = {k: m.get(k) for k in ("fit_as_of", "train_start", "n_train")}
    out["index_latest"] = json.loads((F.FIELD_DIR / "index.json").read_text(encoding="utf-8"))["latest"]
    lines = F.printed_lines()
    out["lines"] = {"n": len(lines), "first": lines[0]["as_of"], "last": lines[-1]["as_of"],
                    "field_files": dict(Counter(x["field"].get("file") for x in lines)),
                    "levels": sorted(lines[-1]["field"]["horizons"]["1h"]["p_touch"])}
    fld_live = F.load_field()
    last = datetime.fromisoformat(lines[-1]["as_of"]) + timedelta(minutes=1)
    fr = F.frame(last)
    n_eq, worst, bad = 0, 0.0, []
    for x in lines:
        a = datetime.fromisoformat(x["as_of"])
        r = F.replay(fld_live if x["field"].get("file") == F.LIVE_FIELD else F.load_field(x["field"]["file"]), fr, a)
        pr = x["field"]["horizons"]
        d = max(abs(r["p"][h][k] - pr[h]["p_touch"][k]) for h in pr for k in pr[h]["p_touch"]) if r else float("inf")
        same_close = r is not None and abs(r["close"] - x["field"]["close"]) < 1e-9
        worst = max(worst, d)
        if d <= 1e-6 and same_close:
            n_eq += 1
        elif len(bad) < 10:
            bad.append({"id": x["id"], "max_diff": d, "close_ok": same_close})
    out["replay"] = {"lines": len(lines), "equal_to_1e-6": n_eq, "max_abs_diff": worst, "unequal_examples": bad}
    # origin counts (no outcome)
    bars = F.btc_bars()
    tsb = set(bars["ts"].to_list())
    for name, (lo, hi) in {"IS": F.IS, "HO": F.HO, "PILOT": F.PILOT}.items():
        Ts = F.origins_4h(lo, hi)
        full = [T for T in Ts if all((T + k * C.H1) in tsb for k in range(24))]
        out[f"origins_{name}"] = {"grid": len(Ts), "with_24_truth_bars": len(full), "first": C.iso(Ts[0]), "last": C.iso(Ts[-1]),
                                  "after_fit_as_of": sum(1 for T in Ts if T >= F.OUT_OF_FIT)}
    # power pilot: 2023 origins (outside both segments). Only the SE of the per-origin mean of (y - p) is kept.
    fr0 = F.frame(datetime(2024, 1, 2, tzinfo=C.UTC))
    df = F.run_origins(fld_live, fr0, bars, F.origins_4h(*F.PILOT), "pilot")
    se = {}
    for h in F.HORIZONS:
        g = df.filter((pl.col("h") == h) & pl.col("y").is_not_null()).with_columns((pl.col("y") - pl.col("p")).alias("e"))
        po = g.group_by("T").agg(pl.col("e").mean()).sort("T")
        st = C.nw_mean(po["e"].to_numpy(), F.LAG[h])
        se[f"{h}h"] = {"origins": st["n"], "se_pilot": st["se"], "se_per_origin_sd": float(po["e"].std()),
                       "se_scaled_IS": st["se"] * math.sqrt(st["n"] / max(1, out["origins_IS"]["with_24_truth_bars"])),
                       "se_scaled_HO": st["se"] * math.sqrt(st["n"] / max(1, out["origins_HO"]["with_24_truth_bars"]))}
    out["pilot_se_only"] = se
    return out


# ====================================================================== AUD-TIERFLAP
def tier() -> dict:
    from . import tier as T

    cases = [((1, 5e9, 0.1), 0), ((10, 5e8, 1.0), 0), ((11, 5e8, 1.0), 1), ((3, 5e9, 8.0), 1), ((5, 1e6, 0.5), -1),
             ((200, 4e6, 20.0), 2), ((200, 1e5, 1.0), -1), ((200, 4e6, 80.0), -1)]
    port = [int(C.tier_for(*a)) == e for a, e in cases]
    out = {"rust_cases_tiers_from_rank_and_turnover": {"n": len(cases), "match": int(sum(port))}}
    syms = T.crypto_symbols()
    prev = T.prev_day_table()
    out["universe"] = {"crypto_symbols": len(syms), "prev_day_keys": len(prev)}
    # counts per part (no flip computed): decision rows with both spreads, by tier_rt
    cnt = {"A": Counter(), "B": Counter()}
    days = []
    d = T.DAY0
    while d < T.END:
        days.append(d)
        d += timedelta(days=1)
    per_day = []
    for day in days:
        r = T.day_rows(day, syms, prev)
        if r.height == 0:
            per_day.append((day.date().isoformat(), 0))
            continue
        rt = C.tier_rt(r["rank"].to_numpy(), r["turnover"].to_numpy())
        part = "A" if int(day.timestamp() * 1000) < T.SPLIT else "B"
        for k, v in Counter(rt.tolist()).items():
            cnt[part][int(k)] += v
        per_day.append((day.date().isoformat(), int(((rt == 1) | (rt == 2)).sum())))
    out["rows_by_part_tier_rt"] = {p: dict(sorted(c.items())) for p, c in cnt.items()}
    out["population_rows"] = {p: c.get(1, 0) + c.get(2, 0) for p, c in cnt.items()}
    out["population_days"] = {"A": sum(1 for dd, n in per_day if n > 0 and dd < "2026-12-01"), "B": sum(1 for dd, n in per_day if n > 0 and dd >= "2026-12-01")}
    out["per_day"] = per_day
    # proxy: REST touches in recorded tape.json books vs the flow_1m minute spread (minute containing the book ts)
    out["rest_proxy"] = rest_proxy()
    # 3 s arm coverage: do COSTAUD's taker rows cover untiered decisions?
    tk = pl.read_parquet(sorted((T.COSTAUD / "meas" / "full" / "taker").glob("*.parquet"))[0], columns=["tier"])
    out["taker_tier_values_first_file"] = sorted(set(tk["tier"].to_list()))
    return out


def rest_proxy() -> dict:
    from ai_trader.storage.lake import Lake

    recs = []
    for p in sorted((C.ROOT / "research" / "desk").glob("*/*/tape.json")):
        try:
            x = json.loads(p.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            continue
        for t in x.get("tokens", []):
            b = t.get("book") or {}
            if b.get("status") == "ok" and b.get("bid") and b.get("ask") and b.get("ts"):
                recs.append((t["symbol"], datetime.fromisoformat(b["ts"]), (b["ask"] - b["bid"]) / ((b["ask"] + b["bid"]) / 2) * 1e4))
    df = pl.DataFrame(recs, schema={"symbol": pl.Utf8, "ts": pl.Datetime("us", "UTC"), "rest": pl.Float64}, orient="row")
    df = df.with_columns(((pl.col("ts").dt.epoch("ms") // 60_000) * 60_000).alias("minute"))
    lo, hi = df["ts"].min(), df["ts"].max()
    lk = Lake()
    parts = []
    for (dd,), g in df.with_columns(pl.col("ts").dt.date().alias("d")).group_by(["d"]):
        day = datetime(dd.year, dd.month, dd.day, tzinfo=C.UTC)
        f = lk.read_asof("flow_1m", C.AS_OF + timedelta(hours=9), symbols=sorted(g["symbol"].unique().to_list()), start=day,
                         end=day + timedelta(days=1), filters={"venue": "bybit", "category": "linear"}, columns=["symbol", "event_ts", "spread_bps"])
        mins = set(g["minute"].to_list())
        f = f.select("symbol", pl.col("event_ts").dt.epoch("ms").alias("minute"), pl.col("spread_bps").cast(pl.Float64).alias("m1"))
        parts.append(f.filter(pl.col("minute").is_in(list(mins))))
        del f
    fl = pl.concat(parts).unique(["symbol", "minute"])
    j = df.join(fl, on=["symbol", "minute"], how="inner").filter(pl.col("m1").is_not_null() & (pl.col("rest") > 0) & (pl.col("m1") > 0))
    if j.height == 0:
        return {"books": df.height, "matched": 0}
    lr = np.log(j["rest"].to_numpy() / j["m1"].to_numpy())
    thr = np.array([3.0, 10.0, 30.0])
    side_r = (j["rest"].to_numpy()[:, None] <= thr).sum(1)
    side_m = (j["m1"].to_numpy()[:, None] <= thr).sum(1)
    return {"books": df.height, "matched": j.height, "symbols": int(j["symbol"].n_unique()), "first": str(lo), "last": str(hi),
            "median_log_rest_over_minute": float(np.median(lr)), "p10_p90": [float(np.quantile(lr, 0.1)), float(np.quantile(lr, 0.9))],
            "share_same_spread_band": float((side_r == side_m).mean()),
            "note": "spread band = count of tier spread thresholds (3, 10, 30 bp) the spread is within; mostly liquid desk symbols"}


# ====================================================================== AUD-DECAY
def decay() -> dict:
    from ai_trader.desk.xs import funding_stats
    from ai_trader.storage.lake import Lake

    from . import decay as D

    out = {}
    # (a) reproduce printed decay_24h_pct on recorded post-fix snapshots (lake funding perps)
    lake = Lake()
    rep = []
    for p in sorted((C.ROOT / "research" / "desk" / "2026-12-29").glob("*/xs.json")):
        x = json.loads(p.read_text(encoding="utf-8"))
        toks = [t for t in x["tokens"] if (t.get("funding") or {}).get("decay_24h_pct") is not None]
        if not toks:
            continue
        a = datetime.fromisoformat(x["as_of"])
        syms = [t["symbol"] for t in toks]
        h = lake.read_asof("funding", a, symbols=syms, start=a - timedelta(days=91), filters={"venue": "bybit"},
                           columns=["symbol", "event_ts", "rate", "known_ts"])
        for t in toks:
            g = h.filter(pl.col("symbol") == t["symbol"]).drop("symbol").sort("event_ts")
            if g.height == 0 or g["event_ts"].max() < a - timedelta(hours=9):
                continue     # REST-sourced at the snapshot: not reproducible from the lake
            f = t["funding"]
            r = funding_stats(g, a, predicted=f.get("predicted"), interval_h=f.get("interval_h"))
            # the desk sees the lake as ingested at its read: a print published but not yet ingested is absent. Rebuild with
            # the prints the desk actually had (event_ts <= its printed last_ts) to reproduce the formula itself.
            g2 = g.filter(pl.col("event_ts") <= datetime.fromisoformat(f["last_ts"])) if f.get("last_ts") else g
            r2 = funding_stats(g2, a, predicted=f.get("predicted"), interval_h=f.get("interval_h"))
            rep.append({"snapshot": p.parent.name, "symbol": t["symbol"], "printed": f["decay_24h_pct"], "repro_lake_asof": r.get("decay_24h_pct"),
                        "repro": r2.get("decay_24h_pct"), "printed_n": f.get("n"), "repro_n": r2.get("n"), "lake_asof_n": r.get("n"),
                        "equal_lake_asof": r.get("decay_24h_pct") == f["decay_24h_pct"], "equal": r2.get("decay_24h_pct") == f["decay_24h_pct"]})
    out["xs_repro"] = {"snapshots": len({r["snapshot"] for r in rep}), "tokens": len(rep), "equal": sum(1 for r in rep if r["equal"]),
                       "equal_lake_asof": sum(1 for r in rep if r["equal_lake_asof"]),
                       "examples": rep[:8], "unequal": [r for r in rep if not r["equal"]][:8]}
    # (b) Binance origins: counts only (decay cost is known at t; no realised value read)
    cnt = {"IS": Counter(), "HO": Counter()}
    iv_mix = {"IS": Counter(), "HO": Counter()}
    syms = D.symbols()
    last_print = []
    for s in syms:
        d = D.build(s, counts_only=True)
        if d.height == 0:
            continue
        last_print.append(int(D.series(s)[0][-1]))
        seg = D.segment_of(d["t"].to_numpy())
        d = d.with_columns(pl.Series("seg", seg)).filter(pl.col("seg") != "")
        for sg in ("IS", "HO"):
            g = d.filter(pl.col("seg") == sg)
            cnt[sg]["origins"] += g.height
            ext = g.filter((pl.col("pct") >= 0.90) | (pl.col("pct") <= 0.10))
            cnt[sg]["extreme"] += ext.height
            cnt[sg]["extreme_last_zero"] += int((ext["last"] == 0).sum())
            cnt[sg]["extreme_switch"] += int(ext["switch"].sum())
            cnt[sg]["extreme_not_full7"] += int((~ext["full7"]).sum())
            e = ext.filter((pl.col("last") != 0) & ~pl.col("switch") & pl.col("full7"))
            cnt[sg]["extreme_missing_24h"] += int((e["n24_act"] != e["n24_exp"]).sum())
            el = D.eligible(g)
            cnt[sg]["eligible"] += el.height
            s_ = np.sign(el["last"].to_numpy())
            cnt[sg]["expected_nonpositive"] += int((s_ * el["decay24"].to_numpy() <= 0).sum())
            cnt[sg]["eligible_top"] += int((el["pct"] >= 0.90).sum())
            cnt[sg]["eligible_bottom"] += int((el["pct"] <= 0.10).sum())
            for k, v in Counter(el["interval_h"].to_list()).items():
                iv_mix[sg][str(k)] += v
            if el.height:
                cnt[sg]["weeks"] = cnt[sg].get("weeks", 0)
    out["binance"] = {"symbols": len(syms), "counts": {k: dict(v) for k, v in cnt.items()}, "interval_mix": {k: dict(v) for k, v in iv_mix.items()},
                      "last_print_median": C.iso(int(np.median(last_print))) if last_print else None,
                      "last_print_max": C.iso(max(last_print)) if last_print else None}
    # (c) metric sanity
    from ai_trader.desk.xs import decay_cost

    out["sanity"] = {"decay_cost_8h_equals_3_terms": abs(decay_cost(0.001, 0.0001, 8, 24) - sum(0.0001 + 0.85 ** j * 0.0009 for j in (1, 2, 3))) < 1e-15,
                     "decay_cost_1h_24_terms": abs(decay_cost(0.001, 0.0, 1, 24) - sum(0.85 ** (j / 8) * 0.001 for j in range(1, 25))) < 1e-15,
                     "log_ratio_nonpositive_realised": "-inf (lowest rank)", "expected_nonpositive": "dropped and counted"}
    return out


def main(argv: list[str] | None = None) -> None:
    a = (argv or sys.argv[1:]) or ["sect"]
    fn = {"sect": sect, "fld": fld, "tier": tier, "decay": decay}[a[0]]
    res = fn()
    p = C.save(f"premise_{a[0]}.json", res)
    print(json.dumps(C.jsonable(res), indent=1)[:6000])
    print("saved", p)


if __name__ == "__main__":
    main()
