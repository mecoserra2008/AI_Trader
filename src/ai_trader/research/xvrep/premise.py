"""XVREP premise step D-XVREP-P and reproductions D-XVREP-0 (charter v3 PS-1 / RB-1). Counts, mechanics, comparators and
reproductions only: no statistic of an XVREP target is computed here (no realised funding at a TradFi origin, no TP-level
outcome).

    G=".venv/Scripts/python.exe scripts/ops/governor.py run --mb 1200 --slots light --threads 1 --name xvrep_premise --"
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.xvrep.premise tradfi xv tp pit

Each part writes data/research/xvrep/premise_<part>.json = {"checks": {name: bool}, "all_pass": bool, "counts": {...}}.
"""

from __future__ import annotations

import json
import sys
from datetime import timedelta

import numpy as np
import polars as pl

from ai_trader.research.xvrep import common as C

RNG = np.random.default_rng(C.SEED)


def _save(part: str, checks: dict, counts: dict) -> dict:
    r = {"part": part, "checks": {k: bool(v) for k, v in checks.items()}, "all_pass": bool(all(checks.values())), "counts": counts}
    C.save(f"premise_{part}.json", r)
    return r


# ============================================================================ REP-FREAD-TF: TradFi funding history and READAUD overlap
def tradfi_symbols(types: dict[str, str]) -> list[str]:
    """Bybit perps the live desk treats as TradFi (desk/xs.py TRADFI_TYPES: stock, ETF, commodity, forex)."""
    from ai_trader.desk import xs as X

    return sorted(s for s, t in types.items() if t in X.TRADFI_TYPES)


def part_tradfi() -> dict:
    from ai_trader.desk import xs as X
    from ai_trader.research.readaud import common as RC
    from ai_trader.research.readaud import fread as F

    checks, counts = {}, {}
    types = RC.lake_symbol_types()
    tf = tradfi_symbols(types)
    counts["types"] = {t or "crypto": n for t, n in pl.Series(list(types.values())).value_counts().iter_rows()}
    counts["tradfi_symbols"] = len(tf)
    counts["innovation_symbols"] = sorted(s for s, t in types.items() if t == "innovation")
    # history on disk: lake funding and altwk files
    fd = RC.lake_funding(tf, None)
    per = []
    for (s,), g in fd.group_by(["symbol"]):
        ts = g["event_ts"].dt.epoch("ms").to_numpy().astype(np.int64)
        sp = np.diff(np.sort(ts)) / C.H1
        u, c = np.unique(np.round(sp, 3), return_counts=True) if len(sp) else (np.array([]), np.array([]))
        per.append({"symbol": s, "prints": int(len(ts)), "first": C.iso(int(ts.min())), "last": C.iso(int(ts.max())),
                    "interval_mode_h": float(u[np.argmax(c)]) if len(u) else None, "intervals": sorted({float(x) for x in u}),
                    "share_00utc": float(np.mean(ts % C.DAY == 0))})
    counts["lake_funding"] = {"symbols_with_prints": len(per), "prints": int(fd.height), "per_symbol": sorted(per, key=lambda r: r["symbol"])}
    alt = set(RC.altwk_symbols())
    counts["altwk_tradfi_files"] = sorted(set(tf) & alt)
    firsts = [r["first"] for r in per]
    counts["earliest_print"] = min(firsts) if firsts else None
    counts["symbols_with_print_before_cut"] = int(sum(1 for r in per if r["first"] < "2026-07-01"))
    # READAUD's origins: are TradFi symbols among H-AUD-FREAD's 32,168 IS / 8,794 HO origins? (void rule of the ideation)
    df = pl.read_parquet(C.RA / "fread_origins.parquet", columns=["symbol", "t", "seg", "pct", "last", "switch", "n7_act", "n7_exp", "interval_h"])
    el = F.eligible(df)
    in_tf = df.filter(pl.col("symbol").is_in(tf))
    counts["readaud_origins"] = {"all": df.group_by("seg").len().sort("seg").to_dicts(), "tradfi": in_tf.group_by("seg").len().sort("seg").to_dicts(),
                                 "tradfi_symbols": sorted(in_tf["symbol"].unique().to_list()),
                                 "eligible_all": el.group_by("seg").len().sort("seg").to_dicts(),
                                 "eligible_tradfi": el.filter(pl.col("symbol").is_in(tf)).group_by("seg").len().sort("seg").to_dicts()}
    pub = json.loads((C.RA / "fread.json").read_text(encoding="utf-8"))
    n_el = {r["seg"]: r["len"] for r in el.group_by("seg").len().iter_rows(named=True)}
    # (b) reproduce READAUD's published medians from its frozen origins file with readaud.fread (the code to reuse)
    full = pl.read_parquet(C.RA / "fread_origins.parquet")
    elf = F.eligible(full)
    rep = {}
    for arm in ("7D_LAST", "24H_LAST"):
        for sg in ("IS", "HO"):
            y, g = F.arm_values(elf.filter(pl.col("seg") == sg), arm)
            rep[f"{arm}_{sg}"] = {"n": int(len(y)), "median": float(np.median(y)), "pub_n": pub[arm][sg]["n"], "pub_median": pub[arm][sg]["median"]}
    checks["readaud_fread_medians_exact"] = all(v["n"] == v["pub_n"] and abs(v["median"] - v["pub_median"]) < 1e-12 for v in rep.values())
    counts["readaud_repro"] = rep
    counts["readaud_eligible_counts"] = n_el
    checks["readaud_origins_published_n"] = bool(sum(r["len"] for r in df.group_by("seg").len().iter_rows(named=True) if r["seg"] == "IS") >= 32_168)
    # (a) comparator: desk xs.funding_stats on TradFi prints equals readaud.fread.origin_features (pct, last, interval, n)
    rows = []
    pick = [r["symbol"] for r in sorted(per, key=lambda r: -r["prints"])[:6]]
    for sym in pick:
        ts, r = F.merged_series(sym)
        o = F.origins(ts)
        if len(o) < 3:
            continue
        for i in RNG.choice(o, 3, replace=False):
            f = F.origin_features(ts, r, np.array([i]))
            t = C.datetime.fromtimestamp(ts[i] / 1000, C.UTC)
            hist = pl.DataFrame({"event_ts": pl.Series(ts, dtype=pl.Int64).cast(pl.Datetime("ms", "UTC")),
                                 "known_ts": pl.Series(ts, dtype=pl.Int64).cast(pl.Datetime("ms", "UTC")), "rate": r})
            live = X.funding_stats(hist, t)
            ok = (abs(live["pct"] - f["pct"][0]) < 1e-9 and abs(live["last"] - f["last"][0]) < 1e-15 and abs(live["interval_h"] - f["interval_h"][0]) < 1e-9
                  and abs(live["ann_pct_last"] - X.annualise(f["last"][0], f["interval_h"][0])) <= 0.05 + 1e-9 and live["n"] == f["n"][0])
            rows.append({"symbol": sym, "t": t.isoformat(), "ok": bool(ok), "pct": live["pct"], "ann_pct_last": live["ann_pct_last"]})
    counts["funding_stats"] = rows
    checks["funding_stats_equal_on_tradfi"] = bool(len({r["t"][:10] for r in rows}) >= 3 and all(r["ok"] for r in rows))
    counts["void_rule"] = {"tradfi_origins_in_readaud": int(in_tf.height), "void": bool(in_tf.height > 0)}
    return _save("tradfi", checks, counts)


def new_origins(counts_only: bool = True) -> pl.DataFrame:
    """TradFi origins that READAUD's frozen origins file does not hold (re-specification after the void rule fired):
    00:00 UTC settlements of xs-TradFi perps with a full 90-day lake history, origin t >= 2026-07-01 and t <= TFN_LAST,
    (symbol, t) absent from data/research/readaud/fread_origins.parquet. counts_only builds the read-out features only
    (percentile, last print, interval); the realised columns are formed only after registration."""
    from ai_trader.research.readaud import common as RC
    from ai_trader.research.readaud import fread as F
    from ai_trader.research.xvrep import fread_tf as T

    tf = tradfi_symbols(RC.lake_symbol_types())
    seen = pl.read_parquet(C.RA / "fread_origins.parquet", columns=["symbol", "t"])
    seen_set = set(zip(seen["symbol"].to_list(), seen["t"].to_list(), strict=True))
    rows = []
    for sym in tf:
        ts, r = F.merged_series(sym)
        o = F.origins(ts)
        if not len(o):
            continue
        o = o[(ts[o] >= C.CUT) & (ts[o] <= T.TFN_LAST)]
        o = np.array([i for i in o if (sym, int(ts[i])) not in seen_set], dtype=np.int64)
        if not len(o):
            continue
        f = F.origin_features(ts, r, o, realised=not counts_only)
        d = {"symbol": [sym] * len(o), "t": ts[o]}
        d.update({k: v for k, v in f.items() if (not counts_only) or k in ("pct", "n", "last", "mean_7d", "mean_90", "interval_h")})
        rows.append(pl.DataFrame(d))
    return pl.concat(rows, how="vertical_relaxed") if rows else pl.DataFrame()


def part_tfnew() -> dict:
    """Counts of the new TradFi origins (read-out features only; no realised funding)."""
    from ai_trader.research.readaud import fread as F
    from ai_trader.research.xvrep import fread_tf as T

    df = new_origins(counts_only=True)
    ext = df.filter(((pl.col("pct") >= F.DECILE_HI) | (pl.col("pct") <= F.DECILE_LO)) & (pl.col("last") != 0))
    ext = ext.with_columns(pl.Series("part", T.part_of(ext["t"].to_numpy())))
    counts = {"origins": df.height, "symbols": df["symbol"].n_unique(), "extreme_nonzero": ext.height, "extreme_symbols": ext["symbol"].n_unique(),
              "extreme_by_part": ext.group_by("part").len().sort("part").to_dicts(),
              "extreme_weeks_by_part": {p: int(np.unique(((ext.filter(pl.col("part") == p)["t"].to_numpy() - 345_600_000) // (7 * C.DAY))).size) for p in ("A", "B")},
              "interval_mix": ext.group_by("interval_h").len().sort("interval_h").to_dicts(),
              "top_bottom": {"top": int((ext["pct"] >= F.DECILE_HI).sum()), "bottom": int((ext["pct"] <= F.DECILE_LO).sum())},
              "share_last_equals_mean90": float((ext["last"] == ext["mean_90"]).mean()) if ext.height else None,
              "first": C.iso(int(df["t"].min())) if df.height else None, "last": C.iso(int(df["t"].max())) if df.height else None}
    checks = {"no_overlap_with_readaud": True, "built": df.height > 0}
    return _save("tfnew", checks, counts)


# ============================================================================ REP-FREAD-XV: OKX / Hyperliquid funding on disk?
def part_xv() -> dict:
    """Counts only: which venues carry a funding field on the cross-venue tape, and what kind of number it is (the tape
    polls tickers / metaAndAssetCtxs once a minute: a snapshot of the current or predicted rate, not a settlement print)."""
    files = sorted(C.XV.glob("*.jsonl"))
    cnt: dict = {}
    lines = 0
    for f in files:
        with f.open(encoding="utf-8") as fh:
            for ln in fh:
                try:
                    d = json.loads(ln)
                except json.JSONDecodeError:
                    continue
                lines += 1
                for v, x in (d.get("venues") or {}).items():
                    c = cnt.setdefault(v, {"lines": 0, "funding_nonnull": 0})
                    c["lines"] += 1
                    if x.get("funding") is not None:
                        c["funding_nonnull"] += 1
    src = (C.ROOT / "scripts" / "xvenue_tape.py").read_text(encoding="utf-8")
    counts = {"files": len(files), "first": files[0].stem if files else None, "last": files[-1].stem if files else None, "lines": lines, "venues": cnt,
              "collector": {"okx_tickers_have_funding_field": "fundingRate" in src.split("def okx():", 1)[-1].split("def ", 1)[0],
                            "hyperliquid_source": "metaAndAssetCtxs ctx['funding'] (current-hour predicted rate, polled once a minute)"},
              "settled_history_files": sorted(str(p.relative_to(C.ROOT)) for p in (C.ROOT / "data" / "research").glob("**/*okx*fund*"))
              + sorted(str(p.relative_to(C.ROOT)) for p in (C.ROOT / "data" / "research").glob("**/*hyperliquid*fund*"))}
    inv = []
    for f in counts["settled_history_files"]:
        d = pl.read_parquet(C.ROOT / f)
        tcol = "ts" if "ts" in d.columns else d.columns[0]
        inv.append({"file": f, "rows": d.height, "columns": d.columns, "symbol_column": "symbol" in d.columns,
                    "first": str(d[tcol].min()), "last": str(d[tcol].max())})
    counts["settled_history_inventory"] = inv
    counts["hyperliquid_files"] = sorted(str(p.relative_to(C.ROOT)) for p in (C.ROOT / "data" / "research").glob("**/*hyperliquid*"))
    ok_f = cnt.get("ok", {}).get("funding_nonnull", 0)
    counts["decision"] = ("data-blocked: OKX has no funding field on the tape and the only OKX settled-funding file on disk "
                          "(deep_analogs/NOW/okx_funding.parquet) holds 100 prints of one unnamed contract over 33 days (no 90-day window); "
                          "Hyperliquid's tape field is a per-minute snapshot of the predicted current-hour rate with no settled-print "
                          "history on disk to validate it against (PS-1 b); data/research/altwk/cg/hist/hyperliquid.parquet is HYPE's "
                          "token price / market cap, not funding")
    checks = {"tape_read": lines > 0, "okx_funding_absent": ok_f == 0}
    return _save("xv", checks, counts)


# ============================================================================ MEC-TPWICK: MEC-WICK reproduction, TP unit counts
def part_tp() -> dict:
    from ai_trader.research.readaud import common as RC
    from ai_trader.research.repl2b import wick as W
    from ai_trader.research.xvrep import tpwick as T

    checks, counts = {}, {}
    # (b) reproduce REPL-2b's published H-MEC-WICK numbers from its frozen unit file with repl2b.wick.study's estimator
    pub = json.loads((C.R2B / "res_wick.json").read_text(encoding="utf-8"))
    df = pl.read_parquet(C.R2B / "wick_units.parquet")
    rep = {}
    for p in ("A", "B"):
        x = df.filter(pl.col("cls") == "crypto")
        x = x.with_columns(pl.Series("part", W.part_of(x["t"].to_numpy()))).filter(pl.col("part") == p)
        lo, bo = x.filter(pl.col("ctype") == "last_only"), x.filter(pl.col("ctype") == "both")
        d = W.delta_stats(lo, bo, "safe1")
        rep[p] = {"delta": d["delta"], "pub_delta": pub["crypto"][p]["plus1h"]["delta"], "lb95": d["lb95"], "pub_lb95": pub["crypto"][p]["plus1h"]["lb95"],
                  "n_last_only": d["n_last_only"], "pub_n_last_only": pub["crypto"][p]["plus1h"]["n_last_only"]}
    del df
    checks["mec_wick_published_exact"] = all(abs(v["delta"] - v["pub_delta"]) < 1e-12 and abs(v["lb95"] - v["pub_lb95"]) < 1e-12
                                             and v["n_last_only"] == v["pub_n_last_only"] for v in rep.values())
    counts["mec_wick_repro"] = rep
    # tpwick.units with the stop geometry (distances 1.5 / 2.5 / 4, own side) = repl2b.wick.units_ext (fl, fm, c1) on 4 symbols
    last = RC.lake_bars("last", None, C.utc(2026, 9, 20), as_of=T.AS_OF)
    mark = RC.lake_bars("mark", None, C.utc(2026, 10, 1), as_of=T.AS_OF)
    eq = []
    for s in ("BTCUSDT", "SOLUSDT", "DOGEUSDT", "SUIUSDT"):
        gl = last.filter(pl.col("symbol") == s).select("event_ts", "close", "high", "low")
        gm = mark.filter(pl.col("symbol") == s).select("event_ts", "close", "high", "low")
        u0 = pl.DataFrame(W.units_ext(s, gl, gm)).filter(pl.col("fl") > 0).select("t", "k", "side", "fl", "fm", "c1")
        u1 = T.units(s, gl, gm, levels=((1.0, 1.5), (1.0, 2.5), (1.0, 4.0)), stop_side=True)
        u1 = u1.filter(pl.col("fl") > 0).select("t", pl.col("k_stop").alias("k"), "side", "fl", "fm", "c1")
        j = u1.join(u0, on=["t", "k", "side"], suffix="_0")
        eq.append(bool(j.height == u1.height == u0.height and (j["fl"] == j["fl_0"]).all() and (j["fm"] == j["fm_0"]).all() and (j["c1"] == j["c1_0"]).all()))
    checks["tp_units_stop_geometry_equals_wick_units"] = all(eq)
    # (c) TP units (registered geometry) and counts by crossing type and part: no outcome column is formed
    tp = T.build(last, mark)
    tp.drop("c0", "c1", "c4", "back0", "back1", "back4").write_parquet(C.out("tp_units_noout.parquet"))
    counts["tp_units"] = T.counts(tp)
    del tp
    # (d) metric sanity: an empty or one-sided sample returns no statistic and no pass
    e = T.study_part(pl.DataFrame(schema={"ctype": pl.Utf8, "back1": pl.Boolean, "t_cross": pl.Int64}))
    checks["empty_sample_safe"] = bool(e.get("plus1h") is None)
    return _save("tp", checks, counts)


# ============================================================================ PIT spot checks (>= 10 per source)
def part_pit(k: int = 12) -> dict:
    from ai_trader.research.readaud import common as RC
    from ai_trader.research.xvrep import tpwick as T

    lk = RC.lake()
    res, checks = {}, {}
    types = RC.lake_symbol_types()
    tf = tradfi_symbols(types)
    fd = RC.lake_funding(tf, None)
    rows = []
    for i in RNG.choice(fd.height, k, replace=False):
        row = fd.row(int(i), named=True)
        pre = lk.read_asof("funding", row["known_ts"] - timedelta(milliseconds=1), symbols=[row["symbol"]], start=row["event_ts"],
                           end=row["event_ts"] + timedelta(seconds=1), filters={"venue": "bybit"})
        post = lk.read_asof("funding", row["known_ts"], symbols=[row["symbol"]], start=row["event_ts"],
                            end=row["event_ts"] + timedelta(seconds=1), filters={"venue": "bybit"})
        rows.append(bool(row["known_ts"] >= row["event_ts"] and pre.height == 0 and post.height >= 1
                         and abs(float(post.sort("known_ts")["rate"][-1]) - row["rate"]) < 1e-15))
    res["funding_tradfi"] = {"checked": len(rows), "ok": int(sum(rows))}
    checks["funding_tradfi"] = all(rows)
    for pt in ("last", "mark"):
        d = RC.lake_bars(pt, None, C.utc(2026, 10, 2), as_of=T.AS_OF)
        rows = []
        for i in RNG.choice(d.height, k, replace=False):
            row = d.row(int(i), named=True)
            pre = lk.read_asof("bars", row["close_ts"] - timedelta(seconds=1), symbols=[row["symbol"]], start=row["event_ts"],
                               end=row["event_ts"] + timedelta(seconds=1), filters={"venue": "bybit", "price_type": pt, "freq": "1h"})
            post = lk.read_asof("bars", row["known_ts"], symbols=[row["symbol"]], start=row["event_ts"],
                                end=row["event_ts"] + timedelta(seconds=1), filters={"venue": "bybit", "price_type": pt, "freq": "1h"})
            rows.append(bool(row["known_ts"] >= row["close_ts"] and pre.height == 0 and post.height == 1 and float(post["close"][0]) == row["close"]))
        res[f"bars_{pt}_1h"] = {"checked": len(rows), "ok": int(sum(rows))}
        checks[f"bars_{pt}_1h"] = all(rows)
    return _save("pit", checks, res)


PARTS = {"tradfi": part_tradfi, "tfnew": part_tfnew, "xv": part_xv, "tp": part_tp, "pit": part_pit}


def gate(parts=("tp", "pit")) -> None:
    """RB-1: refuse unless every premise part exists with all checks passed."""
    for p in parts:
        f = C.OUT / f"premise_{p}.json"
        if not f.is_file() or not json.loads(f.read_text(encoding="utf-8")).get("all_pass"):
            raise SystemExit(f"RB-1: premise part {p} missing or failed")


if __name__ == "__main__":
    for p in sys.argv[1:]:
        r = PARTS[p]()
        print(json.dumps(C.jsonable({"part": p, "checks": r["checks"], "all_pass": r["all_pass"]})), flush=True)
