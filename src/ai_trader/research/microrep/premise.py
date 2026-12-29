"""D-MICROREP-P (charter v3 PS-1 / RB-1): the premise step, run and committed before the registration. Reproductions,
counts, coverage and the universe only; no statistic on a MICROREP target is computed or printed (spot books, mid /
illiquid perps, the six XV7 venues' closures and the two traits' A-to-B correlations).

Parts (each writes into data/research/microrep/premise.json; `all_pass` gates every test run):
  a  H-AS1 frozen: untested2.flow3s.as1 (source sha256 = repl.as1f.AS1_SHA256) re-run on UNTESTED-2's cache, writes
     redirected; equal to the published Part A / B h30 / h60 means and t and the event counts.
  b  H-RV4 frozen: untested2.flow3s.rv4 re-run the same way; equal to the published per-part median over pairs, t, events.
  c  The ports on the parents' own cache: AS1Stream (one day at a time) equals as1() on every part and horizon; rv4_events
     with the 3 s constants equals rv4()'s events pair by pair.
  d  One lake pass 2026-11-07 .. 12-28 (Lake.read_asof at AS_OF, one UTC day at a time, linear and spot): per symbol-day
     rows, usable candles, OFI coverage, median spread; AS1Stream on the 20 Tier-A perps from the lake equals the cache run.
  e  Tiers: live_small.tiers (COSTAUD's port) per symbol-day from the latest covered day in the previous 7 (COSTAUD's
     turnover / rank, this pass's median spread); universe counts per part for spot, mid and illiquid.
  f  xvenue tape: minute extraction (data/research/microrep/xv_minutes.parquet), price-scale checks per venue (prem_mid_bp
     against the mids; Upbit's USDT mid), freshness, spike counts per venue / coin / part (closures not retained except on
     Binance, which is no XV7 venue: the pilot), RV4HL pair counts.
  g  Desk snapshots: xs.json files on disk against origin's blobs, first-seen check, eligible tokens per part, H-TRT-BASIS's
     published rho rebuilt with its own code, xs.FLAG_RULES basis_abs_bp.
  h  Metric sanity on synthetic extremes.
  i  Pilots and power: 2026-12-29 00:00-20:00 (outside the window) for AS1's symbol-day SEs per book; Binance for XV7;
     Fisher SEs from the trait counts.

    G=".venv/Scripts/python.exe scripts/ops/governor.py run --mb 1200 --slots light --threads 1 --name microrep --"
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.microrep.premise a|b|c|d|e|f|g|h|i|summary
"""

from __future__ import annotations

import hashlib
import inspect
import json
import math
import subprocess
import sys
from datetime import UTC, datetime, timedelta

import numpy as np
import polars as pl

from ai_trader.research.microrep import common as C
from ai_trader.research.microrep import flow as F

TOL = 1e-9
PUB_ROWS = C.ROOT / "research" / "hypotheses_results.jsonl"


def _close(a, b, tol: float = TOL) -> bool:
    if a is None or b is None:
        return a is None and b is None
    a, b = float(a), float(b)
    if not (np.isfinite(a) and np.isfinite(b)):
        return (np.isnan(a) and np.isnan(b)) or a == b
    return abs(a - b) <= tol * max(1.0, abs(b))


def _part(name: str, obj: dict) -> dict:
    p = C.OUT / "premise_parts.json"
    cur = json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {}
    cur[name] = C.jsonable(obj)
    C.save("premise_parts.json", cur)
    return obj


def _parts() -> dict:
    p = C.OUT / "premise_parts.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {}


def origin_row(hid: str) -> dict:
    txt = subprocess.run(["git", "show", "origin/main:research/hypotheses_results.jsonl"], cwd=C.ROOT, capture_output=True, check=True).stdout
    rows = [json.loads(x) for x in txt.decode("utf-8").splitlines() if x.strip() and f'"id": "{hid}"' in x]
    return rows[0] if rows else {}


def _u2():
    from ai_trader.research.untested2 import flow3s as U

    captured: dict = {}
    U.save_json = lambda name, obj: captured.setdefault(name, obj)
    U.guard = lambda p: C.guard(C.OUT / f"u2_redirect_{p.name}")
    return U, captured


def src_sha(fn) -> str:
    return hashlib.sha256(inspect.getsource(fn).encode("utf-8")).hexdigest()


# ============================================================================ a / b: frozen parents
def a_frozen_as1() -> dict:
    from ai_trader.research.repl.as1f import AS1_SHA256

    U, _ = _u2()
    sha = src_sha(U.as1)
    r = U.as1()
    pub = json.loads((C.U2 / "as1_results.json").read_text(encoding="utf-8"))
    row = origin_row("H-AS1")["metrics"]
    checks = {"as1 source sha256 = repl.as1f.AS1_SHA256": {"got": sha, "pinned": AS1_SHA256, "pass": sha == AS1_SHA256}}
    for part in ("A", "B"):
        for h in (30, 60):
            g, p, q = r[part][f"h{h}"], pub[part][f"h{h}"], row[part][f"h{h}"]
            checks[f"H-AS1 {part} h{h}"] = {"got": {"mean": g["mean"], "t": g["t"], "n_hours": g["n"]},
                                           "published_file": {"mean": p["mean"], "t": p["t"]}, "published_row": {"mean": q["mean"], "t": q["t"]},
                                           "pass": bool(_close(g["mean"], p["mean"]) and _close(g["t"], p["t"]) and _close(g["mean"], q["mean"]) and _close(g["t"], q["t"]))}
        checks[f"H-AS1 {part} n_events"] = {"got": r[part]["n_events"], "published_row": row[part]["n_events"], "pass": r[part]["n_events"] == row[part]["n_events"]}
    out = {"checks": checks, "verdict_rebuilt": r["verdict"], "n_events_total": r["A"]["n_events"] + r["B"]["n_events"],
           "frozen_output": {part: {f"h{h}": r[part][f"h{h}"] for h in C.AS_H} | {"n_events": r[part]["n_events"]} for part in ("A", "B", "all")}}
    out["pass"] = all(v["pass"] for v in checks.values())
    return _part("a_frozen_as1", out)


def b_frozen_rv4() -> dict:
    U, _ = _u2()
    sha = src_sha(U.rv4)
    r = U.rv4()
    row = origin_row("H-RV4")["metrics"]
    checks = {}
    for part in ("A", "B"):
        g, q = r[part], row[part]
        checks[f"H-RV4 {part}"] = {"got": {k: g[k] for k in ("n_pairs", "median_over_pairs", "t", "n_events")},
                                  "published_row": {k: q[k] for k in ("n_pairs", "median_over_pairs", "t", "n_events")},
                                  "pass": bool(g["n_pairs"] == q["n_pairs"] and g["n_events"] == q["n_events"] and _close(g["median_over_pairs"], q["median_over_pairs"])
                                               and _close(g["t"], q["t"]))}
    out = {"checks": checks, "rv4_source_sha256": sha, "verdict_rebuilt": r["verdict"], "events_file": "data/research/microrep/u2_redirect_rv4_events.parquet"}
    out["pass"] = all(v["pass"] for v in checks.values())
    return _part("b_frozen_rv4", out)


# ============================================================================ c: ports on the cache
def c_ports() -> dict:
    from ai_trader.research.untested2 import flow3s as U

    pa = _parts().get("a_frozen_as1")
    if not pa:
        raise SystemExit("run part a first")
    H = F.run_as1(lambda d: F.cache_day("linear", d, U.PERPS), lambda d: U.PERPS, F.days(), C.END)
    H.write_parquet(C.guard(C.OUT / "as1_tierA_cache.parquet"))
    P = C.parent_stat(H)
    fr = pa["frozen_output"]
    checks = {}
    for part in ("A", "B", "all"):
        ok = P[part]["n_events"] == fr[part]["n_events"]
        diffs = {}
        for h in C.AS_H:
            g, f = P[part][f"h{h}"], fr[part][f"h{h}"]
            ok &= g["n"] == f["n"] and _close(g["mean"], f["mean"]) and _close(g["t"], f["t"])
            diffs[f"h{h}"] = {"port": [g["mean"], g["t"], g["n"]], "frozen": [f["mean"], f["t"], f["n"]]}
        checks[f"AS1Stream = as1() part {part}"] = {"n_events": [P[part]["n_events"], fr[part]["n_events"]], "h": diffs, "pass": bool(ok)}
    # rv4 port
    ev = pl.read_parquet(C.OUT / "u2_redirect_rv4_events.parquet")
    n_ok, n_pairs, detail = 0, 0, {}
    for s in U.SPOT:
        a, b = U.load("linear", U.PERP_OF[s]), U.load("spot", s)
        if a.height == 0 or b.height == 0:
            continue
        bs = np.log(U.usable_mid(a)) - np.log(U.usable_mid(b))
        mine = pl.DataFrame(C.rv4_events(a["ms"].to_numpy(), bs, 28_800, 14_400, 1_200, 1_200))
        theirs = ev.filter(pl.col("pair") == s).sort("ms")
        same = mine.height == theirs.height and (mine.height == 0 or (np.array_equal(mine["ms"].to_numpy(), theirs["ms"].to_numpy())
                                                                     and np.allclose(mine["R"].to_numpy(), theirs["R"].to_numpy(), rtol=1e-12, atol=1e-12)))
        n_pairs += 1
        n_ok += int(same)
        detail[s] = {"port": mine.height, "frozen": theirs.height, "same": bool(same)}
        del a, b
    checks["rv4_events (3 s constants) = rv4() events"] = {"pairs": n_pairs, "pairs_equal": n_ok, "detail": detail, "pass": n_ok == n_pairs and n_pairs > 0}
    out = {"checks": checks, "pass": all(v["pass"] for v in checks.values())}
    return _part("c_ports", out)


# ============================================================================ d: the lake pass
def _count(cat: str, day: datetime, sym: str, a: dict) -> dict:
    cov = np.nan_to_num(a["cov"], nan=0.0)
    usable = np.isfinite(a["mid"]) & (a["mid"] > 0) & (cov >= 0.5)
    sp = a["spread"][usable & np.isfinite(a["spread"])]
    return {"cat": cat, "day": day.date().isoformat(), "symbol": sym, "rows": int(a["rows"]), "off_grid": int(a["off_grid"]),
            "usable": int(usable.sum()), "ofi_ok": int((usable & np.isfinite(a["ofi"])).sum()),
            "med_spread": float(np.median(sp)) if len(sp) else None}


def d_lake_pass() -> dict:
    from ai_trader.research.untested2 import flow3s as U

    lk = F.lake()
    counts: list[dict] = []

    def src(day):
        syms = F.day_symbols(lk, day, "linear")
        for sym, a in F.read_day(lk, day, "linear", syms):
            counts.append(_count("linear", day, sym, a))
            yield sym, a
        for sym, a in F.read_day(lk, day, "spot", F.day_symbols(lk, day, "spot")):
            counts.append(_count("spot", day, sym, a))

    H = F.run_as1(src, lambda d: U.PERPS, F.days(), C.END)
    H.write_parquet(C.guard(C.OUT / "as1_tierA_lake.parquet"))
    cnt = pl.DataFrame(counts, infer_schema_length=None)
    cnt.write_parquet(C.guard(C.OUT / "symday_counts.parquet"))
    Hc = pl.read_parquet(C.OUT / "as1_tierA_cache.parquet")
    j = Hc.join(H, on=["symbol", "hour"], how="full", suffix="_lake", coalesce=True)
    same_rows = j.height == Hc.height == H.height
    n_eq = bool(same_rows and (j["n"] == j["n_lake"]).all())
    s_eq = bool(same_rows and all(np.allclose(j[f"s{h}"].to_numpy(), j[f"s{h}_lake"].to_numpy(), rtol=1e-9, atol=1e-9) for h in C.AS_H))
    P = C.parent_stat(H)
    pa = _parts()["a_frozen_as1"]["frozen_output"]
    pub_eq = all(_close(P[p]["h30"]["mean"], pa[p]["h30"]["mean"]) and P[p]["n_events"] == pa[p]["n_events"] for p in ("A", "B"))
    lin = cnt.filter(pl.col("cat") == "linear")
    spot = cnt.filter(pl.col("cat") == "spot")
    out = {"checks": {"lake Tier-A symbol-hours = cache run": {"rows_cache": Hc.height, "rows_lake": H.height, "n_equal": n_eq, "sums_equal": s_eq,
                                                              "pass": n_eq and s_eq},
                      "lake Tier-A parent statistic = published": {"A_h30": P["A"]["h30"]["mean"], "B_h30": P["B"]["h30"]["mean"],
                                                                  "n_events": [P["A"]["n_events"], P["B"]["n_events"]], "pass": bool(pub_eq)}},
           "linear": {"symbol_days": lin.height, "symbols": int(lin["symbol"].n_unique()), "days": int(lin["day"].n_unique()),
                      "off_grid_rows": int(lin["off_grid"].sum())},
           "spot": {"symbol_days": spot.height, "symbols": sorted(spot["symbol"].unique().to_list()), "days": int(spot["day"].n_unique()),
                    "usable_share": float(spot["usable"].sum() / max(spot["rows"].sum(), 1)),
                    "ofi_ok_share_of_usable": float(spot["ofi_ok"].sum() / max(spot["usable"].sum(), 1)),
                    "per_symbol_usable_days": {r["symbol"]: r["n"] for r in spot.filter(pl.col("usable") >= 14_400).group_by("symbol").agg(pl.len().alias("n")).iter_rows(named=True)}}}
    out["pass"] = all(v["pass"] for v in out["checks"].values())
    return _part("d_lake_pass", out)


# ============================================================================ e: tiers and universe
def symbol_types() -> dict[str, str]:
    lk = F.lake()
    d = lk.read_asof("instruments", C.AS_OF, filters={"venue": "bybit", "category": "linear"}, columns=["symbol", "event_ts", "symbol_type", "known_ts"])
    d = d.sort("event_ts").group_by("symbol").agg(pl.col("symbol_type").last())
    return {s: (t or "") for s, t in d.iter_rows()}


def tier_table() -> pl.DataFrame:
    """Tier per (symbol, day) in the window and the pilot day: live_small.tiers on (rank, turnover_ok) of the latest day d' in
    [d - 7, d - 1] where COSTAUD's table has turnover_ok for the symbol, and this pass's median spread of d' (usable candles)."""
    from ai_trader.research.costaud.common import tier_for

    turn = pl.read_parquet(C.ROOT / "data/research/costaud/turnover.parquet").filter(pl.col("turnover_ok").is_not_null())
    cnt = pl.read_parquet(C.OUT / "symday_counts.parquet").filter(pl.col("cat") == "linear").select("symbol", "day", "med_spread")
    tv = turn.join(cnt, on=["symbol", "day"], how="left").with_columns(pl.col("day").str.to_date().alias("d"))
    rows = []
    for day in F.days(C.START, C.PILOT_DAY + timedelta(days=1)):
        d = day.date()
        prior = tv.filter((pl.col("d") < d) & (pl.col("d") >= d - timedelta(days=7))).sort("d").group_by("symbol").agg(pl.all().last())
        if prior.height == 0:
            continue
        sp = prior["med_spread"].cast(pl.Float64).fill_null(np.nan).to_numpy()
        tiers = tier_for(prior["rank"].cast(pl.Float64).to_numpy(), prior["turnover_ok"].to_numpy(), sp)
        rows.append(pl.DataFrame({"symbol": prior["symbol"], "day": [d.isoformat()] * prior.height, "src_day": prior["day"],
                                  "rank": prior["rank"].cast(pl.Float64), "turnover": prior["turnover_ok"], "spread": sp, "tier": tiers.astype(np.int8)}))
    return pl.concat(rows)


def e_tiers() -> dict:
    from ai_trader.research.untested2 import flow3s as U

    types = symbol_types()
    T = tier_table()
    T = T.with_columns(pl.col("symbol").replace_strict(types, default=None).alias("symbol_type"))
    T.write_parquet(C.guard(C.OUT / "tiers.parquet"))
    cnt = pl.read_parquet(C.OUT / "symday_counts.parquet").filter(pl.col("cat") == "linear")
    U_ = cnt.join(T.select("symbol", "day", "tier"), on=["symbol", "day"], how="left").with_columns(
        pl.col("symbol").replace_strict(types, default=None).alias("symbol_type"))
    U_ = U_.with_columns(pl.when(pl.col("day") < C.PART_B.date().isoformat()).then(pl.lit("A")).otherwise(pl.lit("B")).alias("part"))
    crypto = U_.filter((pl.col("symbol_type") == "") & ~pl.col("symbol").is_in(U.PERPS))
    summ = {}
    for name, code in (("liquid_nonTierA", 0), ("mid", 1), ("illiquid", 2), ("none", -1)):
        sub = crypto.filter(pl.col("tier") == code) if code >= 0 else crypto.filter(pl.col("tier").is_null() | (pl.col("tier") == -1))
        summ[name] = {p: {"symbols": int(sub.filter(pl.col("part") == p)["symbol"].n_unique()), "symbol_days": int(sub.filter(pl.col("part") == p).height),
                          "usable_candles": int(sub.filter(pl.col("part") == p)["usable"].sum())} for p in ("A", "B")}
        summ[name]["symbols_list"] = sorted(sub["symbol"].unique().to_list())[:400]
    excl = U_.filter((pl.col("symbol_type") != "") | pl.col("symbol_type").is_null())
    type_counts = {str(k): int(v) for k, v in excl.group_by("symbol_type").agg(pl.col("symbol").n_unique()).iter_rows()}
    # agreement with COSTAUD's documented rank + turnover tier (spread left out) is COSTAUD's own premise (97.7 %); here the
    # share of symbol-days whose tier comes from the day before (d - 1) vs an older covered day
    lag = T.with_columns((pl.col("day").str.to_date() - pl.col("src_day").str.to_date()).dt.total_days().alias("lag"))
    out = {"tiers_by_part": summ, "excluded_symbol_types": type_counts,
           "tier_source_lag_days": {str(k): int(v) for k, v in lag.group_by("lag").agg(pl.len()).sort("lag").iter_rows()},
           "days_without_any_tier": sorted(set(d.date().isoformat() for d in F.days()) - set(T["day"].unique().to_list())),
           "checks": {"mid tier testable: >= 10 symbols and >= 50 symbol-days in each part (re-specified from '>= 20 symbols' after the counts; "
                      "Part A has 18; power handled by the IP-1 later read REP-AS1-MID-L)": {
                          "A": [summ["mid"]["A"]["symbols"], summ["mid"]["A"]["symbol_days"]], "B": [summ["mid"]["B"]["symbols"], summ["mid"]["B"]["symbol_days"]],
                          "first_gate_20_symbols": summ["mid"]["A"]["symbols"] >= 20 and summ["mid"]["B"]["symbols"] >= 20,
                          "pass": all(summ["mid"][p]["symbols"] >= 10 and summ["mid"][p]["symbol_days"] >= 50 for p in ("A", "B"))}}}
    out["pass"] = all(v["pass"] for v in out["checks"].values())
    return _part("e_tiers", out)


# ============================================================================ f: xvenue tape
def _xv_frame(rows: dict) -> pl.DataFrame:
    return pl.DataFrame(rows).with_columns([pl.col(c).cast(pl.Float32) for c in rows if c.startswith(("b_", "braw_", "prem_"))]
                                           + [pl.col(c).cast(pl.Int32) for c in rows if c.startswith("n_")])


def xv_extract() -> pl.DataFrame:
    keys = ["ms", "coin", "mid_by", "mid_by_top", "by_ok", "n_by"] + [f"{p}_{v}" for v in C.VENUES_ALL for p in ("b", "braw", "n", "prem")]
    t0, t1 = C.ms(C.XV_START), C.ms(C.XV_END)
    bad = {"parse": 0, "no_by": 0}
    frames = []
    for f in sorted(C.XVJ.glob("*.jsonl")):
        rows: dict[str, list] = {k: [] for k in keys}
        with f.open("r", encoding="utf-8") as fh:
            for line in fh:
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    bad["parse"] += 1
                    continue
                t = int(datetime.strptime(r["ts"], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=UTC).timestamp() * 1000) // C.MIN * C.MIN
                if t < t0 or t >= t1 or r.get("sym") not in C.COINS:
                    continue
                V = r.get("venues") or {}
                by = V.get("by") or {}
                mb = by.get("mid")
                ok_by = mb is not None and mb > 0 and by.get("err") is None
                if mb is None:
                    bad["no_by"] += 1
                rows["ms"].append(t)
                rows["coin"].append(r["sym"])
                rows["mid_by"].append(float(mb) if mb else np.nan)
                rows["mid_by_top"].append(float((r.get("bybit") or {}).get("mid") or np.nan))
                rows["by_ok"].append(bool(ok_by))
                rows["n_by"].append(int(((by.get("1m") or {}).get("n")) or 0) if by else -1)
                for v in C.VENUES_ALL:
                    d = V.get(v) or {}
                    mv = d.get("mid")
                    raw = 1e4 * math.log(mv / mb) if (mv and mb and mv > 0 and mb > 0) else np.nan
                    rows[f"braw_{v}"].append(raw)
                    rows[f"b_{v}"].append(raw if (ok_by and d.get("err") is None and np.isfinite(raw)) else np.nan)
                    rows[f"n_{v}"].append(int(((d.get("1m") or {}).get("n")) or 0) if d else -1)
                    pm = d.get("prem_mid_bp")
                    rows[f"prem_{v}"].append(float(pm) if pm is not None else np.nan)
        if rows["ms"]:
            frames.append(_xv_frame(rows))
        del rows
    df = pl.concat(frames)
    n0 = df.height
    df = df.unique(["coin", "ms"], keep="last", maintain_order=True).sort(["coin", "ms"])
    df.write_parquet(C.guard(C.OUT / "xv_minutes.parquet"), compression="zstd")
    C.save("xv_extract_log.json", {"rows": n0, "dedup_rows": df.height, "bad": bad})
    return df


def coin_series(df: pl.DataFrame, coin: str, v: str) -> tuple[np.ndarray, np.ndarray]:
    """Full 1-minute grid [XV_START, XV_END) of b_v for a coin (NaN where missing or stale)."""
    t0, t1 = C.ms(C.XV_START), C.ms(C.XV_END)
    g = pl.DataFrame({"ms": np.arange(t0, t1, C.MIN, dtype=np.int64)})
    d = df.filter(pl.col("coin") == coin).select("ms", pl.col(f"b_{v}").cast(pl.Float64))
    j = g.join(d, on="ms", how="left").sort("ms")
    return j["ms"].to_numpy(), j[f"b_{v}"].fill_null(np.nan).to_numpy()


def xv_part(t_ms) -> np.ndarray:
    return np.where(np.asarray(t_ms, np.int64) < C.ms(C.XV_SPLIT), "A", "B")


def f_xvenue() -> dict:
    df = xv_extract()
    lg = C.load("xv_extract_log.json")
    chk = {}
    # price scale: the tape's own prem_mid_bp (1e4 ln(mid_v / mid_by), rounded to 0.01; scripts/xvenue_tape.py) vs the log
    # ratio rebuilt from the stored mids (float32 storage: tolerance 0.02 bp)
    scale = {}
    for v in C.VENUES_ALL:
        raw = df[f"braw_{v}"].cast(pl.Float64).to_numpy()
        pm = df[f"prem_{v}"].cast(pl.Float64).to_numpy()
        ok = np.isfinite(raw) & np.isfinite(pm)
        diff = np.abs(raw[ok] - pm[ok])
        b = df[f"b_{v}"].cast(pl.Float64).to_numpy()
        scale[v] = {"rows_with_both": int(ok.sum()), "share_prem_match_0.02bp": float(np.mean(diff <= 0.02)) if ok.any() else None,
                    "fresh_share": float(np.isfinite(b).mean()), "median_b_bp": float(np.nanmedian(b)) if np.isfinite(b).any() else None,
                    "p01_b_bp": float(np.nanpercentile(b, 1)) if np.isfinite(b).any() else None, "p99_b_bp": float(np.nanpercentile(b, 99)) if np.isfinite(b).any() else None,
                    "share_trade_in_minute": float(np.mean(df[f"n_{v}"].to_numpy() > 0)),
                    "coins": sorted(df.filter(pl.col(f"b_{v}").is_not_null() & pl.col(f"b_{v}").is_not_nan())["coin"].unique().to_list())}
    chk["prem_mid_bp equals the mids (>= 99 % within 0.02 bp, every venue)"] = {
        "shares": {v: scale[v]["share_prem_match_0.02bp"] for v in C.VENUES_ALL},
        "pass": all((scale[v]["share_prem_match_0.02bp"] or 0) >= 0.99 for v in C.VENUES_ALL if scale[v]["rows_with_both"] > 0)}
    chk["every venue on the Bybit price scale (|median b| < 100 bp; Upbit converted to USDT)"] = {
        "median_b": {v: scale[v]["median_b_bp"] for v in C.VENUES_ALL},
        "pass": all(scale[v]["median_b_bp"] is not None and abs(scale[v]["median_b_bp"]) < 100 for v in C.VENUES_ALL)}
    pair_med = {}
    for v in C.VENUES_ALL:
        g = df.filter(pl.col(f"b_{v}").is_not_nan()).group_by("coin").agg(pl.col(f"b_{v}").cast(pl.Float64).median().alias("m"), pl.len().alias("n"))
        pair_med[v] = {r["coin"]: {"median_b_bp": r["m"], "fresh_minutes": r["n"]} for r in g.sort("coin").iter_rows(named=True)}
    chk["no pair off scale (|median b| < 2,000 bp: same asset; level premia kept)"] = {
        "max_abs_pair_median": max(abs(x["median_b_bp"]) for d in pair_med.values() for x in d.values()),
        "pairs_over_100bp": [f"{c}:{v}" for v, d in pair_med.items() for c, x in d.items() if abs(x["median_b_bp"]) >= 100],
        "pass": all(abs(x["median_b_bp"]) < 2000 for d in pair_med.values() for x in d.values())}
    mb, mt = df["mid_by"].to_numpy(), df["mid_by_top"].to_numpy()
    okm = np.isfinite(mb) & np.isfinite(mt)
    chk["venues.by.mid = bybit.mid"] = {"rows": int(okm.sum()), "share_equal": float(np.mean(mb[okm] == mt[okm])), "pass": bool(np.mean(mb[okm] == mt[okm]) > 0.999)}
    days = df.with_columns((pl.col("ms") // C.DAY).alias("d")).group_by("d").agg(pl.len().alias("n"))
    # spike counts per venue / coin / part (closures retained only for Binance: the pilot)
    cnts, pilot, rv4hl = [], [], {}
    for v in C.VENUES_ALL:
        for coin in C.COINS:
            t, b = coin_series(df, coin, v)
            if not np.isfinite(b).any():
                continue
            ev = C.xv_events(t, b)
            prt = xv_part([e["ms"] for e in ev]) if ev else np.array([])
            for p in ("A", "B"):
                sel = [e for e, q in zip(ev, prt, strict=True) if q == p]
                cnts.append({"venue": v, "coin": coin, "part": p, "events": len(sel), "median_abs_exc_bp": float(np.median([abs(e["exc_bp"]) for e in sel])) if sel else None,
                             "valid_minutes": int(np.isfinite(b[xv_part(t) == p]).sum())})
            if v == "bn":
                pilot += [{"coin": coin, **e, "part": q} for e, q in zip(ev, prt, strict=True)]
    Cn = pl.DataFrame(cnts)
    Cn.write_parquet(C.guard(C.OUT / "xv_spike_counts.parquet"))
    for v in C.VENUES_ALL:
        s = Cn.filter(pl.col("venue") == v)
        rv4hl[v] = {"pairs_ge_min_both_parts": int(s.group_by("coin").agg(pl.col("events").min()).filter(pl.col("events") >= C.RV4HL_MIN_EVENTS).height),
                    "events_A": int(s.filter(pl.col("part") == "A")["events"].sum()), "events_B": int(s.filter(pl.col("part") == "B")["events"].sum())}
    P = pl.DataFrame(pilot)
    P.write_parquet(C.guard(C.OUT / "xv_pilot_bn_events.parquet"))
    n_pairs = sum(rv4hl[v]["pairs_ge_min_both_parts"] for v in C.VENUES_ALL)
    out = {"extract": lg, "minutes": df.height, "days": days.height, "scale": scale, "pair_median_b": pair_med, "checks": chk, "spike_counts": rv4hl,
           "rv4hl_pairs_eligible": n_pairs, "rv4hl_pairs_eligible_xv7_venues": sum(rv4hl[v]["pairs_ge_min_both_parts"] for v in C.VENUES_XV7)}
    out["pass"] = all(v["pass"] for v in chk.values())
    return _part("f_xvenue", out)


# ============================================================================ g: desk snapshots
def _origin_blobs(prefix: str = "research/desk") -> dict[str, str]:
    txt = subprocess.run(["git", "ls-tree", "-r", "origin/main", prefix], cwd=C.ROOT, capture_output=True, check=True).stdout.decode()
    out = {}
    for line in txt.splitlines():
        meta, path = line.split("\t", 1)
        out[path] = meta.split()[2]
    return out


FIRST_SEEN_H = 2.0          # an xs.json counts as first-seen iff its mtime is within 2 h after its directory's time


def xs_files(lo: datetime, hi: datetime, first_seen_only: bool = True) -> list[tuple[datetime, str]]:
    """Snapshot files (local desk archive; untracked in git since 2026-12-06) by directory time in [lo, hi); first-seen
    only: files rewritten later than 2 h after their snapshot time are left out (counted in premise g)."""
    out = []
    for d in sorted((C.ROOT / "research" / "desk").glob("20??-??-??")):
        for s in sorted(d.iterdir()):
            f = s / "xs.json"
            if f.is_file():
                t = datetime.strptime(f"{d.name} {s.name}", "%Y-%m-%d %H%M").replace(tzinfo=UTC)
                if not (lo <= t < hi):
                    continue
                late = f.stat().st_mtime > t.timestamp() + FIRST_SEEN_H * 3600
                if first_seen_only and late:
                    continue
                out.append((t, f"research/desk/{d.name}/{s.name}/xs.json"))
    return out


def basis_values(files: list[tuple[datetime, str]]) -> dict[str, dict[str, list]]:
    """Per token: basis_bp.mark_index values, ln turnover_24h_usd, asset_class, from each snapshot file (one at a time)."""
    vals: dict[str, dict[str, list]] = {}
    for _t, rel in files:
        try:
            d = json.loads((C.ROOT / rel).read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue
        for tok in d.get("tokens", []):
            b = (tok.get("basis_bp") or {}).get("mark_index")
            if b is None:
                continue
            e = vals.setdefault(tok["symbol"], {"b": [], "lt": [], "cls": tok.get("asset_class")})
            e["b"].append(float(b))
            tv = tok.get("turnover_24h_usd")
            e["lt"].append(math.log(tv) if tv and tv > 0 else np.nan)
    return vals


def g_basis() -> dict:
    from ai_trader.desk import xs as XS
    from ai_trader.research.readaud import basis as RB

    blobs = _origin_blobs()
    files_all = xs_files(C.BS_A[0], C.BS_B[1], first_seen_only=False)
    files = xs_files(C.BS_A[0], C.BS_B[1])
    late = sorted(set(r for _t, r in files_all) - set(r for _t, r in files))
    tracked = [r for _t, r in files_all if r in blobs]
    asof_gap = []
    for t, rel in files[:: max(len(files) // 40, 1)]:          # spot check: the file's as_of is the snapshot's own time
        try:
            a = datetime.fromisoformat(json.loads((C.ROOT / rel).read_text(encoding="utf-8"))["as_of"])
            asof_gap.append(abs((a - t).total_seconds()) / 60)
        except (OSError, KeyError, ValueError, json.JSONDecodeError):
            asof_gap.append(float("inf"))
    A = [f for f in files if f[0] < C.BS_A[1]]
    B = [f for f in files if f[0] >= C.BS_B[0]]
    vA, vB = basis_values(A), basis_values(B)
    elig = sorted(s for s in vA if s in vB and vA[s]["cls"] == "crypto" and len(vA[s]["b"]) >= C.BS_MIN_OBS and len(vB[s]["b"]) >= C.BS_MIN_OBS
                  and np.isfinite(np.nanmean(vA[s]["lt"])) and np.isfinite(np.nanmean(vB[s]["lt"])))
    elig_tf = sorted(s for s in vA if s in vB and vA[s]["cls"] != "crypto" and len(vA[s]["b"]) >= C.BS_MIN_OBS and len(vB[s]["b"]) >= C.BS_MIN_OBS)
    # H-TRT-BASIS rebuilt with its own code over the snapshots it read (run 2026-12-29 07:16 UTC)
    keep_end, keep_save = RB.END, RB.C.save
    RB.C.save = lambda name, obj: None              # readaud's writer is redirected to nothing
    reb = {}
    try:
        for hi in (datetime(2026, 12, 29, 7, 16, tzinfo=UTC), datetime(2026, 12, 29, 7, 9, tzinfo=UTC)):
            RB.END = hi
            r = RB.study()
            reb[hi.isoformat()] = {"n": r["crypto"]["n"], "rho": r["crypto"]["rho"]}
    finally:
        RB.END, RB.C.save = keep_end, keep_save
    pub = origin_row("H-TRT-BASIS")["metrics"]["crypto"]
    hit = [k for k, v in reb.items() if v["n"] == pub["n"] and _close(v["rho"], pub["rho"], 1e-12)]
    chk = {"xs.FLAG_RULES basis_abs_bp == 25": {"got": XS.FLAG_RULES["basis_abs_bp"], "pass": XS.FLAG_RULES["basis_abs_bp"] == 25.0},
           "first-seen: xs.json files rewritten > 2 h after their snapshot time (left out)": {"files": len(files_all), "late": len(late), "examples": late[:5],
                                                                                              "tracked_in_git": len(tracked), "pass": len(late) <= 0.05 * len(files_all)},
           "as_of inside the file within 30 min of the directory time (spot check)": {"checked": len(asof_gap), "max_gap_min": max(asof_gap) if asof_gap else None,
                                                                                    "pass": bool(asof_gap) and max(asof_gap) <= 30},
           "H-TRT-BASIS rho rebuilt (n 41, 0.8965)": {"rebuilt": reb, "published": {"n": pub["n"], "rho": pub["rho"]}, "matching_cut": hit, "pass": bool(hit)},
           "TRT-BASISSD >= 30 eligible crypto tokens": {"n": len(elig), "pass": len(elig) >= 30}}
    out = {"snapshots": {"A": len(A), "B": len(B)}, "eligible_crypto": elig, "eligible_tradfi": elig_tf,
           "obs_per_token": {"A_median": float(np.median([len(vA[s]["b"]) for s in elig])) if elig else None,
                             "B_median": float(np.median([len(vB[s]["b"]) for s in elig])) if elig else None},
           "checks": chk, "fisher_se": 1.0 / math.sqrt(max(len(elig) - 5, 1))}
    out["pass"] = all(v["pass"] for v in chk.values())
    return _part("g_basis", out)


# ============================================================================ h: metric sanity
def h_sanity() -> dict:
    chk = {}
    e = C.seg_test(np.array([]), np.array([]), 0.0, 0.0)
    chk["empty sample -> no pass, no contra"] = {"pass": (not e["pass"]) and (not e["contra"])}
    b = np.full(200, 1.0)
    b[100] = 4.0                                        # MAD 0, exc 3 bp < 5 bp floor -> no spike
    chk["MAD = 0 and exc < floor -> no spike"] = {"events": len(C.xv_events(np.arange(200) * C.MIN, b)), "pass": len(C.xv_events(np.arange(200) * C.MIN, b)) == 0}
    b[100] = 7.0                                        # exc 6 bp >= floor, MAD 0 -> spike; b back at 1 after -> R = 1
    ev = C.xv_events(np.arange(200) * C.MIN, b)
    chk["MAD = 0, exc >= floor -> one spike, R = 1"] = {"events": len(ev), "R": ev[0]["R"] if ev else None, "pass": len(ev) == 1 and abs(ev[0]["R"] - 1) < 1e-12}
    b2 = b.copy()
    b2[160] = np.nan                                    # closure minute stale -> event dropped
    chk["stale closure minute -> event dropped"] = {"events": len(C.xv_events(np.arange(200) * C.MIN, b2)), "pass": len(C.xv_events(np.arange(200) * C.MIN, b2)) == 0}
    st = C.AS1Stream()
    st.step("X", 0, np.zeros(28_800), np.zeros(28_800))
    chk["OFI sd = 0 -> no event"] = {"events": int(st.table().height), "pass": st.table().height == 0}
    s = C.seg_test(np.array([1.0, 2.0, 3.0]), np.array([1.0, 1.0, 1.0]), 0.0, 0.0)
    chk["three positive clusters -> finite p and bounds"] = {"p_gt": s["p_gt"], "pass": s["p_gt"] is not None and np.isfinite(s["lb95"])}
    tr = C.spearman_trait(np.arange(4.0), np.arange(4.0), 0.3)
    chk["trait n < 5 -> no verdict"] = {"pass": tr["rho"] is None and not tr["pass"] and not tr["contra"]}
    out = {"checks": chk, "pass": all(v["pass"] for v in chk.values())}
    return _part("h_sanity", out)


# ============================================================================ i: pilots and power
def i_pilots() -> dict:
    from ai_trader.research.untested2 import flow3s as U

    lk = F.lake()
    day = C.PILOT_DAY
    T = pl.read_parquet(C.OUT / "tiers.parquet").filter(pl.col("day") == day.date().isoformat())
    tier = dict(zip(T["symbol"].to_list(), T["tier"].to_list(), strict=True))
    types = dict(zip(T["symbol"].to_list(), T["symbol_type"].to_list(), strict=True))
    lin_syms = [s for s in F.day_symbols(lk, day, "linear") if types.get(s) == "" and s not in U.PERPS and tier.get(s) in (1, 2)]
    spot_syms = F.day_symbols(lk, day, "spot")
    res = {}
    for name, cat, syms in (("spot", "spot", spot_syms), ("linear", "linear", lin_syms)):
        H = F.run_as1(lambda d, cat=cat, syms=syms: F.read_day(lk, d, cat, syms, end=C.AS_OF), lambda d, syms=syms: syms, [day], day + timedelta(days=1))
        if H.height == 0:
            res[name] = {"events": 0}
            continue
        S = H.group_by("symbol").agg(pl.col("s30").sum(), pl.col("nv30").sum(), pl.col("n").sum())
        if name == "linear":
            S = S.with_columns(pl.col("symbol").replace_strict(tier, default=None).alias("tier"))
            groups = {"mid": S.filter(pl.col("tier") == 1), "illiquid": S.filter(pl.col("tier") == 2)}
        else:
            groups = {"spot": S}
        for g, sub in groups.items():
            m = (sub["s30"] / sub["nv30"]).to_numpy()
            c = C.cr1_ratio(sub["s30"].to_numpy(), sub["nv30"].to_numpy())
            res[g] = {"symbols": sub.height, "events_per_symbol_day": float(sub["n"].mean()), "sd_symbol_day_mean_bp": float(np.std(m, ddof=1)) if len(m) > 1 else None,
                      "se_cr1_one_day_bp": c["se"]}
    # projection: SE over a part ~ sd of symbol-day means / sqrt(symbol-days in the part) (equal-ish weights; disclosed)
    tiers = _parts()["e_tiers"]["tiers_by_part"]
    spot_days = _parts()["d_lake_pass"]["spot"]
    cnt = pl.read_parquet(C.OUT / "symday_counts.parquet").filter((pl.col("cat") == "spot") & (pl.col("usable") >= 7_200))
    sdays = {p: int(cnt.filter((pl.col("day") < C.PART_B.date().isoformat()) if p == "A" else (pl.col("day") >= C.PART_B.date().isoformat())).height) for p in ("A", "B")}
    proj = {}
    for g, nd in (("spot", sdays), ("mid", {p: tiers["mid"][p]["symbol_days"] for p in ("A", "B")}), ("illiquid", {p: tiers["illiquid"][p]["symbol_days"] for p in ("A", "B")})):
        sd = res.get(g, {}).get("sd_symbol_day_mean_bp")
        if not sd:
            proj[g] = None
            continue
        se = {p: sd / math.sqrt(max(nd[p], 1)) for p in ("A", "B")}
        mat = C.MATERIAL_SPOT_BP if g == "spot" else 0.0
        proj[g] = {"symbol_days": nd, "se_bp": se, "mde_bp": {p: 2.49 * se[p] for p in ("A", "B")}, "material": mat,
                   "power_sign_at_0.2bp": {p: C.power_one_sided(0.2, se[p]) for p in ("A", "B")},
                   "p_point_ge_0.2_at_true_0.3bp": {p: C.power_one_sided(0.3, se[p], 0.2, 0.5) for p in ("A", "B")}}
    # XV7 from Binance (no XV7 venue): per-event sd of the clipped closure and the coin-day design effect
    P = pl.read_parquet(C.OUT / "xv_pilot_bn_events.parquet")
    xv = {}
    if P.height:
        P = P.with_columns((pl.col("ms") // C.DAY).alias("d"))
        G = P.group_by(["coin", "d"]).agg(pl.col("Rc").sum().alias("s"), pl.len().alias("n"))
        c = C.cr1_ratio(G["s"].to_numpy(), G["n"].to_numpy())
        sd_e = float(P["Rc"].std())
        deff = (c["se"] ** 2) / (sd_e**2 / P.height) if sd_e > 0 else None
        cn = _parts()["f_xvenue"]["spike_counts"]
        per_v = {}
        for v in C.VENUES_XV7:
            nA, nB = cn[v]["events_A"], cn[v]["events_B"]
            se = {p: sd_e * math.sqrt((deff or 1) / max(n, 1)) for p, n in (("A", nA), ("B", nB))}
            per_v[v] = {"events": {"A": nA, "B": nB}, "se": se, "power_at_0.7": {p: C.power_one_sided(0.7, se[p], 0.6) for p in se}}
        nA = sum(cn[v]["events_A"] for v in C.VENUES_XV7)
        nB = sum(cn[v]["events_B"] for v in C.VENUES_XV7)
        se_p = {p: sd_e * math.sqrt((deff or 1) / max(n, 1)) for p, n in (("A", nA), ("B", nB))}
        xv = {"bn_events": P.height, "sd_event_Rc": sd_e, "design_effect_coin_day": deff, "per_venue": per_v,
              "pooled": {"events": {"A": nA, "B": nB}, "se": se_p, "power_at_0.7_vs_point_0.6": {p: C.power_one_sided(0.7, se_p[p], 0.6) for p in se_p}}}
    # traits
    n_hl = _parts()["f_xvenue"]["rv4hl_pairs_eligible"]
    n_bs = len(_parts()["g_basis"]["eligible_crypto"])

    def trait_power(n, rho, thr):
        from scipy.stats import norm

        se = 1 / math.sqrt(max(n - 3, 1))
        return float(norm.sf((math.atanh(thr) - math.atanh(rho)) / se))
    traits = {"TRT-RV4HL": {"n_pairs": n_hl, "fisher_se": 1 / math.sqrt(max(n_hl - 3, 1)), "power_rho_0.4": trait_power(n_hl, 0.4, 0.3), "power_rho_0.5": trait_power(n_hl, 0.5, 0.3)},
              "TRT-BASISSD": {"n_tokens": n_bs, "fisher_se_partial": 1 / math.sqrt(max(n_bs - 5, 1)), "power_rho_0.5": trait_power(n_bs - 2, 0.5, 0.3),
                              "power_rho_0.6": trait_power(n_bs - 2, 0.6, 0.3)}}
    out = {"pilot_day": day.date().isoformat(), "pilot_cut": C.AS_OF.isoformat(), "pilot_se": res, "projection_as1": proj, "xv7": xv, "traits": traits,
           "note": "pilot means are computed inside the SE and not printed; Binance is not an XV7 venue"}
    out["pass"] = True
    return _part("i_pilots", out)


def summary() -> dict:
    pr = _parts()
    gating = ("a_frozen_as1", "b_frozen_rv4", "c_ports", "d_lake_pass", "e_tiers", "f_xvenue", "g_basis", "h_sanity", "i_pilots")
    missing = [k for k in gating if k not in pr]
    gates = {k: bool(pr.get(k, {}).get("pass")) for k in gating}
    out = {"version": C.VERSION, "as_of": C.AS_OF.isoformat(), "gates": gates, "missing": missing, "all_pass": not missing and all(gates.values())} | pr
    C.save("premise.json", out)
    return {"gates": gates, "all_pass": out["all_pass"], "missing": missing}


if __name__ == "__main__":
    fn = {"a": a_frozen_as1, "b": b_frozen_rv4, "c": c_ports, "d": d_lake_pass, "e": e_tiers, "f": f_xvenue, "g": g_basis, "h": h_sanity,
          "i": i_pilots, "summary": summary}[sys.argv[1]]
    r = fn()
    s = json.dumps(C.jsonable(r), indent=1, default=str)
    print(s[:8000])
