"""IDEATION-11 exact checks (block IDEATION11-D in research/hypotheses.yaml, registered dd2d812 before any check ran).

    G=".venv/Scripts/python.exe scripts/ops/governor.py run --mb 600 --slots light --threads 1 --name ideation11chk --"
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.ideation11.dchecks [as1be as1freq fundbase
        fwdfund tf4h idxwknd tffee filldup basisprint xvtick janfeeds]

Each check writes data/research/ideation11/<D-id>.json with result / bug / premise / rate / rate_text / fix_class / impact.
Read-only on every input; nothing live is written, no process is touched, the exchange is never called.
"""

from __future__ import annotations

import gc
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from collections import Counter, defaultdict
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl

from . import common as C

ROOT = C.ROOT
LIVE_J = ROOT / "data" / "journal" / "live"
XV_COINS = ("BTC", "ETH", "SOL", "XRP", "DOGE", "SUI", "HYPE", "ZEC", "KAVA", "SOPH", "RARE")


# ------------------------------------------------------------------------------------------------ helpers
def where(path: str, needles: list[str]) -> dict:
    """Line numbers (1-based) of each needle in origin's copy of `path` (code facts)."""
    lines = C.origin_text(path).split("\n")
    return {n: [i + 1 for i, ln in enumerate(lines) if n in ln][:8] for n in needles}


def lines_matching(path: str, rx: str, limit: int = 30) -> list[str]:
    r = re.compile(rx, re.I)
    out = []
    for i, ln in enumerate(C.origin_text(path).split("\n")):
        if r.search(ln):
            out.append(f"{i + 1}: {ln.strip()[:160]}")
    return out[:limit]


def stream_jsonl(p: Path):
    with Path(p).open(encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                continue


def lake_bars(symbols: list[str], freq: str, price_type: str = "last", start_ms: int | None = None) -> pl.DataFrame:
    from ai_trader.storage.lake import Lake

    lk = Lake()
    lk.con.execute("SET memory_limit = '350MB'")
    lk.con.execute("SET threads = 1")
    return lk.read_asof("bars", C.dt(C.AS_OF), symbols=symbols, start=C.dt(start_ms) if start_ms else None,
                        filters={"venue": "bybit", "price_type": price_type, "freq": freq},
                        columns=["symbol", "event_ts", "open", "high", "low", "close", "volume", "turnover", "known_ts"])


def bar_symbols(price_type: str, freq: str) -> set[str]:
    """Symbols with any lake bar of (price_type, freq) known before the data cut (one DuckDB scan of that partition)."""
    con = C.duck("250MB")
    g = f"{C.q(C.LAKE)}/bars/venue=bybit/price_type={price_type}/freq={freq}/**/*.parquet"
    rows = con.execute(f"SELECT DISTINCT symbol FROM read_parquet('{g}', hive_partitioning = true, union_by_name = true) "
                       f"WHERE known_ts < to_timestamp(?/1000.0)", [C.AS_OF]).fetchall()
    return {r[0] for r in rows}


def tradfi_with_bars(freq: str = "1h") -> dict[str, str]:
    tf = C.tradfi_types(C.AS_OF)
    have = bar_symbols("last", freq)
    return {s: t for s, t in tf.items() if s in have}


def tradfi_class(tf: dict[str, str]) -> dict[str, str]:
    return {s: ("stock_etf" if t in ("stock", "ETF") else t) for s, t in tf.items()}


# ================================================================================================ D-AS1-BE
# Published post-OFI markouts in bp in the OFI direction (part A, part B); None = not published.
PUBLISHED = {
    "crypto_tierA_perps": {"cls": "crypto", "src": "microrep_2026-12-29 RB-1 table (H-AS1 frozen as1); untested2 report (300 s pooled 0.34)",
                           30: (0.43577, 0.44136), 60: (0.37648, 0.43648), 300: (0.34, 0.34)},
    "crypto_mid_tier": {"cls": "crypto", "src": "microrep_2026-12-29 REP-AS1-MID", 30: (0.543, 0.313), 60: (0.559, 0.398), 300: (0.719, -0.251)},
    "crypto_illiquid": {"cls": "crypto", "src": "microrep_2026-12-29 REP-AS1-MID illiquid arm", 30: (0.838, 0.471), 300: (0.819, 0.288)},
    "bybit_spot": {"cls": "crypto", "src": "microrep_2026-12-29 REP-AS1-SPOT (spot fees not in fees.yaml; crypto perp fees used as a lower bound)",
                   30: (0.375, 0.415), 60: (0.381, 0.461), 300: (0.348, 0.359)},
    "tradfi_stock_etf": {"cls": "tradfi", "src": "tfrep_2026-12-29 REP-AS1-TF by class", 30: (0.42, 0.24)},
    "tradfi_all": {"cls": "tradfi", "src": "tfrep_2026-12-29 REP-AS1-TF corrected pooled / horizons", 30: (0.357, 0.213), 60: (0.46, 0.24), 300: (0.54, 0.20)},
}


def d_as1_be() -> dict:
    import yaml

    fees = yaml.safe_load((ROOT / "config" / "fees.yaml").read_text(encoding="utf-8"))["classes"]
    paths = {}
    for cls, f in fees.items():
        mk, tk, sl = float(f["maker_bps"]), float(f["taker_bps"]), float(f["slippage_bps"])
        paths[cls] = {"taker_round_trip": 2 * (tk + sl), "maker_in_taker_out": mk + tk + sl, "two_sided_maker": 2 * mk}
    # COSTAUD median full spread at the 15-min decisions per tier (the spread a taker round trip crosses)
    import glob

    sp = defaultdict(list)
    for f in glob.glob(str(ROOT / "data" / "research" / "costaud" / "meas" / "full" / "taker" / "*.parquet")):
        d = pl.read_parquet(f, columns=["tier", "cls", "spread_dec"]).filter(pl.col("spread_dec").is_finite())
        for (tier, cls), g in d.group_by(["tier", "cls"]):
            key = "tradfi" if cls == "tradfi" else {0: "liquid", 1: "mid", 2: "illiquid"}.get(int(tier), None)
            if key:
                sp[key].append(g["spread_dec"].to_numpy())
    spread = {k: float(np.median(np.concatenate(v))) for k, v in sp.items()}
    cells, worst = [], -1e9
    paid_min = min(min(p["taker_round_trip"], p["maker_in_taker_out"]) for p in paths.values())
    for book, info in PUBLISHED.items():
        cls = info["cls"]
        for h in (30, 60, 300):
            if h not in info:
                continue
            for part, m in zip(("A", "B"), info[h], strict=True):
                row = {"book": book, "horizon_s": h, "part": part, "markout_bp": m, "class": cls}
                for k, c in paths[cls].items():
                    row[f"net_{k}"] = m - c
                    row[f"ratio_{k}"] = (m / c) if c > 0 else None
                cells.append(row)
                worst = max(worst, m)
    cheapest_paid = {cls: min(p["taker_round_trip"], p["maker_in_taker_out"]) for cls, p in paths.items()}
    over = sum(1 for c in cells if c["markout_bp"] > cheapest_paid[c["class"]])
    res = {"id": "D-AS1-BE", "result": "descriptive", "premise": "confirmed" if worst < paid_min else "wrong", "bug": False,
           "rate": over / len(cells), "rate_text": f"{over} / {len(cells)} cells with markout above the cheapest paid path",
           "max_markout_bp": worst, "smallest_paid_round_trip_bp": paid_min, "fee_paths_bp": paths, "median_spread_bp_by_tier": spread,
           "max_share_of_one_way_taker": {cls: worst / (fees[cls]["taker_bps"] + fees[cls]["slippage_bps"]) for cls in fees},
           "cells": cells, "sources": {b: i["src"] for b, i in PUBLISHED.items()}, "fix_class": None,
           "impact": "no trade at our tier keeps the markout; the only zero-fee path is a two-sided TradFi maker (weekend TradFi MM null)"}
    C.save("D-AS1-BE.json", res)
    return res


# ================================================================================================ D-AS1-FREQ
DAY0_COSTAUD = C.ms(2026, 11, 7)
PEG_DAYS = ("2026-11-18", "2026-11-25", "2026-12-09", "2026-12-16")
W_OFI, WMIN_OFI, Z_OFI, LOOK = 1200, 600, 2.0, 10
TIER_NAME = {0: "liquid", 1: "mid", 2: "illiquid"}


def _lakes():
    from ai_trader.research.microrep import flow as F
    from ai_trader.storage.lake import Lake

    F.BATCH = 4                                    # smaller DuckDB batches than MICROREP's 16 (600 MB slot)
    lk = F.lake()
    lk.con.execute("SET memory_limit = '250MB'")
    out = [lk]
    if (C.ARCHIVE / "flow_3s").is_dir():
        la = Lake(root=C.ARCHIVE)
        la.con.execute("SET memory_limit = '250MB'")
        la.con.execute("SET threads = 1")
        out.append(la)
    return out


def _day_arrays(lakes, day: datetime, syms: list[str]) -> dict[str, dict]:
    """flow_3s arrays of `syms` on `day`: the lake first, symbols it lacks from data/archive/flow_3s (same reader)."""
    from ai_trader.research.microrep import flow as F

    as_of = C.dt(C.AS_OF)
    out: dict[str, dict] = {}
    for lk in lakes:                               # a symbol missing from the lake's day is read from the archive
        need = set(syms) - set(out)
        if not need:
            break
        have = set(F.day_symbols(lk, day, "linear", as_of))
        if have & need:
            out.update(dict(F.read_day(lk, day, "linear", sorted(need & have), as_of)))
    return out


def as1_adverse(mid: np.ndarray, ofi: np.ndarray, cov: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """H-AS1's event rule on a contiguous 3 s grid: returns (adv_long, adv_short, usable) booleans per candle. adv_long =
    an event with z <= -2 (sell flow against a resting bid); adv_short = an event with z >= +2."""
    from ai_trader.research.microrep.common import as1_inputs
    from ai_trader.research.untested2.flow3s import roll_stats

    lm, o = as1_inputs(mid, ofi, cov)
    mu, sd = roll_stats(o, W_OFI, WMIN_OFI)
    with np.errstate(all="ignore"):
        z = (o - mu) / sd
    ev = np.isfinite(z) & (np.abs(z) >= Z_OFI) & (sd > 0) & np.isfinite(lm) & (o != 0)
    return ev & (z <= -Z_OFI), ev & (z >= Z_OFI), np.isfinite(lm)


def prior_any(a: np.ndarray, k: int = LOOK, inclusive: bool = False) -> np.ndarray:
    """b[t] = any(a[t - k .. t - 1]) (or .. t when inclusive)."""
    c = np.r_[0, np.cumsum(a.astype(np.int64))]
    n = len(a)
    t = np.arange(n)
    hi = t + 1 if inclusive else t
    lo = np.maximum(t - k, 0)
    return (c[hi] - c[lo]) > 0


def _posts() -> list[dict]:
    posts, seen = [], set()
    for f in sorted(LIVE_J.glob("*/fill.jsonl")):
        for r in stream_jsonl(f):
            if r.get("leg") != "entry" or r.get("environment") != "mainnet":
                continue
            tid = r.get("trade_id")
            if tid in seen:
                continue
            seen.add(tid)
            t = r.get("submitted_ms") or r.get("exec_ms")
            posts.append({"src": "live_entry", "id": tid, "symbol": r.get("symbol"), "side": r.get("side"), "t": int(t)})
    for f in sorted((ROOT / "data" / "sessions").glob("S2026*/intents.jsonl")):
        for r in stream_jsonl(f):
            iid = r.get("intent_id")
            if iid in seen or not r.get("symbol") or r.get("side") not in ("long", "short"):
                continue
            seen.add(iid)
            t = r.get("ts_ms")
            if not t and r.get("as_of"):
                t = int(datetime.fromisoformat(str(r["as_of"]).replace("Z", "+00:00")).timestamp() * 1000)
            posts.append({"src": "session_intent", "id": iid, "symbol": r["symbol"], "side": r["side"], "t": int(t)})
    return posts


def d_as1_freq() -> dict:
    lakes = _lakes()
    # ---- (a) desk posts
    posts = _posts()
    a_rows = []
    for p in posts:
        t = p["t"]
        d1 = datetime.fromtimestamp(t / 1000, UTC).replace(hour=0, minute=0, second=0, microsecond=0)
        d0 = d1 - timedelta(days=1)
        A0, A1 = _day_arrays(lakes, d0, [p["symbol"]]), _day_arrays(lakes, d1, [p["symbol"]])
        if p["symbol"] not in A1:
            a_rows.append({**p, "flow": False})
            continue
        n0 = 28_800
        a0 = A0.get(p["symbol"]) or {k: np.full(n0, np.nan) for k in ("mid", "ofi", "cov")}
        mid = np.r_[a0["mid"], A1[p["symbol"]]["mid"]]
        ofi = np.r_[a0["ofi"], A1[p["symbol"]]["ofi"]]
        cov = np.r_[a0["cov"], A1[p["symbol"]]["cov"]]
        al, as_, us = as1_adverse(mid, ofi, cov)
        adv = al if p["side"] == "long" else as_
        k_last = n0 + (t - C.ms(d1.year, d1.month, d1.day)) // 3000 - 1
        pr = prior_any(adv, LOOK, inclusive=True)
        base = float(pr[max(k_last - 1199, 0):k_last + 1][us[max(k_last - 1199, 0):k_last + 1]].mean()) if us[max(k_last - 1199, 0):k_last + 1].any() else None
        a_rows.append({**p, "flow": True, "adverse_last10": bool(adv[max(k_last - 9, 0):k_last + 1].any()), "base_rate": base,
                       "usable_last10": int(us[max(k_last - 9, 0):k_last + 1].sum())})
    with_flow = [r for r in a_rows if r["flow"]]
    a_res = {"posts": len(a_rows), "with_flow": len(with_flow), "adverse": sum(r["adverse_last10"] for r in with_flow),
             "share": (sum(r["adverse_last10"] for r in with_flow) / len(with_flow)) if with_flow else None,
             "mean_base_rate": float(np.mean([r["base_rate"] for r in with_flow if r["base_rate"] is not None])) if with_flow else None,
             "by_src": dict(Counter(r["src"] for r in a_rows)), "rows": a_rows}
    # ---- (b) COSTAUD peg fills on four fixed days
    peg_dir = ROOT / "data" / "research" / "costaud" / "meas" / "full" / "peg"
    tk_dir = ROOT / "data" / "research" / "costaud" / "meas" / "full" / "taker"
    syms = sorted(p.stem for p in peg_dir.glob("*.parquet"))
    agg = defaultdict(lambda: {"fills": 0, "adv": 0, "adv_incl": 0, "base_sum": 0.0, "symbols": set()})
    per_day = {}
    for ds in PEG_DAYS:
        day = datetime.fromisoformat(ds).replace(tzinfo=UTC)
        i0 = (C.ms(day.year, day.month, day.day) - DAY0_COSTAUD) // 3000
        n_day = 0
        for b in range(0, len(syms), 8):
            batch = syms[b:b + 8]
            A0 = _day_arrays(lakes, day - timedelta(days=1), batch)
            A1 = _day_arrays(lakes, day, batch)
            for s in batch:
                if s not in A1:
                    continue
                pg = pl.read_parquet(peg_dir / f"{s}.parquet", columns=["i", "side", "filled", "w"]).filter(
                    pl.col("filled") & (pl.col("i") >= i0 - 400) & (pl.col("i") < i0 + 28_800))
                pg = pg.with_columns((pl.col("i") + 1 + pl.col("w")).alias("f")).filter((pl.col("f") >= i0) & (pl.col("f") < i0 + 28_800))
                if pg.height == 0:
                    continue
                tk = pl.read_parquet(tk_dir / f"{s}.parquet", columns=["i", "tier", "cls"])
                pg = pg.join(tk, on="i", how="left")
                tail = 1_300
                a0 = A0.get(s) or {k: np.full(28_800, np.nan) for k in ("mid", "ofi", "cov")}
                mid = np.r_[a0["mid"][-tail:], A1[s]["mid"]]
                ofi = np.r_[a0["ofi"][-tail:], A1[s]["ofi"]]
                cov = np.r_[a0["cov"][-tail:], A1[s]["cov"]]
                al, as_, us = as1_adverse(mid, ofi, cov)
                for side, adv in ((1, al), (-1, as_)):
                    pr = prior_any(adv, LOOK)[tail:]
                    pri = prior_any(adv, LOOK, inclusive=True)[tail:]
                    u = us[tail:]
                    base = float(pr[u].mean()) if u.any() else float("nan")
                    g = pg.filter(pl.col("side") == side)
                    if g.height == 0:
                        continue
                    k = (g["f"].to_numpy() - i0).astype(np.int64)
                    for (tier, cls), gg in g.with_columns(pl.Series("k", k)).group_by(["tier", "cls"]):
                        key = "tradfi" if cls == "tradfi" else TIER_NAME.get(int(tier) if tier is not None else -9, "other")
                        kk = gg["k"].to_numpy()
                        e = agg[key]
                        e["fills"] += len(kk)
                        e["adv"] += int(pr[kk].sum())
                        e["adv_incl"] += int(pri[kk].sum())
                        e["base_sum"] += base * len(kk) if np.isfinite(base) else 0.0
                        e["symbols"].add(s)
                        n_day += len(kk)
            del A0, A1
            gc.collect()
        per_day[ds] = n_day
        C.log("as1freq day", ds, n_day)
    tiers = {k: {"fills": v["fills"], "adverse": v["adv"], "share": v["adv"] / v["fills"] if v["fills"] else None,
                 "share_inclusive": v["adv_incl"] / v["fills"] if v["fills"] else None,
                 "expected_share_base": v["base_sum"] / v["fills"] if v["fills"] else None, "symbols": len(v["symbols"])} for k, v in agg.items()}
    F_ = sum(v["fills"] for v in agg.values())
    Adv = sum(v["adv"] for v in agg.values())
    base_all = sum(v["base_sum"] for v in agg.values()) / F_ if F_ else None
    share = Adv / F_ if F_ else None
    res = {"id": "D-AS1-FREQ", "result": "descriptive", "bug": False, "rate": share,
           "rate_text": f"{Adv} / {F_} peg fills with an adverse extreme candle in [f - 10, f - 1]",
           "premise": ("confirmed" if share is not None and 0.025 <= share <= 0.20 else "moved"),
           "enrichment": (share / base_all) if share and base_all else None, "base_rate": base_all,
           "share_inclusive": sum(v["adv_incl"] for v in agg.values()) / F_ if F_ else None,
           "by_tier": tiers, "per_day_fills": per_day, "posts": a_res, "fix_class": None,
           "impact": "EXECCOST MDE input (MEC-AS1-PEGFILL, MON-AS1-DELAY)"}
    C.save("D-AS1-FREQ.json", res)
    return res


# ================================================================================================ D-FUND-BASE
BASE_RATE_8H = 0.0001


def d_fund_base() -> dict:
    from ai_trader.research.v1ccost import common as V
    from ai_trader.research.v1ccost import fund as FU

    d = pl.read_parquet(V.PKT / "er_trades.parquet")
    by = FU.load_symbols(sorted(d["symbol"].unique().to_list()))
    rows = []
    for r in d.iter_rows(named=True):
        sf = by[r["symbol"]]
        a, b = V.settle_slice(sf.t, r["entry_ms"], V.window_end(r["exit_ms"], r["why"]))
        rate = sf.rate[a:b]
        iv = sf.interval_h[a:b]
        px = np.where(np.isfinite(sf.px[a:b]), sf.px[a:b], r["entry"])
        bl = BASE_RATE_8H * iv / 8.0
        is_base = np.isfinite(bl) & (np.abs(rate - bl) <= 1e-12)
        tot = V.funding_r(r["side"], r["entry"], r["stop"], rate, px, V.C_RT)
        fb = V.funding_r(r["side"], r["entry"], r["stop"], np.where(is_base, rate, 0.0), px, V.C_RT)
        allb = V.funding_r(r["side"], r["entry"], r["stop"], np.where(np.isfinite(bl), bl, 0.0), px, V.C_RT)
        rows.append({"seg": r["seg"], "side": r["side"], "n": b - a, "n_base": int(is_base.sum()), "n_iv_nan": int((~np.isfinite(iv)).sum()),
                     "F_R": tot, "F_R_base": fb, "F_R_allbase": allb})
    T = pl.DataFrame(rows)
    out = {}
    for (seg, side), g in T.group_by(["seg", "side"]):
        key = f"{seg}|{'long' if side == 1 else 'short'}"
        s_tot, s_b = float(g["F_R"].sum()), float(g["F_R_base"].sum())
        out[key] = {"trades": g.height, "settlements": int(g["n"].sum()), "baseline_settlements": int(g["n_base"].sum()),
                    "settlement_share": float(g["n_base"].sum() / max(g["n"].sum(), 1)), "mean_F_R": float(g["F_R"].mean()),
                    "mean_F_R_base": float(g["F_R_base"].mean()), "F_R_share_base": (s_b / s_tot) if s_tot != 0 else None,
                    "mean_F_R_all_baseline_path": float(g["F_R_allbase"].mean())}
    ho = T.filter(pl.col("seg") == "HO")
    hl = out.get("HO|long", {})
    sh = hl.get("F_R_share_base")
    conf = sh is not None and 0.8 <= sh <= 1.2 and hl.get("settlement_share", 0) >= 0.5
    res = {"id": "D-FUND-BASE", "result": "descriptive", "bug": False, "rate": sh,
           "rate_text": f"HO long baseline F_R / HO long F_R = {sh}; baseline settlements {hl.get('baseline_settlements')} / {hl.get('settlements')}",
           "premise": "confirmed" if conf else "moved", "cells": out,
           "reproduction": {"HO_mean_F_R": float(ho["F_R"].mean()), "HO_n": ho.height, "published_HO_mean": 0.0185,
                            "IS_mean_F_R": float(T.filter(pl.col("seg") == "IS")["F_R"].mean())},
           "fix_class": None, "impact": "TRENDCOST premise (OSA-ERFUND-FC flat arm); V1CCOST user decision on a per-side funding term"}
    C.save("D-FUND-BASE.json", res)
    return res


# ================================================================================================ D-V1C-FWDFUND
FWD_FILES = ("src/ai_trader/research/bookv1/forward.py", "src/ai_trader/research/bookv1/forward_prime.py", "src/ai_trader/research/bookv1/v1c.py",
             "src/ai_trader/research/bookx/streams.py", "src/ai_trader/research/bookx/forward.py", "src/ai_trader/research/compare_build.py")


def _walk_trades(sym: str, as_of: datetime):
    """compare_build.spec_symbol's spec A trade table (same calls, no cache write): returns the annotated trades."""
    from ai_trader.research import compare_build as CB
    from ai_trader.research import stress as S
    from ai_trader.research import trend_spec as TS

    CB._cap_duckdb()
    ctx = S.load_ctx(sym, as_of, need_rb=False)
    if ctx is None:
        return None, None
    zs = TS.zoo_signals(ctx.f4)
    sig = TS.ensembles(zs, ctx.f4, None)["zoo_ew"]
    bars = TS.make_bars(ctx.f4, ctx.f1, ctx.path, None)
    tr = S._norm(S.annotate(TS.walk(sig, bars, TS.Spec("zoo_ew")), ctx, "spec_a", "base"))
    return tr, S


def d_v1c_fwdfund() -> dict:
    facts = {p: lines_matching(p, r"fund") for p in FWD_FILES}
    calls = {"forward_prime.ledger_series -> compare_build.spec_symbol": where(FWD_FILES[1], ["spec_symbol", "_spec_series", "bookx"]),
             "bookx.forward.a_ws16 -> compare_build.spec_symbol": where(FWD_FILES[4], ["def a_ws16", "C.spec_symbol(sym)"]),
             "compare_build.spec_symbol -> stress.annotate / r_net": where(FWD_FILES[5], ["S.annotate(", "rn = S.r_net(tr)", "funding=False"]),
             "stress.r_net funding default": where("src/ai_trader/research/stress.py", ["def r_net", "funding is True and \"funding\" in t.columns"]),
             "stress.annotate funding column": where("src/ai_trader/research/stress.py", ["fund = funding_paid(", "pl.Series(\"funding\""])}
    cache = ROOT / "data" / "research" / "bookx" / "forward" / "work" / "specs_cache" / "specs"
    replay = []
    for sym in ("BTCUSDT", "ETHUSDT", "SOLUSDT"):
        f = cache / f"{sym}.parquet"
        if not f.is_file():
            replay.append({"symbol": sym, "status": "no forward cache"})
            continue
        mt = datetime.fromtimestamp(f.stat().st_mtime, UTC)
        as_of = mt.replace(hour=0, minute=0, second=0, microsecond=0)
        cd = pl.read_parquet(f).filter((pl.col("spec") == "spec_a") & (pl.col("n_exit") > 0)).sort("day")
        if cd.height == 0:
            replay.append({"symbol": sym, "status": "no closed spec A leg in the cache"})
            continue
        last = cd.tail(1).row(0, named=True)
        tr, S = _walk_trades(sym, as_of)
        if tr is None:
            replay.append({"symbol": sym, "status": "no ctx"})
            continue
        xd = (S._ms(tr["exit_ts"]) // 86_400_000).astype(np.int64)
        m = xd == int(last["day"])
        rf = S.r_net(tr)[m]
        rn = S.r_net(tr, funding=False)[m]
        fund = tr["funding"].to_numpy()[m] if "funding" in tr.columns else np.full(int(m.sum()), np.nan)
        replay.append({"symbol": sym, "cache_written_utc": mt.isoformat(), "as_of": as_of.isoformat(), "exit_day": C.iso(int(last["day"]) * 86_400_000),
                       "cache_r_exit": float(last["r_exit"]), "cache_n_exit": float(last["n_exit"]), "n_trades_replayed": int(m.sum()),
                       "replay_r_exit_with_funding": float(rf.sum()), "replay_r_exit_no_funding": float(rn.sum()),
                       "funding_share_of_notional": [float(x) for x in fund], "diff_with_funding": float(last["r_exit"] - rf.sum()),
                       "diff_no_funding": float(last["r_exit"] - rn.sum()),
                       "booked": ("with_funding" if abs(last["r_exit"] - rf.sum()) < 1e-9 else "no_funding" if abs(last["r_exit"] - rn.sum()) < 1e-9 else "neither")})
        del tr
        gc.collect()
    rp = [r for r in replay if "booked" in r]
    nofund = sum(r["booked"] == "no_funding" for r in rp)
    both_fund = all(r["booked"] == "with_funding" for r in rp) if rp else None
    code_books = bool(calls["compare_build.spec_symbol -> stress.annotate / r_net"]["rn = S.r_net(tr)"]) and bool(calls["stress.annotate funding column"]["fund = funding_paid("])
    result = "match" if (code_books and (both_fund or not rp)) else "mismatch"
    res = {"id": "D-V1C-FWDFUND", "result": result, "bug": result == "mismatch", "premise": "wrong" if result == "match" else "confirmed",
           "rate": (nofund / len(rp)) if rp else None, "rate_text": f"{nofund} / {len(rp)} replayed legs booked without funding",
           "code_facts": facts, "call_path": calls, "replay": replay,
           "fix_class": None if result == "match" else "user-decision",
           "impact": "BOOKV1-Fb / Fc / FcP forward WS16 legs come from compare_build.spec_symbol, the backtest streams' own re-walk"}
    C.save("D-V1C-FWDFUND.json", res)
    return res


# ================================================================================================ D-TF-4HBUILD
def d_tf_4hbuild() -> dict:
    tf = tradfi_with_bars("1h")
    tf.update({k: v for k, v in C.tradfi_types(C.AS_OF).items() if k in bar_symbols("last", "4h")})
    per, tot_cmp, tot_bad, bad_rows = {}, 0, 0, []
    B4 = lake_bars(sorted(tf), "4h")
    B1 = lake_bars(sorted(tf), "1h")
    for s in sorted(tf):
        b4 = B4.filter(pl.col("symbol") == s).sort("event_ts")
        b1 = B1.filter(pl.col("symbol") == s).sort("event_ts")
        if b4.height == 0 and b1.height == 0:
            continue
        g = None
        if b1.height:
            b1 = b1.with_columns(pl.col("event_ts").dt.epoch("ms").alias("t")).unique("t", keep="last").sort("t")
            b1 = b1.with_columns((pl.col("t") // (4 * C.H1) * (4 * C.H1)).alias("t4"))
            g = b1.group_by("t4").agg(pl.len().alias("n1"), pl.col("t").min().alias("tmin"), pl.col("open").first().alias("o1"), pl.col("high").max().alias("h1"),
                                      pl.col("low").min().alias("l1"), pl.col("close").last().alias("c1"), pl.col("volume").sum().alias("v1"),
                                      pl.col("turnover").sum().alias("to1")).filter((pl.col("n1") == 4) & (pl.col("tmin") == pl.col("t4")))
        b4 = b4.with_columns(pl.col("event_ts").dt.epoch("ms").alias("t4")).unique("t4", keep="last") if b4.height else b4
        if b4.height and g is not None:
            j = b4.join(g, on="t4", how="inner")
            bad = np.zeros(j.height, bool)
            fld = {}
            for a, c in (("open", "o1"), ("high", "h1"), ("low", "l1"), ("close", "c1")):
                x, y = j[a].to_numpy().astype(float), j[c].to_numpy().astype(float)
                mm = np.abs(x - y) > 1e-9 * np.maximum(np.abs(x), np.abs(y))
                fld[a] = int(mm.sum())
                bad |= mm
            vol_bad = int((np.abs(j["volume"].to_numpy().astype(float) - j["v1"].to_numpy().astype(float)) > 1e-6 * np.maximum(1, np.abs(j["volume"].to_numpy().astype(float)))).sum())
            n_only1 = g.height - j.height
            n_only4 = b4.height - j.height
            per[s] = {"compared": j.height, "ohlc_mismatch": int(bad.sum()), "by_field": fld, "volume_mismatch": vol_bad,
                      "quartets_without_4h": int(n_only1), "4h_without_full_quartet": int(n_only4),
                      "first_4h": C.iso(int(b4["t4"].min())), "first_1h": C.iso(int(b1["t"].min()))}
            tot_cmp += j.height
            tot_bad += int(bad.sum())
            if bad.any() and len(bad_rows) < 20:
                for r in j.filter(pl.Series(bad)).head(3).iter_rows(named=True):
                    bad_rows.append({"symbol": s, "t4": C.iso(r["t4"]), "4h": [r["open"], r["high"], r["low"], r["close"]], "1h": [r["o1"], r["h1"], r["l1"], r["c1"]]})
        else:
            per[s] = {"compared": 0, "first_4h": C.iso(int(b4["t4"].min())) if b4.height else None,
                      "first_1h": C.iso(int(b1["t"].min())) if b1.height else None}
    res = {"id": "D-TF-4HBUILD", "result": "match" if tot_bad == 0 and tot_cmp > 0 else "mismatch", "bug": False,
           "rate": tot_bad / tot_cmp if tot_cmp else None, "rate_text": f"{tot_bad} / {tot_cmp} compared 4h bars with an OHLC mismatch",
           "premise": "confirmed" if tot_bad == 0 and tot_cmp > 0 else "wrong", "symbols": len(per), "per_symbol": per, "examples": bad_rows,
           "fix_class": None, "impact": "SESSIG AUD-SIG-TF4H aggregation; the user's TradFi 4h backfill option"}
    C.save("D-TF-4HBUILD.json", res)
    return res


# ================================================================================================ D-TF-IDXWKND
def d_tf_idxwknd() -> dict:
    tf = tradfi_class(tradfi_with_bars("1h"))
    lo = C.ms(2026, 3, 9)
    hi = C.ms(2026, 12, 29)
    ALL = {pt: lake_bars(sorted(tf), "1h", pt, start_ms=lo) for pt in ("index", "mark", "last")}
    stats = defaultdict(lambda: {"bars": 0, "zero_range": 0, "zero_ret": 0, "rng": []})
    wk_ratio, wk_zero_mark_last_moves, wk_pairs = [], 0, 0
    for s in sorted(tf):
        fr = {}
        for pt in ("index", "mark", "last"):
            b = ALL[pt].filter(pl.col("symbol") == s)
            if b.height == 0:
                continue
            b = b.with_columns(pl.col("event_ts").dt.epoch("ms").alias("t")).filter((pl.col("t") >= lo) & (pl.col("t") < hi)).unique("t", keep="last").sort("t")
            if b.height == 0:
                continue
            ses = C.session_of(b["t"].to_numpy() + 30 * C.MIN).astype(str)
            h, lw, o, c = (b[k].to_numpy().astype(float) for k in ("high", "low", "open", "close"))
            with np.errstate(all="ignore"):
                rng = 1e4 * np.log(h / lw)
            for sname in np.unique(ses):
                m = ses == sname
                e = stats[(pt, tf[s], sname)]
                e["bars"] += int(m.sum())
                e["zero_range"] += int((h[m] == lw[m]).sum())
                e["zero_ret"] += int((c[m] == o[m]).sum())
                e["rng"].append(rng[m][np.isfinite(rng[m])])
            fr[pt] = b.select("t", (1e4 * (pl.col("high") / pl.col("low")).log()).alias(f"r_{pt}")).with_columns(pl.Series("ses", ses))
        if "mark" in fr and "last" in fr:
            j = fr["mark"].join(fr["last"].drop("ses"), on="t", how="inner").filter(pl.col("ses").is_in(["weekend", "closed_weekday"]))
            if j.height:
                rm, rl = j["r_mark"].to_numpy(), j["r_last"].to_numpy()
                ok = rl > 0
                wk_ratio.append(rm[ok] / rl[ok])
                wk_pairs += j.height
                wk_zero_mark_last_moves += int(((rm == 0) & (rl > 0)).sum())
    table = {}
    for (pt, cls, sname), e in sorted(stats.items()):
        r = np.concatenate(e["rng"]) if e["rng"] else np.zeros(0)
        table[f"{pt}|{cls}|{sname}"] = {"bars": e["bars"], "zero_range_share": e["zero_range"] / e["bars"] if e["bars"] else None,
                                        "zero_return_share": e["zero_ret"] / e["bars"] if e["bars"] else None,
                                        "median_range_bp": float(np.median(r)) if len(r) else None}
    mk = table.get("mark|stock_etf|weekend", {})
    share = mk.get("zero_range_share")
    res = {"id": "D-TF-IDXWKND", "result": "descriptive", "bug": False, "rate": share,
           "rate_text": f"zero-range mark bars on stock / ETF weekend hours: {share} of {mk.get('bars')}",
           "premise": ("confirmed" if share is not None and share < 0.5 else "wrong" if share is not None else "gap"),
           "index_stock_etf_weekend": table.get("index|stock_etf|weekend"), "table": table,
           "weekend_holiday_mark_over_last_range_median": float(np.median(np.concatenate(wk_ratio))) if wk_ratio else None,
           "weekend_holiday_pairs": wk_pairs, "weekend_holiday_mark_flat_last_moves": wk_zero_mark_last_moves,
           "fix_class": None, "impact": "SESSIG premise; MEC-TFWKND-GAP trigger arm (MarkPrice stops)"}
    C.save("D-TF-IDXWKND.json", res)
    return res


# ================================================================================================ D-TF-FEE
def d_tf_fee() -> dict:
    import yaml

    fees = yaml.safe_load((ROOT / "config" / "fees.yaml").read_text(encoding="utf-8"))["classes"]
    seen, rows, crypto = set(), [], []
    for f in sorted(LIVE_J.glob("*/fill.jsonl")):
        for r in stream_jsonl(f):
            eid = r.get("exec_id")
            if not eid or eid in seen or r.get("environment") != "mainnet":
                continue
            seen.add(eid)
            px, qty, fee = r.get("exec_price"), r.get("exec_qty"), r.get("exec_fee")
            impl = (1e4 * float(fee) / (float(px) * float(qty))) if px and qty and fee is not None else None
            mk = bool(r.get("is_maker"))
            row = {"symbol": r.get("symbol"), "leg": r.get("leg"), "is_maker": mk, "fee_rate": r.get("fee_rate"), "implied_bp": impl, "exec_id": eid}
            if r.get("symbol") == "TSLAUSDT":
                row["fees_yaml_bp"] = float(fees["tradfi"]["maker_bps" if mk else "taker_bps"])
                row["match"] = impl is not None and abs(impl - row["fees_yaml_bp"]) <= 0.05
                rows.append(row)
            else:
                row["fees_yaml_bp"] = float(fees["crypto"]["maker_bps" if mk else "taker_bps"])
                crypto.append(row)
    n_ok = sum(r["match"] for r in rows)
    cm = Counter((r["is_maker"], round(r["implied_bp"], 2)) for r in crypto if r["implied_bp"] is not None)
    res = {"id": "D-TF-FEE", "result": ("match" if rows and n_ok == len(rows) else "mismatch" if rows else "gap"), "bug": bool(rows and n_ok < len(rows)),
           "rate": n_ok / len(rows) if rows else None, "rate_text": f"{n_ok} / {len(rows)} TSLA fills at the fees.yaml TradFi rate",
           "tsla_fills": rows, "crypto_context": {"fills": len(crypto), "implied_bp_by_maker": {f"{k[0]}|{k[1]}": v for k, v in cm.most_common(12)}},
           "fees_yaml": fees, "fix_class": None if rows and n_ok == len(rows) else "user-decision",
           "impact": "fees.yaml TradFi row sizes every TradFi stop"}
    C.save("D-TF-FEE.json", res)
    return res


# ================================================================================================ D-LIVE-FILLDUP
def d_live_filldup() -> dict:
    first: dict[str, dict] = {}
    per_key = defaultdict(lambda: {"lines": 0, "exec_ids": set(), "order_ids": set(), "exec_ms": [None, None], "ts": [None, None]})
    dup_lines, differ, total = 0, 0, 0
    by_hour = Counter()
    gaps = defaultdict(list)
    last_seen: dict[str, float] = {}
    for f in sorted(LIVE_J.glob("*/fill.jsonl")):
        for r in stream_jsonl(f):
            total += 1
            eid = r.get("exec_id")
            key = (r.get("symbol"), r.get("trade_id"), r.get("leg"), r.get("create_type") or r.get("exit_kind"))
            e = per_key[key]
            e["lines"] += 1
            e["exec_ids"].add(eid)
            e["order_ids"].add(r.get("order_id"))
            for i, v in ((0, r.get("exec_ms")), (1, r.get("exec_ms"))):
                if v is not None:
                    e["exec_ms"][i] = v if e["exec_ms"][i] is None else (min if i == 0 else max)(e["exec_ms"][i], v)
            ts = r.get("ts")
            if ts:
                e["ts"][0] = ts if e["ts"][0] is None else min(e["ts"][0], ts)
                e["ts"][1] = ts if e["ts"][1] is None else max(e["ts"][1], ts)
            sig = (r.get("exec_price"), r.get("exec_qty"), r.get("exec_fee"), r.get("exec_ms"))
            if eid in first:
                dup_lines += 1
                if first[eid]["sig"] != sig:
                    differ += 1
                if ts:
                    by_hour[ts[:13]] += 1
                    tsec = datetime.fromisoformat(ts).timestamp()
                    if eid in last_seen:
                        gaps[r.get("symbol")].append(tsec - last_seen[eid])
                    last_seen[eid] = tsec
            else:
                first[eid] = {"sig": sig, "ts": ts, "symbol": r.get("symbol"), "trade_id": r.get("trade_id")}
                if ts:
                    last_seen[eid] = datetime.fromisoformat(ts).timestamp()
    keys = []
    for k, e in per_key.items():
        keys.append({"symbol": k[0], "trade_id": k[1], "leg": k[2], "kind": k[3], "lines": e["lines"], "distinct_exec_id": len(e["exec_ids"]),
                     "distinct_order_id": len(e["order_ids"]), "exec_ms_range": [C.iso(e["exec_ms"][0]), C.iso(e["exec_ms"][1])], "ts_range": e["ts"],
                     "lines_per_exec_id": e["lines"] / max(len(e["exec_ids"]), 1)})
    keys.sort(key=lambda x: -x["lines"])
    dup_keys = [k for k in keys if k["lines_per_exec_id"] > 1.5]
    trade_ids = {k["trade_id"] for k in dup_keys}
    w0 = min((k["ts_range"][0] for k in dup_keys if k["ts_range"][0]), default=None)
    w1 = max((k["ts_range"][1] for k in dup_keys if k["ts_range"][1]), default=None)
    # ---- position_update / snapshot / order / manual_action / risk_decision inside the window
    pu = Counter()
    pu_range = defaultdict(lambda: [None, None])
    snap_src = Counter()
    snap_write = Counter()
    snap_by_hour = Counter()
    snap_notes_closed = 0
    acts = []
    for f in sorted(LIVE_J.glob("*/position_update.jsonl")):
        for r in stream_jsonl(f):
            if r.get("trade_id") in trade_ids:
                pu[(r.get("trade_id"), r.get("action"))] += 1
                ts = r.get("ts")
                rr = pu_range[(r.get("trade_id"), r.get("action"))]
                rr[0] = ts if rr[0] is None else min(rr[0], ts)
                rr[1] = ts if rr[1] is None else max(rr[1], ts)
    if w0 and w1:
        for f in sorted(LIVE_J.glob("*/snapshot.jsonl")):
            day = f.parent.name
            if not (w0[:10] <= day <= w1[:10]):
                continue
            for r in stream_jsonl(f):
                ts = r.get("ts") or ""
                if not (w0 <= ts <= w1):
                    continue
                src = r.get("source")
                snap_src[src] += 1
                snap_write[(src, r.get("write"))] += 1
                snap_by_hour[ts[:13]] += 1
                if any("CLOSED by" in str(n) for n in (r.get("notes") or [])):
                    snap_notes_closed += 1
        for kind in ("order", "manual_action", "risk_decision", "decision"):
            for f in sorted(LIVE_J.glob(f"*/{kind}.jsonl")):
                day = f.parent.name
                if not (w0[:10] <= day <= w1[:10]):
                    continue
                for r in stream_jsonl(f):
                    ts = r.get("ts") or ""
                    if w0 <= ts <= w1:
                        acts.append({"kind": kind, "ts": ts, "action": r.get("action"), "symbol": r.get("symbol") or (r.get("intent") or {}).get("symbol"),
                                     "trade_id": r.get("trade_id")})
    # ---- live state file (read only)
    st = C.read_json(ROOT / "data" / "live" / "state.json", {}) or {}
    st_tr = [{"id": t.get("id"), "symbol": t.get("symbol"), "status": t.get("status"), "closed_ms": C.iso(t.get("closed_ms")), "exit_kind": t.get("exit_kind"), "time_stop_ms": C.iso(t.get("time_stop_ms"))}
             for t in (st.get("trades") or []) if t.get("id") in trade_ids]
    st_mtime = datetime.fromtimestamp((ROOT / "data" / "live" / "state.json").stat().st_mtime, UTC).isoformat() if (ROOT / "data" / "live" / "state.json").exists() else None
    # ---- readers of fill.jsonl (origin tree)
    readers = []
    try:
        g = subprocess.run(["git", "grep", "-n", "fill.jsonl", "origin/main", "--", "src", "scripts", "crates"], cwd=ROOT, capture_output=True, text=True, timeout=60).stdout
        files = sorted({ln.split(":")[1] for ln in g.splitlines() if ln.count(":") >= 2})
        for p in files:
            txt = C.origin_text(p)
            readers.append({"file": p, "lines": [i + 1 for i, ln in enumerate(txt.split("\n")) if "fill.jsonl" in ln][:6],
                            "mentions_exec_id": "exec_id" in txt or "execId" in txt,
                            "dedup_hint": [i + 1 for i, ln in enumerate(txt.split("\n")) if ("exec_id" in ln or "execId" in ln) and ("seen" in ln or "unique" in ln or "set(" in ln or "dedup" in ln.lower() or "in ids" in ln)][:6]})
    except (OSError, subprocess.SubprocessError) as e:
        readers.append({"error": str(e)})
    status_callers = []
    try:
        g = subprocess.run(["git", "grep", "-n", "-E", "live status|live_status.sh", "origin/main", "--", "scripts", "src", "crates"], cwd=ROOT,
                           capture_output=True, text=True, timeout=60).stdout
        status_callers = [ln.split(":", 1)[1][:200] for ln in g.splitlines()][:20]
    except (OSError, subprocess.SubprocessError):
        pass
    code = {"reconcile_fill_write": where("crates/atx/src/live.rs", ["\"fill\",", "\"action\": \"closed\"", "pub(crate) fn jw", "pub async fn status", "if lock.is_some()",
                                                                     "let lock = if self.venue.writable", "pub async fn reconcile_cmd", "if self.venue.writable {"])}
    # per duplicate key: its own window (first .. last duplicate write) -> actions on that symbol, status snapshots
    snap_ts = []
    for f in sorted(LIVE_J.glob("*/snapshot.jsonl")):
        for r in stream_jsonl(f):
            snap_ts.append((r.get("ts") or "", r.get("source"), r.get("write")))
    snap_ts.sort()
    per_key_window = []
    sym_acts = []
    for k in dup_keys:
        a0, a1 = k["ts_range"]
        ka = [a for a in acts if a["kind"] in ("order", "manual_action") and a["symbol"] == k["symbol"] and a0 <= a["ts"] <= a1]
        sym_acts += ka
        sn = Counter(s for t, s, _w in snap_ts if a0 <= t <= a1)
        per_key_window.append({"symbol": k["symbol"], "trade_id": k["trade_id"], "window": [a0, a1], "order_or_manual_actions": ka,
                               "snapshots_by_source": dict(sn), "lines": k["lines"], "distinct_exec_id": k["distinct_exec_id"]})
    # watchdog logs (read only): restarts, 'no active bot trade <id>' and the journal-type error per day
    wd = {"per_day": {}, "no_active_by_trade": {}}
    rx_na = re.compile(r"^(\S+) time stop (\S+): no active bot trade")
    for f in sorted((ROOT / "logs").glob("watchdog_2026*.log")):
        c = Counter()
        try:
            with f.open(encoding="utf-8", errors="replace") as fh:
                for ln in fh:
                    if ln.startswith("### start"):
                        c["starts"] += 1
                    elif "unknown journal event type" in ln:
                        c["journal_type_error"] += 1
                    elif "restart in" in ln:
                        c["exited"] += 1
                    m = rx_na.match(ln)
                    if m:
                        c["no_active_bot_trade"] += 1
                        e = wd["no_active_by_trade"].setdefault(m.group(2), {"n": 0, "first": m.group(1), "last": m.group(1)})
                        e["n"] += 1
                        e["last"] = m.group(1)
        except OSError:
            continue
        if c:
            wd["per_day"][f.stem[9:]] = dict(c)
    wd["launch"] = lines_matching("scripts/ops/desk_start.sh", r"watchdog", 5)
    code["watchdog_close_path"] = where("crates/atx/src/live.rs", ["pub async fn close(", "no active bot trade", "pub async fn watchdog",
                                                                   "let r = self.close(&id, \"time stop (watchdog)\")", "\"kind\": \"time_stop\""])
    exact = differ == 0 and dup_lines > 0
    snap_ro = sum(v for (src, w), v in snap_write.items() if w is False or (src or "").endswith("status"))
    explained = snap_ro > 0 or any(v.get("n", 0) for v in wd["no_active_by_trade"].values())
    result = "match" if (exact and explained and not sym_acts) else ("mismatch" if dup_lines else "descriptive")
    gap_med = {s: float(np.median(v)) for s, v in gaps.items() if v}
    res = {"id": "D-LIVE-FILLDUP", "result": result, "bug": dup_lines > 0, "rate": dup_lines / total if total else None,
           "rate_text": f"{dup_lines} / {total} fill lines repeat an exec_id already written",
           "distinct_exec_ids": len(first), "duplicate_lines_with_different_fields": differ, "dup_window": [w0, w1],
           "keys_top": keys[:20], "dup_keys": dup_keys, "median_seconds_between_duplicate_writes": gap_med,
           "dup_lines_by_day": dict(sorted(Counter(k[:10] for k in by_hour.elements()).items())),
           "position_update_affected": {f"{k[0]}|{k[1]}": v for k, v in pu.items()}, "position_update_ranges": {f"{k[0]}|{k[1]}": v for k, v in pu_range.items()},
           "snapshots_in_window_by_source": dict(snap_src), "snapshots_by_source_write": {f"{k[0]}|{k[1]}": v for k, v in snap_write.items()},
           "snapshots_per_hour_median": float(np.median(list(snap_by_hour.values()))) if snap_by_hour else None, "snapshots_with_closed_note": snap_notes_closed,
           "actions_in_window": acts[:200], "actions_in_window_count": dict(Counter(a["kind"] for a in acts)),
           "order_or_manual_actions_on_affected_symbols": sym_acts, "per_key_window": per_key_window, "watchdog_logs": wd,
           "state_file": {"mtime_utc": st_mtime, "affected_trades": st_tr},
           "readers": readers, "status_callers_origin": status_callers, "code_facts": code,
           "fix_class": "user-decision" if dup_lines else None,
           "impact": "readers that do not de-duplicate by exec_id over-count those executions; atx journal writes in a read-only reconcile (needs-new-version)"}
    C.save("D-LIVE-FILLDUP.json", res)
    return res


# ================================================================================================ D-XS-BASISPRINT
def d_xs_basisprint() -> dict:
    from ai_trader.research.microrep.premise import xs_files

    files = xs_files(datetime(2026, 11, 1, tzinfo=UTC), datetime(2026, 12, 29, 22, tzinfo=UTC))
    want = defaultdict(set)                       # date -> set of minute strings 'YYYY-MM-DDTHH:MM'
    snaps = []
    for t, rel in files:
        snaps.append((t, rel))
        for dm in (-2, -1, 0, 1, 2):
            tt = t + timedelta(minutes=dm)
            want[tt.strftime("%Y-%m-%d")].add(tt.strftime("%Y-%m-%dT%H:%M"))
    tape = {}                                     # (coin, minute) -> (basis_bp, mark, index)
    for day, mins in sorted(want.items()):
        p = ROOT / "data" / "journal" / "xvenue" / f"{day}.jsonl"
        if not p.is_file():
            continue
        with p.open(encoding="utf-8", errors="replace") as fh:
            for line in fh:
                m = line[7:23]                     # {"ts":"YYYY-MM-DDTHH:MM
                if m not in mins:
                    continue
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                by = (r.get("venues") or {}).get("by") or {}
                tape[(r.get("sym"), m)] = (by.get("basis_bp"), by.get("mark"), by.get("index"))
    rows, no_tape = [], 0
    for t, rel in snaps:
        try:
            d = json.loads((ROOT / rel).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        for tok in d.get("tokens", []):
            coin = str(tok.get("symbol", "")).replace("USDT", "")
            if coin not in XV_COINS:
                continue
            b = (tok.get("basis_bp") or {}).get("mark_index")
            if b is None:
                continue
            hit = None
            for dm in (0, -1, 1, -2, 2):
                k = (coin, (t + timedelta(minutes=dm)).strftime("%Y-%m-%dT%H:%M"))
                if k in tape and tape[k][0] is not None:
                    hit = (dm, tape[k])
                    break
            if hit is None:
                no_tape += 1
                continue
            dm, (tb, mk, ix) = hit
            lr = 1e4 * math.log(mk / ix) if mk and ix and mk > 0 and ix > 0 else None
            rows.append({"coin": coin, "t": t.isoformat(), "dm": dm, "printed": float(b), "tape": float(tb), "tape_lr": lr, "d": float(b) - float(tb)})
    D = pl.DataFrame(rows) if rows else pl.DataFrame()
    if D.height:
        ad = D["d"].abs()
        within = float((ad <= 1.0).mean())
        med = float(ad.median())
        per = {c: {"n": g.height, "median_abs_d": float(g["d"].abs().median()), "p95_abs_d": float(g["d"].abs().quantile(0.95))} for (c,), g in D.group_by("coin")}
        exact_min = D.filter(pl.col("dm") == 0)
        within0 = float((exact_min["d"].abs() <= 1.0).mean()) if exact_min.height else None
    else:
        within = med = within0 = None
        per = {}
    ok = within is not None and within >= 0.9 and med <= 0.25
    res = {"id": "D-XS-BASISPRINT", "result": "match" if ok else ("mismatch" if D.height else "gap"), "bug": False,
           "rate": within, "rate_text": f"pairs within 1 bp: {within} of {D.height}; median |d| {med}",
           "premise": "confirmed" if ok else "wrong", "pairs": D.height, "snapshots": len(snaps), "pairs_without_tape_row": no_tape,
           "same_minute_within_1bp": within0, "per_coin": per,
           "code_facts": {"xs.basis_bp": where("src/ai_trader/desk/xs.py", ["def basis_bp", "_r(1e4 * math.log(a / b), 1)", "\"basis_bp\": basis_bp("]),
                          "xvenue_tape basis": where("scripts/xvenue_tape.py", ["d[\"basis_bp\"] = lr_bp(", "\"mark\": float(t[\"markPrice\"])"])},
           "fix_class": None, "impact": "XVBASIS premise (TRT-BASISCTR); TRT-BASISSD measured the printed basis"}
    C.save("D-XS-BASISPRINT.json", res)
    return res


# ================================================================================================ D-XV-TICK
def d_xv_tick() -> dict:
    inst = C.instruments(C.AS_OF)
    ticks = {r["symbol"]: r["tick_size"] for r in inst.iter_rows(named=True)}
    xm = pl.read_parquet(ROOT / "data" / "research" / "microrep" / "xv_minutes.parquet", columns=["coin", "mid_by"])
    med = {c: float(g["mid_by"].drop_nulls().median()) for (c,), g in xm.group_by("coin")}
    E = pl.read_parquet(ROOT / "data" / "research" / "microrep" / "xv_events.parquet", columns=["venue", "coin", "exc_bp"])
    coins = {}
    for c in XV_COINS:
        tk = ticks.get(f"{c}USDT")
        m = med.get(c)
        tb = 1e4 * float(tk) / m if tk and m else None
        coins[c] = {"tick_size": tk, "median_mid": m, "tick_bp": tb, "tick_bound": bool(tb is not None and tb > 1.0)}
    pairs = []
    for (v, c), g in E.group_by(["venue", "coin"]):
        tb = coins.get(c, {}).get("tick_bp")
        x = g["exc_bp"].abs().to_numpy()
        pairs.append({"venue": v, "coin": c, "spikes": len(x), "share_under_2_ticks": float((x < 2 * tb).mean()) if tb else None,
                      "tick_bound": coins.get(c, {}).get("tick_bound")})
    pairs.sort(key=lambda r: (r["coin"], r["venue"]))
    bound = sorted(c for c, v in coins.items() if v["tick_bound"])
    res = {"id": "D-XV-TICK", "result": "descriptive", "bug": False, "rate": len(bound) / len(coins),
           "rate_text": f"{len(bound)} / {len(coins)} xvenue coins tick-bound (Bybit perp tick / median mid > 1 bp)",
           "premise": "confirmed" if {"KAVA", "RARE", "SOPH"} <= set(bound) else "moved", "tick_bound": bound, "coins": coins, "pairs": pairs,
           "fix_class": None, "impact": "frozen tick-bound arm of TRT-RV4HL-L"}
    C.save("D-XV-TICK.json", res)
    return res


# ================================================================================================ D-JAN-FEEDS
def _dir_days(paths: list[Path], key) -> dict[str, int]:
    out = Counter()
    for p in paths:
        try:
            out[key(p)] += p.stat().st_size
        except OSError:
            continue
    return dict(out)


def _tree_bytes_by_mtime_day(root: Path) -> tuple[int, dict[str, int], float]:
    tot, by, last = 0, Counter(), 0.0
    for dp, _dn, fn in os.walk(root):
        for f in fn:
            try:
                s = os.stat(os.path.join(dp, f))
            except OSError:
                continue
            tot += s.st_size
            by[datetime.fromtimestamp(s.st_mtime, UTC).strftime("%Y-%m-%d")] += s.st_size
            last = max(last, s.st_mtime)
    return tot, dict(by), last


def d_jan_feeds() -> dict:
    now = time.time()
    days7 = [(datetime.now(UTC) - timedelta(days=i)).strftime("%Y-%m-%d") for i in range(1, 8)]
    feeds = {}
    # desk xs.json archive
    xs = sorted((ROOT / "research" / "desk").glob("20??-??-??/*/xs.json"))
    xs_days = _dir_days(xs, lambda p: p.parent.parent.name)
    last = max((p.stat().st_mtime for p in xs[-200:]), default=0)
    feeds["xs_archive"] = {"last_write": C.iso(int(last * 1000)), "hours_since": (now - last) / 3600, "bytes_per_day_med7": float(np.median([xs_days.get(d, 0) for d in days7])),
                           "files_per_day_last": Counter(p.parent.parent.name for p in xs[-100:]).most_common(3), "reads": ["TRT-BASISSD-L"]}
    xv = sorted((ROOT / "data" / "journal" / "xvenue").glob("*.jsonl"))
    xv_days = {p.stem: p.stat().st_size for p in xv}
    last = max((p.stat().st_mtime for p in xv), default=0)
    feeds["xvenue_journal"] = {"last_write": C.iso(int(last * 1000)), "hours_since": (now - last) / 3600,
                               "bytes_per_day_med7": float(np.median([xv_days.get(d, 0) for d in days7])), "reads": ["TRT-RV4HL-L"]}
    for name, sub in (("flow_3s", "flow_3s/venue=bybit/category=linear"), ("flow_1m", "flow_1m/venue=bybit/category=linear")):
        root = C.LAKE / sub
        ds = sorted(root.glob("date=*"))
        byd = {}
        for d in ds[-9:]:
            byd[d.name[5:]] = sum(f.stat().st_size for f in d.rglob("*") if f.is_file())
        last = max((f.stat().st_mtime for f in ds[-1].rglob("*") if f.is_file()), default=0) if ds else 0
        feeds[name] = {"last_write": C.iso(int(last * 1000)), "hours_since": (now - last) / 3600, "last_date": ds[-1].name[5:] if ds else None,
                       "first_date": ds[0].name[5:] if ds else None, "bytes_per_day_med7": float(np.median([byd.get(d, 0) for d in days7])), "reads": []}
    # lake bars (TradFi last 1h) and funding: latest known_ts
    con = C.duck("250MB")
    for name, glob_, extra in (("bars_tradfi_1h", "bars/venue=bybit/**/*.parquet", "AND symbol IN ('NVDAUSDT','TSLAUSDT','QQQUSDT','XAUUSDT') AND freq = '1h' AND price_type = 'last'"),
                               ("funding", "funding/venue=bybit/**/*.parquet", "AND symbol IN ('BTCUSDT','ETHUSDT','SOLUSDT')")):
        try:
            r = con.execute(f"SELECT max(known_ts), max(event_ts) FROM read_parquet('{C.q(C.LAKE)}/{glob_}', hive_partitioning = true, union_by_name = true) "
                            f"WHERE known_ts >= now() - INTERVAL 5 DAY {extra}").fetchone()
            kt = r[0]
            feeds[name] = {"last_known_ts": str(kt), "last_event_ts": str(r[1]),
                           "hours_since": (now - kt.timestamp()) / 3600 if kt is not None else None,
                           "reads": ["AUD-TFSIG-SESS-L"] if name.startswith("bars") else ["AUD-ER-FUND-L"]}
        except Exception as e:  # noqa: BLE001 - reported
            feeds[name] = {"error": f"{type(e).__name__}: {str(e)[:200]}"}
    feeds["flow_3s"]["reads"] = ["(EXECCOST, not JANREP)"]
    feeds["flow_1m"]["reads"] = ["(EXECCOST MEC-AS1-1M, not JANREP)"]
    du = shutil.disk_usage(ROOT)
    lake_tot, lake_by, _ = _tree_bytes_by_mtime_day(C.LAKE)
    growth = {
        "lake_mtime_bytes_med7": float(np.median([lake_by.get(d, 0) for d in days7])),
        "xvenue_med7": feeds["xvenue_journal"]["bytes_per_day_med7"],
        "xs_archive_med7": feeds["xs_archive"]["bytes_per_day_med7"],
    }
    per_day = sum(growth.values())
    floor = 20e9
    free = du.free
    days_to_floor = (free - floor) / per_day if per_day > 0 else None
    floor_date = (datetime.now(UTC) + timedelta(days=days_to_floor)).date().isoformat() if days_to_floor is not None and days_to_floor >= 0 else ("already below" if days_to_floor is not None else None)
    import yaml

    budget = yaml.safe_load((ROOT / "config" / "settings.yaml").read_text(encoding="utf-8")).get("storage", {})
    reads = {"TRT-BASISSD-L": ("2027-01-31", "xs_archive"), "TRT-RV4HL-L": ("2027-01-31", "xvenue_journal"),
             "AUD-TFSIG-SESS-L": ("2027-02-28", "bars_tradfi_1h"), "AUD-ER-FUND-L": ("2027-06-30", "funding")}
    risk = {}
    for rid, (dend, feed) in reads.items():
        h = feeds.get(feed, {}).get("hours_since")
        stale = h is None or h > 24
        floor_hit = isinstance(floor_date, str) and (floor_date == "already below" or floor_date <= dend)
        risk[rid] = {"data_end": dend, "feed": feed, "stale": stale, "floor_before_data_end": floor_hit, "at_risk": bool(stale or floor_hit)}
    fresh = sum(1 for f in feeds.values() if isinstance(f.get("hours_since"), (int, float)) and f["hours_since"] <= 2)
    res = {"id": "D-JAN-FEEDS", "result": "descriptive", "bug": False, "rate": fresh / len(feeds),
           "rate_text": f"{fresh} / {len(feeds)} feeds written in the last 2 hours", "feeds": feeds,
           "disk": {"free_gb": free / 1e9, "total_gb": du.total / 1e9, "lake_gb": lake_tot / 1e9, "budget_gb": budget.get("budget_gb"),
                    "floor_gb": floor / 1e9, "growth_bytes_per_day": growth, "growth_gb_per_day": per_day / 1e9,
                    "days_to_floor": days_to_floor, "floor_date": floor_date},
           "reads_at_risk": risk, "fix_class": "user-decision" if any(v["at_risk"] for v in risk.values()) else None,
           "impact": "JANREP premise; data gap 1 (disk) before the 2027-02-03 reads"}
    C.save("D-JAN-FEEDS.json", res)
    return res


CHECKS = {"as1be": d_as1_be, "as1freq": d_as1_freq, "fundbase": d_fund_base, "fwdfund": d_v1c_fwdfund, "tf4h": d_tf_4hbuild,
          "idxwknd": d_tf_idxwknd, "tffee": d_tf_fee, "filldup": d_live_filldup, "basisprint": d_xs_basisprint, "xvtick": d_xv_tick,
          "janfeeds": d_jan_feeds}


if __name__ == "__main__":
    for name in (sys.argv[1:] or list(CHECKS)):
        t0 = time.time()
        r = CHECKS[name]()
        C.log(name, r["id"], r["result"], r.get("rate_text"), r.get("premise"), f"{time.time() - t0:.0f}s")
