"""D-CH-1: the challenge card's funding percentile window (desk/challenge.py:549-551 one 200-print REST page) against the
90-day window its calibration uses (:1447-1460). challenge.funding_features / score_points / verdict_of are imported."""

from __future__ import annotations

import json
from collections import Counter
from datetime import timedelta

import numpy as np
import polars as pl

from ai_trader.research.dchk5 import common as C
from ai_trader.research.readaud import common as RC

ROOT = C.ROOT
CH = ROOT / "data" / "desk" / "challenge"
KNOWN_LAG = timedelta(seconds=60)       # altwk / REST-cache prints: known 60 s after settlement (their stored known_ts is a fetch time)


def cards() -> list[dict]:
    out = []
    for p in sorted(CH.glob("2026*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        for c in d.get("cards", []):
            fu = ((c.get("positioning") or {}).get("funding") or {})
            if fu.get("pct") is None:
                continue
            out.append({"doc": p.name, "symbol": c["symbol"], "side": c["side"], "as_of": c["as_of"], "funding": fu, "points": c.get("points") or {},
                        "core_verdict": c.get("core_verdict"), "verdict": c.get("verdict"), "kind": c.get("kind")})
    return out


def merged_funding(symbols: list[str]) -> pl.DataFrame:
    lk = RC.lake_funding(symbols, C.utc(2026, 6, 1), as_of=C.utc(2026, 12, 29, 9)).select("symbol", "event_ts", "rate", "known_ts")
    parts = [lk.with_columns(pl.lit(0).alias("src"))]
    for s in symbols:
        f = RC.ALTF / f"{s}.parquet"
        if f.is_file():
            a = pl.read_parquet(f).filter(pl.col("ts") >= C.ms(C.utc(2026, 6, 1)))
            a = a.select(pl.lit(s).alias("symbol"), pl.from_epoch("ts", time_unit="ms").dt.replace_time_zone("UTC").alias("event_ts"), "rate")
            parts.append(a.with_columns((pl.col("event_ts") + KNOWN_LAG).alias("known_ts"), pl.lit(1).alias("src")))
    rc = ROOT / "data" / "desk" / "funding_rest_cache.parquet"
    if rc.is_file():
        r = pl.read_parquet(rc).filter(pl.col("symbol").is_in(symbols)).select("symbol", "event_ts", "rate")
        parts.append(r.with_columns((pl.col("event_ts") + KNOWN_LAG).alias("known_ts"), pl.lit(2).alias("src")))
    tu = "us"
    parts = [p.with_columns(pl.col("event_ts").dt.cast_time_unit(tu).dt.convert_time_zone("UTC"), pl.col("known_ts").dt.cast_time_unit(tu).dt.convert_time_zone("UTC"),
                            pl.col("rate").cast(pl.Float64), pl.col("src").cast(pl.Int8)) for p in parts]
    m = pl.concat(parts).sort(["symbol", "event_ts", "src"]).unique(["symbol", "event_ts"], keep="first", maintain_order=True)
    return m


def d_ch_1() -> dict:
    from datetime import datetime

    from ai_trader.desk import challenge as CHL

    cs = cards()
    syms = sorted({c["symbol"] for c in cs})
    F = merged_funding(syms)
    by = {s: F.filter(pl.col("symbol") == s).sort("event_ts") for s in syms}
    rows = []
    for c in cs:
        a = datetime.fromisoformat(c["as_of"])
        f = by.get(c["symbol"])
        if f is None or f.height == 0:
            rows.append({**c, "status": "no funding on disk"})
            continue
        known = f.filter((pl.col("event_ts") <= a) & (pl.col("known_ts") <= a))
        p200 = CHL.funding_features(known.tail(200), a)
        full = CHL.funding_features(known, a)
        side = 1 if c["side"] == "long" else -1
        pts = {k: dict(v) for k, v in c["points"].items()}

        def pf(pct):
            if pct is None:
                return None
            return int((side < 0 and pct <= CHL.FUND_PCT_LO) or (side > 0 and pct >= CHL.FUND_PCT_HI))
        new_pf = pf(full.get("pct"))
        core_old = CHL.verdict_of(pts, CHL.CORE_KEYS)
        if new_pf is not None and "P_funding" in pts:
            pts2 = {**pts, "P_funding": {**pts["P_funding"], "pts": new_pf}}
            core_new, all_new = CHL.verdict_of(pts2, CHL.CORE_KEYS), CHL.verdict_of(pts2)
        else:
            core_new, all_new = core_old, CHL.verdict_of(pts)
        # interval switch inside the printed 72 h window (mean_ann_pct_72h annualised at the median interval)
        k72 = known.filter(pl.col("event_ts") > a - timedelta(hours=72))
        dt = np.diff(k72["event_ts"].dt.epoch("s").to_numpy()) / 3600 if k72.height > 1 else np.array([])
        mixed = bool(len(dt) and (np.unique(np.round(dt, 2)).size > 1))
        rows.append({"doc": c["doc"], "symbol": c["symbol"], "side": c["side"], "as_of": c["as_of"], "status": "ok",
                     "printed_pct": c["funding"].get("pct"), "printed_window_days": c["funding"].get("window_days"),
                     "rebuilt200_pct": p200.get("pct"), "rebuilt200_window_days": p200.get("window_days"),
                     "full_pct": full.get("pct"), "full_window_days": full.get("window_days"), "full_n": known.filter(pl.col("event_ts") > a - timedelta(days=90)).height,
                     "printed_pf": (c["points"].get("P_funding") or {}).get("pts"), "full_pf": new_pf,
                     "core_printed": c["core_verdict"], "core_recomputed_printed": core_old[1], "core_full": core_new[1],
                     "verdict_printed": c["verdict"], "verdict_full": all_new[1], "mixed_72h": mixed})
    ok = [r for r in rows if r["status"] == "ok"]
    repro = [r for r in ok if r["rebuilt200_pct"] is not None and abs(r["rebuilt200_pct"] - r["printed_pct"]) <= 1e-9]
    short = [r for r in ok if (r["printed_window_days"] or 0) < 80]
    reach = [r for r in ok if (r["full_window_days"] or 0) >= 85]
    short_reach = [r for r in short if (r["full_window_days"] or 0) >= 85]
    flips = [r for r in ok if r["full_pf"] is not None and r["printed_pf"] is not None and r["full_pf"] != r["printed_pf"]]
    core_ch = [r for r in ok if r["core_full"] != r["core_recomputed_printed"]]
    all_ch = [r for r in ok if r["verdict_full"] != r["verdict_printed"]]
    share = len(short_reach) / max(1, len(reach))
    # the recorded forward rows (data/desk/challenge/forward.jsonl, H-CH3D-1's input) matched by (as_of, symbol)
    key = {(r["as_of"], r["symbol"]): r for r in ok}
    fw = [json.loads(ln) for ln in (CH / "forward.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    fm = [(x, key.get((x["as_of"], x["symbol"]))) for x in fw]
    fm = [(x, r) for x, r in fm if r is not None]
    fwd = {"forward_rows": len(fw), "forward_rows_matched": len(fm),
           "forward_rows_P_funding_flips": sum(r["full_pf"] is not None and r["full_pf"] != x["points"].get("P_funding") for x, r in fm),
           "forward_rows_core_changes": sum(r["core_full"] != x["core_verdict"] for x, r in fm),
           "forward_rows_verdict_changes": sum(r["verdict_full"] != x["verdict"] for x, r in fm),
           "forward_rows_into_reversal_warning": sum(r["verdict_full"] == "reversal warning" != x["verdict"] for x, r in fm),
           "forward_rows_out_of_reversal_warning": sum(x["verdict"] == "reversal warning" != r["verdict_full"] for x, r in fm)}
    pw = np.array([r["printed_window_days"] for r in ok if r["printed_window_days"] is not None])
    return {"result": "mismatch" if share > 0.10 else "match", "bug": share > 0.10, "cards_with_funding": len(cs), "cards_rebuilt": len(ok),
            "symbols": len(syms), "no_funding_on_disk": len(rows) - len(ok),
            "step0_rebuilt200_equals_printed": len(repro), "step0_share": len(repro) / max(1, len(ok)),
            "printed_window_days_min_med_max": [float(pw.min()), float(np.median(pw)), float(pw.max())] if len(pw) else None,
            "printed_window_lt_80d": len(short), "full_window_ge_85d": len(reach), "short_where_85d_existed": len(short_reach),
            "share_short_where_85d_existed": share, "P_funding_flips": len(flips), "flips_by_direction": dict(Counter(f"{r['printed_pf']}->{r['full_pf']}" for r in flips)),
            "flip_symbols": dict(Counter(r["symbol"] for r in flips)), "core_verdict_changes": len(core_ch),
            "core_changes_by_pair": dict(Counter(f"{r['core_recomputed_printed']} -> {r['core_full']}" for r in core_ch)),
            "full_verdict_changes": len(all_ch), "mixed_interval_72h_cards": sum(r["mixed_72h"] for r in ok),
            "core_printed_equals_recomputed": sum(r["core_printed"] == r["core_recomputed_printed"] for r in ok),
            "abs_pct_diff_median": float(np.median([abs(r["full_pct"] - r["printed_pct"]) for r in ok if r["full_pct"] is not None])) if ok else None,
            **fwd, "examples_flips": flips[:15], "rows_file": "data/research/dchk5/dch1_rows.parquet", "_rows": rows}
