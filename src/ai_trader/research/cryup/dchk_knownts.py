"""D-KNOWNTS-IMPACT (DCHK18 exact check 4; descriptive, no statistic recomputed).

Which recorded verdicts since 2026-11-15 read lake rows the live system did not have?

1. Late-arrival tables (FEEDQA's write-time method, feedqa.dchecks._late_arrivals, extended to lake bars):
   for every lake input class (alt_series per (source, series_id): Deribit DVOL, Deribit perp funding, SVI, Fear & Greed,
   stablecoins; bars per (venue, price_type, freq)), every key (series_id / entity / event_ts, or symbol / event_ts) with
   event_ts in [2026-07-01, now): its first REGULAR write time (the 13-digit ms in a `part-<ms>-<8 hex>.parquet` name; dedup /
   compaction files carry a rewrite time and are not write times) and known_ts. A key is LATE iff event_ts >= 2026-11-15 (the
   live phase) and first write - known_ts > 60 min. Keys of the live phase present only in dedup files are counted as 'no
   write time' (reported, not late).
2. Row classification: a result row (origin's research/hypotheses_results.jsonl, ts >= 2026-11-15) reads a class when its
   registry text (title, statement, test, segments) or its own data / note fields name it (regex per class, below), or when its
   programme's code (src/ai_trader/research/<programme>/, when metrics.programme names one) calls the lake on that table.
   Negative mentions ('no lake write', 'nothing ... lake ... touched') are stripped first. Disclosed approximation: the text
   does not always name the symbols or frequency read; lake bars default to Bybit LAST 1h unless 4h / 1d / mark / index is
   named. Bars fetched after an outage carry final exchange values: a late bar matters for a replay of the live system's
   information set at a time t, not for an event study that only needs the bar's value (both are reported; nothing judged).
3. Share per row and class = late keys / all keys of the class with event_ts in the row's holdout window [2026-07-01, row ts);
   llm_in_sample rows have no holdout window (share 0 by construction). Ids with any class share > 1 % are listed.
Read-only: lake file listings and parquet reads; nothing written outside data/research/cryup/.
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from datetime import UTC, datetime

import numpy as np
import polars as pl

from . import common as C

LAKE = C.ROOT / "data" / "lake"
_PART = re.compile(r"^part-(\d{13})-[0-9a-f]{8}\.parquet$")
_ANY = re.compile(r"^part-(\d{13})-")
HO0 = int(datetime(2026, 7, 1, tzinfo=UTC).timestamp() * 1000)
LIVE0 = int(datetime(2026, 11, 15, tzinfo=UTC).timestamp() * 1000)
LATE_MIN = 60.0

ALT = {"alt:deribit_dvol": ("deribit", r"dvol"), "alt:deribit_funding": ("deribit", r"fund"), "alt:svi": ("deribit_svi", None),
       "alt:fear_greed": ("alternative_me", None), "alt:stablecoins": ("defillama", None)}
BARS = {"bars:bybit_last_1h": "venue=bybit/price_type=last/freq=1h", "bars:bybit_last_4h": "venue=bybit/price_type=last/freq=4h",
        "bars:bybit_last_1d": "venue=bybit/price_type=last/freq=1d", "bars:bybit_mark_1h": "venue=bybit/price_type=mark/freq=1h",
        "bars:bybit_mark_4h": "venue=bybit/price_type=mark/freq=4h", "bars:bybit_index_1h": "venue=bybit/price_type=index/freq=1h",
        "bars:bybit_last_15m": "venue=bybit/price_type=last/freq=15m", "bars:bybit_last_5m": "venue=bybit/price_type=last/freq=5m"}
TEXT = {"alt:deribit_dvol": r"\bdvol\b", "alt:deribit_funding": r"deribit[^.;]{0,40}funding|funding[^.;]{0,40}deribit",
        "alt:svi": r"\bsvi\b", "alt:fear_greed": r"fear\s*(&|and)\s*greed|\bf&g\b|\bfng\b|alternative[_.]me",
        "alt:stablecoins": r"stablecoin|defillama", "lake_bars": r"\blake\b|read_asof|Lake\(\)"}


def _ms(col: str) -> pl.Expr:
    return pl.col(col).cast(pl.Datetime("ms", "UTC")).cast(pl.Int64)


def _scan(files: list, keycols: list[str], extra_filter=None) -> pl.DataFrame:
    """Per key: first regular write (ms), known_ts (ms) of that first write's row, event_ts (ms), any-file presence."""
    frames = []
    for p in files:
        m = _ANY.match(p.name)
        if not m:
            continue
        reg = bool(_PART.match(p.name))
        cols = [c for c in (*keycols, "event_ts", "known_ts") if c != "event_ts" or True]
        d = pl.read_parquet(p, columns=list(dict.fromkeys([*keycols, "event_ts", "known_ts"])))
        d = d.with_columns(_ms("event_ts").alias("e"), _ms("known_ts").alias("k")).filter(pl.col("e") >= HO0)
        if extra_filter is not None:
            d = d.filter(extra_filter)
        if d.height == 0:
            continue
        frames.append(d.select(*[pl.col(c).cast(pl.Utf8) for c in keycols if c != "event_ts"], "e", "k",
                               pl.lit(int(m.group(1)) if reg else None, dtype=pl.Int64).alias("w")))
        del cols
    if not frames:
        return pl.DataFrame()
    a = pl.concat(frames, how="vertical_relaxed")
    keys = [c for c in keycols if c != "event_ts"] + ["e"]
    first = a.filter(pl.col("w").is_not_null()).sort("w").group_by(keys, maintain_order=True).agg(pl.col("w").first(), pl.col("k").first())
    allk = a.group_by(keys).agg(pl.col("k").min().alias("k_any"))
    j = allk.join(first, on=keys, how="left")
    lag = (pl.col("w") - pl.col("k")) / 60000.0
    return j.with_columns(lag.alias("lag_min"), ((pl.col("e") >= LIVE0) & ((pl.col("w") - pl.col("k")) / 60000.0 > LATE_MIN)).fill_null(False).alias("late"),
                          ((pl.col("e") >= LIVE0) & pl.col("w").is_null()).alias("no_write"))


def late_tables() -> dict:
    out = {}
    for cls, (src, pat) in ALT.items():
        base = LAKE / "alt_series" / f"source={src}"
        files = sorted(base.rglob("*.parquet"))
        flt = pl.col("series_id").str.contains(f"(?i){pat}") if pat else None
        out[cls] = _scan(files, ["series_id", "entity"], flt)
    for cls, rel in BARS.items():
        base = LAKE / "bars" / rel
        files = sorted(p for p in base.rglob("*.parquet") if "year=2026" in str(p).replace("\\", "/"))
        out[cls] = _scan(files, ["symbol"])
    return out


def summary(tab: dict) -> dict:
    s = {}
    for cls, d in tab.items():
        if d.height == 0:
            s[cls] = {"keys": 0}
            continue
        live = d.filter(pl.col("e") >= LIVE0)
        lw = live.filter(pl.col("w").is_not_null())
        s[cls] = {"keys_since_0701": d.height, "live_keys": live.height, "live_with_regular_write": lw.height, "live_no_write_time": int(live["no_write"].sum()),
                  "live_late_gt60": int(live["late"].sum()), "share_live_late": float(live["late"].mean()) if live.height else None,
                  "lag_q50_min": float(lw["lag_min"].median()) if lw.height else None, "lag_max_min": float(lw["lag_min"].max()) if lw.height else None}
    return s


NEG = re.compile(r"no lake[^.;]*|lake writes?|writ\w*[^.;]{0,30}(to|in) the lake[^.;]*|(not|nothing|never)[^.;]{0,40}lake[^.;]*", re.I)


def strip_neg(t: str) -> str:
    """Remove negative mentions ('no lake write', 'nothing ... the lake ... touched') before the lake regex."""
    return NEG.sub(" ", t)


def _reg_text(reg: dict, hid: str) -> str:
    e = reg.get(hid) or {}
    return " ".join(str(e.get(k, "")) for k in ("title", "statement", "test", "segments", "h1"))


CODE_SERIES = {"alt:deribit_dvol": r"dvol_close|dvol", "alt:deribit_funding": r"perp_funding", "alt:svi": r"deribit_svi|iv_(atm|rr25|bf25|ts_slope|basis)",
               "alt:fear_greed": r"fear_greed|alternative_me", "alt:stablecoins": r"stablecoins_total|defillama"}


def _prog_classes(prog: str | None, cache: dict) -> set:
    """Lake tables a programme's code reads: an actual read_asof('bars' | 'alt_series', ...) call, and for alt_series the series
    literals named in the same package (docstrings included; this package, cryup, is excluded: its D-KNOWNTS module names
    every series without reading them through read_asof)."""
    if not prog:
        return set()
    if prog in cache:
        return cache[prog]
    name = prog.lower().replace("-", "")
    d = C.ROOT / "src" / "ai_trader" / "research" / name
    cl = set()
    if d.is_dir() and name != "cryup":
        t = " ".join(p.read_text(encoding="utf-8", errors="ignore") for p in d.glob("*.py"))
        if re.search(r"read_asof\(\s*[\"']bars[\"']", t):
            cl.add("lake_bars")
        if re.search(r"read_asof\(\s*[\"']alt_series[\"']", t):
            hit = {c for c, pat in CODE_SERIES.items() if re.search(pat, t, re.I)}
            cl |= hit or {"alt:unspecified"}
    cache[prog] = cl
    return cl


def bar_classes(text: str) -> list[str]:
    t = text.lower()
    out = ["bars:bybit_last_1h"]
    if re.search(r"\b4h\b", t):
        out.append("bars:bybit_last_4h")
    if re.search(r"\b1d\b|daily bar", t) and "lake" in t:
        out.append("bars:bybit_last_1d")
    if "mark" in t:
        out.append("bars:bybit_mark_1h")
    if "index price" in t or "price_type=index" in t:
        out.append("bars:bybit_index_1h")
    return out


def run() -> dict:
    C.log("knownts: late tables")
    tab = late_tables()
    summ = summary(tab)
    C.log("knownts: summary", summ)
    rows = [json.loads(x) for x in C.origin_text("research/hypotheses_results.jsonl").splitlines() if x.strip()]
    rows = [r for r in rows if r["ts"] >= "2026-11-15"]
    reg = C.origin_registry()
    cache: dict = {}
    # precompute per class sorted event arrays for window shares
    arr = {}
    for cls, d in tab.items():
        if d.height:
            o = d.sort("e")
            arr[cls] = (o["e"].to_numpy(), np.cumsum(o["late"].to_numpy().astype(np.int64)), np.cumsum(o["no_write"].to_numpy().astype(np.int64)))
    per_row = []
    for r in rows:
        m = r.get("metrics") or {}
        prog = m.get("programme") or m.get("program")
        text = strip_neg(" ".join([_reg_text(reg, r["id"]), str(r.get("data") or ""), str(r.get("note") or "")]))
        code_cl = _prog_classes(prog if isinstance(prog, str) else None, cache)
        cl = {c for c, p in TEXT.items() if re.search(p, text, re.I)} | code_cl
        if not cl:
            continue
        classes = sorted(c for c in cl if c.startswith("alt:"))
        if "lake_bars" in cl:
            classes += bar_classes(text)
        t_ms = int(datetime.fromisoformat(r["ts"]).timestamp() * 1000)
        seg = r["segment"]
        shares = {}
        for c in classes:
            if c not in arr or "clean_holdout" not in seg and seg != "pooled":
                shares[c] = 0.0 if c in arr else None
                continue
            e, cl_, cn = arr[c]
            i = int(np.searchsorted(e, t_ms, side="left"))
            shares[c] = float(cl_[i - 1] / i) if i > 0 else 0.0
        mx = max((v for v in shares.values() if v is not None), default=0.0)
        desc = str(r["id"]).startswith("D-") or m.get("result") == "descriptive"
        per_row.append({"id": r["id"], "segment": seg, "ts": r["ts"], "programme": prog, "verdict": r["verdict"], "classes": classes, "share": shares, "max_share": mx,
                        "descriptive": desc, "code_confirmed": sorted(code_cl)})
    meas = [x for x in per_row if not x["descriptive"]]
    above = sorted({x["id"] for x in meas if x["max_share"] > 0.01})
    above_alt = sorted({x["id"] for x in meas if max(((v or 0) for k, v in x["share"].items() if k.startswith("alt:")), default=0) > 0.01} if meas else set(),
                       key=str) if meas else []
    code_alt = sorted({x["id"] for x in meas if any(c.startswith("alt:") for c in x["code_confirmed"])
                       and max(((v or 0) for k, v in x["share"].items() if k.startswith("alt:")), default=0) > 0.01})
    above_desc = sorted({x["id"] for x in per_row if x["descriptive"] and x["max_share"] > 0.01})
    by_id = defaultdict(list)
    for x in meas:
        if x["max_share"] > 0.01:
            by_id[x["id"]].append({"segment": x["segment"], "ts": x["ts"][:16], "verdict": x["verdict"], "max_share": round(x["max_share"], 4),
                                   "classes": {k: round(v, 4) for k, v in x["share"].items() if v}})
    out = {"run_at": datetime.now(UTC).isoformat(), "rows_since_1115": len(rows), "rows_reading_lake_or_alt": len(per_row),
           "rows_holdout_or_pooled": sum(1 for x in per_row if x["segment"] in ("clean_holdout", "pooled") or "clean_holdout" in x["segment"]),
           "rows_measured": len(meas), "rows_descriptive": len(per_row) - len(meas),
           "class_summary": summ, "ids_above_1pct": above, "n_ids_above_1pct": len(above), "rows_above_1pct": sum(1 for x in meas if x["max_share"] > 0.01),
           "ids_above_1pct_alt_series": above_alt, "ids_above_1pct_alt_series_code_confirmed": code_alt, "descriptive_ids_above_1pct": above_desc,
           "share_hist_measured": {t: sum(1 for x in meas if x["max_share"] > t) for t in (0.0, 0.01, 0.02, 0.05, 0.10)},
           "above_detail": dict(by_id),
           "verdict_counts_above": {v: sum(1 for x in meas if x["max_share"] > 0.01 and x["verdict"] == v) for v in ("supports", "contradicts", "inconclusive")},
           "per_row_compact": [{k: x[k] for k in ("id", "segment", "ts", "verdict", "max_share", "descriptive", "code_confirmed")} | {"classes": x["classes"]} for x in per_row]}
    C.save("d_knownts.json", out)
    C.log("knownts", out["rows_reading_lake_or_alt"], out["n_ids_above_1pct"], out["rows_above_1pct"])
    return out


if __name__ == "__main__":
    run()
