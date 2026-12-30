"""AUD-XSV4-Q90 panels (frozen at the premise commit). Read-only: data/journal/live_xs_v4 (the shadow lines),
data/research/xs_v4/raw/kline_<sym>.parquet (the shadow loop's own closed 1h kline cache, the source live_xs_v4.score_closed
scores against), lake 1h LAST bars (29 of the 99 tokens; the agreement check and an arm), data/models/xs_v4/frozen
(hashes), research/live/xs_v4_LATEST.md at origin (the printed card, its git history).

Definitions (live/xs_v4.py, read not edited):
- a line = one journal row (id xs4-<S>); S = its forecast hour (the hour opening at the newest 1h close); per present
  token: vol1h_pct / har1h_pct / vol4h_pct / har4h_pct = the 7 |r| quantiles at TAUS (0.05, 0.10, 0.25, 0.50, 0.75, 0.90,
  0.95) in % (element 5 = q90, element 3 = q50); rel24_bp / rel4_bp = q10 / q50 / q90 of the relative log return in bp.
- first line per S = the earliest as_of (7 duplicate ids exist).
- pinned line = every model.code_sha256_ok flag true (D-XSV4-PIN: 102 lines ran on an uncommitted ml/hourly.py; they are
  their own arm and never in the primary).
- realised |r_h| = 100 |ln(C(S + h) / C(S))|, C(t) = close of the 1h bar closing at t (kline ts + 1 h = t), windows ending
  at or before XS_END; a missing close leaves the token-window unscored (never an exceedance, never coverage); hours with no
  line are not scored at all.
- relative 24h return (00 UTC origins) = 1e4 (R_s - mean R over the line's present tokens with both closes), as
  live_xs_v4.score_closed.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import subprocess

import numpy as np
import polars as pl

from . import common as C

Q50, Q90 = 3, 5


# ======================================================================================================== journal
def all_lines() -> list[dict]:
    rows = []
    for f in sorted(C.XS4_JOURNAL.glob("20*.jsonl")):
        for r in C.jsonl(f):
            if str(r.get("id", "")).startswith("xs4-"):
                r["_file"] = f.name
                rows.append(r)
    return rows


def pinned(r: dict) -> bool:
    ok = (r.get("model") or {}).get("code_sha256_ok") or {}
    return bool(ok) and all(bool(v) for v in ok.values())


def first_lines(rows: list[dict] | None = None) -> list[dict]:
    rows = all_lines() if rows is None else rows
    by: dict[str, dict] = {}
    for r in sorted(rows, key=lambda r: (C.ms_of(r["S"]), C.ms_of(r["as_of"]))):
        by.setdefault(r["S"], r)
    return [by[k] for k in sorted(by, key=C.ms_of)]


def token_lines(lines: list[dict]) -> pl.DataFrame:
    """One row per (line, present token, SPYUSDT excluded)."""
    out = []
    for r in lines:
        S = C.ms_of(r["S"])
        lag = C.ms_of(r["as_of"]) - S
        pin = pinned(r)
        for s, t in (r.get("tokens") or {}).items():
            if s in C.EXCLUDED:
                continue
            row = {"id": r["id"], "sym": s, "S": S, "lag_ms": lag, "pinned": pin, "s2": t.get("s2")}
            for k in ("vol1h", "har1h", "vol4h", "har4h"):
                q = t.get(f"{k}_pct") or [None] * 7
                row[f"{k}_q50"], row[f"{k}_q90"] = q[Q50], q[Q90]
            for h in ("24", "4"):
                rb = t.get(f"rel{h}_bp") or {}
                row[f"rel{h}_q10"], row[f"rel{h}_q90"] = rb.get("q10"), rb.get("q90")
            out.append(row)
    schema = {"id": pl.Utf8, "sym": pl.Utf8, "S": pl.Int64, "lag_ms": pl.Int64, "pinned": pl.Boolean, "s2": pl.Float64}
    return pl.DataFrame(out, schema_overrides=schema, infer_schema_length=None)


def tokens_of(lines: list[dict]) -> list[str]:
    s = set()
    for r in lines:
        s |= set((r.get("tokens") or {}).keys())
    return sorted(s - C.EXCLUDED)


# ========================================================================================================= closes
def cache_closes(symbols: list[str], lo_ms: int, hi_ms: int) -> dict[str, dict[int, float]]:
    """{sym: {close_ms: close}} from the shadow loop's kline cache, close times in [lo, hi]."""
    out: dict[str, dict[int, float]] = {}
    for s in symbols:
        p = C.XS4_RAW / f"kline_{s}.parquet"
        if not p.is_file():
            continue
        k = pl.read_parquet(p, columns=["ts", "close"]).with_columns((pl.col("ts") + C.H1).alias("ct"))
        k = k.filter((pl.col("ct") >= lo_ms) & (pl.col("ct") <= hi_ms)).unique("ct", keep="last")
        out[s] = dict(zip(k["ct"].to_list(), [float(x) for x in k["close"].to_list()], strict=True))
    return out


def lake_closes(symbols: list[str], lo_ms: int, hi_ms: int, as_of_ms: int) -> dict[str, dict[int, float]]:
    """1h LAST closes keyed by close time (event_ts + 1 h) in [lo, hi], known by as_of."""
    lk = C.lake()
    b = lk.read_asof("bars", C.dt(as_of_ms), symbols=symbols, start=C.dt(lo_ms - C.H1),
                     filters={"venue": "bybit", "price_type": "last", "freq": "1h"}, columns=["symbol", "event_ts", "close", "known_ts"])
    b = b.with_columns((pl.col("event_ts").dt.epoch("ms") + C.H1).alias("ct")).filter((pl.col("ct") >= lo_ms) & (pl.col("ct") <= hi_ms))
    out: dict[str, dict[int, float]] = {}
    for s, ct, c in b.select("symbol", "ct", "close").iter_rows():
        out.setdefault(s, {})[int(ct)] = float(c)
    return out


def realised(T: pl.DataFrame, closes: dict[str, dict[int, float]], start_col: str = "S", end_ms: int | None = None,
             suffix: str = "") -> pl.DataFrame:
    """r1 / r4 = 100 |ln(C(start + h) / C(start))| (NaN if a close is missing or the window ends after end_ms)."""
    end_ms = C.XS_END if end_ms is None else end_ms
    syms, st = T["sym"].to_list(), T[start_col].to_numpy().astype(np.int64)
    res = {}
    for h in (1, 4):
        a = np.full(T.height, np.nan)
        for k in range(T.height):
            e = int(st[k]) + h * C.H1
            if e > end_ms:
                continue
            cl = closes.get(syms[k], {})
            c0, c1 = cl.get(int(st[k])), cl.get(e)
            if c0 and c1 and c0 > 0 and c1 > 0:
                a[k] = 100 * abs(math.log(c1 / c0))
        res[f"r{h}{suffix}"] = a
    return T.with_columns(*[pl.Series(k, v) for k, v in res.items()])


def rel24(T: pl.DataFrame, closes: dict[str, dict[int, float]], end_ms: int | None = None) -> np.ndarray:
    """Relative 24h log return (bp) of each (line, token) at 00 UTC origins (NaN elsewhere)."""
    end_ms = C.XS_END if end_ms is None else end_ms
    out = np.full(T.height, np.nan)
    for (_id,), g in T.with_row_index("k").group_by("id"):
        S = int(g["S"][0])
        if (S // C.H1) % 24 or S + 24 * C.H1 > end_ms:
            continue
        R = []
        for s in g["sym"].to_list():
            cl = closes.get(s, {})
            c0, c1 = cl.get(S), cl.get(S + 24 * C.H1)
            R.append(math.log(c1 / c0) if c0 and c1 and c0 > 0 and c1 > 0 else np.nan)
        R = np.array(R)
        ok = np.isfinite(R)
        if ok.sum() >= 2:
            out[g["k"].to_numpy()] = 1e4 * (R - R[ok].mean())
    return out


def outcomes(T: pl.DataFrame) -> pl.DataFrame:
    """0/1 outcome columns (null when unscored): y1 (v4 1h q90 exceedance, the primary), h1 (log-HAR-t 1h q90), y1_q50,
    y4 / h4 (4h q90), rel24_miss (outside the 24h rel q10-q90), plus day, origin4 and origin24 flags."""
    def ex(r: str, q: str) -> pl.Expr:
        return pl.when(pl.col(r).is_nan() | pl.col(q).is_null()).then(None).otherwise((pl.col(r) > pl.col(q)).cast(pl.Float64))
    return T.with_columns(
        ex("r1", "vol1h_q90").alias("y1"), ex("r1", "har1h_q90").alias("h1"), ex("r1", "vol1h_q50").alias("y1_q50"),
        ex("r4", "vol4h_q90").alias("y4"), ex("r4", "har4h_q90").alias("h4"),
        pl.when(pl.col("rel24").is_nan() | pl.col("rel24_q10").is_null()).then(None)
          .otherwise(((pl.col("rel24") < pl.col("rel24_q10")) | (pl.col("rel24") > pl.col("rel24_q90"))).cast(pl.Float64)).alias("rel24_miss"),
        (pl.col("S") // C.DAY).alias("day"), (((pl.col("S") // C.H1) % 4) == 0).alias("origin4"), (((pl.col("S") // C.H1) % 24) == 0).alias("origin24"))


def panel(lines: list[dict], closes: dict[str, dict[int, float]], end_ms: int | None = None) -> pl.DataFrame:
    T = token_lines(lines)
    T = realised(T, closes, end_ms=end_ms)
    T = T.with_columns(pl.Series("rel24", rel24(T, closes, end_ms)))
    return outcomes(T)


def part_of(S: np.ndarray) -> np.ndarray:
    S = np.asarray(S, np.int64)
    return np.where((S >= C.XS_A[0]) & (S < C.XS_A[1]), "A", np.where((S >= C.XS_B[0]) & (S < C.XS_B[1]), "B", "-"))


# ========================================================================================== stale (as-printed) arm
def stale_rows(lines: list[dict], closes: dict[str, dict[int, float]], lo_ms: int, hi_ms: int, read_min: int = 5) -> pl.DataFrame:
    """For every hour H in [lo, hi): the card at H + read_min minutes shows the latest line with as_of <= that time (L);
    age = H - S_L (min). One row per L's present token: the line's 1h q90 against |r| over [H, H + 1 h]. Hours whose
    latest line is unpinned are dropped (its own arm covers them)."""
    ls = sorted(lines, key=lambda r: C.ms_of(r["as_of"]))
    av = np.array([C.ms_of(r["as_of"]) for r in ls], np.int64)
    out = []
    for H in range(lo_ms, hi_ms, C.H1):
        i = int(np.searchsorted(av, H + read_min * C.MIN, "right")) - 1
        if i < 0:
            continue
        L = ls[i]
        if not pinned(L):
            continue
        SL = C.ms_of(L["S"])
        for s, t in (L.get("tokens") or {}).items():
            if s in C.EXCLUDED:
                continue
            q = (t.get("vol1h_pct") or [None] * 7)[Q90]
            out.append({"H": H, "id": L["id"], "sym": s, "age_min": (H - SL) / C.MIN, "q90": q})
    D = pl.DataFrame(out, schema={"H": pl.Int64, "id": pl.Utf8, "sym": pl.Utf8, "age_min": pl.Float64, "q90": pl.Float64})
    D = realised(D, closes, start_col="H")
    return D.with_columns(pl.when(pl.col("r1").is_nan() | pl.col("q90").is_null()).then(None)
                          .otherwise((pl.col("r1") > pl.col("q90")).cast(pl.Float64)).alias("y1"),
                          (pl.col("H") // C.DAY).alias("day"), (pl.col("age_min") > C.STALE_MIN).alias("stale"))


# ================================================================================================ D-XSV4-PIN copy
def sha_file(p) -> str:
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def pin_check(rows: list[dict]) -> dict:
    """Weights / training-time / code pins per line, hour alignment, gaps and duplicates (overlaps IDEATION-12's D-XSV4-PIN,
    computed here independently for the premise)."""
    spec = json.loads((C.XS4_FROZEN / "spec.json").read_text(encoding="utf-8"))
    files_now = {k: sha_file(C.XS4_FROZEN / k) for k in spec["files_sha256"]}
    pref = {k: v[:16] for k, v in spec["files_sha256"].items()}
    out = {"lines": len(rows), "files_now_equal_spec": files_now == spec["files_sha256"]}
    out["weights_prefix_ok"] = sum((r.get("model") or {}).get("weights_sha256") == pref for r in rows)
    out["trained_at_ok"] = sum((r.get("model") or {}).get("spec_trained_at") == spec["trained_at"] for r in rows)
    out["git_commit_ok"] = sum((r.get("model") or {}).get("git_commit") == spec.get("git_commit") for r in rows)
    bad: dict[str, int] = {}
    unp = []
    for r in rows:
        for f, v in ((r.get("model") or {}).get("code_sha256_ok") or {}).items():
            if not v:
                bad[f] = bad.get(f, 0) + 1
        if not pinned(r):
            unp.append(C.ms_of(r["S"]))
    out["code_flag_false_by_file"] = bad
    out["unpinned_lines"] = len(unp)
    out["unpinned_S_ranges"] = _ranges(sorted(set(unp)))
    S = [C.ms_of(r["S"]) for r in rows]
    out["S_on_hour"] = sum(s % C.H1 == 0 for s in S)
    out["id_matches_S"] = sum(r["id"] == "xs4-" + C.dt(C.ms_of(r["S"])).strftime("%Y%m%dT%H") for r in rows)
    out["newest_close_eq_S"] = sum(C.ms_of(r["newest_close"]) == C.ms_of(r["S"]) for r in rows)
    lag = np.array([(C.ms_of(r["as_of"]) - C.ms_of(r["S"])) / C.MIN for r in rows])
    out["as_of_minus_S_min"] = {"min": float(lag.min()), "median": float(np.median(lag)), "p90": float(np.quantile(lag, 0.9)),
                                "max": float(lag.max()), "n_gt_60": int((lag > 60).sum()), "n_lt_0": int((lag < 0).sum())}
    ids: dict[str, list[dict]] = {}
    for r in rows:
        ids.setdefault(r["id"], []).append(r)
    dups = {k: v for k, v in ids.items() if len(v) > 1}
    out["duplicate_ids"] = len(dups)
    out["duplicates_identical_tokens"] = sum(all(json.dumps(x["tokens"], sort_keys=True) == json.dumps(v[0]["tokens"], sort_keys=True) for x in v)
                                             for v in dups.values())
    out["duplicate_detail"] = {k: [{"file": x["_file"], "as_of": x["as_of"], "pinned": pinned(x)} for x in v] for k, v in sorted(dups.items())}
    u = sorted(set(S))
    lo, hi = u[0], u[-1]
    hours = (hi - lo) // C.H1 + 1
    have = set(u)
    gaps, run, longest = 0, 0, 0
    for h in range(lo, hi + C.H1, C.H1):
        if h in have:
            run = 0
        else:
            gaps += 1
            run += 1
            longest = max(longest, run)
    out["hours_span"] = int(hours)
    out["hours_with_line"] = len(u)
    out["hour_coverage"] = len(u) / hours
    out["missing_hours"] = gaps
    out["longest_gap_h"] = longest
    for p, (a, b) in (("A", C.XS_A), ("B", C.XS_B)):
        n = (b - a) // C.H1
        k = sum(a <= s < b for s in u)
        ku = sum(a <= s < b for s in set(unp))
        out[f"part_{p}"] = {"hours": int(n), "with_line": int(k), "coverage": k / n, "unpinned_hours": int(ku)}
    out["n_present"] = {"min": min(r.get("n_present", 0) for r in rows), "max": max(r.get("n_present", 0) for r in rows)}
    return out


def _ranges(ts: list[int]) -> list[list[str]]:
    out, a, p = [], None, None
    for t in ts:
        if a is None:
            a = p = t
        elif t == p + C.H1:
            p = t
        else:
            out.append([C.iso(a), C.iso(p)])
            a = p = t
    if a is not None:
        out.append([C.iso(a), C.iso(p)])
    return out


# ======================================================================================== printed card (origin git)
ROW = re.compile(r"^\| (\S+) \| (\S+) \| ([+-]\d+) / ([+-]\d+) / ([+-]\d+) \| (\d+) \| (\d+) \| (\d+) \| ([\d.]+) / ([\d.]+) \| ([\d.]+) / ([\d.]+) \|$")
HDR = re.compile(r"forecast hour S = (\d{4}-\d{2}-\d{2}T\d{2}:\d{2}) UTC")


def card_versions(ref: str = "origin/main") -> list[tuple[str, str]]:
    r = subprocess.run(["git", "-C", str(C.ROOT), "log", "--format=%H", ref, "--", C.XS4_LATEST], capture_output=True, check=True, text=True)
    out = []
    for h in r.stdout.split():
        t = subprocess.run(["git", "-C", str(C.ROOT), "show", f"{h}:{C.XS4_LATEST}"], capture_output=True, check=True)
        out.append((h[:7], t.stdout.decode("utf-8", errors="replace")))
    return out


def parse_card(text: str) -> tuple[str | None, list[dict]]:
    m = HDR.search(text)
    S = m.group(1) if m else None
    rows = []
    for ln in text.replace("\r\n", "\n").split("\n"):
        g = ROW.match(ln.strip())
        if g:
            rows.append({"sym": g.group(1), "rel24": [g.group(3), g.group(4), g.group(5)], "ranks": [g.group(6), g.group(7), g.group(8)],
                         "v4": [g.group(9), g.group(10)], "har": [g.group(11), g.group(12)]})
    return S, rows


def card_vs_journal(text: str, by_id: dict[str, list[dict]]) -> dict:
    """Every printed row against the journal line with the card's S, formatted as live_xs_v4.write_latest does."""
    S, rows = parse_card(text)
    if S is None:
        return {"S": None, "rows": 0, "equal": 0}
    lid = "xs4-" + S.replace("-", "").replace(":", "")[:11]
    cands = by_id.get(lid, [])
    best = {"S": S, "id": lid, "rows": len(rows), "equal": 0, "lines_with_id": len(cands)}
    for L in cands:
        eq = 0
        for r in rows:
            t = (L.get("tokens") or {}).get(r["sym"])
            if t is None:
                continue
            rr = t["rel24_bp"]
            want = {"rel24": [f"{rr['q10']:+.0f}", f"{rr['q50']:+.0f}", f"{rr['q90']:+.0f}"], "ranks": [str(t["rank24"]), str(t["rank4"]), str(t["rank_lowvol"])],
                    "v4": [f"{t['vol1h_pct'][Q50]:.2f}", f"{t['vol1h_pct'][Q90]:.2f}"], "har": [f"{t['har1h_pct'][Q50]:.2f}", f"{t['har1h_pct'][Q90]:.2f}"]}
            eq += all(r[k] == want[k] for k in want)
        if eq >= best["equal"]:
            best.update(equal=eq, as_of=L["as_of"], pinned=pinned(L))
    return best
