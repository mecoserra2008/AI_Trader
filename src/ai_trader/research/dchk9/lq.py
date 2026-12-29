"""D-LQ3-1, D-LQ-COV, D-CH-FLIQ: the liquidation map and liquidation windows the desk prints.

Collector-alive minutes = minutes with at least one BTCUSDT linear flow candle (flow_1m where the day is rolled up, else
flow_3s; event_ts only, one day at a time). Gap = a run of >= 60 consecutive non-alive minutes (registered)."""

from __future__ import annotations

import glob
import re
from collections import Counter
from datetime import UTC, datetime, timedelta

import numpy as np

from ai_trader.research.dchk9 import common as C

T0 = datetime(2026, 11, 8, tzinfo=UTC)
GAP_MIN = 60
LIQ_ROWS: dict[str, int] = {}
FLOOR_USD = 5000.0


# ----------------------------------------------------------------------------------------------------------- inputs
def alive_minutes(now: datetime) -> np.ndarray:
    """Sorted epoch minutes (int) with a BTCUSDT linear flow candle, T0 .. now."""
    con = C.duck()
    d1 = {p.name[5:]: p for p in (C.LAKE / "flow_1m" / "venue=bybit" / "category=linear").glob("date=*")}
    d3 = {p.name[5:]: p for p in (C.LAKE / "flow_3s" / "venue=bybit" / "category=linear").glob("date=*")}
    out = []
    for day in sorted(set(d1) | set(d3)):
        if day < T0.date().isoformat():
            continue
        src = d1.get(day) or d3[day]
        files = sorted(src.glob("*.parquet"))
        if not files:
            continue
        fl = ", ".join(f"'{C.q(f)}'" for f in files)
        r = con.sql(f"SELECT DISTINCT (epoch(event_ts) // 60)::BIGINT m FROM read_parquet([{fl}]) WHERE symbol = 'BTCUSDT'").fetchnumpy()["m"]
        out.append(np.asarray(r, dtype=np.int64))
    con.close()
    m = np.unique(np.concatenate(out)) if out else np.zeros(0, dtype=np.int64)
    return m[(m >= int(T0.timestamp()) // 60) & (m <= int(now.timestamp()) // 60)]


def liquidations():
    import polars as pl

    con = C.duck()
    files = sorted(glob.glob(C.q(C.LAKE / "liquidations" / "venue=bybit" / "**" / "*.parquet"), recursive=True))
    fl = ", ".join(f"'{f.replace(chr(92), '/')}'" for f in files)
    df = pl.from_arrow(con.sql(f"""SELECT symbol, epoch_ms(event_ts)::BIGINT ts, side, price, size, epoch_ms(known_ts)::BIGINT k
                                   FROM read_parquet([{fl}], union_by_name=true)""").to_arrow_table())
    con.close()
    n_raw = df.height
    # one row per print (as gates.LiqCache): the same print can be stored again with a later known_ts (reconnect replays)
    df = df.sort("k").unique(["symbol", "ts", "side", "price", "size"], keep="first")
    df = df.with_columns((pl.col("price") * pl.col("size")).alias("usd")).sort("ts")
    LIQ_ROWS.update(raw=n_raw, unique=df.height)
    return df


def gaps_from_alive(alive: np.ndarray, t0_min: int, t1_min: int, min_len: int = GAP_MIN) -> list[tuple[int, int]]:
    """[start, end) minute runs of >= min_len non-alive minutes inside [t0_min, t1_min)."""
    a = np.unique(alive[(alive >= t0_min) & (alive < t1_min)])
    edges = np.concatenate([[t0_min - 1], a, [t1_min]])
    d = np.diff(edges) - 1
    out = []
    for i in np.nonzero(d >= min_len)[0]:
        out.append((int(edges[i] + 1), int(edges[i + 1])))
    return out


def covered_share(alive: np.ndarray, lo_min: int, hi_min: int) -> float:
    """Share of minutes in [lo_min, hi_min) that are alive."""
    n = hi_min - lo_min
    if n <= 0:
        return float("nan")
    i, j = np.searchsorted(alive, lo_min), np.searchsorted(alive, hi_min)
    return float(j - i) / n


def overlaps(gaps: list[tuple[int, int]], lo: int, hi: int) -> bool:
    return any(s < hi and e > lo for s, e in gaps)


def card_files() -> list:
    return sorted(p for p in C.CH_DIR.glob("2026*.json"))


def snapshots() -> list:
    return sorted(C.DESK_ARCH.glob("*/*/tape.json"))


# ----------------------------------------------------------------------------------------------------------- D-LQ3-1
def d_lq3_1() -> dict:
    pre = [C.cited("src/ai_trader/desk/challenge.py", 738, 757, ["def lq_map", "site*", "if t <= as_of"]),
           C.cited("src/ai_trader/desk/challenge.py", 359, 393, ["def lq_card", "map_as_of", "swept_since_map"]),
           C.cited("src/ai_trader/desk/challenge.py", 1372, 1372, ["LQ3 map ("])]
    ages, vals, n_cards, files_with = [], Counter(), 0, 0
    for p in card_files():
        d = C.read_json(p) or {}
        if "cards" not in d:
            continue
        t_card = C.parse_ts(d["as_of"])
        got = False
        for c in d["cards"]:
            lm = ((c.get("positioning") or {}).get("lq3_map")) or {}
            if lm.get("map_as_of"):
                n_cards += 1
                got = True
                vals[lm["map_as_of"]] += 1
                ages.append((t_card - C.parse_ts(lm["map_as_of"])).total_seconds() / 86400)
        files_with += got
    # printed lines in the md cards
    md_lines, md_flag = 0, 0
    for p in sorted(C.CH_DIR.glob("2026*.md")):
        for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
            if "LQ3 map (" in line:
                md_lines += 1
                if re.search(r"\b(stale|old|age|days? ago|\d+\s*d\b)", line, re.I):
                    md_flag += 1
    sites = {}
    for ix in sorted((C.ROOT / "data" / "research" / "lq2").glob("site*/index.json")):
        j = C.read_json(ix) or {}
        if "as_of" in j:
            sites[ix.parent.name] = datetime.fromtimestamp(int(j["as_of"]) / 1000, UTC).isoformat()
    ds = C.origin_text("scripts/ops/desk_start.sh")
    refresh = [ln[:80] for ln in ds.splitlines() if ln.startswith("start ") and ("lq3" in ln or "lq2" in ln)]
    src = C.origin_text("src/ai_trader/desk/challenge.py").split("\n")
    sp = "\n".join(src[141:188])
    lq3_in_points = "lq3" in sp.lower()
    a = np.asarray(ages)
    stale1 = int((a > 1).sum())
    out = {"premise": C.premise(*pre), "cites": pre, "card_files_with_lq3": files_with, "cards_with_lq3": n_cards,
           "distinct_map_as_of": dict(vals), "age_days": {"min": float(a.min()), "median": float(np.median(a)), "max": float(a.max())} if len(a) else None,
           "cards_age_gt_1d": stale1, "cards_age_gt_7d": int((a > 7).sum()), "md_lq3_lines": md_lines, "md_lines_with_age_flag": md_flag,
           "site_maps": sites, "desk_start_refresh_loops": refresh, "lq3_in_score_points": lq3_in_points}
    out["rate"] = stale1 / n_cards if n_cards else None
    bug = stale1 > 0 and md_flag == 0
    out["result"], out["bug"] = ("mismatch" if bug else "match"), bug
    return out


# ----------------------------------------------------------------------------------------------------------- D-LQ-COV
def coverage_inputs(now: datetime) -> dict:
    alive = alive_minutes(now)
    liq = liquidations()
    t0m, t1m = int(T0.timestamp()) // 60, int(now.timestamp()) // 60
    gaps = gaps_from_alive(alive, t0m, t1m)
    return {"alive": alive, "liq": liq, "gaps": gaps, "t0m": t0m, "t1m": t1m}


def d_lq_cov(ci: dict, now: datetime) -> dict:
    pre = [C.cited("src/ai_trader/desk/tape.py", 83, 110, ["def liq_summary", "vals = np.zeros(1440)", "np.quantile(vals, 0.99)"]),
           C.cited("src/ai_trader/desk/challenge.py", 301, 317, ["def liq_features", "own_24h"]),
           C.cited("src/ai_trader/features/flow_anomaly.py", 258, 261, ["unknown, not zero"]),
           C.cited("src/ai_trader/live/gates.py", 448, 451, ["alive_min", "unknown, not zero"]),
           C.cited("src/ai_trader/live/gates.py", 518, 521, ["alive = m1.filter", "liquidation_flags(liq, alive"])]
    alive, liq, gaps, t0m, t1m = ci["alive"], ci["liq"], ci["gaps"], ci["t0m"], ci["t1m"]
    gap_min = sum(e - s for s, e in gaps)
    # pilot definition: UTC hours with no print on any symbol
    h0, h1 = t0m // 60, t1m // 60
    ph = np.unique(liq["ts"].to_numpy() // 3_600_000)
    hours = np.arange(h0, h1)
    noprint = np.setdiff1d(hours, ph)
    alive_h = np.unique(alive // 60)
    gap_hours = set()
    for s, e in gaps:
        gap_hours.update(range(s // 60, (e - 1) // 60 + 1))
    noprint_alive = np.intersect1d(noprint, alive_h)
    # windows: tape snapshots (24 h)
    tape = {"n": 0, "overlap_gap": 0, "cov": [], "fired": 0, "fired_lowcov": 0}
    for p in snapshots():
        d = C.read_json(p) or {}
        if "as_of" not in d:
            continue
        am = int(C.parse_ts(d["as_of"]).timestamp()) // 60
        lo = am - 1440
        if lo < t0m:
            continue
        tape["n"] += 1
        cv = covered_share(alive, lo, am)
        tape["cov"].append(cv)
        tape["overlap_gap"] += overlaps(gaps, lo, am)
        fired = any(((t.get("liq") or {}).get("cluster_60m") or {}).get("fired") for t in (d.get("tokens") or []))
        tape["fired"] += bool(fired)
        tape["fired_lowcov"] += bool(fired and cv < 0.9)
    cards = {"files": 0, "cards": 0, "ov24": 0, "ov72": 0, "cov24": [], "cov72": []}
    for p in card_files():
        d = C.read_json(p) or {}
        if "cards" not in d:
            continue
        am = int(C.parse_ts(d["as_of"]).timestamp()) // 60
        cards["files"] += 1
        n = len(d["cards"])
        cards["cards"] += n
        c24, c72 = covered_share(alive, am - 1440, am), covered_share(alive, am - 4320, am)
        cards["cov24"] += [c24] * n
        cards["cov72"] += [c72] * n
        cards["ov24"] += n * overlaps(gaps, am - 1440, am)
        cards["ov72"] += n * overlaps(gaps, am - 4320, am)

    def dist(v):
        v = np.asarray([x for x in v if x == x])
        return {"min": float(v.min()), "p10": float(np.quantile(v, 0.1)), "median": float(np.median(v)), "share_lt_0.9": float((v < 0.9).mean())} if len(v) else None

    out = {"premise": C.premise(*pre), "cites": pre,
           "span": [T0.isoformat(), now.isoformat()], "minutes": t1m - t0m, "alive_minutes": int(len(alive)),
           "gaps_ge_60min": len(gaps), "gap_minutes": gap_min, "gap_share": gap_min / (t1m - t0m),
           "longest_gaps_h": sorted([round((e - s) / 60, 1) for s, e in gaps], reverse=True)[:10],
           "hours": int(len(hours)), "hours_without_print": int(len(noprint)), "hours_in_gaps": len(gap_hours),
           "hours_without_print_but_alive": int(len(noprint_alive)),
           "tape": {"snapshots": tape["n"], "window_overlaps_gap": tape["overlap_gap"], "covered_share": dist(tape["cov"]),
                    "cluster_fired_snapshots": tape["fired"], "cluster_fired_with_cov_lt_0.9": tape["fired_lowcov"]},
           "cards": {"files": cards["files"], "cards": cards["cards"], "w24_overlaps_gap": cards["ov24"], "w72_overlaps_gap": cards["ov72"],
                     "cov24": dist(cards["cov24"]), "cov72": dist(cards["cov72"])},
           "gate": "code only: gates.py passes collector-alive minutes to liquidation_flags (unknown, not zero); no archive of gate states"}
    rt = tape["overlap_gap"] / tape["n"] if tape["n"] else None
    rc = cards["ov24"] / cards["cards"] if cards["cards"] else None
    out["rate"], out["rate_cards_24h"] = rt, rc
    bug = (tape["overlap_gap"] + cards["ov24"]) > 0
    out["result"], out["bug"] = ("mismatch" if bug else "match"), bug
    return out


# ----------------------------------------------------------------------------------------------------------- D-CH-FLIQ
def own_other(liq, sym: str, side: str, as_of: datetime) -> tuple[float, float, int]:
    """challenge.liq_features' 24 h own / other USD, recomputed from the lake (known_ts <= as_of, event_ts in (as_of-24h, as_of])."""
    import polars as pl

    a = int(as_of.timestamp() * 1000)
    x = liq.filter((pl.col("symbol") == sym) & (pl.col("k") <= a) & (pl.col("ts") > a - 86_400_000) & (pl.col("ts") <= a))
    lu = float(x.filter(pl.col("side") == "long")["usd"].sum())
    su = float(x.filter(pl.col("side") == "short")["usd"].sum())
    x72 = liq.filter((pl.col("symbol") == sym) & (pl.col("k") <= a) & (pl.col("ts") > a - 3 * 86_400_000) & (pl.col("ts") <= a)).height
    own, oth = (lu, su) if side in ("long", 1, "1") else (su, lu)
    return own, oth, x72


def d_ch_fliq(ci: dict) -> dict:
    from ai_trader.desk.challenge import LIQ_RATIO, verdict_of

    pre = [C.cited("src/ai_trader/desk/challenge.py", 174, 176, ["sq = own > LIQ_RATIO * oth and own > 0"]),
           C.cited("src/ai_trader/desk/challenge.py", 78, 78, ["LIQ_RATIO = 2.0"]),
           C.cited("src/ai_trader/desk/challenge.py", 301, 305, ["no recorded liquidations in 72h", "\"own_24h\": 0.0"])]
    liq, alive = ci["liq"], ci["alive"]
    syms_ever = set(liq["symbol"].unique().to_list())
    # printed card values for the equality check
    printed = {}
    for p in card_files():
        d = C.read_json(p) or {}
        for c in d.get("cards") or []:
            lq = ((c.get("positioning") or {}).get("liquidations")) or {}
            printed[(d["as_of"][:19], c["symbol"], c["side"])] = (lq.get("own_24h"), lq.get("other_24h"), lq.get("status"),
                                                                  ((c.get("points") or {}).get("F_liq") or {}).get("pts"))
    rows = C.jsonl(C.CH_DIR / "forward.jsonl")
    n = len(rows)
    eq_n = eq_ok = 0
    fl1 = fl1_lt5k = fl1_lt1k = fl1_lowcov = 0
    no72 = never = lowcov_rows = uncov_rows = 0
    s_ok = 0
    ch_floor, ch_unscored, ch_both = Counter(), Counter(), Counter()
    replayed = sum(1 for r in rows if r.get("replayed"))
    examples = []
    for r in rows:
        t = C.parse_ts(r["as_of"])
        side = r["side"]
        own_r, oth_r, n72 = own_other(liq, r["symbol"], side, t)
        am = int(t.timestamp()) // 60
        cov = covered_share(alive, am - 1440, am)
        key = (r["as_of"][:19], r["symbol"], side)
        own, oth = own_r, oth_r
        if key in printed and printed[key][0] is not None:
            eq_n += 1
            eq_ok += abs(printed[key][0] - round(own_r)) <= 1 and abs(printed[key][1] - round(oth_r)) <= 1
            own, oth = float(printed[key][0]), float(printed[key][1])     # the values the card scored
        pts = {k: {"pts": int(v)} for k, v in (r.get("points") or {}).items()}
        s0, v0 = verdict_of(pts)
        s_ok += s0 == r.get("S") and v0 == r.get("verdict")
        f = int((r.get("points") or {}).get("F_liq", 0))
        uncovered = cov < 0.5 or r["symbol"] not in syms_ever
        if f == 1:
            fl1 += 1
            fl1_lt5k += own < FLOOR_USD
            fl1_lt1k += own < 1000
            fl1_lowcov += cov < 0.9
            if own < FLOOR_USD and len(examples) < 8:
                examples.append({"as_of": r["as_of"][:16], "symbol": r["symbol"], "side": side, "own_24h": round(own), "other_24h": round(oth)})
        no72 += n72 == 0
        never += r["symbol"] not in syms_ever
        lowcov_rows += cov < 0.9
        uncov_rows += uncovered
        # (a) floor
        pa = dict(pts)
        if f == 1 and own < FLOOR_USD:
            pa["F_liq"] = {"pts": 0}
        va = verdict_of(pa)[1]
        # (b) unscored when not covered
        pb = dict(pts)
        if uncovered:
            pb.pop("F_liq", None)
        vb = verdict_of(pb)[1]
        pc = dict(pa)
        if uncovered:
            pc.pop("F_liq", None)
        vc = verdict_of(pc)[1]
        if va != v0:
            ch_floor[f"{v0} -> {va}"] += 1
        if vb != v0:
            ch_unscored[f"{v0} -> {vb}"] += 1
        if vc != v0:
            ch_both[f"{v0} -> {vc}"] += 1
    out = {"premise": C.premise(*pre), "cites": pre, "liq_ratio": LIQ_RATIO, "rows": n, "replayed_rows": replayed,
           "recompute_vs_printed": {"joined": eq_n, "equal_within_1usd": eq_ok, "note": "F_liq counts use the printed (scored) values"},
           "lake_liquidation_rows": dict(LIQ_ROWS),
           "verdict_of_reproduces_row": s_ok,
           "F_liq_1": fl1, "F_liq_1_own_lt_5k": fl1_lt5k, "F_liq_1_own_lt_1k": fl1_lt1k, "F_liq_1_cov24_lt_0.9": fl1_lowcov,
           "examples_lt_5k": examples,
           "rows_uncovered (cov24 < 0.5 or symbol never in table)": uncov_rows, "rows_no_print_72h": no72, "rows_symbol_never_in_liq_table": never, "rows_cov24_lt_0.9": lowcov_rows,
           "verdict_changes_floor_5k": dict(ch_floor), "verdict_changes_unscored_uncovered": dict(ch_unscored),
           "verdict_changes_both": dict(ch_both)}
    out["rate"] = fl1_lt5k / fl1 if fl1 else None
    out["rate_uncovered_rows"] = uncov_rows / n if n else None
    bug = fl1_lt5k > 0 or uncov_rows > 0
    out["result"], out["bug"] = ("mismatch" if bug else "match"), bug
    return out
