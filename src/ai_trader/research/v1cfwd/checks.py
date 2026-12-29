"""D-V1C-2 .. D-V1C-10: exact checks of the book v1c paper loop (block V1CFWD). Read-only; nothing frozen is written.

Pure functions take frames / lists so tests/test_v1cfwd.py can run them offline; the `*_now` wrappers read the real files.
"""

from __future__ import annotations

import json
import math
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from ai_trader.research.bookv1 import spec as SP
from ai_trader.research.v1cfwd import common as CM

PRIME_COINS = ("BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "HYPEUSDT")      # v1c' slots with a producer (ZEC empty)
LOOKAHEAD = 2                                                                # finalisation waits 3 days: marks through d+2


# ====================================================================== D-V1C-2: flat coin or failed producer
def position_days(cache: pd.DataFrame) -> set[pd.Timestamp]:
    """Days with a spec A row in a re-walk cache = days a position is held (MTM rows run from entry to exit day)."""
    return {pd.Timestamp(d) for d in cache["date"]} if len(cache) else set()


def marked_by_rule(pos: set[pd.Timestamp], d: pd.Timestamp, look: int = LOOKAHEAD) -> bool:
    """As implemented: BOOKX writes a coin mark only up to its last position day, and bookv1 finalises day d at the latest
    3 days later with marks through d+2. So the coin is not missing on d iff it holds a position on some day in [d, d+look]."""
    return any((d + pd.Timedelta(days=k)) in pos for k in range(look + 1))


def classify_missing(days: list[pd.Timestamp], pos: set[pd.Timestamp], last_mark: pd.Timestamp | None,
                     fam_ok: dict[str, bool]) -> list[dict]:
    """Per day: has a BOOKX mark >= day?; position on the day?; WS16-SPEC ok in the cycles dated d+1..d+3?; cause."""
    out = []
    last_cycle = max(fam_ok) if fam_ok else None
    for d in days:
        has = last_mark is not None and last_mark >= d
        cyc = [str((d + pd.Timedelta(days=k)).date()) for k in (1, 2, 3)]
        due = last_cycle is not None and cyc[-1] <= last_cycle          # the cycle that must finalise d has run
        ok = all(fam_ok.get(c, False) for c in cyc)
        flat = not marked_by_rule(pos, d)
        if has:
            cause = None
        elif not due:
            cause = "not yet due (its finalising cycle d+3 has not run)"
        else:
            cause = "flat (true zero)" if (ok and flat) else "producer failure"
        out.append({"day": str(d.date()), "has_mark": has, "position": d in pos, "flat_through_d+2": flat,
                    "ws16_ok_cycles": {c: fam_ok.get(c) for c in cyc}, "cause": cause})
    return out


def flat_vs_missing_now(coins=SP.COINS, start: str = "2026-12-23", end: str = "2026-12-28") -> dict:
    from ai_trader.research.bookx import forward as BX

    m = BX.read_marks()
    lm = m.groupby("sid")["day"].max().to_dict() if len(m) else {}
    fam_ok = CM.family_ok_by_date(CM.bookx_cycles())
    days = list(pd.date_range(start, end, freq="D"))
    out = {"family_ok_by_cycle_date": fam_ok, "coins": {}}
    for c in coins:
        cache = CM.spec_cache(c)
        pos = position_days(cache)
        t = lm.get(f"WS16|spec_a|{c}")
        rows = classify_missing(days, pos, pd.Timestamp(t) if t else None, fam_ok)
        miss = [r for r in rows if not r["has_mark"]]
        out["coins"][c] = {"cache_max_day": str(cache["date"].max().date()) if len(cache) else None,
                           "last_exit": (str(cache.loc[cache.n_exit > 0, "date"].max().date()) if (cache.n_exit > 0).any() else None),
                           "last_bookx_mark": t, "first_day_without_mark": miss[0]["day"] if miss else None,
                           "n_days_without_mark": len(miss), "causes": sorted({str(r["cause"]) for r in miss}), "days": rows}
    out["any_producer_failure"] = any("producer failure" in v["causes"] for v in out["coins"].values())
    return out


# ====================================================================== D-V1C-3: ZEC in the lake
def zec_lake_now(sym: str = "ZECUSDT", ref: str = "XRPUSDT") -> dict:
    """ZEC row counts per lake table and the estimated bytes of a ZEC history (rows/day of `ref` x ZEC days x bytes/row)."""
    import duckdb

    con = duckdb.connect()
    con.execute("SET threads=1; SET memory_limit='600MB'")
    lake = CM.ROOT / "data" / "lake"
    panel = CM.ST.R / "trendx" / "daily_panel.parquet"
    first_ms = con.execute(f"select min(ts) from read_parquet('{panel.as_posix()}') where sym = '{sym}'").fetchone()[0]
    zec_first = pd.Timestamp(int(first_ms), unit="ms") if first_ms is not None else None
    end = pd.Timestamp("2026-12-28")
    zec_days = int((end - zec_first).days) if zec_first is not None else None
    tables = {}
    specs = []
    for pt in ("last", "mark", "index"):
        for fr in sorted(p.name.split("=")[1] for p in (lake / "bars" / "venue=bybit" / f"price_type={pt}").glob("freq=*")):
            specs.append((f"bars {pt} {fr}", lake / "bars" / "venue=bybit" / f"price_type={pt}" / f"freq={fr}"))
    specs += [("funding", lake / "funding" / "venue=bybit")]
    specs += [(f"open_interest {p.name.split('=')[1]}", p) for p in sorted((lake / "open_interest" / "venue=bybit").glob("interval=*"))]
    for name, root in specs:
        files = list(root.rglob("*.parquet"))
        if not files:
            continue
        g = (root.as_posix() + "/**/*.parquet")
        nbytes = sum(f.stat().st_size for f in files)
        n, nz, nr, t0, t1 = con.execute(
            f"select count(*), count(*) filter (where symbol = '{sym}'), count(*) filter (where symbol = '{ref}'), "
            f"min(event_ts) filter (where symbol = '{ref}'), max(event_ts) filter (where symbol = '{ref}') "
            f"from read_parquet('{g}', hive_partitioning=false, union_by_name=true)").fetchone()
        ref_days = max(1.0, (pd.Timestamp(t1) - pd.Timestamp(t0)).total_seconds() / 86400) if (nr and t0 is not None) else None
        per_day = nr / ref_days if ref_days else None
        est_rows = per_day * zec_days if (per_day and zec_days) else None
        tables[name] = {"rows": int(n), f"{sym}_rows": int(nz), f"{ref}_rows": int(nr), "bytes": int(nbytes),
                        "bytes_per_row": nbytes / n if n else None, "est_zec_rows": est_rows,
                        "est_zec_bytes": (est_rows * nbytes / n) if (est_rows and n) else None}
    need = [k for k in tables if k in ("bars last 1h", "bars last 4h", "bars last 1d", "funding") or k.startswith("open_interest")]
    return {"symbol": sym, "first_bybit_daily_bar": str(zec_first.date()) if zec_first is not None else None, "days_to_2026-12-28": zec_days,
            "tables": tables, "zec_rows_total": sum(v[f"{sym}_rows"] for v in tables.values()),
            "est_bytes_rewalk_minimum": sum(tables[k]["est_zec_bytes"] or 0 for k in need), "rewalk_minimum_tables": need,
            "est_bytes_all_bar_tables_funding_oi": sum(v["est_zec_bytes"] or 0 for v in tables.values()),
            "fcp_cycles_producer_source": sorted({c.get("producer_source", {}).get(sym, "?") for c in CM.jsonl(CM.PRIME_FWD / "cycles.jsonl")}),
            "slot_budget_share": 1 / 12}


# ====================================================================== D-V1C-4: finalisation timing
def finalisation_schedule(last_mark: dict[str, pd.Timestamp | None], pending: list[pd.Timestamp], today: pd.Timestamp,
                          next_marks: dict[str, pd.Timestamp | None] | None = None, cycles: int = 3) -> list[dict]:
    """Replay spec.finalisable cycle by cycle from `today`. next_marks: last mark of each stream after the next cycle
    (None = unchanged); later cycles keep those marks (a lower bound on progress when nothing re-enters)."""
    out = []
    lm = dict(last_mark)
    todo = list(pending)
    for k in range(cycles):
        t = today + pd.Timedelta(days=k)
        if k >= 1 and next_marks:
            lm = {s: (next_marks.get(s) if next_marks.get(s) is not None else v) for s, v in lm.items()}
        fin = []
        while todo:
            ok, missing = SP.finalisable(todo[0], lm, t)
            if not ok:
                break
            fin.append({"day": str(todo.pop(0).date()), "missing": missing})
        out.append({"cycle": str(t.date()), "finalised": fin, "pending_from": str(todo[0].date()) if todo else None})
    return out


def finalisation_now(open_coins: set[str]) -> dict:
    """After the 2026-12-28 cycle: v1b pending from 12-26. At the 12-29 cycle BOOKX marks through 12-28 for streams with
    data that far (FUT / CARRY, coins with an open position per the 12-29 00:00 re-walk); flat coins keep their last mark."""
    from ai_trader.research.bookv1 import forward as F
    from ai_trader.research.bookx import forward as BX

    m = BX.read_marks()
    sids = SP.all_streams(F.forward_clusters())
    lm0 = F.last_marked(m, sids)
    marks = CM.jsonl(F.BOOK_MARKS)
    done = {x["day"] for x in marks}
    today = pd.Timestamp("2026-12-28")
    pending = [d for d in pd.date_range(F.FORWARD_START, today, freq="D") if str(d.date()) not in done]
    nxt = {}
    for s in sids:
        coin = s.split("|")[-1] if s.startswith("WS16|") else None
        nxt[s] = pd.Timestamp("2026-12-28") if (coin is None or coin in open_coins) else None
    sched = finalisation_schedule(lm0, pending, today + pd.Timedelta(days=1), next_marks=nxt, cycles=3)
    first_v1c = next((c["cycle"] for c in sched for f in c["finalised"] if f["day"] == str(CM.FC_START.date())), None)
    return {"last_marked_after_12-28_cycle": {s: (str(t.date()) if t is not None else None) for s, t in lm0.items()},
            "v1b_days_done": sorted(done), "schedule_from_12-29": sched, "v1c_first_row_cycle": first_v1c,
            "assumption": "FUT / CARRY and coins open at 12-29 00:00 marked through 12-28 at the 12-29 cycle; flat coins stay flat"}


# ====================================================================== D-V1C-5: replay of first-seen crypto returns
def replay_now(coins=SP.COINS, start: str = "2026-12-23", end: str = "2026-12-27") -> dict:
    from ai_trader.research.bookx import forward as BX

    pit = BX.pit_returns(BX.read_marks())
    days = pd.date_range(start, end, freq="D")
    out = {}
    for c in coins:
        s = f"WS16|spec_a|{c}"
        cache = CM.spec_cache(c).set_index("date")["r"]
        first = pit[s].reindex(days).fillna(0.0) if s in pit.columns else pd.Series(0.0, index=days)
        rep = cache.reindex(days).fillna(0.0)
        out[c] = {"per_day": {str(d.date()): {"first_seen": float(first[d]), "replay": float(rep[d]), "diff": float(rep[d] - first[d])} for d in days},
                  "cum_first_seen": float(first.sum()), "cum_replay": float(rep.sum()), "cum_diff": float(rep.sum() - first.sum()),
                  "max_abs_day_diff": float((rep - first).abs().max())}
    return {"days": [str(d.date()) for d in days], "coins": out, "fut": "not replayed (its producer refreshes yfinance data: a download)"}


# ====================================================================== D-V1C-6: power
def power(sharpe: float, n_days: int, t_crit: float = 1.04) -> float:
    """P(t >= t_crit) with t ~ N(S sqrt(n / 365), 1)."""
    return 0.5 * math.erfc(-(sharpe * math.sqrt(n_days / 365.0) - t_crit) / math.sqrt(2.0))


def power_now() -> dict:
    bt = json.loads((CM.ST.R / "bookv1" / "v1c_backtest.json").read_text(encoding="utf-8"))["variants"]
    s = {"v1c_IS": bt["v1c"]["IS"]["sharpe"], "v1cP_IS": bt["v1cP"]["IS"]["sharpe"], "S_d_V1CH": 1.10, "S_half_v1cP": bt["v1cP"]["IS"]["sharpe"] / 2}
    return {"t_crit": 1.04, "sharpes": s, "power": {k: {"182": power(v, 182), "364": power(v, 364)} for k, v in s.items()},
            "t_needed_sharpe": {"182": 1.04 / math.sqrt(182 / 365), "364": 1.04 / math.sqrt(364 / 365)}}


# ====================================================================== D-V1C-7: v1c' entries
def prime_entries_replay(series: dict[str, pd.Series | None]) -> dict:
    from ai_trader.research.bookv1 import forward_prime as FP

    out = {}
    entries: dict = {}
    state: dict = {}
    for ts in ("2026-12-28T23:50:00", "2026-12-29T23:50:00"):
        now = datetime.fromisoformat(ts).replace(tzinfo=UTC)
        new = FP.update_entries(entries, state, series, now)
        rows = FP.record_coin_marks([], series, entries, now)
        out[ts[:10]] = {"new_entries": new, "entries": dict(entries), "entries_open": bool(state.get("first_markable_cycle_done")),
                        "marks_written": [{"sid": r["sid"], "day": r["day"]} for r in rows],
                        "series_max_day": {s: (str(v.index.max().date()) if v is not None and len(v) else None) for s, v in series.items()}}
    return out


def prime_entries_now() -> dict:
    from ai_trader.research.bookv1 import forward_prime as FP

    series = {FP.sid(c): FP._spec_series(CM.SPEC_CACHE / f"{c}.parquet") for c in ("XRPUSDT", "HYPEUSDT")} | {FP.sid("ZECUSDT"): None}
    return {"replay_with_cache_of_12-28_cycle": prime_entries_replay(series),
            "state_file": json.loads((CM.PRIME_FWD / "entries.json").read_text(encoding="utf-8")),
            "guard": "forward_prime.update_entries returns before opening entries while today - 1 day < 2026-12-28"}


# ====================================================================== D-V1C-8: K2 thresholds
def k2_units_now() -> dict:
    fz = json.loads(CM.FROZEN_SPECS[0].read_text(encoding="utf-8"))
    fc = json.loads(CM.FROZEN_SPECS[1].read_text(encoding="utf-8"))
    fp = json.loads(CM.FROZEN_SPECS[2].read_text(encoding="utf-8"))
    st = json.loads((CM.BOOKV1_FWD / "status.json").read_text(encoding="utf-8"))
    stc = json.loads((CM.BOOKV1_FWD / "status_v1c.json").read_text(encoding="utf-8"))
    stp = json.loads((CM.PRIME_FWD / "status.json").read_text(encoding="utf-8"))
    mult = fz["kill"]["K2_dd_mult"]
    return {"unit": "max drawdown of the compounded daily book return series (fraction of capital), spec.max_dd",
            "v1": {"p95": fz["dd_p95_182d_IS_v1P"], "threshold": mult * fz["dd_p95_182d_IS_v1P"], "status": st.get("dd_threshold", {}).get("v1")},
            "v1b": {"p95": fz["dd_p95_182d_IS_v1bP"], "threshold": mult * fz["dd_p95_182d_IS_v1bP"], "status": st.get("dd_threshold", {}).get("v1b")},
            "v1c": {"p95": fc["dd_p95_182d_IS_v1cP"], "threshold": fc["K2_dd_mult"] * fc["dd_p95_182d_IS_v1cP"], "status": stc.get("dd_threshold")},
            "v1cP": {"p95": fp["dd_p95_182d_IS_LIQ6H_V11"], "threshold": fp["dd_threshold"], "status": stp.get("dd_threshold")},
            "counts_for": {"H-BOOKV1-Fb": "v1b", "H-BOOKV1-Fc": "v1c (status_v1c.json)", "H-BOOKV1-FcP": "v1cP", "H-BOOKV1-F": "v1 (vacuous)"}}


# ====================================================================== D-V1C-9: coverage clause exposure
def coverage_windows(pos: dict[str, set[pd.Timestamp]], first: dict[str, pd.Timestamp], start: pd.Timestamp, last: pd.Timestamp,
                     window: int, need: int, coins: tuple[str, ...]) -> dict:
    """Share of `window`-day windows (starts start .. last - window + 1 - LOOKAHEAD) in which >= `need` of `coins` have a
    marked share >= 0.8 under marked_by_rule; a coin not yet listed at the window start counts as unmarked."""
    days = pd.date_range(start, last - pd.Timedelta(days=LOOKAHEAD), freq="D")
    mk = pd.DataFrame({c: [marked_by_rule(pos.get(c, set()), d) for d in days] for c in coins}, index=days)
    roll = mk.rolling(window).mean().shift(-(window - 1)).dropna()
    for c in coins:
        roll.loc[roll.index < first.get(c, start), c] = 0.0
    k = (roll >= 0.8).sum(axis=1)
    return {"windows": int(len(roll)), "need": need, "coins": list(coins), "pass_share": float((k >= need).mean()) if len(roll) else None,
            "mean_coins_ge80": float(k.mean()) if len(roll) else None,
            "per_coin_ge80_share": {c: float((roll[c] >= 0.8).mean()) for c in coins} if len(roll) else {}}


def coverage_now(start: str = "2025-01-01") -> dict:
    coins = tuple(dict.fromkeys(list(SP.COINS) + list(PRIME_COINS)))
    caches = {c: CM.spec_cache(c) for c in coins}
    pos = {c: position_days(caches[c]) for c in coins}
    first = {c: caches[c]["date"].min() for c in coins if len(caches[c])}
    last = min(caches[c]["date"].max() for c in coins if len(caches[c]))
    st = pd.Timestamp(start)
    days = pd.date_range(st, last, freq="D")
    share = {c: float(np.mean([d in pos[c] for d in days])) for c in coins}
    marked = {c: float(np.mean([marked_by_rule(pos[c], d) for d in days[:-LOOKAHEAD]])) for c in coins}
    res = {"start": start, "last_common_day": str(last.date()), "position_day_share": share, "marked_share_as_implemented": marked}
    for w in (182, 364):
        res[f"w{w}"] = {"Fb_v1b_budget_need1of6": coverage_windows(pos, first, st, last, w, 1, SP.COINS),
                        "Fc_two_cluster_budget_need3of6": coverage_windows(pos, first, st, last, w, 3, SP.COINS),
                        "FcP_need3of5_ZEC_empty": coverage_windows(pos, first, st, last, w, 3, PRIME_COINS)}
    res["budget_math"] = {"v1b (bookv1.forward.summary)": "coin 1/18 each, FUT 1/3, CARRY 1/3: FUT + CARRY = 0.667 < 0.70, so >= 1 coin needed",
                          "two clusters (v1c, v1c')": "coin 1/12 each, FUT 1/2: >= 3 coins needed (0.5 + 3/12 = 0.75)"}
    return res


def producer_coverage(rows: list[dict], fam_ok: dict[str, bool], fam_of: dict[str, str], budget: dict[str, float]) -> dict:
    """BK-FC-L coverage: a stream is marked on day d iff not in the row's missing list OR its BOOKX family ran ok in every
    BOOKX cycle record dated d+1, d+2 and d+3 (fam_ok keyed by family -> {date: ok})."""
    n = len(rows)
    per = {}
    for s in budget:
        k = 0
        for r in rows:
            if s not in r.get("missing", []):
                k += 1
                continue
            d = pd.Timestamp(r["day"])
            dates = [str((d + pd.Timedelta(days=j)).date()) for j in (1, 2, 3)]
            ok = fam_ok.get(fam_of.get(s, "?"), {})
            if all(ok.get(x, False) for x in dates):
                k += 1
        per[s] = k / n if n else 0.0
    return {"per_stream": per, "budget_share_with_80pct_days": float(sum(budget[s] for s, c in per.items() if c >= 0.8))}


# ====================================================================== D-V1C-10: hashes
def hashes_now(changed: list[str] | None = None) -> dict:
    fh = CM.frozen_hashes()
    frozen_files = set()
    for f in CM.FROZEN_SPECS:
        fz = json.loads(f.read_text(encoding="utf-8"))
        frozen_files |= set(fz.get("code_sha256", {})) | set(fz.get("data_sha256", {}))
    changed = changed or []
    return {"specs": fh, "all_match": all(not v["mismatch"] for v in fh.values()), "block_changed_files": changed,
            "block_touches_frozen": sorted(set(changed) & frozen_files)}


def write(name: str, obj: dict) -> Path:
    CM.OUT.mkdir(parents=True, exist_ok=True)
    p = CM.OUT / f"{name}.json"
    p.write_text(json.dumps(obj, indent=1, default=str), encoding="utf-8")
    return p
