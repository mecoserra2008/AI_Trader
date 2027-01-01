"""TSTOP streams, one symbol at a time.

bn_trades   STOPBN's frozen Binance universe-L stream (stopbn.data.bn_stream: casclong/bn1h + refresh via vovrep.data.bn_bars,
            4h frames through cryeq.cap._Stand / market_frame as of 2026-12-29 with the robust_bc stop sigma, spec A = zoo_ew
            masked on the first lookback_bars() closes), walked ONCE per symbol from its first warm close to the data end
            (bars opening before 2026-12-28) with the constant stop multiple 4.0 (gateaud.cap.Stepper = trend_sleeves.walk's
            trade layer). Trades are attributed to a segment by entry; exits after the segment's end are followed.
by_trades   CAPTRUE's frozen Bybit-only stream (captrue.data.coin_stream per coin of CAPTRUE's premise 'new' list: casclong/by1h,
            filler runs removed, bars opening before 2026-12-29, the listing burn-in rule), walked from 2024-07-01 with
            trend_sleeves.stop_k(4.0) = 3.96 (CAPTRUE's live walk). With rb1=True the same coin is also passed through
            captrue.data.walk_stream (frozen) to count the 6-sigma winners (CAPTRUE's 2,660 / 528) and to check that this
            module's closed trades equal CAPTRUE's.
Both return closed trades enriched by core.enrich (hold, MFE, t80, r72) and the trades open at the data end (core.enrich_open).
With holds=False (the premise) every hold / MFE / R field except what the premise's location-free checks need is dropped
before anything is returned to the caller's outputs (the premise writes counts and null results only).
"""

from __future__ import annotations

import gc

import numpy as np
import polars as pl

from . import common as C
from . import core as K

BN_START = C.ms(2020, 1, 1)                     # before every bn1h file's first warm close: one continuous walk per symbol


def bn_trades(symbols: list[str] | None = None) -> tuple[list[dict], list[dict], dict]:
    from ai_trader.research.stopbn.data import bn_stream

    st = bn_stream(symbols)
    closed, opened, info = [], [], {"symbols": list(st["symbols"]), "absent": [s for s, v in st["info"].items() if v.get("absent")]}
    for s in st["symbols"]:
        d = st["data"][s]
        tr, op = K.walk_symbol(s, d, C.BN_K, BN_START, C.BN_END + 10 * C.DAY)
        closed += [K.enrich(t, d) for t in tr]
        if op is not None:
            opened.append(K.enrich_open(op, d))
    info["stream"] = st
    return closed, opened, info


def by_universe() -> list[str]:
    """CAPTRUE's premise coin list ('new': by1h crypto without a casclong/bn1h file), as registered (595)."""
    b = __import__("json").loads((C.ROOT / "data" / "research" / "captrue" / "premise_b.json").read_text(encoding="utf-8"))
    return list(b["new"])


def by_trades(symbols: list[str], *, rb1: bool = False, tag: str = "by") -> tuple[list[dict], list[dict], dict]:
    from ai_trader.agent.trend_sleeves import stop_k
    from ai_trader.research.captrue import data as CD

    k = stop_k(4.0)
    assert abs(k - C.BY_K) < 1e-12
    closed, opened = [], []
    info: dict = {"coins": {}, "rb1_6sigma": {seg: 0 for seg in C.BY_SEGS}, "rb1_same_trades": 0, "rb1_diff_trades": 0, "errors": {}}
    for i, s in enumerate(symbols):
        try:
            st, inf, _closes = CD.coin_stream(s)
        except Exception as e:  # noqa: BLE001 - counted, never silently dropped
            info["errors"][s] = f"{type(e).__name__}: {e}"
            continue
        info["coins"][s] = {"warm": st is not None, "last_ms": inf.get("last_ms")}
        if st is None:
            continue
        d = st["data"][s]
        tr, op = K.walk_symbol(s, d, k, C.BY_SEGS["IS"][0], C.BY_END + 10 * C.DAY)
        if rb1:
            ref = CD.walk_stream(st, C.BY_SEGS["IS"][0], C.BY_END + 10 * C.DAY, with_mae=False)
            if ref.height:
                w6 = ref.filter(pl.col("net_r6").is_not_null() & (pl.col("net_r6") > 0)) if "net_r6" in ref.columns else ref.head(0)
                for seg, (lo, hi) in C.BY_SEGS.items():
                    info["rb1_6sigma"][seg] += int(w6.filter((pl.col("entry_ms") >= lo) & (pl.col("entry_ms") < hi)).height)
            mine = sorted((int(t["entry_ms"]), int(t["exit_ms"])) for t in tr)
            theirs = sorted(zip(ref["entry_ms"].to_list(), ref["exit_ms"].to_list(), strict=True)) if ref.height else []
            if mine == [(int(a), int(b)) for a, b in theirs]:
                info["rb1_same_trades"] += 1
            else:
                info["rb1_diff_trades"] += 1
        closed += [K.enrich(t, d) for t in tr]
        if op is not None:
            opened.append(K.enrich_open(op, d))
        del st, d
        if i % 100 == 0:
            C.log(f"[{tag}] {i}/{len(symbols)} {s}: {len(tr)} trades")
            gc.collect()
    return closed, opened, info


def entry_exit_checks(closed: list[dict], opened: list[dict]) -> dict:
    """Bar-time checks: entries on 4h closes, signal exits on 4h closes, stop exits at 1h bar ends, exit after entry."""
    h4 = 4 * C.H1
    ent = np.asarray([t["entry_ms"] for t in closed], np.int64)
    ext = np.asarray([t["exit_ms"] for t in closed], np.int64)
    why = np.asarray([t["why"] for t in closed])
    sig = why == "signal"
    return {"n_closed": int(len(closed)), "n_open": int(len(opened)), "entries_on_4h_close": bool(np.all(ent % h4 == 0)),
            "signal_exits_on_4h_close": bool(np.all(ext[sig] % h4 == 0)), "stop_exits_on_1h_end": bool(np.all(ext[~sig] % C.H1 == 0)),
            "exit_after_entry": bool(np.all(ext > ent)), "why_values": sorted(set(why.tolist())),
            "winners_all_signal_exits": bool(all(t["why"] == "signal" for t in closed if t["net_r"] > 0))}
