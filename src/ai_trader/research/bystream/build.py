"""D-BYSTREAM-P (registered 46da24d; descriptive exact check): rebuild spec A's Bybit-only stream from frozen code, reproduce
TSTOP's / CAPTRUE's stored counts and one CLUSX by1h origin, freeze the stream, and count (no R, no exit type, no joint stop).

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.bystream.build a | b | c | assemble

a  the walk, one coin at a time (TSTOP's tstop.data.by_trades walk, re-implemented only to keep entry / stop / sigma and the
   edge20.book.time_stop_r columns): captrue.data.coin_stream -> tstop.core.walk_symbol (stop_k(4.0) = 3.96, 2024-07-01 to the
   data end) -> tstop.core.enrich / enrich_open; captrue.data.walk_stream on the same coin for RB-1 (ii). Writes stream.parquet
   and build_a.json (RB-1 (i) TSTOP cells via tstop.core.cell_sample, RB-1 (ii) equality / 6-sigma counts). No R is printed.
b  RB-1 (iii): CLUSX's frozen by1h partitions 'all' / 'unlab' and btc_beta at 2025-06-01 rebuilt by clusx.frozen._part_rows.
c  counts: trades, open at 72 h, concurrent pairs (clusrisk.common.concurrent_pairs), eligible / same-cluster pairs under
   'unlab' and 'all' (clusrisk.common.id_table on the frozen by1h rows), budget-matched random-pair counts (persistent
   relabels), pairs with a labelled Bybit-only coin, the no-class first-come book at 3 / 5 / 10 slots (edge20.book).
assemble  checks, sha256 of the stream, the inputs and the frozen modules -> premise.json.
"""

from __future__ import annotations

import gc
import sys

import numpy as np

from . import common as C


# ============================================================================ a: the walk
def _row(e: dict, t: dict, d: dict, ts_r) -> dict:
    r = {"symbol": e["symbol"], "side": int(e["side"]), "entry_ms": int(e["entry_ms"]), "exit_ms": e.get("exit_ms"), "why": e["why"],
         "net_r": e.get("net_r"), "entry": float(t["entry"]), "stop": float(t["stop"]), "sigma": float(t["sigma"]), "hold_h": e.get("hold_h"),
         "mfe": e.get("mfe"), "t80_h": e.get("t80_h"), "r72": e.get("r72"), "elapsed_h": e.get("elapsed_h"), "m2m_r": e.get("m2m_r")}
    for H in C.TS_HOURS:
        x, f = ts_r(t, d["path"], H)
        r[f"ts{int(H)}_r"] = x
        r[f"ts{int(H)}_fired"] = bool(f)
    return r


def walk_all(symbols: list[str]) -> tuple[list[dict], dict, list[dict], list[dict]]:
    import polars as pl

    from ai_trader.agent.trend_sleeves import stop_k
    from ai_trader.research.captrue import data as CD
    from ai_trader.research.edge20.book import time_stop_r
    from ai_trader.research.tstop import core as K

    k = stop_k(4.0)
    assert abs(k - C.K_STOP) < 1e-12
    rows, closed_e, opened_e = [], [], []
    info: dict = {"coins": len(symbols), "warm": 0, "errors": {}, "six_sigma": {s: 0 for s in C.SEGS}, "same": 0, "diff": 0, "diff_coins": []}
    for i, s in enumerate(symbols):
        try:
            st, _inf, _cl = CD.coin_stream(s)
        except Exception as ex:  # noqa: BLE001 - counted, never silently dropped
            info["errors"][s] = f"{type(ex).__name__}: {ex}"
            continue
        if st is None:
            continue
        info["warm"] += 1
        d = st["data"][s]
        tr, op = K.walk_symbol(s, d, k, C.BY_START, C.BY_END + 10 * C.DAY)
        ref = CD.walk_stream(st, C.BY_START, C.BY_END + 10 * C.DAY, with_mae=False)
        if ref.height and "net_r6" in ref.columns:
            w6 = ref.filter(pl.col("net_r6").is_not_null() & (pl.col("net_r6") > 0))
            for seg, (lo, hi) in C.SEGS.items():
                info["six_sigma"][seg] += int(w6.filter((pl.col("entry_ms") >= lo) & (pl.col("entry_ms") < hi)).height)
        mine = sorted((int(t["entry_ms"]), int(t["exit_ms"])) for t in tr)
        theirs = sorted((int(a), int(b)) for a, b in zip(ref["entry_ms"].to_list(), ref["exit_ms"].to_list(), strict=True)) if ref.height else []
        if mine == theirs:
            info["same"] += 1
        else:
            info["diff"] += 1
            info["diff_coins"].append(s)
        for t in tr:
            e = K.enrich(t, d)
            closed_e.append(e)
            rows.append(_row(e, t, d, time_stop_r))
        if op is not None:
            e = K.enrich_open(op, d)
            opened_e.append(e)
            rows.append(_row(e, {**op, "exit_ms": None, "net_r": None}, d, time_stop_r))
        del st, d, ref, tr, op
        if i % 50 == 0:
            gc.collect()
            C.log(f"[a] {i}/{len(symbols)} {s}: rows {len(rows)}")
    return rows, info, closed_e, opened_e


def part_a() -> dict:
    import polars as pl

    from ai_trader.research.tstop import core as K
    from ai_trader.research.tstop import data as TD

    syms = TD.by_universe()
    rows, info, closed_e, opened_e = walk_all(syms)
    cells = {}
    for seg, (lo, hi) in C.SEGS.items():
        cs = K.cell_sample(closed_e, opened_e, lo, hi)
        cells[seg] = {"winners": int(len(cs["entry_ms"])), "closed_winners": cs["n_closed_winners"], "losers": cs["n_losers"], "open_at_end": cs["n_open"],
                      "open_added_by_rule": cs["n_open_added"], "open_excluded": cs["n_open_excluded"]}
    df = pl.DataFrame(rows, infer_schema_length=None).with_columns(pl.col("exit_ms").cast(pl.Int64), pl.col("net_r").cast(pl.Float64))
    df = df.sort(["entry_ms", "symbol"])
    C.guard(C.STREAM)
    df.write_parquet(C.STREAM, compression="zstd", statistics=False)
    out = {"coins": info["coins"], "warm": info["warm"], "errors": info["errors"], "rb1_same_trades": info["same"], "rb1_diff_trades": info["diff"],
           "diff_coins": info["diff_coins"], "six_sigma": info["six_sigma"], "n_closed": len(closed_e), "n_open": len(opened_e), "cells": cells,
           "rows": df.height, "stream_sha256": C.sha_file(C.STREAM), "stream_bytes": C.STREAM.stat().st_size}
    C.log("[a]", {k: v for k, v in out.items() if k not in ("errors", "diff_coins")})
    C.save("build_a.json", out)
    return out


# ============================================================================ b: CLUSX one-origin rebuild
def partition_sets(members: dict[str, str]) -> set[frozenset]:
    g: dict[str, set] = {}
    for s, c in members.items():
        g.setdefault(c, set()).add(s)
    return {frozenset(v) for v in g.values()}


def part_b() -> dict:
    from ai_trader.research.clusx import common as XC
    from ai_trader.research.clusx import core as XK
    from ai_trader.research.clusx import frozen as FZ
    from ai_trader.research.stresscorr.data import build_panel

    allsyms, tags, _ = XK.universe()
    P = build_panel("by", allsyms, XC.BY_T0, C.CLUS_ORIGIN_RB1 + 7 * C.DAY)
    P.pop("QV", None)
    tg = np.array(["btc"] + [tags[s] for s in P["symbols"][1:]], dtype=object)
    mine = FZ._part_rows(P, [C.CLUS_ORIGIN_RB1], {"all": (tg != "btc", "budget"), "unlab": (tg == "unlab", "budget")})[0]
    ref = [r for r in FZ._rows("by1h") if int(r["origin_ms"]) == C.CLUS_ORIGIN_RB1][0]
    out = {"origin": C.iso(C.CLUS_ORIGIN_RB1), "btc_beta_equal": sorted(mine["btc_beta"]) == sorted(ref["btc_beta"]), "n_btc_beta": len(ref["btc_beta"])}
    for p in C.PARTS:
        a, b = mine["parts"][p], ref["parts"][p]
        out[p] = {"members_equal": set(a["members"]) == set(b["members"]), "partition_equal": partition_sets(a["members"]) == partition_sets(b["members"]),
                  "k": [a["k"], b["k"]], "n": [len(a["members"]), len(b["members"])]}
    del P
    C.log("[b]", out)
    C.save("build_b.json", out)
    return out


# ============================================================================ c: counts (no R, no exit type)
def pair_table(S: dict) -> dict:
    from ai_trader.research.clusrisk import common as CR
    from ai_trader.research.clusx import frozen as FZ

    syms = sorted(set(S["symbol"].tolist()))
    six = {s: i for i, s in enumerate(syms)}
    sym_i = np.asarray([six[s] for s in S["symbol"]], np.int64)
    P = CR.concurrent_pairs(sym_i, S["side"], S["entry_ms"], S["exit_i"])
    rows = FZ._rows("by1h")
    org = np.asarray([int(r["origin_ms"]) for r in rows], np.int64)
    q = np.searchsorted(org, P["t"], side="right") - 1
    T = {p: CR.id_table(rows, syms, p) for p in C.PARTS}
    return {**P, "q": q, "syms": syms, "sym_i": sym_i, "as": sym_i[P["a"]], "bs": sym_i[P["b"]], "T": T, "rows": rows}


def same_in(T: np.ndarray, PF: dict) -> tuple[np.ndarray, np.ndarray]:
    from ai_trader.research.clusrisk import common as CR

    ok = PF["q"] >= 0
    qq = np.maximum(PF["q"], 0)
    el, s = CR.same_code(T, qq, PF["as"], PF["bs"])
    return el & ok, s & ok


def part_c() -> dict:
    from ai_trader.research.clusrisk import common as CR
    from ai_trader.research.edge20 import book as B

    S = C.read_stream()
    PF = pair_table(S)
    import json

    tags = json.loads((C.ROOT / "data" / "research" / "clusx" / "clusters_by1h.json").read_text(encoding="utf-8"))["meta"]["tags"]
    lab = np.asarray([tags.get(s) == "lab" for s in PF["syms"]])
    rng = np.random.default_rng(C.SEED)
    counts = {}
    for seg, (lo, hi) in C.SEGS.items():
        me = (S["entry_ms"] >= lo) & (S["entry_ms"] < hi)
        closed = me & (S["exit_i"] < np.iinfo(np.int64).max)
        held72 = me & ((np.nan_to_num(S["hold_h"].astype(float), nan=-1) > 72) | (np.nan_to_num(S["elapsed_h"].astype(float), nan=-1) > 72))
        m = (PF["t"] >= lo) & (PF["t"] < hi)
        row = {"trades": int(me.sum()), "closed": int(closed.sum()), "open_at_end": int((me & ~closed).sum()), "open_72h_after_entry": int(held72.sum()),
               "coins_with_trades": int(len(set(S["symbol"][me].tolist()))), "pairs": int(m.sum()), "pairs_same_dir": int((m & PF["same"]).sum()),
               "pairs_opp_dir": int((m & ~PF["same"]).sum()), "pairs_same_dir_with_labelled": int((m & PF["same"] & (lab[PF["as"]] | lab[PF["bs"]])).sum())}
        for p in C.PARTS:
            el, s = same_in(PF["T"][p], PF)
            mm = m & PF["same"]
            cp = {tuple(sorted((int(a), int(b)))) for a, b in zip(PF["as"][mm & s], PF["bs"][mm & s], strict=True)}
            rel = []
            for _ in range(C.N_RELABEL):
                Pl = CR.relabel(PF["T"][p], rng, True)
                _, s2 = same_in(Pl, PF)
                rel.append(int((mm & el & s2).sum()))
            row[p] = {"eligible_same_dir": int((mm & el).sum()), "same_cluster_same_dir": int((mm & s).sum()), "distinct_coin_pairs": len(cp),
                      "same_cluster_opp_dir": int((m & ~PF["same"] & s).sum()), "random_pairs_median": float(np.median(rel)),
                      "random_pairs_q05_q95": [float(np.percentile(rel, 5)), float(np.percentile(rel, 95))],
                      "same_cluster_with_labelled": int((mm & s & (lab[PF["as"]] | lab[PF["bs"]])).sum())}
        counts[seg] = row
    pool = {C.iso(int(r["origin_ms"]))[:7]: {p: int((PF["T"][p][q] >= 0).sum()) for p in C.PARTS} for q, r in enumerate(PF["rows"])}
    # the no-class first-come book
    trades = [{"symbol": S["symbol"][i], "entry_ms": int(S["entry_ms"][i]), "exit_ms": None if S["exit_i"][i] == np.iinfo(np.int64).max else int(S["exit_i"][i]),
               "net_r": None} for i in range(len(S["symbol"]))]
    cd = B.candidates([t for t in trades if t["exit_ms"] is not None], [t for t in trades if t["exit_ms"] is None], sorted(set(S["symbol"].tolist())), C.BY_START)
    oidx = np.zeros(len(cd["sym"]), np.int64)
    book = {}
    for k in C.SLOT_ARMS:
        r = B.run_book(cd, oidx, [{}], slots=k)
        book[str(k)] = {}
        for seg, (lo, hi) in C.SEGS.items():
            mm = (cd["entry_ms"] >= lo) & (cd["entry_ms"] < hi)
            book[str(k)][seg] = {"candidates": int(mm.sum()), "admitted": int((mm & r["admitted"]).sum()), "refused_slots": int((mm & (r["why"] == 1)).sum()),
                                 "refused_symbol_held": int((mm & (r["why"] == 3)).sum()),
                                 "admitted_closed": int((mm & r["admitted"] & (cd["exit_ms"] < B.INF)).sum()),
                                 "refused_closed": int((mm & (r["why"] == 1) & (cd["exit_ms"] < B.INF)).sum())}
    ent = S["entry_ms"]
    out = {"counts": counts, "pool_per_origin": pool, "book": book, "n_pairs": int(len(PF["t"])), "pairs_before_first_origin": int((PF["q"] < 0).sum()),
           "first_entry": C.iso(int(ent.min())), "last_entry": C.iso(int(ent.max())), "entries_on_4h_close": bool(np.all(ent % C.H4 == 0)),
           "max_entries_one_4h_close": int(np.max(np.unique(ent, return_counts=True)[1]))}
    C.log("[c]", counts, book)
    C.save("build_c.json", out)
    return out


# ============================================================================ assemble
def assemble() -> dict:
    a, b, c = C.load("build_a.json"), C.load("build_b.json"), C.load("build_c.json")
    checks = {
        "rb1_tstop_cells_exact": all(a["cells"][s][k] == v for s in C.SEGS for k, v in C.RB1_TSTOP[s].items()),
        "rb1_captrue_coins_warm_errors": a["coins"] == C.RB1_CAPTRUE["coins"] and a["warm"] == C.RB1_CAPTRUE["warm"] and not a["errors"],
        "rb1_captrue_closed_open": a["n_closed"] == C.RB1_CAPTRUE["n_closed"] and a["n_open"] == C.RB1_CAPTRUE["n_open"],
        "rb1_captrue_trades_equal_all_warm": a["rb1_same_trades"] == C.RB1_CAPTRUE["warm"] and a["rb1_diff_trades"] == 0,
        "rb1_captrue_six_sigma": a["six_sigma"] == C.RB1_CAPTRUE["six_sigma"],
        "rb1_clusx_btc_beta": bool(b["btc_beta_equal"]),
        "rb1_clusx_partitions": all(b[p]["members_equal"] and b[p]["partition_equal"] for p in C.PARTS),
        "stream_rows": a["rows"] == a["n_closed"] + a["n_open"],
        "stream_sha_unchanged": C.sha_file(C.STREAM) == a["stream_sha256"],
        "stream_under_20mb": a["stream_bytes"] < 20e6,
        "entries_on_4h_close": bool(c["entries_on_4h_close"]),
    }
    rel = ["data/research/tstop/premise_b.json", "data/research/captrue/premise_b.json", "data/research/clusx/clusters_by1h.json"]
    out = {"id": "D-BYSTREAM-P", "checks": checks, "all_pass": all(checks.values()), "n_checks": len(checks), "n_pass": sum(checks.values()),
           "stream": "data/research/bystream/stream.parquet", "stream_sha256": a["stream_sha256"], "stream_rows": a["rows"],
           "sha256": {r: C.sha_file(C.ROOT / r) for r in rel}, "module_sha256_lf": {m: C.sha_lf(C.ROOT / m) for m in C.FROZEN_MODULES},
           "rb1": {"cells": a["cells"], "six_sigma": a["six_sigma"], "same": a["rb1_same_trades"], "diff": a["rb1_diff_trades"], "clusx": b},
           "counts": c["counts"], "book": c["book"]}
    C.save("premise.json", out)
    C.log("[assemble]", out["n_pass"], "/", out["n_checks"], {k: v for k, v in checks.items() if not v})
    return out


if __name__ == "__main__":
    for part in sys.argv[1:] or ["a", "b", "c", "assemble"]:
        {"a": part_a, "b": part_b, "c": part_c, "assemble": assemble}[part]()
