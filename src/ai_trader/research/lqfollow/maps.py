"""LQFOLLOW map replays: every printed (symbol, snapshot) whose inputs are on disk, replayed with the LIVE
desk.geometry.liq_map under four margin versions (its own keyword arguments; nothing in the desk code is changed):

  flat     mmr 0.005, leverage (10, 25, 50)                           the printed map (must reproduce the printed bins)
  own      mmr = the symbol's tier-1 MMR known at the snapshot         AUD-LQMAP-MMR's alternative (primary)
           (the latest LQ2 site snapshot built at or before it,
           lq2.py:86-89); no fallback (D-LQPX-MMR found the proxy
           unusable per symbol); leverage (10, 25, 50) unchanged:
           only the margin differs
  proxy    mmr = 1 / (2 max_leverage) from the lake instruments row    descriptive arm (the ideation's proxy, D-LQPX-MMR)
           known at the snapshot; leverage unchanged
  own_cap  own mmr and each leverage layer capped at max_leverage      descriptive arm (LQ2's lev_eff convention)

Output data/research/lqfollow/replay_bins.parquet: one row per (version, symbol, snap, side, rank) with the bin centre and
est_usd, and replay_pairs.parquet: one row per (symbol, snap) with the margins used, the source and `flat_exact` (the flat
replay equals all printed bins: centres to 1e-6 relative, est_usd to 0.1 %).
"""

from __future__ import annotations

from datetime import UTC, datetime

import polars as pl

from . import common as C
from . import data as D

BINS = "replay_bins.parquet"
PAIRS = "replay_pairs.parquet"


def version_args(ver: str, own: float | None, prox: float | None, max_lev: float | None) -> tuple[float, tuple[float, ...]] | None:
    """(mmr, leverage) of a version, or None when its margin is unknown."""
    if ver == "flat":
        return C.FLAT_MMR, C.LEVERAGE
    if ver == "own":
        return (own, C.LEVERAGE) if own is not None else None
    if ver == "proxy":
        return (prox, C.LEVERAGE) if prox is not None else None
    if ver == "own_cap":
        return (own, C.capped_leverage(max_lev)) if own is not None and max_lev is not None else None
    raise ValueError(ver)


def bins_of(lm: dict) -> list[tuple[str, int, float, float]]:
    out = []
    if lm.get("status") != "ok":
        return out
    for side, key in (("long", "long_liq_below"), ("short", "short_liq_above")):
        for r, c in enumerate(lm.get(key, [])):
            out.append((side, r, float(c["price"]), float(c["est_usd"])))
    return out


def same_bins(printed: list[tuple], replay: list[tuple]) -> bool:
    p = sorted((s, c, e) for s, _, c, e in printed)
    q = sorted((s, c, e) for s, _, c, e in replay)
    if len(p) != len(q):
        return False
    return all(a[0] == b[0] and abs(a[1] - b[1]) <= 1e-6 * a[1] and abs(a[2] - b[2]) <= max(1.0, 1e-3 * a[2]) for a, b in zip(p, q, strict=True))


def build(force: bool = False, symbols: list[str] | None = None) -> tuple[pl.DataFrame, pl.DataFrame]:
    if C.exists(BINS) and C.exists(PAIRS) and not force:
        return pl.read_parquet(C.OUT / BINS), pl.read_parquet(C.OUT / PAIRS)
    from ai_trader.desk.geometry import liq_map
    from ai_trader.research.liqmap import cal

    D.freeze_inputs()
    D.build_maps()
    ins = D.build_instruments()
    tab = D.site_mmr()
    mp = D.maps()
    lo = min(a for a, _ in C.PARTS.values())
    tk = D.tokens().filter((pl.col("snap") >= lo) & (pl.col("snap") < C.AS_OF - C.H1) & (pl.col("status") == "ok"))
    if symbols:
        tk = tk.filter(pl.col("symbol").is_in(symbols))
    btc = D.btc_source()
    printed: dict[tuple[str, int], list] = {}
    for r in mp.iter_rows(named=True):
        printed.setdefault((r["symbol"], r["snap"]), []).append((r["side"], r["rank"], r["center"], r["est"]))
    bins, pairs = [], []
    for sym in sorted(tk["symbol"].unique().to_list()):
        g = tk.filter(pl.col("symbol") == sym).sort("snap")
        last = D.cache_last(sym)
        src = D.full_source(sym, btc)
        if src is None:
            continue
        b, o = cal.frames_from_source(src)
        for snap, price in zip(g["snap"].to_list(), g["price"].to_list(), strict=True):
            if not price or not D.replayable(sym, snap, last):
                continue
            a = datetime.fromtimestamp(snap / 1000, UTC)
            ml = D.max_leverage_at(ins, sym, snap)
            prox = C.proxy_mmr(ml)
            own, own_src = D.own_mmr(sym, snap, tab)
            row = {"symbol": sym, "snap": int(snap), "price": float(price), "max_leverage": ml, "mmr_proxy": prox, "mmr_own_site": own,
                   "own_source": own_src, "source": "btc_lake" if sym == "BTCUSDT" else "lq2_cache"}
            for ver in C.VERSIONS:
                va = version_args(ver, own, prox, ml)
                if va is None:
                    row[f"mmr_{ver}"] = None
                    continue
                mmr, lev = va
                row[f"mmr_{ver}"] = float(mmr)
                row[f"lev_{ver}"] = ",".join(f"{x:g}" for x in lev)
                lm = liq_map(b, o, a, float(price), leverage=lev, mmr=float(mmr))
                bb = bins_of(lm)
                if ver == "flat":
                    row["flat_exact"] = same_bins(printed.get((sym, int(snap)), []), bb)
                    row["flat_status"] = lm.get("status")
                for side, rank, center, est in bb:
                    bins.append({"version": ver, "symbol": sym, "snap": int(snap), "side": side, "rank": rank, "center": center, "est": est})
            pairs.append(row)
        C.log("replayed", sym, len(pairs))
    B = pl.DataFrame(bins, infer_schema_length=None).sort("version", "symbol", "snap", "side", "rank")
    P = pl.DataFrame(pairs, infer_schema_length=None).sort("symbol", "snap")
    if not symbols:
        B.write_parquet(C.out(BINS))
        P.write_parquet(C.out(PAIRS))
    return B, P
