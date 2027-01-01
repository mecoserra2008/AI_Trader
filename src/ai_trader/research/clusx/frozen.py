"""CLUSX frozen point-in-time clusters (for EDGE20's OVL-CLUSCAP-WS16 and any later same-bet study).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.clusx.frozen build     (rebuilds the files)
    from ai_trader.research.clusx.frozen import cluster_at, same_bet                               (reads them)

Every partition uses trailing data only: at the month start o, the 719 returns of [o - 720 h, o) (deskaud2 / CLUSTR
conventions). A coin is in the partition iff it has 720 h of history at o and is not btc_beta (live rule: |btc corr| > 0.7
or < 300 pairs, fail closed); btc_beta coins are listed separately (the live rule already groups them). No outcome coverage is
asked (unlike CLUSTR's test, which also needed 300 outcome hours), so the partition valid from o is known at o. Cluster ids
are strings 'c<k>', unique within one origin only; a coin alone in its cluster is a singleton (blocks nothing).

Files (data/research/clusx/):
  clusters_bn1h.json   Binance 1h (casclong/bn1h + refresh, stresscorr.data.build_panel('bn', ..), pegged tokens out),
                       origins 2021-01-01 .. 2027-01-01. Partitions per origin:
                         'lab'  labelled coins only (live effective labels without other / gold / btc), average linkage cut to
                                the labels' within-pair count at o (CLUSTR's OSA-CLUS-SECT clusters, PIT eligibility);
                         'all'  every coin, average linkage cut to BUDGET_PER_COIN x n within pairs (MEC-CLUS-UNMAP's budget);
                         'alt'  every coin: the top-m alt-beta block (OSA-ALTBETA-CLAUSE's clause, equal-weight index of all
                                coins ex BTC / ETH / the coin), m with C(m, 2) closest to BUDGET_PER_COIN x n.
  clusters_by1h.json   Bybit 1h (casclong/by1h), origins 2025-01-01 .. 2027-01-01, partition 'all' over every crypto by1h coin
                       (tags: 'unlab' / 'lab' Bybit-only, 'bn' with a Binance file) and 'unlab' (MEC-CLUS-UNMAP's universe).
Row layout: {"origin": iso, "origin_ms", "valid_to_ms" (next origin), "btc_beta": [...], "parts": {name: {"k", "target",
"members": {symbol: cluster id}}}}.
"""

from __future__ import annotations

import sys
from functools import lru_cache

import numpy as np

from ai_trader.research.clusx import common as C

BN_T0 = C.ms(2020, 12, 1)
END = C.ms(2027, 1, 1, 1)   # grid through the bar opening 2027-01-01 00:00 (later bars do not exist on disk: NaN)


def _origins(lo: int) -> list[int]:
    return C.month_starts(lo, END, need_h=0)


def _part_rows(P: dict, origins: list[int], specs: dict) -> list[dict]:
    """specs: name -> (group mask over panel columns, kind in {'lab', 'budget', 'alt'})."""
    from ai_trader.research.clusx import alt as A
    from ai_trader.research.clusx import core as K

    rows = []
    for q, o in enumerate(origins):
        i = int(np.searchsorted(P["ts"], o))
        if i - C.W < 0 or i >= len(P["ts"]):
            continue
        allc = np.flatnonzero(P["first"] <= i - C.W)
        allc = allc[allc > 0]
        Wm = P["R"][i - C.W + 1:i]
        _, r, _ = K.trailing(P, i, allc)
        bb = [P["symbols"][c] for c, x in zip(allc, r) if not (np.isfinite(x) and x <= C.CORR_THR)]
        row = {"origin": C.iso(o), "origin_ms": int(o), "valid_to_ms": int(origins[q + 1]) if q + 1 < len(origins) else None, "btc_beta": sorted(bb), "parts": {}}
        for name, (mask, kind) in specs.items():
            cols, beta = K.eligible(P, i, mask)
            if len(cols) < 3:
                row["parts"][name] = {"k": None, "target": None, "members": {}}
                continue
            n = len(cols)
            if kind == "alt":
                idx = np.array([j for j in range(1, len(P["symbols"])) if P["symbols"][j] != C.ETH])
                tgt = C.BUDGET_PER_COIN * n
                lab, k = C.top_block(A.alt_betas(Wm, cols, beta, idx), tgt)
            else:
                rt = K.resid_corr(Wm[:, cols], Wm[:, 0], beta)
                tgt = C.within_pairs(np.asarray(P["sectors"][cols]).astype(str)) if kind == "lab" else C.BUDGET_PER_COIN * n
                lab, k = C.cut_budget(rt, tgt)
            row["parts"][name] = {"k": int(k), "target": float(tgt), "members": {P["symbols"][c]: f"c{int(g)}" for c, g in zip(cols, lab)}}
        rows.append(row)
        C.log(f"frozen {row['origin']}: " + ", ".join(f"{k} n {len(v['members'])} k {v['k']}" for k, v in row["parts"].items()))
    return rows


def build() -> dict:
    from ai_trader.research.clusx import core as K
    from ai_trader.research.redata import sect as RS
    from ai_trader.research.stresscorr.data import build_panel, bn_universe

    lab = RS.effective_labels()
    syms = [s for s in bn_universe() if s not in C.PEGGED and s != "BTCUSDT" and not s.startswith("SPY")]
    B = build_panel("bn", syms, BN_T0, END)
    B.pop("QV", None)
    B["sectors"] = np.array(["btc"] + [lab.get(s, "none") for s in B["symbols"][1:]], dtype=object)
    labm = np.array([False] + [s in lab for s in B["symbols"][1:]])
    rows_bn = _part_rows(B, _origins(C.ms(2021, 1, 1)), {"lab": (labm, "lab"), "all": (np.ones(len(B["symbols"]), bool), "budget"),
                                                         "alt": (np.ones(len(B["symbols"]), bool), "alt")})
    meta = {"version": C.VERSION, "budget_per_coin": C.BUDGET_PER_COIN, "window_h": C.W, "btc_beta_rule": "|btc corr| > 0.7 or < 300 pairs (fail closed)",
            "doc": "ai_trader.research.clusx.frozen (module docstring)"}
    C.save("clusters_bn1h.json", {"meta": meta | {"venue": "binance 1h", "symbols": len(syms)}, "rows": rows_bn}, indent=None)
    del B
    from ai_trader.research.deskaud2.common import effective_sectors

    allsyms, tags, _ = K.universe()
    P = build_panel("by", allsyms, C.BY_T0, END)
    P.pop("QV", None)
    em = effective_sectors()
    P["sectors"] = np.array(["btc"] + [em.get(s) or "none" for s in P["symbols"][1:]], dtype=object)
    tg = np.array(["btc"] + [tags[s] for s in P["symbols"][1:]], dtype=object)
    rows_by = _part_rows(P, _origins(C.BY_T0 + C.W * C.H1), {"all": (tg != "btc", "budget"), "unlab": (tg == "unlab", "budget")})
    C.save("clusters_by1h.json", {"meta": meta | {"venue": "bybit 1h", "symbols": len(allsyms), "tags": tags}, "rows": rows_by}, indent=None)
    return {"bn1h": len(rows_bn), "by1h": len(rows_by)}


@lru_cache(maxsize=4)
def _rows(venue: str) -> list[dict]:
    return C.load(f"clusters_{venue}.json")["rows"]


def cluster_at(venue: str, part: str, t_ms: int) -> dict[str, str]:
    """{symbol: cluster id} of the partition in force at t_ms (the latest origin <= t_ms); {} before the first origin."""
    best = None
    for r in _rows(venue):
        if r["origin_ms"] <= t_ms:
            best = r
    return {} if best is None else best["parts"].get(part, {}).get("members", {})


def same_bet(venue: str, part: str, a: str, b: str, t_ms: int) -> bool:
    """True iff a and b share a non-singleton cluster in the partition in force at t_ms."""
    m = cluster_at(venue, part, t_ms)
    return a != b and a in m and b in m and m[a] == m[b]


if __name__ == "__main__":
    if (sys.argv[1:] or ["build"])[0] == "build":
        C.log(build())
