"""BYBOOK later reads (IP-1; frozen at the premise commit): MEC-CLUS-JOINTSTOP-BY-L and MEC-REFUSED-BY-L on 2027 H1 entries.

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.bybook.later

BLOCKED at registration: the Bybit-only universe is not in the lake and no job refreshes data/research/casclong/by1h; the read
needs a user-approved refresh (Bybit USDT perp 1h klines for CAPTRUE's 595 coins through at least 2027-09-07, appended to the
by1h files; IDEATION-22 data gap 3). Nothing is downloaded here. Before 2027-09-14 the read refuses.

Construction (the parents' registered statistics, nulls recomputed on the 2027 data by the premise's construction):
  stream    CAPTRUE's 595 coins, captrue.data.coin_stream with captrue.common AS_OF / BY_END set to 2027-09-07 00:00 UTC for the
            read only, tstop.core.walk_symbol at stop_k(4.0) = 3.96 from 2026-09-01; trades entered in [2027-01-04, 2027-06-28).
  clusters  clusx.frozen._part_rows on a stresscorr.data.build_panel('by', ..) panel (clusx.core.universe() tags) from
            2026-11-01, origins 2027-01-01 .. 2027-06-01, partition 'unlab' (spec 'budget' over tag 'unlab').
  MEC-CLUS-JOINTSTOP-BY-L  rho = P(J | same 'unlab' cluster) / pbar (400 persistent relabels); hi / lo = the widest q95 / q05
            over 1,000 persistent, renamed and monthly placebo worlds each; supports iff rho > 1.5 and rho > hi; contradicts iff
            rho < lo. DATA-FAILED (inconclusive) with < 20 same-cluster pairs, < 4 origins or < 100 coins with a bar opening on or
            after 2027-09-06.
  MEC-REFUSED-BY-L  the 3-slot first-come no-cap book from flat at 2027-01-04 over the window's candidates; D = mean R(F) -
            mean R(A) over closed trades; t lines = the widest of 1,000 within-block permutation and 500 within-day replay worlds;
            supports iff D > -0.10 and (D + 0.10) / se > hi_t; contradicts iff D / se < lo_t. DATA-FAILED with < 10 admitted
            closed trades or the coin rule above.
"""

from __future__ import annotations

import numpy as np

from . import common as C

READ_FROM = C.ms(2027, 9, 14)
AS_OF_MS = C.ms(2027, 9, 7)
WIN = (C.ms(2027, 1, 4), C.ms(2027, 6, 28))
WALK_FROM = C.ms(2026, 9, 1)
ORIGINS = [C.ms(2027, m, 1) for m in range(1, 7)]
MIN_COINS, MIN_PAIRS, MIN_ORIGINS, MIN_ADMITTED = 100, 20, 4, 10


def _stream() -> tuple[dict, int]:
    from datetime import UTC, datetime

    import polars as pl

    from ai_trader.agent.trend_sleeves import stop_k
    from ai_trader.research.captrue import common as CC
    from ai_trader.research.captrue import data as CD
    from ai_trader.research.tstop import core as K
    from ai_trader.research.tstop import data as TD

    old = (CC.AS_OF, CC.BY_END)
    CC.AS_OF, CC.BY_END = datetime.fromtimestamp(AS_OF_MS / 1000, UTC), AS_OF_MS
    rows, fresh = [], 0
    try:
        for s in TD.by_universe():
            try:
                st, inf, _ = CD.coin_stream(s)
            except Exception:  # noqa: BLE001 - counted as not fresh
                continue
            if inf.get("last_ms") is not None and inf["last_ms"] >= AS_OF_MS - C.DAY:
                fresh += 1
            if st is None:
                continue
            d = st["data"][s]
            tr, op = K.walk_symbol(s, d, stop_k(4.0), WALK_FROM, AS_OF_MS)
            rows += [{"symbol": t["symbol"], "side": int(t["side"]), "entry_ms": int(t["entry_ms"]), "exit_ms": int(t["exit_ms"]), "why": t["why"],
                      "net_r": float(t["net_r"])} for t in tr]
            if op is not None:
                rows.append({"symbol": s, "side": int(op["side"]), "entry_ms": int(op["entry_ms"]), "exit_ms": None, "why": "open", "net_r": None})
            del st, d
    finally:
        CC.AS_OF, CC.BY_END = old
    df = pl.DataFrame(rows, infer_schema_length=None).with_columns(pl.col("exit_ms").cast(pl.Int64), pl.col("net_r").cast(pl.Float64))
    df = df.filter((pl.col("entry_ms") >= WIN[0]) & (pl.col("entry_ms") < WIN[1]))
    S = {c: df[c].to_numpy() for c in ("side", "entry_ms")}
    S["symbol"] = np.asarray(df["symbol"].to_list(), dtype=object)
    S["why"] = np.asarray(df["why"].to_list(), dtype=object)
    S["exit_i"] = df["exit_ms"].fill_null(C.INF).to_numpy().astype(np.int64)
    S["R"] = df["net_r"].fill_null(np.nan).to_numpy().astype(float)
    return S, fresh


def _rows_2027() -> list[dict]:
    from ai_trader.research.clusx import core as XK
    from ai_trader.research.clusx import frozen as FZ
    from ai_trader.research.stresscorr.data import build_panel

    allsyms, tags, _ = XK.universe()
    P = build_panel("by", allsyms, C.ms(2026, 11, 1), ORIGINS[-1] + C.DAY)
    P.pop("QV", None)
    tg = np.array(["btc"] + [tags[s] for s in P["symbols"][1:]], dtype=object)
    return FZ._part_rows(P, ORIGINS, {"unlab": (tg == "unlab", "budget")})


def read_mec(S: dict, rows: list[dict], rng) -> dict:
    from ai_trader.research.clusrisk import common as CR

    PF = _pairs(S, rows)
    J = CR.joint_stop(S["why"], S["exit_i"], PF["a"], PF["b"], C.WIN_H)
    T = PF["T"]
    base = np.flatnonzero(PF["same"])
    el, s = C.same_in(T, PF, base)
    idx, s = base[el], s[el]
    J0 = J[idx]
    if int(s.sum()) < MIN_PAIRS or len(rows) < MIN_ORIGINS:
        return {"data_failed": True, "same_pairs": int(s.sum()), "origins": len(rows)}
    dx = dn = 0.0
    for _ in range(C.N_DEN):
        _, s2 = C.same_in(C.placebo(T, rng, "persistent"), PF, idx)
        dx += float((J0 & s2).sum())
        dn += float(s2.sum())
    pbar = dx / dn
    ns = []
    for mode in ("persistent", "rename", "monthly"):
        x = np.full(C.N_NULL, np.nan)
        for i in range(C.N_NULL):
            _, s2 = C.same_in(C.placebo(T, rng, mode), PF, idx)
            r_, _, _ = CR.ratio(J0, s2, pbar)
            x[i] = np.nan if r_ is None else r_
        ns.append(x)
    rho, n, xj = CR.ratio(J0, s, pbar)
    cell = CR.ratio_cell(rho, n, ns)
    v = "supports" if cell["pass"] else ("contradicts" if cell["contra"] else "inconclusive")
    return {**cell, "pbar": pbar, "x": xj, "verdict": v, "data_failed": False}


def _pairs(S: dict, rows: list[dict]) -> dict:
    """C.pair_frame restricted to the 'unlab' table (the 2027 rows have no 'all' partition)."""
    from ai_trader.research.clusrisk import common as CR

    syms = sorted(set(S["symbol"].tolist()))
    six = {s: i for i, s in enumerate(syms)}
    sym_i = np.asarray([six[s] for s in S["symbol"]], np.int64)
    P = CR.concurrent_pairs(sym_i, S["side"], S["entry_ms"], S["exit_i"])
    org = np.asarray([int(r["origin_ms"]) for r in rows], np.int64)
    q = np.searchsorted(org, P["t"], side="right") - 1
    return {**P, "q": q, "qq": np.maximum(q, 0), "ok": q >= 0, "as": sym_i[P["a"]], "bs": sym_i[P["b"]], "T": CR.id_table(rows, syms, C.PART)}


def read_refused(S: dict, rng) -> dict:
    o = np.lexsort((np.unique(S["symbol"], return_inverse=True)[1], S["entry_ms"]))
    cd = {"idx": o, "sym": [S["symbol"][i] for i in o], "entry_ms": S["entry_ms"][o].astype(np.int64), "exit_ms": S["exit_i"][o], "R": S["R"][o]}
    bk = C.run_book(cd, C.SLOTS)
    A, F, R = bk["admitted"], bk["why"] == 1, cd["R"]
    blk = (cd["entry_ms"] // C.DAY - WIN[0] // C.DAY) // C.BLOCK_D
    if int((A & np.isfinite(R)).sum()) < MIN_ADMITTED:
        return {"data_failed": True, "admitted_closed": int((A & np.isfinite(R)).sum())}
    st = C.diff_stat(R, F, A, blk)
    tp = []
    for _ in range(C.N_PERM):
        nf, na = C.perm_world(R, F, A, blk, rng)
        x = C.diff_stat(R, nf, na, blk)
        tp.append(x["D"] / x["se"] if x["D"] is not None and x["se"] else np.nan)
    Dr, ser = [], []
    for _ in range(C.N_REPLAY):
        e = cd["entry_ms"]
        ne = (e // C.DAY) * C.DAY + C.H4 * rng.integers(0, 6, size=len(e))
        nx = np.where(cd["exit_ms"] == C.INF, C.INF, cd["exit_ms"] + (ne - e))
        oo = np.lexsort((rng.permutation(len(e)), ne))
        cw = {"sym": [cd["sym"][i] for i in oo], "entry_ms": ne[oo], "exit_ms": nx[oo]}
        bw = C.run_book(cw, C.SLOTS)
        x = C.diff_stat(R[oo], bw["why"] == 1, bw["admitted"], blk[oo])
        Dr.append(np.nan if x["D"] is None else x["D"])
        ser.append(np.nan if x["D"] is None else x["se"])
    Dr, ser, tp = np.asarray(Dr), np.asarray(ser), np.asarray(tp)
    tr = (Dr - np.nanmean(Dr)) / ser
    hi_t = float(max(np.nanpercentile(tp, 95), np.nanpercentile(tr, 95)))
    lo_t = float(min(np.nanpercentile(tp, 5), np.nanpercentile(tr, 5)))
    cell = C.ni_cell(st, hi_t, lo_t, [tp, tr])
    v = "supports" if cell["pass"] else ("contradicts" if cell["contra"] else "inconclusive")
    return {**cell, "verdict": v, "data_failed": False}


def main() -> dict:
    from ai_trader.core.time import now

    if int(now().timestamp() * 1000) < READ_FROM:
        raise SystemExit("BYBOOK later reads: refuses before 2027-09-14 00:00 UTC")
    C.gate()
    S, fresh = _stream()
    rng = np.random.default_rng(C.SEED + 900)
    if fresh < MIN_COINS:
        out = {"data_failed": True, "fresh_coins": fresh, "reason": "by1h not refreshed through 2027-09-06 (user decision)"}
    else:
        rows = _rows_2027()
        out = {"MEC-CLUS-JOINTSTOP-BY-L": read_mec(S, rows, rng), "MEC-REFUSED-BY-L": read_refused(S, rng), "fresh_coins": fresh}
    C.save("res_later.json", out)
    return out


if __name__ == "__main__":
    print(main())
