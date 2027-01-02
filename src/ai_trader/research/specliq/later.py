"""SPECLIQ later reads (IP-1; frozen at the premise commit): MEC-SPECA-LIQ-BY-L, MEC-SPECA-SIDE-BY-L and OVL-SPECA-LIQBOOK-BY-L on
2027 H1 entries.

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.specliq.later

BLOCKED at registration: the Bybit-only universe is not in the lake and no job refreshes data/research/casclong/by1h; the read needs
a user-approved refresh (Bybit USDT perp 1h klines for CAPTRUE's 595 coins through at least 2027-09-07, appended; IDEATION-22 /
IDEATION-23 data gap 3). Nothing is downloaded here. Before 2027-09-14 the read refuses.

Construction (the parents' registered statistics; nulls recomputed on the window by the premise's construction):
  stream    bybook.later._stream (frozen at BYBOOK's premise 0335eb7): CAPTRUE's 595 coins, AS_OF / BY_END 2027-09-07, spec A walked
            from 2026-09-01; trades entered in [2027-01-04, 2027-06-28).
  features  as specliq.premise.features on by1h bars opening before 2027-09-07: trailing 30-day quote-volume tercile among the
            window stream's coins known before the entry day; equal-weight basket of those coins; hR; m2m marks for open trades are
            not available from the frozen 2027 stream, so the book uses closed trades' net R only (open trades count 0).
  LIQ-L     D = mean net R (top) - mean net R (bottom), closed trades; CR1 t over 30-day blocks from 2027-01-04; lines = widest q95 /
            q05 over the seven LIQ families (1,000 worlds each); supports iff D > 0 and t > hi; contradicts iff t < lo.
  SIDE-L    D = mean hR (short) - mean hR (long), the six SIDE families.
  BOOK-L    3-slot floor book - unrestricted book, R per day over the window's entry days; lines over the four book families (500).
  DATA-FAILED (inconclusive) with < 100 coins with a bar opening on or after 2027-09-06, < 30 trades in a compared group, or < 10
            floor-book admissions.
"""

from __future__ import annotations

import numpy as np

from . import common as C

READ_FROM = C.ms(2027, 9, 14)
AS_OF_MS = C.ms(2027, 9, 7)
WIN = (C.ms(2027, 1, 4), C.ms(2027, 6, 28))
MIN_COINS, MIN_GROUP, MIN_ADMITTED = 100, 30, 10


def features(S: dict, end_ms: int = AS_OF_MS) -> dict:
    syms = sorted(set(S["symbol"].tolist()))
    d0 = C.GRID_START // C.DAY
    nd = int((end_ms - C.GRID_START) // C.DAY) + 1
    t0 = C.GRID_START
    nh = int((end_ms - C.GRID_START) // C.H1) + 24
    Q = np.zeros((len(syms), nd))
    first = np.full(len(syms), 10**9, np.int64)
    last = np.full(len(syms), -1, np.int64)
    Rm = np.full((nh, len(syms)), np.nan, dtype=np.float32)
    fresh = 0
    for k, s in enumerate(syms):
        b = C.read_bars(s)
        if b is None:
            continue
        keep = b["ts"] < end_ms
        b = {kk: (v[keep] if isinstance(v, np.ndarray) else v) for kk, v in b.items()}
        if len(b["ts"]) == 0:
            continue
        fresh += int(b["ts"][-1] >= end_ms - C.DAY)
        Q[k], first[k], last[k] = C.qv_days(b, d0, nd)
        Rm[:, k] = C.coin_returns(b, t0, nh).astype(np.float32)
    lab_t, _ = C.tercile_table(Q, first, last)
    cum = C.basket_cum(Rm.astype(float))
    six = {s: i for i, s in enumerate(syms)}
    row = np.asarray([six[s] for s in S["symbol"]], np.int64)
    dg = (S["entry_ms"] // C.DAY - d0).astype(np.int64)
    closed = S["exit_i"] < C.INF
    move = np.where(closed, C.level_at(cum, t0, np.where(closed, S["exit_i"], S["entry_ms"])) - C.level_at(cum, t0, S["entry_ms"]), np.nan)
    hR = C.hedged_r(S["R"], S["side"].astype(float), np.asarray(S["entry"], float), np.asarray(S["stop"], float), move)
    return {"lab": lab_t[row, dg], "hR": hR, "row": row, "dg": dg, "lab_table": lab_t, "fresh": fresh}


def _window_stream() -> tuple[dict, int]:
    """bybook.later._stream()'s construction (frozen there) re-run here keeping entry / stop (its builder drops them; hR needs the
    stop distance): CAPTRUE's 595 coins, captrue.common AS_OF / BY_END = 2027-09-07 for the read only, tstop.core.walk_symbol at
    stop_k(4.0) from 2026-09-01; trades entered in WIN."""
    from datetime import UTC, datetime

    import polars as pl

    from ai_trader.agent.trend_sleeves import stop_k
    from ai_trader.research.bybook import later as BL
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
            tr, op = K.walk_symbol(s, st["data"][s], stop_k(4.0), BL.WALK_FROM, AS_OF_MS)
            rows += [{"symbol": x["symbol"], "side": int(x["side"]), "entry_ms": int(x["entry_ms"]), "exit_ms": int(x["exit_ms"]), "why": x["why"],
                      "net_r": float(x["net_r"]), "entry": float(x["entry"]), "stop": float(x["stop"])} for x in tr]
            if op is not None:
                rows.append({"symbol": s, "side": int(op["side"]), "entry_ms": int(op["entry_ms"]), "exit_ms": None, "why": "open", "net_r": None,
                             "entry": float(op["entry"]), "stop": float(op["stop"])})
    finally:
        CC.AS_OF, CC.BY_END = old
    df = pl.DataFrame(rows, infer_schema_length=None).with_columns(pl.col("exit_ms").cast(pl.Int64), pl.col("net_r").cast(pl.Float64))
    df = df.filter((pl.col("entry_ms") >= WIN[0]) & (pl.col("entry_ms") < WIN[1]))
    S = {c: df[c].to_numpy() for c in ("side", "entry_ms", "entry", "stop")}
    S["symbol"] = np.asarray(df["symbol"].to_list(), dtype=object)
    S["why"] = np.asarray(df["why"].to_list(), dtype=object)
    S["exit_i"] = df["exit_ms"].fill_null(C.INF).to_numpy().astype(np.int64)
    S["R"] = df["net_r"].fill_null(np.nan).to_numpy().astype(float)
    return S, fresh


def read(S: dict | None = None, now_ms: int | None = None, rng=None) -> dict:
    from ai_trader.core.time import now

    t = now_ms if now_ms is not None else int(now().timestamp() * 1000)
    if t < READ_FROM:
        raise SystemExit("SPECLIQ later reads refuse before 2027-09-14")
    if S is None:
        S, _ = _window_stream()
    rng = rng or np.random.default_rng(C.SEED + 900)
    F = features(S)
    out = {"fresh_coins": F["fresh"]}
    if F["fresh"] < MIN_COINS:
        return {**out, "data_failed": True}
    e = S["entry_ms"].astype(np.int64)
    closed = S["exit_i"] < C.INF
    lo = WIN[0]
    blk = (e // C.DAY - lo // C.DAY) // C.BLOCK_D
    wk = (e // C.DAY - lo // C.DAY) // C.WEEK_D
    day = e // C.DAY - e.min() // C.DAY
    nd = int(day.max() + 1)
    coin = np.unique(S["symbol"], return_inverse=True)[1]
    lab_fill = C.fill_labels(F["lab_table"])
    for hid, y, labv, hi_l, lo_l, fams in (("MEC-SPECA-LIQ-BY-L", S["R"], F["lab"].astype(np.int64), 2, 0, C.LIQ_FAMS),
                                           ("MEC-SPECA-SIDE-BY-L", F["hR"], S["side"].astype(np.int64), -1, 1, C.SIDE_FAMS)):
        u = closed & np.isfinite(y) & (labv >= 0 if hid.startswith("MEC-SPECA-LIQ") else np.ones(len(y), bool))
        ix = np.flatnonzero(u)
        f, a = labv[ix] == hi_l, labv[ix] == lo_l
        if f.sum() < MIN_GROUP or a.sum() < MIN_GROUP:
            out[hid] = {"data_failed": True, "nF": int(f.sum()), "nA": int(a.sum())}
            continue
        row, dg = F["row"][ix], F["dg"][ix]

        def rename_fn(g, row=row, dg=dg):
            return lab_fill[g.permutation(lab_fill.shape[0])[row], dg].astype(np.int64)

        tn = {fam: C.t_worlds(fam, y[ix], labv[ix], hi_l, lo_l, blk[ix], wk[ix], day[ix], coin[ix], nd, rng, C.N_WORLD, rename_fn)["t"] for fam in fams}
        thr = C.lines(tn)
        B, _ = C.onehot(blk[ix])
        D, se, _ = C.wdiff(y[ix], f[None, :], a[None, :], None, B)
        c = C.t_cell(float(D[0]), float(se[0]), thr, tn)
        out[hid] = {**c, "nF": int(f.sum()), "nA": int(a.sum()), "verdict": "supports" if c["pass"] else ("contradicts" if c["contra"] else "inconclusive")}
    # ---- BOOK-L (closed trades' net R; open trades 0)
    from ai_trader.research.bybook import common as BB

    C.book_setup(S)
    rs = np.nan_to_num(S["R"])
    cd = BB.candidates(S)
    b0 = BB.run_book(cd, C.SLOTS)["admitted"]
    labv = F["lab"].astype(np.int64)
    sc = C.sub_cd(cd, labv[cd["idx"]] == 2)
    b1 = BB.run_book(sc, C.SLOTS)["admitted"]
    if int(b1.sum()) < MIN_ADMITTED:
        out["OVL-SPECA-LIQBOOK-BY-L"] = {"data_failed": True, "floor_admitted": int(b1.sum())}
        return out
    d0 = int(e.min() // C.DAY)
    base = C.book_days(cd, b0, rs, d0, nd)
    dd = C.book_days(sc, b1, rs, d0, nd) - base
    st = C.book_t(dd)
    tn = {fam: [] for fam in C.BOOK_FAMS}
    for fam in C.BOOK_FAMS:
        if fam.startswith("blockboot"):
            tn[fam] = C.book_blockboot(dd, rng, C.N_WORLD_BOOK, 1.0 if fam.endswith("+") else -1.0)["t"]
            continue
        Ds = []
        for _ in range(C.N_WORLD_BOOK):
            if fam == "replay":
                cw = BB.replay_world(S, rng)
                w0 = BB.run_book(cw, C.SLOTS)["admitted"]
                scw = C.sub_cd(cw, labv[cw["idx"]] == 2)
                w1 = BB.run_book(scw, C.SLOTS)["admitted"]
                s2 = C.book_t(C.book_days(scw, w1, rs, d0, nd) - C.book_days(cw, w0, rs, d0, nd))
            else:
                if fam == "perm30":
                    L = C.perm_within(labv, blk, rng)
                elif fam == "dayshift":
                    L = C.shift_labels(labv, day, nd, int(rng.integers(C.SHIFT_MIN_D, max(nd - C.SHIFT_MIN_D, C.SHIFT_MIN_D + 1))), rng)
                else:
                    L = lab_fill[rng.permutation(lab_fill.shape[0])[F["row"]], F["dg"]].astype(np.int64)
                scw = C.sub_cd(cd, L[cd["idx"]] == 2)
                w1 = BB.run_book(scw, C.SLOTS)["admitted"]
                s2 = C.book_t(C.book_days(scw, w1, rs, d0, nd) - base)
            Ds.append((s2["D"], s2["se"]))
        D_, se_ = np.asarray(Ds, float).T
        if fam == "replay":
            D_ = D_ - np.nanmean(D_)
        tn[fam] = D_ / se_
    thr = C.lines(tn)
    c = C.t_cell(st["D"], st["se"], thr, tn)
    out["OVL-SPECA-LIQBOOK-BY-L"] = {**c, "floor_admitted": int(b1.sum()), "verdict": "supports" if c["pass"] else ("contradicts" if c["contra"] else "inconclusive")}
    return out


def main() -> dict:
    res = read()
    C.save("later_res.json", res)
    C.log(res)
    return res


if __name__ == "__main__":
    main()
