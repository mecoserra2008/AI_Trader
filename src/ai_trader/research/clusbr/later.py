"""CLUSBR later reads (IP-1; frozen at the premise commit): MEC-CLUSBR-BY-L and OVL-CLUSBR-BOOK-BY-L on 2027 H1 entries.

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.clusbr.later

BLOCKED at registration: the Bybit-only universe is not in the lake and no job refreshes data/research/casclong/by1h; the read needs
a user-approved refresh (Bybit USDT perp 1h klines through at least 2027-09-07, appended; IDEATION-23 data gap 3). Nothing is
downloaded here. Before 2027-09-14 the read refuses.

Construction (the parents' registered statistics; nulls recomputed on the window by the premise's construction):
  stream    specliq.later._window_stream (frozen at SPECLIQ's premise 136c59c; bybook.later's walk keeping entry / stop): trades
            entered in [2027-01-04, 2027-06-28).
  clusters  bybook.later._rows_2027 (frozen at BYBOOK's premise): 'unlab' partitions at origins 2027-01-01 .. 06-01.
  breadth   as the premise, signs from by1h bars opening before 2027-09-07 (only bars closed by each entry are read).
  MEC-L     D = mean net R (B >= 0.5) - mean net R (B < 0.5), closed qualified trades; CR1 t over 30-day blocks from 2027-01-04;
            lines = widest q95 / q05 over the seven families (1,000 worlds each); supports iff D > 0 and t > hi; contradicts iff
            t < lo. DATA-FAILED (inconclusive) with < 100 coins with a bar opening on or after 2027-09-06 or < 30 trades in a group.
  BOOK-L    3-slot breadth book - first-come book from flat at the window start, closed trades' net R (open trades 0: the re-walked
            stream carries no marks), R per day over the window's entry days; lines over the seven book families (400 worlds).
            DATA-FAILED with < 10 admissions that differ between the books.
"""

from __future__ import annotations

import numpy as np

from . import common as C

READ_FROM = C.ms(2027, 9, 14)
AS_OF_MS = C.ms(2027, 9, 7)
WIN = (C.ms(2027, 1, 4), C.ms(2027, 6, 28))
MIN_COINS, MIN_GROUP, MIN_CHANGED = 100, 30, 10


def _signs(usyms: list[str], times: np.ndarray, end_ms: int) -> tuple[np.ndarray, int]:
    from ai_trader.research.specliq import common as SQ

    SG = np.full((len(times), len(usyms)), C.INVALID, np.int8)
    fresh = 0
    for k, s in enumerate(usyms):
        b = SQ.read_bars(s)
        if b is None:
            continue
        keep = b["valid"] & (b["ts"] < end_ms)
        if keep.sum() < 2:
            continue
        fresh += int(b["ts"][b["ts"] < end_ms][-1] >= end_ms - C.DAY)
        SG[:, k] = C.trailing_sign(b["ts"][keep], b["close"][keep], times)
    return SG, fresh


def read(S: dict | None = None, rows: list | None = None, now_ms: int | None = None, rng=None) -> dict:
    from ai_trader.core.time import now
    from ai_trader.research.specliq import common as SQ

    t = now_ms if now_ms is not None else int(now().timestamp() * 1000)
    if t < READ_FROM:
        raise SystemExit("CLUSBR later reads refuse before 2027-09-14")
    if S is None:
        from ai_trader.research.specliq import later as SL

        S, _ = SL._window_stream()
    if rows is None:
        from ai_trader.research.bybook import later as BL

        rows = BL._rows_2027()
    rng = rng or np.random.default_rng(C.SEED + 900)
    usyms = C.universe(rows, S)
    times = np.unique(S["entry_ms"].astype(np.int64))
    SG, fresh = _signs(usyms, times, AS_OF_MS)
    out = {"fresh_coins": fresh}
    if fresh < MIN_COINS:
        return {**out, "data_failed": True}
    Fr = C.frame(S, rows, SG, times, usyms)
    side = S["side"].astype(np.int64)
    br = C.breadth(Fr["T"][C.PART], Fr["q"], Fr["j"], Fr["tau"], side, SG)
    f0, a0 = C.groups(br)
    e = S["entry_ms"].astype(np.int64)
    closed = S["exit_i"] < C.INF
    blk = (e // C.DAY - WIN[0] // C.DAY) // C.BLOCK_D
    wk = (e // C.DAY - WIN[0] // C.DAY) // C.WEEK_D
    day = e // C.DAY - e.min() // C.DAY
    nd = int(day.max() + 1)
    u = closed & np.isfinite(S["R"])
    f, a = f0 & u, a0 & u
    if f.sum() < MIN_GROUP or a.sum() < MIN_GROUP:
        out["MEC-CLUSBR-BY-L"] = {"data_failed": True, "nF": int(f.sum()), "nA": int(a.sum())}
    else:
        y = S["R"]
        tn = {}
        for fam in C.STRUCT_FAMS:
            ts_ = []
            for _ in range(C.N_WORLD):
                bw = C.breadth(C.placebo(Fr["T"][C.PART], rng, fam), Fr["q"], Fr["j"], Fr["tau"], side, SG)
                fw, aw = C.groups(bw)
                ts_.append(C.diff(y, fw & u, aw & u, blk)["t"])
            tn[fam] = np.asarray(ts_, float)
        ix = np.flatnonzero(f | a)
        lab = np.where(f[ix], 1, 0).astype(np.int64)
        coin = Fr["symcode"]
        for fam in C.CENTRED_FAMS:
            tn[fam] = SQ.t_worlds(fam, y[ix], lab, 1, 0, blk[ix], wk[ix], day[ix], coin[ix], nd, rng, C.N_WORLD)["t"]
        thr = SQ.lines(tn)
        st = C.diff(y, f, a, blk)
        c = SQ.t_cell(st["D"], st["se"], thr, tn)
        out["MEC-CLUSBR-BY-L"] = {**c, "nF": st["nF"], "nA": st["nA"], "verdict": "supports" if c["pass"] else ("contradicts" if c["contra"] else "inconclusive")}
    # ---- BOOK-L
    S2 = dict(S)
    S2["m2m_r"] = np.full(len(e), None, dtype=object)
    SQ.book_setup(S2)
    rs = np.nan_to_num(S["R"])
    d0 = int(e.min() // C.DAY)
    grids = {"IS": (d0, nd), "HO": (d0, nd)}                 # one window; the 'IS' key carries it
    base = C.real_base(S2, C.SLOTS, rs, grids)
    sym = Fr["symcode"]
    rk = C.breadth_rank(br["B"], br["qual"], sym)
    real = C.book_diff(S2, rk, C.SLOTS, rs, grids, base)
    changed = len(real["adm1"] ^ real["adm0"])
    if changed < MIN_CHANGED:
        out["OVL-CLUSBR-BOOK-BY-L"] = {"data_failed": True, "changed": changed}
        return out
    Bf = np.where(br["qual"], br["B"], 0.5)
    allq = np.ones(len(e), bool)
    tn = {}
    for fam in C.BOOK_FAMS:
        if fam.startswith("blockboot"):
            tn[fam] = SQ.book_blockboot(real["IS"]["dd"], rng, C.N_WORLD_BOOK, 1.0 if fam.endswith("+") else -1.0)["t"]
            continue
        Ds = []
        for _ in range(C.N_WORLD_BOOK):
            if fam == "replay":
                ne, nx, tie = C.replay_entries(S2, rng)
                rb = np.empty(len(e), np.int64)
                rb[np.lexsort((tie, -Bf))] = np.arange(len(e))
                bd = C.book_diff(S2, rb, C.SLOTS, rs, grids, None, ne, nx, tie)
            else:
                if fam in ("rename", "relabel_p"):
                    bw = C.breadth(C.placebo(Fr["T"][C.PART], rng, fam), Fr["q"], Fr["j"], Fr["tau"], side, SG)
                    rkw = C.breadth_rank(bw["B"], bw["qual"], sym)
                elif fam == "perm30":
                    rkw = C.breadth_rank(SQ.perm_within(Bf, blk, rng), allq, sym)
                else:
                    rkw = C.breadth_rank(SQ.shift_labels(Bf, day, nd, int(rng.integers(C.SHIFT_MIN_D, max(nd - C.SHIFT_MIN_D, C.SHIFT_MIN_D + 1))), rng), allq, sym)
                bd = C.book_diff(S2, rkw, C.SLOTS, rs, grids, base)
            s2 = SQ.book_t(bd["IS"]["dd"])
            Ds.append((s2["D"], s2["se"]))
        D_, se_ = np.asarray(Ds, float).T
        if fam == "replay":
            D_ = D_ - np.nanmean(D_)
        with np.errstate(divide="ignore", invalid="ignore"):
            tn[fam] = D_ / se_
    thr = SQ.lines(tn)
    st = SQ.book_t(real["IS"]["dd"])
    c = SQ.t_cell(st["D"], st["se"], thr, tn)
    out["OVL-CLUSBR-BOOK-BY-L"] = {**c, "changed": changed, "verdict": "supports" if c["pass"] else ("contradicts" if c["contra"] else "inconclusive")}
    return out


def main() -> dict:
    res = read()
    C.save("later_res.json", res)
    C.log(res)
    return res


if __name__ == "__main__":
    main()
