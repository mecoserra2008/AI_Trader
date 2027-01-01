"""EDGE20 construction: spec A's trade stream, the 72 h time stop, the same-bet classes and the 3-slot book.

stream / walk    STOPBN's frozen Binance universe-L stream (stopbn.data.bn_stream: 20 symbols) walked ONCE per symbol from
                 2020-01-01 to the data end with the constant stop multiple 4.0 by TSTOP's frozen walk (tstop.core.walk_symbol =
                 gateaud.cap.Stepper, trend_sleeves.walk's state machine). Closed trades carry entry, stop, exit, why and net R
                 (trend_sleeves.net_r: peg entry, taker exit, config costs); the position open at the data end is kept (exit None).
time stop        time_stop_exit: the first 1h bar whose end is >= entry + H hours AND falls on a 4h close (entries are on 4h closes,
                 so for H = 72 this is the 4h close at entry + 72 h); if that instant is not before the trade's own exit (stop or
                 signal came first, or no bar exists before the exit), the trade is unchanged. The time-stop exit is a taker exit at
                 that bar's close (net_r with the same costs). Entries are identical in both arms (no re-entry after a time stop).
classes          the live same-bet labels (crates/at-risk live.rs clusters_of): 'btc_beta' when the coin is BTCUSDT, is in the
                 frozen origin's btc_beta list, or has no 720 h history at the origin (unknown = btc_beta, fail closed), plus ONE of
                   sector arm   'sector:<label>' from the live effective labels (redata.sect.effective_labels: overrides > sectors,
                                not other / gold / btc), for every coin (btc_beta or not), as the live rule;
                   cluster arm  'clus:<id>' from CLUSX's frozen partition in force at t (clusx.frozen rows; 'lab' = CLUSTR's
                                OSA-CLUS-SECT clusters, arm 'all'), for non-btc_beta coins in a non-singleton cluster (btc_beta coins
                                keep only 'btc_beta': the clusters replace the labels, btc_beta unchanged);
                   none         no clause (the 3-slot cap alone; D-CLUSBLOCK's reference).
book             candidates = the stream's trades entered on or after 2021-01-01 (the first frozen origin), in entry order (ties:
                 UNIVERSE_L order, big coins first = TRENDX's first-come). At each candidate, positions whose exit time is <= the
                 entry time have left; the candidate is admitted iff fewer than SLOTS positions are open and no open position
                 shares a class with it (both evaluated with the partition in force at the entry). A skipped trade is not
                 re-entered later (TRISK convention); open trades hold their slot to the data end. Fixed risk per trade (R units).
"""

from __future__ import annotations

import math

import numpy as np

from . import common as C

INF = np.iinfo(np.int64).max


# ============================================================================ stream and walk
def stream() -> dict:
    from ai_trader.research.stopbn.data import bn_stream

    return bn_stream()


def walk(st: dict, k: float = C.K) -> tuple[list[dict], list[dict]]:
    from ai_trader.research.tstop import core as TK

    closed, opened = [], []
    for s in st["symbols"]:
        d = st["data"][s]
        tr, op = TK.walk_symbol(s, d, k, C.BN_START, C.BN_END + 10 * C.DAY)
        closed += [dict(t) for t in tr]
        if op is not None:
            opened.append({**op, "exit_ms": None, "why": "open", "net_r": None})
    return closed, opened


# ============================================================================ time stop (pure, unit-tested)
def time_stop_exit(ts: np.ndarray, entry_ms: int, exit_ms: int | None, H: float) -> int | None:
    """Index of the 1h bar whose close is the time-stop exit, or None when the trade's own exit comes first (or no bar exists)."""
    t_stop = int(entry_ms) + int(round(H * C.H1))
    ends = np.asarray(ts, np.int64) + C.H1
    j = int(np.searchsorted(ends, t_stop, side="left"))
    while j < len(ends) and ends[j] % C.H4 != 0:
        j += 1
    if j >= len(ends):
        return None
    if exit_ms is not None and int(ends[j]) >= int(exit_ms):
        return None
    return j


def time_stop_r(tr: dict, path: dict, H: float, costs: dict | None = None) -> tuple[float | None, bool]:
    """(net R with the H-hour time stop, whether the time stop fired). Unchanged R when the trade's own exit came first."""
    from ai_trader.agent.trend_sleeves import net_r

    j = time_stop_exit(path["ts"], tr["entry_ms"], tr.get("exit_ms"), H)
    if j is None:
        return (None if tr.get("net_r") is None else float(tr["net_r"])), False
    x = float(np.asarray(path["c"], float)[j])
    return float(net_r(int(tr["side"]), float(tr["entry"]), float(tr["stop"]), x, costs=costs)), True


# ============================================================================ classes
class Classes:
    """Per-origin same-bet facts for a fixed symbol list, from CLUSX's frozen bn1h rows."""

    def __init__(self, symbols: list[str], labels: dict[str, str], rows: list[dict] | None = None):
        if rows is None:
            from ai_trader.research.clusx import frozen as FZ

            rows = FZ._rows("bn1h")
        self.symbols = list(symbols)
        self.labels = {s: labels[s] for s in symbols if labels.get(s)}
        self.origin_ms = np.asarray([int(r["origin_ms"]) for r in rows], np.int64)
        self.bb, self.parts = [], {"lab": [], "all": []}
        for r in rows:
            elig = set(r["btc_beta"]) | set((r["parts"].get("all") or {}).get("members", {}))
            self.bb.append({s for s in symbols if s == "BTCUSDT" or s in r["btc_beta"] or s not in elig})
            for p in ("lab", "all"):
                m = (r["parts"].get(p) or {}).get("members", {})
                size: dict[str, int] = {}
                for g in m.values():
                    size[g] = size.get(g, 0) + 1
                self.parts[p].append({s: m[s] for s in symbols if s in m and size[m[s]] > 1 and s not in self.bb[-1]})

    def origin_index(self, t_ms) -> np.ndarray:
        return np.searchsorted(self.origin_ms, np.asarray(t_ms, np.int64), side="right") - 1

    def table(self, arm: str, placebo=None) -> list[dict[str, frozenset]]:
        """Per origin: {symbol: frozenset of class labels} for one arm ('none', 'sector', 'lab', 'all'). placebo: per-origin
        {symbol: id} replacing the arm's sector / cluster ids (btc_beta unchanged)."""
        out = []
        for q in range(len(self.origin_ms)):
            bb = self.bb[q]
            row = {}
            for s in self.symbols:
                c = set()
                if arm != "none" and s in bb:
                    c.add("btc_beta")
                if arm == "sector":
                    lab = (placebo[q] if placebo is not None else self.labels).get(s)
                    if lab:
                        c.add(f"sector:{lab}")
                elif arm in ("lab", "all"):
                    g = (placebo[q] if placebo is not None else self.parts[arm][q]).get(s)
                    if g is not None and s not in bb:
                        c.add(f"clus:{g}")
                row[s] = frozenset(c)
            out.append(row)
        return out

    def permuted(self, arm: str, rng) -> list[dict[str, str]]:
        """Placebo ids: at each origin the arm's ids permuted among the symbols that carry one (the within-list same-class pair
        count is preserved; which coins are paired is random)."""
        out = []
        for q in range(len(self.origin_ms)):
            m = self.labels if arm == "sector" else self.parts[arm][q]
            ks = [s for s in self.symbols if s in m]
            vs = [m[s] for s in ks]
            perm = rng.permutation(len(vs)) if vs else []
            out.append({ks[i]: vs[j] for i, j in enumerate(perm)})
        return out


# ============================================================================ the book (pure, unit-tested)
def candidates(closed: list[dict], opened: list[dict], order: list[str], start_ms: int = C.BOOK_START) -> dict:
    rank = {s: i for i, s in enumerate(order)}
    allt = [t for t in closed + opened if int(t["entry_ms"]) >= start_ms]
    allt.sort(key=lambda t: (int(t["entry_ms"]), rank.get(t["symbol"], 10_000)))
    return {"trades": allt, "sym": [t["symbol"] for t in allt], "entry_ms": np.asarray([int(t["entry_ms"]) for t in allt], np.int64),
            "exit_ms": np.asarray([INF if t.get("exit_ms") is None else int(t["exit_ms"]) for t in allt], np.int64),
            "R": np.asarray([np.nan if t.get("net_r") is None else float(t["net_r"]) for t in allt], float)}


def run_book(cd: dict, oidx: np.ndarray, table: list[dict], slots: int = C.SLOTS, keep_open: bool = False) -> dict:
    """admitted (bool), reason per candidate (0 admitted, 1 slots full, 2 same-bet clause, 3 symbol held), and optionally the
    open symbols at each decision."""
    n = len(cd["sym"])
    adm = np.zeros(n, bool)
    why = np.zeros(n, np.int8)
    opens = [] if keep_open else None
    op: list[tuple[int, str]] = []
    empty = frozenset()
    for i in range(n):
        t = int(cd["entry_ms"][i])
        op = [x for x in op if x[0] > t]
        s = cd["sym"][i]
        if keep_open:
            opens.append(tuple(x[1] for x in op))
        if any(x[1] == s for x in op):
            why[i] = 3
            continue
        if len(op) >= slots:
            why[i] = 1
            continue
        q = int(oidx[i])
        if q < 0:
            raise ValueError("candidate before the first frozen origin (the book starts at BOOK_START)")
        row = table[q]
        mine = row.get(s, empty)
        if mine and any(mine & row.get(x[1], empty) for x in op):
            why[i] = 2
            continue
        adm[i] = True
        op.append((int(cd["exit_ms"][i]), s))
    return {"admitted": adm, "why": why, "open": opens}


def conflict(table: list[dict], q: int, s: str, others: tuple) -> bool:
    row = table[q]
    return any(row[s] & row[o] for o in others)


def era_mask(cd: dict, seg: str) -> np.ndarray:
    lo, hi = C.ERAS[seg]
    return (cd["entry_ms"] >= lo) & (cd["entry_ms"] < hi)


def era_blocks(cd: dict, adm0: np.ndarray, adm1: np.ndarray, seg: str, R: np.ndarray | None = None) -> dict:
    """Per-block (arm 1 - arm 0) sums of net R over admitted CLOSED trades entered in the era, and the era's day count."""
    lo, hi = C.ERAS[seg]
    R = cd["R"] if R is None else R
    m = era_mask(cd, seg) & np.isfinite(R)
    b = C.block_ids(cd["entry_ms"], lo)
    m0, m1 = m & adm0, m & adm1
    u, d, n = C.block_diffs(b[m0], R[m0], b[m1], R[m1])
    days = (min(hi, C.BN_END) - lo) / C.DAY
    return {"blk": u, "d": d, "n": n, "days": days, "n0": int(m0.sum()), "n1": int(m1.sum()), "S0": float(R[m0].sum() / days),
            "S1": float(R[m1].sum() / days)}


def era_block_vec(cd: dict, adm0: np.ndarray, adm1: np.ndarray, seg: str, R: np.ndarray | None = None) -> dict:
    """Every 30-day block of the era (empty ones included): d = (arm 1 - arm 0) net R sums of admitted CLOSED trades entered in
    the block, w = the block's calendar days (the last block may be partial). D = sum(d) / sum(w) = S_1 - S_0 (R per day)."""
    lo, hi = C.ERAS[seg]
    end = min(hi, C.BN_END)
    nb = all_blocks(cd, seg)
    eb = era_blocks(cd, adm0, adm1, seg, R)
    d = np.zeros(nb)
    d[eb["blk"]] = eb["d"]
    w = np.full(nb, float(C.BLOCK_D))
    w[-1] = (end - lo) / C.DAY - C.BLOCK_D * (nb - 1)
    return {**eb, "d_all": d, "w_all": w}


def all_blocks(cd: dict, seg: str) -> int:
    lo, hi = C.ERAS[seg]
    return int(math.ceil((min(hi, C.BN_END) - lo) / C.DAY / C.BLOCK_D))
