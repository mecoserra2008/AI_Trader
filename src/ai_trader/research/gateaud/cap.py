"""AUD-CAP: the pinned H-STOP1 stop-cap rule (src/ai_trader/risk/stop_posterior.py) replayed on the spec A stream.

Stream: WS16 spec A (trend_zoo_ew) on universe L, the trade layer of agent.trend_sleeves.walk (entry |s| >= 0.30 at a 4h
close, exit at the first close with s x side <= 0, stop on 1h bars, gap fills, re-arm rule), net R with the live costs
(trend_sleeves.net_r). The replay differs from trend_sleeves.walk in one thing only: the stop multiple of each entry is
trend_sleeves.stop_k(cap in force at the entry close), where the cap is stop_posterior.compute() on the winners closed
before the latest Monday 00:00 UTC (the pinned weekly schedule). The truth is the same entries walked with a 6-sigma stop.
"""

from __future__ import annotations

import math
from datetime import UTC, datetime

import numpy as np
import polars as pl

from . import common as C

MAE_FLOOR = 0.05


def load_stream(as_of: datetime = C.AS_OF, symbols: list[str] | None = None) -> dict:
    """4h signals / closes / stop sigma (market_frame as of as_of) and 1h paths for universe L."""
    from ai_trader.agent import trend_sleeves as TS
    from ai_trader.research.frame import market_frame
    from ai_trader.storage.lake import Lake

    lk = Lake()
    syms = list(symbols or TS.UNIVERSE_L)
    out = {"symbols": [], "data": {}}
    b1 = lk.read_asof("bars", as_of, symbols=syms, start=datetime(2021, 6, 1, tzinfo=UTC), filters={"venue": "bybit", "price_type": "last", "freq": "1h"})
    by = {k[0]: g for k, g in b1.group_by("symbol")} if b1.height else {}
    for s in syms:
        f4 = market_frame(s, "4h", as_of, funding=False, oi=False, lake=lk)
        if f4.height == 0 or s not in by:
            continue
        sg = TS.signals_from_frame(s, f4, as_of)
        if not sg.warm:
            continue
        out["symbols"].append(s)
        out["data"][s] = {"close_ms": sg.close_ms, "close": sg.close, "sigma": sg.sigma4, "s": sg.s["zoo_ew"], "path": TS._path_from_bars(by[s])}
    return out


class Stepper:
    """trend_sleeves.walk's state machine, advanced close by close, with the stop multiple chosen per entry."""

    def __init__(self, sym: str, d: dict, start_ms: int):
        self.sym, self.d = sym, d
        self.ts, self.o, self.h, self.lo = (np.asarray(d["path"][k]) for k in ("ts", "o", "h", "l"))
        self.close_ms, self.close = np.asarray(d["close_ms"]), np.asarray(d["close"], float)
        self.s = np.nan_to_num(np.asarray(d["s"], float))
        self.sigma = np.asarray(d["sigma"], float)
        self.a = np.r_[np.searchsorted(self.ts, self.close_ms, side="left"), len(self.ts)]
        self.t = int(np.searchsorted(self.close_ms, start_ms, side="left"))
        self.pos, self.entry, self.stop, self.ets, self.ebar, self.esig, self.te, self.k = 0, 0.0, 0.0, 0, 0, 0.0, 0, 0.0
        self.armed, self.stopped_side = True, 0
        self.trades: list[dict] = []

    def _rec(self, x: float, xms: int, why: str, last_bar: int, gap: bool = False) -> None:
        from ai_trader.agent.trend_sleeves import net_r

        lo = self.lo[self.ebar:last_bar + 1] if last_bar >= self.ebar else self.lo[:0]
        hi = self.h[self.ebar:last_bar + 1] if last_bar >= self.ebar else self.h[:0]
        mae = float("nan")
        if len(lo):
            adv = math.log(self.entry / float(np.min(lo))) if self.pos > 0 else math.log(float(np.max(hi)) / self.entry)
            mae = max(0.0, adv) / self.esig
        self.trades.append({"symbol": self.sym, "side": self.pos, "entry_ms": self.ets, "exit_ms": xms, "entry": self.entry, "stop": self.stop,
                            "exit": x, "why": why, "gap": gap, "stop_k": self.k, "sigma": self.esig, "mae_sigma": mae, "t_entry": self.te,
                            "net_r": net_r(self.pos, self.entry, self.stop, x)})

    def advance(self, until_ms: int, k_fn) -> None:
        """Process every close with close_ms < until_ms; k_fn(close_ms) = stop multiple for an entry at that close."""
        n = len(self.close_ms)
        while self.t < n and self.close_ms[self.t] < until_ms:
            t = self.t
            st = self.s[t]
            if self.pos != 0 and st * self.pos <= 0.0:
                self._rec(float(self.close[t]), int(self.close_ms[t]), "signal", int(self.a[t]) - 1)
                self.pos = 0
            if not self.armed and st * self.stopped_side <= 0:
                self.armed = True
            if self.pos == 0 and self.armed and abs(st) >= 0.30 and np.isfinite(self.sigma[t]) and self.sigma[t] > 0:
                side, px = (1 if st > 0 else -1), float(self.close[t])
                self.k = float(k_fn(int(self.close_ms[t])))
                self.pos, self.entry, self.ets, self.ebar, self.esig, self.te = side, px, int(self.close_ms[t]), int(self.a[t]), float(self.sigma[t]), t
                self.stop = px * math.exp(-side * self.k * float(self.sigma[t]))
            if self.pos != 0:
                for i in range(max(int(self.a[t]), self.ebar), int(self.a[t + 1])):
                    if (self.pos > 0 and self.lo[i] <= self.stop) or (self.pos < 0 and self.h[i] >= self.stop):
                        gap = (self.pos > 0 and self.o[i] < self.stop) or (self.pos < 0 and self.o[i] > self.stop)
                        self._rec(float(self.o[i]) if gap else float(self.stop), int(self.ts[i] + C.H1), "stop", i, gap)
                        self.armed, self.stopped_side, self.pos = False, self.pos, 0
                        break
            self.t += 1


def walk_constant(st: dict, k: float, start_ms: int = C.CAP_IS[0], end_ms: int = C.DATA_END) -> pl.DataFrame:
    rows = []
    for s in st["symbols"]:
        sp = Stepper(s, st["data"][s], start_ms)
        sp.advance(end_ms, lambda _t: k)
        rows += sp.trades
    return pl.DataFrame(rows) if rows else pl.DataFrame()


def check_walk_equal(st: dict, k: float = 4.0) -> bool:
    """The stepper with a constant stop reproduces trend_sleeves.walk exactly (entries, exits, prices)."""
    from ai_trader.agent.trend_sleeves import walk

    for s in st["symbols"]:
        d = st["data"][s]
        i0 = int(np.searchsorted(d["close_ms"], C.CAP_IS[0], side="left"))
        sv = np.nan_to_num(np.asarray(d["s"], float)).copy()
        ref = walk(d["close_ms"][i0:], d["close"][i0:], sv[i0:], d["sigma"][i0:], d["path"], stop_k_=k)["trades"]
        sp = Stepper(s, d, C.CAP_IS[0])
        sp.advance(C.DATA_END + 10 * C.DAY, lambda _t: k)
        mine = sp.trades
        if len(ref) != len(mine):
            return False
        for r, m in zip(ref, mine, strict=True):
            if r["entry_ms"] != m["entry_ms"] or r["exit_ms"] != m["exit_ms"] or abs(r["exit"] - m["exit"]) > 1e-9 * abs(r["exit"]) or r["why"] != m["why"]:
                return False
    return True


def replay(st: dict, start_ms: int, end_ms: int) -> dict:
    """The pinned weekly H-STOP1 update fed by the stream it controls. Returns trades, the weekly cap path."""
    from ai_trader.agent.trend_sleeves import stop_k
    from ai_trader.risk import stop_posterior as SP

    steps = {s: Stepper(s, st["data"][s], start_ms) for s in st["symbols"]}
    mons = C.mondays(start_ms, end_ms + 1)
    bounds = list(mons) + [end_ms]
    path = []
    cap = SP.PRIOR_CAP_SIGMA
    seg_lo = start_ms
    for b in bounds:
        k_now = stop_k(cap)
        for sp in steps.values():
            sp.advance(b, lambda _t, kk=k_now: kk)
        if b == end_ms and b not in mons:
            break
        closed = [t for sp in steps.values() for t in sp.trades if t["exit_ms"] < b]
        winners = [{"mae_sigma": t["mae_sigma"], "stop_sigma": t["stop_k"]} for t in closed if t["net_r"] > 0 and np.isfinite(t["mae_sigma"])]
        doc = SP.compute(winners, datetime.fromtimestamp(b / 1000, UTC))
        cap = float(doc["applied_cap_sigma"])
        path.append({"monday_ms": int(b), "n_winners": len(winners), "n_closed": len(closed), "cap": cap, "q90_predictive": float(doc["q90_predictive"]),
                     "near_stop_share": doc["near_stop_share"]})
        seg_lo = b
    trades = [t for sp in steps.values() for t in sp.trades]
    return {"trades": pl.DataFrame(trades) if trades else pl.DataFrame(), "path": path}


def truth_walk(st: dict, trades: pl.DataFrame, k: float = C.CAP_TRUTH_K) -> pl.DataFrame:
    """Each replayed entry walked again with a k-sigma stop and the same signal exit (trade-level counterfactual)."""
    from ai_trader.agent.trend_sleeves import net_r

    out = []
    for r in trades.iter_rows(named=True):
        d = st["data"][r["symbol"]]
        ts, o, h, lo = (np.asarray(d["path"][x]) for x in ("ts", "o", "h", "l"))
        cms = np.asarray(d["close_ms"])
        s = np.nan_to_num(np.asarray(d["s"], float))
        a = np.r_[np.searchsorted(ts, cms, side="left"), len(ts)]
        te, side, e, sig = int(r["t_entry"]), int(r["side"]), float(r["entry"]), float(r["sigma"])
        stop = e * math.exp(-side * k * sig)
        ebar = int(a[te])
        res = None
        for t in range(te, len(cms)):
            if t > te and s[t] * side <= 0:
                res = (float(d["close"][t]), int(cms[t]), "signal", int(a[t]) - 1)
                break
            hit = None
            for i in range(max(int(a[t]), ebar), int(a[t + 1])):
                if (side > 0 and lo[i] <= stop) or (side < 0 and h[i] >= stop):
                    gap = (side > 0 and o[i] < stop) or (side < 0 and o[i] > stop)
                    hit = (float(o[i]) if gap else stop, int(ts[i] + C.H1), "stop", i)
                    break
            if hit:
                res = hit
                break
        if res is None:
            continue
        x, xms, why, last = res
        seg_lo_, seg_hi_ = lo[ebar:last + 1], h[ebar:last + 1]
        if len(seg_lo_) == 0:
            continue
        adv = math.log(e / float(np.min(seg_lo_))) if side > 0 else math.log(float(np.max(seg_hi_)) / e)
        out.append({"symbol": r["symbol"], "entry_ms": int(r["entry_ms"]), "exit6_ms": xms, "why6": why, "mae6_sigma": max(0.0, adv) / sig,
                    "net_r6": net_r(side, e, stop, x)})
    return pl.DataFrame(out) if out else pl.DataFrame()


def statistic(path: list[dict], trades: pl.DataFrame, truth: pl.DataFrame, n_target: int = C.CAP_N) -> dict:
    """Cap at the first Monday with >= n_target winners closed before it (else the last Monday), and the truth q90 of
    MAE / sigma of the 6-sigma winners among the entries made before that Monday."""
    hit = next((p for p in path if p["n_winners"] >= n_target), path[-1] if path else None)
    if hit is None:
        return {"cap": None}
    b = hit["monday_ms"]
    tw = truth.filter((pl.col("entry_ms") < b) & (pl.col("net_r6") > 0)) if truth.height else truth
    q90 = float(np.quantile(tw["mae6_sigma"].to_numpy(), 0.9)) if tw.height >= 10 else float("nan")
    w = trades.filter((pl.col("exit_ms") < b) & (pl.col("net_r") > 0)) if trades.height else trades
    return {"monday": C.iso(b), "n_winners": hit["n_winners"], "reached_target": hit["n_winners"] >= n_target, "cap": hit["cap"],
            "truth_q90": q90, "truth_n": int(tw.height), "gap": q90 - hit["cap"] if np.isfinite(q90) else float("nan"),
            "winners_mae_q90_capped": float(np.quantile(w["mae_sigma"].to_numpy(), 0.9)) if w.height >= 10 else None,
            "drift_per_10_winners": (hit["cap"] - 4.0) / (hit["n_winners"] / 10.0) if hit["n_winners"] else None}


def boot(trades: pl.DataFrame, truth: pl.DataFrame, cut_ms: int, n_target: int, *, n_boot: int = C.N_BOOT, seed: int = C.SEED, mean_block: int = 4) -> dict:
    """Stationary bootstrap of entry weeks (mean block 4 weeks) over the trades entered before cut_ms (the statistic's
    Monday): the cap from the first n_target resampled winners (stop_posterior.compute) and the truth q90 from the
    resampled 6-sigma winners. The feedback of the cap on later stops is not re-simulated (disclosed)."""
    from ai_trader.risk import stop_posterior as SP

    tr = trades.filter(pl.col("entry_ms") < cut_ms).join(truth.select("entry_ms", "symbol", "mae6_sigma", "net_r6"), on=["entry_ms", "symbol"], how="left")
    tr = tr.with_columns((pl.col("entry_ms") // (7 * C.DAY)).alias("wk")).sort("entry_ms")
    weeks = np.sort(tr["wk"].unique().to_numpy())
    by = {int(k[0]): g for k, g in tr.group_by("wk")}
    rng = np.random.default_rng(seed)
    nw = len(weeks)
    caps, gaps = [], []
    bnd = datetime(2026, 1, 5, tzinfo=UTC)
    for _ in range(n_boot):
        seq, i = [], int(rng.integers(nw))
        while len(seq) < nw:
            seq.append(weeks[i])
            i = int(rng.integers(nw)) if rng.random() < 1.0 / mean_block else (i + 1) % nw
        g = pl.concat([by[int(w)] for w in seq])
        win = g.filter(pl.col("net_r") > 0)
        wn = win.head(n_target)
        doc = SP.compute([{"mae_sigma": m, "stop_sigma": k} for m, k in zip(wn["mae_sigma"].to_list(), wn["stop_k"].to_list(), strict=True)], bnd)
        t6 = g.filter(pl.col("net_r6") > 0)["mae6_sigma"].drop_nulls().to_numpy()
        q = float(np.quantile(t6, 0.9)) if len(t6) >= 10 else float("nan")
        caps.append(float(doc["applied_cap_sigma"]))
        gaps.append(q - float(doc["applied_cap_sigma"]))
    caps, gaps = np.asarray(caps), np.asarray(gaps)
    both = (caps < 3.5) & (gaps >= 0.5)
    return {"p": float((1 + np.sum(~both)) / (len(both) + 1)), "p_opp": float((1 + np.sum(both)) / (len(both) + 1)),
            "share_both": float(both.mean()), "cap_q05_q95": [float(np.quantile(caps, 0.05)), float(np.quantile(caps, 0.95))],
            "gap_q05_q95": [float(np.nanquantile(gaps, 0.05)), float(np.nanquantile(gaps, 0.95))], "n_boot": n_boot, "mean_block_weeks": mean_block}
