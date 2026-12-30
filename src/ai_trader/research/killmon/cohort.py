"""D-KILL-COHORT and D-KILL-SEQ (registered 290e05a): kill-rule alternatives and sequential tests on D-KILL-1R's sequences.

    G=".venv/Scripts/python.exe scripts/ops/governor.py run --mb 800 --slots light --threads 1 --name killmon --"
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.killmon.cohort marks
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.killmon.cohort run trend_zoo_ew
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.killmon.cohort run trend_tsmom30
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.killmon.cohort summarise

Sequences: deskfix9.kill.DaySampler, seed 20261231, B 1,000 per (sleeve, m), the same draw loop (and short-draw redraws) as
deskfix9.kill.simulate, so D-KILL-1R's table is rebuilt exactly (premise). For each accepted draw every trade of the drawn
days is kept. Rules (all on the same draw):
  (a) live: trend_sleeves.kill_rules on the first 1,000 closed (exit order) + the 100-step current-count checks (D-KILL-1R);
  (b) entry cohort: mean of the first 100 entered < -0.30 R judged when all have closed; upper_bound < 0 on the first 300 and
      the first 1,000 entered, each judged when all have closed;
  (c) marked: at the 100th / 300th / 1,000th closure every trade entered by then (closed: R; open: its daily mark, shifted by
      (m - mean) x min(1, elapsed / hold)); mean < -0.30 R at the first check, upper_bound < 0 at the other two;
  (d) upper_bound < 0 only, on (b)'s cohorts at 300 and 1,000.
Sequential (D-KILL-SEQ): S(d) = M(d) + 0.05 N(d) at synthetic day ends up to the day the 1,000th trade is entered (M =
marked sum of the entered trades, N = their count); kill at the first S(d) <= -c. Group-sequential: Z_k at the entries of the
250th / 500th / 750th / 1,000th trade, Z = (M / N - 0.10) / CR1 se (entry-day clusters).
"""

from __future__ import annotations

import hashlib
import math
import sys
from datetime import UTC, datetime

import numpy as np
import polars as pl

from . import common as C

ER = C.ROOT / "data" / "research" / "pktaud" / "er_trades.parquet"
ER_SHA256 = "a2e15845e96b07b2b4aab16cddcba0054df1800791aabb7d10c989a41ac769ce"
DKILL1R = C.ROOT / "data" / "research" / "deskfix9" / "dkill1r.json"
MARKS_AS_OF = datetime(2026, 12, 30, tzinfo=UTC)
SLEEVES = ("trend_zoo_ew", "trend_tsmom30")
M0, M1 = 0.10, -0.20
GS_LOOKS = (250, 500, 750, 1000)
KILL_R = -0.30


# ------------------------------------------------------------------------------------------------ data
def er_frame() -> pl.DataFrame:
    sha = hashlib.sha256(ER.read_bytes()).hexdigest()
    if sha != ER_SHA256:
        raise RuntimeError(f"er_trades changed: {sha}")
    return pl.read_parquet(ER)


def sleeve_rows(d: pl.DataFrame, sleeve: str, forward_start_ms: int) -> pl.DataFrame:
    """er_trades rows of the sleeve closed by FORWARD_START, in deskfix9.kill.sleeve_trades' order."""
    return d.filter((pl.col("sleeve") == sleeve) & (pl.col("exit_ms") <= forward_start_ms)).sort(["exit_ms", "entry_ms", "symbol"])


def day_marks(side: int, entry: float, stop: float, entry_ms: int, exit_ms: int, bar_open_ms: np.ndarray, bar_close: np.ndarray, costs: dict) -> np.ndarray:
    """[mark at entry (costs only), mark at each UTC day end strictly before the exit] in net R (trend_sleeves.net_r)."""
    from ai_trader.agent.trend_sleeves import net_r

    out = [net_r(side, entry, stop, entry, "peg", costs)]
    t = (entry_ms // C.DAY_MS + 1) * C.DAY_MS
    while t < exit_ms:
        j = int(np.searchsorted(bar_open_ms, t - C.H1_MS, side="right")) - 1   # last bar closing at or before t
        px = float(bar_close[j]) if j >= 0 else entry
        out.append(net_r(side, entry, stop, px, "peg", costs))
        t += C.DAY_MS
    return np.asarray(out, np.float64)


def build_marks() -> dict:
    """Daily marks of every sleeve trade closed by FORWARD_START (keyed in sleeve_trades order), per symbol lake reads."""
    from ai_trader.agent import trend_sleeves as TS
    from ai_trader.storage.lake import Lake

    d = er_frame()
    fs = int(TS.FORWARD_START.timestamp() * 1000)
    costs = TS._costs()
    lk = Lake()
    out = {}
    for sleeve in SLEEVES:
        x = sleeve_rows(d, sleeve, fs)
        marks: list[np.ndarray] = [None] * x.height  # type: ignore[list-item]
        rows = list(x.with_row_index("i").iter_rows(named=True))
        for sym in sorted({r["symbol"] for r in rows}):
            mine = [r for r in rows if r["symbol"] == sym]
            t0 = datetime.fromtimestamp((min(r["entry_ms"] for r in mine) - 2 * C.DAY_MS) / 1000, UTC)
            b = lk.bars(sym, "1h", MARKS_AS_OF, start=t0).sort("event_ts")
            bo = b["event_ts"].dt.epoch("ms").to_numpy().astype(np.int64)
            bc = b["close"].to_numpy().astype(float)
            for r in mine:
                marks[r["i"]] = day_marks(int(r["side"]), float(r["entry"]), float(r["stop"]), int(r["entry_ms"]), int(r["exit_ms"]), bo, bc, costs)
            del b
        lens = np.array([len(m) for m in marks], np.int64)
        out[sleeve] = {"offsets": np.r_[0, np.cumsum(lens)], "values": np.concatenate(marks), "n": x.height}
        C.log(f"[marks] {sleeve}: {x.height} trades, {int(lens.sum())} marks")
    p = C.guard(C.OUT / "marks.npz")
    np.savez_compressed(p, **{f"{s}_{k}": v for s, o in out.items() for k, v in o.items() if k != "n"})
    return out


def load_marks(sleeve: str) -> tuple[np.ndarray, np.ndarray]:
    z = np.load(C.OUT / "marks.npz")
    return z[f"{sleeve}_offsets"], z[f"{sleeve}_values"]


# ------------------------------------------------------------------------------------------------ one draw
class Draw:
    """All trades of one drawn-day path (synthetic times), with exit / entry orders and marks."""

    def __init__(self, S, days: np.ndarray, m: float | None, offs: np.ndarray, vals: np.ndarray):
        parts = [S.by_day[S.start[d]:S.start[d] + S.cnt[d]] for d in days]
        lens = [len(p) for p in parts]
        self.ix = np.concatenate(parts) if parts else np.zeros(0, np.int64)
        self.syn_day = np.repeat(np.arange(len(days), dtype=np.int64), lens)
        self.ent = self.syn_day * C.DAY_MS + S.tod[self.ix]
        self.hold = S.hold[self.ix]
        self.ext = self.ent + self.hold
        self.delta = (m - S.mean) if m is not None else 0.0
        self.r = S.r[self.ix] + self.delta
        self.exit_order = np.lexsort((self.ent, self.ext))
        self.entry_order = np.lexsort((np.arange(len(self.ix)), self.ent))
        self.offs, self.vals = offs, vals
        self.n = len(self.ix)

    def marks_at(self, sel: np.ndarray, t: int) -> np.ndarray:
        """Marked R at time t of trades `sel` (all entered by t): closed -> R, open -> daily mark + accrued shift."""
        out = self.r[sel].copy()
        op = self.ext[sel] > t
        if op.any():
            s = sel[op]
            j = t // C.DAY_MS - self.syn_day[s]                      # day ends passed since entry
            o0 = self.offs[self.ix[s]]
            ln = self.offs[self.ix[s] + 1] - o0
            j = np.clip(j, 0, ln - 1)
            frac = np.minimum(1.0, (t - self.ent[s]) / np.maximum(self.hold[s], 1))
            out[op] = self.vals[o0 + j] + self.delta * frac
        return out

    def recs(self, sel: np.ndarray, t: int | None = None, marked: bool = False) -> list[dict]:
        rr = self.marks_at(sel, t) if marked else self.r[sel]
        hd = (np.minimum(self.ext[sel], t) - self.ent[sel]) / C.DAY_MS if marked else self.hold[sel] / C.DAY_MS
        return [{"entry_ms": int(e), "exit_ms": int(x), "R": float(r), "hold_days": float(h)} for e, x, r, h in zip(self.ent[sel], self.ext[sel], rr, hd, strict=True)]

    def counts_at(self, t: int) -> tuple[int, int]:
        return int(np.sum(self.ext <= t)), int(np.sum(self.ent <= t))


def evaluate_draw(D: Draw, S, k: int = 1000, dense=(400, 500, 600, 700, 800, 900)) -> dict:
    """Rules (a)-(d) and the sequential statistics on one draw."""
    from ai_trader.agent import trend_sleeves as TS

    out: dict = {}
    xo = D.exit_order[:k]
    seq = [{"entry_ms": int(D.ent[i]), "exit_ms": int(D.ext[i]), "R": float(D.r[i]), "hold_days": float(D.hold[i] / C.DAY_MS)} for i in xo]
    kr = TS.kill_rules(seq)
    ch = {(c["rule"], c["n"]): c for c in kr["checks"]}
    out["a_mean_100"] = bool(ch[("mean_100", TS.KILL_MEAN_N)]["fires"])
    out["a_m100"] = float(ch[("mean_100", TS.KILL_MEAN_N)]["mean"])
    out["a_ub_300"] = bool(ch[("ub95", 300)]["fires"])
    out["a_ub300_val"] = float(ch[("ub95", 300)]["ub95"])
    out["a_ub_1000"] = bool(ch[("ub95", k)]["fires"])
    fired = False
    for n in dense:
        u = TS.upper_bound(seq[:n])["ub"]
        if np.isfinite(u) and u < 0:
            fired = True
            break
    out["a_dense"] = fired
    t_close = {n: int(D.ext[xo[n - 1]]) for n in (100, 300, 1000)}
    out["t_close"] = t_close
    for n, tt in t_close.items():
        out[f"cnt_close_{n}"] = list(D.counts_at(tt))
    # (b) / (d) entry cohorts
    eo = D.entry_order
    tj = {}
    for n in (100, 300, 1000):
        sel = eo[:n]
        tj[n] = int(D.ext[sel].max())
    out["t_entry_judge"] = tj
    for n, tt in tj.items():
        out[f"cnt_entry_{n}"] = list(D.counts_at(tt))
    out["b_mean_100"] = bool(float(D.r[eo[:100]].mean()) < KILL_R)
    out["b_m100"] = float(D.r[eo[:100]].mean())
    for n in (300, 1000):
        u = TS.upper_bound(D.recs(eo[:n]))["ub"]
        out[f"b_ub_{n}"] = bool(np.isfinite(u) and u < 0)
    # (c) marked cohorts at the closure checks
    for n in (100, 300, 1000):
        t = t_close[n]
        sel = np.flatnonzero(D.ent <= t)
        if n == 100:
            mv = D.marks_at(sel, t)
            out["c_m100"] = float(mv.mean())
            out["c_mean_100"] = bool(out["c_m100"] < KILL_R)
            out["c_n_at_100"] = int(len(sel))
        else:
            u = TS.upper_bound(D.recs(sel, t, marked=True))["ub"]
            out[f"c_ub_{n}"] = bool(np.isfinite(u) and u < 0)
    # sequential: day-end path to the entry of the 1,000th trade
    t_h = int(D.ent[eo[min(999, D.n - 1)]])
    d_h = int(t_h // C.DAY_MS) + 1
    out["seq_S"] = seq_path(D, d_h)
    out["seq_d_h"] = d_h
    out["gs_Z"] = [gs_z(D, int(D.ent[eo[n - 1]])) if D.n >= n else float("nan") for n in GS_LOOKS]
    out["gs_t"] = [int(D.ent[eo[n - 1]]) if D.n >= n else -1 for n in GS_LOOKS]
    return out


def seq_path(D: Draw, d_h: int) -> np.ndarray:
    """S(d) = M(d) + 0.05 N(d) at day ends d = 1..d_h (float32)."""
    T = np.arange(1, d_h + 1, dtype=np.int64) * C.DAY_MS
    M = np.zeros(d_h)
    N = np.zeros(d_h)
    keep = np.flatnonzero(D.ent < T[-1])
    e_d = D.ent[keep] // C.DAY_MS + 1                       # first day end (1-based index) after entry
    x_d = -(-D.ext[keep] // C.DAY_MS)                        # first day end at or after the exit
    np.add.at(N, np.clip(e_d - 1, 0, d_h - 1), 1.0)
    N = np.cumsum(N)
    closed_add = np.zeros(d_h + 1)
    ok = x_d <= d_h
    np.add.at(closed_add, x_d[ok] - 1, D.r[keep][ok])
    M += np.cumsum(closed_add)[:d_h]
    # open periods: day ends e_d .. x_d - 1
    for i_loc, i in enumerate(keep):
        a, b = int(e_d[i_loc]), int(min(x_d[i_loc] - 1, d_h))
        if b < a:
            continue
        dd = np.arange(a, b + 1)
        j = dd - (D.ent[i] // C.DAY_MS)                      # day ends passed since entry (>= 1)
        o0 = D.offs[D.ix[i]]
        ln = D.offs[D.ix[i] + 1] - o0
        j = np.clip(j, 0, ln - 1)
        frac = np.minimum(1.0, (dd * C.DAY_MS - D.ent[i]) / max(int(D.hold[i]), 1))
        M[a - 1:b] += D.vals[o0 + j] + D.delta * frac
    return (M - 0.5 * (M0 + M1) * N).astype(np.float32)


def gs_z(D: Draw, t: int) -> float:
    sel = np.flatnonzero(D.ent <= t)
    x = D.marks_at(sel, t)
    n = len(x)
    if n < 3:
        return float("nan")
    xb = float(x.mean())
    _, inv = np.unique(D.syn_day[sel], return_inverse=True)
    g = np.bincount(inv, weights=x - xb)
    G = len(g)
    se = math.sqrt(float(np.sum(g**2)) * G / max(G - 1, 1)) / n
    return (xb - M0) / se if se > 0 else float("nan")


# ------------------------------------------------------------------------------------------------ run
def run_sleeve(sleeve: str, n_seq: int | None = None, seed: int | None = None) -> dict:
    from ai_trader.agent import trend_sleeves as TS
    from ai_trader.research.deskfix9 import kill as K

    d = er_frame()
    fs = int(TS.FORWARD_START.timestamp() * 1000)
    trades = K.sleeve_trades(d, sleeve, fs)
    S = K.DaySampler(trades, TS.MIN_BLOCK_DAYS)
    offs, vals = load_marks(sleeve)
    if len(offs) - 1 != len(trades):
        raise RuntimeError("marks do not match the sleeve's trades")
    n_seq, seed, k = n_seq or K.B_SEQ, seed if seed is not None else K.SEED, K.SEQ_N
    n_days = int(math.ceil(1.6 * k / S.rate)) + 30
    keys = [("m_" + f"{m:+.2f}", m) for m in K.SHIFTS] + [("unshifted", None)]
    res = {"sleeve": sleeve, "block_days": S.block, "rate": S.rate, "n_days_drawn": n_days, "n_seq": n_seq, "hist_mean": S.mean, "m": {}}
    paths = {}
    for j, (lab, m) in enumerate(keys):
        rng = np.random.default_rng([seed, j])
        rows, short = [], 0
        while len(rows) < n_seq:
            need = n_seq - len(rows)
            draws = S.day_draws(n_days, need, rng)
            for days in draws:
                if S.sequence(days, m, k) is None:
                    short += 1
                    continue
                D = Draw(S, days, m, offs, vals)
                rows.append(evaluate_draw(D, S, k))
        C.log(f"[{sleeve}] {lab}: {len(rows)} sequences ({short} short)")
        paths[lab] = [r.pop("seq_S") for r in rows]
        res["m"][lab] = {"shift": m, "short_draws": short, "rows": rows}
    np.savez_compressed(C.guard(C.OUT / f"seqpaths_{sleeve}.npz"), **{lab: np.concatenate(v) for lab, v in paths.items()},
                        **{f"{lab}_len": np.array([len(x) for x in v]) for lab, v in paths.items()})
    C.save(f"cohort_rows_{sleeve}.json", res)
    return res


# ------------------------------------------------------------------------------------------------ summaries
def _q(a) -> float | None:
    a = [x for x in a if x is not None and np.isfinite(x)]
    return float(np.median(a)) if a else None


def rule_table(rows: list[dict]) -> dict:
    """Per rule: P(kill by its 300 / 1,000 check), P(kill with <= 300 / 1,000 entered), medians to a kill."""
    out = {}
    B = len(rows)
    for rule in ("a", "b", "c", "d"):
        fire_t, fired300, fired1000, cl_at, en_at = [], [], [], [], []
        for r in rows:
            if rule == "a":
                ev = [("m100", r["a_mean_100"], _t(r["t_close"], 100)), ("ub300", r["a_ub_300"], _t(r["t_close"], 300)), ("ub1000", r["a_ub_1000"], _t(r["t_close"], 1000))]
            elif rule == "b":
                ev = [("m100", r["b_mean_100"], _t(r["t_entry_judge"], 100)), ("ub300", r["b_ub_300"], _t(r["t_entry_judge"], 300)),
                      ("ub1000", r["b_ub_1000"], _t(r["t_entry_judge"], 1000))]
            elif rule == "c":
                ev = [("m100", r["c_mean_100"], _t(r["t_close"], 100)), ("ub300", r["c_ub_300"], _t(r["t_close"], 300)), ("ub1000", r["c_ub_1000"], _t(r["t_close"], 1000))]
            else:
                ev = [("ub300", r["b_ub_300"], _t(r["t_entry_judge"], 300)), ("ub1000", r["b_ub_1000"], _t(r["t_entry_judge"], 1000))]
            f300 = any(f for nm, f, _ in ev if nm in ("m100", "ub300"))
            f1000 = any(f for _, f, _ in ev)
            ts = [t for _, f, t in ev if f]
            fired300.append(f300)
            fired1000.append(f1000)
            fire_t.append(min(ts) if ts else None)
            if ts:
                nm0 = [nm for nm, f, tt in ev if f and tt == min(ts)][0]
                src = "cnt_entry" if rule in ("b", "d") else "cnt_close"
                cnt = r[f"{src}_{nm0[-3:] if nm0 != 'ub1000' else '1000'}"] if nm0 != "m100" else r[f"{src}_100"]
                cl_at.append(cnt[0])
                en_at.append(cnt[1])
            else:
                cl_at.append(None)
                en_at.append(None)
        out[rule] = {"P_kill_by_300_check": float(np.mean(fired300)), "P_kill_by_1000_check": float(np.mean(fired1000)),
                     "P_no_kill_by_1000_check": float(1 - np.mean(fired1000)), "fire_times": fire_t, "B": B,
                     "P_kill_with_le300_entered": float(np.mean([e is not None and e <= 300 for e in en_at])),
                     "P_kill_with_le1000_entered": float(np.mean([e is not None and e <= 1000 for e in en_at])),
                     "median_closed_at_kill": _q(cl_at), "median_entered_at_kill": _q(en_at)}
    return out


def _t(d: dict, n: int) -> int:
    return int(d[str(n)] if str(n) in d else d[n])


def summarise() -> dict:
    """D-KILL-1R reproduction, the rule table with entered / closed counts and days to a kill, SPRT and group-sequential OC."""
    import json

    ref = json.loads(DKILL1R.read_text(encoding="utf-8"))
    out = {"id": ["D-KILL-COHORT", "D-KILL-SEQ"], "premise": {}, "cohort": {}, "seq": {}}
    allok = True
    for sleeve in SLEEVES:
        res = C.load(f"cohort_rows_{sleeve}.json")
        z = np.load(C.OUT / f"seqpaths_{sleeve}.npz")
        trades_ent = {}
        prem = {}
        coh = {}
        for lab, v in res["m"].items():
            rows = v["rows"]
            a = {kk: np.array([r[kk] for r in rows]) for kk in ("a_mean_100", "a_ub_300", "a_ub_1000", "a_dense")}
            by300 = a["a_mean_100"] | a["a_ub_300"]
            by1000 = by300 | a["a_ub_1000"]
            mine = {"P_mean_100": float(a["a_mean_100"].mean()), "P_ub95_300": float(a["a_ub_300"].mean()), "P_ub95_1000": float(a["a_ub_1000"].mean()),
                    "P_killed_by_300": float(by300.mean()), "P_killed_by_1000_checkpoints": float(by1000.mean()),
                    "P_killed_by_1000_with_100_step_checks": float((by1000 | a["a_dense"]).mean()), "short_draws": v["short_draws"]}
            theirs = ref["sim"][sleeve][lab]
            diff = {kk: abs(mine[kk] - theirs[kk]) for kk in mine}
            ok = max(diff.values()) < 1e-12
            allok &= ok
            prem[lab] = {"mine": mine, "dkill1r": {kk: theirs[kk] for kk in mine}, "max_abs_diff": max(diff.values()), "ok": ok}
            tab = rule_table(rows)
            # entered / closed counts at the kill time need the draw; recorded via the times and the per-row cohort facts
            for rule, t in tab.items():
                ft = t.pop("fire_times")
                days = [x / C.DAY_MS for x in ft if x is not None]
                t["median_days_to_kill"] = _q(days)
                t["P_kill_within_181_days"] = float(np.mean([x is not None and x <= 181 * C.DAY_MS for x in ft]))
                t["P_kill_within_365_days"] = float(np.mean([x is not None and x <= 365 * C.DAY_MS for x in ft]))
                t["mc_se_max"] = math.sqrt(0.25 / len(rows))
            coh[lab] = tab
            trades_ent[lab] = None
        out["premise"][sleeve] = prem
        out["cohort"][sleeve] = coh
        out["seq"][sleeve] = seq_oc(res, z)
    out["premise_all_ok"] = bool(allok)
    C.save("D-KILL-COHORT_SEQ.json", out)
    return out


def _paths(z, lab: str) -> list[np.ndarray]:
    ln = z[f"{lab}_len"]
    v = z[lab]
    o = np.r_[0, np.cumsum(ln)]
    return [v[o[i]:o[i + 1]] for i in range(len(ln))]


def sprt_c(paths: list[np.ndarray], alpha: float = 0.10) -> float:
    """c with P(min_d S(d) <= -c) = alpha over the calibration paths (the (1 - alpha) quantile of max(-S))."""
    mx = np.array([float(np.max(-p)) for p in paths])
    return float(np.quantile(mx, 1 - alpha))


def sprt_oc(paths: list[np.ndarray], c: float) -> dict:
    first = []
    for p in paths:
        hit = np.flatnonzero(p <= -c)
        first.append(int(hit[0]) + 1 if len(hit) else None)
    k = [f for f in first if f is not None]
    return {"P_kill": float(np.mean([f is not None for f in first])), "median_days_to_kill": _q(k),
            "P_kill_within_181_days": float(np.mean([f is not None and f <= 181 for f in first])),
            "P_kill_within_365_days": float(np.mean([f is not None and f <= 365 for f in first]))}


def gs_b(Z: np.ndarray, alpha: float = 0.10) -> float:
    """b with P(any_k Z_k < -b sqrt(K / k)) = alpha on the calibration rows (bisection)."""
    K = Z.shape[1]
    w = np.sqrt(K / np.arange(1, K + 1))

    def p(b):
        return float(np.mean(np.any(Z < -b * w, axis=1)))

    lo, hi = 0.0, 10.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if p(mid) > alpha:
            lo = mid
        else:
            hi = mid
    return hi


def gs_normal_b(alpha: float = 0.10, K: int = 4, n: int = 400_000, seed: int = 20261234) -> float:
    """Normal-theory O'Brien-Fleming constant for K equally spaced looks (Brownian motion Monte Carlo)."""
    rng = np.random.default_rng(seed)
    inc = rng.standard_normal((n, K))
    Zk = np.cumsum(inc, axis=1) / np.sqrt(np.arange(1, K + 1))
    return gs_b(Zk, alpha)


def gs_oc(Z: np.ndarray, T: np.ndarray, b: float) -> dict:
    K = Z.shape[1]
    w = np.sqrt(K / np.arange(1, K + 1))
    hit = Z < -b * w
    anyh = hit.any(axis=1)
    first = np.where(anyh, hit.argmax(axis=1), -1)
    days = [T[i, f] / C.DAY_MS for i, f in enumerate(first) if f >= 0]
    return {"P_kill": float(anyh.mean()), "P_kill_by_look": [float(hit[:, : j + 1].any(axis=1).mean()) for j in range(K)],
            "median_days_to_kill": _q(days), "P_kill_within_181_days": float(np.mean([d <= 181 for d in days])) * float(anyh.mean()) if days else 0.0}


def seq_oc(res: dict, z) -> dict:
    labs = list(res["m"])
    cal = _paths(z, "m_+0.10")
    c = sprt_c(cal)
    c_odd = sprt_c(cal[1::2])
    Zc = np.array([r["gs_Z"] for r in res["m"]["m_+0.10"]["rows"]], float)
    Zc = np.where(np.isfinite(Zc), Zc, np.inf)
    b = gs_b(Zc)
    bn = gs_normal_b()
    out = {"sprt_c": c, "sprt_c_odd": c_odd, "gs_b_sim": b, "gs_b_normal": bn, "by_m": {}}
    for lab in labs:
        P = _paths(z, lab)
        rows = res["m"][lab]["rows"]
        Z = np.array([r["gs_Z"] for r in rows], float)
        Z = np.where(np.isfinite(Z), Z, np.inf)
        T = np.array([r["gs_t"] for r in rows], float)
        out["by_m"][lab] = {"sprt": sprt_oc(P, c), "sprt_honest_even": sprt_oc(P[0::2], c_odd), "gs_sim_b": gs_oc(Z, T, b), "gs_normal_b": gs_oc(Z, T, bn),
                            "median_horizon_days": _q([r["seq_d_h"] for r in rows])}
    return out


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "marks":
        build_marks()
    elif cmd == "run":
        run_sleeve(sys.argv[2], n_seq=int(sys.argv[3]) if len(sys.argv) > 3 else None)
    elif cmd == "summarise":
        r = summarise()
        print("premise all ok:", r["premise_all_ok"])
