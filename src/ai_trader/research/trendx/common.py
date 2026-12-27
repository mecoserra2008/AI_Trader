"""TRENDX common layer: frames, spec A / B signals, the trade layer with an entry mask, net R and the daily marked path,
book statistics (registered: research/hypotheses_pending/TRENDX.yaml, commit 4f75458).

Trade layer (agent.trend_sleeves / xta.walk_next_open semantics): decision at the close of bar t; entry when flat, armed,
allowed (eligibility / membership mask at t) and |s_t| >= theta, side sign(s_t), fill at the open of t+1 with the stop
stop_k x sigma_t from the fill; the stop triggers on the bar's high / low (gap -> fill at the open, never on the fill
bar); exit pending to the next open at the first close with s x side <= 0; after a stop re-armed once s x stopped_side
<= 0. Fixed risk: den = |entry - stop| + entry (c_in + c_out at the decision bar).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "data" / "research" / "trendx"
DAY = 86_400_000
H4 = 14_400_000
SEED = 20261227
REPS, BLOCK = 4000, 20.0
THETA, STOP_K = 0.30, 4.0
C_IN = (2.0 + 1.3) / 1e4                  # maker + peg slip (risk.yaml paper_entry)
TAKER, SLIP = 5.5 / 1e4, 2.0 / 1e4        # exit: taker + max(slip, half-spread)
HS_A, HS_B = 6.21, -0.309                 # TRX C half-spread model (bp): 0.5 exp(a + b ln T24)
STRESS_TIERS = ((100e6, 10e-4), (20e6, 25e-4), (0.0, 60e-4))   # live_small stop slip by T24
IS0 = int(datetime(2022, 1, 1, tzinfo=UTC).timestamp() * 1000) // DAY
CUT = int(datetime(2026, 7, 1, tzinfo=UTC).timestamp() * 1000) // DAY
END = int(datetime(2026, 12, 17, tzinfo=UTC).timestamp() * 1000) // DAY       # last book day (inclusive)
D0 = int(datetime(2020, 1, 1, tzinfo=UTC).timestamp() * 1000) // DAY          # day-array origin
ND = END - D0 + 1
COINS6 = ("BTCUSDT", "ETHUSDT", "AVAXUSDT", "SOLUSDT", "ENAUSDT", "SUIUSDT")
SESSION8 = ("BTCUSDT", "ETHUSDT", "SOLUSDT", "ADAUSDT", "AVAXUSDT", "LINKUSDT", "XRPUSDT", "DOGEUSDT")
DESK10 = SESSION8 + ("ENAUSDT", "SUIUSDT")
N_TRIALS, N_TRIALS_WIDE = 876, 3868


def refuse_spy(syms) -> list[str]:
    bad = [s for s in syms if "SPY" in str(s).upper()]
    if bad:
        raise ValueError(f"SPY / SPYUSDT is never used: {bad}")
    return list(syms)


def half_spread(t24: np.ndarray) -> np.ndarray:
    t = np.maximum(np.nan_to_num(np.asarray(t24, float), nan=1.0), 1.0)
    return 0.5 * np.exp(HS_A + HS_B * np.log(t)) * 1e-4


def exit_cost(t24: np.ndarray, stress: bool = False) -> np.ndarray:
    """One-way exit cost fraction per bar: taker + max(slip, half-spread(T24)); stress = live stop-slip tiers."""
    base = TAKER + np.maximum(SLIP, half_spread(t24))
    if not stress:
        return base
    t = np.nan_to_num(np.asarray(t24, float), nan=0.0)
    tier = np.where(t >= STRESS_TIERS[0][0], STRESS_TIERS[0][1], np.where(t >= STRESS_TIERS[1][0], STRESS_TIERS[1][1], STRESS_TIERS[2][1]))
    return TAKER + np.maximum(base - TAKER, tier)


# ============================================================================ frames and signals
def frame(ts_ms: np.ndarray, cts_ms: np.ndarray, o, h, lo, c, turnover) -> pl.DataFrame:
    """Zoo frame (enrich_bars + add_robust_vol without a symbol: robust_bc stop sigma), the XTA convention."""
    from ai_trader.research.frame import add_robust_vol, enrich_bars

    o, h, lo, c = (np.asarray(x, float) for x in (o, h, lo, c))
    h = np.maximum.reduce([h, o, c])
    lo = np.minimum.reduce([lo, o, c])
    d = pl.DataFrame({"event_ts": pl.Series(np.asarray(ts_ms, np.int64)).cast(pl.Datetime("ms")).dt.replace_time_zone("UTC"),
                      "close_ts": pl.Series(np.asarray(cts_ms, np.int64)).cast(pl.Datetime("ms")).dt.replace_time_zone("UTC"),
                      "open": o, "high": h, "low": lo, "close": c, "volume": np.zeros(len(c)), "turnover": np.asarray(turnover, float)})
    d = d.with_columns(pl.col("close_ts").alias("known_ts"))
    return add_robust_vol(enrich_bars(d))


def signals(f: pl.DataFrame, bpd: int) -> dict[str, np.ndarray]:
    """Spec A (zoo_ew) and spec B (tsmom_30d) on the full history, zeroed before the zoo is warm (lookback_bars(bpd))."""
    from ai_trader.strategies.trend_zoo import ensemble, lookback_bars, zoo

    z = zoo(bpd)
    a = ensemble(f, bpd, z).to_numpy().astype(float)
    b = z["tsmom_30d"](f).to_numpy().astype(float)
    lb = min(len(a), lookback_bars(bpd))
    a[:lb] = 0.0
    b[:lb] = 0.0
    sig = f["sigma_risk_next"].cast(pl.Float64).fill_null(float("nan")).to_numpy().astype(float)
    return {"zoo_ew": np.nan_to_num(a), "tsmom_30d": np.nan_to_num(b), "sigma": sig, "warm_from": lb}


# ============================================================================ trade layer
@dataclass
class Trade:
    side: int
    ei: int          # fill bar (fill at o[ei])
    xi: int          # exit bar
    entry: float
    stop: float
    exit: float
    why: str         # signal | stop | delist | open
    di: int          # decision bar (ei - 1)


def walk(o, h, lo, s, sigma, allow=None, *, theta: float = THETA, stop_k: float = STOP_K, forced_last: bool = False) -> list[Trade]:
    """Spec A / B trade layer on one instrument (lists for speed). `allow[t]`: entries may be decided at close t.
    `forced_last`: the instrument stops trading after its last bar (delisted): an open position closes at the last close.
    The open position at the end (if not forced) is returned with why='open' (marked, no exit cost)."""
    n = len(o)
    o, h, lo, s, sigma = (list(map(float, x)) for x in (o, h, lo, s, sigma))
    al = [True] * n if allow is None else list(map(bool, allow))
    out: list[Trade] = []
    pos, entry, stop, ei, di = 0, 0.0, 0.0, -1, -1
    armed, stopped_side = True, 0
    pend_exit, pend_side, pend_sig, pend_di = False, 0, 0.0, -1
    for t in range(n):
        if pend_exit and pos != 0:
            out.append(Trade(pos, ei, t, entry, stop, o[t], "signal", di))
            pos = 0
        pend_exit = False
        if pend_side != 0:
            pos, entry, ei, di = pend_side, o[t], t, pend_di
            stop = entry * math.exp(-pos * stop_k * pend_sig)
            pend_side = 0
        if pos != 0:
            if (pos > 0 and lo[t] <= stop) or (pos < 0 and h[t] >= stop):
                gap = t > ei and ((pos > 0 and o[t] < stop) or (pos < 0 and o[t] > stop))
                out.append(Trade(pos, ei, t, entry, stop, o[t] if gap else stop, "stop", di))
                armed, stopped_side, pos = False, pos, 0
        st = s[t]
        flat = pos == 0
        if pos != 0 and st * pos <= 0.0:
            pend_exit, flat = True, True
        if not armed and st * stopped_side <= 0:
            armed = True
        if t < n - 1 and flat and armed and al[t] and abs(st) >= theta and sigma[t] == sigma[t] and sigma[t] > 0:
            pend_side, pend_sig, pend_di = (1 if st > 0 else -1), sigma[t], t
    if pos != 0:      # still open after the last bar (a pending exit has no next open to fill at)
        out.append(Trade(pos, ei, n - 1, entry, stop, float("nan"), "delist" if forced_last else "open", di))
    return out


@dataclass
class Inst:
    """One instrument's arrays for P&L: bar book days (int days since epoch), OHLC, fund per bar, exit cost per bar."""
    sym: str
    bday: np.ndarray
    o: np.ndarray
    c: np.ndarray
    fund: np.ndarray
    cout: np.ndarray        # exit cost fraction if exiting at this bar (T24 known before the bar)
    cout_stress: np.ndarray


def trade_pnl(inst: Inst, trades: list[Trade], weights, book: np.ndarray | None = None, *, stress: bool = False, cost_mult: float = 1.0,
              funding: bool = True, rows: list | None = None, tag: str = "") -> None:
    """Add w x the daily marked net R of each trade to `book` (index = day - D0) and append per-trade rows to `rows`.
    Closed trades (signal / stop / delist) pay the exit cost at the exit bar; open trades are marked at the last close."""
    c, _o, fund = inst.c, inst.o, inst.fund
    co = inst.cout_stress if stress else inst.cout
    for k, tr in enumerate(trades):
        w = float(weights[k]) if np.ndim(weights) else float(weights)
        side, ei, xi, e, stp = tr.side, tr.ei, tr.xi, tr.entry, tr.stop
        closed = tr.why != "open"
        x = tr.exit if tr.why in ("signal", "stop") else float(c[xi])
        cin = C_IN * cost_mult
        cdec = inst.cout[max(tr.di, 0)] * cost_mult              # the engine's budgeted exit cost at decision
        cx = co[xi] * cost_mult if closed else 0.0
        den = abs(e - stp) + e * (cin + cdec)
        if not (den > 0) or not np.isfinite(x):
            continue
        idx = np.arange(ei, xi + 1)
        px = c[idx].astype(float).copy()
        px[-1] = x
        prev = np.r_[e, px[:-1]]
        v = side * (px - prev) / den
        v[0] -= cin * e / den
        v[-1] -= cx * x / den
        f_tot = 0.0
        if funding and xi > ei:
            fb = np.arange(ei, xi)
            fv = side * fund[fb] * c[fb] / den
            f_tot = float(fv.sum())
            if book is not None:
                _add(book, inst.bday[fb] - D0, -w * fv)
        if book is not None:
            _add(book, inst.bday[idx] - D0, w * v)
        if rows is not None and closed:
            R = float(v.sum() - f_tot)
            rows.append((tag, inst.sym, side, int(inst.bday[ei]), int(inst.bday[xi]), tr.why, R, float(side * (x - e) / abs(e - stp)), w))


def _add(book: np.ndarray, ix: np.ndarray, v: np.ndarray) -> None:
    """Accumulate into the day array; days outside D0 .. END (data past the last book day) are dropped."""
    ok = (ix >= 0) & (ix < len(book))
    np.add.at(book, ix[ok], v[ok])


TRADE_COLS = ("tag", "sym", "side", "entry_day", "exit_day", "why", "R", "R_gross", "w")


def trades_df(rows: list) -> pl.DataFrame:
    return pl.DataFrame(rows, schema=list(zip(TRADE_COLS, (pl.Utf8, pl.Utf8, pl.Int8, pl.Int32, pl.Int32, pl.Utf8, pl.Float64, pl.Float64, pl.Float64))), orient="row")


# ============================================================================ statistics
def seg(book: np.ndarray, lo: int, hi: int) -> np.ndarray:
    """Book days lo .. hi inclusive (absolute day numbers)."""
    return np.asarray(book[lo - D0: hi - D0 + 1], float)


def compare(a: np.ndarray, b: np.ndarray, is0: int = IS0, cut: int = CUT, end: int = END, seed: int = SEED) -> dict:
    """Paired Sharpe comparison per segment (volmon.sizing conventions) + NW t of the daily difference."""
    from ai_trader.research.volmon import sizing as Z

    out = {}
    for name, (lo, hi) in (("llm_in_sample", (is0, cut - 1)), ("clean_holdout", (cut, end))):
        x, y = seg(a, lo, hi), seg(b, lo, hi)
        idx = Z.sb_indices(len(x), REPS, BLOCK, seed)
        d = Z.paired(x, y, Z.sharpe, idx)
        d["nw_t_diff"] = Z.nw_t(x - y)
        d["corr"] = float(np.corrcoef(x, y)[0, 1]) if x.std() > 0 and y.std() > 0 else float("nan")
        out[name] = {"alt": Z.summary(x), "base": Z.summary(y), "diff": d}
    out["verdict"] = Z.verdict_3a(out["llm_in_sample"]["diff"], out["clean_holdout"]["diff"])
    out["strict"] = strict(out)
    return out


def strict(cmp: dict) -> str:
    i, h = cmp["llm_in_sample"]["diff"], cmp["clean_holdout"]["diff"]
    if i["diff"] > 0 and i["p_le0"] < 0.05 and h["diff"] > 0 and h["p_le0"] < 0.05:
        return "supports"
    if i["diff"] < 0 and i["p_ge0"] < 0.05 and h["diff"] < 0 and h["p_ge0"] < 0.05:
        return "contradicts"
    return "inconclusive"


def summ(book: np.ndarray, is0: int = IS0, cut: int = CUT, end: int = END) -> dict:
    from ai_trader.research.volmon import sizing as Z

    return {"llm_in_sample": Z.summary(seg(book, is0, cut - 1)), "clean_holdout": Z.summary(seg(book, cut, end))}


def sharpe_seg(book: np.ndarray, lo: int, hi: int) -> float:
    x = seg(book, lo, hi)
    s = x.std(ddof=1)
    return float(x.mean() / s * math.sqrt(365)) if s > 0 else float("nan")


def dsr(sr_ann: float, n_obs: int, var_sr_ann: float, n_trials: int, skew: float = 0.0, kurt: float = 3.0, ppy: float = 365.0) -> dict:
    """Deflated Sharpe (Bailey & Lopez de Prado 2014) on per-period Sharpe; var_sr_ann = cross-trial variance of annual SR."""
    from scipy.stats import norm

    sr = sr_ann / math.sqrt(ppy)
    v = var_sr_ann / ppy
    g = 0.5772156649
    sr0 = math.sqrt(max(v, 1e-12)) * ((1 - g) * norm.ppf(1 - 1.0 / n_trials) + g * norm.ppf(1 - 1.0 / (n_trials * math.e)))
    z = (sr - sr0) * math.sqrt(n_obs - 1) / math.sqrt(max(1 - skew * sr + (kurt - 1) / 4 * sr ** 2, 1e-12))
    return {"dsr": float(norm.cdf(z)), "sr0_ann": float(sr0 * math.sqrt(ppy)), "n_trials": n_trials}


def binom_sf(k: int, n: int, p: float) -> float:
    from scipy.stats import binom

    return float(binom.sf(k - 1, n, p)) if n > 0 else float("nan")


def t_one_sided(x: np.ndarray) -> tuple[float, float]:
    from scipy.stats import t as tdist

    x = np.asarray(x, float)
    n = len(x)
    if n < 3 or x.std(ddof=1) == 0:
        return float("nan"), float("nan")
    t = x.mean() / (x.std(ddof=1) / math.sqrt(n))
    return float(t), float(tdist.sf(t, n - 1))
