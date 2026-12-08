"""TSX merger-arbitrage regime model for s = log(P_SPCX / P_TSLA).

Structure (as reported: an all-stock deal in which SpaceX would acquire Tesla, Tesla holders receiving R SpaceX shares per
Tesla share; Tesla's committee sought a 20-30 % premium over Tesla's standalone value):

    deal state        TSLA = R x SPCX            ->  s_deal = -log R = s_sa - log(1 + pi)
    no-deal state     TSLA = TSLA_sa             ->  s_sa (standalone log ratio)
    expected (log)    E[s] = p s_deal + (1 - p) s_sa = s_sa - p log(1 + pi)

TSLA is the target and receives the premium, so the deal anchor pulls the spread DOWN (TSLA rich vs SPCX). Termination
(p -> 0) moves the spread UP by p_pre x log(1 + pi); a revival moves it down again. The acquirer's dilution (SPCX holders
pay the premium) also pushes SPCX down while p > 0, and is already inside s_deal (the deal state fixes the ratio).

Identification of p (market-implied):
  1. termination jump: p_pre = dS_abn / log(1 + pi), dS_abn = abnormal spread move around the 2026-12-07 14:09 UTC filing,
     net of the market factor (QQQ perp) times the pre-talks factor-beta difference.
  2. event path: dp_e = -dS_abn,e / log(1 + pi) at each news event, cumulated.
  3. continuous (noisy) path: p_t = (s_sa,t - s_t) / log(1 + pi), s_sa,t = s_ref + (b_S - b_T)(q_t - q_ref); its error grows
     with sqrt(time) x the spread's idiosyncratic vol, so it is shown with a band and never used as a signal.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

# Event clock (UTC). Sources in research/reports/tsx_2026-12-08.md. `precise` = the minute is known from the source.
EVENTS = [
    ("2026-06-12 13:30", "SPCX IPO on Nasdaq at $135 (perp listed 06-15)", False),
    ("2026-06-26 21:00", "Nasdaq announces SPCX joins the Nasdaq-100 on 07-07", False),
    ("2026-07-07 13:30", "SPCX enters the Nasdaq-100", True),
    ("2026-08-06 13:30", "first lockup release (up to 911.5 M shares, after SpaceX's first earnings)", False),
    ("2026-08-20 13:30", "lockup release (up to 319 M)", False),
    ("2026-09-09 13:30", "lockup release (up to 319 M)", False),
    ("2026-09-10 13:30", "lockup release (59 M, affiliates)", False),
    ("2026-09-24 13:30", "lockup release (up to 328 M)", False),
    ("2026-10-09 13:30", "lockup release (up to 328 M)", False),
    ("2026-10-20 20:30", "SpaceX Q3 call: Musk confirms special committees exploring a Tesla merger", False),
    ("2026-10-21 20:05", "Tesla Q3 earnings (after the close)", False),
    ("2026-10-24 13:30", "lockup release (up to 328 M) and post-Q3 release (up to 1.3 B)", False),
    ("2026-11-29 12:00", "WSJ: talks move closer to a deal, ~20 %+ premium needed", False),
    ("2026-12-03 15:00", "Tesla annual meeting: chair says no deal yet (TSLA -3 %); CNBC: deal targeted by Christmas", False),
    ("2026-12-07 11:45", "talks terminated over valuation (perps reprice at 11:45 UTC = 06:45 ET; the 8-K / press time is reported as 06:09 PT)", True),
    ("2026-12-08 21:00", "last 180-day lockup ends after the close (up to 797.6 M shares)", False),
]
TERMINATION = pd.Timestamp("2026-12-07 11:45", tz="UTC")   # first repricing minute in the perps (TSLA -11 % in one minute)
PREMIUMS = (0.20, 0.25, 0.30)


def factor_betas(p: pd.DataFrame, start: str, end: str, freq: str = "1h") -> dict:
    """OLS betas of SPCX and TSLA perp log returns on the QQQ perp's, 24/7 bars resampled to `freq`."""
    q = p.loc[start:end, ["lnls", "lnlt", "q_c"]].copy()
    q["lq"] = np.log(q.q_c)
    r = q[["lnls", "lnlt", "lq"]].resample(freq).last().diff().dropna()
    out = {"n": len(r), "freq": freq, "start": start, "end": end}
    for k in ("lnls", "lnlt"):
        X = np.column_stack([np.ones(len(r)), r.lq.to_numpy()])
        b = np.linalg.lstsq(X, r[k].to_numpy(), rcond=None)[0]
        e = r[k].to_numpy() - X @ b
        out[f"beta_{k[-1]}"] = float(b[1])
        out[f"idio_sd_{k[-1]}"] = float(e.std(ddof=2))
    rs = (r.lnls - r.lnlt).to_numpy()
    X = np.column_stack([np.ones(len(r)), r.lq.to_numpy()])
    b = np.linalg.lstsq(X, rs, rcond=None)[0]
    out["beta_spread"] = float(b[1])
    out["idio_sd_spread"] = float((rs - X @ b).std(ddof=2))
    return out


def event_jump(p: pd.DataFrame, t0: pd.Timestamp, beta_spread: float, pre: str = "30min", post: str = "3h") -> dict:
    """Abnormal spread move from t0 - pre to t0 + post (perp closes, 24/7): dS - beta_spread x dq."""
    a, b = t0 - pd.Timedelta(pre), t0 + pd.Timedelta(post)
    w = p.loc[:a]
    v = p.loc[:b]
    if not len(w) or not len(v):
        return {}
    s0, s1 = float(w.spread.iloc[-1]), float(v.spread.iloc[-1])
    q0, q1 = float(np.log(w.q_c.iloc[-1])), float(np.log(v.q_c.iloc[-1]))
    dls = float(v.lnls.iloc[-1] - w.lnls.iloc[-1])
    dlt = float(v.lnlt.iloc[-1] - w.lnlt.iloc[-1])
    ds = s1 - s0
    dq = q1 - q0
    return {"t0": str(t0), "from": str(w.index[-1]), "to": str(v.index[-1]), "d_spread": ds, "d_log_spcx": dls,
            "d_log_tsla": dlt, "d_log_qqq": dq, "abn_spread": ds - beta_spread * dq}


def implied_p(abn_spread_jump: float, premium: float) -> float:
    """p before the event from the abnormal spread jump at termination (p -> 0)."""
    return abn_spread_jump / math.log(1 + premium)


def expected_spread(s_sa: float, p: float, premium: float) -> float:
    return s_sa - p * math.log(1 + premium)


def continuous_p(p: pd.DataFrame, ref: pd.Timestamp, beta_spread: float, idio_sd_h: float, premium: float = 0.25,
                 freq: str = "1D") -> pd.DataFrame:
    """Noisy market-implied p path (descriptive): p_t = (s_sa,t - s_t) / log(1 + pi) with a +-2 sd band from the spread's
    idiosyncratic hourly vol accumulated since `ref`."""
    d = p.loc[ref:, ["spread", "q_c"]].resample(freq).last().dropna()
    base = p.loc[:ref].iloc[-1]
    s_ref, q_ref = float(base.spread), float(np.log(base.q_c))
    s_sa = s_ref + beta_spread * (np.log(d.q_c) - q_ref)
    lp = math.log(1 + premium)
    hours = (d.index - ref).total_seconds() / 3600
    sd = idio_sd_h * np.sqrt(np.maximum(hours, 1)) / lp
    return pd.DataFrame({"spread": d.spread, "s_sa": s_sa, "p": (s_sa - d.spread) / lp, "p_lo": (s_sa - d.spread) / lp - 2 * sd,
                         "p_hi": (s_sa - d.spread) / lp + 2 * sd})


def analyse() -> dict:
    """Descriptive merger-arb read: factor betas (pre-talks), event jumps, the termination-implied p, the noisy p path, the
    post-termination expected-spread anchor. Writes data/research/tsx/out/merger.json."""
    import json

    from ai_trader.research.tsx import data as D
    from ai_trader.research.tsx import spread as S

    p = S.panel("5m", "2026-06-15", None)
    fb = factor_betas(p, "2026-07-07", "2026-10-20 20:00", "1h")
    out: dict = {"factor_betas_pretalks_1h": fb, "events": {}}
    for t0, lab, precise in EVENTS:
        ts = pd.Timestamp(t0, tz="UTC")
        if p.index[0] < ts < p.index[-1] - pd.Timedelta("30min"):
            out["events"][t0] = {"event": lab, "precise": precise, "3h": event_jump(p, ts, fb["beta_spread"], "30min", "3h"),
                                 "1d": event_jump(p, ts, fb["beta_spread"], "18h", "1D")}
    # termination: 14:09 filing. Window 13:00 -> 21:00 UTC on 12-07 (cash close), and to 12-08 00:00
    term = {}
    for post in ("15min", "2h45min", "9h15min", "12h15min"):   # 12:00, cash open 14:30, cash close 21:00, 12-08 00:00
        j = event_jump(p, TERMINATION, fb["beta_spread"], "5min", post)
        term[post] = {**j, "p_implied": {str(pi): implied_p(j["abn_spread"], pi) for pi in PREMIUMS}}
    out["termination"] = term
    # minute-level path around the filing (1m perps)
    p1 = S.panel("1m", "2026-12-07 10:00", "2026-12-08 00:00", with_index=False)
    path = p1.spread.resample("15min").last()
    out["termination_path_15m"] = {str(k): float(v) for k, v in path.items()}
    # daily-close version (cash closes, yfinance) for cross-check
    cs = {tk: D.cash(tk, "1d").close for tk in ("SPCX", "TSLA")}
    d = pd.DataFrame(cs).dropna()
    d["spread"] = np.log(d.SPCX / d.TSLA)
    out["cash_daily_spread_last10"] = {str(k.date()): float(v) for k, v in d.spread.tail(10).items()}
    # noisy continuous p path from the 10-16 close (before the committee news), 25 % premium
    cp = continuous_p(p, pd.Timestamp("2026-10-16 20:00", tz="UTC"), fb["beta_spread"], fb["idio_sd_spread"], 0.25, "1D")
    out["p_path_daily"] = {str(k.date()): {c: float(v) for c, v in r.items()} for k, r in cp.iterrows()}
    # post-termination anchor: the standalone spread is the post-termination level; revival probability q shifts it down
    s_now = float(p.spread.iloc[-1])
    out["anchor"] = {"as_of": str(p.index[-1]), "spread_now": s_now, "ratio_now": float(math.exp(-s_now)),
                     "expected_by_revival_q": {f"q{q}": {str(pi): expected_spread(s_now, q, pi) - s_now for pi in PREMIUMS}
                                               for q in (0.05, 0.10, 0.20)}}
    (D.BASE / "out" / "merger.json").write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
    return out
