"""SPREADSB: EWY_KODEX200 session timing, index staleness, real quoted spreads (H-SB-6, H-SB-7, H-SB-11b).

EWY (NYSE, 09:30-16:00 America/New_York) and KOSPI 200 (KRX, 09:00-15:30 KST = 00:00-06:30 UTC) never overlap. Both Bybit
perps trade 24/7 with index-driven marks. This module measures, from Bybit's index / mark / last 5m klines:
  * how often each index moves, per session (a stale index does not move);
  * how much of the US-session EWY move the KODEX200 perp prices BEFORE the KRX open (anticipation) and how much at the
    open (catch-up);
  * where the rule-E K-fold OOS gross capture accrues (H-SB-6: the 60 minutes after a home-market open);
  * the realistic stream re-costed with session-specific quoted half-spreads (H-SB-7);
  * alpha x session (H-SB-11b).
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from ai_trader.research.pairmetrics import engine as G
from ai_trader.research.spreadsb import data as D
from ai_trader.research.spreadsb import ladder as LD
from ai_trader.research.spreadsb import models as MD
from ai_trader.research.spreadsb import quotes as Q

SID = "EWY_KODEX200"
A, B = "EWYUSDT", "KODEX200USDT"
SEED = 20261210


def post_open(ts: pd.DatetimeIndex, minutes: int = 60) -> np.ndarray:
    """Bars whose OPEN time lies within `minutes` after a KRX open (00:00 UTC) or a NYSE open (09:30 New York), weekdays."""
    m_utc = ts.hour * 60 + ts.minute
    krx = (ts.dayofweek < 5) & (m_utc < minutes)
    ny = ts.tz_convert("America/New_York")
    m_ny = ny.hour * 60 + ny.minute
    nyse = (ny.dayofweek < 5) & (m_ny >= 570) & (m_ny < 570 + minutes)
    return np.asarray(krx | nyse)


def index_staleness() -> dict:
    out = {}
    for s in (A, B):
        ix = D.load(f"index_5m_{s}").set_index("event_ts").close
        la = D.load(f"last_5m_{s}").set_index("event_ts")
        ses = Q.session_of(pd.DatetimeIndex(ix.index))
        moved = (ix.diff().abs() > 0).to_numpy()
        prem = (np.log(la.close.reindex(ix.index)) - np.log(ix)).to_numpy() * 1e4
        printed = (la.volume.reindex(ix.index).fillna(0) > 0).to_numpy()
        d = {}
        for k in ("krx", "nyse", "closed", "weekend"):
            mk = ses == k
            if mk.any():
                d[k] = {"bars": int(mk.sum()), "index_moved_share": float(np.mean(moved[mk])),
                        "abs_premium_bp_median": float(np.nanmedian(np.abs(prem[mk]))),
                        "premium_bp_p90": float(np.nanpercentile(np.abs(prem[mk]), 90)),
                        "printed_share": float(np.mean(printed[mk]))}
        out[s] = d
    return out


def anticipation() -> dict:
    """Per weekday: EWY perp log move over the NYSE session vs the KODEX200 perp's move before the next KRX open
    (NYSE open -> 23:55 UTC) and over the first 30 min of KRX (23:55 -> 00:30 UTC); same for the KODEX index."""
    ea = D.load(f"last_5m_{A}").set_index("event_ts").close
    kb = D.load(f"last_5m_{B}").set_index("event_ts").close
    ki = D.load(f"index_5m_{B}").set_index("event_ts").close
    rows = []
    days = pd.DatetimeIndex(sorted(set(kb.index.normalize())))
    for d in days:
        if d.dayofweek >= 4:  # Fri session -> Monday KRX open (weekend in between) handled separately: skip
            continue
        ny_open = (d.tz_convert("America/New_York").normalize() + pd.Timedelta(hours=9, minutes=30)).tz_convert("UTC")
        ny_close = ny_open + pd.Timedelta(hours=6, minutes=30)
        pre_end = d + pd.Timedelta(hours=23, minutes=55)
        op_end = d + pd.Timedelta(days=1, minutes=30)

        def lv(s, t):
            v = s.asof(t) if len(s) and t >= s.index[0] else np.nan
            return np.log(v) if v == v else np.nan
        r_ewy = lv(ea, ny_close) - lv(ea, ny_open)
        rows.append({"day": d, "ewy_us": r_ewy, "kodex_pre": lv(kb, pre_end) - lv(kb, ny_open),
                     "kodex_open": lv(kb, op_end) - lv(kb, pre_end), "kidx_pre": lv(ki, pre_end) - lv(ki, ny_open),
                     "kidx_open": lv(ki, op_end) - lv(ki, pre_end)})
    df = pd.DataFrame(rows).dropna()
    out = {"days": int(len(df))}
    import statsmodels.api as sm

    for y in ("kodex_pre", "kodex_open", "kidx_pre", "kidx_open"):
        if len(df) > 10:
            r = sm.OLS(df[y], sm.add_constant(df.ewy_us)).fit(cov_type="HC1")
            out[y] = {"slope": float(r.params.iloc[1]), "t": float(r.tvalues.iloc[1]), "r2": float(r.rsquared)}
    return out


def capture_share(trades: np.ndarray, S) -> dict:
    """H-SB-6: share of the rule-E OOS gross capture (bars held, as pairmetrics.engine books them) in the post-open
    windows, vs those windows' share of held bars; day-block bootstrap."""
    p = S.P.p
    po = post_open(p.idx)
    cap, held_po, held, day = [], [], [], []
    for row in trades:
        i, x, s, h = int(row[0]), int(row[1]), row[2], row[3]
        bars = np.arange(i + 2, x + 1)
        c = 1e4 * s * (p.ra[bars] + h * p.rb[bars])
        cap.append(c)
        held_po.append(po[bars])
        day.append(p.day[bars])
    if not cap:
        return {"n": 0}
    c, w, dd = np.concatenate(cap), np.concatenate(held_po), np.concatenate(day)
    tot, inw = c.sum(), c[w].sum()
    share = inw / tot if tot else float("nan")
    tshare = float(w.mean())
    ud, inv = np.unique(dd, return_inverse=True)
    cd_all = np.bincount(inv, c, len(ud))
    cd_in = np.bincount(inv, c * w, len(ud))
    rng = np.random.default_rng(SEED)
    bs = []
    for _ in range(2000):
        k = rng.integers(0, len(ud), len(ud))
        t = cd_all[k].sum()
        bs.append(cd_in[k].sum() / t if t else np.nan)
    bs = np.array(bs)
    p_le = float(np.mean(bs <= tshare))
    # per trade: capture inside vs outside, and by entry session
    ses = Q.session_of(p.idx[trades[:, 0].astype(int)])
    tc = np.array([x.sum() for x in cap])
    by_ses = {k: {"n": int((ses == k).sum()), "gross_bp_mean": float(tc[ses == k].mean()) if (ses == k).any() else None,
                  "gross_bp_sum": float(tc[ses == k].sum())} for k in ("krx", "nyse", "closed", "weekend")}
    return {"n_trades": int(len(trades)), "gross_bp_total": float(tot), "gross_bp_post_open": float(inw), "share": float(share),
            "held_time_share": tshare, "boot_p05_p95": [float(np.nanpercentile(bs, 5)), float(np.nanpercentile(bs, 95))],
            "p_share_le_timeshare": p_le, "by_entry_session": by_ses}


def recost_sessions(trades: np.ndarray, S, sess_hs: dict) -> dict:
    """H-SB-7: realistic (MT ii_taker expectation) per-trade net with the taker half-spread of each leg replaced by the
    session median at the entry and exit fill bars. Returns the daily stream metrics."""
    P = S.P
    p = P.p
    base = {"a": p.costs["a"].get("half_spread"), "b": p.costs["b"].get("half_spread")}
    folds = {k: te for k, _, te in S.folds}
    nets, days = [], []
    out_days = []
    for k, te in folds.items():
        tr = trades[trades[:, 5] == k][:, :5]
        ev = G.evaluate(type("X", (), {"p": p})(), tr, te, "MT", "ii_taker", expect=True)
        tn = ev["tnet"][0].copy()
        I, X = tr[:, 0].astype(int), tr[:, 1].astype(int)
        h = np.abs(tr[:, 3])
        add = np.zeros(len(tr))
        for leg, w, sym in (("a", 1.0, A), ("b", h, B)):
            for bar in (I + 1, X):
                ses = Q.session_of(p.idx[bar])
                hs = np.array([sess_hs[sym].get(s_, sess_hs[sym]["fallback"]) for s_ in ses])
                add = add + w * (np.maximum(1.0, hs) - max(1.0, base[leg] or 1.0))
        tn2 = tn - add
        dte = ev["days"]
        dpos = np.searchsorted(dte, p.day[I + 1])
        dn = np.zeros(len(dte))
        np.add.at(dn, dpos, tn2)
        d0 = np.zeros(len(dte))
        np.add.at(d0, dpos, tn)
        nets.append((dn, d0))
        out_days.append(dte)
    dn = np.concatenate([x[0] for x in nets])
    d0 = np.concatenate([x[1] for x in nets])
    hbar = float(np.median(np.abs(trades[:, 3]))) if len(trades) else 1.0
    r1, r0 = dn / 1e4 / (1 + hbar), d0 / 1e4 / (1 + hbar)
    # calendar days (zero on days without trades)
    alld = np.concatenate(out_days)
    full = np.arange(alld.min(), alld.max() + 1)
    R1, R0 = np.zeros(len(full)), np.zeros(len(full))
    R1[alld - alld.min()] = r1
    R0[alld - alld.min()] = r0
    from ai_trader.research.spreadsb.stats import nw_t

    t1, p1 = nw_t(R1, 5)
    return {"sharpe_base_expect": float(LD.C.sharpe(R0)), "sharpe_session_costs": float(LD.C.sharpe(R1)),
            "mean_bp_trade_add_cost": float(np.mean(np.concatenate([[0.0]]))), "nw_t": t1, "nw_p": p1,
            "days": int(len(full)), "session_hs": sess_hs}


def session_dummies(idx: pd.DatetimeIndex) -> dict:
    ses = Q.session_of(idx)
    return {"krx": (ses == "krx").astype(float), "nyse": (ses == "nyse").astype(float),
            "other": (~np.isin(ses, ["krx", "nyse"])).astype(float)}


def alpha_sessions(S) -> dict:
    P = S.P
    L, live, p = P.L, P.p.live, P.p
    hist = P.hist
    beta = LD.E.johansen_beta(L.uA, L.uB, hist)
    m = MD.fit_linear(L, live, hist, beta)
    plain = MD.hac_alphas(L, live, hist, beta, m.p)
    ses = MD.hac_alphas(L, live, hist, beta, m.p, session_dummies(p.idx))
    return {"beta": beta, "p": m.p, "plain": plain, "by_session": ses}


def session_hs(qres: dict, S) -> dict:
    """Per-leg, per-session taker half-spread (bp): recorder median when >= 30 min recorded in that session, else the
    larger of the phase-A snapshot median and the recorded all-session median (registered rule)."""
    out = {}
    for sym, leg in ((A, "a"), (B, "b")):
        snap = S.P.p.costs[leg].get("half_spread") or 1.0
        rec = qres.get("session_spreads", {}).get(sym, {})
        allm = rec.get("all", {}).get("spread_bp_median")
        fb = max(snap, allm / 2) if allm is not None else snap
        d = {"fallback": float(fb), "snapshot": float(snap)}
        for k in ("krx", "nyse", "closed", "weekend"):
            r = rec.get(k)
            d[k] = float(r["spread_bp_median"] / 2) if (r and r["minutes"] >= 30) else float(fb)
            d[f"{k}_source"] = "recorder" if (r and r["minutes"] >= 30) else "fallback"
        out[sym] = d
    return out


def run(qres: dict | None = None) -> dict:
    S = LD.build(SID)
    tz = np.load(LD.OUT / "trades" / f"{SID}.npz")
    trE = tz["cv_E"]
    qres = qres or json.loads((Q.OUT / "quotes.json").read_text(encoding="utf-8"))
    hs = session_hs(qres, S)
    res = {"staleness": index_staleness(), "anticipation": anticipation(), "capture": capture_share(trE, S),
           "recost": recost_sessions(trE, S, hs), "alpha_sessions": alpha_sessions(S), "books": qres.get("books", {}).get(B),
           "books_ewy": qres.get("books", {}).get(A), "session_spreads": qres.get("session_spreads")}
    (LD.OUT / "ewy.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    return res


if __name__ == "__main__":
    print(json.dumps(run(), indent=1, default=float)[:6000])
