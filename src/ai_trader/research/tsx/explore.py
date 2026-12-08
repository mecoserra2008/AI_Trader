"""TSX exploratory description, 2026-06-15 (perp listing) .. 2026-10-31. Describe, don't claim: nothing here is a test.

    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.tsx.explore

Writes data/research/tsx/out/explore.json. The confirmation segment (2026-11-01 ..) is never loaded here: every frame is
cut at END before any statistic is computed.
"""

from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd

from ai_trader.research.econ_gate import adf_kpss
from ai_trader.research.tsx import book as B
from ai_trader.research.tsx import data as D
from ai_trader.research.tsx import merger as M
from ai_trader.research.tsx import spread as S

START, END = "2026-06-15", "2026-11-01"
OUT = D.BASE / "out"
REGIMES = {"pre_index": ("2026-06-15", "2026-07-07 13:30"), "index_pretalks": ("2026-07-07 13:30", "2026-10-20 20:30"),
           "talks_early": ("2026-10-20 20:30", "2026-11-01")}


def _c(o):
    if isinstance(o, dict):
        return {str(k): _c(v) for k, v in o.items()}
    if isinstance(o, list | tuple):
        return [_c(v) for v in o]
    if isinstance(o, float | np.floating):
        return None if not math.isfinite(float(o)) else round(float(o), 6)
    if isinstance(o, np.integer | np.bool_):
        return o.item()
    return o


def cross_corr(a: np.ndarray, b: np.ndarray, lags: range) -> dict:
    """corr(a_t, b_{t+k}) for k in lags (k > 0: a leads b)."""
    out = {}
    for k in lags:
        if k >= 0:
            x, y = a[: len(a) - k], b[k:]
        else:
            x, y = a[-k:], b[: len(b) + k]
        ok = np.isfinite(x) & np.isfinite(y)
        out[k] = float(np.corrcoef(x[ok], y[ok])[0, 1]) if ok.sum() > 30 else float("nan")
    return out


def session_returns(p: pd.DataFrame) -> pd.DataFrame:
    """Log close-to-close returns of bars inside the regular session whose previous bar is in the same session day."""
    r = p[["lnls", "lnlt"]].diff()
    same = p.session & p.session.shift(1, fill_value=False) & (p.day == p.day.shift(1))
    return r[same]


def main() -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    res: dict = {"segment": "exploratory 2026-06-15 .. 2026-10-31 (all after the knowledge cutoff except 06-15..06-30; describe only)"}
    p5 = S.panel("5m", START, END)
    p1h = S.panel("1h", START, END, with_index=False)
    assert p5.index.max() < pd.Timestamp(END, tz="UTC") and p1h.index.max() < pd.Timestamp(END, tz="UTC")
    res["rows"] = {"5m": len(p5), "1h": len(p1h), "session_5m": int(p5.session.sum())}

    # ---- levels and volatility
    d = p5[p5.session].groupby("day").last()
    res["spread_daily"] = {"first": float(d.spread.iloc[0]), "last": float(d.spread.iloc[-1]), "min": float(d.spread.min()),
                           "max": float(d.spread.max()), "ratio_first": float(math.exp(-d.spread.iloc[0])),
                           "ratio_last": float(math.exp(-d.spread.iloc[-1]))}
    rs = session_returns(p5)
    dr = d[["lnls", "lnlt"]].diff().dropna()
    res["vol"] = {"5m_session_ann": {k: float(rs[k].std() * math.sqrt(78 * 252)) for k in ("lnls", "lnlt")},
                  "daily_ann": {k: float(dr[k].std() * math.sqrt(252)) for k in ("lnls", "lnlt")},
                  "spread_daily_ann": float((dr.lnls - dr.lnlt).std() * math.sqrt(252))}
    res["corr"] = {"5m_session": float(rs.corr().iloc[0, 1]), "daily": float(dr.corr().iloc[0, 1]),
                   "1h_24x7": float(p1h[["lnls", "lnlt"]].diff().corr().iloc[0, 1])}
    per_day = rs.groupby(p5.loc[rs.index, "day"]).apply(lambda g: g.corr().iloc[0, 1] if len(g) > 20 else np.nan)
    res["corr_5m_by_regime"] = {}
    for k, (a, b) in REGIMES.items():
        dd = per_day[(per_day.index >= pd.Timestamp(a).date()) & (per_day.index < pd.Timestamp(b).date())]
        res["corr_5m_by_regime"][k] = {"days": int(dd.notna().sum()), "mean": float(dd.mean()), "sd": float(dd.std())}
    # beta of TSLA on SPCX 5m session returns by regime
    res["beta_t_on_s_5m"] = {}
    for k, (a, b) in REGIMES.items():
        x = rs.loc[a:b]
        if len(x) > 50:
            res["beta_t_on_s_5m"][k] = float(np.polyfit(x.lnls, x.lnlt, 1)[0])

    # ---- stationarity, cointegration, half-lives
    st = {}
    for name, ser in (("5m", p5.spread), ("1h", p1h.spread), ("daily_session", d.spread)):
        st[name] = adf_kpss(ser.to_numpy())
        st[name]["ou"] = S.ou_half_life(ser.to_numpy())
    res["stationarity_full"] = st
    res["by_regime"] = {}
    for k, (a, b) in REGIMES.items():
        x = p1h.loc[a:b]
        if len(x) < 60:
            continue
        res["by_regime"][k] = {"hours": len(x), "adf_kpss_1h": adf_kpss(x.spread.to_numpy()),
                               "ou_1h": S.ou_half_life(x.spread.to_numpy()),
                               "eg_1h": S.engle_granger(x.lnls.to_numpy(), x.lnlt.to_numpy()),
                               "johansen_1h": S.johansen(x[["lnls", "lnlt"]].to_numpy())}
    res["eg_1h_full"] = S.engle_granger(p1h.lnls.to_numpy(), p1h.lnlt.to_numpy())
    res["johansen_1h_full"] = S.johansen(p1h[["lnls", "lnlt"]].to_numpy())
    # intraday (within-day) half-life: AR(1) of the 5m session spread demeaned per day
    dm = p5[p5.session].copy()
    dm["x"] = dm.spread - dm.groupby("day").spread.transform("mean")
    phis = []
    for _, g in dm.groupby("day"):
        if len(g) >= 60:
            phis.append(S.ou_half_life(g.spread.to_numpy())["half_life"])
    res["intraday_hl_5m_bars"] = {"days": len(phis), "median": float(np.nanmedian(phis)),
                                  "share_lt_12": float(np.mean(np.array(phis) < 12))}

    # rolling cointegration (5 x 24 h of 1h bars) and rolling ADF of the 5m spread over 3 days, sampled daily
    ends = np.where(p1h.index.hour == 23)[0]
    rcp = S.rolling_coint_p(p1h.lnls.to_numpy(), p1h.lnlt.to_numpy(), ends, 120)
    res["rolling_eg_p_5d"] = {"share_lt_05": float(np.nanmean(rcp < 0.05)), "share_lt_10": float(np.nanmean(rcp < 0.10)),
                              "median": float(np.nanmedian(rcp)), "n": int(np.isfinite(rcp).sum())}
    e5 = np.where((p5.index.hour == 23) & (p5.index.minute == 55))[0]
    radf = S.rolling_adf_t(p5.spread.to_numpy(), e5, 864)
    res["rolling_adf_3d_5m"] = {"share_lt_crit": float(np.nanmean(radf < -2.86)), "median": float(np.nanmedian(radf))}

    # hedge ratios
    a, b = S.rolling_ols(p1h.lnls.to_numpy(), p1h.lnlt.to_numpy(), 120)
    kf = S.kalman_beta(p1h.lnls.to_numpy(), p1h.lnlt.to_numpy(), delta=1e-5)
    res["hedge"] = {"rolling_ols_120h_beta": {"median": float(np.nanmedian(b)), "p10": float(np.nanpercentile(b, 10)),
                                              "p90": float(np.nanpercentile(b, 90))},
                    "kalman_beta_last": float(kf.b[-1]), "kalman_beta_q": [float(np.nanpercentile(kf.b[200:], q)) for q in (10, 50, 90)]}

    # breaks: Bai-Perron on the daily session spread level; Chow at known dates on 1h return regression r_T = a + b r_S
    res["bai_perron_daily_level"] = S.mean_shift_bp(d.spread.to_numpy(), [str(x) for x in d.index])
    r1 = p1h[["lnls", "lnlt"]].diff().dropna()
    X = np.column_stack([np.ones(len(r1)), r1.lnls.to_numpy()])
    res["chow_1h_beta"] = {}
    for t0, lab, _ in M.EVENTS:
        ts = pd.Timestamp(t0, tz="UTC")
        if r1.index[50] < ts < r1.index[-50]:
            k = int(np.searchsorted(r1.index, ts))
            res["chow_1h_beta"][t0] = {"event": lab, **S.chow(r1.lnlt.to_numpy(), X, k, hac_lag=24)}
    from ai_trader.research.econ_gate import cusum_tests
    res["cusum_1h_beta"] = cusum_tests(r1.lnlt.to_numpy(), X)
    if res["cusum_1h_beta"].get("cusumsq_argmax") is not None:
        res["cusum_1h_beta"]["cusumsq_argmax_ts"] = str(r1.index[res["cusum_1h_beta"]["cusumsq_argmax"]])

    # ---- factor betas (pre-talks) and lockup event study (descriptive)
    fb = M.factor_betas(p5, "2026-07-07", "2026-10-20 20:00", "1h")
    res["factor_betas_pretalks_1h"] = fb
    ev = {}
    for t0, lab, _ in M.EVENTS:
        ts = pd.Timestamp(t0, tz="UTC")
        if p5.index[0] < ts < p5.index[-1] - pd.Timedelta("1D"):
            j1 = M.event_jump(p5, ts, fb["beta_spread"], "30min", "3h")
            j2 = M.event_jump(p5, ts, fb["beta_spread"], "18h", "1D")
            ev[t0] = {"event": lab, "3h": j1, "1d": j2}
    res["events"] = ev

    # ---- lead-lag at 1m (session)
    try:
        p1 = S.panel("1m", START, END, with_index=False)
        r1m = session_returns(p1)
        res["leadlag_1m"] = {"n": len(r1m), "xcorr_s_leads_t(+k)": cross_corr(r1m.lnls.to_numpy(), r1m.lnlt.to_numpy(), range(-5, 6))}
        p1_5 = S.panel("5m", START, END, with_index=False)
        r5 = session_returns(p1_5)
        res["leadlag_5m"] = {"n": len(r5), "xcorr_s_leads_t(+k)": cross_corr(r5.lnls.to_numpy(), r5.lnlt.to_numpy(), range(-3, 4))}
    except FileNotFoundError as e:
        res["leadlag_1m"] = {"skip": str(e)}

    # ---- basis: perp vs Bybit index (cash reference) by phase
    bs = {}
    for k in ("s", "t"):
        prem = np.log(p5[f"{k}_c"] / p5[f"{k}_ix"]) * 1e4
        et = p5.index.tz_convert(S.NY)
        mins = et.hour * 60 + et.minute
        phase = np.where(p5.session, "regular", np.where(et.day_of_week >= 5, "weekend", np.where(mins < 570, "pre", "post")))
        bs[k] = {ph: {"n": int((phase == ph).sum()), "mean_bp": float(prem[phase == ph].mean()), "sd_bp": float(prem[phase == ph].std()),
                      "abs_p90_bp": float(prem[phase == ph].abs().quantile(0.9))} for ph in ("regular", "pre", "post", "weekend")}
        # index staleness off-hours: share of 5m bars where the index close did not change
        ix = p5[f"{k}_ix"]
        bs[k]["index_unchanged_share"] = {ph: float((ix.diff()[phase == ph] == 0).mean()) for ph in ("regular", "pre", "post", "weekend")}
        # at the open: premium at the first regular 5m bar close vs the perp's next 30 min log return
        first = p5.session & ~p5.session.shift(1, fill_value=False)
        fi = np.where(first.to_numpy())[0]
        fi = fi[fi + 7 < len(p5)]
        x = prem.to_numpy()[fi]
        y = (np.log(p5[f"{k}_c"].to_numpy()[fi + 6]) - np.log(p5[f"{k}_c"].to_numpy()[fi])) * 1e4
        ok = np.isfinite(x) & np.isfinite(y)
        bs[k]["open"] = {"n": int(ok.sum()), "corr_prem_next30m": float(np.corrcoef(x[ok], y[ok])[0, 1]),
                         "slope": float(np.polyfit(x[ok], y[ok], 1)[0]), "prem_mean_bp": float(x[ok].mean()), "prem_sd_bp": float(x[ok].std())}
        # all regular-session bars: premium vs next 30 min return
        si = np.where(p5.session.to_numpy())[0]
        si = si[si + 6 < len(p5)]
        x = prem.to_numpy()[si]
        y = (np.log(p5[f"{k}_c"].to_numpy()[si + 6]) - np.log(p5[f"{k}_c"].to_numpy()[si])) * 1e4
        ok = np.isfinite(x) & np.isfinite(y)
        bs[k]["session_all"] = {"n": int(ok.sum()), "corr_prem_next30m": float(np.corrcoef(x[ok], y[ok])[0, 1]),
                                "slope": float(np.polyfit(x[ok], y[ok], 1)[0])}
    res["basis_perp_vs_index"] = bs

    # ---- funding
    fu = {}
    for sym in ("SPCX", "TSLA"):
        f = D.funding_rates(sym)
        f = f[(f.event_ts >= START) & (f.event_ts < END)]
        fu[sym] = {"n": len(f), "mean_bp_per_8h": float(f.rate.mean() * 1e4), "ann_pct": float(f.rate.mean() * 3 * 365 * 100),
                   "sd_bp": float(f.rate.std() * 1e4)}
    res["funding"] = fu
    # OI and volume
    res["turnover_usd_daily_median"] = {k: float(p5[f"{k}_v"].resample("1D").sum().median()) for k in ("s", "t")}

    # ---- z-score book grid on exploratory data (description only; selection data)
    grid = {}
    for L in (288, 864):
        z = B.zscore(p5.spread.to_numpy(), L)
        for zi in (1.5, 2.0, 2.5):
            for zo in (0.0, 0.5):
                for sess in (True, False):
                    spec = B.BookSpec(z_in=zi, z_out=zo, z_stop=zi + 2.5, max_hold=L, entry_session_only=sess)
                    tr, pnl = B.run(p5, z, spec)
                    key = f"L{L}_in{zi}_out{zo}_{'sess' if sess else 'all'}"
                    grid[key] = {"trades": len(tr), "net_bp_mean": float(tr.net_bp.mean()) if len(tr) else None,
                                 "gross_bp_mean": float(tr.gross_bp.mean()) if len(tr) else None,
                                 "hit": float((tr.net_bp > 0).mean()) if len(tr) else None,
                                 "reasons": tr.reason.value_counts().to_dict() if len(tr) else {}}
    res["zbook_grid_exploratory"] = grid
    # 1h Kalman residual book
    kg = {}
    for delta in (1e-5, 1e-4):
        kf = S.kalman_beta(p1h.lnls.to_numpy(), p1h.lnlt.to_numpy(), delta=delta)
        z = kf.e / np.sqrt(kf.q)
        for zi in (1.5, 2.0):
            spec = B.BookSpec(z_in=zi, z_out=0.0, z_stop=zi + 2.5, max_hold=72, entry_session_only=True)
            tr, pnl = B.run(p1h, z, spec, hedge=kf.b)
            kg[f"d{delta}_in{zi}"] = {"trades": len(tr), "net_bp_mean": float(tr.net_bp.mean()) if len(tr) else None,
                                      "gross_bp_mean": float(tr.gross_bp.mean()) if len(tr) else None}
    res["kalman_grid_exploratory"] = kg
    res = _c(res)
    (OUT / "explore.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    return res


if __name__ == "__main__":
    r = main()
    for k in ("rows", "spread_daily", "vol", "corr", "corr_5m_by_regime", "beta_t_on_s_5m", "intraday_hl_5m_bars", "rolling_eg_p_5d",
              "rolling_adf_3d_5m", "hedge", "eg_1h_full", "factor_betas_pretalks_1h", "funding", "turnover_usd_daily_median"):
        print(k, json.dumps(r.get(k)))
