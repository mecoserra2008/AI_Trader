"""TSX registered tests (H-TSX-1..6) on the confirmation segment 2026-11-01 00:00 .. 2026-12-08 00:00 UTC.

    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.tsx.study run      # compute, write cards + eval.json
    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.tsx.study record   # append verdict rows to the registry

Registration: research/hypotheses_pending/TSX.yaml (appended to research/hypotheses.yaml before this module was first run).
Signals are computed on the full history from the perp listing (2026-06-15) and P&L is split by bar date (protocol 3b).
There is no llm_in_sample segment for SPCX (it listed 2026-06-12): the exploratory segment 06-15 .. 10-31 was used for
description and design only; the confirmation segment is after the knowledge cutoff and is recorded as `clean_holdout`
with the note "confirmation". Forward hypotheses H-TSX-7, -8 are scored by forward.py.
"""

from __future__ import annotations

import json
import math
import sys

import numpy as np
import pandas as pd

from ai_trader.research import econ_gate as G
from ai_trader.research.tsx import book as B
from ai_trader.research.tsx import data as D
from ai_trader.research.tsx import spread as S

WARM = "2026-06-15"
CONF = ("2026-11-01", "2026-12-08")
EXPL = ("2026-06-15", "2026-11-01")
BASELINE = ("2026-07-07", "2026-10-20")      # H-TSX-6 pre-talks baseline (index member, before the committees were confirmed)
OUT = D.BASE / "out"
FAMILY = ["H-TSX-1", "H-TSX-2", "H-TSX-3", "H-TSX-4", "H-TSX-5", "H-TSX-6"]

# ---- frozen design (as registered)
GRID_1 = [(L, zi, zo) for L in (288, 864) for zi in (1.5, 2.0, 2.5) for zo in (0.0, 0.5)]
PRIMARY_1 = (288, 2.0, 0.0)
KALMAN_R = {1e-7: 3.98e-5, 1e-6: 3.98e-6}     # observation variance by exploratory ML (spread.calibrate_r), frozen
GRID_2 = [(d, zi) for d in (1e-7, 1e-6) for zi in (1.5, 2.0)]
PRIMARY_2 = (1e-6, 2.0)
COST = dict(c_in=3.3, c_out=7.5)
LEADLAG = dict(leader="lnls", lagger="lnlt", horizons=(1, 3, 5), primary=3, decile=0.9, cost_bp=10.8)
BASIS = dict(horizon=6, cost_bp=10.8)
GATE_W = dict(adf_bars=864, adf_crit=-2.86, cusum_k=0.5, cusum_h=8.0, sd_hours=120, cooldown_bars=288)
N_TRIALS = len(GRID_1) + len(GRID_2)


def seg(idx: pd.DatetimeIndex, a: str, b: str) -> np.ndarray:
    return np.asarray((idx >= pd.Timestamp(a, tz="UTC")) & (idx < pd.Timestamp(b, tz="UTC")))


def _c(o):
    if isinstance(o, dict):
        return {str(k): _c(v) for k, v in o.items()}
    if isinstance(o, list | tuple):
        return [_c(v) for v in o]
    if isinstance(o, float | np.floating):
        return None if not math.isfinite(float(o)) else float(o)
    if isinstance(o, np.integer | np.bool_):
        return o.item()
    if isinstance(o, pd.Timestamp):
        return str(o)
    return o


# ------------------------------------------------------------------------------------------------------------ gate
def break_gate(p5: pd.DataFrame) -> tuple[np.ndarray, dict]:
    """'Relationship broken' detector (causal, evaluated at each 5m close):
      on_t = ADF t of the 5m log spread over the trailing 3 days < -2.86 (refreshed hourly)
             AND no Page-CUSUM alarm in the trailing 24 h, where the CUSUM runs on hourly spread changes standardised by
             their trailing 120 h sd (k = 0.5, h = 8)."""
    sp = p5.spread.to_numpy()
    n = len(sp)
    hours = np.where(p5.index.minute == 55)[0]
    adf = S.rolling_adf_t(sp, hours, GATE_W["adf_bars"])
    adf_on = np.zeros(n, bool)
    a_full = np.full(n, np.nan)
    a_full[hours] = adf
    a_full = pd.Series(a_full).ffill().to_numpy()
    adf_on = a_full < GATE_W["adf_crit"]
    h = p5.spread.resample("1h").last()
    dh = h.diff()
    sd = dh.rolling(GATE_W["sd_hours"], min_periods=48).std().shift(1)
    zh = (dh / sd).to_numpy()
    alarm, stat = S.cusum_alarm(zh, GATE_W["cusum_k"], GATE_W["cusum_h"])
    # an alarm at hour bar H (known at H + 1h) blocks for the next 24 h
    alarm_ts = h.index[alarm] + pd.Timedelta("1h")
    blocked = np.zeros(n, bool)
    for t in alarm_ts:
        i0 = p5.index.searchsorted(t)
        blocked[i0: i0 + GATE_W["cooldown_bars"]] = True
    on = adf_on & ~blocked
    info = {"alarms": [str(t) for t in alarm_ts], "on_share_all": float(on.mean())}
    return on, info


# ------------------------------------------------------------------------------------------------------------ tests
def _stream(pnl: np.ndarray, idx: pd.DatetimeIndex, a: str, b: str) -> pd.Series:
    hs = B.hourly(pnl, idx)
    return hs[(hs.index >= pd.Timestamp(a, tz="UTC")) & (hs.index < pd.Timestamp(b, tz="UTC"))]


def _trade_stats(tr: pd.DataFrame, a: str, b: str) -> dict:
    if not len(tr):
        return {"trades": 0}
    t = tr[(tr.entry_ts >= pd.Timestamp(a, tz="UTC")) & (tr.entry_ts < pd.Timestamp(b, tz="UTC"))]
    if not len(t):
        return {"trades": 0}
    return {"trades": len(t), "net_bp_mean": float(t.net_bp.mean()), "gross_bp_mean": float(t.gross_bp.mean()),
            "cost_bp_mean": float(t.cost_bp.mean()), "funding_bp_mean": float(t.funding_bp.mean()),
            "hit": float((t.net_bp > 0).mean()), "worst_bp": float(t.net_bp.min()), "best_bp": float(t.net_bp.max()),
            "reasons": t.reason.value_counts().to_dict(), "t_trades": float(t.net_bp.mean() / (t.net_bp.std(ddof=1) / math.sqrt(len(t))))
            if len(t) > 2 and t.net_bp.std() > 0 else None}


def h1(p5: pd.DataFrame, gate: np.ndarray | None = None) -> dict:
    streams, stats, trades = {}, {}, {}
    for L, zi, zo in GRID_1:
        z = B.zscore(p5.spread.to_numpy(), L)
        spec = B.BookSpec(z_in=zi, z_out=zo, z_stop=zi + 2.5, max_hold=L, **COST)
        tr, pnl = B.run(p5, z, spec, gate=gate)
        k = f"L{L}_in{zi}_out{zo}"
        streams[k] = _stream(pnl, p5.index, *CONF)
        stats[k] = {"confirmation": _trade_stats(tr, *CONF), "exploratory": _trade_stats(tr, *EXPL)}
        trades[k] = tr
    return {"streams": streams, "stats": stats, "trades": trades}


def h2(p1h: pd.DataFrame) -> dict:
    streams, stats, trades = {}, {}, {}
    for d, zi in GRID_2:
        kf = S.kalman_beta(p1h.lnls.to_numpy(), p1h.lnlt.to_numpy(), delta=d, r=KALMAN_R[d])
        z = kf.e / np.sqrt(kf.q)
        spec = B.BookSpec(z_in=zi, z_out=0.0, z_stop=zi + 2.5, max_hold=72, **COST)
        tr, pnl = B.run(p1h, z, spec, hedge=kf.b)
        k = f"d{d}_in{zi}"
        streams[k] = _stream(pnl, p1h.index, *CONF)
        stats[k] = {"confirmation": _trade_stats(tr, *CONF), "exploratory": _trade_stats(tr, *EXPL),
                    "beta_conf_median": float(np.nanmedian(kf.b[seg(p1h.index, *CONF)]))}
        trades[k] = tr
    return {"streams": streams, "stats": stats, "trades": trades}


def strategy_card(name: str, hid: str, stream: pd.Series, variants: pd.DataFrame | None, mechanism: str, n_trials: int) -> dict:
    spec = G.GateSpec(name=name, hypothesis=hid, family="TSX", mechanism=mechanism, expected_sign=1, n_trials=n_trials)
    V = variants.to_numpy() if variants is not None else None
    return G.strategy_gate(stream.to_numpy(), spec, dates=list(stream.index), variants=V, periods=24 * 365)


def session_returns(p: pd.DataFrame) -> pd.DataFrame:
    r = p[["lnls", "lnlt"]].diff()
    same = p.session & p.session.shift(1, fill_value=False) & (p.day == p.day.shift(1))
    return r[same]


def h3(p1: pd.DataFrame) -> dict:
    """Lead-lag at 1m: leader's last 1m log return vs the lagger's next h-minute log return (session, same day)."""
    r = p1[[LEADLAG["leader"], LEADLAG["lagger"]]].diff()
    same = (p1.session & p1.session.shift(1, fill_value=False) & (p1.day == p1.day.shift(1))).to_numpy()
    lead = r[LEADLAG["leader"]].to_numpy()
    lag = r[LEADLAG["lagger"]].to_numpy()
    lag_level = p1[LEADLAG["lagger"]].to_numpy()
    out = {}
    conf = seg(p1.index, *CONF)
    for hzn in LEADLAG["horizons"]:
        fwd = np.full(len(p1), np.nan)
        fwd[:-hzn] = lag_level[hzn:] - lag_level[:-hzn]
        # the forward window must stay in the same session day
        dd = p1.day.to_numpy()
        ok_f = np.zeros(len(p1), bool)
        ok_f[:-hzn] = (dd[hzn:] == dd[:-hzn]) & p1.session.to_numpy()[hzn:]
        rows = np.where(conf & same & ok_f & np.isfinite(lead) & np.isfinite(fwd))[0]
        y, x, c = fwd[rows] * 1e4, lead[rows] * 1e4, lag[rows] * 1e4
        thr = np.quantile(np.abs(x), LEADLAG["decile"])
        top = np.abs(x) >= thr
        follow = np.sign(x[top]) * y[top]
        res = {"n": len(rows), "slope_simple": float(np.polyfit(x, y, 1)[0]), "decile_thr_bp": float(thr),
               "top_follow_bp_mean": float(follow.mean()), "top_n": int(top.sum()),
               "top_follow_t": float(follow.mean() / (follow.std(ddof=1) / math.sqrt(len(follow))))}
        if hzn == LEADLAG["primary"]:
            spec = G.GateSpec(name=f"TSX3_leadlag_h{hzn}", hypothesis="H-TSX-3", family="TSX", horizon=hzn, step=1, expected_sign=1,
                              mechanism="Price discovery for Musk-related news happens first in the more attended leg; the other leg's "
                                        "perp quotes update with a lag of seconds to minutes. Arbitrageurs pay the spread to align.",
                              n_boot=499, n_placebo=199)
            dates = list(p1.index[rows])
            card = G.predictive_gate(y, x[:, None], spec, ["lead_ret_1m"], controls=c[:, None], control_names=["own_ret_1m"], dates=dates)
            res["card"] = card
        out[hzn] = res
    return out


def h4(p5: pd.DataFrame) -> dict:
    """Basis: perp log premium over the Bybit index at a regular-session 5m close vs the perp's next 30 min log return,
    panel of both legs (Driscoll-Kraay over time)."""
    hzn = BASIS["horizon"]
    conf = seg(p5.index, *CONF)
    sess = p5.session.to_numpy()
    dd = p5.day.to_numpy()
    ys, xs, tids, gids, dts = [], [], [], [], []
    for g, k in enumerate(("s", "t")):
        c = np.log(p5[f"{k}_c"].to_numpy())
        prem = (c - np.log(p5[f"{k}_ix"].to_numpy())) * 1e4
        fwd = np.full(len(c), np.nan)
        fwd[:-hzn] = (c[hzn:] - c[:-hzn]) * 1e4
        okf = np.zeros(len(c), bool)
        okf[:-hzn] = (dd[hzn:] == dd[:-hzn]) & sess[hzn:]
        rows = np.where(conf & sess & okf & np.isfinite(prem) & np.isfinite(fwd))[0]
        ys.append(fwd[rows])
        xs.append(prem[rows])
        tids.append(rows)
        gids.append(np.full(len(rows), g))
        dts += list(p5.index[rows])
    y, x = np.concatenate(ys), np.concatenate(xs)
    tid_raw = np.concatenate(tids)
    _, tid = np.unique(tid_raw, return_inverse=True)
    gid = np.concatenate(gids)
    order = np.lexsort((gid, tid))
    y, x, tid, gid = y[order], x[order], tid[order], gid[order]
    dts = [dts[i] for i in order]
    spec = G.GateSpec(name="TSX4_basis_decay", hypothesis="H-TSX-4", family="TSX", horizon=hzn, step=1, expected_sign=-1,
                      mechanism="During the cash session the perp is tied to the index by arbitrage (index-linked funding and "
                                "mark); a premium opened by perp-only flow (24/7 leveraged traders) is closed by arbitrageurs "
                                "who sell the perp and buy cash, so the premium decays toward zero.",
                      n_boot=499, n_placebo=199)
    card = G.predictive_gate(y, x[:, None], spec, ["premium_bp"], dates=dts, time_ids=tid, group_ids=gid)
    thr = np.quantile(np.abs(x), 0.9)
    top = np.abs(x) >= thr
    rev = -np.sign(x[top]) * y[top]
    return {"n": len(y), "card": card, "slope": float(np.polyfit(x, y, 1)[0]), "prem_sd_bp": float(x.std()),
            "top_thr_bp": float(thr), "top_reversion_bp": float(rev.mean()), "top_n": int(top.sum()),
            "top_reversion_t": float(rev.mean() / (rev.std(ddof=1) / math.sqrt(len(rev))))}


def cash_basis(p5: pd.DataFrame) -> dict:
    """Descriptive: perp last close vs the yfinance cash 5m close at the same bar (regular session), and at the open / close
    bars; plus the Bybit index vs cash. Confirmation segment, wherever Yahoo still served 5m bars."""
    out = {}
    for k, tk in (("s", "SPCX"), ("t", "TSLA")):
        c = D.cash(tk, "5m")
        if not len(c):
            continue
        c = c[c.session == "regular"].close
        j = p5[[f"{k}_c", f"{k}_ix", "session", "day"]].join(c.rename("cash"), how="inner")
        j = j[seg(j.index, *CONF) & j.session]
        if not len(j):
            continue
        pc = np.log(j[f"{k}_c"] / j.cash) * 1e4
        ic = np.log(j[f"{k}_ix"] / j.cash) * 1e4
        first = j.groupby("day").head(1).index
        last = j.groupby("day").tail(1).index
        out[tk] = {"bars": len(j), "days": int(j.day.nunique()), "perp_vs_cash_mean_bp": float(pc.mean()), "perp_vs_cash_sd_bp": float(pc.std()),
                   "index_vs_cash_mean_bp": float(ic.mean()), "index_vs_cash_sd_bp": float(ic.std()),
                   "open_bar_perp_vs_cash_mean_bp": float(pc.loc[first].mean()), "open_bar_sd_bp": float(pc.loc[first].std()),
                   "close_bar_perp_vs_cash_mean_bp": float(pc.loc[last].mean()), "close_bar_sd_bp": float(pc.loc[last].std())}
    return out


def daily_corr(p5: pd.DataFrame) -> pd.Series:
    rs = session_returns(p5)
    dd = p5.loc[rs.index, "day"]
    return rs.groupby(dd).apply(lambda g: g.corr().iloc[0, 1] if len(g) >= 40 else np.nan).dropna()


def h6(p5: pd.DataFrame) -> dict:
    """Deal-linkage co-movement: daily Fisher-z of the 5m session return correlation, talks (confirmation) vs baseline."""
    dc = daily_corr(p5)
    idx = pd.to_datetime(pd.Series(dc.index.astype(str)))
    b = (idx >= BASELINE[0]) & (idx < BASELINE[1])
    c = (idx >= CONF[0]) & (idx < CONF[1])
    sel = (b | c).to_numpy()
    y = np.arctanh(dc.to_numpy()[sel].clip(-0.999, 0.999))
    x = c.to_numpy()[sel].astype(float)
    spec = G.GateSpec(name="TSX6_corr_talks", hypothesis="H-TSX-6", family="TSX", horizon=1, step=1, expected_sign=1,
                      mechanism="While p(deal) > 0 the target's price embeds p x R x SPCX, so TSLA loads on SPCX through the "
                                "exchange ratio; merger arbitrageurs (long TSLA / short SPCX) transmit SPCX moves into TSLA.",
                      n_boot=999, n_placebo=499)
    card = G.predictive_gate(y, x[:, None], spec, ["talks"], dates=[str(d) for d in dc.index[sel]])
    return {"baseline_days": int(b.sum()), "conf_days": int(c.sum()), "corr_baseline_mean": float(dc[b.to_numpy()].mean()),
            "corr_conf_mean": float(dc[c.to_numpy()].mean()), "fisher_diff": float(y[x == 1].mean() - y[x == 0].mean()),
            "daily": {str(k): float(v) for k, v in dc.items()}, "card": card}


# ------------------------------------------------------------------------------------------------------------ run
def run() -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "cards").mkdir(exist_ok=True)
    p5 = S.panel("5m", WARM, CONF[1])
    p1h = S.panel("1h", WARM, CONF[1], with_index=False)
    p1 = S.panel("1m", "2026-10-25", CONF[1], with_index=False)
    ev: dict = {"segment": "confirmation 2026-11-01 .. 2026-12-07 (clean_holdout; no llm_in_sample exists for SPCX)"}

    # H-TSX-1
    r1 = h1(p5)
    V1 = pd.DataFrame(r1["streams"]).fillna(0.0)
    k1 = "L{}_in{}_out{}".format(*PRIMARY_1)
    m1 = ("SPCX and TSLA share one controlling shareholder and, during talks, a deal anchor; transient 5m dislocations of "
          "log(SPCX/TSLA) caused by single-name flow should be faded by pairs traders, earning the reversion net of costs.")
    c1 = strategy_card("TSX1_z5m_primary", "H-TSX-1", r1["streams"][k1], V1, m1, N_TRIALS)
    L, zi, zo = PRIMARY_1
    zz = B.zscore(p5.spread.to_numpy(), L)
    trm, _ = B.run(p5, zz, B.BookSpec(z_in=zi, z_out=zo, z_stop=zi + 2.5, max_hold=L, c_in=2.0, c_out=2.0))
    tra, _ = B.run(p5, zz, B.BookSpec(z_in=zi, z_out=zo, z_stop=zi + 2.5, max_hold=L, entry_session_only=False, **COST))
    ev["H-TSX-1"] = {"primary": k1, "stats": r1["stats"], "card": c1,
                     "sensitivity_all_maker_2bp": _trade_stats(trm, *CONF), "sensitivity_entries_24x7": _trade_stats(tra, *CONF),
                     "grid_mean_bp_per_hour": {k: float(v.mean()) for k, v in r1["streams"].items()}}
    # H-TSX-2
    r2 = h2(p1h)
    V2 = pd.DataFrame(r2["streams"]).fillna(0.0)
    k2 = "d{}_in{}".format(*PRIMARY_2)
    c2 = strategy_card("TSX2_kalman1h_primary", "H-TSX-2", r2["streams"][k2], V2, m1 + " A time-varying hedge ratio absorbs slow drift.", N_TRIALS)
    ev["H-TSX-2"] = {"primary": k2, "stats": r2["stats"], "card": c2,
                     "grid_mean_bp_per_hour": {k: float(v.mean()) for k, v in r2["streams"].items()}}
    # H-TSX-5 (gate on the H-TSX-1 primary)
    gate, ginfo = break_gate(p5)
    L, zi, zo = PRIMARY_1
    z = B.zscore(p5.spread.to_numpy(), L)
    spec = B.BookSpec(z_in=zi, z_out=zo, z_stop=zi + 2.5, max_hold=L, **COST)
    trg, pnlg = B.run(p5, z, spec, gate=gate)
    sg = _stream(pnlg, p5.index, *CONF)
    diff = (sg - r1["streams"][k1]).fillna(0.0)
    c5 = strategy_card("TSX5_gate_minus_ungated", "H-TSX-5", diff, None,
                       "A pairs rule only earns while the spread mean-reverts; switching it off when the spread stops being "
                       "stationary or its increments drift (a regime break: news, deal, lockup) avoids the losing tail.", 1)
    conf_mask = seg(p5.index, *CONF)
    ev["H-TSX-5"] = {"gate": {**ginfo, "on_share_conf": float(gate[conf_mask].mean()),
                              "on_share_expl": float(gate[seg(p5.index, *EXPL)].mean()),
                              "alarms_conf": [a for a in ginfo["alarms"] if a >= CONF[0]]},
                     "gated": _trade_stats(trg, *CONF), "gated_mean_bp_per_hour": float(sg.mean()),
                     "ungated_mean_bp_per_hour": float(r1["streams"][k1].mean()), "card": c5}
    # H-TSX-3, -4, -6
    ev["H-TSX-3"] = h3(p1)
    ev["H-TSX-4"] = h4(p5)
    ev["H-TSX-4"]["cash_basis"] = cash_basis(p5)
    ev["H-TSX-6"] = h6(p5)

    cards = {"H-TSX-1": c1, "H-TSX-2": c2, "H-TSX-3": ev["H-TSX-3"][LEADLAG["primary"]]["card"], "H-TSX-4": ev["H-TSX-4"]["card"],
             "H-TSX-5": c5, "H-TSX-6": ev["H-TSX-6"]["card"]}
    mt_own = {hid: dict(card.get("multiple_testing", {})) for hid, card in cards.items()}
    G.finalize_family(cards)
    for hid, card in cards.items():   # keep each strategy card's own DSR / PBO next to the family Holm
        for k in ("dsr", "pbo"):
            if k in mt_own[hid]:
                card["multiple_testing"][k] = mt_own[hid][k]
    for hid, card in cards.items():
        G.write_card(card, OUT / "cards" / f"{hid}_confirmation.json")
        ev[hid]["summary_line"] = G.summary_line(card)
        ev[hid]["holm_p"] = card["multiple_testing"]["p_holm"]
    ev["verdicts"] = verdicts(ev, cards)
    for k in ("H-TSX-1", "H-TSX-2"):
        tr = r1["trades"] if k == "H-TSX-1" else r2["trades"]
        for name, t in tr.items():
            if len(t):
                t.to_parquet(OUT / f"trades_{k}_{name}.parquet")
    trg.to_parquet(OUT / "trades_H-TSX-5_gated.parquet")
    out = _c(ev)
    (OUT / "eval.json").write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
    return out


def verdicts(ev: dict, cards: dict) -> dict:
    """Registered rule: supports iff the registered-direction estimate is right-signed, the Holm-adjusted one-sided p < 0.05,
    the gate verdict is not 'fail' on any check other than multiple_testing / stability, and the economic condition holds
    (strategy ids: net mean > 0; H-TSX-3 / -4: top-decile move > cost). contradicts iff the estimate has the wrong sign
    (strategies: net mean < 0). Otherwise inconclusive."""
    out = {}
    for hid, card in cards.items():
        inf = card.get("inference", {})
        mu = inf.get("beta")
        sign = card["spec"]["expected_sign"] or 1
        holm = card["multiple_testing"]["p_holm"]
        bad = [k for k, v in card.get("checks", {}).items() if v == "fail" and k not in ("multiple_testing", "stability", "breaks")]
        right = mu is not None and mu * sign > 0
        if hid == "H-TSX-3":
            econ = ev["H-TSX-3"][LEADLAG["primary"]]["top_follow_bp_mean"] > LEADLAG["cost_bp"]
        elif hid == "H-TSX-4":
            econ = ev["H-TSX-4"]["top_reversion_bp"] > BASIS["cost_bp"]
        else:
            econ = right
        if right and holm is not None and holm < 0.05 and not bad and econ:
            v = "supports"
        elif not right:
            v = "contradicts"
        else:
            v = "inconclusive"
        out[hid] = {"verdict": v, "estimate": mu, "p_raw": card["multiple_testing"]["p_raw"], "p_holm": holm,
                    "failed_checks": bad, "economic_ok": bool(econ), "gate_verdict": card.get("verdict")}
    return out


def record() -> None:
    from ai_trader.research.hypotheses import record as rec

    ev = json.loads((OUT / "eval.json").read_text(encoding="utf-8"))
    for hid, v in ev["verdicts"].items():
        rec(hid, "clean_holdout", v["verdict"], {**v, "segment_label": "confirmation 2026-11-01..2026-12-07",
                                                  "card": f"data/research/tsx/out/cards/{hid}_confirmation.json"},
            note="TSX confirmation segment (all SPCX history is after the knowledge cutoff; no llm_in_sample exists). "
                 "Overall support additionally needs the forward segment.",
            data="Bybit public v5 SPCXUSDT / TSLAUSDT perps (last + index klines, funding); src/ai_trader/research/tsx/study.py")


if __name__ == "__main__":
    if sys.argv[1:2] == ["run"]:
        r = run()
        for hid in FAMILY:
            print(hid, r[hid].get("summary_line"))
        print(json.dumps(r["verdicts"], indent=1))
    elif sys.argv[1:2] == ["record"]:
        record()
