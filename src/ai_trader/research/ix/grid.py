"""IX study 3: downside short grid on weak alts (H-IX-17..19) and drawdown-aware sizing.

    uv run python -m ai_trader.research.ix.grid sessions   # session starts + AR centre + t-GARCH sigma (resumable cache)
    uv run python -m ai_trader.research.ix.grid sim        # 8 variants x (D10 grid, unfiltered grid, short-and-hold)
    uv run python -m ai_trader.research.ix.grid test       # H-IX-17..19 + sizing

Mechanics as registered (research/hypotheses_pending/IX.yaml, DOWNSIDE GRID header).
"""

from __future__ import annotations

import json
import sys
import warnings

import numpy as np
import pandas as pd

from ai_trader.research.ix import common as C

VARIANTS = [(k, m, J) for k in (0.5, 1.0) for m in (0.5, 1.0) for J in (3, 5)]
STRESS_SLIP_BP = 10.0
ABS_CAP = np.log(1.08)
SES = C.OUT / "grid_sessions.parquet"


def _garch_day(r5: np.ndarray) -> tuple[float, float, float, float] | None:
    from arch import arch_model
    x = r5 * 100
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = arch_model(x, mean="Zero", vol="GARCH", p=1, q=1, dist="t", rescale=False).fit(disp="off", show_warning=False)
        p = res.params
        om, a, b, nu = float(p["omega"]), float(p["alpha[1]"]), float(p["beta[1]"]), float(p["nu"])
        if not (np.isfinite(om) and a + b < 0.9999 and om > 0):
            return None
        return om, a, b, nu
    except Exception:  # noqa: BLE001
        return None


def _ses_files() -> list:
    return sorted(C.OUT.glob("grid_sessions*.parquet"))


def sessions(shard: int = -1, nshard: int = 1) -> pd.DataFrame:
    """All candidate session starts (every eligible symbol in a confirmed downtrend at a 4h close), with centre and sigma.
    Resumable and shardable: shard k of n writes grid_sessions_<k>.parquet; symbols present in any cache file are skipped."""
    P = pd.read_parquet(C.OUT / "panel_daily.parquet", columns=["date", "sym", "S", "dec"])
    P = P[P.date >= C.START_1M]
    out_path = SES if shard < 0 else C.OUT / f"grid_sessions_{shard}.parquet"
    done = set()
    parts = []
    for f in _ses_files():
        old = pd.read_parquet(f)
        done |= set(old.sym.unique())
        if f == out_path:
            parts.append(old)
    for n_, sym in enumerate(C.syms()):
        if sym in done or (shard >= 0 and n_ % nshard != shard):
            continue
        d = C.k1m(sym)
        el = P[P.sym == sym].set_index("date")
        if d.empty or el.empty:
            continue
        c1h = d.close.resample("1h").last()
        c1h.index = c1h.index + pd.Timedelta(hours=1)                 # value known at the hour end
        ema = np.log(c1h).ewm(span=24, adjust=False).mean()
        c5 = d.close.resample("5min").last()
        c5.index = c5.index + pd.Timedelta(minutes=5)
        r5 = np.log(c5).diff()
        starts = c1h.index[(c1h.index.hour % 4 == 0) & (c1h.index >= C.START_1M + pd.Timedelta(days=14))
                           & (c1h.index <= C.END - pd.Timedelta(hours=1))]
        rows = []
        gcache: dict = {}
        for T in starts:
            day = T.floor("D")
            if day not in el.index or not np.isfinite(el.loc[day, "S"]):
                continue
            cT = c1h.get(T)
            c7 = c1h.get(T - pd.Timedelta(days=7))
            if cT is None or c7 is None or not np.isfinite(cT) or not np.isfinite(c7):
                continue
            if not (np.log(cT) < ema.get(T) and np.log(cT / c7) < 0):
                continue
            # t-GARCH fitted per symbol per UTC day on the previous 14 days of 5m returns, filtered to T
            if day not in gcache:
                w = r5[(r5.index > day - pd.Timedelta(days=14)) & (r5.index <= day)].dropna().to_numpy()
                gcache[day] = _garch_day(w) if len(w) > 2000 else None
            par = gcache[day]
            hist = r5[(r5.index > day - pd.Timedelta(days=14)) & (r5.index <= T)].dropna().to_numpy()
            if len(hist) < 500:
                continue
            if par is not None:
                om, a, b, nu = par
                from scipy.signal import lfilter
                x = hist * 100
                # s2_{t+1} = om + a e_t^2 + b s2_t, started at the sample variance; last value = 1-step-ahead variance at T
                y, _zf = lfilter([1.0], [1.0, -b], om + a * x * x, zi=[b * np.var(x)])
                s2 = float(y[-1])
                f, tot = s2, 0.0
                for _ in range(12):
                    tot += f
                    f = om + (a + b) * f
                sig_h = np.sqrt(tot) / 100
                src = "tgarch"
            else:
                lam = 0.97
                s2 = pd.Series(hist ** 2).ewm(alpha=1 - lam, adjust=False).mean().iloc[-1]
                sig_h = float(np.sqrt(12 * s2))
                src = "ewma"
            # AR(1) with constant on the last 7 days of 5m returns, 12-step cumulative forecast
            w7 = hist[-2016:]
            y, xx = w7[1:], w7[:-1]
            X = np.column_stack([np.ones_like(xx), xx])
            beta = np.linalg.lstsq(X, y, rcond=None)[0]
            a0, phi = float(beta[0]), float(np.clip(beta[1], -0.99, 0.99))
            mu = a0 / (1 - phi)
            cum = sum(mu + phi ** k * (hist[-1] - mu) for k in range(1, 13))
            rows.append({"sym": sym, "T": T, "close": float(cT), "centre": float(np.log(cT) + cum), "sig_h": float(sig_h),
                         "src": src, "phi": phi, "S": float(el.loc[day, "S"]), "dec": float(el.loc[day, "dec"])})
        if rows:
            parts.append(pd.DataFrame(rows))
            pd.concat(parts, ignore_index=True).to_parquet(out_path, compression="zstd", index=False)
        print(sym, len(rows), flush=True)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def _first(mask: np.ndarray, start: int) -> int:
    if start >= len(mask):
        return -1
    i = np.argmax(mask[start:])
    return start + int(i) if mask[start + i] else -1


def sim_one(o, h, l, c, fund_t, fund_r, ses, k, m, J, hs_bp) -> dict:
    """One session on 1m arrays covering [T, T + 24h). Units: P&L per J notional units (fraction of notional)."""
    start = ses["close"]
    cen, sg = ses["centre"], ses["sig_h"]
    n = len(c)
    stop_px = start * np.exp((J + 1) * k * sg)
    stop_mask = (h >= stop_px) | (h >= start * np.exp(ABS_CAP))
    sb = _first(stop_mask, 0)
    end = sb if sb >= 0 else n          # bars [0, end) are normal; bar `end` (if a stop) is the stop bar
    slip = (hs_bp + STRESS_SLIP_BP) * 1e-4
    tk = (C.TAKER + hs_bp + C.SLIP_FLOOR) * 1e-4
    pnl = 0.0
    fills = 0
    open_units: list[tuple[float, int]] = []        # (entry price, bar of entry) still open at end / stop
    fund_pnl = 0.0
    for j in range(1, J + 1):
        L = np.exp(cen + k * j * sg)
        tp = L * np.exp(-m * sg)
        up = h[:end] >= L * (1 + 1e-4)
        dn = l[:end] <= tp * (1 - 1e-4)
        pos = 0
        while True:
            f = _first(up, pos)
            if f < 0:
                break
            fills += 1
            b = _first(dn, f + 1)
            if b < 0:
                open_units.append((L, f))
                break
            pnl += (L - tp) / L - 2 * C.MAKER * 1e-4
            # funding while open
            sel = (fund_t > f) & (fund_t <= b)
            fund_pnl += float(np.sum(fund_r[sel] * c[np.minimum(fund_t[sel], n - 1)] / L))
            pos = b + 1
        else:
            pass
        if sb >= 0 and not any(u[0] == L for u in open_units):
            # armed at the stop bar: against the grid, it fills if the stop bar's high reaches it
            if h[sb] >= L * (1 + 1e-4):
                open_units.append((L, sb))
                fills += 1
    if sb >= 0:
        px = h[sb] * (1 + slip)
        close_bar = sb
        stopped = True
    else:
        px = c[n - 1] * (1 + hs_bp * 1e-4 + C.SLIP_FLOOR * 1e-4)
        close_bar = n - 1
        stopped = False
    for L, f in open_units:
        pnl += (L - px) / L - C.MAKER * 1e-4 - C.TAKER * 1e-4
        sel = (fund_t > f) & (fund_t <= close_bar)
        fund_pnl += float(np.sum(fund_r[sel] * c[np.minimum(fund_t[sel], n - 1)] / L))
    mae = float(np.log(np.max(h[: (sb + 1 if sb >= 0 else n)]) / start))
    _ = tk
    return {"pnl": (pnl + fund_pnl) / J, "fund": fund_pnl / J, "fills": fills, "stopped": stopped,
            "open_at_end": len(open_units), "mae": mae}


def sim_hold(h, c, fund_t, fund_r, ses, k, J, hs_bp) -> dict:
    start = ses["close"]
    n = len(c)
    stop_px = start * np.exp((J + 1) * k * ses["sig_h"])
    sb = _first((h >= stop_px) | (h >= start * np.exp(ABS_CAP)), 0)
    tk = (C.TAKER + hs_bp + C.SLIP_FLOOR) * 1e-4
    entry = start * (1 - tk)                        # sell at the close minus taker cost
    if sb >= 0:
        px, cb = h[sb] * (1 + (hs_bp + STRESS_SLIP_BP) * 1e-4) * (1 + C.TAKER * 1e-4), sb
    else:
        px, cb = c[n - 1] * (1 + tk), n - 1
    sel = (fund_t > 0) & (fund_t <= cb)
    fund = float(np.sum(fund_r[sel] * c[np.minimum(fund_t[sel], n - 1)] / start))
    return {"pnl": (entry - px) / start + fund, "stopped": sb >= 0}


def sim() -> pd.DataFrame:
    S = pd.concat([pd.read_parquet(f) for f in _ses_files()], ignore_index=True).drop(columns=["S", "dec"])
    S = S.drop_duplicates(["sym", "T"])
    # S / decile from the final daily panel (the session cache was built per symbol, possibly before every symbol existed)
    P = pd.read_parquet(C.OUT / "panel_daily.parquet", columns=["date", "sym", "S", "dec"])
    S["date"] = S["T"].dt.floor("D")
    S = S.merge(P, on=["date", "sym"], how="inner").dropna(subset=["S"])
    hs = C.half_spread()
    out = []
    for sym, g in S.groupby("sym"):
        d = C.k1m(sym)
        fu = C.funding(sym)
        ft = fu.ts.values.astype("datetime64[ns]") if len(fu) else np.array([], dtype="datetime64[ns]")
        fr = fu.rate.to_numpy() if len(fu) else np.array([])
        idx = d.index.values.astype("datetime64[ns]")
        o, h, l, c = (d[k].to_numpy("float64") for k in ("open", "high", "low", "close"))
        busy = {v: pd.Timestamp(0, tz="UTC") for v in range(len(VARIANTS))}
        busy_u = dict(busy)
        for r in g.sort_values("T").itertuples():
            i0 = np.searchsorted(idx, np.datetime64(r.T.tz_convert(None)))
            i1 = min(i0 + 1440, len(c))
            if i1 - i0 < 60:
                continue
            ft_i = np.searchsorted(idx, ft[(ft > idx[i0]) & (ft < idx[i1 - 1])]) - i0
            fr_i = fr[(ft > idx[i0]) & (ft < idx[i1 - 1])]
            ses = {"close": r.close, "centre": r.centre, "sig_h": r.sig_h}
            for vi, (k, m, J) in enumerate(VARIANTS):
                for book, filt in (("D10", r.dec == 10), ("ALL", True)):
                    bz = busy if book == "D10" else busy_u
                    if not filt or r.T < bz[vi]:
                        continue
                    res = sim_one(o[i0:i1], h[i0:i1], l[i0:i1], c[i0:i1], ft_i, fr_i, ses, k, m, J, hs.get(sym, 5.0))
                    hold = sim_hold(h[i0:i1], c[i0:i1], ft_i, fr_i, ses, k, J, hs.get(sym, 5.0))
                    end_bar = i0 + (1440 if not res["stopped"] else 0)
                    if res["stopped"]:
                        sb = _first((h[i0:i1] >= r.close * np.exp((J + 1) * k * r.sig_h)) | (h[i0:i1] >= r.close * np.exp(ABS_CAP)), 0)
                        end_bar = i0 + sb
                    t_end = pd.Timestamp(idx[min(end_bar, len(idx) - 1)], tz="UTC")
                    bz[vi] = t_end + pd.Timedelta(minutes=1)
                    out.append({"sym": sym, "T": r.T, "t_end": t_end, "variant": vi, "book": book, "dec": r.dec,
                                "sig_h": r.sig_h, **res, "hold_pnl": hold["pnl"], "hold_stopped": hold["stopped"]})
        print(sym, len(g), flush=True)
    R = pd.DataFrame(out)
    R["blk"] = C.block(R["T"])
    R.to_parquet(C.OUT / "grid_results.parquet", compression="zstd", index=False)
    return R


def test() -> dict:
    R = pd.read_parquet(C.OUT / "grid_results.parquet")
    R["day"] = R.t_end.dt.floor("D")
    pre = R[R.blk != "val"]
    sel = []
    for vi, (k, m, J) in enumerate(VARIANTS):
        x = pre[(pre.variant == vi) & (pre.book == "D10")].pnl
        sel.append({"variant": vi, "k": k, "m": m, "J": J, "pre_mean": x.mean(), "pre_sr": x.mean() / x.std(), "pre_n": len(x)})
        for b in ("ins", "disc", "val"):
            xb = R[(R.variant == vi) & (R.book == "D10") & (R.blk == b)].pnl
            C.log_trial("grid", f"k{k}_m{m}_J{J}_{b}", {"mean": xb.mean(), "n": len(xb), "sr": xb.mean() / xb.std() if len(xb) > 2 else np.nan})
    Sv = pd.DataFrame(sel)
    best = int(Sv.sort_values("pre_sr", ascending=False).iloc[0].variant)
    k, m, J = VARIANTS[best]
    res = {"variants": Sv.to_dict("records"), "pick": {"variant": best, "k": k, "m": m, "J": J}}
    V = R[R.variant == best]
    D = V[V.book == "D10"]
    A = V[V.book == "ALL"]
    days = pd.date_range(R.day.min(), R.day.max(), freq="D")

    def daily_sum(x):
        return x.groupby("day").pnl.sum().reindex(days, fill_value=0.0)
    ds = daily_sum(D)
    bb = C.block(ds.index)
    res["H-IX-17"] = {k_: C.nw(ds.values[bb == k_], 3) for k_ in ("ins", "disc", "val")}
    dm = D.groupby("day").pnl.mean() - A.groupby("day").pnl.mean()
    dm = dm.dropna()
    bb = C.block(dm.index)
    res["H-IX-18"] = {k_: C.nw(dm.values[bb == k_], 3) for k_ in ("ins", "disc", "val")}
    gh = (D.pnl - D.hold_pnl).groupby(D.day).mean()
    bb = C.block(gh.index)
    res["H-IX-19"] = {k_: C.nw(gh.values[bb == k_], 3) for k_ in ("ins", "disc", "val")}
    desc = {}
    for name, X in (("D10_grid", D), ("ALL_grid", A)):
        for b in ("ins", "disc", "val"):
            q = X[X.blk == b]
            if q.empty:
                continue
            desc[f"{name}_{b}"] = {"sessions": len(q), "mean": q.pnl.mean(), "median": q.pnl.median(), "q01": q.pnl.quantile(0.01),
                                   "worst": q.pnl.min(), "stop_rate": q.stopped.mean(), "hold_mean": q.hold_pnl.mean(),
                                   "hold_q01": q.hold_pnl.quantile(0.01), "hold_worst": q.hold_pnl.min(),
                                   "fund_mean": q.fund.mean(), "fills_mean": q.fills.mean(),
                                   "mae_q99": float(np.expm1(q.mae.quantile(0.99))), "mae_max": float(np.expm1(q.mae.max())),
                                   "sr_session": q.pnl.mean() / q.pnl.std(), "hold_sr_session": q.hold_pnl.mean() / q.hold_pnl.std()}
    res["describe"] = desc
    # drawdown-aware sizing: per-session loss in notional fraction, 99th percentile before validation and incl. validation
    pre_loss = -D[D.blk != "val"].pnl.quantile(0.01)
    all_loss = -D.pnl.quantile(0.01)
    worst = -D.pnl.min()
    gap = D[D.stopped]
    res["sizing"] = {"loss_q99_pre_val": pre_loss, "loss_q99_all": all_loss, "worst_session_loss": worst,
                     "notional_for_2usd_q99_pre": 2.0 / pre_loss if pre_loss > 0 else np.nan,
                     "notional_for_2usd_q99_all": 2.0 / all_loss if all_loss > 0 else np.nan,
                     "notional_for_2usd_worst": 2.0 / worst if worst > 0 else np.nan,
                     "stopped_sessions": int(len(gap)),
                     "dsr_pick": C.deflated_sharpe(float(Sv.loc[best, "pre_sr"]), int(Sv.loc[best, "pre_n"]), len(VARIANTS),
                                                   sr_var=float(Sv.pre_sr.var()))}
    eq = ds.cumsum().rename("grid_D10").to_frame()
    eq["hold_D10"] = D.groupby("day").hold_pnl.sum().reindex(days, fill_value=0).cumsum()
    eq["grid_ALL"] = daily_sum(A).cumsum()
    C.save_out("grid_equity", eq.reset_index().rename(columns={"index": "day"}))
    C.save_out("grid_tests", res)
    return res


def stress() -> dict:
    """Largest squeezes per symbol (max log run-up from a window's starting close to its max high, rolling) for 15 min / 1 h /
    4 h / 24 h, pre-validation vs validation; descriptive, feeds the forward sizing (incl. this week's UAI / CKB / BTW)."""
    rows = []
    for sym in C.syms():
        d = C.k1m(sym)
        if d.empty:
            continue
        lc = np.log(d.close)
        lh = np.log(d.high)
        for w, nm in ((15, "15m"), (60, "1h"), (240, "4h"), (1440, "24h")):
            ru = lh[::-1].rolling(w, min_periods=1).max()[::-1].shift(-1) - lc   # max high over the next w minutes vs close
            for b in ("pre", "val"):
                m = (d.index >= C.VAL) if b == "val" else (d.index < C.VAL)
                x = ru[m].dropna()
                if x.empty:
                    continue
                i = x.idxmax()
                rows.append({"sym": sym, "window": nm, "blk": b, "max_runup": float(np.expm1(x.max())), "at": str(i),
                             "q999": float(np.expm1(x.quantile(0.999)))})
    R = pd.DataFrame(rows)
    C.save_out("squeeze_stress", R)
    out = {}
    for (w, b), g in R.groupby(["window", "blk"]):
        out[f"{w}_{b}"] = {"q99_of_symbol_max": float(g.max_runup.quantile(0.99)), "median_symbol_max": float(g.max_runup.median()),
                           "top5": g.nlargest(5, "max_runup")[["sym", "max_runup", "at"]].to_dict("records")}
    named = R[R.sym.isin(["UAIUSDT", "CKBUSDT", "BTWUSDT"])]
    out["named"] = named.to_dict("records")
    C.save_out("squeeze_stress_summary", out)
    return out


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "sessions" and len(sys.argv) > 3:
        r = sessions(int(sys.argv[2]), int(sys.argv[3]))
    else:
        r = {"sessions": sessions, "sim": sim, "test": test, "stress": stress}[cmd]()
    if isinstance(r, dict):
        print(json.dumps(r, indent=1, default=float)[:6000])
