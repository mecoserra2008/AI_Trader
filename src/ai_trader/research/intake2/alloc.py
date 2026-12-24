"""INTAKE2 daily / monthly allocation candidates (rules in research/hypotheses_pending/INTAKE2.yaml):

  PH   pre-holiday effect (S17): long the trading day before a scheduled US market holiday.
  VAA  Vigilant Asset Allocation G4 (S11, Keller-Keuning; Allocate Smartly description).
  CT   Carver stock / bond relative-momentum risk-weight tilt (S28).
  GTT  growth-trend timing (S12, Philosophical Economics) with ALFRED vintages of UNRATE / PAYEMS (lake).

    python -m ai_trader.research.intake2.alloc [ph vaa ct gtt]   -> data/research/intake2/*.parquet
"""

from __future__ import annotations

import math
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "data" / "research" / "intake2"
EXT = ROOT / "data" / "raw" / "ext"
EXT1 = EXT / "intake1"
SEED = 20261224
LAST_DAY = pd.Timestamp("2026-12-23")

# scheduled-holiday detection excludes these UNSCHEDULED closures (not known in advance)
UNSCHEDULED = {date(1972, 12, 28), date(1973, 1, 25), date(1977, 7, 14), date(1985, 9, 27), date(1994, 4, 27),
               date(2001, 9, 11), date(2001, 9, 12), date(2001, 9, 13), date(2001, 9, 14), date(2004, 6, 11),
               date(2007, 1, 2), date(2012, 10, 29), date(2012, 10, 30), date(2018, 12, 5), date(2025, 1, 9)}


def yf(path: Path, col: str = "adj_close") -> pd.Series:
    d = pl.read_parquet(path).to_pandas()
    s = pd.Series(d[col].to_numpy(), index=pd.to_datetime(d["ts"]).dt.tz_localize(None).dt.normalize())
    s = s[~s.index.duplicated(keep="last")].sort_index().astype(float).dropna()
    return s[s.index <= LAST_DAY]                 # 2026-12-24 is a partial session at download time


def rf_daily() -> pd.Series:
    irx = yf(EXT1 / "IDX_IRX_1d.parquet", "close") / 100
    return (1 + irx) ** (1 / 252) - 1


def save(name: str, df: pd.DataFrame) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT / f"{name}.parquet")
    print(name, df.shape, flush=True)


# ====================================================================== PH
def preholiday_days(trading: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Trading day t whose next weekday is a non-trading day that is not an unscheduled closure."""
    tset = set(trading)
    out = []
    for t in trading:
        nxt = t + pd.Timedelta(days=3 if t.dayofweek == 4 else 1)
        if nxt.dayofweek >= 5:
            continue
        if nxt <= trading[-1] and nxt not in tset and nxt.date() not in UNSCHEDULED:
            out.append(t)
    return pd.DatetimeIndex(out)


PH_INST = {"IVV": EXT / "IVV_1d.parquet", "QQQ": EXT1 / "QQQ_1d.parquet", "IWM": EXT1 / "IWM_1d.parquet",
           "DIA": EXT1 / "DIA_1d.parquet", "GSPC": EXT1 / "IDX_GSPC_1d.parquet"}
PH_W = (1, 2, 3)
PH_COST = 2e-4                                    # round trip per episode (1 bp per side)


def run_ph() -> None:
    gspc_c = yf(PH_INST["GSPC"], "close")
    trading = gspc_c.index[gspc_c.index >= "1970-01-01"]
    ph = preholiday_days(trading)
    cols = {}
    pos = {d: i for i, d in enumerate(trading)}
    for inst, p in PH_INST.items():
        px = yf(p, "close" if inst == "GSPC" else "adj_close")
        px = px[px.index >= "1970-01-01"]
        r = px.pct_change()
        for w in PH_W:
            s = pd.Series(0.0, index=px.index)
            for t in ph:
                if t not in px.index:
                    continue
                i = px.index.get_loc(t)
                if i - w < 0:
                    continue
                ret = px.iloc[i] / px.iloc[i - w] - 1 - PH_COST
                s.iloc[i] = ret                                  # booked on the pre-holiday day
            s[px.index < px.index[0] + pd.Timedelta(days=10)] = np.nan
            cols[f"{inst}_W{w}"] = s
        cols[f"{inst}_ret"] = r
    df = pd.DataFrame(cols)
    df["is_ph"] = df.index.isin(ph)
    # crypto analogue: BTC UTC-day return on US pre-holiday days (Binance 1m -> daily closes)
    from ai_trader.research.xvb import data as X
    ms, A = X.binance_1m("BTCUSDT")
    n0 = len(ms) // 1440
    C = A["C"][: n0 * 1440].reshape(n0, 1440)[:, -1].astype(float)
    O = A["O"][: n0 * 1440].reshape(n0, 1440)[:, 0].astype(float)
    days = pd.date_range(pd.Timestamp(ms[0], unit="ms").normalize(), periods=n0, freq="D")
    btc = pd.Series(np.log(C / O), index=days)
    btc = btc[btc.index <= LAST_DAY]
    b = pd.Series(np.where(btc.index.isin(ph), btc - 2 * (5.5e-4 + 0.5e-4), 0.0), index=days)
    save("ph", df)
    save("ph_btc", pd.DataFrame({"btc_ph": b, "btc_ret": btc}))
    save("ph_days", pd.DataFrame({"ph": ph}))


# ====================================================================== monthly holdings engine
def month_ends(idx: pd.DatetimeIndex) -> list[pd.Timestamp]:
    s = pd.Series(idx, index=idx)
    return list(s.groupby([idx.year, idx.month]).max())


def hold_engine(P: pd.DataFrame, weights: dict[pd.Timestamp, pd.Series], rf: pd.Series, cost: float = 5e-4) -> pd.Series:
    """Daily net returns of monthly target weights decided at signal date s and executed at the close of s+1; drift
    between executions; unassigned weight earns the T-bill; cost per side on traded weight."""
    idx = P.index
    R = P.pct_change(fill_method=None)
    pos = {d: i for i, d in enumerate(idx)}
    sigs = sorted(weights)
    out = pd.Series(np.nan, index=idx)
    rfd = rf.reindex(idx).ffill().fillna(0.0)
    w_prev = pd.Series(dtype=float)
    for k, s in enumerate(sigs):
        e = pos[s] + 1
        if e >= len(idx):
            break
        e_next = pos[sigs[k + 1]] + 1 if k + 1 < len(sigs) and pos[sigs[k + 1]] + 1 < len(idx) else len(idx) - 1
        w = weights[s]
        allc = sorted(set(w.index) | set(w_prev.index))
        tv = float(np.abs(w.reindex(allc).fillna(0) - w_prev.reindex(allc).fillna(0)).sum())
        if pd.isna(out.iat[e]):
            out.iat[e] = 0.0
        out.iat[e] -= tv * cost
        seg = idx[e + 1: e_next + 1]
        if not len(seg):
            continue
        cash0 = 1.0 - float(w.sum())
        rr = R.loc[seg, w.index].fillna(0.0) if len(w) else pd.DataFrame(index=seg)
        V = (1 + rr).cumprod().mul(w, axis=1) if len(w) else pd.DataFrame(index=seg)
        Vc = cash0 * (1 + rfd.loc[seg]).cumprod()
        tot = (V.sum(axis=1) if len(w) else 0.0) + Vc
        prev = pd.concat([pd.Series([1.0], index=[idx[e]]), tot.iloc[:-1]])
        prev.index = seg
        out.loc[seg] = (tot / prev.values - 1).values
        last = (V.iloc[-1] if len(w) else pd.Series(dtype=float))
        w_prev = last / float(tot.iloc[-1]) if len(w) else pd.Series(dtype=float)
    return out


# ====================================================================== VAA
VAA_OFF = ["IVV", "EFA", "EEM", "AGG"]
VAA_DEF = ["LQD", "IEF", "SHY"]
VAA_MOM = ("W", "E", "M12")
VAA_B = (1, 2)
VAA_T = (1, 2)
VAA_PRIMARY = ("W", 1, 1)


def _etf_panel(names) -> pd.DataFrame:
    p = {n: (EXT / f"{n}_1d.parquet" if (EXT / f"{n}_1d.parquet").exists() and n == "IVV" else EXT1 / f"{n}_1d.parquet") for n in names}
    P = pd.concat({n: yf(f) for n, f in p.items()}, axis=1).dropna()
    return P


def vaa_score(Pm: pd.DataFrame, mom: str) -> pd.DataFrame:
    r = {k: Pm / Pm.shift(k) - 1 for k in (1, 3, 6, 12)}
    if mom == "W":
        return 12 * r[1] + 4 * r[3] + 2 * r[6] + r[12]
    if mom == "E":
        return (r[1] + r[3] + r[6] + r[12]) / 4
    return r[12]


def vaa_weights(P: pd.DataFrame, mom: str, B: int, T: int, rng=None, mode: str = "rule") -> dict:
    me = month_ends(P.index)
    Pm = P.loc[me]
    S = vaa_score(Pm, mom)
    out = {}
    for s in me:
        row = S.loc[s]
        if row[VAA_OFF + VAA_DEF].isna().any():
            continue
        bad = int((row[VAA_OFF] <= 0).sum())
        if mode == "random_all":
            pick = [rng.choice(VAA_OFF + VAA_DEF)]
            out[s] = pd.Series(1.0, index=pick)
            continue
        if bad >= B:
            pick = [rng.choice(VAA_DEF)] if mode == "random" else [row[VAA_DEF].idxmax()]
        else:
            pick = list(rng.choice(VAA_OFF, size=T, replace=False)) if mode == "random" else list(row[VAA_OFF].sort_values(ascending=False).index[:T])
        out[s] = pd.Series(1.0 / len(pick), index=pick)
    return out


def run_vaa() -> None:
    P = _etf_panel(VAA_OFF + VAA_DEF)
    rf = rf_daily()
    cols = {}
    for m in VAA_MOM:
        for B in VAA_B:
            for T in VAA_T:
                cols[f"{m}_B{B}_T{T}"] = hold_engine(P, vaa_weights(P, m, B, T), rf)
    me = month_ends(P.index)
    first = min(vaa_weights(P, *VAA_PRIMARY))
    w6040 = {s: pd.Series({"IVV": 0.6, "IEF": 0.4}) for s in me if s >= first}
    cols["b6040"] = hold_engine(P, w6040, rf)
    cols["ivv"] = P["IVV"].pct_change()
    cols["rf"] = rf.reindex(P.index).ffill()
    df = pd.DataFrame(cols)
    save("vaa", df)
    rng = np.random.default_rng(SEED)
    nul = {}
    for j in range(300):
        nul[f"r{j}"] = hold_engine(P, vaa_weights(P, *VAA_PRIMARY, rng=rng, mode="random"), rf)
    save("vaa_null_random", pd.DataFrame(nul))
    nul = {}
    for j in range(300):
        nul[f"a{j}"] = hold_engine(P, vaa_weights(P, *VAA_PRIMARY, rng=rng, mode="random_all"), rf)
    save("vaa_null_randomall", pd.DataFrame(nul))


# ====================================================================== CT
CT_L = (6, 9, 12)
CT_RW = (0.75, 0.5)
CT_BOND = ("IEF", "TLT")
CT_PRIMARY = (12, 0.75, "IEF")


def ct_weights(P: pd.DataFrame, L: int, rw: float, bond: str, tilt: bool, rng=None) -> dict:
    me = month_ends(P.index)
    Pm = P.loc[me, ["IVV", bond]]
    rm = Pm.pct_change()
    sig = rm.rolling(12, min_periods=12).std() * math.sqrt(12)
    RL = Pm / Pm.shift(L) - 1
    d = RL["IVV"] / sig["IVV"] - RL[bond] / sig[bond]
    out = {}
    hist = []
    for s in me:
        if not (np.isfinite(sig.loc[s]).all() and np.isfinite(d.loc[s])):
            continue
        m = 1.0
        if tilt:
            if len(hist) >= 24:
                f = float(np.clip(10 * d.loc[s] / np.std(hist), -20, 20))
                if rng is not None:
                    f = abs(f) * (1 if rng.random() < 0.5 else -1)      # side randomised independently of the move
                m = 1.04 + 0.44 * f / 20
            else:
                hist.append(float(d.loc[s]))
                continue
        hist.append(float(d.loc[s]))
        rwe = float(np.clip(rw * m, 0.05, 0.95))
        raw = pd.Series({"IVV": rwe / sig.loc[s, "IVV"], bond: (1 - rwe) / sig.loc[s, bond]})
        out[s] = raw / raw.sum()
    return out


def run_ct() -> None:
    P = _etf_panel(["IVV", "IEF", "TLT"])
    rf = rf_daily()
    cols = {}
    for L in CT_L:
        for rw in CT_RW:
            for b in CT_BOND:
                wt = ct_weights(P, L, rw, b, True)
                wf = ct_weights(P, L, rw, b, False)
                wf = {s: v for s, v in wf.items() if s in wt}           # same start as the tilt
                t, f = hold_engine(P, wt, rf, 2e-4), hold_engine(P, wf, rf, 2e-4)
                cols[f"L{L}_rw{rw}_{b}_tilt"] = t
                cols[f"L{L}_rw{rw}_{b}_fixed"] = f
                cols[f"L{L}_rw{rw}_{b}_diff"] = t - f
    cols["rf"] = rf.reindex(P.index).ffill()
    save("ct", pd.DataFrame(cols))
    rng = np.random.default_rng(SEED)
    L, rw, b = CT_PRIMARY
    wf = ct_weights(P, L, rw, b, False)
    base = None
    nul = {}
    for j in range(300):
        wt = ct_weights(P, L, rw, b, True, rng=rng)
        if base is None:
            base = hold_engine(P, {s: v for s, v in wf.items() if s in wt}, rf, 2e-4)
        nul[f"r{j}"] = hold_engine(P, wt, rf, 2e-4) - base
    save("ct_null", pd.DataFrame(nul))


# ====================================================================== GTT
GTT_IND = ("U", "P", "OR", "AND")
GTT_N = (8, 10, 12)
GTT_PRIMARY = ("U", 10)


def asof_series(raw: pd.DataFrame, asof: pd.Timestamp) -> pd.Series:
    """Latest-known value per observation month with known_ts <= asof (vintage reconstruction from revision rows)."""
    x = raw[raw["known_ts"] <= asof]
    if not len(x):
        return pd.Series(dtype=float)
    x = x.sort_values(["event_ts", "known_ts"]).groupby("event_ts").tail(1)
    return pd.Series(x["value"].to_numpy(), index=x["event_ts"].to_numpy()).sort_index()


def macro_signals(me: list[pd.Timestamp]) -> pd.DataFrame:
    d = (pl.scan_parquet(str(ROOT / "data" / "lake" / "alt_series" / "source=fred" / "**" / "*.parquet"))
         .filter(pl.col("series_id").is_in(["UNRATE", "PAYEMS"])).select("series_id", "event_ts", "value", "known_ts").collect().to_pandas())
    d["event_ts"] = pd.to_datetime(d["event_ts"]).dt.tz_localize(None)
    d["known_ts"] = pd.to_datetime(d["known_ts"]).dt.tz_localize(None)
    U = d[d.series_id == "UNRATE"]
    Pp = d[d.series_id == "PAYEMS"]
    rows = []
    for s in me:
        asof = s + pd.Timedelta(hours=23, minutes=59)
        u = asof_series(U, asof)
        p = asof_series(Pp, asof)
        ub = bool(len(u) >= 12 and u.iloc[-1] > u.iloc[-12:].mean())
        pb = bool(len(p) >= 13 and p.iloc[-1] / p.iloc[-13] - 1 < 0)
        rows.append({"s": s, "U": ub, "P": pb, "u_last_obs": u.index[-1] if len(u) else None, "p_last_obs": p.index[-1] if len(p) else None})
    return pd.DataFrame(rows).set_index("s")


def gtt_weights(px: pd.Series, me: list[pd.Timestamp], bad: pd.Series, n: int, sma_only: bool, asset: str) -> dict:
    pm = px.reindex(me)
    sma = pm.rolling(n, min_periods=n).mean()
    out = {}
    for s in me:
        if not np.isfinite(sma.loc[s]) or s not in bad.index:
            continue
        down = pm.loc[s] < sma.loc[s]
        cash = down if sma_only else (down and bool(bad.loc[s]))
        out[s] = pd.Series(dtype=float) if cash else pd.Series({asset: 1.0})
    return out


def run_gtt() -> None:
    gspc = yf(EXT1 / "IDX_GSPC_1d.parquet", "close")
    gspc = gspc[gspc.index >= "1959-01-01"]
    ivv = yf(EXT / "IVV_1d.parquet")
    rf = rf_daily()
    me = [s for s in month_ends(gspc.index) if s >= pd.Timestamp("1960-06-01")]
    M = macro_signals(me)
    ind = {"U": M["U"], "P": M["P"], "OR": M["U"] | M["P"], "AND": M["U"] & M["P"]}
    cols = {}
    P = pd.DataFrame({"GSPC": gspc})
    PI = pd.DataFrame({"IVV": ivv})
    mei = [s for s in month_ends(ivv.index)]
    for n in GTT_N:
        sm = hold_engine(P, gtt_weights(gspc, me, ind["U"], n, True, "GSPC"), rf, 5e-4)
        cols[f"sma{n}"] = sm
        for k in GTT_IND:
            cols[f"{k}_n{n}"] = hold_engine(P, gtt_weights(gspc, me, ind[k], n, False, "GSPC"), rf, 5e-4)
    # total-return robustness on IVV (2000+): primary indicator and SMA-only
    Mi = macro_signals(mei)
    cols_i = {"ivv_gtt": hold_engine(PI, gtt_weights(ivv, mei, Mi["U"], 10, False, "IVV"), rf, 5e-4),
              "ivv_sma10": hold_engine(PI, gtt_weights(ivv, mei, Mi["U"], 10, True, "IVV"), rf, 5e-4),
              "ivv_bh": ivv.pct_change()}
    cols["gspc_bh"] = gspc.pct_change()
    cols["rf"] = rf.reindex(gspc.index).ffill()
    save("gtt", pd.DataFrame(cols))
    save("gtt_ivv", pd.DataFrame(cols_i))
    save("gtt_signals", M.assign(OR=ind["OR"], AND=ind["AND"]).astype({"U": bool, "P": bool}))
    # placebo: circularly shifted macro-bad series (offset >= 24 months), primary cell, diff vs SMA-only
    rng = np.random.default_rng(SEED)
    bad = ind["U"].astype(bool)
    base = cols["sma10"]
    nul = {}
    for j in range(300):
        off = int(rng.integers(24, len(bad) - 24))
        sh = pd.Series(np.roll(bad.to_numpy(), off), index=bad.index)
        nul[f"r{j}"] = hold_engine(P, gtt_weights(gspc, me, sh, 10, False, "GSPC"), rf, 5e-4) - base
    save("gtt_null", pd.DataFrame(nul))


if __name__ == "__main__":
    for g in sys.argv[1:] or ["ph", "vaa", "ct", "gtt"]:
        {"ph": run_ph, "vaa": run_vaa, "ct": run_ct, "gtt": run_gtt}[g]()
