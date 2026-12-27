"""INTAKE3 flow build from the Deribit signed ticks (read only): dealer gamma GEX (H-IN3-01..04, D-IN3-2) and the net
vega buying pressure NBP (H-IN3-05/06, D-IN3-4), one row per day D at D 08:00 UTC.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/ops/governor.py run --mb 800 --slots light --threads 1 --name in3_gex -- \
        .venv/Scripts/python.exe -W ignore -m ai_trader.research.intake3.gex
      -> data/research/intake3/flow_<coin>.parquet

Customer = taker (side +1 = buyer-initiated). Customer position per instrument = cumulative side x amount from the first tick
file (2024-11-21); instruments listed earlier start at 0. Dealer dollar gamma per 1 % move G = - sum pos x Gamma x S^2 x 0.01.
"""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd

from ai_trader.research.intake3 import common as C

STATE_COLS = ["pos", "pos_nb", "iv", "iv_ts", "first_day", "exp_ms", "K", "cp"]


def load_day(coin: str, d: date) -> pd.DataFrame | None:
    f = C.TICKS / coin.lower() / f"{d:%Y-%m-%d}.parquet"
    if not f.exists():
        return None
    x = pd.read_parquet(f, columns=["ts", "instrument", "exp_ms", "K", "cp", "iv", "index", "side", "amount", "block", "combo"])
    return x.sort_values("ts", kind="stable").reset_index(drop=True)


def apply(state: pd.DataFrame, x: pd.DataFrame, d: date) -> pd.DataFrame:
    """Fold prints x into the per-instrument state (positions, last iv, first-seen day, contract terms)."""
    if x is None or not len(x):
        return state
    x = x.assign(q=x.side.astype(float) * x.amount.astype(float))
    x["q_nb"] = np.where(x.block | x.combo, 0.0, x.q)
    g = x.groupby("instrument", sort=False)
    agg = pd.DataFrame({"dq": g.q.sum(), "dq_nb": g.q_nb.sum(), "exp_ms": g.exp_ms.last(), "K": g.K.last(), "cp": g.cp.last()})
    xv = x[np.isfinite(x.iv) & (x.iv > 0)]
    lv = xv.groupby("instrument", sort=False).agg(iv=("iv", "last"), iv_ts=("ts", "last"))
    agg = agg.join(lv, how="left")
    new = agg.index.difference(state.index)
    if len(new):
        add = pd.DataFrame({"pos": 0.0, "pos_nb": 0.0, "iv": np.nan, "iv_ts": np.nan, "first_day": pd.Timestamp(d),
                            "exp_ms": agg.loc[new, "exp_ms"], "K": agg.loc[new, "K"], "cp": agg.loc[new, "cp"]}, index=new)
        state = pd.concat([state, add[STATE_COLS]]) if len(state) else add[STATE_COLS].copy()
    state.loc[agg.index, "pos"] += agg.dq
    state.loc[agg.index, "pos_nb"] += agg.dq_nb
    hv = agg.iv.notna()
    state.loc[agg.index[hv], "iv"] = agg.iv[hv]
    state.loc[agg.index[hv], "iv_ts"] = agg.iv_ts[hv]
    return state


def snapshot(state: pd.DataFrame, t_ms: int, S: float) -> dict:
    live = state[(state.exp_ms > t_ms) & state.iv.notna()]
    if not len(live) or not np.isfinite(S):
        return {}
    tau = (live.exp_ms.to_numpy(float) - t_ms) / (365.0 * C.DAY_MS)
    gam = C.bs_gamma(S, live.K.to_numpy(float), live.iv.to_numpy(float) / 100.0, tau)
    dg = gam * S * S * 0.01                     # USD delta change per 1 % move, per coin of position
    pos, pos_nb = live.pos.to_numpy(float), live.pos_nb.to_numpy(float)
    cov = (live.first_day >= pd.Timestamp(C.COVER0)).to_numpy()
    near = (tau <= 30 / 365.0)
    a = np.abs(pos * dg)
    return {"G": float(-(pos * dg).sum()), "G_cov": float(-(pos * dg)[cov].sum()), "G_nb": float(-(pos_nb * dg).sum()),
            "G_near": float(-(pos * dg)[near].sum()), "share_pre": float(a[~cov].sum() / a.sum()) if a.sum() > 0 else np.nan,
            "n_live": int(len(live)), "gross_cust_gamma": float(a.sum())}


def nbp(x: pd.DataFrame) -> tuple[float, float]:
    """(NBP excl. blocks / combos, NBP incl.) in USD per vol point over the prints x."""
    if x is None or not len(x):
        return 0.0, 0.0
    tau = (x.exp_ms.to_numpy(float) - x.ts.to_numpy(float)) / (365.0 * C.DAY_MS)
    v = C.bs_vega(x["index"].to_numpy(float), x.K.to_numpy(float), x.iv.to_numpy(float) / 100.0, np.maximum(tau, 1e-6)) / 100.0
    s = x.side.to_numpy(float) * x.amount.to_numpy(float) * v
    nb = ~(x.block.to_numpy() | x.combo.to_numpy())
    return float(np.nansum(s[nb])), float(np.nansum(s))


def build(coin: str) -> pd.DataFrame:
    state = pd.DataFrame(columns=STATE_COLS)
    state = state.astype({"pos": float, "pos_nb": float, "iv": float, "iv_ts": float, "exp_ms": "int64", "K": float, "cp": "int8"})
    files = sorted((C.TICKS / coin.lower()).glob("*.parquet"))
    days = [date.fromisoformat(f.stem) for f in files]
    rows = []
    carry = None                                  # prints of day D-1 after 08:00 (NBP window part 1)
    for d in days:
        x = load_day(coin, d)
        t8 = C.ms_of(d, 8)
        pre = x[x.ts < t8] if x is not None else None
        post = x[x.ts >= t8] if x is not None else None
        state = apply(state, pre, d)
        S = float(pre["index"].iloc[-1]) if pre is not None and len(pre) else (float(carry["index"].iloc[-1]) if carry is not None and len(carry) else np.nan)
        snap = snapshot(state, t8, S)
        win = pd.concat([carry, pre]) if carry is not None else pre
        n_nb, n_all = nbp(win)
        rows.append({"day": pd.Timestamp(d), "S": S, **snap, "nbp": n_nb, "nbp_all": n_all,
                     "n_prints_win": int(len(win)) if win is not None else 0})
        state = apply(state, post, d)
        # drop instruments expired more than a day ago (keeps the state small)
        state = state[state.exp_ms > t8 - C.DAY_MS]
        carry = post
        if d.day == 1:
            print(coin, d, len(state), flush=True)
    df = pd.DataFrame(rows)
    df.to_parquet(C.out(f"flow_{coin}.parquet"))
    return df


if __name__ == "__main__":
    for c in C.COINS:
        print(c, build(c).shape, flush=True)
