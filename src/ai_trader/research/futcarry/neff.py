"""D-FUT-NEFF (exact check, descriptive): how many independent bets does the FUT sleeve hold, by era and by VIX term-structure
state?

Units (TRENDSR's V0 futures sleeve, 46 markets, the frozen stored outputs):
  inst    per-instrument net P&L / prior NAV (inst_net_V0 / nav_V0.shift(1)), zero after the market's first position (BOOKX's
          stream definition): the bets the sleeve actually held;
  volret  each market's roll-cleaned daily return r_cc (trendsr.data.roll_frame 'cal', frozen) divided by its trailing 60-day sd
          known at t-1: the markets' own co-movement, independent of the positions;
  class   the six class P&Ls (daily_futures V0_cls_*).
Eras: N1 2005-2012 (the sleeve trades from 2005; the ideation's 2000-2012), N2 2013-2025H1, NGAP 2025H2-2026H1 (reported), NHO
2026-07-01 .. 12-22. Primary: weekly sums (W-FRI; daily closes are asynchronous across time zones), units with >= 104 nonzero
weeks in the era (NGAP 26, NHO 15), pairwise correlations with >= 52 common weeks (NGAP 26, NHO 15; else 0), D-BOOKX-FAM's definitions:
participation ratio (primary), entropy N, n / (1 + (n - 1) mean rho), the largest eigenvalue's share and the ONC cluster count
(ideation14.book._onc_matrix, Ward, k <= min(30, n - 1)); each beside its iid ceiling at the same shape (premise part d).
VIX state (from 2006-07-18): backwardation iff VIX / VIX3M > 1 at the PREVIOUS close (known before the day); daily P&L of the
units split by state within N1 / N2 / NHO, correlations on >= 40 common days per state.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import common as C

TR = C.ROOT / "data" / "research" / "trendsr"


def units() -> dict[str, pd.DataFrame]:
    inst = pd.read_parquet(TR / "inst_net_V0.parquet")
    nav = pd.read_parquet(TR / "nav_V0.parquet")["nav"].shift(1)
    cols = {}
    for c in inst.columns:
        r = (inst[c] / nav).where(inst[c].abs() > 0)
        first = r.first_valid_index()
        if first is None:
            continue
        cols[c] = (inst[c] / nav).loc[first:].fillna(0.0)
    U = {"inst": pd.DataFrame(cols)}
    fut = pd.read_parquet(TR / "daily_futures.parquet")
    U["class"] = fut[[c for c in fut.columns if c.startswith("V0_cls_")]].rename(columns=lambda c: c.replace("V0_cls_", ""))
    from ai_trader.research.trendsr import data as TD

    vr = {}
    for code in U["inst"].columns:
        f = TD.roll_frame(code, mode="cal")
        if f is None or "r_cc" not in f:
            continue
        r = np.log1p(f["r_cc"].astype(float))
        sd = r.rolling(60, min_periods=40).std().shift(1)
        vr[code] = r / sd
    U["volret"] = pd.DataFrame(vr).sort_index()
    U["volret"].index = pd.to_datetime(U["volret"].index).tz_localize(None) if getattr(U["volret"].index, "tz", None) else pd.to_datetime(U["volret"].index)
    return U


def _era(X: pd.DataFrame, era: str) -> pd.DataFrame:
    a, b = C.NEFF_ERAS[era]
    return X.loc[(X.index >= pd.Timestamp(a)) & (X.index < pd.Timestamp(b))]


def era_weekly(X: pd.DataFrame, era: str) -> pd.DataFrame:
    Z = _era(X, era)
    Wk = Z.resample("W-FRI").sum(min_count=1)
    need = C.MIN_ACTIVE_W[era]
    keep = [c for c in Wk.columns if int((Wk[c].fillna(0).abs() > 0).sum()) >= need]
    return Wk[keep].T


def _rho(M: pd.DataFrame, min_p: int) -> tuple[np.ndarray, int]:
    rho = M.corr(min_periods=min_p).to_numpy()
    nz = int(np.isnan(rho[np.triu_indices_from(rho, 1)]).sum())
    rho = np.clip(np.nan_to_num(rho, nan=0.0), -1, 1)
    np.fill_diagonal(rho, 1.0)
    return rho, nz


def cell(M: pd.DataFrame, min_p: int) -> dict:
    """M: observations x units."""
    from ai_trader.research.ideation14 import book as IB

    k = M.shape[1]
    if k < 3:
        return {"units": int(k)}
    rho, nz = _rho(M, min_p)
    e = C.eig_neff(rho)
    onc = IB._onc_matrix(rho, min(30, k - 1)) if k >= 4 else {"n_eff": None}
    return {**e, "units": int(k), "obs": int(M.shape[0]), "pairs_set_to_zero": nz, "onc_n_eff": onc["n_eff"]}


def vix_state() -> pd.Series:
    v = pd.read_parquet(C.ROOT / "data/raw/ext/IDX_VIX_1d.parquet")
    v3 = pd.read_parquet(C.ROOT / "data/raw/ext/IDX_VIX3M_1d.parquet")
    a = pd.Series(v["close"].to_numpy(), index=pd.to_datetime(v["ts"]).dt.tz_localize(None).dt.normalize())
    b = pd.Series(v3["close"].to_numpy(), index=pd.to_datetime(v3["ts"]).dt.tz_localize(None).dt.normalize())
    r = (a / b).dropna()
    return (r > 1.0).shift(1).dropna().astype(bool)        # state known at the previous close


def vix_state_counts() -> dict:
    s = vix_state()
    out = {}
    for era in C.NEFF_ERAS:
        a, b = C.NEFF_ERAS[era]
        x = s.loc[(s.index >= pd.Timestamp(max(a, C.VIX_FROM))) & (s.index < pd.Timestamp(b))]
        out[era] = {"days": int(len(x)), "backwardation_days": int(x.sum())}
    return out


def run() -> dict:
    U = units()
    out = {"weekly": {}, "daily": {}, "vix": {}}
    for kind, X in U.items():
        for era in C.NEFF_ERAS:
            Wk = era_weekly(X, era).T
            out["weekly"][f"{kind}|{era}"] = cell(Wk, min(52, C.MIN_ACTIVE_W[era]))
            Dd = _era(X, era)[list(Wk.columns)] if Wk.shape[1] else _era(X, era).iloc[:, :0]
            out["daily"][f"{kind}|{era}"] = cell(Dd, 60 if era in ("NHO", "NGAP") else 120)
    st = vix_state()
    for kind in ("inst", "volret", "class"):
        X = U[kind]
        for era in ("N1", "N2", "NHO"):
            a, b = C.NEFF_ERAS[era]
            Z = X.loc[(X.index >= pd.Timestamp(max(a, C.VIX_FROM))) & (X.index < pd.Timestamp(b))]
            keep = list(era_weekly(X, era).T.columns)
            Z = Z[keep]
            s = st.reindex(Z.index)
            for name, m in (("backwardation", s == True), ("contango", s == False)):  # noqa: E712
                Zs = Z.loc[m.fillna(False).to_numpy()]
                out["vix"][f"{kind}|{era}|{name}"] = {**cell(Zs, 40), "days": int(len(Zs))}
    C.save("res_neff.json", out)
    return out
