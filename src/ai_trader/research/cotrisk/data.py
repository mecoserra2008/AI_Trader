"""COTRISK data (block COTR, registered f54827f): the COTR-1 weekly origin panel from the COTX panel and daily returns.

One row per (ticker, COT report): spliced crowding z (disaggregated / TFF L156, legacy G_L156 where missing), release-date
origin e (the cotx 'entry': first session after the release date), the next-20-session down / up semivariances, the past
20-session down / up semivariances and the 5- and 60-session RV, for the release-date origin and for the report-date
(look-ahead) origin. The side-dependent target and HAR-RS terms are assembled by `assemble`.

D-COTR-0 (a) / (b) are `reproduce_y21` and the point-in-time assertions in `build`.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ai_trader.research.cotrisk import common as C

TICKERS = ("CL=F", "BZ=F", "NG=F", "GC=F", "SI=F", "HG=F", "PL=F", "ZC=F", "ZS=F", "ZW=F", "KC=F", "SB=F", "LE=F", "ES=F", "NQ=F",
           "YM=F", "RTY=F", "ZT=F", "ZF=F", "ZN=F", "ZB=F", "6E=F", "6J=F", "6B=F", "6A=F", "6C=F", "6S=F", "DX=F")


def load():
    p = pd.read_parquet(C.COTX / "panel.parquet")
    R = pd.read_parquet(C.COTX / "daily_r.parquet")
    S = pd.read_parquet(C.COTX / "daily_sigma.parquet")
    P = pd.read_parquet(C.COTX / "daily_close.parquet")
    return p, R, S, P


GAP_DAYS, GLITCH = 7, 0.4


def valid_returns(r: pd.Series) -> tuple[pd.Series, dict]:
    """Data-validity rule (post hoc, disclosed; diary 'mistake' 2026-12-29): a return whose previous available close is more
    than GAP_DAYS calendar days earlier (gap-spanning) and both returns of a glitch pair (max |r| > GLITCH on two consecutive
    sessions whose sum is below half that max: a one-day price-scale error) are set to missing."""
    r = r.copy()
    gap = pd.Series(r.index, index=r.index).diff().dt.days > GAP_DAYS
    x = r.to_numpy(float)
    pair = np.zeros(len(x), bool)
    for i in range(len(x) - 1):
        a, b = x[i], x[i + 1]
        if np.isfinite(a) and np.isfinite(b):
            m = max(abs(a), abs(b))
            if m > GLITCH and abs(a + b) < 0.5 * m:
                pair[i] = pair[i + 1] = True
    g = gap.to_numpy() & np.isfinite(x)
    n = {"gap": int(g.sum()), "glitch": int(pair.sum())}
    r[g | pair] = np.nan
    return r, n


def ticker_frame(tk: str, R: pd.DataFrame, S: pd.DataFrame, P: pd.DataFrame, clean: bool = True) -> pd.DataFrame:
    """The ticker's own sessions (cotx clean_returns index = non-missing close). clean=True applies valid_returns and
    recomputes the EWMA sigma (lambda 0.97, cotx convention) on the cleaned returns."""
    from ai_trader.research.cotx_data import ewma_sigma

    idx = P[tk].dropna().index
    r = R[tk].reindex(idx)
    if not clean:
        return pd.DataFrame({"r": r, "sigma": S[tk].reindex(idx)}, index=idx)
    rc, _n = valid_returns(r)
    return pd.DataFrame({"r": rc, "sigma": ewma_sigma(rc)}, index=idx)


def _window_sums(r: np.ndarray, e: np.ndarray, lo: int, hi: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sums over sessions e+lo .. e+hi (inclusive) of r^2 1{r<0}, r^2 1{r>0}; NaN if out of range or any r missing."""
    n = len(r)
    fin = np.isfinite(r)
    r0 = np.where(fin, r, 0.0)
    cd = np.concatenate([[0.0], np.cumsum(np.where(r0 < 0, r0 * r0, 0.0))])
    cu = np.concatenate([[0.0], np.cumsum(np.where(r0 > 0, r0 * r0, 0.0))])
    cn = np.concatenate([[0], np.cumsum(~fin)])
    a, b = e + lo, e + hi
    ok = (e >= 0) & (a >= 0) & (b < n)
    aa, bb = np.clip(a, 0, n - 1), np.clip(b, 0, n - 1)
    d = cd[bb + 1] - cd[aa]
    u = cu[bb + 1] - cu[aa]
    miss = cn[bb + 1] - cn[aa]
    ok &= miss == 0
    return np.where(ok, d, np.nan), np.where(ok, u, np.nan), ok


def _feats(fr: pd.DataFrame, e: np.ndarray, pre: str) -> dict:
    r = fr["r"].to_numpy(float)
    nd, nu, ok_n = _window_sums(r, e, 1, C.H)
    pd20, pu20, _ = _window_sums(r, e, -19, 0)
    d5, u5, _ = _window_sums(r, e, -4, 0)
    d60, u60, _ = _window_sums(r, e, -59, 0)
    n = len(r)
    sig = np.where(e >= 0, fr["sigma"].to_numpy(float)[np.clip(e, 0, n - 1)], np.nan)
    end = np.where(ok_n, e + C.H, -1)
    dates = fr.index.to_numpy()
    return {f"{pre}nd": nd, f"{pre}nu": nu, f"{pre}pd20": pd20, f"{pre}pu20": pu20, f"{pre}rv5": d5 + u5, f"{pre}rv60": d60 + u60,
            f"{pre}sig": sig, f"{pre}end": [pd.Timestamp(dates[i]) if i >= 0 else pd.NaT for i in end],
            f"{pre}orig": [pd.Timestamp(dates[i]) if 0 <= i < n else pd.NaT for i in e]}


def build(clean: bool = True) -> tuple[pd.DataFrame, dict]:
    p, R, S, P = load()
    rows, chk = [], {"pit_violations": 0, "rows": 0, "shifted": 0}
    for tk in TICKERS:
        q = p[p.ticker == tk].sort_values("report").reset_index(drop=True)
        fr = ticker_frame(tk, R, S, P, clean=clean)
        if clean:
            chk.setdefault("invalid_returns", {})[tk] = valid_returns(R[tk].reindex(P[tk].dropna().index))[1]
        dates = fr.index.to_numpy()
        e = q["e_idx"].to_numpy(int)
        # point in time: the origin session is strictly after the release date
        e_chk = np.searchsorted(dates, q["release"].to_numpy(dtype="datetime64[ns]"), side="right")
        assert np.array_equal(np.where(e >= 0, e, -1), np.where(e >= 0, e_chk, -1)), tk
        e_rd = np.searchsorted(dates, q["report"].to_numpy(dtype="datetime64[ns]"), side="right")
        e_rd = np.where(e_rd < len(dates), e_rd, -1)
        f = pd.DataFrame({"ticker": tk, "cls": q["cls"].values, "report": q["report"].values, "release": q["release"].values,
                          "entry": q["entry"].values, "shifted": q["shifted"].values, "e": e})
        for w in (52, 156, 260):
            f[f"zP{w}"] = q[f"L{w}"].values
            f[f"zG{w}"] = q[f"G_L{w}"].values
            f[f"z{w}"] = np.where(np.isfinite(q[f"L{w}"].values), q[f"L{w}"].values, q[f"G_L{w}"].values)
        f["z"] = f["z156"]
        f["zleg"] = f["zG156"]
        f["netsign"] = np.where(np.isfinite(q["L156"].values), np.sign(q["S_noi"].values), np.sign(q["G_S_noi"].values))
        for k, v in _feats(fr, e, "").items():
            f[k] = v
        for k, v in _feats(fr, e_rd, "rd_").items():
            f[k] = v
        ok_orig = f["orig"].notna()
        chk["pit_violations"] += int((f.loc[ok_orig, "orig"] <= f.loc[ok_orig, "release"]).sum())
        chk["rows"] += int(len(f))
        chk["shifted"] += int(f["shifted"].sum())
        rows.append(f)
    df = pd.concat(rows, ignore_index=True)
    df["seg"] = np.where(df["orig"] >= C.CUT, np.where(df["end"] <= C.DATA_END, "HO", ""),
                         np.where(df["end"] < C.CUT, "IS", ""))
    df["rd_seg"] = np.where(df["rd_orig"] >= C.CUT, np.where(df["rd_end"] <= C.DATA_END, "HO", ""),
                            np.where(df["rd_end"] < C.CUT, "IS", ""))
    df["mkt"] = df["ticker"]
    df["year"] = pd.DatetimeIndex(df["report"]).year
    if chk["pit_violations"]:
        raise SystemExit(f"point-in-time violation: {chk['pit_violations']} origins not after their release")
    return df, chk


def assemble(df: pd.DataFrame, zcol: str = "z", side: str = "z", pre: str = "", seg: str = "seg") -> pd.DataFrame:
    """Side-dependent target and HAR-RS terms. side 'z' = sign(z), 'net' = sign(spec net)."""
    s = np.sign(df[zcol]) if side == "z" else df["netsign"].astype(float)
    sig = df[f"{pre}sig"]
    f = 0.01 * C.H * sig ** 2
    up = s < 0          # crowd stretched short -> against-crowd = upside
    rsa = np.where(up, df[f"{pre}nu"], df[f"{pre}nd"])
    rsw = np.where(up, df[f"{pre}nd"], df[f"{pre}nu"])
    pa = np.where(up, df[f"{pre}pu20"], df[f"{pre}pd20"])
    pw = np.where(up, df[f"{pre}pd20"], df[f"{pre}pu20"])
    out = pd.DataFrame(index=df.index)
    out["mkt"] = df["mkt"]
    out["cls"] = df["cls"]
    out["t"] = df["report"]
    out["year"] = df["year"]
    out["seg"] = df[seg]
    out["c"] = np.abs(df[zcol])
    out["side"] = s
    out["cell"] = df["mkt"] + np.where(up, "|S", "|L")
    out["f"] = f
    out["rsa"] = rsa
    out["rsw"] = rsw
    out["y"] = np.log(rsa + f)
    out["yw"] = np.log(rsw + f)
    out["yasym"] = out["y"] - out["yw"]
    out["yrv"] = np.log(rsa + rsw + 2 * f)
    out["h_pa"] = np.log(pa + f)
    out["h_pw"] = np.log(pw + f)
    out["h_rv5"] = np.log(df[f"{pre}rv5"] + f / 4)
    out["h_rv60"] = np.log(df[f"{pre}rv60"] + 3 * f)
    ok = (s != 0) & np.isfinite(df[zcol]) & np.isfinite(out[["y", "yw", "h_pa", "h_pw", "h_rv5", "h_rv60"]]).all(axis=1) & (out["seg"] != "")
    return out[ok].copy()


HAR = ["h_pa", "h_pw", "h_rv5", "h_rv60"]


def reproduce_y21(df_panel: pd.DataFrame | None = None) -> dict:
    """D-COTR-0 (a): recompute cotx y21 from daily_r on each ticker's own sessions."""
    p, R, S, P = load()
    worst, n = 0.0, 0
    for tk in TICKERS:
        q = p[(p.ticker == tk) & p["y21"].notna()]
        fr = ticker_frame(tk, R, S, P, clean=False)
        r = fr["r"].to_numpy(float)
        cs = np.concatenate([[0.0], np.cumsum(np.nan_to_num(r))])
        e = q["e_idx"].to_numpy(int)
        y = (cs[e + 22] - cs[e + 1]) / (q["sigma_e"].to_numpy(float) * np.sqrt(21))
        d = np.abs(y - q["y21"].to_numpy(float))
        worst = max(worst, float(np.nanmax(d)) if len(d) else 0.0)
        n += len(q)
    return {"rows": n, "max_abs_diff": worst, "pass": bool(worst < 1e-9)}
