"""TRX ex-ante state features and GOOD / magnitude labels (block TRX, registered 2bddfde).

    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.trx_features C 4h   -> data/research/trx/feat/C_4h.parquet

Per symbol-origin t (all features known at the close of t):
  er10, er30   efficiency ratio |ln C_t - ln C_{t-n}| / sum |r| over the last n bars
  vr4, ac1     Lo-MacKinlay VR(4) (overlapping, bias-corrected) and lag-1 autocorrelation of the last 60 bar log returns
  adx          ADX14 (Wilder)
  rvz, drv     z of ln RV20 vs its trailing 1 y mean / sd; 20-bar change of ln RV20 (vol of vol)
  breadth      share of the other class members with |TSMOM60 z| > 1 and the symbol's own TSMOM60 sign
  disp         cross-sectional sd of the class's 20-bar vol-standardised returns
  smom         strategy momentum: the symbol's always-on EW-book net P&L over bars t-K .. t-1 (all realised by t) / sqrt(K)
  dd           ln(C_t / max high over the trailing 1 y)
  fpct         C only: percentile of the last 24 h of settled funding within its trailing 1 y (operational reading of
               "funding pct": 24 h sum of settlements; 0 elsewhere)
  v0_R*        C only: research.regimes.label cell one-hot (R5 = reference; 0 elsewhere)
Labels: y = sum of the always-on EW-book net P&L over bars t+1 .. t+K / sqrt(K) (positions decided at t .. t+K-1), GOOD = 1{y > 0};
K = 20 (1d), 30 (4h); a window with a data hole or a missing bar's P&L is dropped. Origins: member at t; 4h one per day (the
bar closing 00:00 UTC; F 17:00 NY), 1d every bar.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import polars as pl

from ai_trader.research import trx_data as D
from ai_trader.research import trx_rules as RU

K_OF = {"4h": 30, "1d": 20}
YEAR = {("C", "1d"): 365, ("C", "4h"): 2190, ("P", "1d"): 365, ("P", "4h"): 2190, ("F", "1d"): 260, ("F", "4h"): 1560}
V0 = ("R1", "R2", "R3", "R4", "R6", "R7", "R8", "R9")
BASE_FEATS = ("er10", "er30", "vr4", "ac1", "adx", "rvz", "drv", "breadth", "disp", "smom", "dd")
C_FEATS = ("fpct", *[f"v0_{c}" for c in V0])
FEATS = (*BASE_FEATS, *C_FEATS)
FEAT = D.OUT / "feat"


def _roll(x: np.ndarray, n: int, fn) -> np.ndarray:
    out = np.full(len(x), np.nan)
    if len(x) >= n:
        out[n - 1:] = fn(np.lib.stride_tricks.sliding_window_view(x, n))
    return out


def eff_ratio(lc: np.ndarray, n: int) -> np.ndarray:
    r = np.abs(np.r_[np.nan, np.diff(lc)])
    path = _roll(np.nan_to_num(r), n, lambda w: w.sum(axis=1))
    net = np.full(len(lc), np.nan)
    net[n:] = np.abs(lc[n:] - lc[:-n])
    with np.errstate(invalid="ignore", divide="ignore"):
        out = net / path
    out[:n] = np.nan
    return out


def vr_ac(r: np.ndarray, n: int = 60, q: int = 4) -> tuple[np.ndarray, np.ndarray]:
    """Rolling Lo-MacKinlay VR(q) (overlapping, unbiased variances) and lag-1 autocorrelation over the last n returns."""
    vr, ac = np.full(len(r), np.nan), np.full(len(r), np.nan)
    if len(r) < n + 1:
        return vr, ac
    w = np.lib.stride_tricks.sliding_window_view(r, n)                  # window ending at index i + n - 1
    mu = w.mean(axis=1, keepdims=True)
    e = w - mu
    s1 = (e ** 2).sum(axis=1) / (n - 1)
    cs = np.cumsum(w, axis=1)
    rq = cs[:, q - 1:] - np.c_[np.zeros(len(w)), cs[:, :-q]]
    m = q * (n - q + 1) * (1 - q / n)
    sq = ((rq - q * mu) ** 2).sum(axis=1) / m
    with np.errstate(invalid="ignore", divide="ignore"):
        v = sq / s1
        a = (e[:, 1:] * e[:, :-1]).sum(axis=1) / (e ** 2).sum(axis=1)
    vr[n - 1:] = v
    ac[n - 1:] = a
    return vr, ac


def adx14(h: np.ndarray, lo: np.ndarray, c: np.ndarray, n: int = 14) -> np.ndarray:
    up = np.r_[0.0, np.diff(h)]
    dn = np.r_[0.0, -np.diff(lo)]
    pdm = np.where((up > dn) & (up > 0), up, 0.0)
    mdm = np.where((dn > up) & (dn > 0), dn, 0.0)
    tr = RU.true_range(h, lo, c)
    atr, sp, sm = RU.wilder(tr, n), RU.wilder(pdm, n), RU.wilder(mdm, n)
    with np.errstate(invalid="ignore", divide="ignore"):
        pdi, mdi = 100 * sp / atr, 100 * sm / atr
        dx = 100 * np.abs(pdi - mdi) / (pdi + mdi)
    dx = np.nan_to_num(dx, nan=0.0)
    out = np.full(len(c), np.nan)
    first = n - 1
    if len(c) > first + n:
        out[first:] = RU.wilder(dx[first:], n)
    return out


def roll_z(x: np.ndarray, n: int) -> np.ndarray:
    s = pl.Series(x).fill_nan(None)               # NaN would poison polars rolling windows; nulls are skipped
    mp = max(2, n // 2)
    m = s.rolling_mean(n, min_samples=mp).to_numpy()
    sd = s.rolling_std(n, min_samples=mp).to_numpy()
    with np.errstate(invalid="ignore", divide="ignore"):
        return (x - m) / sd


def roll_pct(x: np.ndarray, n: int) -> np.ndarray:
    """Percentile of x_t within its trailing n values (incl. t), min periods n/2."""
    out = np.full(len(x), np.nan)
    mp = max(2, n // 2)
    for t in range(mp - 1, len(x)):
        w = x[max(0, t - n + 1):t + 1]
        w = w[np.isfinite(w)]
        if len(w) >= mp and np.isfinite(x[t]):
            out[t] = (np.sum(w < x[t]) + 0.5 * np.sum(w == x[t])) / len(w)
    return out


def v0_cells(ts: np.ndarray, cts: np.ndarray, c: np.ndarray, sig: np.ndarray) -> np.ndarray:
    from ai_trader.research.regimes import label

    f = pl.DataFrame({"event_ts": pl.Series(ts).cast(pl.Datetime("ms")), "close_ts": pl.Series(cts).cast(pl.Datetime("ms")),
                      "close": c, "sigma_next": sig})
    return label(f)["cell"].to_numpy()


def symbol_features(cls: str, tf: str, p: pl.DataFrame, b: pl.DataFrame, fund: np.ndarray) -> pl.DataFrame:
    K = K_OF[tf]
    yr = YEAR[(cls, tf)]
    ts, cts = p["ts"].to_numpy(), p["cts"].to_numpy()
    _o, h, lo, c = (b[k].to_numpy() for k in ("open", "high", "low", "close"))
    lc = np.log(c)
    r = np.r_[np.nan, np.diff(lc)]
    sig = p["sig"].to_numpy()
    vr, ac = vr_ac(np.nan_to_num(r))
    vr[:61] = np.nan
    ac[:61] = np.nan
    rv = _roll(np.nan_to_num(r), 20, lambda w: w.std(axis=1, ddof=1))
    lrv = np.log(np.maximum(rv, 1e-12))
    lrv[:21] = np.nan
    pnl = p["ewfree_base"].to_numpy()
    cp = np.r_[0.0, np.cumsum(np.nan_to_num(pnl))]
    okp = np.r_[0, np.cumsum(np.isfinite(pnl))]
    n = len(c)
    idx = np.arange(n)
    smom = np.full(n, np.nan)
    a0 = idx - K
    v = a0 >= 0
    smom[v] = (cp[idx[v]] - cp[a0[v]]) / np.sqrt(K)
    smom[v & ((okp[idx] - okp[np.maximum(a0, 0)]) < K)] = np.nan
    hmax = pl.Series(h).fill_nan(None).rolling_max(yr, min_samples=yr // 2).to_numpy()
    with np.errstate(invalid="ignore", divide="ignore"):
        z60 = np.r_[np.full(60, np.nan), lc[60:] - lc[:-60]] / (sig * np.sqrt(60))
        z20 = np.r_[np.full(20, np.nan), lc[20:] - lc[:-20]] / (sig * np.sqrt(20))
    gap = b["gap"].to_numpy()
    # labels: bars t+1 .. t+K
    y = np.full(n, np.nan)
    end = idx + K
    ok = end < n
    y[ok] = (cp[end[ok] + 1] - cp[idx[ok] + 1]) / np.sqrt(K)
    full = np.zeros(n, bool)
    full[ok] = (okp[end[ok] + 1] - okp[idx[ok] + 1]) == K
    cg = np.r_[0, np.cumsum(gap)]
    nogap = np.zeros(n, bool)
    nogap[ok] = (cg[end[ok] + 1] - cg[idx[ok] + 1]) == 0
    y[~(full & nogap)] = np.nan
    lab_end = np.full(n, -1, dtype=np.int64)
    lab_end[ok] = cts[end[ok]]
    out = {"sym": p["sym"][0], "ts": ts, "cts": cts, "label_end": lab_end, "member": p["member"].to_numpy(),
           "er10": eff_ratio(lc, 10), "er30": eff_ratio(lc, 30), "vr4": vr, "ac1": ac, "adx": adx14(h, lo, c), "rvz": roll_z(lrv, yr),
           "drv": lrv - np.r_[np.full(20, np.nan), lrv[:-20]], "smom": smom, "dd": lc - np.log(hmax), "z60": z60, "z20": z20,
           "y": y, "good": np.where(np.isfinite(y), (y > 0).astype(float), np.nan), "ew_sig": p["ew_sig"].to_numpy()}
    if cls == "C":
        f24 = pl.Series(fund).fill_nan(None).rolling_sum(6 if tf == "4h" else 1, min_samples=1).to_numpy()
        out["fpct"] = roll_pct(f24, yr)
        cells = v0_cells(ts, cts, c, sig)
        for cc in V0:
            out[f"v0_{cc}"] = np.where(cells == None, np.nan, (cells == cc).astype(float))
        out["v0_ok"] = cells != None
    else:
        out["fpct"] = np.zeros(n)
        for cc in V0:
            out[f"v0_{cc}"] = np.zeros(n)
        out["v0_ok"] = np.ones(n, bool)
    return pl.DataFrame(out)


def origin_mask(cls: str, tf: str, cts: np.ndarray) -> np.ndarray:
    if tf == "1d":
        return np.ones(len(cts), bool)
    if cls == "F":
        _day, b = D.ny_key(cts - 1, 4)
        return b == 5
    return cts % D.DAY == 0


def build(cls: str, tf: str) -> pl.DataFrame:
    sp, sb = RU.PNL / f"{cls}_{tf}.parquet", D.BARS / f"{cls}_{tf}.parquet"
    parts = []
    bars = D.sym_frames(sb, ["sym", "ts", "open", "high", "low", "close", "gap", "fund"])
    bsym, b = next(bars)
    for sym, p in D.sym_frames(sp, ["sym", "ts", "cts", "member", "ewfree_base", "ew_sig", "sig"]):
        while bsym != sym:
            bsym, b = next(bars)
        p, b = p.sort("ts"), b.sort("ts")
        assert b.height == p.height
        fr = symbol_features(cls, tf, p, b, b["fund"].to_numpy())
        parts.append(fr.filter(pl.Series(origin_mask(cls, tf, fr["cts"].to_numpy()))))      # stride rows only (memory)
    d = pl.concat(parts, how="vertical_relaxed")
    del parts
    # cross-sectional class features over members with a warm EW signal
    d = d.with_columns((pl.col("member") & pl.col("ew_sig").is_not_nan()).alias("xs"))
    zz = d.filter(pl.col("xs") & pl.col("z60").is_finite())
    g = zz.group_by("cts").agg(
        (pl.col("z60") > 1).sum().alias("n_up"), (pl.col("z60") < -1).sum().alias("n_dn"), pl.len().alias("n_xs"))
    gd = d.filter(pl.col("xs") & pl.col("z20").is_finite()).group_by("cts").agg(pl.col("z20").std().alias("disp"))
    d = d.join(g, on="cts", how="left").join(gd, on="cts", how="left")
    own_up = (pl.col("z60") > 1).cast(pl.Int32)
    own_dn = (pl.col("z60") < -1).cast(pl.Int32)
    d = d.with_columns(
        pl.when(pl.col("z60").is_finite() & (pl.col("n_xs") > 1))
        .then(pl.when(pl.col("z60") >= 0).then((pl.col("n_up") - own_up) / (pl.col("n_xs") - 1))
              .otherwise((pl.col("n_dn") - own_dn) / (pl.col("n_xs") - 1)))
        .otherwise(None).alias("breadth"))
    om = origin_mask(cls, tf, d["cts"].to_numpy())
    d = d.with_columns(pl.Series("origin", om & d["member"].to_numpy() & d["xs"].to_numpy()))
    feats_ok = pl.all_horizontal([pl.col(f).is_finite() for f in BASE_FEATS if f != "breadth"] + [pl.col("breadth").is_not_null(), pl.col("v0_ok"),
                                                                                               pl.col("fpct").is_finite()])
    d = d.filter(pl.col("origin") & feats_ok).with_columns(pl.col("breadth").fill_nan(0.0))
    d = d.with_columns(pl.Series("seg", D.segment(d["cts"].to_numpy())))
    keep = ["sym", "ts", "cts", "label_end", "seg", *FEATS, "y", "good", "ew_sig"]
    d = d.select(keep).sort("cts", "sym")
    FEAT.mkdir(parents=True, exist_ok=True)
    d.write_parquet(FEAT / f"{cls}_{tf}.parquet")
    lab = d.filter(pl.col("y").is_finite())
    summ = {"cls": cls, "tf": tf, "origins": d.height, "labelled": lab.height, "labelled_is": int((lab["seg"] == 0).sum()),
            "labelled_ho": int((lab["seg"] == 1).sum()), "symbols": d["sym"].n_unique()}
    (FEAT / f"{cls}_{tf}.json").write_text(json.dumps(summ), encoding="utf-8")
    print(json.dumps(summ))
    return d


def load(cls: str, tf: str) -> pl.DataFrame:
    return pl.read_parquet(FEAT / f"{cls}_{tf}.parquet")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cls", choices=["C", "F", "P"])
    ap.add_argument("tf", choices=["4h", "1d"])
    a = ap.parse_args()
    build(a.cls, a.tf)


if __name__ == "__main__":
    main()
