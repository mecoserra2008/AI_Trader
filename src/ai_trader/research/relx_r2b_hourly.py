"""RELX-R2b tests on hourly / 4h panels: H-RELX-26 (toxicity vs HAR), H-RELX-27 (absorption), H-RELX-31 RV cell (Kyle lambda),
H-RELX-33 (flush reversal, 5m OI), H-RELX-34 (top-trader vs account L/S), H-RELX-35 (taker-ratio extremes). Registered 8d6bdf2.

    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.relx_r2b_hourly build      -> h1.parquet (hourly grid panel)
    ... h26 | h27 | h31 | h33 | h34 | h35
"""

from __future__ import annotations

import argparse
import json
import math

import numpy as np
import polars as pl

from ai_trader.research import relx_r2a_data as R
from ai_trader.research import relx_r2a_stats as S
from ai_trader.research import relx_r2b_cp as C
from ai_trader.research import relx_r2b_data as B
from ai_trader.research.relx_r2b_lin import SEGN, rng0, save

H = B.HOUR
FIT_END = 1751328000000


def roll_sum_back(a: np.ndarray, k: int, need: int | None = None) -> np.ndarray:
    """sum of a[t-k+1 .. t] (NaN unless >= need finite; default all k)."""
    fin = np.isfinite(a)
    c = np.r_[0.0, np.cumsum(np.where(fin, a, 0.0))]
    cn = np.r_[0, np.cumsum(fin)]
    i = np.arange(len(a))
    lo = np.maximum(0, i - k + 1)
    n = cn[i + 1] - cn[lo]
    ok = (n >= (need if need else k)) & (i - k + 1 >= 0)
    return np.where(ok, c[i + 1] - c[lo], np.nan), n


def fwd_sum(a: np.ndarray, k: int) -> np.ndarray:
    """sum of a[t+1 .. t+k], NaN unless all finite."""
    fin = np.isfinite(a)
    c = np.r_[0.0, np.cumsum(np.where(fin, a, 0.0))]
    cn = np.r_[0, np.cumsum(fin)]
    n = len(a)
    out = np.full(n, np.nan)
    i = np.arange(max(0, n - k))
    full = (cn[i + k + 1] - cn[i + 1]) == k
    out[: len(i)] = np.where(full, c[i + k + 1] - c[i + 1], np.nan)
    return out


# ------------------------------------------------------------------ hourly grid panel


def build() -> dict:
    """Join R2b hourly flow / metrics with the R2a Bybit 1h bars (r, sig, member, tier) on a per-symbol full hourly grid and add
    the derived columns used by H-RELX-26/27/31/33/35/39. Rows kept: hours with a Bybit bar or Binance data."""
    import pyarrow.parquet as pq

    syms = {f.stem for f in (B.OUT / "hourly").glob("*.parquet")}
    writer, nrows, nsym = None, 0, 0
    fund_cache = {}
    for s, g in R.iter_syms("1h", ["sym", "ts", "r", "sig", "member", "tier", "turnover"]):
        if s not in syms:
            continue
        f = pl.read_parquet(B.OUT / "hourly" / f"{s}.parquet").drop("member", "tier")
        g = g.drop("sym")
        t0 = int(min(g["ts"].min(), f["ts"].min()))
        t1 = int(max(g["ts"].max(), f["ts"].max()))
        n = (t1 - t0) // H + 1
        ts = t0 + np.arange(n) * H

        def put(fr, c, fill=np.nan, dt=float):
            o = np.full(n, fill, dtype=dt)
            o[(fr["ts"].to_numpy() - t0) // H] = fr[c].to_numpy()
            return o

        r, sig = put(g, "r"), put(g, "sig")
        mem = put(g, "member", False, bool)
        tier = put(g, "tier", 0, np.int8)
        cols = {c: put(f, c) for c in ("cumS", "tfi", "qv", "rv_bn", "vpin", "lam", "lamD", "rv_by", "oi")}
        for nm in ("tt", "ac", "tk"):
            cols[f"{nm}_sum"] = put(f, f"{nm}_sum", 0.0)
            cols[f"{nm}_n"] = put(f, f"{nm}_n", 0.0)
        rv = cols["rv_by"]
        lrv = np.log(np.where(rv > 0, rv, np.nan))
        m24, n24 = roll_sum_back(rv, 24, int(0.8 * 24))
        m168, n168 = roll_sum_back(rv, 168, int(0.8 * 168))
        f4 = fwd_sum(rv, 4)
        f24 = fwd_sum(rv, 24)
        rvb = cols["rv_bn"]
        z = r / np.r_[np.nan, sig[:-1]]
        oi = cols["oi"]
        dloi = np.r_[np.nan, np.diff(np.log(np.where(oi > 0, oi, np.nan)))]
        lo24 = np.log(np.where(oi > 0, oi, np.nan))
        dloi24 = lo24 - np.r_[np.full(24, np.nan), lo24[:-24]]
        if s not in fund_cache:
            kn, fv = R.funding_series(s)
            fund_cache[s] = R.asof(kn, fv, ts + H) if len(kn) else np.full(n, np.nan)
        out = {"sym": s, "ts": ts, "r": r, "sig": sig, "z": z, "member": mem, "tier": tier, "turn": put(g, "turnover"),
               "cumS": cols["cumS"], "tfi": cols["tfi"], "vpin": cols["vpin"], "lam": cols["lam"], "lamD": cols["lamD"],
               "rv": rv, "lrv": lrv, "lrv24": np.log(np.where(n24 > 0, m24 / np.maximum(n24, 1), np.nan)),
               "lrv168": np.log(np.where(n168 > 0, m168 / np.maximum(n168, 1), np.nan)),
               "y_lrv1": np.r_[lrv[1:], np.nan], "y_lrv4": np.log(f4 / 4), "y_lrv24": np.log(f24 / 24),
               "lrv_bn": np.log(np.where(rvb > 0, rvb, np.nan)), "oi": oi, "dloi": dloi, "dloi24": dloi24,
               "tt": np.where(cols["tt_n"] > 0, cols["tt_sum"] / np.maximum(cols["tt_n"], 1), np.nan), "tt_n": cols["tt_n"],
               "ac": np.where(cols["ac_n"] > 0, cols["ac_sum"] / np.maximum(cols["ac_n"], 1), np.nan), "ac_n": cols["ac_n"],
               "tt_sum": cols["tt_sum"], "ac_sum": cols["ac_sum"],
               "tk": np.where(cols["tk_n"] >= 10, cols["tk_sum"] / np.maximum(cols["tk_n"], 1), np.nan), "fund": fund_cache[s]}
        for k in (1, 4, 24):
            out[f"y{k}"] = fwd_sum(r, k) / (sig * math.sqrt(k))
        t = pl.DataFrame(out).with_columns([pl.col(c).cast(pl.Float32) for c in out if c not in
                                            ("sym", "ts", "member", "tier")]).with_columns(pl.col("sym").cast(pl.Utf8)).to_arrow()
        if writer is None:
            writer = pq.ParquetWriter(B.OUT / "h1.parquet", t.schema, compression="zstd")
        writer.write_table(t.cast(writer.schema))
        nrows += n
        nsym += 1
        fund_cache.pop(s, None)
        print(s, n, flush=True)
    writer.close()
    return {"rows": nrows, "syms": nsym}


def h1(cols: list[str] | None = None, member_only: bool = False, sym: str | None = None) -> pl.DataFrame:
    import pyarrow.parquet as pq

    flt = []
    if sym is not None:
        flt.append(("sym", "=", sym))
    if member_only:
        flt.append(("member", "=", True))
    t = pq.read_table(B.OUT / "h1.parquet", columns=cols, filters=flt or None, use_threads=False, pre_buffer=False)
    return pl.from_arrow(t)


def h1_syms() -> list[str]:
    import pyarrow.parquet as pq

    f = pq.ParquetFile(B.OUT / "h1.parquet")
    out = []
    for i in range(f.metadata.num_row_groups):
        st = f.metadata.row_group(i).column(0).statistics
        out.append(st.min if st is not None else None)
    return sorted({x if isinstance(x, str) else x.decode() for x in out if x is not None})


def h1_iter(cols: list[str]):
    """(sym, frame sorted by ts) one symbol at a time (bounded memory)."""
    for s in h1_syms():
        g = h1(cols, sym=s)
        if g.height:
            yield s, g.sort("ts")


def ids(d: pl.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ts = d["ts"].to_numpy()
    _, sid = np.unique(d["sym"].to_numpy(), return_inverse=True)
    return ts, sid, (ts + H) // B.DAY


# ------------------------------------------------------------------ H-RELX-26 / 31 (HAR)


def qlike(rv: np.ndarray, F: np.ndarray) -> np.ndarray:
    x = rv / F
    return x - np.log(x) - 1


def har_compare(d: pl.DataFrame, target: str, feats: dict[str, list[str]]) -> dict:
    """2-fold pooled log-HAR variants -> daily QLIKE per model, DM vs 'har', MCS."""
    base = ["lrv", "lrv24", "lrv168"]
    allc = sorted({c for v in feats.values() for c in v} | set(base))
    dd = d.select(["sym", "ts", "member", target] + allc).filter(pl.col("member"))
    arr = {c: dd[c].to_numpy().astype(float) for c in allc + [target]}
    ok = np.isfinite(arr[target]) & np.all([np.isfinite(arr[c]) for c in allc], 0)
    ts = dd["ts"].to_numpy()[ok]
    day = (ts + H) // B.DAY
    y = arr[target][ok]
    res = {}
    for seg, (lo_fit, hi_fit, lo_ev, hi_ev) in {"IS": (0, FIT_END - 2 * B.DAY, FIT_END, B.CUT),
                                                 "HO": (0, B.CUT - 2 * B.DAY, B.CUT, 10 ** 15)}.items():
        mf = ts < hi_fit
        me = (ts >= lo_ev) & (ts < hi_ev)
        losses, coefs = {}, {}
        for nm, fc in feats.items():
            X = np.column_stack([np.ones(ok.sum())] + [arr[c][ok] for c in base + fc])
            b, *_ = np.linalg.lstsq(X[mf], y[mf], rcond=None)
            e = y[mf] - X[mf] @ b
            s2 = float(e @ e / (mf.sum() - X.shape[1]))
            F = np.exp(X[me] @ b + s2 / 2)
            ql = qlike(np.exp(y[me]), F)
            ud, inv = np.unique(day[me], return_inverse=True)
            losses[nm] = np.bincount(inv, ql) / np.bincount(inv)
            coefs[nm] = b.tolist()
        r = {"coef": coefs, "mean_qlike": {k: float(v.mean()) for k, v in losses.items()}, "days": len(losses["har"]),
             "rows_eval": int(me.sum()), "rows_fit": int(mf.sum())}
        r["dm"] = {k: C.dm_daily(losses["har"], v) for k, v in losses.items() if k != "har"}
        try:
            from arch.bootstrap import MCS

            L = np.column_stack([losses[k] for k in feats])
            mcs = MCS(L, size=0.10, reps=999, block_size=5, method="R", seed=B.SEED)
            mcs.compute()
            names = list(feats)
            r["mcs_included"] = [names[i] for i in mcs.included]
            r["mcs_pvalues"] = {names[int(i)]: float(p) for i, p in zip(mcs.pvalues.index, mcs.pvalues.iloc[:, 0])}
        except Exception as ex:                                  # pragma: no cover
            r["mcs_error"] = str(ex)
        res[seg] = r
    return res


def h26() -> dict:
    d = h1(["sym", "ts", "member", "lrv", "lrv24", "lrv168", "y_lrv1", "y_lrv4", "tfi", "vpin"], member_only=True).with_columns(
        pl.col("tfi").abs().alias("atfi"))
    feats = {"har": [], "har_tfi": ["atfi"], "har_vpin": ["vpin"], "har_both": ["atfi", "vpin"]}
    out = {"id": "H-RELX-26", "cells": [], "tables": {}}
    for tg, nm in (("y_lrv1", "1h"), ("y_lrv4", "4h")):
        r = har_compare(d, tg, feats)
        out["tables"][nm] = r
        cell = {"cell": f"qlike_{nm}", "sign": 1, "claim": True}
        for sg in SEGN:
            dm = r[sg]["dm"]["har_both"]
            cell[sg] = {"est": dm["mean"], "z": dm["t"], "p": dm["p"], "p_opp": 1 - dm["p"] if np.isfinite(dm["p"]) else np.nan,
                        "days": dm["n"], "qlike_har": r[sg]["mean_qlike"]["har"], "qlike_both": r[sg]["mean_qlike"]["har_both"],
                        "mcs": r[sg].get("mcs_included")}
        out["cells"].append(cell)
    save("H-RELX-26", out)
    return out


def h31() -> dict:
    d = h1(["sym", "ts", "member", "lrv", "lrv24", "lrv168", "y_lrv1", "lamD"], member_only=True)
    r = har_compare(d, "y_lrv1", {"har": [], "har_lam": ["lamD"]})
    out = {"id": "H-RELX-31", "cells": [], "tables": {"rv_1h": r}}
    cell = {"cell": "qlike_1h_lambda", "sign": 1, "claim": True}
    for sg in SEGN:
        dm = r[sg]["dm"]["har_lam"]
        cell[sg] = {"est": dm["mean"], "z": dm["t"], "p": dm["p"], "p_opp": 1 - dm["p"] if np.isfinite(dm["p"]) else np.nan, "days": dm["n"],
                    "coef_lamD": r[sg]["coef"]["har_lam"][-1]}
    out["cells"].append(cell)
    b = json.loads((B.OUT / "res" / "H-RELX-31b.json").read_text(encoding="utf-8"))
    out["cells"] += b["cells"]
    out["tables"]["burst"] = b["tables"]
    save("H-RELX-31", out)
    return out


# ------------------------------------------------------------------ event-mean helper


def boot_mean(y: np.ndarray, day: np.ndarray, B_: int, rng) -> tuple[float, np.ndarray]:
    ud, inv = np.unique(day, return_inverse=True)
    sy, n = np.bincount(inv, y), np.bincount(inv).astype(float)
    W = C.day_boot_weights(len(ud), B_, rng)
    with np.errstate(invalid="ignore", divide="ignore"):
        bm = (W @ sy) / (W @ n)
    return float(y.mean()), bm


def event_cell(y: np.ndarray, day: np.ndarray, B_: int, rng, extra=None) -> dict:
    y, day = y[np.isfinite(y)], day[np.isfinite(y)]
    if len(y) < 10:
        return {"est": np.nan, "n": len(y), "p": np.nan, "p_opp": np.nan}
    m, bm = boot_mean(y, day, B_, rng)
    se = float(np.nanstd(bm))
    p = float((1 + np.sum(bm - m >= m)) / (len(bm) + 1))          # H0: mean <= 0 (centred bootstrap)
    p_opp = float((1 + np.sum(bm - m <= m)) / (len(bm) + 1))
    d = {"est": m, "se": se, "lo": float(np.nanquantile(bm, 0.025)), "hi": float(np.nanquantile(bm, 0.975)), "z": m / se if se > 0 else np.nan,
         "n": len(y), "days": len(np.unique(day)), "p": p, "p_opp": p_opp}
    if extra:
        d.update(extra)
    return d


# ------------------------------------------------------------------ H-RELX-27


def h27() -> dict:
    rows = []
    for s, g in h1_iter(["sym", "ts", "member", "r", "sig", "cumS", "y4", "y24"]):
        c4, _ = roll_sum_back(g["cumS"].to_numpy().astype(float), 4)
        rho = R.trailing_rank(c4, 2161, 721)
        r4, _ = roll_sum_back(g["r"].to_numpy().astype(float), 4)
        sig = g["sig"].to_numpy().astype(float)
        rows.append(g.select("sym", "ts", "member", "y4", "y24").with_columns(pl.Series("rho", rho), pl.Series("r4", r4),
                                                                               pl.Series("r4z", np.abs(r4) / (sig * 2.0)))
                    .filter(pl.col("member")))
    A = pl.concat(rows).filter(pl.col("member") & pl.col("rho").is_not_nan() & pl.col("r4").is_not_nan())
    rho, r4 = A["rho"].to_numpy(), A["r4"].to_numpy()
    f = np.where((rho >= 0.9) & (r4 <= 0), 1, np.where((rho <= 0.1) & (r4 >= 0), -1, 0))
    ts, sid, day = ids(A)
    seg = (ts >= B.CUT).astype(int)
    out = {"id": "H-RELX-27", "cells": [], "tables": {}}
    sym = A["sym"].to_numpy()
    r4z = A["r4z"].to_numpy()
    for k in (4, 24):
        y = A[f"y{k}"].to_numpy()
        cell = {"cell": f"h{k}", "sign": 1, "claim": True}
        for sg in (0, 1):
            m = (seg == sg) & (f != 0) & np.isfinite(y)
            ye = -f[m] * y[m]
            ext = {"n_buy_abs": int((m & (f == 1)).sum()), "n_sell_abs": int((m & (f == -1)).sum()),
                   "mean_buy_abs": float(np.mean(-y[m & (f == 1)])) if (m & (f == 1)).any() else np.nan,
                   "mean_sell_abs": float(np.mean(y[m & (f == -1)])) if (m & (f == -1)).any() else np.nan}
            # declustered: first event hour of a run (>= 4 h since the previous same-type event of the symbol)
            ev = np.flatnonzero((seg == sg) & (f != 0))
            keep = np.ones(len(ev), bool)
            for j in range(1, len(ev)):
                a, b = ev[j - 1], ev[j]
                if sym[a] == sym[b] and f[a] == f[b] and ts[b] - ts[a] < 4 * H:
                    keep[j] = False
            evk = ev[keep & np.isfinite(y[ev])]
            ext["declustered_mean"] = float(np.mean(-f[evk] * y[evk])) if len(evk) else np.nan
            ext["declustered_n"] = len(evk)
            # matched controls: same symbol / segment, non-event, |r4| / (sig sqrt 4) quintile; sign of the event
            ctl = (seg == sg) & (f == 0) & np.isfinite(y) & np.isfinite(r4z)
            diffs = []
            for s_ in np.unique(sym[m]):
                ms, cs = m & (sym == s_), ctl & (sym == s_)
                if cs.sum() < 50:
                    continue
                qs = np.quantile(r4z[cs], [0.2, 0.4, 0.6, 0.8])
                qe, qc = np.searchsorted(qs, r4z[ms]), np.searchsorted(qs, r4z[cs])
                cm = np.array([y[cs][qc == j].mean() if (qc == j).any() else np.nan for j in range(5)])
                diffs.append(-f[ms] * (y[ms] - cm[qe]))
            dif = np.concatenate(diffs) if diffs else np.array([])
            ext["matched_diff_mean"] = float(np.nanmean(dif)) if len(dif) else np.nan
            # interaction regression (sign-free z on rho - 0.5, 1{r4 <= 0})
            mr = (seg == sg) & np.isfinite(y)
            X = np.column_stack([np.ones(mr.sum()), rho[mr] - 0.5, (r4[mr] <= 0).astype(float), (rho[mr] - 0.5) * (r4[mr] <= 0)])
            rr = S.ols_cluster(y[mr], X, sid[mr], day[mr])
            ext["interaction"] = {"b": rr["beta"].tolist(), "se": rr["se"].tolist(), "n": rr["n"]}
            cell[SEGN[sg]] = event_cell(ye, day[m], 1999, rng0(270 + k + sg), ext)
        out["cells"].append(cell)
    save("H-RELX-27", out)
    return out


# ------------------------------------------------------------------ H-RELX-33


def h33() -> dict:
    rows = []
    for s, g in h1_iter(["sym", "ts", "member", "z", "dloi", "y4", "y24"]):
        rk = R.trailing_rank(g["dloi"].to_numpy().astype(float), 2161, 721)
        rows.append(g.with_columns(pl.Series("rk", rk)).filter(pl.col("member")).drop("dloi"))
    A = pl.concat(rows).filter(pl.col("member") & pl.col("rk").is_not_nan() & pl.col("z").is_not_nan())
    ts, sid, day = ids(A)
    seg = (ts >= B.CUT).astype(int)
    z = A["z"].to_numpy().astype(float)
    D = (A["rk"].to_numpy() <= 0.05).astype(float)
    rising = A["rk"].to_numpy() > 0.5
    out = {"id": "H-RELX-33", "cells": [], "tables": {}}
    for k in (4, 24):
        y = A[f"y{k}"].to_numpy().astype(float)
        X = np.column_stack([np.ones(len(z)), z, D, z * D])
        cell = {"cell": f"h{k}", "sign": -1, "claim": True}
        for sg in (0, 1):
            m = (seg == sg) & np.isfinite(y)
            rr = S.ols_cluster(y[m], X[m], sid[m], day[m])
            big = m & (np.abs(z) > 1)
            rb = S.ols_cluster(y[big], X[big], sid[big], day[big])
            rev = -np.sign(z) * y
            ext = {"slope_base": float(rr["beta"][1]), "slope_flush": float(rr["beta"][1] + rr["beta"][3]), "n_flush": int(D[m].sum()),
                   "big_move_interaction": float(rb["beta"][3]), "big_move_se": float(rb["se"][3]),
                   "rev_flush_bigmove": float(np.nanmean(rev[big & (D == 1)])), "n_flush_big": int((big & (D == 1)).sum()),
                   "rev_rising_bigmove": float(np.nanmean(rev[big & rising]))}
            cell[SEGN[sg]] = C.cell(rr["beta"][3], rr["se"][3], -1, rr["n"], ext)
        out["cells"].append(cell)
    save("H-RELX-33", out)
    return out


# ------------------------------------------------------------------ H-RELX-34


def h34() -> dict:
    bars = R.load("4h", ["sym", "ts", "r", "sig", "member", "tier"], member_only=False)
    rows = []
    for (s,), g in bars.group_by("sym", maintain_order=True):
        f = h1(["sym", "ts", "tt_sum", "tt_n", "ac_sum", "ac_n"], sym=s)
        if f.height == 0:
            continue
        g = g.sort("ts")
        f = f.with_columns((pl.col("ts") // (4 * H) * (4 * H)).alias("t4")).group_by("t4").agg(
            pl.col("tt_sum").sum(), pl.col("tt_n").sum(), pl.col("ac_sum").sum(), pl.col("ac_n").sum())
        g = g.join(f.rename({"t4": "ts"}), on="ts", how="left")
        tt = np.where(g["tt_n"].fill_null(0).to_numpy() >= 40, np.log(g["tt_sum"].fill_null(0).to_numpy() / np.maximum(g["tt_n"].fill_null(1).to_numpy(), 1)), np.nan)
        ac = np.where(g["ac_n"].fill_null(0).to_numpy() >= 40, np.log(g["ac_sum"].fill_null(0).to_numpy() / np.maximum(g["ac_n"].fill_null(1).to_numpy(), 1)), np.nan)
        ts = g["ts"].to_numpy()
        i = (ts - ts[0]) // (4 * H)
        n = int(i[-1]) + 1

        def grid(a):
            o = np.full(n, np.nan)
            o[i] = a
            return o

        def zs(a):
            fin = np.isfinite(a)
            c = np.r_[0.0, np.cumsum(np.where(fin, a, 0))]
            c2 = np.r_[0.0, np.cumsum(np.where(fin, a * a, 0))]
            cn = np.r_[0, np.cumsum(fin)]
            k = np.arange(len(a))
            lo = np.maximum(0, k - 539)
            cnt = cn[k + 1] - cn[lo]
            mu = (c[k + 1] - c[lo]) / np.maximum(cnt, 1)
            var = (c2[k + 1] - c2[lo]) / np.maximum(cnt, 1) - mu ** 2
            return np.where((cnt >= 540) & fin, (a - mu) / np.sqrt(np.maximum(var, 1e-12)), np.nan)

        ztt, zac = zs(grid(tt)), zs(grid(ac))
        r, sig = grid(g["r"].to_numpy().astype(float)), grid(g["sig"].to_numpy().astype(float))
        y6 = fwd_sum(r, 6) / (sig * math.sqrt(6))
        y18 = fwd_sum(r, 18) / (sig * math.sqrt(18))
        rows.append(pl.DataFrame({"sym": s, "ts": ts, "member": g["member"].to_numpy(), "tier": g["tier"].to_numpy(),
                                  "D": (ztt - zac)[i], "zac": zac[i], "ztt": ztt[i], "y6": y6[i], "y18": y18[i]}))
    A = pl.concat(rows).filter(pl.col("member") & pl.col("D").is_not_nan())
    ts = A["ts"].to_numpy()
    _, sid = np.unique(A["sym"].to_numpy(), return_inverse=True)
    day = (ts + 4 * H) // B.DAY
    seg = (ts >= B.CUT).astype(int)
    Dv, zac = A["D"].to_numpy(), A["zac"].to_numpy()
    out = {"id": "H-RELX-34", "cells": [], "tables": {"n_syms": len(np.unique(sid))}}
    for k, nm in ((6, "24h"), (18, "72h")):
        y = A[f"y{k}"].to_numpy()
        X = np.column_stack([np.ones(len(Dv)), Dv, zac])
        cell = {"cell": nm, "sign": 1, "claim": True}
        for sg in (0, 1):
            m = (seg == sg) & np.isfinite(y)
            rr = S.ols_cluster(y[m], X[m], sid[m], day[m])
            ext = {"b_zac": float(rr["beta"][2]), "n_syms": len(np.unique(sid[m]))}
            # Fama-MacBeth per 4h timestamp
            sl = []
            tsm = ts[m]
            for t in np.unique(tsm):
                mm = tsm == t
                if mm.sum() >= 10:
                    b, *_ = np.linalg.lstsq(X[m][mm], y[m][mm], rcond=None)
                    sl.append(b[1])
            if len(sl) > 20:
                fm = S.ols_nw(np.array(sl), np.ones((len(sl), 1)), k)
                ext["fm"] = {"b": float(fm["beta"][0]), "t": float(fm["t"][0]), "T": len(sl)}
            try:
                qr = {}
                for tau in (0.05, 0.5, 0.95):
                    qr[str(tau)] = float(S.qr_fit(y[m], X[m], tau)[1])
                ext["qr_b_D"] = qr
            except Exception as ex:                          # pragma: no cover
                ext["qr_error"] = str(ex)
            pit = m & (ts >= R.PIT_MS)
            if pit.sum() > 1000:
                rp = S.ols_cluster(y[pit], X[pit], sid[pit], day[pit])
                ext["pit2025"] = {"b": float(rp["beta"][1]), "se": float(rp["se"][1]), "n": rp["n"]}
            cell[SEGN[sg]] = C.cell(rr["beta"][1], rr["se"][1], 1, rr["n"], ext)
        out["cells"].append(cell)
    save("H-RELX-34", out)
    return out


# ------------------------------------------------------------------ H-RELX-35


def h35() -> dict:
    rows = []
    for s, g in h1_iter(["sym", "ts", "member", "tk", "y1", "y4"]):
        rows.append(g.with_columns(pl.Series("rk", R.trailing_rank(g["tk"].to_numpy().astype(float), 721, 361))).filter(pl.col("member")))
    A = pl.concat(rows).filter(pl.col("member") & pl.col("rk").is_not_nan())
    ts, sid, day = ids(A)
    seg = (ts >= B.CUT).astype(int)
    rk = A["rk"].to_numpy()
    out = {"id": "H-RELX-35", "cells": [], "tables": {}}
    for side, nm, ev in ((1, "top", rk >= 0.98), (-1, "bottom", rk <= 0.02)):
        for k in (1, 4):
            y = A[f"y{k}"].to_numpy().astype(float)
            cell = {"cell": f"{nm}_h{k}", "sign": 1, "claim": True}
            for sg in (0, 1):
                m = (seg == sg) & ev & np.isfinite(y)
                cell[SEGN[sg]] = event_cell(-side * y[m], day[m], 1999, rng0(350 + k + 3 * sg + (side > 0)))
            out["cells"].append(cell)
    save("H-RELX-35", out)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "h26", "h27", "h31", "h33", "h34", "h35"])
    a = ap.parse_args()
    fn = {"build": build, "h26": h26, "h27": h27, "h31": h31, "h33": h33, "h34": h34, "h35": h35}[a.cmd]
    r = fn()
    if isinstance(r, dict) and "cells" in r:
        print(json.dumps([{k: v for k, v in c.items() if k in ("cell", "IS", "HO")} for c in r["cells"]], default=float)[:3000])
    else:
        print(r)


if __name__ == "__main__":
    main()
