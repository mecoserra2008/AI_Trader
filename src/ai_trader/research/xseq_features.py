"""XSEQ features: monthly and weekly cross-sections of U_US with the registered signals and open-to-open forward returns.

    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.xseq_features build   # -> data/research/xseq/{monthly,weekly}.parquet

Definitions (research/hypotheses.yaml, block XSEQ + operational clarifications):
* monthly D = FUNDX month-ends; weekly D = last session of each ISO week (from the first FUNDX month-end).
* signals at the close of D; fill at the adjusted open of D+1 (k0); exit at the adjusted open of the session after the next
  D (k1); a name without an exit open exits at its last adjusted close; a name without a fill open is skipped.
* mom = ln P(D-21) / P(D-252); resmom = Blitz-Huij-Martens residual 12-1 on the FUNDX in-house MKT / SMB / HML;
  ind = mcap-weighted subsector mean of ln P(D-21) / P(D-126) (>= 5 members); rev_idx / rev_sec = 1-week log return minus
  the VW index / sector index; rsi_idx / rsi_sec = Wilder RSI(14) of the daily changes of ln(P / I).
* idx_fwd = log of the mcap-weighted mean of exp(r_fwd) over the same cross-section (the VW index over the same window);
  rel_fwd = r_fwd - idx_fwd. Segment = fill date (llm_in_sample before 2026-07-01).
"""

from __future__ import annotations

import gc
import json
import sys
from datetime import date

import numpy as np
import polars as pl

from ai_trader.research import fundx_data as FD
from ai_trader.research.fundx_panel import ffill, load_mats
from ai_trader.research.xseq_data import OUT, QQQ_ID

CUT = np.datetime64("2026-07-01")
RSI_N = 14
MIN_IND = 5
MIN_PX = 5.0


def wilder_rsi(dx: np.ndarray, n: int = RSI_N) -> np.ndarray:
    """Wilder RSI over axis 0 of a (T, k) matrix of changes; NaN until n valid changes; NaN changes skip (state kept)."""
    T, k = dx.shape
    out = np.full((T, k), np.nan, dtype=np.float32)
    ag = np.full(k, np.nan)
    al = np.full(k, np.nan)
    cnt = np.zeros(k, dtype=np.int32)
    a = 1.0 / n
    for t in range(T):
        x = dx[t].astype(np.float64)
        ok = np.isfinite(x)
        g = np.where(ok, np.maximum(x, 0.0), 0.0)
        lo = np.where(ok, np.maximum(-x, 0.0), 0.0)
        first = ok & (cnt == 0)
        ag[first] = g[first]
        al[first] = lo[first]
        upd = ok & (cnt > 0)
        ag[upd] = (1 - a) * ag[upd] + a * g[upd]
        al[upd] = (1 - a) * al[upd] + a * lo[upd]
        cnt += ok
        with np.errstate(divide="ignore", invalid="ignore"):
            tot = ag + al
            rsi = np.where(tot > 0, 100.0 * ag / tot, 50.0)
        rsi[cnt < n] = np.nan
        out[t] = rsi
    return out


def week_ends(days: np.ndarray) -> list[int]:
    """Row index of the last session of each ISO week (the last week only if a later session exists)."""
    d = days.astype("datetime64[D]")
    wk = (d - np.datetime64("1970-01-05")).astype(int) // 7                # Monday-anchored week number
    return [int(i) for i in np.nonzero(wk[1:] != wk[:-1])[0]]


def bybit_map() -> dict[str, str]:
    by = json.loads((FD.ROOT / "data" / "research" / "dcxt" / "universe.json").read_text(encoding="utf-8"))["symbols"]
    tick = {r["underlying"].replace(".", "-").upper(): s for s, r in by.items() if r["type"] == "stock" and r["region"] == "US"}
    tick.update({r["underlying"].upper(): s for s, r in by.items() if r["type"] == "stock" and r["region"] == "US"})
    return tick


def residual_momentum(window: int = 36, min_obs: int = 24) -> pl.DataFrame:
    """resmom at D_m from FUNDX monthly periods m-36 .. m-2 (period m-1 ends one session after D_m: excluded).

    Months are the FUNDX panel month-ends; factor rows missing for the last month-ends (no complete period yet) are NaN.
    Only (security, D_m) pairs where the security is in U_US at D_m are computed."""
    p = pl.read_parquet(OUT / "panel_clean.parquet", columns=["security_id", "D", "r21"])
    fac = pl.read_parquet(OUT / "factors_clean.parquet")
    Dl = sorted(p["D"].unique().to_list())
    pos = {d: i for i, d in enumerate(Dl)}
    nM = len(Dl)
    F = np.full((nM, 3), np.nan)
    rf = np.full(nM, np.nan)
    for row in fac.iter_rows(named=True):
        if row["D"] in pos:
            F[pos[row["D"]]] = (row["MKT"], row["SMB"], row["HML"])
            rf[pos[row["D"]]] = row["rf"]
    p = p.with_columns(pl.col("D").replace_strict(pos, return_dtype=pl.Int32).alias("mi"))
    rows_s, rows_d, rows_v = [], [], []
    for (sid,), g in p.group_by(["security_id"]):
        mi = g["mi"].to_numpy()
        ex_full = np.full(nM, np.nan)
        ex_full[mi] = np.exp(g["r21"].to_numpy()) - 1 - rf[mi]
        for m in mi:
            if m < 13:
                continue
            lo = max(0, m - window)
            y = ex_full[lo:m - 1]                       # periods lo .. m-2
            X = F[lo:m - 1]
            ok = np.isfinite(y) & np.all(np.isfinite(X), axis=1)
            if ok.sum() < min_obs:
                continue
            last11 = np.arange(m - 12, m - 1) - lo     # periods m-12 .. m-2
            if not np.all(ok[last11]):
                continue
            Xo = np.c_[np.ones(ok.sum()), X[ok]]
            b, *_ = np.linalg.lstsq(Xo, y[ok], rcond=None)
            res = np.full(len(y), np.nan)
            res[ok] = y[ok] - Xo @ b
            sd = np.nanstd(res[ok], ddof=4)
            if not sd > 0:
                continue
            rows_s.append(sid)
            rows_d.append(Dl[m])
            rows_v.append(float(np.sum(res[last11]) / sd))
    out = pl.DataFrame({"security_id": rows_s, "D": rows_d, "resmom": rows_v})
    print(f"resmom: {out.height} rows, {out['D'].n_unique()} month-ends ({min(rows_d)} .. {max(rows_d)})", flush=True)
    return out


def build() -> None:
    M = load_mats()
    days, ids = M["days"], M["ids"]
    nd, ns = M["ladj"].shape
    traded = ~np.isnan(M["ladj"])
    la = ffill(M.pop("ladj"))
    clo = M.pop("close")
    del M
    gc.collect()
    lo = np.load(OUT / "lopen.npy")
    z = np.load(OUT / "index.npz", allow_pickle=False)
    idx, sidx, sectors = z["idx"], z["sidx"], z["sectors"].tolist()
    last_tr = np.where(traded, np.arange(nd, dtype=np.int32)[:, None], np.int32(-10**6))
    np.maximum.accumulate(last_tr, axis=0, out=last_tr)
    del traded
    panel = pl.read_parquet(OUT / "panel_clean.parquet", columns=["D", "d_i", "c", "security_id", "mcap", "sector_id", "subsector_id", "ticker"])
    me = sorted(panel["d_i"].unique().to_list())
    we = [i for i in week_ends(days) if i >= me[0]]
    rows_all = sorted(set(me) | set(we))
    rpos = {r: i for i, r in enumerate(rows_all)}
    clo_s, ltr_s = clo[rows_all], last_tr[rows_all]
    del clo, last_tr
    gc.collect()
    # daily changes and RSI (sampled at the D rows only)
    r1 = np.vstack([np.full((1, ns), np.nan, np.float32), np.diff(la, axis=0)])
    ri = np.r_[np.nan, np.diff(idx)].astype(np.float32)
    secs = pl.read_parquet(FD.RAW / "secs.parquet")
    assert secs["security_id"].to_list() == ids.tolist()
    sec_of = secs["sector_id"].fill_null("_none").to_numpy()
    scol = np.array([sectors.index(s) if s in sectors else -1 for s in sec_of])
    rs = np.vstack([np.full((1, len(sectors)), np.nan), np.diff(sidx, axis=0)]).astype(np.float32)
    rsi_i = wilder_rsi(r1 - ri[:, None])[rows_all]
    gc.collect()
    rsec = np.where(scol[None, :] >= 0, rs[:, np.clip(scol, 0, None)], np.nan).astype(np.float32)
    rsi_s = wilder_rsi(r1 - rsec)[rows_all]
    del rsec
    gc.collect()
    qcol = int(np.nonzero(ids == QQQ_ID)[0][0])
    rq = r1[:, qcol].astype(np.float64)
    resm = residual_momentum()
    tick = bybit_map()
    panel = panel.with_columns(pl.col("ticker").str.to_uppercase().replace_strict(tick, default=None).alias("bybit"))
    me_arr = np.array(me)

    def cross(d: int, nxt: int | None, base: pl.DataFrame, me_i: int) -> pl.DataFrame | None:
        cc = base["c"].to_numpy()
        mcap = base["mcap"].to_numpy() * np.exp(la[d, cc] - la[me_i, cc])
        k0 = d + 1
        if k0 >= nd:
            return None
        if nxt is not None and nxt + 1 < nd:
            k1 = nxt + 1
            ex = np.where(np.isfinite(lo[k1, cc]), lo[k1, cc], la[k1, cc]).astype(np.float64)
            r_fwd = ex - lo[k0, cc]
        else:
            k1 = -1
            r_fwd = np.full(len(cc), np.nan)
        ok = np.isfinite(r_fwd)
        if ok.sum() > 0:
            w = mcap[ok]
            idx_fwd = float(np.log(np.sum(w * np.exp(r_fwd[ok])) / np.sum(w)))
        else:
            idx_fwd = float("nan")
        mom = la[d - 21, cc] - la[d - 252, cc] if d >= 252 else np.full(len(cc), np.nan)
        m6 = la[d - 21, cc] - la[d - 126, cc]
        rev_i = (la[d, cc] - la[d - 5, cc]) - (idx[d] - idx[d - 5])
        sc = scol[cc]
        rev_s = (la[d, cc] - la[d - 5, cc]) - np.where(sc >= 0, sidx[d, np.clip(sc, 0, None)] - sidx[d - 5, np.clip(sc, 0, None)], np.nan)
        with np.errstate(all="ignore"):
            vol = np.nanstd(r1[d - 125:d + 1, cc], axis=0) * np.sqrt(252)
            rw = r1[d - 251:d + 1, cc].astype(np.float64)
            qw = rq[d - 251:d + 1]
            okq = np.isfinite(qw)
            rw, qw = rw[okq], qw[okq]
            iw = np.r_[np.nan, np.diff(idx)][d - 251:d + 1][okq]
            okw = np.isfinite(rw)

            def beta(x: np.ndarray) -> np.ndarray:
                m = okw & np.isfinite(x)[:, None]
                xm = np.where(m, x[:, None], np.nan)
                ym = np.where(m, rw, np.nan)
                xc = xm - np.nanmean(xm, axis=0)
                yc = ym - np.nanmean(ym, axis=0)
                b = np.nansum(xc * yc, axis=0) / np.nansum(xc * xc, axis=0)
                return np.where(m.sum(axis=0) >= 126, b, np.nan)
            bq = beta(qw)
            bi = beta(iw)
        df = base.with_columns(
            pl.lit(days[d].astype(object)).alias("D"), pl.lit(d).alias("d_i"), pl.lit(k0).alias("k0"), pl.lit(k1).alias("k1"),
            pl.Series("mcap", mcap), pl.Series("mom", mom.astype(np.float64)), pl.Series("_m6", m6.astype(np.float64)),
            pl.Series("rev_idx", rev_i.astype(np.float64)), pl.Series("rev_sec", rev_s.astype(np.float64)),
            pl.Series("rsi_idx", rsi_i[rpos[d], cc].astype(np.float64)), pl.Series("rsi_sec", rsi_s[rpos[d], cc].astype(np.float64)),
            pl.Series("vol", vol.astype(np.float64)), pl.Series("beta_q", bq), pl.Series("beta_i", bi),
            pl.Series("r_fwd", r_fwd), pl.lit(idx_fwd).alias("idx_fwd"),
            pl.lit("clean_holdout" if days[k0] >= CUT else "llm_in_sample").alias("seg"))
        # industry 6-1: mcap-weighted subsector mean over this cross-section (>= MIN_IND members)
        ind = (df.filter(pl.col("_m6").is_finite() & pl.col("subsector_id").is_not_null())
               .group_by("subsector_id").agg(((pl.col("_m6") * pl.col("mcap")).sum() / pl.col("mcap").sum()).alias("ind"), pl.len().alias("n_ind"))
               .filter(pl.col("n_ind") >= MIN_IND).select("subsector_id", "ind"))
        df = df.join(ind, on="subsector_id", how="left").drop("_m6")
        return df.with_columns((pl.col("r_fwd") - pl.col("idx_fwd")).alias("rel_fwd"), pl.col("mcap").log().alias("lnmcap"))

    resm.write_parquet(OUT / "resmom.parquet")
    for name, Ds in (("monthly", me), ("weekly", we)):
        pdir = OUT / f"parts_{name}"
        pdir.mkdir(exist_ok=True)
        for f_old in pdir.glob("*.parquet"):
            f_old.unlink()
        parts, k = [], 0
        for j, d in enumerate(Ds):
            me_i = int(me_arr[me_arr <= d].max())
            base = panel.filter(pl.col("d_i") == me_i).select("c", "security_id", "mcap", "sector_id", "subsector_id", "ticker", "bybit")
            if name == "weekly" and d != me_i:
                cc = base["c"].to_numpy()
                keep = ((d - ltr_s[rpos[d], cc]) <= 5) & (np.nan_to_num(clo_s[rpos[d], cc]) >= MIN_PX)
                base = base.filter(pl.Series(keep))
            nxt = Ds[j + 1] if j + 1 < len(Ds) else None
            df = cross(d, nxt, base, me_i)
            if df is not None:
                parts.append(df)
            if len(parts) >= 40 or (j == len(Ds) - 1 and parts):
                pl.concat(parts, how="vertical_relaxed").write_parquet(pdir / f"c{k:04d}.parquet")
                parts, k = [], k + 1
                gc.collect()
            if j % 100 == 0:
                print(f"  {name} {days[d]}: {base.height} names", flush=True)
    print("parts written; run `finalize monthly` and `finalize weekly` (separate processes)", flush=True)


def finalize(name: str) -> None:
    """Attach residual momentum (latest month-end value <= D, within 35 days) chunk by chunk, then stream to one file."""
    pdir = OUT / f"parts_{name}"
    fdir = OUT / f"final_{name}"
    fdir.mkdir(exist_ok=True)
    for f_old in fdir.glob("*.parquet"):
        f_old.unlink()
    rm = pl.read_parquet(OUT / "resmom.parquet").with_columns(pl.col("D").cast(pl.Date)).sort("security_id", "D")
    for f in sorted(pdir.glob("*.parquet")):
        out = pl.read_parquet(f).drop("ticker").with_columns(pl.col("D").cast(pl.Date)).sort("security_id", "D")
        out = out.join_asof(rm.rename({"D": "D_rm"}), left_on="D", right_on="D_rm", by="security_id", strategy="backward", check_sortedness=False)
        out = out.with_columns(pl.when((pl.col("D") - pl.col("D_rm")).dt.total_days() <= 35).then(pl.col("resmom")).alias("resmom")).drop("D_rm")
        out.sort("D", "security_id").write_parquet(fdir / f.name)
        del out
        gc.collect()
    pl.scan_parquet(fdir / "*.parquet").sink_parquet(OUT / f"{name}.parquet")
    n = pl.scan_parquet(OUT / f"{name}.parquet").select(pl.len(), pl.col("D").n_unique().alias("nD"), pl.col("D").min().alias("D0"), pl.col("D").max().alias("D1")).collect()
    print(f"{name}: {n.row(0)}", flush=True)


def main(argv: list[str] | None = None) -> int:
    a = (argv or sys.argv[1:]) or ["build"]
    if a[0] == "build":
        build()
    elif a[0] == "finalize":
        finalize(a[1])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
