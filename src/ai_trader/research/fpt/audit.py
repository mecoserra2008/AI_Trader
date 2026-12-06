"""FPT label-resolution audit (descriptive; coordinator request 2026-12-06): touch / first-passage labels from the lake's
3-second candles (flow_3s, the highest resolution we have) vs 1-minute klines (IX public files) vs 1-hour bars (lake), and
close-to-close vs range-based variance estimators against 3-second realised variance.

    python scripts/ops/governor.py run --mb 1200 --slots light --threads 2 --name fpt -- \
        uv run python -m ai_trader.research.fpt.audit run

Window: origins 2026-11-07 01:00 .. 2026-12-04 17:00 UTC (flow_3s starts 11-07; IX 1m ends 12-05 17:00; NNE's panel, the
source of the desk sigma, ends 12-04 21:00). This is inside the clean_holdout period: the audit compares LABELS built from
the same prices at three resolutions and variance estimators with each other. No model is scored and no registered
statistic is computed; the access is logged in data/research/fpt/sealed/holdout_access.jsonl.

Labels share one reference price c0 = log C_{t-1} (lake 1h close) and one barrier set (k sig_h, the stage-0 definition), so
differences come only from the path resolution. 3-second windows need >= 99 % of their candles present (the collector stops
when the laptop sleeps); a present candle without trades has no high / low (no extreme).
"""

from __future__ import annotations

import glob
import sys
import time
from datetime import UTC, datetime

import numpy as np
import polars as pl

from ai_trader.research.fpt import common as C

T0 = datetime(2026, 11, 7, tzinfo=UTC)
T_END = datetime(2026, 12, 5, 17, 0, tzinfo=UTC)  # IX 1m end
T0_US = int(T0.timestamp() * 1e6)
TE_US = int(T_END.timestamp() * 1e6)
STEP3 = 3_000_000
WIN_MIN = (15, 60, 240, 1440)
KS = (0.5, 1.0, 2.0, 3.0)
COV_MIN = 0.99


def load_3s(symbols: list[str]) -> dict:
    """Per symbol, on the 3 s grid [T0, T_END): log high / low / close / mid relative to a reference (float32), presence."""
    n = (TE_US - T0_US) // STEP3
    out = {s: {"ref": None, "hi": np.full(n, np.nan, np.float32), "lo": np.full(n, np.nan, np.float32),
               "cl": np.full(n, np.nan, np.float32), "mid": np.full(n, np.nan, np.float32), "has": np.zeros(n, bool)}
           for s in symbols}
    days = sorted({p.split("date=")[1][:10] for p in glob.glob(str(C.root().parents[1] / "lake" / "flow_3s" / "venue=bybit"
                                                                       / "category=linear" / "date=*"))})
    for day in days:
        if not ("2026-11-07" <= day <= "2026-12-05"):
            continue
        fs = glob.glob(str(C.root().parents[1] / "lake" / "flow_3s" / "venue=bybit" / "category=linear" / f"date={day}" / "*.parquet"))
        df = (pl.scan_parquet(fs).filter(pl.col("symbol").is_in(symbols))
              .select("symbol", "event_ts", "high", "low", "close", "mid").collect())
        df = df.with_columns(pl.col("event_ts").dt.epoch("us").alias("t")).unique(["symbol", "t"], keep="last")
        for (sym,), g in df.group_by(["symbol"]):
            o = out[sym]
            t = g["t"].to_numpy()
            i = (t - T0_US) // STEP3
            ok = (i >= 0) & (i < n) & ((t - T0_US) % STEP3 == 0)
            if o["ref"] is None:
                c = g["close"].drop_nulls()
                o["ref"] = float(np.log(c[0])) if len(c) else 0.0
            ref = o["ref"]
            with np.errstate(all="ignore"):
                for col, key in (("high", "hi"), ("low", "lo"), ("close", "cl"), ("mid", "mid")):
                    v = np.log(g[col].cast(pl.Float64).fill_null(np.nan).to_numpy()) - ref
                    o[key][i[ok]] = v[ok].astype(np.float32)
            o["has"][i[ok]] = True
        print("3s", day, df.height, flush=True)
        del df
    return out


def first_touch(lh: np.ndarray, ll: np.ndarray, has: np.ndarray, step_s: int, starts: np.ndarray, c0: np.ndarray,
                sig: dict) -> dict:
    """First-touch time (seconds after t) per (k, window, side), NaN if none; same-bar ambiguity; window coverage.
    starts: grid index of the first sub-bar of each origin's window. lh/ll may be NaN (no trade)."""
    nsub = 86400 // step_s
    N = len(lh)
    out: dict = {}
    for a in range(0, len(starts), 64):
        st = starts[a:a + 64]
        idx = st[:, None] + np.arange(nsub)[None, :]
        inb = idx < N
        idc = np.minimum(idx, N - 1)
        hi = np.where(inb, lh[idc], np.nan)
        lo = np.where(inb, ll[idc], np.nan)
        hs = np.where(inb, has[idc], False)
        U = np.fmax.accumulate(np.where(np.isfinite(hi), hi, -np.inf), axis=1) - c0[a:a + 64, None]
        D = np.fmin.accumulate(np.where(np.isfinite(lo), lo, np.inf), axis=1) - c0[a:a + 64, None]
        for wm in WIN_MIN:
            nb = wm * 60 // step_s
            if nb == 0:  # window shorter than one bar (15 min on 1 h bars): not resolvable at this step
                none = np.full(len(st), np.nan, np.float32)
                out.setdefault(f"cov_{wm}", []).append(np.zeros(len(st)))
                for k in KS:
                    out.setdefault(f"tu_{k:g}_{wm}", []).append(none)
                    out.setdefault(f"td_{k:g}_{wm}", []).append(none)
                    out.setdefault(f"amb_{k:g}_{wm}", []).append(np.zeros(len(st), bool))
                continue
            cov = hs[:, :nb].mean(1)
            out.setdefault(f"cov_{wm}", []).append(cov)
            for k in KS:
                b = k * sig[wm][a:a + 64]
                mu = U[:, :nb] >= b[:, None]
                md = D[:, :nb] <= -b[:, None]
                fu = np.where(mu.any(1), mu.argmax(1), -1)
                fd = np.where(md.any(1), md.argmax(1), -1)
                out.setdefault(f"tu_{k:g}_{wm}", []).append(np.where(fu >= 0, (fu + 1) * step_s, np.nan).astype(np.float32))
                out.setdefault(f"td_{k:g}_{wm}", []).append(np.where(fd >= 0, (fd + 1) * step_s, np.nan).astype(np.float32))
                out.setdefault(f"amb_{k:g}_{wm}", []).append((fu >= 0) & (fu == fd))
    return {k: np.concatenate(v) for k, v in out.items()}


def vol_hours(g3: dict, m1: pl.DataFrame, h1: dict, hours_us: np.ndarray, ref: float) -> pl.DataFrame:
    """Per hour: RV from 3 s (last and mid, close-to-close) vs 1m close-to-close / Parkinson / Garman-Klass / Rogers-Satchell
    and the hourly-bar versions. All in log-price variance units."""
    rows = []
    ln2 = np.log(2.0)
    t1 = m1["t"].to_numpy()
    o1, h1m, l1m, c1 = (np.log(m1[c].to_numpy()) for c in ("open", "high", "low", "close"))
    for hu in hours_us:
        i0 = (hu - T0_US) // STEP3
        sl = slice(int(i0), int(i0) + 1200)
        if i0 < 0 or i0 + 1200 > len(g3["has"]):
            continue
        cov = g3["has"][sl].mean()
        if cov < COV_MIN:
            continue
        cl = pl.Series(g3["cl"][sl]).fill_nan(None).forward_fill().to_numpy().astype(np.float64)
        md = pl.Series(g3["mid"][sl]).fill_nan(None).forward_fill().to_numpy().astype(np.float64)
        rv_last = np.nansum(np.diff(cl) ** 2)
        rv_mid = np.nansum(np.diff(md) ** 2)
        j = np.searchsorted(t1, [hu, hu + 3_600_000_000])
        if j[1] - j[0] < 58:
            continue
        o, h, l_, c = o1[j[0]:j[1]], h1m[j[0]:j[1]], l1m[j[0]:j[1]], c1[j[0]:j[1]]
        cprev = c1[j[0] - 1] if j[0] > 0 else o[0]
        cc = np.sum(np.diff(np.concatenate([[cprev], c])) ** 2)
        pk = np.sum((h - l_) ** 2) / (4 * ln2)
        gk = np.sum(0.5 * (h - l_) ** 2 - (2 * ln2 - 1) * (c - o) ** 2)
        rs = np.sum((h - c) * (h - o) + (l_ - c) * (l_ - o))
        k = h1["idx"].get(int(hu))
        if k is None:
            continue
        O, H, L, Cc, Cp = (h1[x][k] for x in ("o", "h", "l", "c", "cp"))
        rows.append({"t": int(hu), "cov3s": float(cov), "rv3s_last": rv_last, "rv3s_mid": rv_mid, "cc1m": cc, "pk1m": pk,
                     "gk1m": gk, "rs1m": rs, "cc1h": (Cc - Cp) ** 2, "pk1h": (H - L) ** 2 / (4 * ln2),
                     "gk1h": 0.5 * (H - L) ** 2 - (2 * ln2 - 1) * (Cc - O) ** 2, "rs1h": (H - Cc) * (H - O) + (L - Cc) * (L - O)})
    _ = ref
    return pl.DataFrame(rows)


def run() -> None:
    from ai_trader.research.fpt.labels import ix_1m, lake_bars  # noqa: F401
    from ai_trader.storage.lake import Lake

    C.log_holdout_access("FPT label-resolution audit 2026-11-07..12-05 (3s vs 1m vs 1h labels and variance estimators; "
                         "descriptive, no model scored)")
    t0 = time.time()
    P = C.load_panel_holdout(("ts", "symbols", "s", "lfac", "present"))
    syms = [str(s) for s in P["symbols"] if str(s) not in C.EXCLUDED]
    lake = Lake()
    lake.con.execute("SET memory_limit='350MB'")  # the governor job cap is the hard limit; leave room for the 3 s grids
    lake.con.execute("SET threads=1")
    lab_rows, vol_rows = [], []
    col = {str(s): j for j, s in enumerate(P["symbols"])}
    g3: dict = {}
    for b in range(0, len(syms), 4):  # 3 s grids for 4 symbols at a time (all at once exceeded 2 GB)
        g3.clear()
        g3.update(load_3s(syms[b:b + 4]))
        for sym in syms[b:b + 4]:
            _audit_symbol(sym, col[sym], g3, P, lake, lab_rows, vol_rows, t0)
    out = C.sub("out")
    L = pl.DataFrame(lab_rows)
    L.write_parquet(out / "audit_labels.parquet")
    V = pl.concat(vol_rows) if vol_rows else pl.DataFrame()
    V.write_parquet(out / "audit_vol_hours.parquet")
    C.write_json(out / "audit_summary.json", summarise(L, V))
    print("audit written", round(time.time() - t0), "s", flush=True)


def _audit_symbol(sym: str, j: int, g3: dict, P: dict, lake, lab_rows: list, vol_rows: list, t0: float) -> None:
    from ai_trader.research.fpt.labels import lake_bars

    if True:
        if sym not in g3 or g3[sym]["ref"] is None:
            return
        o3 = g3[sym]
        ref = o3["ref"]
        b1 = lake_bars(sym, "1h", lake, end=T_END)
        b1 = b1.filter(pl.col("t") >= T0_US - 3_600_000_000)
        th = b1["t"].to_numpy()
        lc = np.log(b1["close"].to_numpy()) - ref
        idx = {int(t): i for i, t in enumerate(th)}
        ts = P["ts"]
        sel = np.flatnonzero((ts >= T0_US + 3_600_000_000) & (ts + 24 * C.HOUR <= TE_US) & P["present"][:, j]
                             & np.isfinite(P["s"][:, j]))
        sel = np.array([r for r in sel if int(ts[r]) - C.HOUR in idx])
        if not len(sel):
            return
        tor = ts[sel]
        c0 = np.array([lc[idx[int(t) - C.HOUR]] for t in tor])
        s = P["s"][sel, j].astype(np.float64)
        lf = P["lfac"][sel, j, :].astype(np.float64)
        sig = {15: C.sig_h(s, lf, 0.25), 60: C.sig_h(s, lf, 1), 240: C.sig_h(s, lf, 4), 1440: C.sig_h(s, lf, 24)}
        # 3 s
        st3 = ((tor - T0_US) // STEP3).astype(np.int64)
        r3 = first_touch(o3["hi"].astype(np.float64), o3["lo"].astype(np.float64), o3["has"], 3, st3, c0, sig)
        # 1 m (IX klines)
        m1 = pl.scan_parquet(C.root().parent / "ix" / "raw" / "k1m" / f"{sym}.parquet").collect()
        m1 = m1.with_columns(pl.col("event_ts").dt.epoch("us").alias("t")).filter(
            (pl.col("t") >= T0_US - 3_600_000_000) & (pl.col("t") < TE_US)).sort("t").unique("t", keep="last", maintain_order=True)
        n1 = (TE_US - T0_US) // 60_000_000
        lh1, ll1, has1 = np.full(n1, np.nan), np.full(n1, np.nan), np.zeros(n1, bool)
        i1 = (m1["t"].to_numpy() - T0_US) // 60_000_000
        ok1 = (i1 >= 0) & (i1 < n1)
        lh1[i1[ok1]] = np.log(m1["high"].to_numpy()[ok1]) - ref
        ll1[i1[ok1]] = np.log(m1["low"].to_numpy()[ok1]) - ref
        has1[i1[ok1]] = True
        r1 = first_touch(lh1, ll1, has1, 60, ((tor - T0_US) // 60_000_000).astype(np.int64), c0, sig)
        # 1 h (lake)
        nh = (TE_US - T0_US) // 3_600_000_000
        lhh, llh, hash_ = np.full(nh, np.nan), np.full(nh, np.nan), np.zeros(nh, bool)
        ih = (th - T0_US) // 3_600_000_000
        okh = (ih >= 0) & (ih < nh)
        lhh[ih[okh]] = np.log(b1["high"].to_numpy()[okh]) - ref
        llh[ih[okh]] = np.log(b1["low"].to_numpy()[okh]) - ref
        hash_[ih[okh]] = True
        rh = first_touch(lhh, llh, hash_, 3600, ((tor - T0_US) // 3_600_000_000).astype(np.int64), c0, sig)
        for wm in WIN_MIN:
            ok = (r3[f"cov_{wm}"] >= COV_MIN) & (r1[f"cov_{wm}"] >= 0.999)
            okh_ = ok & (rh[f"cov_{wm}"] >= 0.999) if wm >= 60 else np.zeros_like(ok)
            for k in KS:
                for side in ("u", "d"):
                    y3 = np.isfinite(r3[f"t{side}_{k:g}_{wm}"])
                    y1 = np.isfinite(r1[f"t{side}_{k:g}_{wm}"])
                    yh = np.isfinite(rh[f"t{side}_{k:g}_{wm}"])
                    dt = (r1[f"t{side}_{k:g}_{wm}"] - r3[f"t{side}_{k:g}_{wm}"])[ok & y1 & y3]
                    lab_rows.append({"sym": sym, "k": k, "win_min": wm, "side": "up" if side == "u" else "dn",
                                     "n": int(ok.sum()), "rate_3s": float(y3[ok].mean()) if ok.any() else np.nan,
                                     "rate_1m": float(y1[ok].mean()) if ok.any() else np.nan,
                                     "only_1m": int((y1 & ~y3)[ok].sum()), "only_3s": int((y3 & ~y1)[ok].sum()),
                                     "n_h": int(okh_.sum()), "only_1h": int((yh & ~y3)[okh_].sum()),
                                     "only_3s_vs_1h": int((y3 & ~yh)[okh_].sum()),
                                     "rate_1h": float(yh[okh_].mean()) if okh_.any() else np.nan,
                                     "median_dt_1m_minus_3s_s": float(np.median(dt)) if len(dt) else np.nan})
                # ordering of the symmetric pair at each resolution
                u3, d3 = r3[f"tu_{k:g}_{wm}"], r3[f"td_{k:g}_{wm}"]
                both3 = ok & np.isfinite(u3) & np.isfinite(d3)
                ex3 = ok & (np.isfinite(u3) | np.isfinite(d3))
                up3 = np.where(np.isfinite(u3), u3, np.inf) < np.where(np.isfinite(d3), d3, np.inf)
                u1, d1 = r1[f"tu_{k:g}_{wm}"], r1[f"td_{k:g}_{wm}"]
                up1 = np.where(np.isfinite(u1), u1, np.inf) < np.where(np.isfinite(d1), d1, np.inf)
                amb1 = r1[f"amb_{k:g}_{wm}"] & ok
                amb3 = r3[f"amb_{k:g}_{wm}"] & ok
                ambh = rh[f"amb_{k:g}_{wm}"] & okh_
                res = ex3 & ~amb1 & ~amb3
                lab_rows.append({"sym": sym, "k": k, "win_min": wm, "side": "pair", "n": int(ok.sum()), "exits_3s": int(ex3.sum()),
                                 "both_sides_3s": int(both3.sum()), "amb_3s": int(amb3.sum()), "amb_1m": int(amb1.sum()),
                                 "amb_1h": int(ambh.sum()), "amb_1m_resolved_by_3s": int((amb1 & ~amb3 & ex3).sum()),
                                 "order_agree_1m_3s": int((up1 == up3)[res].sum()), "order_n": int(res.sum())})
        # variance estimators per hour
        hcols = {"idx": {}, "o": [], "h": [], "l": [], "c": [], "cp": []}
        for i in range(1, b1.height):
            hcols["idx"][int(th[i])] = len(hcols["o"])
            hcols["o"].append(np.log(b1["open"][i]) - ref)
            hcols["h"].append(np.log(b1["high"][i]) - ref)
            hcols["l"].append(np.log(b1["low"][i]) - ref)
            hcols["c"].append(np.log(b1["close"][i]) - ref)
            hcols["cp"].append(np.log(b1["close"][i - 1]) - ref)
        hours = th[(th >= T0_US) & (th + 3_600_000_000 <= TE_US)]
        mm = m1.with_columns([(pl.col(c).log() - ref).exp() * 0 + pl.col(c) for c in ("open",)])  # unchanged copy
        v = vol_hours(o3, mm, hcols, hours, ref)
        if v.height:
            vol_rows.append(v.with_columns(pl.lit(sym).alias("sym")))
        print(sym, len(sel), "origins", round(time.time() - t0), "s", flush=True)


def summarise(L: pl.DataFrame, V: pl.DataFrame) -> dict:
    res: dict = {"labels": {}, "order": {}, "vol": {}}
    T = L.filter(pl.col("side") != "pair")
    for (k, wm), g in T.group_by(["k", "win_min"], maintain_order=True):
        n = int(g["n"].sum())
        nh = int(g["n_h"].sum())
        res["labels"][f"k{k:g}_w{wm}"] = {
            "n": n, "rate_3s": float((g["rate_3s"] * g["n"]).sum() / max(n, 1)), "rate_1m": float((g["rate_1m"] * g["n"]).sum() / max(n, 1)),
            "disagree_1m_vs_3s": float((g["only_1m"].sum() + g["only_3s"].sum()) / max(n, 1)),
            "only_1m_share": float(g["only_1m"].sum() / max(n, 1)), "only_3s_share": float(g["only_3s"].sum() / max(n, 1)),
            "disagree_1h_vs_3s": float((g["only_1h"].sum() + g["only_3s_vs_1h"].sum()) / max(nh, 1)) if nh else None,
            "only_1h_share": float(g["only_1h"].sum() / max(nh, 1)) if nh else None,
            "only_3s_vs_1h_share": float(g["only_3s_vs_1h"].sum() / max(nh, 1)) if nh else None,
            "median_dt_1m_minus_3s_s": float(g["median_dt_1m_minus_3s_s"].drop_nans().median() or np.nan)}
    by_tok = (T.group_by("sym").agg(((pl.col("only_1m") + pl.col("only_3s")).sum() / pl.col("n").sum()).alias("disagree_1m_3s"),
                                    ((pl.col("only_1h") + pl.col("only_3s_vs_1h")).sum() / pl.col("n_h").sum()).alias("disagree_1h_3s"))
              .sort("disagree_1m_3s", descending=True))
    res["labels_by_token"] = by_tok.to_dicts()
    Pp = L.filter(pl.col("side") == "pair")
    for (k, wm), g in Pp.group_by(["k", "win_min"], maintain_order=True):
        ex = int(g["exits_3s"].sum())
        res["order"][f"k{k:g}_w{wm}"] = {"exits_3s": ex, "amb_3s_share": float(g["amb_3s"].sum() / max(ex, 1)),
                                        "amb_1m_share": float(g["amb_1m"].sum() / max(ex, 1)),
                                        "amb_1h_share": float(g["amb_1h"].sum() / max(ex, 1)),
                                        "amb_1m_resolved_by_3s": int(g["amb_1m_resolved_by_3s"].sum()),
                                        "order_agreement_1m_3s": float(g["order_agree_1m_3s"].sum() / max(int(g["order_n"].sum()), 1))}
    if V.height:
        est = ["cc1m", "pk1m", "gk1m", "rs1m", "cc1h", "pk1h", "gk1h", "rs1h", "rv3s_last"]
        V = V.sort(["sym", "t"])
        for target in ("rv3s_mid", "rv3s_last"):
            tv = np.log(np.maximum(V[target].to_numpy(), 1e-12))
            nxt = V.with_columns(pl.col(target).shift(-1).over("sym").alias("nx"),
                                 (pl.col("t").shift(-1).over("sym") - pl.col("t")).alias("dtn"))
            ny = np.log(np.maximum(nxt["nx"].fill_null(np.nan).to_numpy(), 1e-12))
            okn = (nxt["dtn"].fill_null(0).to_numpy() == 3_600_000_000) & np.isfinite(ny)
            for e in est:
                if e == target:
                    continue
                x = np.log(np.maximum(V[e].to_numpy(), 1e-12))
                d = x - tv
                ok = np.isfinite(d) & (V[e].to_numpy() > 0)
                # one-hour-ahead: OLS of log target(t+1) on log estimator(t)
                o2 = okn & ok
                A_ = np.c_[np.ones(o2.sum()), x[o2]]
                beta = np.linalg.lstsq(A_, ny[o2], rcond=None)[0]
                r = ny[o2] - A_ @ beta
                res["vol"][f"{e}_vs_{target}"] = {
                    "n": int(ok.sum()), "zero_share": float((V[e].to_numpy() <= 0).mean()),
                    "mean_log_ratio": float(d[ok].mean()), "sd_log_ratio": float(d[ok].std()),
                    "corr_log": float(np.corrcoef(x[ok], tv[ok])[0, 1]),
                    "next_hour_r2": float(1 - r.var() / ny[o2].var())}
    return res


if __name__ == "__main__":
    if sys.argv[1:2] == ["run"]:
        run()
