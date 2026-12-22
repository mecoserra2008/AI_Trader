"""MODX stage 4, part 2: level events, the k / m outcome grid and the context join (registered: H-MODX-41..57,
research/hypotheses_pending/MODX_S4.yaml).

    .venv/Scripts/python.exe scripts/ops/governor.py run --mb 600 --slots light --name modx_s4 -- \
        .venv/Scripts/python.exe -m ai_trader.research.modx.s4_events build is|ho [SYM,...]

Events = SRZ stage-A zone and placebo events (data/research/srz/events_{seg}; reused). Each is re-resolved on Bybit 1m bars
(IS: the FPT 1m backfill; HO: the IX 1m files - the SRZ sources) for the grid HOLD(k, m), k, m in {0.5, 1, 2} sigma_1, with
the SRZ censoring rules; also C4 (excursion beyond the far edge within 240 min after the m = 1 break), over4 (within 240 min
of the touch), the fill flag of the pessimistic fade (touch minute trades >= 2 bp beyond the near edge) and the 1h ATR(14).
Context: 4h spec A signal / tsmom / vol ratio (modx series cache), stage-1 frozen-fold Kalman / MS-AR drift and the
G2-r vol state (data/research/modx/stage1/*.pkl), Binance funding and OI, and the flow features (s4_flow fits) at the last
completed 15m bar ending at or before the touch minute. Everything is known before the touch.
"""

from __future__ import annotations

import gc
import json
import pickle
import sys
import time
from datetime import UTC, datetime

import numpy as np
import polars as pl

from ai_trader.research.modx import data as D
from ai_trader.research.modx import s4_flow as F

OUT = F.OUT / "events"
SRZ = D.ROOT / "data" / "research" / "srz"
RELX = D.ROOT / "data" / "research" / "relx"
MIN_US = 60_000_000
HORIZON = 1440
POST = 240
KS = (0.5, 1.0, 2.0)
MS_ = (0.5, 1.0, 2.0)
HOLD, BREAK, UNRES, CENS_TOUCHMIN, CENS_SAME, CENS_GAP, CENS_NOTOUCH = 1, 0, 2, 3, 4, 5, 6
FILL_LOG = 2e-4
GROUPS = ("swing", "pext", "popen", "leg", "profile", "round")
FLOW_V = F.VARIANTS


def _ms(y, m=1, d=1) -> int:
    return int(datetime(y, m, d, tzinfo=UTC).timestamp() * 1000)


FOLD_EDGES = [(_ms(2023), "wf0"), (_ms(2024), "wf1"), (_ms(2025), "wf2"), (_ms(2026), "wf3"), (_ms(2026, 7), "wf4")]


def fold_of(t_ms: np.ndarray) -> np.ndarray:
    out = np.full(len(t_ms), "holdout", dtype=object)
    for edge, name in reversed(FOLD_EDGES):
        out[t_ms < edge] = name
    return out


# ====================================================================================================== 1m data
def load_1m(sym: str, seg: str) -> tuple[int, np.ndarray, np.ndarray]:
    from ai_trader.research.fpt import common as C
    from ai_trader.research.fpt.kline1m import out_dir

    lo_us = int(C.KNOWLEDGE_CUTOFF.timestamp() * 1e6)
    hi_us = int(C.HO_END.timestamp() * 1e6)
    files = sorted(out_dir(sym).glob("*.parquet")) if seg == "is" else [D.ROOT / "data" / "research" / "ix" / "raw" / "k1m" / f"{sym}.parquet"]

    def _read(f):                                   # one file at a time (memory cap): int64 us, high, low
        d = pl.read_parquet(f, columns=["event_ts", "high", "low"])
        t = d["event_ts"].dt.replace_time_zone(None).cast(pl.Datetime("us")).cast(pl.Int64).to_numpy()
        keep = (t < lo_us) if seg == "is" else ((t >= lo_us) & (t < hi_us))
        return t[keep], d["high"].cast(pl.Float64).to_numpy()[keep], d["low"].cast(pl.Float64).to_numpy()[keep]

    bounds = []
    for f in files:
        t, _, _ = _read(f)
        if len(t):
            bounds.append((int(t.min()), int(t.max())))
    t0 = min(b[0] for b in bounds)
    t1 = max(b[1] for b in bounds)
    if seg == "is" and t1 >= C.CUT:
        raise PermissionError(f"{sym}: 1m bar at/after the cutoff")
    n = int((t1 - t0) // MIN_US) + 1
    lh, ll = np.full(n, np.nan), np.full(n, np.nan)
    for f in files:                                  # later files overwrite (keep = last), as unique(keep="last")
        t, h, l_ = _read(f)
        i = (t - t0) // MIN_US
        with np.errstate(all="ignore"):
            lh[i] = np.log(h)
            ll[i] = np.log(l_)
        del t, h, l_
    gc.collect()
    return t0, lh, ll


def _first(mask: np.ndarray, W: int) -> np.ndarray:
    return np.where(mask.any(1), mask.argmax(1), W)


def resolve_grid(t0: int, lh: np.ndarray, ll: np.ndarray, ts_us: np.ndarray, side: np.ndarray, near: np.ndarray, far: np.ndarray,
                 s: np.ndarray, chunk: int = 256) -> dict[str, np.ndarray]:
    """Hold / break for every (k, m) of the grid with the SRZ rules; C4, over4, fill flag, minutes to resolution (1, 1)."""
    n = len(ts_us)
    N = len(lh)
    W = HORIZON + 1
    WX = HORIZON + POST + 1
    out = {f"code_{k}_{m}": np.full(n, CENS_NOTOUCH, np.int8) for k in KS for m in MS_}
    out.update({"tmin": np.full(n, -1, np.int16), "tres": np.full(n, -1, np.int32), "c4": np.full(n, np.nan, np.float32),
                "over4": np.full(n, np.nan, np.float32), "fill": np.zeros(n, bool), "mtm24": np.full(n, np.nan, np.float32)})
    for a in range(0, n, chunk):
        sl = slice(a, min(n, a + chunk))
        m0 = (ts_us[sl] - t0) // MIN_US
        sd = side[sl].astype(np.float64)[:, None]
        nr, fr, ss = near[sl][:, None], far[sl][:, None], s[sl].astype(np.float64)[:, None]
        idx = m0[:, None] + np.arange(60)[None, :]
        ok = (idx >= 0) & (idx < N)
        idc = np.clip(idx, 0, N - 1)
        fwd = np.where(ok, np.where(sd > 0, lh[idc], -ll[idc]), np.nan)
        hit = fwd >= sd * nr
        has = hit.any(1)
        tm = np.where(has, hit.argmax(1), -1)
        out["tmin"][sl] = tm
        start = m0 + np.maximum(tm, 0)
        idx = start[:, None] + np.arange(WX)[None, :]
        ok = (idx >= 0) & (idx < N)
        idc = np.clip(idx, 0, N - 1)
        hi_, lo_ = np.where(ok, lh[idc], np.nan), np.where(ok, ll[idc], np.nan)
        fwd = np.where(sd > 0, hi_, -lo_)
        back = np.where(sd > 0, lo_, -hi_)
        fw, bk = fwd[:, :W], back[:, :W]
        fg = _first(~np.isfinite(fw), W)
        fhs = {k: _first(bk <= sd * nr - k * ss, W) for k in KS}
        fbs = {m: _first(fw >= sd * fr + m * ss, W) for m in MS_}
        for k in KS:
            for m in MS_:
                fb, fh = fbs[m], fhs[k]
                first = np.minimum(fb, fh)
                c = np.full(len(m0), UNRES, np.int8)
                c[fb < fh] = BREAK
                c[fh < fb] = HOLD
                c[(fb == fh) & (fb < W)] = CENS_SAME
                c[fh == 0] = CENS_TOUCHMIN
                c[(fg <= first) & (fg < W)] = CENS_GAP
                c[~has] = CENS_NOTOUCH
                out[f"code_{k}_{m}"][sl] = c
                if k == 1.0 and m == 1.0:
                    out["tres"][sl] = np.where(first < W, first, -1)
        with np.errstate(all="ignore"):
            over = np.nanmax(np.where(np.arange(WX)[None, :] <= POST, fwd, -np.inf), axis=1) - sd[:, 0] * fr[:, 0]
            out["over4"][sl] = np.where(has, over / ss[:, 0], np.nan)
            fb1 = fbs[1.0]
            rel = np.arange(WX)[None, :] - fb1[:, None]
            c4 = np.nanmax(np.where((rel >= 0) & (rel <= POST), fwd, -np.inf), axis=1) - sd[:, 0] * fr[:, 0]
            out["c4"][sl] = np.where(has & (fb1 < W), c4 / ss[:, 0], np.nan)
            out["fill"][sl] = has & (fwd[:, 0] >= sd[:, 0] * nr[:, 0] + FILL_LOG)
            mid = 0.5 * (hi_[:, HORIZON] + lo_[:, HORIZON])
            out["mtm24"][sl] = np.where(has, sd[:, 0] * (mid - nr[:, 0]) / ss[:, 0], np.nan)   # sigma_1 units, + = break direction
    return out


def hourly_atr(t0: int, lh: np.ndarray, ll: np.ndarray, ts_us: np.ndarray) -> np.ndarray:
    """ATR(14) of 1h log ranges (max high - min low per clock hour; no gap term) ending before the origin hour."""
    off = (-(t0 // MIN_US)) % 60
    n_h = (len(lh) - off) // 60
    if n_h < 20:
        return np.full(len(ts_us), np.nan)
    H_ = lh[off:off + n_h * 60].reshape(n_h, 60)
    L_ = ll[off:off + n_h * 60].reshape(n_h, 60)
    with np.errstate(all="ignore"):
        rng = np.nanmax(H_, 1) - np.nanmin(L_, 1)
    cs = np.convolve(np.nan_to_num(rng), np.ones(14) / 14)[:n_h]
    h0 = (t0 + off * MIN_US)
    hi = (ts_us - h0) // (60 * MIN_US) - 1                   # last complete hour before the origin
    ok = (hi >= 14) & (hi < n_h)
    out = np.full(len(ts_us), np.nan)
    out[ok] = cs[hi[ok]]
    return out


# ====================================================================================================== context
def ewma_sigma(ret: np.ndarray, lam: float) -> np.ndarray:
    r = np.nan_to_num(ret)
    s2 = np.empty_like(r)
    v = np.nanvar(ret[:200]) if np.isfinite(ret[:200]).sum() > 10 else 1e-4
    for i in range(len(r)):
        v = lam * v + (1 - lam) * r[i] ** 2
        s2[i] = v
    return np.sqrt(s2)


def ctx_4h(sym: str, origin_ms: np.ndarray) -> dict[str, np.ndarray]:
    d = D.load(sym, "4h")
    cms = d["close_ms"].to_numpy()
    c = d["close"].to_numpy()
    ret = d["ret"].to_numpy()
    lc = np.log(c)
    ts30 = np.r_[np.full(180, np.nan), lc[180:] - lc[:-180]]
    vr = np.log(np.maximum(ewma_sigma(ret, 0.94), 1e-12) / np.maximum(ewma_sigma(ret, 0.99), 1e-12))
    i = np.searchsorted(cms, origin_ms, side="right") - 1
    ok = i >= 0
    ii = np.clip(i, 0, len(cms) - 1)
    pick = lambda a: np.where(ok, a[ii], np.nan)  # noqa: E731
    out = {"s_zoo": pick(d["s_zoo"].to_numpy()), "tsmom": pick(ts30), "volratio": pick(vr), "row4h": np.where(ok, ii, -1),
           "close4h_ms": np.where(ok, cms[ii], -1)}
    # stage-1 frozen-fold filtered outputs
    p = D.OUT / "stage1" / f"{sym}_4h.pkl"
    with open(p, "rb") as fh:
        r = pickle.load(fh)
    full = r["full"]
    fo = fold_of(np.where(ok, cms[ii], 0))
    for key, vid, field in (("kal_drift", "K-LL-z-mle", "drift"), ("msar_drift", "R-MSAR1-z", "drift"), ("volstate", "R-HMM-G2-r", "state")):
        v = np.full(len(origin_ms), np.nan)
        for fname in np.unique(fo):
            e = full.get((vid, fname))
            if e is None or e.get(field) is None:
                continue
            sel = (fo == fname) & ok
            arr = e[field].astype(float)
            if field == "state":
                arr = np.where(arr < 0, np.nan, arr)
            v[sel] = arr[ii[sel]]
        out[key] = v
    del r, full
    return out


def ctx_funding_oi(sym: str, origin_ms: np.ndarray) -> dict[str, np.ndarray]:
    out = {}
    f = pl.read_parquet(RELX / "binance_funding" / f"{sym}.parquet").sort("ts")
    ft = f["ts"].to_numpy()
    fr = f["rate"].to_numpy()
    s = pl.Series(fr)
    mu = s.rolling_mean(270, min_samples=60).to_numpy()
    sdv = s.rolling_std(270, min_samples=60).to_numpy()
    fz = (fr - mu) / np.where(sdv > 0, sdv, np.nan)
    i = np.searchsorted(ft, origin_ms, side="right") - 1
    out["fund_z"] = np.where(i >= 0, fz[np.clip(i, 0, len(fz) - 1)], np.nan)
    m = pl.read_parquet(RELX / "binance_metrics_5m" / f"{sym}.parquet", columns=["ts", "sum_open_interest_value"])
    m = m.filter((pl.col("ts") % 3_600_000) == 0).unique("ts").sort("ts")
    grid = pl.DataFrame({"ts": np.arange(int(m["ts"][0]), int(m["ts"][-1]) + 3_600_000, 3_600_000, dtype=np.int64)})
    m = grid.join(m, on="ts", how="left")
    oi = np.log(np.maximum(m["sum_open_interest_value"].cast(pl.Float64).to_numpy(), 1e-9))
    oi[~np.isfinite(m["sum_open_interest_value"].cast(pl.Float64).fill_null(np.nan).to_numpy())] = np.nan
    d24 = np.r_[np.full(24, np.nan), oi[24:] - oi[:-24]]
    d1 = np.r_[np.nan, oi[1:] - oi[:-1]]

    def rz(a):
        sa = pl.Series(a)
        mu_ = sa.rolling_mean(2160, min_samples=500).to_numpy()
        sd_ = sa.rolling_std(2160, min_samples=500).to_numpy()
        return (a - mu_) / np.where(sd_ > 0, sd_, np.nan)

    z24, z1 = rz(d24), rz(d1)
    mt = m["ts"].to_numpy() + 300_000                                   # known 5 min after the stamp
    j = np.searchsorted(mt, origin_ms, side="right") - 1
    okj = j >= 0
    jj = np.clip(j, 0, len(mt) - 1)
    out["oi24_z"] = np.where(okj, z24[jj], np.nan)
    out["oi1_z"] = np.where(okj, z1[jj], np.nan)
    return out


def ctx_flow(sym: str, origin_ms: np.ndarray, touch_ms: np.ndarray) -> dict[str, np.ndarray]:
    fl = pl.read_parquet(F.FITS / f"{sym}.parquet")
    raw = pl.read_parquet(F.FLOW / f"{sym}.parquet", columns=["bar_ms", "qv"])
    fo = fold_of(origin_ms)
    fbar = (touch_ms // F.BAR_MS) * F.BAR_MS - F.BAR_MS                  # last completed bar ending <= the touch minute
    out = {"xt": np.full(len(origin_ms), np.nan), "A1h": np.full(len(origin_ms), np.nan)}
    for v in FLOW_V:
        out[f"{v}_p"] = np.full(len(origin_ms), np.nan)
        out[f"{v}_pers"] = np.full(len(origin_ms), np.nan)
    for fname in np.unique(fo):
        sub = fl.filter(pl.col("fold") == fname)
        if fname != "wf0":
            sub = sub.filter(~pl.col("in_fit"))
        if not sub.height:
            continue
        b = sub["bar_ms"].to_numpy()
        sel = np.flatnonzero(fo == fname)
        j = np.searchsorted(b, fbar[sel])
        ok = (j < len(b)) & (b[np.clip(j, 0, len(b) - 1)] == fbar[sel]) & (j >= 3)
        jj = np.clip(j, 3, len(b) - 1)
        xt = sub["xt"].to_numpy().astype(float)
        a1 = np.mean(np.stack([xt[jj - q] for q in range(4)]), 0)
        out["xt"][sel] = np.where(ok, xt[jj], np.nan)
        out["A1h"][sel] = np.where(ok, a1, np.nan)                       # side applied by the caller
        for v in FLOW_V:
            if f"{v}_p" in sub.columns:
                out[f"{v}_p"][sel] = np.where(ok, sub[f"{v}_p"].to_numpy().astype(float)[jj], np.nan)
                out[f"{v}_pers"][sel] = np.where(ok, sub[f"{v}_pers"].cast(pl.Float64).to_numpy()[jj], np.nan)
    rb = raw["bar_ms"].to_numpy()
    q = raw["qv"].to_numpy()
    j = np.searchsorted(rb, fbar)
    okq = (j < len(rb))
    out["qv15"] = np.where(okq, q[np.clip(j, 0, len(rb) - 1)], np.nan)
    return out


# ====================================================================================================== build
def symbol_events(sym: str, seg: str) -> pl.DataFrame:
    ev = pl.read_parquet(SRZ / f"events_{seg}" / f"{sym}.parquet")
    ev = ev.with_columns(pl.col("groups").fill_null(0), pl.col("conf").fill_null(0), pl.col("width").fill_null(0.0))
    t0, lh, ll = load_1m(sym, seg)
    ts = ev["ts"].to_numpy()
    r = resolve_grid(t0, lh, ll, ts, ev["side"].to_numpy(), ev["near_log"].to_numpy(), ev["far_log"].to_numpy(), ev["s"].to_numpy())
    atr = hourly_atr(t0, lh, ll, ts)
    del lh, ll
    gc.collect()
    origin_ms = ts // 1000
    touch_ms = origin_ms + np.maximum(r["tmin"], 0).astype(np.int64) * 60_000
    c4h = ctx_4h(sym, origin_ms)
    cfo = ctx_funding_oi(sym, origin_ms)
    cfl = ctx_flow(sym, origin_ms, touch_ms)
    side = ev["side"].to_numpy().astype(float)
    s = ev["s"].to_numpy().astype(float)
    w = (ev["far_log"].to_numpy() - ev["near_log"].to_numpy()) * side
    g = ev["groups"].to_numpy().astype(np.int64)
    cols = {"sym": ev["sym"], "ts": ts, "origin_ms": origin_ms, "touch_ms": touch_ms, "kind": ev["kind"], "q": ev["q"], "side": ev["side"],
            "s": ev["s"], "w_sig": (w / s).astype(np.float32), "conf": ev["conf"], "ptests": ev["ptests"], "mv4": ev["mv4"],
            "srz_code": ev["code"], "srz_tmin": ev["tmin"], "atr_ratio": (atr / s).astype(np.float32)}
    for i, gname in enumerate(GROUPS):
        cols[f"g_{gname}"] = ((g >> i) & 1).astype(np.int8)
    cols.update({k: v for k, v in r.items()})
    cols.update({k: np.asarray(v, dtype=np.float64) for k, v in c4h.items()})
    cols.update(cfo)
    cfl["A1h"] = cfl["A1h"] * side
    cols.update(cfl)
    return pl.DataFrame(cols)


def build(seg: str, symbols: list[str] | None = None) -> None:
    from ai_trader.research.fpt import common as C

    out = OUT / seg
    out.mkdir(parents=True, exist_ok=True)
    if seg == "ho":
        C.log_holdout_access("MODX stage 4: IX 1m bars 2026-07-01..HO_END re-resolved for SRZ zone / placebo events (k, m grid) of the "
                             "8 MODX crypto + context / flow join; H-MODX-41..56")
    for sym in symbols or D.CRYPTO:
        p = out / f"{sym}.parquet"
        if p.exists():
            continue
        t1 = time.time()
        df = symbol_events(sym, seg)
        df.write_parquet(p, compression="zstd")
        chk = df.filter(pl.col("kind") == "zone")
        agree = float((chk["code_1.0_1.0"] == chk["srz_code"]).mean())
        print(seg, sym, df.height, f"{time.time() - t1:.0f}s", f"agree_with_SRZ(1,1) {agree:.4f}", flush=True)
        del df
        gc.collect()


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[:1] == ["build"]:
        build(a[1], a[2].split(",") if len(a) > 2 else None)
    else:
        print(__doc__)
