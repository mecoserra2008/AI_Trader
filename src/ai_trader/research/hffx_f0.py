"""HFFX F0: microstructure diagnostics (H-HFFX-0) and the minimum usable bar per instrument.

    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.hffx_f0 ticks      -> data/research/hffx/f0/ticks.json
    ... minbar                                                                    -> data/research/hffx/f0/minbar.json

Ticks: BlackBull cache t1 (bid / ask only; a 0 side = unchanged, forward-filled within the session as dcxt_cache), every
symbol with >= 20 tick days, <= 30 days per symbol evenly spaced over its tick days (registered). Per day, on the tick
clock: VR(2) and DFA-1 H of tick log returns of the BID and of the MID; signature plot RV(delta) for tick, 1 s, 5 s, 15 s,
1 m, 5 m (previous-tick sampling); TSRV; pre-averaged RV; noise-to-signal eta = (RV_tick / 2n) / TSRV.
H-HFFX-0: per symbol, shrink_X = 1 - mean_d dev_mid / mean_d dev_bid for dev = |VR(2) - 1| and dev = 0.5 - H; the symbol
meets the 80 % rule iff both shrinks >= 0.8 (a bid series without anti-persistence, 0.5 - H <= 0, cannot meet it);
day-bootstrap CIs; binomial share with a Clopper-Pearson bound.
Minimum bar: from each instrument's finest bars over llm_in_sample days, the smallest of {1m, 5m, 15m, 1h} with
|RV(bar) / plateau - 1| <= 0.10, plateau = mean of RV(15m, 30m, 1h) (1h if none qualifies).
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import polars as pl
import pyarrow.parquet as pq

from ai_trader.research import hffx_data as HD
from ai_trader.research import hffx_eval as E

F0 = HD.OUT / "f0"
TICK_SYMS = ("EURUSD", "XAUUSD", "SPX500", "NAS100", "EURJPY", "AUDUSD", "EURCHF", "GBPCHF", "GBPJPY", "GBPUSD", "NZDUSD", "USDJPY")
MAX_DAYS = 30
DELTAS_MS = {"1s": 1_000, "5s": 5_000, "15s": 15_000, "1m": 60_000, "5m": 300_000}


# ------------------------------------------------------------------ estimators (numpy twins of at-hffx::ind)


def dfa_scales(w: int) -> list[int]:
    lo, hi = 4.0, float(max(w // 4, 5))
    v = [round(lo * (hi / lo) ** (k / 7)) for k in range(8)]
    out = []
    for x in v:
        if not out or out[-1] != x:
            out.append(x)
    return out


def dfa_h(r: np.ndarray) -> float:
    """DFA-1 Hurst of a return window; boxes aligned to the window end (same as at_hffx::ind::dfa_h)."""
    r = np.asarray(r, float)
    w = len(r)
    if w < 20:
        return float("nan")
    y = np.cumsum(r)
    lx, ly = [], []
    for n in dfa_scales(w):
        m = w // n
        if m == 0:
            continue
        b = y[w - m * n:].reshape(m, n)
        x = np.arange(n) - (n - 1) / 2
        yc = b - b.mean(1, keepdims=True)
        sxx = (x * x).sum()
        sxy = yc @ x
        sse = np.maximum((yc * yc).sum(1) - sxy ** 2 / sxx, 0.0)
        f2 = sse.sum() / (m * n)
        if f2 <= 0:
            return float("nan")
        lx.append(np.log(n))
        ly.append(0.5 * np.log(f2))
    if len(lx) < 3:
        return float("nan")
    return float(np.polyfit(lx, ly, 1)[0])


def vr(r: np.ndarray, q: int) -> float:
    r = np.asarray(r, float)
    n = len(r)
    if n < q + 2:
        return float("nan")
    e = r - r.mean()
    v1 = (e @ e) / n
    if v1 <= 0:
        return float("nan")
    c = np.r_[0.0, np.cumsum(e)]
    s = c[q:] - c[:-q]
    return float((s @ s) / len(s) / (q * v1))


def tsrv(x: np.ndarray) -> float:
    """Two-scale RV (Zhang, Mykland, Ait-Sahalia 2005) of a log-price path; K = n^(2/3)."""
    r = np.diff(x)
    n = len(r)
    if n < 50:
        return float("nan")
    K = max(2, round(n ** (2 / 3)))
    rv_all = float(r @ r)
    sub = np.mean([float(np.sum(np.diff(x[k::K]) ** 2)) for k in range(K)])
    nbar = (n - K + 1) / K
    return sub - nbar / n * rv_all


def preavg_rv(x: np.ndarray, theta: float = 0.5) -> float:
    """Pre-averaged RV (Jacod, Li, Mykland, Podolskij, Vetter 2009), g(u) = min(u, 1 - u)."""
    r = np.diff(x)
    n = len(r)
    if n < 100:
        return float("nan")
    kn = max(2, int(np.ceil(theta * np.sqrt(n))))
    j = np.arange(1, kn)
    g = np.minimum(j / kn, 1 - j / kn)
    psi2 = float(np.sum(g ** 2) / kn)
    dg = np.diff(np.r_[0.0, g, 0.0])
    psi1 = float(kn * np.sum(dg ** 2))
    rb = np.convolve(r, g[::-1], mode="valid")
    rv = float(r @ r)
    return float(n / (n - kn + 2) / (kn * psi2) * (rb @ rb) - psi1 / (theta ** 2 * psi2) * rv / (2 * n))


def sample_prev_tick(t: np.ndarray, x: np.ndarray, step: int) -> np.ndarray:
    grid = np.arange(t[0] // step * step + step, t[-1] + 1, step)
    k = np.searchsorted(t, grid, side="right") - 1
    return x[k[k >= 0]]


# ------------------------------------------------------------------ ticks


def day_ticks(f: pq.ParquetFile, rg: int) -> pl.DataFrame | None:
    from ai_trader.research import dcxt_cache as C
    d = pl.from_arrow(f.read_row_group(rg))
    d = d.with_columns(pl.col("time_utc").dt.epoch("ms").alias("t")).select("t", "bid", "ask").drop_nulls().sort("t", maintain_order=True)
    d = d.unique(maintain_order=True)
    d, _ = C.fill_one_sided(d, None)
    d = d.drop_nulls().filter((pl.col("bid") > 0) & (pl.col("ask") >= pl.col("bid")))
    return d if d.height >= 1000 else None


def day_stats(d: pl.DataFrame) -> dict:
    t = d["t"].to_numpy()
    xb = np.log(d["bid"].to_numpy())
    xm = np.log(0.5 * (d["bid"].to_numpy() + d["ask"].to_numpy()))
    out = {"n": len(t)}
    for name, x in (("bid", xb), ("mid", xm)):
        r = np.diff(x)
        out[f"vr2_{name}"] = vr(r, 2)
        out[f"h_{name}"] = dfa_h(r)
        out[f"rho1_{name}"] = float(np.corrcoef(r[1:], r[:-1])[0, 1]) if r.std() > 0 else float("nan")
        sig = {"tick": float(r @ r)}
        for k, step in DELTAS_MS.items():
            xs = sample_prev_tick(t, x, step)
            sig[k] = float(np.sum(np.diff(xs) ** 2))
        out[f"rv_{name}"] = sig
        out[f"tsrv_{name}"] = tsrv(x)
        out[f"pav_{name}"] = preavg_rv(x)
        tv = out[f"tsrv_{name}"]
        out[f"eta_{name}"] = (sig["tick"] / (2 * len(r))) / tv if tv and tv > 0 else float("nan")
    return out


def _shrink(rows: list[dict]) -> dict:
    vb = np.array([abs(r["vr2_bid"] - 1) for r in rows])
    vm = np.array([abs(r["vr2_mid"] - 1) for r in rows])
    hb = np.array([0.5 - r["h_bid"] for r in rows])
    hm = np.array([0.5 - r["h_mid"] for r in rows])

    def s(b, m):
        mb = np.nanmean(b)
        return float(1 - np.nanmean(m) / mb) if mb > 0 else float("nan")
    out = {"shrink_vr": s(vb, vm), "shrink_h": s(hb, hm), "dev_vr_bid": float(np.nanmean(vb)), "dev_vr_mid": float(np.nanmean(vm)),
           "dev_h_bid": float(np.nanmean(hb)), "dev_h_mid": float(np.nanmean(hm))}
    rng = np.random.default_rng(5)
    bs = {"vr": [], "h": []}
    n = len(rows)
    for _ in range(1000):
        ix = rng.integers(0, n, n)
        bs["vr"].append(s(vb[ix], vm[ix]))
        bs["h"].append(s(hb[ix], hm[ix]))
    for k, v in bs.items():
        v = np.array(v, float)
        v = v[np.isfinite(v)]
        out[f"ci_{k}"] = [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] if len(v) else [float("nan")] * 2
    out["meets"] = bool(np.isfinite(out["shrink_vr"]) and np.isfinite(out["shrink_h"]) and out["shrink_vr"] >= 0.8 and out["shrink_h"] >= 0.8
                        and out["dev_h_bid"] > 0)
    return out


def ticks() -> dict:
    res = {}
    for s in TICK_SYMS:
        f = pq.ParquetFile(HD.CACHE / s / "t1.parquet")
        nrg = f.metadata.num_row_groups
        if nrg < 20:
            continue
        pick = np.unique(np.linspace(0, nrg - 1, min(MAX_DAYS, nrg)).round().astype(int))
        rows = []
        for rg in pick:
            d = day_ticks(f, int(rg))
            if d is None:
                continue
            st = day_stats(d)
            st["day_ms"] = int(d["t"][0] // E.DAY * E.DAY)
            rows.append(st)
        if len(rows) < 5:
            continue
        sh = _shrink(rows)
        agg = {k: float(np.nanmedian([r[k] for r in rows])) for k in ("vr2_bid", "vr2_mid", "h_bid", "h_mid", "rho1_bid", "rho1_mid", "eta_bid", "eta_mid", "n")}
        sig = {nm: {k: float(np.nanmedian([r[f"rv_{nm}"][k] for r in rows])) for k in ["tick", *DELTAS_MS]} for nm in ("bid", "mid")}
        tv = {nm: float(np.nanmedian([r[f"tsrv_{nm}"] for r in rows])) for nm in ("bid", "mid")}
        pav = {nm: float(np.nanmedian([r[f"pav_{nm}"] for r in rows])) for nm in ("bid", "mid")}
        res[s] = {"days": len(rows), "tick_days_total": nrg, **sh, "median": agg, "signature": sig, "tsrv": tv, "preavg": pav,
                  "holdout_days": int(sum(r["day_ms"] >= HD.CUTOFF_MS for r in rows))}
        print(s, len(rows), json.dumps({k: round(v, 3) if isinstance(v, float) else v for k, v in sh.items() if not k.startswith("ci")}), flush=True)
    k = sum(v["meets"] for v in res.values())
    n = len(res)
    lo, hi = E.clopper_pearson(k, n)
    share = k / n if n else float("nan")
    verdict = "supports" if (share >= 0.8 and lo > 0.5) else "contradicts" if share < 0.2 else "inconclusive"
    out = {"symbols": res, "k": k, "n": n, "share": share, "cp95": [lo, hi], "verdict": verdict}
    F0.mkdir(parents=True, exist_ok=True)
    (F0 / "ticks.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"H-HFFX-0: {k}/{n} meet, share {share:.2f}, CP95 [{lo:.2f}, {hi:.2f}] -> {verdict}")
    return out


# ------------------------------------------------------------------ minimum bar


def _closes(inst: dict, tf: str) -> pl.DataFrame | None:
    legs = inst["legs"]
    ds = []
    for lg in legs:
        p = HD.bar_path(lg, tf)
        if not p.exists():
            return None
        ds.append(pl.read_parquet(p, columns=["ts", "close"]).rename({"close": lg}))
    d = ds[0] if len(ds) == 1 else ds[0].join(ds[1], on="ts", how="inner")
    x = np.log(d[legs[0]].to_numpy()) - (np.log(d[legs[1]].to_numpy()) if len(legs) == 2 else 0.0)
    return pl.DataFrame({"ts": d["ts"], "x": x}).sort("ts")


def minbar_one(inst: dict) -> dict:
    fin = inst["tfs"][0]
    d = _closes(inst, fin)
    if d is None:
        return {"min_bar": None}
    d = d.filter((pl.col("ts") >= inst["start_ms"]) & (pl.col("ts") < HD.CUTOFF_MS))
    if d.height < 1000:
        d = _closes(inst, fin).filter(pl.col("ts") >= inst["start_ms"])        # in-sample too short: whole series (flagged)
        flag = "full_sample"
    else:
        flag = "llm_in_sample"
    rv = {}
    for k, ms in (("1m", 60_000), ("5m", 300_000), ("15m", 900_000), ("30m", 1_800_000), ("1h", 3_600_000)):
        if ms < HD.TF_MS[fin]:
            continue
        g = d.with_columns((pl.col("ts") // ms).alias("b")).group_by("b", maintain_order=True).agg(pl.col("x").last(), pl.col("ts").first())
        g = g.with_columns(pl.col("x").diff().alias("r"), (pl.col("ts") // E.DAY).alias("day")).drop_nulls()
        rv[k] = float(g.group_by("day").agg((pl.col("r") ** 2).sum())["r"].mean())
    plateau = float(np.mean([rv["15m"], rv["30m"], rv["1h"]]))
    ratios = {k: v / plateau for k, v in rv.items()}
    mb = next((k for k in ("1m", "5m", "15m", "1h") if k in ratios and abs(ratios[k] - 1) <= 0.10), "1h")
    return {"min_bar": mb, "ratios": ratios, "basis": flag, "finest": fin}


def minbar() -> dict:
    out = {}
    for name, inst in HD.instruments().items():
        out[name] = {"cls": inst["cls"], **minbar_one(inst)}
    F0.mkdir(parents=True, exist_ok=True)
    (F0 / "minbar.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    cnt = {}
    for v in out.values():
        cnt.setdefault(v["cls"], {}).setdefault(v["min_bar"], 0)
        cnt[v["cls"]][v["min_bar"]] += 1
    print(json.dumps(cnt))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["ticks", "minbar"])
    a = ap.parse_args()
    ticks() if a.cmd == "ticks" else minbar()


if __name__ == "__main__":
    main()
