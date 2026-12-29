"""Registered ids folded into LIQPIT, as operationalised in block LIQPIT (b7f37f4) on the minute cache:
H-AS2 (liquidity withdrawal precedes moves) and H-F2 (banded OBI adds to L1 + OFI).

    .venv/Scripts/python.exe -W ignore -m ai_trader.research.liqpit.micro
"""

from __future__ import annotations

import math

import numpy as np
import polars as pl

from ai_trader.research.liqpit import build as B
from ai_trader.research.liqpit import common as C

BATCH = 24
AS2_COLS = ["mid", "sp_w", "sp_c", "d25_w", "d25_c"]
F2_COLS = ["mid", "l1_w", "l1_c", "o10_w", "o10_c", "o25_w", "o25_c", "ofi", "bv", "sv"]


def grid(g: pl.DataFrame, cols: list[str]) -> tuple[np.ndarray, dict[str, np.ndarray], np.ndarray]:
    """Full 1-minute grid of one symbol: ms times, column arrays (NaN where the minute is absent), present mask."""
    t = np.array(g["ts"].dt.epoch("ms").to_list(), np.int64)
    t0, t1 = t.min(), t.max()
    n = int((t1 - t0) // C.MS_M) + 1
    idx = ((t - t0) // C.MS_M).astype(np.int64)
    out = {}
    for c in cols:
        a = np.full(n, np.nan)
        v = g[c].cast(pl.Float64).to_numpy()
        a[idx] = np.where(np.isfinite(v), v, np.nan)
        out[c] = a
    pres = np.zeros(n, bool)
    pres[idx] = True
    return t0 + np.arange(n, dtype=np.int64) * C.MS_M, out, pres


def trailing(x: np.ndarray, w: int, mn: int, include_current: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Mean and sd of finite x over the w minutes before m (m-w .. m-1), or m-w+1 .. m with include_current; NaN if < mn."""
    ok = np.isfinite(x)
    xs = np.where(ok, x, 0.0)
    c1, c2, cn = np.r_[0.0, np.cumsum(xs)], np.r_[0.0, np.cumsum(xs * xs)], np.r_[0, np.cumsum(ok)]
    n = len(x)
    hi = np.arange(n) + (1 if include_current else 0)
    lo = np.maximum(hi - w, 0)
    k = cn[hi] - cn[lo]
    mu = (c1[hi] - c1[lo]) / np.maximum(k, 1)
    var = ((c2[hi] - c2[lo]) - k * mu * mu) / np.maximum(k - 1, 1)
    bad = k < mn
    mu[bad] = np.nan
    sd = np.sqrt(np.maximum(var, 0))
    sd[bad] = np.nan
    return mu, sd


def fwd(x: np.ndarray, h: int) -> np.ndarray:
    o = np.full_like(x, np.nan)
    o[:-h] = x[h:]
    return o


# ====================================================================== H-AS2
def as2_symbol(sym: str, g: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    t, a, _pres = grid(g, AS2_COLS)
    D = np.where(a["d25_c"] >= 10, np.log(np.where(a["d25_w"] > 0, a["d25_w"] / np.maximum(a["d25_c"], 1e-12), np.nan)), np.nan)
    sp = np.where(a["sp_c"] > 0, a["sp_w"] / np.maximum(a["sp_c"], 1e-12), np.nan)
    Sp = np.log(np.where(sp > 0, sp, np.nan))
    muD, sdD = trailing(D, 60, 45)
    muS, _ = trailing(Sp, 60, 45)
    lm = np.log(a["mid"])
    r = np.r_[np.nan, lm[1:] - lm[:-1]]
    ms2, _ = trailing(r * r, 60, 45, include_current=True)
    sig = np.sqrt(ms2)
    with np.errstate(invalid="ignore", divide="ignore"):
        z = (D - muD) / sdD
    valid = np.isfinite(z) & np.isfinite(muS) & np.isfinite(Sp) & np.isfinite(sig) & (sig > 0) & np.isfinite(lm)
    cand = valid & (z <= -2) & (Sp > muS)
    ev = []
    last = -10 ** 9
    for i in np.nonzero(cand)[0]:
        if i - last <= 5:
            continue
        ev.append(i)
        last = i
    ev = np.array(ev, np.int64)
    R = {}
    for h in (1, 5):
        R[h] = np.abs(fwd(lm, h) - lm) / (sig * math.sqrt(h) * math.sqrt(2 / math.pi))
    is_ev = np.zeros(len(t), bool)
    is_ev[ev] = True
    ctrl = valid & ~is_ev & (np.arange(len(t)) % 10 == 0)
    E = pl.DataFrame({"symbol": [sym] * len(ev), "t": t[ev], "R1": R[1][ev], "R5": R[5][ev], "z": z[ev]})
    K = pl.DataFrame({"t": t[ctrl], "R1": R[1][ctrl], "R5": R[5][ctrl]})
    return E, K


def wmedian_boot(x: np.ndarray, cl: np.ndarray, B_: int = 2000, seed: int = C.SEED) -> tuple[float, float, float]:
    """Median of x and a 95 % CI from a bootstrap over clusters (weighted median with multinomial cluster counts)."""
    x = np.asarray(x, float)
    ok = np.isfinite(x)
    x, cl = x[ok], cl[ok]
    if len(x) < 10:
        return float("nan"), float("nan"), float("nan")
    o = np.argsort(x)
    xs = x[o]
    u, inv = np.unique(cl[o], return_inverse=True)
    rng = np.random.default_rng(seed)
    meds = np.empty(B_)
    for b in range(B_):
        cnt = np.bincount(rng.integers(0, len(u), len(u)), minlength=len(u)).astype(float)
        w = cnt[inv]
        cw = np.cumsum(w)
        meds[b] = xs[np.searchsorted(cw, cw[-1] / 2.0)]
    return float(np.median(x)), float(np.quantile(meds, 0.025)), float(np.quantile(meds, 0.975))


def as2_stats(E: pl.DataFrame, K: pl.DataFrame) -> dict:
    res = {}
    for name, sel in (("full", None), ("A", "A"), ("B", "B")):
        e = E if sel is None else E.filter(pl.col("part") == sel)
        k = K if sel is None else K.filter(pl.col("part") == sel)
        cl = (e["t"].to_numpy() // C.MS_H)
        r = {"n_events": e.height, "n_event_hours": len(np.unique(cl)), "n_control": k.height, "n_symbols": e["symbol"].n_unique()}
        for h in (1, 5):
            med, lo, hi = wmedian_boot(e[f"R{h}"].to_numpy(), cl)
            kc = k[f"R{h}"].drop_nulls().drop_nans().to_numpy()
            r[f"h{h}"] = {"median": med, "ci": [lo, hi], "control_median": float(np.median(kc)) if len(kc) else None,
                          "mean": float(np.nanmean(e[f"R{h}"].to_numpy())) if e.height else None,
                          "control_mean": float(np.mean(kc)) if len(kc) else None}
        res[name] = r
    f = res["full"]
    sup = all(f[f"h{h}"]["median"] > 1.2 and f[f"h{h}"]["ci"][0] > 1 for h in (1, 5))
    con = all(f[f"h{h}"]["ci"][1] < f[f"h{h}"]["control_median"] for h in (1, 5))
    res["verdict"] = "supports" if sup else ("contradicts" if con else "inconclusive")
    return res


# ====================================================================== H-F2
def f2_symbol(sym: str, g: pl.DataFrame) -> list[dict]:
    t, a, _pres = grid(g, F2_COLS)
    l1 = np.where(a["l1_c"] > 0, a["l1_w"] / np.maximum(a["l1_c"], 1e-12), np.nan)
    o10 = np.where(a["o10_c"] > 0, a["o10_w"] / np.maximum(a["o10_c"], 1e-12), np.nan)
    o25 = np.where(a["o25_c"] > 0, a["o25_w"] / np.maximum(a["o25_c"], 1e-12), np.nan)
    vol = a["bv"] + a["sv"]
    mv, _ = trailing(vol, 60, 45)
    ofin = np.where(np.isfinite(mv) & (mv > 0), a["ofi"] / np.where(mv > 0, mv, 1.0), np.nan)
    lm = np.log(a["mid"])
    day = t // 86_400_000
    out = []
    for h in (1, 5):
        y = 1e4 * (fwd(lm, h) - lm)
        ok = np.isfinite(y) & np.isfinite(l1) & np.isfinite(o10) & np.isfinite(o25) & np.isfinite(ofin)
        Xl = np.column_stack([np.ones(len(t)), l1, ofin])
        Xb = np.column_stack([Xl, o10, o25])
        tend = t + (h + 1) * C.MS_M                      # target known at the end of minute m + h
        for d in np.unique(day[ok]):
            D0 = d * 86_400_000
            te = ok & (day == d)
            tr = ok & (tend <= D0)
            if te.sum() < 360 or tr.sum() < 720:
                continue
            bl, bb = C.ols(Xl[tr], y[tr]), C.ols(Xb[tr], y[tr])
            sse_l = float(np.sum((y[te] - Xl[te] @ bl) ** 2))
            sse_b = float(np.sum((y[te] - Xb[te] @ bb) ** 2))
            sst = float(np.sum((y[te] - y[tr].mean()) ** 2))
            out.append({"symbol": sym, "day": int(d), "h": h, "n_test": int(te.sum()), "n_train": int(tr.sum()),
                        "gain": (sse_l - sse_b) / sst if sst > 0 else float("nan"), "r2_l1": 1 - sse_l / sst if sst > 0 else float("nan")})
    return out


def f2_stats(G: pl.DataFrame) -> dict:
    res = {}
    split_day = C.ms(C.SPLIT) // 86_400_000
    for name, sel in (("full", None), ("A", "A"), ("B", "B")):
        g = G if sel is None else G.filter((pl.col("day") < split_day) if sel == "A" else (pl.col("day") >= split_day))
        r = {}
        for h in (1, 5):
            q = g.filter((pl.col("h") == h) & pl.col("gain").is_not_nan())
            if q.height == 0:
                r[f"h{h}"] = {"n_symbol_days": 0}
                continue
            pos = (q["gain"] > 0).cast(pl.Float64)
            dd = q.with_columns(pos.alias("pos")).group_by("day").agg(pl.col("pos").mean()).sort("day")
            t = C.dm(dd["pos"].to_numpy() - 0.5, 1)
            ps = q.with_columns(pos.alias("pos")).group_by("symbol").agg(pl.col("pos").mean())
            r[f"h{h}"] = {"n_symbol_days": q.height, "n_days": dd.height, "n_symbols": q["symbol"].n_unique(),
                          "share_pos": float(pos.mean()), "median_gain": float(q["gain"].median()),
                          "mean_r2_l1": float(q["r2_l1"].mean()), "day_test": t,
                          "symbols_share_gt_0.6": int((ps["pos"] > 0.6).sum())}
        res[name] = r
    f = res["full"]
    sup = all(f[f"h{h}"].get("share_pos", 0) > 0.60 and (f[f"h{h}"]["day_test"].get("p_one") or 1) < 0.05 for h in (1, 5))
    con = all(f[f"h{h}"].get("share_pos", 1) < 0.50 and (f[f"h{h}"]["day_test"].get("p_neg") or 1) < 0.05 for h in (1, 5))
    res["verdict"] = "supports" if sup else ("contradicts" if con else "inconclusive")
    return res


def run() -> dict:
    syms = sorted(pl.scan_parquet(str(C.MIN_DIR / "*.parquet")).select("symbol").unique().collect()["symbol"].to_list())
    Es, Ks, F = [], [], []
    for i in range(0, len(syms), BATCH):
        bs = syms[i:i + BATCH]
        need = sorted(set(AS2_COLS) | (set(F2_COLS) if any(s in C.TIER_A for s in bs) else set()))
        m = B.minutes(bs, need)
        for (s,), g in m.group_by("symbol", maintain_order=True):
            E, K = as2_symbol(s, g.select("ts", *AS2_COLS))
            Es.append(E)
            Ks.append(K)
            if s in C.TIER_A:
                F.extend(f2_symbol(s, g.select("ts", *F2_COLS)))
        del m
    split = C.ms(C.SPLIT)
    E = pl.concat(Es).with_columns(pl.when(pl.col("t") < split).then(pl.lit("A")).otherwise(pl.lit("B")).alias("part"))
    K = pl.concat(Ks).with_columns(pl.when(pl.col("t") < split).then(pl.lit("A")).otherwise(pl.lit("B")).alias("part"))
    G = pl.DataFrame(F)
    E.write_parquet(C.out("as2_events.parquet"))
    G.write_parquet(C.out("f2_gains.parquet"))
    res = {"H-AS2": as2_stats(E, K), "H-F2": f2_stats(G)}
    C.save("micro.json", res)
    return res


if __name__ == "__main__":
    import json

    print(json.dumps(C.jsonable(run()), indent=1)[:6000])
