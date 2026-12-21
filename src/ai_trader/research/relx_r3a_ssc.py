"""RELX-R3a-4: market-neutral Avellaneda-Lee PCA-residual s-score book on universe C at 1h, maker entries at the touch with
trade-through fills, taker exits, min-norm dollar- and PC-beta-neutral hedge; baseline = the same machine on mom24
(registered 3942952; the s-score is the corrected RELX-R2a H-RELX-7 code evaluated at every 1h close).

    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.relx_r3a_ssc scores     -> data/research/relx_r3a/ssc_scores.npz
    ... r4                                                                              -> data/research/relx_r3a/res/H-RELX-R3a-4.json

Index convention: bar k opens at T0 + k h. r[k] = ln C_k / C_k-1. Scores stored at index t use data through bar t-1 (known
at the close of bar t-1 = decision t). A maker order placed at decision t rests during bar t.
"""

from __future__ import annotations

import argparse
import json
import math

import numpy as np

from ai_trader.research import relx_r2a_data as R
from ai_trader.research import relx_r3a_core as C
from ai_trader.research import trb_data as TD
from ai_trader.research.trb_run import _f

T0 = R.START_MS
HOUR = R.HOUR
WIN = 60 * 24
RES = C.OUT / "res"
BANDS = [(1.25, 0.5), (1.25, 0.75), (1.5, 0.5), (1.5, 0.75)]
MAX_HOLD = 24
UNIT = 1e-3                     # leg notional = side x UNIT / sigma_hat (1h)
HS_FALLBACK = 2e-4


# ------------------------------------------------------------------ data


def wide_1h(keys: tuple[str, ...] = ("r", "sig", "mem", "close", "high", "low"), price_dtype=np.float64) -> dict:
    """T x N matrices on the 1h grid from 2021-01-01 (preallocated; names in R2a bar order, >= 100 bars)."""
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    step = HOUR
    T = int((R.AS_OF_MS - T0) // step)
    nmax = len(pc.unique(pq.read_table(R.OUT / "bars_1h.parquet", columns=["sym"])["sym"]))
    dt = {"r": np.float32, "sig": np.float32, "mem": bool, "close": price_dtype, "high": price_dtype, "low": price_dtype}
    out = {k: (np.zeros((T, nmax), bool) if k == "mem" else np.full((T, nmax), np.nan, dt[k])) for k in keys}
    names = []
    for s, g in R.iter_syms("1h", ["sym", "ts", "high", "low", "close", "r", "sig", "member"]):
        R.refuse_spy([s])
        ts = g["ts"].to_numpy().astype(np.int64)
        keep = (ts >= T0) & (ts < T0 + T * step)
        if keep.sum() < 100:
            continue
        i = (ts[keep] - T0) // step
        j = len(names)
        for k in keys:
            out[k][i, j] = g["member" if k == "mem" else k].to_numpy()[keep]
        names.append(s)
    n = len(names)
    out = {k: (v[:, :n] if n < nmax else v) for k, v in out.items()}
    out["names"] = np.array(names)
    out["T"] = T
    return out


def half_spreads(names: np.ndarray, T: int) -> np.ndarray:
    """Hourly half-spread per name = TRB 4h panel cost - taker of the 4h bar containing the hour (forward-filled where the
    4h cost is missing; fallback 2 bp)."""
    p = TD.load_panel("4h")
    pn = list(p["syms"])
    k4 = np.minimum((np.arange(T) * HOUR) // (4 * HOUR), len(p["ts"]) - 1)
    assert p["ts"][0] == T0
    H = np.full((T, len(names)), np.nan, np.float32)
    for j, s in enumerate(names):
        if s not in pn:
            continue
        c = p["cost"][:, pn.index(s)]
        hs = np.where(c > 0, c - C.TAKER, np.nan)
        idx = np.where(np.isfinite(hs), np.arange(len(hs)), 0)
        np.maximum.accumulate(idx, out=idx)
        hs = np.where(np.isfinite(hs[idx]), hs[idx], np.nan)
        H[:, j] = hs[k4]
    return np.where(np.isfinite(H), H, HS_FALLBACK).astype(np.float32)


def funding_hourly(names: np.ndarray, T: int) -> np.ndarray:
    F = np.zeros((T, len(names)), np.float32)
    for j, s in enumerate(names):
        kn, v = R.funding_series(s)
        k = (kn - T0) // HOUR
        ok = (k >= 0) & (k < T) & np.isfinite(v)
        np.add.at(F[:, j], k[ok], v[ok])
    return F


# ------------------------------------------------------------------ s-scores (corrected H-RELX-7 at every hour)


def sscore_at(z: np.ndarray, r: np.ndarray, mem: np.ndarray, t: int, win: int = WIN, k: int = 3):
    """(idx, s, B) for decision t: PCA of z over the win bars before t on members with >= 90 % coverage, k eigenportfolios,
    residual OLS with intercept over the last 60 bars, AR(1) on the cumulated residual, s = -m / sigma_eq (b in (0, 1)).
    B are the factor betas (no intercept) of each name. None with fewer than 10 names."""
    Zw = z[t - win:t]
    Mw = mem[t - win:t]
    ok = ((Mw & np.isfinite(Zw)).mean(0) >= 0.9) & mem[t - 1] & np.isfinite(r[t - 60:t]).all(0)
    if ok.sum() < 10:
        return None
    idx = np.flatnonzero(ok)
    X = np.where(np.isfinite(Zw[:, idx]), Zw[:, idx], 0.0).astype(float)
    mu, sd = X.mean(0), X.std(0)
    sd = np.where(sd > 0, sd, 1)
    Cm = np.cov(((X - mu) / sd).T)
    _, vec = np.linalg.eigh(Cm)
    V = vec[:, ::-1][:, :k]
    Zr = z[t - 60:t][:, idx]
    F60 = ((np.where(np.isfinite(Zr), Zr, 0.0) - mu) / sd) @ V
    Y = r[t - 60:t][:, idx].astype(float)
    Xf = np.column_stack([np.ones(60), F60])
    Bf = np.linalg.lstsq(Xf, Y, rcond=None)[0]
    E = Y - Xf @ Bf
    Xc = np.cumsum(E, 0)
    x0, x1 = Xc[:-1], Xc[1:]
    xm, ym = x0.mean(0), x1.mean(0)
    den = ((x0 - xm) ** 2).sum(0)
    bb = ((x0 - xm) * (x1 - ym)).sum(0) / np.where(den > 0, den, np.nan)
    aa = ym - bb * xm
    zeta = x1 - (aa + bb * x0)
    valid = (bb > 0) & (bb < 1)
    m_ = aa / np.where(valid, 1 - bb, 1)
    seq = np.sqrt(zeta.var(0) / np.where(valid, 1 - bb ** 2, 1))
    s = np.where(valid & (seq > 0), -m_ / np.where(seq > 0, seq, 1), np.nan)
    return idx, s, Bf[1:].T


def scores() -> dict:
    ck = C.OUT / "ssc_sb_checkpoint.npz"
    W = wide_1h()
    r, sig, mem = W["r"], W["sig"], W["mem"]
    T, N = r.shape
    if ck.exists():
        z0 = np.load(ck)
        S, B = z0["S"], z0["B"]
    else:
        z = (r / np.vstack([np.full((1, N), np.nan, np.float32), sig[:-1]])).astype(np.float32)
        S = np.full((T, N), np.nan, np.float32)
        B = np.zeros((T, N, 3), np.float32)
        for t in range(WIN, T):
            o = sscore_at(z, r, mem, t)
            if o is None:
                continue
            idx, s, Bt = o
            S[t, idx] = s
            B[t, idx] = Bt
        del z
        C.OUT.mkdir(parents=True, exist_ok=True)
        np.savez(ck, S=S, B=B)
    # mom24 z (known at decision t), only where s is defined (same universe / hedge set); column-wise, float32
    X = np.full((T, N), np.nan, np.float32)
    for j in range(N):
        rj = r[:, j].astype(np.float64)
        cs = np.r_[0.0, np.cumsum(np.nan_to_num(rj, nan=0.0))]
        cn = np.r_[0, np.cumsum(np.isfinite(rj))]
        tt = np.arange(24, T)
        m24 = cs[tt] - cs[tt - 24]
        full = (cn[tt] - cn[tt - 24]) == 24
        X[tt, j] = np.where(full & np.isfinite(S[tt, j]), m24 / (sig[tt - 1, j] * math.sqrt(24)), np.nan)
    del r, mem
    for k in ("r", "mem"):
        W.pop(k)
    hs = half_spreads(W["names"], T)
    F = funding_hourly(W["names"], T)
    np.savez_compressed(C.OUT / "ssc_scores.npz", S=S, B=B, X=X, hs=hs, F=F, names=W["names"], T0=np.int64(T0))
    info = {"T": T, "N": N, "score_hours": int(np.isfinite(S).any(1).sum()), "name_hours": int(np.isfinite(S).sum()),
            "first_ms": int(T0 + np.flatnonzero(np.isfinite(S).any(1))[0] * HOUR)}
    ck.unlink(missing_ok=True)
    print(json.dumps(info))
    return info


def load_scores() -> dict:
    """Scores + the 1h price matrices (close / high / low / sigma, rebuilt from the R2a bars, same name order)."""
    z = np.load(C.OUT / "ssc_scores.npz", allow_pickle=False)
    D = {k: z[k] for k in z.files}
    W = wide_1h(("close", "high", "low", "sig"), np.float32)
    assert list(W["names"]) == list(D["names"])
    for k in ("close", "high", "low", "sig"):
        D[k] = W[k]
    return D


# ------------------------------------------------------------------ book simulation


def neutral_hedge(u: np.ndarray, Bm: np.ndarray) -> np.ndarray:
    """Min-norm h with 1'(u + h) = 0 and B'(u + h) = 0: h = -pinv(A) A u, A = [1'; B'] (4 x n)."""
    A = np.vstack([np.ones(len(u)), Bm.T])
    return -np.linalg.pinv(A) @ (A @ u)


def simulate(D: dict, score: np.ndarray, s_in: float, s_out: float, max_hold: int = MAX_HOLD) -> dict:
    """Hourly book. Returns per-bar components (gross, fees, spread [paid, negative], spread_captured [positive], funding,
    turnover, net) and the name-leg trade list."""
    close, low, high, hs, F, B, sig = D["close"], D["low"], D["high"], D["hs"], D["F"], D["B"], D["sig"]
    T, N = score.shape
    rs = np.vstack([np.full((1, N), np.nan), close[1:] / close[:-1] - 1.0])
    rs = np.where(np.isfinite(rs), rs, 0.0)
    comp = {k: np.zeros(T) for k in ("gross", "fees", "spread", "spread_captured", "funding", "turnover")}
    legs: dict[int, dict] = {}            # name -> {side, u, fill_bar, signal_t, pnl parts}
    pend: dict[int, dict] = {}            # name -> {side, u, limit, t}
    hedge = np.zeros(N)
    trades = []
    stats = {"signals": 0, "fills": 0, "cancels": 0}
    for t in range(1, T):
        k = t - 1                         # the bar that just closed
        changed = False
        # 1. pending orders placed at decision k rested during bar k
        for j, o in list(pend.items()):
            filled = (low[k, j] < o["limit"]) if o["side"] > 0 else (high[k, j] > o["limit"])
            del pend[j]
            if not (np.isfinite(low[k, j]) and filled):
                stats["cancels"] += 1
                continue
            stats["fills"] += 1
            u = o["u"]
            g = u * (close[k, j] / close[k - 1, j] - 1.0) if np.isfinite(close[k - 1, j]) else 0.0
            cap = abs(u) * o["hs"]
            fee = -abs(u) * C.MAKER
            fu = -u * F[k, j]
            comp["gross"][k] += g
            comp["spread_captured"][k] += cap
            comp["fees"][k] += fee
            comp["funding"][k] += fu
            comp["turnover"][k] += abs(u)
            legs[j] = {"side": o["side"], "u": u, "fill_bar": k, "signal_t": o["t"], "gross": g, "fees": fee, "spread": 0.0,
                       "cap": cap, "fund": fu, "g_fill": g}
            changed = True
        sc = score[t]
        exited = set()
        # 2. exits at the close of bar k (decision t)
        for j, lg in list(legs.items()):
            s = sc[j]
            if (not np.isfinite(s)) or (s * lg["side"] >= -s_out) or (t - lg["fill_bar"] >= max_hold):
                u = lg["u"]
                fee, sp = -abs(u) * C.TAKER, -abs(u) * float(hs[k, j])
                comp["fees"][k] += fee
                comp["spread"][k] += sp
                comp["turnover"][k] += abs(u)
                lg["fees"] += fee
                lg["spread"] += sp
                why = "nan" if not np.isfinite(s) else ("band" if s * lg["side"] >= -s_out else "time")
                trades.append({"j": j, "side": lg["side"], "signal_t": lg["signal_t"], "fill_bar": lg["fill_bar"], "exit_t": t,
                               "why": why, "gross": lg["gross"], "fees": lg["fees"], "spread": lg["spread"], "cap": lg["cap"],
                               "fund": lg["fund"], "absu": abs(u), "g_fill": lg["g_fill"]})
                del legs[j]
                exited.add(j)
                changed = True
        # 3. hedge on changes of the open-leg set, traded taker at the close of bar k
        if changed:
            elig = np.flatnonzero(np.isfinite(sc))
            new = np.zeros(N)
            if legs:
                uvec = np.zeros(len(elig))
                pos_in = {j: i for i, j in enumerate(elig)}
                for j, lg in legs.items():
                    uvec[pos_in[j]] = lg["u"]
                new[elig] = neutral_hedge(uvec, B[t, elig].astype(float))
            dh = np.abs(new - hedge)
            comp["fees"][k] -= C.TAKER * dh.sum()
            comp["spread"][k] -= float((hs[k] * dh).sum())
            comp["turnover"][k] += dh.sum()
            hedge = new
        # 4. new signals at decision t (flat names, not just exited)
        for j in np.flatnonzero(np.isfinite(sc) & ((sc < -s_in) | (sc > s_in))):
            if j in legs or j in pend or j in exited or not np.isfinite(close[k, j]) or not (sig[k, j] > 0):
                continue
            side = 1 if sc[j] < -s_in else -1
            h = float(hs[k, j])
            pend[j] = {"side": side, "u": side * UNIT / float(sig[k, j]), "limit": close[k, j] * (1 - side * h), "hs": h, "t": t}
            stats["signals"] += 1
        # 5. carry over bar t for open legs and the hedge
        if t < T:
            for j, lg in legs.items():
                g = lg["u"] * rs[t, j]
                fu = -lg["u"] * F[t, j]
                comp["gross"][t] += g
                comp["funding"][t] += fu
                lg["gross"] += g
                lg["fund"] += fu
            if hedge.any():
                comp["gross"][t] += float((hedge * rs[t]).sum())
                comp["funding"][t] -= float((hedge * F[t]).sum())
    comp["net"] = comp["gross"] + comp["fees"] + comp["spread"] + comp["spread_captured"] + comp["funding"]
    return {"comp": comp, "trades": trades, "stats": stats}


def matched_bands(S: np.ndarray, X: np.ndarray, ts: np.ndarray) -> dict:
    """x_in / x_out with the same IS exceedance shares as s_in / s_out (signal distributions only)."""
    isr = ts < C.CUTOFF_MS
    s = np.abs(S[isr][np.isfinite(S[isr]) & np.isfinite(X[isr])])
    x = np.abs(X[isr][np.isfinite(S[isr]) & np.isfinite(X[isr])])
    out = {}
    for s_in, s_out in BANDS:
        sh_in, sh_out = float((s > s_in).mean()), float((s < s_out).mean())
        out[(s_in, s_out)] = {"x_in": float(np.quantile(x, 1 - sh_in)), "x_out": float(np.quantile(x, sh_out)), "share_in": sh_in,
                              "share_out": sh_out}
    return out


def trade_stats(trades: list[dict], ts0: int) -> dict:
    if not trades:
        return {"n": 0}
    out = {}
    fb = np.array([t["fill_bar"] for t in trades])
    seg = ((ts0 + fb * HOUR) >= C.CUTOFF_MS).astype(np.int8)
    for i, s in enumerate(C.SEGS):
        tr = [t for t, g in zip(trades, seg, strict=True) if g == i]
        if not tr:
            out[s] = {"n": 0}
            continue
        au = np.array([t["absu"] for t in tr])
        net = np.array([t["gross"] + t["fees"] + t["spread"] + t["cap"] + t["fund"] for t in tr]) / au
        gross = np.array([t["gross"] for t in tr]) / au
        gfill = np.array([t["g_fill"] for t in tr]) / au
        hold = np.array([t["exit_t"] - t["fill_bar"] for t in tr])
        why = {w: float(np.mean([t["why"] == w for t in tr])) for w in ("band", "time", "nan")}
        post = gross - gfill
        out[s] = {"n": len(tr), "mean_net_bp": float(net.mean() * 1e4), "mean_gross_bp": float(gross.mean() * 1e4),
                  "mean_gross_fill_bar_bp": float(gfill.mean() * 1e4), "mean_gross_after_fill_bp": float(post.mean() * 1e4),
                  "t_gross_after_fill": float(post.mean() / (post.std(ddof=1) / math.sqrt(len(post)))) if len(post) > 2 else None,
                  "t_net": float(net.mean() / (net.std(ddof=1) / math.sqrt(len(net)))) if len(net) > 2 else None,
                  "hit": float((net > 0).mean()), "mean_hold_h": float(hold.mean()), "exit_why": why,
                  "mean_fee_bp": float(np.mean([t["fees"] for t in tr] / au) * 1e4),
                  "mean_spread_paid_bp": float(np.mean([t["spread"] for t in tr] / au) * 1e4),
                  "mean_spread_cap_bp": float(np.mean([t["cap"] for t in tr] / au) * 1e4)}
    return out


def r4() -> dict:
    D = load_scores()
    S, X = D["S"], D["X"]
    T = S.shape[0]
    ts = T0 + np.arange(T, dtype=np.int64) * HOUR
    first = int(np.flatnonzero(np.isfinite(S).any(1))[0])
    mask = np.arange(T) >= first
    mb = matched_bands(S, X, ts)
    sims = {}
    for s_in, s_out in BANDS:
        sims[f"s{s_in}_{s_out}"] = simulate(D, S, s_in, s_out)
        m = mb[(s_in, s_out)]
        sims[f"m{s_in}_{s_out}"] = simulate(D, X, m["x_in"], m["x_out"])
    out = {"id": "H-RELX-R3a-4", "first_ms": int(ts[first]), "matched_bands": {f"{a}_{b}": v for (a, b), v in mb.items()},
           "fill_stats": {k: v["stats"] for k, v in sims.items()},
           "trades": {k: trade_stats(v["trades"], T0) for k, v in sims.items()},
           "decomp": {k: C.decomp_table(v["comp"], ts, mask) for k, v in sims.items()}}
    res = {}
    snames = [f"s{a}_{b}" for a, b in BANDS]
    for mult, tag in ((1.0, "x1"), (1.5, "x1.5")):
        ser = {k: C.net_at(sims[k]["comp"], mult) for k in snames}
        days, M, names = C.frame_daily(ts, ser, mask)
        e = C.std_eval(days, M, names, base=None, block=10)
        j = names.index(e["pick_is"])
        mname = "m" + e["pick_is"][1:]
        _, base = C.to_daily(ts, C.net_at(sims[mname]["comp"], mult), mask)
        seg = C.day_seg(days)
        e["vs_base"] = {s: C.boot_diff(M[seg == i, j], base[seg == i], 10, seed=C.SEED + 50 + i) for i, s in enumerate(C.SEGS)}
        e["base"] = {s: C.summary(base[seg == i]) for i, s in enumerate(C.SEGS)}
        e["base_name"] = mname
        e["mom24_variants"] = {}
        for a, b in BANDS:
            _, x = C.to_daily(ts, C.net_at(sims[f"m{a}_{b}"]["comp"], mult), mask)
            e["mom24_variants"][f"m{a}_{b}"] = {s: C.summary(x[seg == i]) for i, s in enumerate(C.SEGS)}
        res[tag] = e
    out["res"] = res
    RES.mkdir(parents=True, exist_ok=True)
    (RES / "H-RELX-R3a-4.json").write_text(json.dumps(_f(out), indent=1), encoding="utf-8")
    # daily net series for the report / forward reference
    days, M, names = C.frame_daily(ts, {k: v["comp"]["net"] for k, v in sims.items()}, mask)
    C.as_pl(days, M, names).write_parquet(C.OUT / "ssc_daily.parquet")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["scores", "r4"])
    a = ap.parse_args()
    if a.cmd == "scores":
        scores()
    else:
        r = r4()
        print(json.dumps({k: _f(r[k]) for k in ("first_ms", "fill_stats")}))


if __name__ == "__main__":
    main()
