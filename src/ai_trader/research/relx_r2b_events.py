"""RELX-R2b breakout-type event tests: H-RELX-28 (flow confirmation of the H-RELX-17 Donchian events) and H-RELX-29 (flow /
OI 30-day highs without a price breakout). Registered 8d6bdf2; StepM machinery as H-RELX-17 (relx_r2a_brk).

    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.relx_r2b_events h28 | h29
"""

from __future__ import annotations

import argparse
import json
import math

import numpy as np
import polars as pl

from ai_trader.research import relx_r2a_brk as BRK
from ai_trader.research import relx_r2a_data as R
from ai_trader.research import relx_r2b_data as B
from ai_trader.research.relx_r2b_hourly import fwd_sum, h1_iter, roll_sum_back
from ai_trader.research.relx_r2b_lin import rng0, save

H = B.HOUR
STEP = {"4h": 4 * H, "1d": B.DAY}
K = {"4h": 6, "1d": 5}


def flow_on_bars(tf: str) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Per symbol: (bar open ts, flow over the bar, flow over the 24 h ending at the bar close, 24h dlogOI at the close)."""
    nh = STEP[tf] // H
    out = {}
    for s, g in h1_iter(["sym", "ts", "cumS", "dloi24"]):
        ts = g["ts"].to_numpy()
        cs = g["cumS"].to_numpy().astype(float)
        bar, _ = roll_sum_back(cs, nh)             # flow over the nh hours ending with hour t (needs all)
        f24, _ = roll_sum_back(cs, 24)
        dl = g["dloi24"].to_numpy().astype(float)
        close = ts + H                             # value at the close of hour t
        out[s] = (close, bar, f24, dl)
    return out


def at_close(series: tuple, bar_ts: np.ndarray, step: int, which: int) -> np.ndarray:
    close, *vals = series
    v = vals[which]
    j = np.searchsorted(close, bar_ts + step)
    ok = (j < len(close)) & (close[np.minimum(j, len(close) - 1)] == bar_ts + step)
    return np.where(ok, v[np.minimum(j, len(close) - 1)], np.nan)


# ------------------------------------------------------------------ shared StepM over cells (day bootstrap)


def stepm(obs: np.ndarray, boot: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Romano-Wolf StepM adjusted one-sided p per cell and metric (as relx_r2a_brk.run). obs (cells, m), boot (B, cells, m)."""
    se = np.nanstd(boot, 0)
    tstat = obs / se
    adj = np.full(obs.shape, np.nan)
    adj_opp = np.full(obs.shape, np.nan)
    for m in range(obs.shape[1]):
        for sign, store in ((1, adj), (-1, adj_opp)):
            t = sign * tstat[:, m]
            tb = sign * (boot[:, :, m] - obs[None, :, m]) / se[None, :, m]
            order = [j for j in np.argsort(-t) if np.isfinite(t[j])]
            run_p = 0.0
            remaining = list(order)
            for j in order:
                mx = np.nanmax(tb[:, remaining], 1)
                p = (1 + np.sum(mx >= t[j])) / (len(mx) + 1)
                run_p = max(run_p, p)
                store[j, m] = run_p
                remaining.remove(j)
    return adj, adj_opp


def diff_stats(cells: list[dict], seg: int, B_: int, rng) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    """Each cell: frame e (columns y, cont, day, seg) and boolean arrays a, b (two subsets); statistic = mean_a - mean_b for y
    and cont, day-clustered bootstrap with a common day draw per replication (as H-RELX-17)."""
    alld = np.unique(np.concatenate([c["day"][c["seg"] == seg] for c in cells]))
    cnt = np.stack([np.bincount(rng.integers(0, len(alld), len(alld)), minlength=len(alld)) for _ in range(B_)]).astype(float)
    obs = np.full((len(cells), 2), np.nan)
    boot = np.full((B_, len(cells), 2), np.nan)
    info = []
    for ci, c in enumerate(cells):
        m = c["seg"] == seg
        y, ct, day, a, b = c["y"][m], c["cont"][m], c["day"][m], c["a"][m], c["b"][m]
        inf = {"n_a": int(a.sum()), "n_b": int(b.sum())}
        if a.sum() < 5 or b.sum() < 5:
            info.append(inf)
            continue
        obs[ci] = [y[a].mean() - y[b].mean(), ct[a].mean() - ct[b].mean()]
        ud, inv = np.unique(day, return_inverse=True)
        cc = cnt[:, np.searchsorted(alld, ud)]
        with np.errstate(invalid="ignore", divide="ignore"):
            for mi, v in enumerate((y, ct)):
                sa, na = np.bincount(inv, v * a, len(ud)), np.bincount(inv, a.astype(float), len(ud))
                sb, nb = np.bincount(inv, v * b, len(ud)), np.bincount(inv, b.astype(float), len(ud))
                boot[:, ci, mi] = (cc @ sa) / (cc @ na) - (cc @ sb) / (cc @ nb)
        inf.update({"mean_a": float(y[a].mean()), "mean_b": float(y[b].mean()), "cont_a": float(ct[a].mean()), "cont_b": float(ct[b].mean())})
        info.append(inf)
    return obs, boot, info


def ho_p(obs: np.ndarray, boot: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    p = np.full(obs.shape, np.nan)
    po = np.full(obs.shape, np.nan)
    for ci in range(obs.shape[0]):
        for m in range(obs.shape[1]):
            b = boot[:, ci, m]
            b = b[np.isfinite(b)]
            if len(b) and np.isfinite(obs[ci, m]):
                p[ci, m] = (1 + np.sum(b - obs[ci, m] >= obs[ci, m])) / (len(b) + 1)
                po[ci, m] = (1 + np.sum(b - obs[ci, m] <= obs[ci, m])) / (len(b) + 1)
    return p, po


# ------------------------------------------------------------------ H-RELX-28


def h28(B_: int = 999) -> dict:
    out = {"id": "H-RELX-28", "cells": [], "tables": {}}
    cells = []
    for tf in ("4h", "1d"):
        E = BRK.events(tf)
        fl = flow_on_bars(tf)
        bars = R.load(tf, ["sym", "ts"], member_only=False)
        step = STEP[tf]
        w = int(90 * B.DAY // step) + 1
        f5 = np.zeros(E.height, bool)
        f5ok = np.zeros(E.height, bool)
        Esym, Ets, Eside = E["sym"].to_numpy(), E["ts"].to_numpy(), E["side"].to_numpy()
        for s in np.unique(Esym):
            if s not in fl:
                continue
            bt = np.sort(bars.filter(pl.col("sym") == s)["ts"].to_numpy())
            n = int((bt[-1] - bt[0]) // step) + 1
            grid_ts = bt[0] + np.arange(n) * step
            sb = at_close(fl[s], grid_ts, step, 0)
            rk_up = R.trailing_rank(sb, w, w // 2)
            rk_dn = R.trailing_rank(-sb, w, w // 2)
            ix = np.flatnonzero(Esym == s)
            j = ((Ets[ix] - bt[0]) // step).astype(int)
            ok = (j >= 0) & (j < n)
            j = np.clip(j, 0, n - 1)
            sv = sb[j]
            rk = np.where(Eside[ix] == 1, rk_up[j], rk_dn[j])
            good = ok & np.isfinite(sv) & np.isfinite(rk)
            f5ok[ix] = good
            f5[ix] = good & (Eside[ix] * sv > 0) & (rk >= 2 / 3)
        E = E.with_columns(pl.Series("f5", f5), pl.Series("f5_ok", f5ok), (pl.col("ts") // B.DAY).alias("day"),
                           pl.Series("seg", R.segment(E["ts"].to_numpy())))
        out["tables"][f"events_{tf}"] = {f"{'long' if sd == 1 else 'short'}_{'IS' if sg == 0 else 'HO'}":
                                         {"all": int(E.filter((pl.col("side") == sd) & (pl.col("seg") == sg)).height),
                                          "flow_ok": int(E.filter((pl.col("side") == sd) & (pl.col("seg") == sg) & pl.col("f5_ok")).height),
                                          "f5": int(E.filter((pl.col("side") == sd) & (pl.col("seg") == sg) & pl.col("f5")).height),
                                          "d1": int(E.filter((pl.col("side") == sd) & (pl.col("seg") == sg) & pl.col("d1_volume") & pl.col("d1_ok")).height)}
                                         for sd in (1, -1) for sg in (0, 1)}
        for side in (1, -1):
            e = E.filter((pl.col("side") == side) & pl.col("f5_ok"))
            base = {"y": e["y"].to_numpy(), "cont": e["cont"].to_numpy(), "day": e["day"].to_numpy(), "seg": e["seg"].to_numpy()}
            f = e["f5"].to_numpy()
            cells.append({**base, "a": f, "b": np.ones(len(f), bool), "name": f"vs_all_{tf}_{'long' if side == 1 else 'short'}",
                          "tf": tf, "side": side, "cmp": "a"})
            e2 = e.filter(pl.col("d1_ok"))
            base2 = {"y": e2["y"].to_numpy(), "cont": e2["cont"].to_numpy(), "day": e2["day"].to_numpy(), "seg": e2["seg"].to_numpy()}
            cells.append({**base2, "a": e2["f5"].to_numpy(), "b": e2["d1_volume"].to_numpy(), "name": f"vs_d1_{tf}_{'long' if side == 1 else 'short'}",
                          "tf": tf, "side": side, "cmp": "b"})
    oi, bi, ii = diff_stats(cells, 0, B_, rng0(280))
    oh, bh, ih = diff_stats(cells, 1, B_, rng0(281))
    adj, adj_opp = stepm(oi, bi)
    ph, pho = ho_p(oh, bh)
    for ci, c in enumerate(cells):
        out["cells"].append({"cell": c["name"], "tf": c["tf"], "side": c["side"], "cmp": c["cmp"], "sign": 1, "claim": True, "rule": "stepm",
                             "IS": {"est": float(oi[ci, 0]), "est_cont": float(oi[ci, 1]), "p_stepm_mean": float(adj[ci, 0]),
                                    "p_stepm_cont": float(adj[ci, 1]), "p": float(np.nanmax(adj[ci])) if np.isfinite(adj[ci]).any() else np.nan,
                                    "p_opp": float(np.nanmin(adj_opp[ci])) if np.isfinite(adj_opp[ci]).any() else np.nan, **ii[ci]},
                             "HO": {"est": float(oh[ci, 0]), "est_cont": float(oh[ci, 1]), "p_mean": float(ph[ci, 0]), "p_cont": float(ph[ci, 1]),
                                    "p": float(np.nanmax(ph[ci])) if np.isfinite(ph[ci]).any() else np.nan,
                                    "p_opp": float(np.nanmin(pho[ci])) if np.isfinite(pho[ci]).any() else np.nan, **ih[ci]}})
    save("H-RELX-28", out)
    return out


# ------------------------------------------------------------------ H-RELX-29


def h29(B_: int = 999) -> dict:
    out = {"id": "H-RELX-29", "cells": [], "tables": {}}
    cells = []
    for tf in ("4h", "1d"):
        step, k = STEP[tf], K[tf]
        fl = flow_on_bars(tf)
        win = int(30 * B.DAY // step)
        rows = {"flow": [], "oi": []}
        for s, g in R.iter_syms(tf, ["sym", "ts", "high", "low", "close", "r", "sig", "member"]):
            if s not in fl:
                continue
            g = g.sort("ts")
            ts0 = g["ts"].to_numpy()
            i = (ts0 - ts0[0]) // step
            n = int(i[-1]) + 1
            ts = ts0[0] + np.arange(n) * step

            def grid(c, fill=np.nan, dt=float):
                o = np.full(n, fill, dtype=dt)
                o[i] = g[c].to_numpy()
                return o

            hi, lo, c, r, sig = (grid(x) for x in ("high", "low", "close", "r", "sig"))
            mem = grid("member", False, bool)
            hh, ll = BRK.roll_max(hi, 20), BRK.roll_min(lo, 20)
            brk = (c > hh) | (c < ll)
            y = fwd_sum(r, k) / (sig * math.sqrt(k))
            seg = (ts >= B.CUT).astype(int)
            sq = np.full(n, -1)
            fin = np.isfinite(sig)
            for sg in (0, 1):
                mm = fin & mem & (seg == sg)
                if mm.sum() > 20:
                    qs = np.quantile(sig[mm], [0.2, 0.4, 0.6, 0.8])
                    sq[mm] = np.searchsorted(qs, sig[mm])
            for typ, which in (("flow", 1), ("oi", 2)):
                x = at_close(fl[s], ts, step, which)
                prevmax = np.full(n, np.nan)
                if n > win:
                    sw = np.lib.stride_tricks.sliding_window_view(x, win)[:-1]       # x[t-win .. t-1]
                    cntf = np.isfinite(sw).sum(1)
                    mx = np.nanmax(np.where(np.isfinite(sw), sw, -np.inf), 1)
                    prevmax[win:] = np.where(cntf >= 0.8 * win, mx, np.nan)
                ev = np.isfinite(x) & np.isfinite(prevmax) & (x >= prevmax) & ~brk & np.isfinite(hh) & mem & np.isfinite(y)
                evi = np.flatnonzero(ev)
                keep = []
                last = -10 ** 9
                for t in evi:                     # no event of the same type in the previous K bars
                    if t - last > k:
                        keep.append(t)
                    last = t
                evk = np.zeros(n, bool)
                evk[keep] = True
                yy = np.sign(x) * y
                ctl = ~ev & mem & np.isfinite(yy) & (sq >= 0)
                cm = {}
                for sg in (0, 1):
                    for qd in range(5):
                        mm = ctl & (seg == sg) & (sq == qd)
                        cm[(sg, qd)] = float(yy[mm].mean()) if mm.sum() >= 10 else np.nan
                e = np.flatnonzero(evk & (sq >= 0))
                cval = np.array([cm[(int(seg[t]), int(sq[t]))] for t in e])
                if len(e):
                    rows[typ].append(pl.DataFrame({"sym": [s] * len(e), "ts": ts[e], "y": yy[e], "c": cval, "seg": seg[e]}))
        for typ in ("flow", "oi"):
            E = pl.concat(rows[typ]).filter(pl.col("c").is_not_nan())
            d = E["y"].to_numpy() - E["c"].to_numpy()
            cells.append({"y": d, "cont": E["y"].to_numpy(), "day": E["ts"].to_numpy() // B.DAY, "seg": E["seg"].to_numpy(),
                          "a": np.ones(E.height, bool), "b": np.zeros(E.height, bool), "name": f"{typ}_{tf}", "raw_y": E["y"].to_numpy(),
                          "ctl": E["c"].to_numpy()})
            out["tables"][f"{typ}_{tf}"] = {"IS_events": int((E["seg"] == 0).sum()), "HO_events": int((E["seg"] == 1).sum())}
    # statistic = mean(y - matched control) (single metric); bootstrap over event days, StepM over 4 cells
    res = {}
    for sg, nm in ((0, "IS"), (1, "HO")):
        alld = np.unique(np.concatenate([c["day"][c["seg"] == sg] for c in cells]))
        rng = rng0(290 + sg)
        cnt = np.stack([np.bincount(rng.integers(0, len(alld), len(alld)), minlength=len(alld)) for _ in range(B_)]).astype(float)
        obs = np.full((len(cells), 1), np.nan)
        boot = np.full((B_, len(cells), 1), np.nan)
        info = []
        for ci, c in enumerate(cells):
            m = c["seg"] == sg
            y, day = c["y"][m], c["day"][m]
            if len(y) < 5:
                info.append({"n": len(y)})
                continue
            obs[ci, 0] = y.mean()
            ud, inv = np.unique(day, return_inverse=True)
            cc = cnt[:, np.searchsorted(alld, ud)]
            boot[:, ci, 0] = (cc @ np.bincount(inv, y)) / (cc @ np.bincount(inv).astype(float))
            info.append({"n": len(y), "days": len(ud), "mean_event_y": float(c["raw_y"][m].mean()),
                         "mean_matched_control": float(c["ctl"][m].mean()), "se": float(np.nanstd(boot[:, ci, 0]))})
        res[nm] = (obs, boot, info)
    adj, adj_opp = stepm(res["IS"][0], res["IS"][1])
    ph, pho = ho_p(res["HO"][0], res["HO"][1])
    for ci, c in enumerate(cells):
        out["cells"].append({"cell": c["name"], "sign": 1, "claim": True, "rule": "stepm",
                             "IS": {"est": float(res["IS"][0][ci, 0]), "p": float(adj[ci, 0]), "p_opp": float(adj_opp[ci, 0]), **res["IS"][2][ci]},
                             "HO": {"est": float(res["HO"][0][ci, 0]), "p": float(ph[ci, 0]), "p_opp": float(pho[ci, 0]), **res["HO"][2][ci]}})
    save("H-RELX-29", out)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["h28", "h29"])
    a = ap.parse_args()
    r = {"h28": h28, "h29": h29}[a.cmd]()
    print(json.dumps([{k: v for k, v in c.items() if k in ("cell", "IS", "HO")} for c in r["cells"]], default=float)[:3000])


if __name__ == "__main__":
    main()
