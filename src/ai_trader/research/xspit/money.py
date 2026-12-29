"""XSPIT H-XSP-7 monetisation (block XSPIT, commit 392e71f): weekly beta-neutral long-short book on the composite
(-S_IX, +LOWVOL, + any H-XSP-k survivor) on panel A, net of point-in-time costs and funding; 8 registered variants; DSR.

    .venv/Scripts/python.exe scripts/ops/governor.py run --mb 1500 --slots light --threads 1 --name xspit -- \
        .venv/Scripts/python.exe -W ignore -m ai_trader.research.xspit.money     -> data/research/xspit/money.json
"""

from __future__ import annotations

import math
import sys

import numpy as np
import pandas as pd
import polars as pl

from ai_trader.research.xspit import common as C
from ai_trader.research.xspit.panel import CASC, TRENDX

TAKER = 5.5
HS_A, HS_B = 6.21, -0.309
W0 = C.day_of(2022, 1, 3)
W1 = C.day_of(2026, 12, 7)
MIN_HIST = 26


def weights(score: np.ndarray, beta: np.ndarray, q: int) -> np.ndarray:
    """Long the top 1/q, short the bottom 1/q (equal weight), long gross 1, short gross clip(beta_L / beta_S, 0.5, 2)."""
    n = len(score)
    k = max(1, int(math.floor(n / q)))
    o = np.argsort(score, kind="stable")
    lo, hi = o[:k], o[-k:]
    w = np.zeros(n)
    w[hi] = 1.0 / k
    bl, bs = float(np.mean(beta[hi])), float(np.mean(beta[lo]))
    g = float(np.clip(bl / bs, 0.5, 2.0)) if bs > 0 else 1.0
    w[lo] = -g / k
    return w


def wide_prices():
    p = pl.read_parquet(TRENDX / "daily_panel.parquet", columns=["sym", "bday", "c", "fund"])
    p = p.with_columns(pl.col("bday").cast(pl.Int64).alias("day")).unique(["sym", "day"], keep="last").to_pandas()
    days = np.arange(int(p.day.min()), int(p.day.max()) + 1)
    Cw = p.pivot(index="day", columns="sym", values="c").reindex(days)
    Fw = p.pivot(index="day", columns="sym", values="fund").reindex(days).fillna(0.0)
    return Cw, Fw


def ar_proxy(syms: list[str], a: float, days: np.ndarray) -> pd.DataFrame:
    """Calibrated Abdi-Ranaldo half-spread (bp) from the trailing 30 days of Bybit 1h bars (ALTWK-built by1h), known at
    decision day d (bars before d 00:00); the liq.ar_moments formula. NaN where no bars or AR <= 0. Unused when H-LIQ-1 fails."""
    out = {}
    for s in syms:
        q = CASC / "by1h" / f"{s}.parquet"
        if not q.exists():
            continue
        h = pl.read_parquet(q, columns=["ts", "high", "low", "close", "n"]).sort("ts")
        hi, lo, c = (h[k].to_numpy().astype(float) for k in ("high", "low", "close"))
        val = (h["n"].to_numpy() == 4) & np.isfinite(hi) & np.isfinite(lo) & np.isfinite(c) & (lo > 0)
        hix = (h["ts"].to_numpy() // C.H).astype(np.int64)
        eta = (np.log(hi) + np.log(lo)) / 2
        lc = np.log(c)
        ok = val[:-1] & val[1:] & (np.diff(hix) == 1)
        m = 4 * (lc[:-1] - eta[:-1]) * (lc[:-1] - eta[1:])
        ok &= np.isfinite(m)
        dday = (hix[1:] + 1) // 24          # the pair is complete when hour t+1 closes
        df = pd.DataFrame({"d": dday[ok], "m": m[ok]}).groupby("d").agg(s=("m", "sum"), n=("m", "size"))
        df = df.reindex(days, fill_value=0)
        ss = df["s"].rolling(30, min_periods=1).sum().shift(1)
        nn = df["n"].rolling(30, min_periods=1).sum().shift(1)
        s2 = ss / nn.where(nn >= 200)
        out[s] = np.where(s2 > 0, math.exp(a) * np.sqrt(s2.clip(lower=0)) * 1e4 / 2, np.nan)
    return pd.DataFrame(out, index=days)


def run(components: list[tuple[str, int]], use_proxy: bool, a: float) -> dict:
    pa = pd.read_parquet(C.out("panel_A.parquet"))
    Cw, Fw = wide_prices()
    days = Cw.index.to_numpy()
    lc = np.log(Cw)
    R = lc.diff()
    # EW eligible-universe market return per bar day t (eligible at decision t + 1 ~ at t: use decision-day sets)
    el = pa[["d", "sym"]]
    Rl = R.stack(future_stack=True).rename("r").reset_index()
    Rl.columns = ["day", "sym", "r"]
    mk = el.assign(day=el.d - 1).merge(Rl, on=["day", "sym"]).groupby("day")["r"].mean().reindex(days)
    proxy = ar_proxy(sorted(pa.sym.unique()), a, days) if use_proxy else None
    mondays = [d for d in range(W0, W1 + 1) if (d + 3) % 7 == 0]
    by_d = {d: g for d, g in pa[pa.d.isin(mondays)].groupby("d")}
    comp_names = [c for c, _ in components]
    res = {}
    for wmode in ("WF", "EW"):
        for q in (5, 3):
            for floor in ("5m", "20m"):
                key = f"{wmode}|q{q}|{floor}"
                res[key] = _book(by_d, mondays, components, wmode, q, floor, Cw, Fw, R, mk, proxy)
    res["_components"] = comp_names
    return res


def _book(by_d, mondays, components, wmode, q, floor, Cw, Fw, R, mk, proxy) -> dict:
    hist: dict[str, list[float]] = {c: [] for c, _ in components}
    w_old = pd.Series(dtype=float)
    rows = []
    Cv = Cw.to_numpy()
    cols = {s: i for i, s in enumerate(Cw.columns)}
    d0 = int(Cw.index[0])
    for d in mondays:
        g = by_d.get(d)
        if g is None:
            continue
        if floor == "20m":
            g = g[g.elig_hi == 1]
        need = [c for c, _ in components]
        g = g.dropna(subset=need)
        if len(g) < 20:
            continue
        # walk-forward weights from prior weeks' sign-adjusted rank ICs
        if wmode == "WF" and all(len(v) >= MIN_HIST for v in hist.values()):
            wts = np.array([max(0.0, float(np.nanmean(hist[c]))) for c, _ in components])
            if wts.sum() <= 0:
                wts = np.ones(len(components))
        else:
            wts = np.ones(len(components))
        ranks = np.column_stack([pd.Series(sg * g[c].to_numpy()).rank(pct=True).to_numpy() for c, sg in components])
        score = ranks @ wts / wts.sum()
        # betas from the 60 bars before d
        syms = g.sym.to_numpy()
        lo_, hi_ = d - 60 - d0, d - d0
        mseg = mk.to_numpy()[lo_:hi_]
        beta = np.empty(len(syms))
        for i, s in enumerate(syms):
            r = R[s].to_numpy()[lo_:hi_]
            ok = np.isfinite(r) & np.isfinite(mseg)
            if ok.sum() >= 40:
                mm = mseg[ok] - mseg[ok].mean()
                beta[i] = 0.5 * float((r[ok] - r[ok].mean()) @ mm / (mm @ mm)) + 0.5
            else:
                beta[i] = 1.0
        w = pd.Series(weights(score, beta, q), index=syms)
        w = w[w != 0]
        # costs on the change of target weights
        allx = w.index.union(w_old.index)
        dw = (w.reindex(allx, fill_value=0) - w_old.reindex(allx, fill_value=0)).abs()
        medT = g.set_index("sym")["medT"]
        hs = 0.5 * np.exp(HS_A + HS_B * np.log(np.maximum(medT.reindex(allx).fillna(1e5).to_numpy(), 1.0)))
        if proxy is not None:
            pr = proxy.reindex(columns=allx).loc[d].to_numpy() if d in proxy.index else np.full(len(allx), np.nan)
            hs = np.where(np.isfinite(pr), pr, hs)
        cost = float((dw.to_numpy() * (TAKER + hs)).sum()) / 1e4
        # holding: buy and hold from the close of d - 1 to the last close in d .. d + 6
        gross, fund, daily = 0.0, 0.0, np.zeros(7)
        for s, wi in w.items():
            j = cols[s]
            p0 = Cv[d - 1 - d0, j]
            path = Cv[d - d0:d + 7 - d0, j]
            pf = pd.Series(path).ffill().to_numpy()
            pf = np.where(np.isfinite(pf), pf, p0)
            gross += wi * (pf[-1] / p0 - 1)
            daily += wi * np.diff(np.concatenate([[p0], pf])) / p0
            fund -= wi * float(Fw.iloc[d - d0:d + 7 - d0, j].sum())
        daily[0] -= cost
        daily += fund / 7
        net = gross + fund - cost
        ic_row = {}
        for c, sg in components:
            ic_row[c] = C.spearman(sg * g[c].to_numpy(), g["y"].to_numpy())
        rows.append({"d": d, "gross": gross, "fund": fund, "cost": cost, "net": net, "turn": float(dw.sum()), "n": len(g),
                     "nl": int((w > 0).sum()), "short_gross": float(-w[w < 0].sum()), **{f"ic_{c}": v for c, v in ic_row.items()},
                     **{f"w_{c}": float(x / wts.sum()) for (c, _), x in zip(components, wts, strict=True)}, "daily": daily.tolist()})
        for c, _ in components:                    # this week's IC becomes known after d + 6 (used from the next Monday on)
            hist[c].append(ic_row[c])
        w_old = w
    df = pd.DataFrame(rows)
    out = {"weeks": len(df)}
    for seg, lo, hi in (("IS", W0, C.IS_END), ("HO", C.CUT, W1)):
        x = df[(df.d >= lo) & (df.d <= hi)]
        r = C.nw(x["net"].to_numpy(), 4)
        out[seg] = {"net": r, "sharpe_ann": float(x.net.mean() / x.net.std(ddof=1) * math.sqrt(52)) if len(x) > 5 else None,
                    "gross_mean": float(x.gross.mean()), "fund_mean": float(x.fund.mean()), "cost_mean": float(x.cost.mean()),
                    "turn_mean": float(x.turn.mean()), "n_mean": float(x.n.mean()), "weeks": len(x),
                    "gross_t": C.nw(x["gross"].to_numpy(), 4)["t"]}
    out["_df"] = df
    return out


def main(components: list[tuple[str, int]], use_proxy: bool, a: float, n_trials: int) -> dict:
    from ai_trader.research.metals import book as MB

    res = run(components, use_proxy, a)
    prim = res["WF|q5|5m"]
    keys = [k for k in res if "|" in k]
    srs = [res[k]["IS"]["sharpe_ann"] for k in keys]
    dfp = prim["_df"]
    x = dfp[dfp.d <= C.IS_END]["net"].to_numpy()
    dsr = MB.dsr(x, srs, n_trials, 52.0)
    for k in keys:
        df = res[k].pop("_df")
        df.drop(columns=["daily"]).to_parquet(C.out(f"book_{k.replace('|', '_')}.parquet"), index=False)
        if k == "WF|q5|5m":
            dd = []
            for _, r in df.iterrows():
                for i, v in enumerate(r["daily"]):
                    dd.append({"day": int(r["d"]) + i, "ret": v})
            pd.DataFrame(dd).to_parquet(C.out("book_primary_daily.parquet"), index=False)
    out = {"components": components, "use_proxy": use_proxy, "intercept_a": a, "variants": res, "dsr_primary_IS": dsr,
           "n_trials": n_trials}
    C.save("money.json", out)
    return out


if __name__ == "__main__":
    import json

    cfg = json.loads(sys.argv[1])
    r = main([tuple(x) for x in cfg["components"]], cfg["use_proxy"], cfg["a"], cfg["n_trials"])
    for k, v in r["variants"].items():
        if "|" in k:
            print(k, "IS", round(v["IS"]["net"]["mean"] * 1e4, 1), "bp t", round(v["IS"]["net"]["t"], 2), "SR", round(v["IS"]["sharpe_ann"] or 0, 2),
                  "| HO", round(v["HO"]["net"]["mean"] * 1e4, 1), "bp t", round(v["HO"]["net"]["t"], 2), "| gross", round(v["IS"]["gross_mean"] * 1e4, 1),
                  "cost", round(v["IS"]["cost_mean"] * 1e4, 1), "fund", round(v["IS"]["fund_mean"] * 1e4, 1))
    print("DSR", r["dsr_primary_IS"])
