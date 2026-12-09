"""VVX: VVIX / VIX as a signal for the S&P 500 (H-VVX-1..4, registered in research/hypotheses_pending/VVX.yaml).

    uv run python -m ai_trader.research.vvx.core fetch      # yfinance daily ^VIX ^VVIX ^VIX3M ^GSPC ES=F (never SPY)
    uv run python -m ai_trader.research.vvx.core run        # cards, verdicts, data/research/vvx/summary.json

Timing: the signal uses the closes of day t (VIX / VVIX settle 16:15 ET, after the 16:00 cash close) and acts on the S&P
log return from close t+1 to close t+1+h: one full day is skipped, so no same-close execution is assumed.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from ai_trader.research import econ_gate as G

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "data" / "research" / "vvx"
RAW = OUT / "raw"
TICKERS = ("^VIX", "^VVIX", "^VIX3M", "^GSPC", "ES=F")
CUT = pd.Timestamp("2026-07-01")
ZWIN = 252
VOLWIN = 20
SWITCH_BP = 1.0  # ES-like cost per position switch (H-VVX-4)
SPXL_BP = 2.75 + 1.0  # SPXLUSDT taker fee (TradFi VIP0) + >= 1 bp slippage per side


def _fname(tk: str) -> Path:
    return RAW / f"{tk.replace('^', '').replace('=', '_')}_1d.parquet"


def fetch(start: str = "2007-01-01") -> dict:
    import yfinance as yf

    RAW.mkdir(parents=True, exist_ok=True)
    log = {}
    for tk in TICKERS:
        assert "SPY" not in tk.upper()
        df = yf.download(tk, start=start, interval="1d", auto_adjust=False, progress=False, threads=False)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df = df.rename(columns=str.lower).reset_index().rename(columns={"Date": "date"})
        df["date"] = pd.to_datetime(df["date"]).dt.tz_localize(None).dt.normalize()
        df["known_ts"] = pd.Timestamp.now(tz="UTC")
        df[["date", "open", "high", "low", "close", "volume", "known_ts"]].to_parquet(_fname(tk), index=False)
        log[tk] = {"rows": len(df), "first": str(df.date.min().date()), "last": str(df.date.max().date())}
    (OUT / "fetch_log.json").write_text(json.dumps(log, indent=1))
    return log


def load(tk: str) -> pd.DataFrame:
    return pd.read_parquet(_fname(tk)).drop_duplicates("date").set_index("date").sort_index()


def frame() -> pd.DataFrame:
    """One row per S&P trading day with the features at t and the targets over (t+1, t+1+h]."""
    spx = load("^GSPC")
    f = pd.DataFrame(index=spx.index)
    f["close"] = spx.close
    f["r"] = np.log(spx.close).diff()
    for tk, c in (("^VIX", "vix"), ("^VVIX", "vvix"), ("^VIX3M", "vix3m")):
        f[c] = load(tk).close.reindex(f.index)  # same calendar (CBOE), no forward fill across missing prints
    f["ratio"] = np.log(f.vvix / f.vix)
    m = f.ratio.rolling(ZWIN, min_periods=ZWIN // 2).mean()
    s = f.ratio.rolling(ZWIN, min_periods=ZWIN // 2).std()
    f["z"] = (f.ratio - m) / s
    f["lvix"] = np.log(f.vix)
    f["ts"] = np.log(f.vix / f.vix3m)
    f["vix_p80"] = f.vix.rolling(ZWIN, min_periods=ZWIN // 2).quantile(0.8)
    f["vix_z"] = (f.lvix - f.lvix.rolling(ZWIN, min_periods=ZWIN // 2).mean()) / f.lvix.rolling(ZWIN, min_periods=ZWIN // 2).std()
    f["sig"] = f.r.rolling(VOLWIN, min_periods=VOLWIN).std()
    r = f.r.to_numpy()
    n = len(f)
    for h in (5, 20):
        fs = np.full(n, np.nan)
        cs = np.r_[0.0, np.nancumsum(np.nan_to_num(r))]
        for i in range(n - 1 - h):  # sum r[i+2 .. i+1+h]: close t+1 -> close t+1+h
            fs[i] = cs[i + 2 + h] - cs[i + 2]
        f[f"fwd{h}"] = fs
        f[f"y{h}"] = fs / (f.sig.to_numpy() * math.sqrt(h))
    # Parkinson range variance (^GSPC high / low), HAR controls known at t, target = day t+1
    pk = (np.log(spx.high / spx.low) ** 2) / (4 * math.log(2))
    pk = pk.where(pk > 0)
    f["lrv"] = np.log(pk)
    f["lrv_w"] = np.log(pk.rolling(5, min_periods=4).mean())
    f["lrv_m"] = np.log(pk.rolling(22, min_periods=18).mean())
    f["lrv_next"] = f.lrv.shift(-1)
    f["lvix2"] = np.log((f.vix / 100) ** 2 / 252)
    f["seg"] = np.where(f.index < CUT, "llm_in_sample", "clean_holdout")
    return f


def _spec(hid: str, h: int, sign: int, kind: str = "return", mech: str = "") -> G.GateSpec:
    return G.GateSpec(name=f"{hid}_h{h}", horizon=h, step=1, mechanism=mech or "see research/hypotheses_pending/VVX.yaml",
                      expected_sign=sign, target_kind=kind, family="VVX", hypothesis=hid, n_boot=499, n_placebo=299)


def _gate(f: pd.DataFrame, ycol: str, xcols: list[str], ccols: list[str] | None, spec: G.GateSpec, mask=None) -> dict:
    d = f if mask is None else f[mask]
    d = d.dropna(subset=[ycol, *xcols, *(ccols or [])])
    rows = np.flatnonzero(f.index.isin(d.index))
    card = G.predictive_gate(d[ycol].to_numpy(), d[xcols].to_numpy(), spec, xcols,
                             d[ccols].to_numpy() if ccols else None, ccols, list(d.index.date),
                             ret=None, rows=None, run_breaks=len(d) > 200)
    card["rows_first_last"] = [int(rows[0]), int(rows[-1])] if len(rows) else None
    return card


def _brief(c: dict) -> dict:
    inf = c.get("inference", {})
    return {"n": c.get("n"), "beta": inf.get("beta"), "t_nw": inf.get("t_nw"), "t_hh": inf.get("t_hh"),
            "p": inf.get("p_inference"), "r2": inf.get("r2"), "verdict": c.get("verdict"), "checks": c.get("checks")}


def sharpe(x: np.ndarray, periods: int = 252) -> float:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return float(x.mean() / x.std(ddof=1) * math.sqrt(periods)) if len(x) > 2 and x.std(ddof=1) > 0 else float("nan")


def max_dd(x: np.ndarray) -> float:
    """Max drawdown of a log-return stream, reported as a simple-return fraction: 1 - exp(-max log drawdown)."""
    c = np.r_[0.0, np.cumsum(np.nan_to_num(x))]
    return float(1 - math.exp(-np.max(np.maximum.accumulate(c) - c)))


def rule_stream(r_next: np.ndarray, flat: np.ndarray, cost_bp: float) -> np.ndarray:
    """Long/flat daily log P&L. flat[t] is decided at close t; the position w[t] = 1 - flat[t] is held over the return of
    day t+2 (close t+1 -> close t+2), i.e. r_next must already be r shifted by -2. Cost per switch at close t+1."""
    w = 1.0 - flat.astype(float)
    sw = np.abs(np.diff(np.r_[1.0, w]))
    return w * r_next - sw * cost_bp / 1e4


def boot_sharpe_diff(a: np.ndarray, b: np.ndarray, n_boot: int = 1999, block: float = 20, seed: int = 7) -> dict:
    rng = np.random.default_rng(seed)
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    obs = sharpe(a) - sharpe(b)
    ds = []
    for _ in range(n_boot):
        ix = G.stationary_bootstrap_idx(len(a), block, rng)
        ds.append(sharpe(a[ix]) - sharpe(b[ix]))
    ds = np.array(ds)
    return {"diff": obs, "ci": [float(np.nanquantile(ds, 0.025)), float(np.nanquantile(ds, 0.975))],
            "p_one_sided": float(np.mean(ds - obs >= obs)) if np.isfinite(obs) else float("nan")}  # centred bootstrap


def oos_r2_gain(f: pd.DataFrame, base: list[str], extra: str, start_year: int = 2010) -> dict:
    """Expanding refit at each year start: out-of-sample R^2 of base+extra vs base for lrv_next."""
    d = f.dropna(subset=["lrv_next", *base, extra])
    e0, e1 = [], []
    seg = []
    for yr in range(start_year, d.index.max().year + 1):
        tr, te = d[d.index.year < yr], d[d.index.year == yr]
        if len(te) == 0 or len(tr) < 500:
            continue
        for cols, out in ((base, e0), (base + [extra], e1)):
            X = np.column_stack([np.ones(len(tr)), tr[cols].to_numpy()])
            b, *_ = np.linalg.lstsq(X, tr.lrv_next.to_numpy(), rcond=None)
            out.extend(te.lrv_next.to_numpy() - np.column_stack([np.ones(len(te)), te[cols].to_numpy()]) @ b)
        seg.extend(te.seg.tolist())
    e0, e1, seg = np.array(e0), np.array(e1), np.array(seg)
    res = {}
    for s in ("llm_in_sample", "clean_holdout"):
        m = seg == s
        if m.sum() > 10:
            res[s] = {"n": int(m.sum()), "r2_gain": float(1 - np.sum(e1[m] ** 2) / np.sum(e0[m] ** 2))}
    return res


def run() -> dict:
    f = frame()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "cards").mkdir(exist_ok=True)
    res: dict = {"timing": "signal at close t acts on close t+1 -> close t+1+h", "rows": len(f),
                 "first": str(f.dropna(subset=["z"]).index.min().date()), "last": str(f.index.max().date())}
    segs = {s: (f.seg == s).to_numpy() for s in ("llm_in_sample", "clean_holdout")}
    ctl = ["lvix", "ts"]
    # ---- H-VVX-1 and the benchmarks
    h1 = {}
    for s, m in segs.items():
        for h in (20, 5):
            for nm, x, c, sg in (("ratio_z", ["z"], None, -1), ("ratio_z|ctl", ["z"], ctl, -1),
                                 ("ratio_raw", ["ratio"], None, -1), ("vix_level", ["lvix"], None, 0),
                                 ("vix_ts", ["ts"], None, 0)):
                c_ = _gate(f, f"y{h}", x, c, _spec("H-VVX-1", h, sg), m)
                G.write_card(c_, OUT / "cards" / f"vvx1_{s}_{nm.replace('|', '_')}_h{h}.json")
                h1[f"{s}|{nm}|h{h}"] = _brief(c_)
    res["H-VVX-1"] = h1
    # ---- H-VVX-2: indicator inside the elevated-VIX days
    f["cap"] = ((f.z < -1) & (f.vix > f.vix_p80)).astype(float)
    elev = (f.vix > f.vix_p80).to_numpy()
    h2 = {}
    for s, m in segs.items():
        mm = m & elev
        d = f[mm].dropna(subset=["y20"])
        ev = d[d.cap == 1]
        h2[s] = {"elevated_days": int(len(d)), "events": int(len(ev)), "event_episodes": int((ev.index.to_series().diff().dt.days > 30).sum() + (len(ev) > 0)),
                 "mean_y20_event": float(ev.y20.mean()) if len(ev) else None, "mean_y20_other": float(d[d.cap == 0].y20.mean()) if len(d) else None,
                 "mean_fwd20_event_logret": float(ev.fwd20.mean()) if len(ev) else None}
        if len(d) >= 60 and len(ev) >= 5:
            c_ = _gate(f, "y20", ["cap"], None, _spec("H-VVX-2", 20, +1), mm)
            G.write_card(c_, OUT / "cards" / f"vvx2_{s}.json")
            h2[s]["card"] = _brief(c_)
    res["H-VVX-2"] = h2
    # ---- H-VVX-3: next-day log Parkinson variance on HAR + log VIX^2 + ratio
    har = ["lrv", "lrv_w", "lrv_m", "lvix2"]
    h3 = {}
    for s, m in segs.items():
        c_ = _gate(f, "lrv_next", ["ratio"], har, _spec("H-VVX-3", 1, 0, "vol"), m)
        G.write_card(c_, OUT / "cards" / f"vvx3_{s}.json")
        h3[s] = _brief(c_)
    h3["oos_r2_gain_vs_har_vix"] = oos_r2_gain(f, har, "ratio")
    h3["oos_r2_gain_vix_vs_har"] = oos_r2_gain(f, har[:3], "lvix2")
    res["H-VVX-3"] = h3
    # ---- H-VVX-4: long/flat rule vs buy-and-hold, benchmarks
    r2 = f.r.shift(-2).to_numpy()  # return of day t+2: held from close t+1
    rules = {"ratio_z>1": (f.z > 1).to_numpy(), "vix_z>1": (f.vix_z > 1).to_numpy(), "vix>vix3m": (f.ts > 0).to_numpy()}
    valid = f.z.notna().to_numpy() & np.isfinite(r2)
    h4 = {}
    for s, m in segs.items():
        mk = m & valid
        bh = r2[mk]
        out = {"buy_hold": {"sharpe": sharpe(bh), "maxdd": max_dd(bh), "ann_logret": float(np.mean(bh) * 252), "days": int(mk.sum())}}
        for nm, fl in rules.items():
            for cost_nm, cbp in (("es_1bp", SWITCH_BP), ("spxl_taker", SPXL_BP)):
                st = rule_stream(r2, np.nan_to_num(fl, nan=0).astype(bool) if fl.dtype != bool else fl, cbp)[mk]
                row = {"sharpe": sharpe(st), "maxdd": max_dd(st), "ann_logret": float(np.mean(st) * 252),
                       "time_in": float(1 - np.mean(fl[mk])), "switches_per_yr": float(np.sum(np.abs(np.diff(fl[mk].astype(float)))) / max(mk.sum(), 1) * 252)}
                if nm == "ratio_z>1" and cost_nm == "es_1bp":
                    row["boot_vs_bh"] = boot_sharpe_diff(st, bh)
                out[f"{nm}|{cost_nm}"] = row
        h4[s] = out
    res["H-VVX-4"] = h4
    # descriptive: forward 20-day log return by ratio-z quintile (in-sample)
    d = f[segs["llm_in_sample"]].dropna(subset=["z", "fwd20", "y20"])
    q = pd.qcut(d.z, 5, labels=False)
    res["quintiles_is"] = {int(k): {"z_mean": float(g.z.mean()), "fwd20_logret": float(g.fwd20.mean()), "y20": float(g.y20.mean()),
                                    "p_dd5": float((g.fwd20 < -0.05).mean()), "n": int(len(g))} for k, g in d.groupby(q)}
    res["now"] = {k: (float(v) if pd.notna(v) else None) for k, v in f[["vix", "vvix", "vix3m", "ratio", "z", "vix_z", "ts"]].dropna(subset=["z"]).iloc[-1].items()}
    res["now"]["date"] = str(f.dropna(subset=["z"]).index[-1].date())
    (OUT / "summary.json").write_text(json.dumps(G._clean(res), indent=1, default=str))
    return res


if __name__ == "__main__":
    a = sys.argv[1:] or ["run"]
    if a[0] == "fetch":
        print(json.dumps(fetch(), indent=1))
    else:
        r = run()
        print(json.dumps({k: r[k] for k in ("rows", "first", "last", "now")}, indent=1))
