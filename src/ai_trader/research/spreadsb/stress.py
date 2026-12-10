"""SPREADSB stress map (registered SPREADSB header: `stress`, `kill rules`): where each strategy's primary rule loses,
sensitivities (costs x2 / x5, ii_miss, latency +1 / +5 bars, printed-only, quote haircut) and kill rules K1..K4.

Inputs: the ladder's out-of-sample trades of the primary rule (V0 ECM; rule E for EWY), re-costed per trade with
pairmetrics.engine.evaluate in EXPECTATION (ii_taker f = 6 %) at the realistic level. Two-group tests are HAC (NW lag 10
on trades) differences of mean net bp of leg-A notional, BH q over every test of every strategy (a ranking, not a verdict).
"""
from __future__ import annotations

import json
import math
from types import SimpleNamespace

import numpy as np
import pandas as pd

from ai_trader.research.pairmetrics import engine as G
from ai_trader.research.pairstress import core as PC
from ai_trader.research.spreads2 import core as C
from ai_trader.research.spreadsb import ladder as LD
from ai_trader.research.spreadsb import quotes as Q

OUT = LD.OUT / "stress"


def primary(sid: str) -> str:
    return "E" if sid == "EWY_KODEX200" else "V0"


# ------------------------------------------------------------------------------------------------------------ per trade
def per_trade(S, tr: np.ndarray, test: np.ndarray, scen: str | None = None, lv: str | None = None) -> dict:
    lv = lv or S.real[0]
    scen = scen or S.real[1]
    ctx = SimpleNamespace(p=S.P.p)
    ev = G.evaluate(ctx, tr[:, :5], test, lv, scen, expect=True)
    return {"tnet": ev["tnet"][0], "days": ev["days"], "net": ev["net"][0], "comps": {k: v[0] for k, v in ev["comps"].items()}}


def folds_trades(S, key: str) -> list[tuple[np.ndarray, np.ndarray]]:
    tz = np.load(LD.OUT / "trades" / f"{S.sid}.npz")
    tr = tz[key]
    if key.startswith("ho_"):
        return [(tr, S.ho_m)]
    out = []
    for k, _, te in S.folds:
        out.append((tr[tr[:, 5] == k], te))
    return out


def stream_from(S, parts: list[dict]) -> np.ndarray:
    hbar = 1.0
    days = np.concatenate([p["days"] for p in parts]) if parts else np.zeros(0, int)
    net = np.concatenate([p["net"] for p in parts]) if parts else np.zeros(0)
    if not len(days):
        return np.zeros(0)
    full = np.arange(days.min(), days.max() + 1)
    r = np.zeros(len(full))
    r[days - days.min()] = net / 1e4 / (1 + hbar)
    return r


# ------------------------------------------------------------------------------------------------------------ features
def _btc_cells(idx: pd.DatetimeIndex) -> np.ndarray:
    import polars as pl

    from ai_trader.research.frame import add_robust_vol, enrich_bars
    from ai_trader.research.regimes import label

    f = C._file("last_1h_BTCUSDT.parquet")
    h = pd.read_parquet(f).drop_duplicates("event_ts").sort_values("event_ts")
    b = pl.from_pandas(h[["event_ts", "open", "high", "low", "close", "volume", "turnover"]]).with_columns(
        (pl.col("event_ts") + pl.duration(hours=1)).alias("close_ts"))
    b = b.with_columns(pl.col("close_ts").alias("known_ts"))
    f1 = label(add_robust_vol(enrich_bars(b)), 1.0).select("close_ts", "cell").to_pandas()
    s = f1.set_index("close_ts").cell
    s.index = pd.DatetimeIndex(s.index).tz_convert("UTC") if s.index.tz is not None else pd.DatetimeIndex(s.index).tz_localize("UTC")
    pos = s.index.searchsorted(idx, side="right") - 1
    out = np.where(pos >= 0, s.to_numpy()[np.maximum(pos, 0)], None)
    out[idx < s.index[0] + pd.Timedelta(days=30)] = None
    return out


def _rolling_kappa(d: np.ndarray, w: int) -> np.ndarray:
    z1 = pd.Series(np.r_[np.nan, d[:-1]])
    dz = pd.Series(np.r_[np.nan, np.diff(d)])
    ok = z1.notna() & dz.notna()
    z1, dz = z1.where(ok), dz.where(ok)
    mz, md = z1.rolling(w, min_periods=w // 2).mean(), dz.rolling(w, min_periods=w // 2).mean()
    cov = (z1 * dz).rolling(w, min_periods=w // 2).mean() - mz * md
    var = (z1 * z1).rolling(w, min_periods=w // 2).mean() - mz * mz
    return (cov / var).shift(1).to_numpy()


def features(S) -> dict[str, np.ndarray]:
    P, p = S.P, S.P.p
    bpd = S.bpd
    idx = p.idx
    deep = "a" if p.thin == "b" else "b"
    ud = P.L.uA if deep == "a" else P.L.uB
    rd = np.r_[np.nan, np.diff(ud)]
    f = {}
    f["spread_rv"] = LD._rv1d(P, bpd)
    f["deep_rv"] = np.sqrt(pd.Series(rd ** 2).rolling(bpd, min_periods=max(1, bpd // 2)).sum()).shift(1).to_numpy()
    r24 = pd.Series(ud) - pd.Series(ud).shift(bpd)
    sd30 = r24.rolling(30 * bpd, min_periods=10 * bpd).std()
    f["trend"] = (r24.abs() / sd30).shift(1).to_numpy()
    lastf = pd.Series(np.where((p.fa != 0) | (p.fb != 0), p.fa - p.fb, np.nan)).ffill().shift(1).to_numpy()
    f["fund_abs"] = np.abs(lastf)
    f["kappa7"] = _rolling_kappa(p.d, 7 * bpd)
    bsd = pd.Series(rd).rolling(30 * bpd, min_periods=5 * bpd).std().shift(1).to_numpy()
    f["deep_jump"] = np.abs(rd) > 4 * bsd if S.freq != "d" else np.abs(rd) > 3 * bsd
    if S.freq == "5m":
        thin_sym = p.ps.a if p.thin == "a" else p.ps.b
        tv = C.klines(thin_sym).turnover.reindex(idx).fillna(0)
        f["thin_turn24"] = tv.rolling(bpd, min_periods=bpd // 2).sum().shift(1).to_numpy()
        f["thin_printed24"] = pd.Series((~P.stale_thin).astype(float)).rolling(bpd, min_periods=bpd // 2).mean().shift(1).to_numpy()
    if S.freq != "d":
        f["cell"] = _btc_cells(idx)
    return f


def session_label(ts: pd.DatetimeIndex) -> np.ndarray:
    m = ts.hour * 60 + ts.minute
    wk = ts.dayofweek >= 5
    return np.where(wk, "weekend", np.where(m < 480, "asia", np.where(m < 810, "europe", np.where(m < 1200, "us", "off"))))


def conditions(S, tr: np.ndarray, F: dict) -> dict[str, np.ndarray]:
    p = S.P.p
    I = tr[:, 0].astype(int)
    X = tr[:, 1].astype(int)
    ts = p.idx[I]
    D = {}

    def terc(x, name, hi=True, lo=False):
        v = pd.Series(x[I])
        t = PC.terciles(v)
        if hi:
            D[f"{name} top tercile"] = (t == 2).astype(float).where(t.notna()).to_numpy()
        if lo:
            D[f"{name} bottom tercile"] = (t == 0).astype(float).where(t.notna()).to_numpy()

    if "cell" in F:
        c = F["cell"][I]
        for k in ("R3", "R6", "R9", "R7", "R5"):
            D[f"v0 {k}"] = np.where(pd.isna(c), np.nan, (c == k).astype(float))
        D["v0 high-vol cells R3/R6/R9"] = np.where(pd.isna(c), np.nan, np.isin(c, ["R3", "R6", "R9"]).astype(float))
    terc(F["spread_rv"], "spread vol")
    terc(F["deep_rv"], "deep-leg vol", lo=True)
    terc(F["trend"], "deep-leg trend |24h|/sd")
    if S.freq != "d":
        ses = session_label(ts)
        for k in ("asia", "europe", "us", "off", "weekend"):
            D[f"session {k}"] = (ses == k).astype(float)
        if S.sid == "EWY_KODEX200":
            q = Q.session_of(ts)
            D["KRX open (entry)"] = (q == "krx").astype(float)
            D["NYSE open (entry)"] = (q == "nyse").astype(float)
            D["both closed (entry)"] = (q == "closed").astype(float)
    else:
        D["weekend gap ahead (Fri entry)"] = (ts.dayofweek == 4).astype(float)
    fa = pd.Series(F["fund_abs"][I])
    if fa.notna().sum() > 10 and fa.max() > 0:
        D["funding |A-B| top decile"] = (fa > fa.quantile(0.9)).astype(float).where(fa.notna()).to_numpy()
    terc(F["kappa7"], "rolling 7d kappa (slowest)")
    jump = np.array([F["deep_jump"][i + 1: x + 1].any() for i, x in zip(I, X)], float)
    D["deep-leg jump in hold"] = jump
    if "thin_turn24" in F:
        terc(F["thin_turn24"], "thin-leg 24h turnover", hi=False, lo=True)
        st = S.P.stale_thin
        D["thin leg printed at entry and exit"] = (~st[I + 1] & ~st[X]).astype(float)
        D["thin signal bar printed"] = (~st[I]).astype(float)
    if S.sid == "CRACK321":
        D["crack mixed-month window (day >= 20)"] = (ts.day >= 20).astype(float)
    if S.sid in ("CRACK321", "CRUSH"):
        D["leg move > 3 sigma in hold (roll gap proxy)"] = jump
    return D


# ------------------------------------------------------------------------------------------------------------ sensitivities
def shifted(tr: np.ndarray, L: int, n: int) -> np.ndarray:
    out = tr.copy()
    out[:, 0] = np.minimum(tr[:, 0] + L, tr[:, 4] - 3)
    out[:, 1] = np.minimum(tr[:, 1] + L, tr[:, 4] - 1)
    ok = out[:, 1] > out[:, 0] + 1
    return out[ok]


def sens(S, parts_tr: list[tuple[np.ndarray, np.ndarray]], haircut_bp: float | None) -> dict:
    out = {}
    base = [per_trade(S, tr, te) for tr, te in parts_tr]
    r0 = stream_from(S, base)
    out["base"] = C.sharpe(r0)
    for k in (2, 5):
        parts = []
        for b in base:
            c = b["comps"]
            net = c["capture"] + c["funding"] + c["delay"] + k * (c["fee"] + c["slip"] + c["adverse"])
            parts.append({"days": b["days"], "net": net})
        out[f"cost_x{k}"] = C.sharpe(stream_from(S, parts))
    if S.freq == "5m":
        out["ii_miss"] = C.sharpe(stream_from(S, [per_trade(S, tr, te, "ii_miss") for tr, te in parts_tr]))
        out["TT_all_taker"] = C.sharpe(stream_from(S, [per_trade(S, tr, te, "i", "TT") for tr, te in parts_tr]))
    for L in (1, 5):
        out[f"latency_+{L}"] = C.sharpe(stream_from(S, [per_trade(S, shifted(tr, L, len(te)), te) for tr, te in parts_tr]))
    st = S.P.stale_thin
    po = [(tr[~st[tr[:, 0].astype(int)]], te) for tr, te in parts_tr]
    out["printed_only"] = C.sharpe(stream_from(S, [per_trade(S, tr, te) for tr, te in po]))
    if haircut_bp is not None and S.freq == "5m":
        parts = []
        for (tr, te), b in zip(parts_tr, base):
            I, X = tr[:, 0].astype(int), tr[:, 1].astype(int)
            w = 1.0 if S.P.p.thin == "a" else np.abs(tr[:, 3])
            n_stale = st[I + 1].astype(float) + st[X].astype(float)
            pen = haircut_bp * w * n_stale
            dpos = np.searchsorted(b["days"], S.P.p.day[I + 1])
            net = b["net"].copy()
            np.subtract.at(net, dpos, pen)
            parts.append({"days": b["days"], "net": net})
        out["quote_haircut"] = C.sharpe(stream_from(S, parts))
        out["quote_haircut_bp"] = haircut_bp
    return out


# ------------------------------------------------------------------------------------------------------------ kill rules
def kill_rules(S, parts_tr: list[tuple[np.ndarray, np.ndarray]], F: dict) -> dict:
    p = S.P.p
    trs = np.vstack([tr for tr, _ in parts_tr]) if parts_tr else np.zeros((0, 6))
    base = [per_trade(S, tr, te) for tr, te in parts_tr]
    tn = np.concatenate([b["tnet"] for b in base]) if base else np.zeros(0)
    order = np.argsort(trs[:, 0])
    I = trs[order, 0].astype(int)
    X = trs[order, 1].astype(int)
    tno = tn[order]
    hbar = float(np.median(np.abs(trs[:, 3]))) if len(trs) else 1.0
    t_entry = p.idx[np.minimum(I + 1, len(p.idx) - 1)]
    t_exit = p.idx[X]
    train_all = S.base

    def seq(rule):
        keep = np.ones(len(I), bool)
        eq, pk, pause_until = 1.0, 1.0, None
        closed = []
        for j in range(len(I)):
            if pause_until is not None and t_entry[j] < pause_until:
                keep[j] = False
                continue
            if rule == "K2":
                prior = [tno[k] for k in closed if t_exit[k] <= t_entry[j]]
                if len(prior) >= 20 and np.mean(prior[-20:]) < 0:
                    pause_until = t_entry[j] + pd.Timedelta(days=5)
                    keep[j] = False
                    continue
            closed.append(j)
            if rule == "K1":
                eq *= 1 + tno[j] / 1e4 / (1 + hbar)
                pk = max(pk, eq)
                if 1 - eq / pk > 0.02:
                    pause_until = t_exit[j] + pd.Timedelta(days=5)
                    pk = eq
        return keep

    k3 = F["kappa7"]
    hl = np.log(2) / np.maximum(-k3, 1e-12)
    med_hl = float(np.nanmedian(hl[train_all & np.isfinite(hl) & (k3 < 0)])) if np.any(train_all & (k3 < 0)) else np.inf
    rules = {"K1": seq("K1"), "K2": seq("K2"), "K3": ~((k3[I] >= 0) | (hl[I] > 3 * med_hl))}
    thr_rv = float(np.nanpercentile(F["deep_rv"][train_all], 90))
    k4 = ~(F["deep_rv"][I] > thr_rv)
    if "thin_printed24" in F:
        thr_pr = float(np.nanpercentile(F["thin_printed24"][train_all], 10))
        k4 &= ~(F["thin_printed24"][I] < thr_pr)
    rules["K4"] = k4
    out = {}
    r0 = stream_from(S, base)
    s0 = sheet_min(r0)
    out["baseline"] = dict(s0, n=int(len(I)))
    for name, keep in rules.items():
        keep_o = np.zeros(len(trs), bool)
        keep_o[order] = keep
        parts, off = [], 0
        for tr, te in parts_tr:
            kk = keep_o[off: off + len(tr)]
            off += len(tr)
            parts.append(per_trade(S, tr[kk], te))
        s = sheet_min(stream_from(S, parts))
        out[name] = dict(s, n=int(keep.sum()), d_sharpe=s["sharpe"] - s0["sharpe"], d_maxdd=s["maxdd"] - s0["maxdd"])
    return out


def sheet_min(r: np.ndarray) -> dict:
    if not len(r):
        return {"sharpe": 0.0, "maxdd": 0.0, "cagr": 0.0}
    g = np.log1p(r)
    eq = np.exp(np.cumsum(g))
    pk = np.maximum.accumulate(np.r_[1.0, eq])[1:]
    return {"sharpe": C.sharpe(r), "maxdd": float(np.max(1 - eq / pk)), "cagr": float(eq[-1] ** (365 / len(r)) - 1)}


# ------------------------------------------------------------------------------------------------------------ scenarios
def _worst(x: pd.Series) -> dict:
    x = x.dropna()
    if not len(x):
        return {}
    i = x.abs().idxmax()
    return {"worst": float(x.loc[i]), "date": str(pd.Timestamp(i).date()), "n_days": int(len(x))}


def scenarios(S) -> dict:
    """Sample extremes vs longer history and first-order $ losses at N_A = $500 (L = 1 standalone, PAIRSTRESS units)."""
    from ai_trader.research.spreadsb import data as Dd

    p = S.P.p
    idx = p.idx
    dser = pd.Series(p.d, index=idx).dropna()
    dd = dser.groupby(dser.index.normalize()).last().diff().dropna()
    out = {"sample_days": int(len(dd)), "p95_abs_daily_dspread_bp": float(np.percentile(np.abs(dd), 95) * 1e4),
           "max_abs_daily_dspread_bp": float(np.abs(dd).max() * 1e4), "worst_dspread_day": str(dd.abs().idxmax().date())}
    for leg, u in (("A", S.P.L.uA), ("B", S.P.L.uB)):
        us = pd.Series(u, index=idx).dropna()
        r = us.groupby(us.index.normalize()).last().diff()
        out[f"leg{leg}_sample"] = _worst(r)
    NA = 500.0
    loss = {"one_leg_10pct_gap_hedge_broken": NA * 0.10, "spread_5x_p95_daily": NA * 5 * out["p95_abs_daily_dspread_bp"] / 1e4,
            "worst_sample_spread_day": NA * out["max_abs_daily_dspread_bp"] / 1e4}
    hist = {}
    if S.sid == "EWY_KODEX200":
        for tk in ("EWY", "KRW_X", "069500.KS"):
            f = Dd.RAW / f"yfd_{tk}.parquet"
            if f.is_file():
                x = pd.read_parquet(f).set_index("date").close
                hist[tk] = _worst(np.log(x).diff())
        f1, f2 = Dd.RAW / "yfd_EWY.parquet", Dd.RAW / "yfd_069500.KS.parquet"
        fx = Dd.RAW / "yfd_KRW_X.parquet"
        if f1.is_file() and f2.is_file() and fx.is_file():
            e = np.log(pd.read_parquet(f1).set_index("date").close)
            k = np.log(pd.read_parquet(f2).set_index("date").close) - np.log(pd.read_parquet(fx).set_index("date").close)
            j = pd.concat([e, k.shift(-1)], axis=1).dropna()  # EWY close t vs KODEX (USD) close t+1 (asynchronous)
            hist["EWY_vs_next_KODEX_usd"] = _worst((j.iloc[:, 0] - j.iloc[:, 1]).diff())
            loss["historical_worst_async_day"] = NA * abs(hist["EWY_vs_next_KODEX_usd"].get("worst", 0.0))
        loss["historical_worst_EWY_day_hedge_stale"] = NA * abs(hist.get("EWY", {}).get("worst", 0.0))
    if S.sid == "GLD_XAU":
        try:
            g = pd.read_parquet(C.ROOT / "data" / "research" / "pairstress" / "raw" / "gold_1d.parquet").close
            hist["GC=F"] = _worst(np.log(g).diff())
            loss["historical_worst_gold_day_hedge_stale"] = NA * abs(hist["GC=F"]["worst"])
        except (OSError, KeyError):
            pass
    if S.freq == "5m" or S.sid == "GLD_XAU":
        loss["funding_2pct_8h_one_settlement"] = NA * 0.02
        loss["funding_2pct_8h_held_24h"] = NA * 0.06
    out["history"] = hist
    out["loss_usd_at_NA_500"] = loss
    return out


# ------------------------------------------------------------------------------------------------------------ run
def run(sids: list[str], haircuts: dict | None = None) -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    haircuts = haircuts or {}
    res, tests = {}, []
    for sid in sids:
        S = LD.build(sid)
        F = features(S)
        key = f"cv_{primary(sid)}"
        parts = folds_trades(S, key)
        r = {"sid": sid, "segment": "llm_in_sample K-fold" if S.long else "exploratory K-fold"}
        allt = np.vstack([tr for tr, _ in parts]) if parts else np.zeros((0, 6))
        tn = np.concatenate([per_trade(S, tr, te)["tnet"] for tr, te in parts]) if parts else np.zeros(0)
        r["n_trades"] = int(len(tn))
        r["mean_bp"] = float(np.mean(tn)) if len(tn) else None
        D = conditions(S, allt, F) if len(allt) else {}
        rows = []
        for name, d in D.items():
            h = PC.hac_diff(tn, d, 10)
            rows.append(dict(h, condition=name, sid=sid))
        r["conditions"] = rows
        tests += rows
        r["sens"] = sens(S, parts, haircuts.get(sid))
        r["kill"] = kill_rules(S, parts, F)
        r["scenarios"] = scenarios(S)
        if S.long:
            hp = folds_trades(S, f"ho_{primary(sid)}")
            r["sens_holdout"] = sens(S, hp, haircuts.get(sid))
            r["kill_holdout"] = kill_rules(S, hp, F)
        res[sid] = r
        print(sid, "trades", r["n_trades"], "sens", {k: round(v, 2) for k, v in r["sens"].items() if isinstance(v, float)}, flush=True)
    q = PC.bh([t["p"] for t in tests])
    for t, qq in zip(tests, q):
        t["q"] = qq
    (OUT / "stress.json").write_text(json.dumps(res, indent=1, default=_js), encoding="utf-8")
    return res


def _js(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o) if np.isfinite(o) else None
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, float) and not math.isfinite(o):
        return None
    return str(o)


if __name__ == "__main__":
    import sys

    qj = json.loads((Q.OUT / "quotes.json").read_text(encoding="utf-8")) if (Q.OUT / "quotes.json").is_file() else {}
    hc = {pid: d.get("stale_haircut_bp") for pid, d in qj.get("pairs", {}).items()}
    run(sys.argv[1:] or list(LD.STRATS), hc)
