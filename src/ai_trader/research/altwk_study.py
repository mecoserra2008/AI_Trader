"""ALTWK study: weekend alt-perp skew / explosiveness by age, attention, FDV overhang and trend; four scanned strategies.

    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.altwk_study build      per-symbol KPIs -> data/research/altwk/panel/
    ... desc        descriptive tables + H-ALTWK-1..9 (two-way clustered)        -> data/research/altwk/desc.json
    ... strat       S1..S4 at 1x / 2x costs, DSR, PBO                              -> data/research/altwk/strat.json
    ... record      verdicts -> research/hypotheses_results.jsonl (once)

Registration: research/hypotheses_pending/ALTWK.yaml (written before anything here was run). Heavy steps via
scripts/ops/governor.py run --mb 1500.
"""

from __future__ import annotations

import argparse
import json
import math
from datetime import UTC, date, datetime
from pathlib import Path

import numpy as np
import polars as pl

from ai_trader.research import altwk_core as C
from ai_trader.research import altwk_data as D

PANEL = D.OUT / "panel"
FIRST_W, LAST_W = date(2025, 1, 3), date(2026, 12, 11)
FIRST_V, LAST_V = date(2024, 12, 31), date(2026, 12, 15)
TW_COLS = ("age_d", "turn24", "surge", "nz96", "sigma15", "sigma_d", "trend", "brk", "dd7", "r24", "max1h24", "amihud", "fund", "doi")


# ====================================================================== build


def _cg_tables() -> tuple[dict, dict]:
    mp = json.loads((D.CG / "map.json").read_text(encoding="utf-8")) if (D.CG / "map.json").exists() else {}
    hist = {}
    for s, v in mp.items():
        p = D.CG / "hist" / f"{v['cg_id']}.parquet"
        if p.exists():
            h = pl.read_parquet(p).filter((pl.col("mcap") > 0) & (pl.col("price") > 0)).sort("ts")
            if h.height:
                hist[s] = h
    return mp, hist


def _validate_cg(f: pl.DataFrame, h: pl.DataFrame, mult: float) -> float | None:
    """Median |log(cg price x mult / bybit close)| on common 00:00 UTC stamps; None if no overlap."""
    j = h.select(pl.col("ts").alias("close_ms"), (pl.col("price") * mult).alias("pcg")).join(f.select("close_ms", "close"), on="close_ms")
    if j.height < 5:
        return None
    return float((j["pcg"] / j["close"]).log().abs().median())


def _supply(f: pl.DataFrame, s_ms: np.ndarray, close_s: np.ndarray, h: pl.DataFrame | None, mult: float, cap: float | None) -> dict:
    """mcap, circ, ovh at window starts; PIT when CoinGecko has a value stamped <= s - 1 day, else backfilled (flag)."""
    n = len(s_ms)
    mcap, circ, pit = np.full(n, np.nan), np.full(n, np.nan), np.zeros(n, dtype=bool)
    if h is not None and h.height:
        ts, mc, pr = h["ts"].to_numpy(), h["mcap"].to_numpy(), h["price"].to_numpy()
        idx = np.searchsorted(ts, s_ms - C.DAY, side="right") - 1
        ok = idx >= 0
        mcap[ok], circ[ok], pit[ok] = mc[idx[ok]], mc[idx[ok]] / pr[idx[ok]], True
        circ0 = mc[0] / pr[0]
        nb = ~ok
        circ[nb] = circ0
        mcap[nb] = circ0 * close_s[nb] / mult
    ovh = np.full(n, np.nan)
    if cap is not None and cap > 0:
        ok = np.isfinite(circ) & (circ > 0)
        ovh[ok] = np.log(np.maximum(cap / circ[ok], 1.0))
    return {"mcap": mcap, "circ": circ, "ovh": ovh, "mcap_pit": pit}


def _cum_funding(fu: pl.DataFrame | None) -> tuple[np.ndarray, np.ndarray]:
    if fu is None or fu.height == 0:
        return np.array([0], dtype=np.int64), np.array([0.0])
    fu = fu.sort("ts")
    return fu["ts"].to_numpy(), np.cumsum(fu["rate"].to_numpy())


def _fsum(fts: np.ndarray, fcs: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Sum of funding rates settled in (a, b]."""
    ia = np.searchsorted(fts, a, side="right") - 1
    ib = np.searchsorted(fts, b, side="right") - 1
    ca = np.where(ia >= 0, fcs[np.maximum(ia, 0)], 0.0)
    cb = np.where(ib >= 0, fcs[np.maximum(ib, 0)], 0.0)
    return cb - ca


def _bar_rows(f: pl.DataFrame, wins: list[C.Window], fu: pl.DataFrame | None, sym: str, scale: int = 1) -> pl.DataFrame | None:
    """Weekend bar rows (every bar) with precomputed fill / 4h-exit / window-end prices and funding; weekday rows every 4h."""
    cm = f["close_ms"].to_numpy()
    close = f["close"].to_numpy()
    lc = np.log(close)
    n = len(cm)
    fts, fcs = _cum_funding(fu)
    parts = []
    for w in wins:
        i0 = np.searchsorted(cm, w.s_ms)
        iE = np.searchsorted(cm, w.e_ms, side="right") - 1
        if i0 >= n or iE <= i0 or cm[i0] != w.s_ms:
            continue
        ii = np.arange(i0, iE + 1) if w.kind == "W" else np.arange(i0, iE + 1, 16 * scale)
        ifill = np.minimum(ii + 1, iE)
        iex4 = np.minimum(ifill + C.HOLD_BARS * scale, iE)
        extra = {}
        for hb in (8, 32):                   # ALTWK_b grid holds (2h / 8h)
            ix = np.minimum(ifill + hb * scale, iE)
            extra.update({f"g{hb}": close[ix] / close[ifill] - 1.0, f"f{hb}": _fsum(fts, fcs, cm[ifill], cm[ix]), f"x{hb}_ms": cm[ix]})
        fr = {f"fr{hh}": np.where(ii + hh * scale < n, lc[np.minimum(ii + hh * scale, n - 1)] - lc[ii], np.nan) for hh in (1, 4, 16)}
        d = {"wid": [w.wid] * len(ii), "kind": [w.kind] * len(ii), "close_ms": cm[ii], "bar": (ii - i0).astype(np.int16),
             "frE": lc[iE] - lc[ii], **fr,
             "g4": close[iex4] / close[ifill] - 1.0, "gE": close[iE] / close[ifill] - 1.0,
             "f4": _fsum(fts, fcs, cm[ifill], cm[iex4]), "fE": _fsum(fts, fcs, cm[ifill], cm[iE]),
             "fill_ms": cm[ifill], "exit4_ms": cm[iex4], "e_ms": np.full(len(ii), cm[iE]), **extra}
        parts.append(pl.DataFrame(d).with_columns(pl.lit(sym).alias("symbol")).join(
            f.select(["close_ms", "close", "age_d", "turn24", "surge", "nz96", "sigma15", "sigma_d", "trend", "brk", "max1h24", "r24"]),
            on="close_ms", how="left"))
    if not parts:
        return None
    return pl.concat(parts).with_columns([pl.col(c).cast(pl.Float32) for c in (
        "frE", "fr1", "fr4", "fr16", "g4", "gE", "f4", "fE", "g8", "f8", "g32", "f32", "age_d", "turn24", "surge", "nz96", "sigma15",
        "sigma_d", "trend", "max1h24", "r24")])


def build_symbol(sym: str, meta: dict, wins: list[C.Window], mp: dict, hist: dict, snap_cap: dict) -> tuple[list[dict], pl.DataFrame | None, dict]:
    p = D.RAW / "k15" / f"{sym}.parquet"
    if not p.exists():
        return [], None, {"sym": sym, "status": "no_klines"}
    k = pl.read_parquet(p)
    if k.height < 4 * C.BARS_D:
        return [], None, {"sym": sym, "status": "short", "n": k.height}
    fp, op = D.RAW / "funding" / f"{sym}.parquet", D.RAW / "oi" / f"{sym}.parquet"
    fu = pl.read_parquet(fp) if fp.exists() else None
    oi = pl.read_parquet(op) if op.exists() else None
    f = C.features(C.regrid(k), meta["launch_ms"], fu, oi)
    cm = f["close_ms"].to_numpy()
    close = f["close"].to_numpy()
    info = {"sym": sym, "status": "ok", "n": f.height}
    # CoinGecko mapping validated against Bybit prices
    m = mp.get(sym)
    h = hist.get(sym)
    if m is not None and h is not None:
        err = _validate_cg(f, h, m["mult"])
        info["cg_err"] = err
        if err is None or err > 0.10:
            h = None
    else:
        h = None
    cap = None
    if m is not None and h is not None:
        cap = m.get("max") or m.get("total")
    info["cg_ok"] = h is not None
    # ---- token-window rows
    rows = []
    starts = np.array([w.s_ms for w in wins], dtype=np.int64)
    i_s = np.searchsorted(cm, starts)
    have = (i_s < len(cm)) & (cm[np.minimum(i_s, len(cm) - 1)] == starts)
    sup = _supply(f, starts, np.where(have, close[np.minimum(i_s, len(cm) - 1)], np.nan), h, (m or {}).get("mult", 1.0), cap)
    sel = np.where(have)[0]
    base = dict(zip(sel.tolist(), f.select(["close_ms", *TW_COLS, "oi"])[i_s[sel].tolist()].to_dicts())) if len(sel) else {}
    for j, w in enumerate(wins):
        if not have[j]:
            continue
        o = C.window_outcome(f, w)
        if o is None:
            continue
        r = dict(base[j])
        r.update(o)
        r.update({"symbol": sym, "wid": w.wid, "kind": w.kind, "s_ms": w.s_ms, "segment": w.segment, "status": meta["status"],
                  "type": meta["type"], "mcap": sup["mcap"][j], "circ": sup["circ"][j], "ovh": sup["ovh"][j], "mcap_pit": bool(sup["mcap_pit"][j])})
        rows.append(r)
    bars = _bar_rows(f, wins, fu, sym)
    if bars is not None:
        bars = bars.filter(C.eligible(pl.DataFrame(), C.MIN_TURN_DESC))
    return rows, bars, info


def build() -> dict:
    PANEL.mkdir(parents=True, exist_ok=True)
    (PANEL / "bars").mkdir(exist_ok=True)
    u = D.universe()["symbols"]
    D.refuse_spy(list(u))
    mp, hist = _cg_tables()
    wins = C.windows(FIRST_W, LAST_W, "W") + C.windows(FIRST_V, LAST_V, "V")
    allrows, infos, grid4 = [], [], []
    for n, (sym, meta) in enumerate(sorted(u.items())):
        if sym in C.EXCLUDE_ALT:
            continue
        rows, bars, info = build_symbol(sym, meta, wins, mp, hist, {})
        infos.append(info)
        if rows:
            allrows.append(pl.DataFrame(rows, infer_schema_length=None))
        if bars is not None and bars.height:
            bars.write_parquet(PANEL / "bars" / f"{sym}.parquet")
            grid4.append(bars.filter(pl.col("bar") % 16 == 0).select("kind", "close_ms", "age_d", "fr1", "fr4", "fr16"))
        if n % 50 == 0:
            print(f"{datetime.now(UTC):%H:%M:%S} {n}/{len(u)} symbols with rows {len(allrows)}", flush=True)
    pl.concat(grid4).write_parquet(PANEL / "bars4h.parquet")
    del grid4
    tw = pl.concat(allrows, how="diagonal_relaxed")
    tw.write_parquet(PANEL / "tw.parquet")
    (PANEL / "build_info.json").write_text(json.dumps(infos, default=float), encoding="utf-8")
    return {"tw_rows": tw.height, "symbols": len(infos), "cg_ok": sum(bool(i.get("cg_ok")) for i in infos)}


# ====================================================================== inference helpers


def _codes(x) -> np.ndarray:
    return np.unique(np.asarray(x), return_inverse=True)[1]


def ols2(y: np.ndarray, X: np.ndarray, g1, g2, names: list[str]) -> dict:
    """OLS with two-way clustered covariance (Cameron-Gelbach-Miller: V1 + V2 - V12)."""
    import statsmodels.api as sm

    m = np.isfinite(y) & np.all(np.isfinite(X), axis=1)
    y, X = y[m], X[m]
    a, b = _codes(np.asarray(g1)[m]), _codes(np.asarray(g2)[m])
    res = sm.OLS(y, X).fit(cov_type="cluster", cov_kwds={"groups": np.column_stack([a, b])})
    return {"n": int(m.sum()), "n_g1": int(a.max() + 1), "n_g2": int(b.max() + 1), "coef": dict(zip(names, map(float, res.params))),
            "se": dict(zip(names, map(float, res.bse))), "t": dict(zip(names, map(float, res.tvalues))), "cov": res.cov_params().tolist(),
            "names": names}


def one_sided(t: float, df: int | None = None, sign: int = 1) -> float:
    from scipy.stats import norm

    return float(1 - norm.cdf(sign * t))


def holm(ps: dict[str, float]) -> dict[str, float]:
    items = sorted(ps.items(), key=lambda kv: kv[1])
    m, out, run = len(items), {}, 0.0
    for i, (k, p) in enumerate(items):
        run = max(run, min(1.0, (m - i) * p))
        out[k] = run
    return out


def skew(x: np.ndarray) -> float:
    x = x[np.isfinite(x)]
    if len(x) < 10:
        return float("nan")
    d = x - x.mean()
    return float(np.mean(d ** 3) / np.mean(d ** 2) ** 1.5)


def dist(x: np.ndarray) -> dict:
    x = x[np.isfinite(x)]
    if len(x) < 30:
        return {"n": int(len(x))}
    q = np.quantile(x, [0.01, 0.1, 0.5, 0.9, 0.99])
    return {"n": int(len(x)), "mean_bp": float(x.mean() * 1e4), "sd_bp": float(x.std() * 1e4), "skew": skew(x),
            "q01_bp": float(q[0] * 1e4), "q99_bp": float(q[4] * 1e4), "kelly_skew": float((q[3] + q[1] - 2 * q[2]) / max(q[3] - q[1], 1e-12)),
            "p_up5": float((x > math.log(1.05)).mean()), "p_dn5": float((x < math.log(0.95)).mean()),
            "p_up10": float((x > math.log(1.10)).mean()), "p_dn10": float((x < math.log(0.90)).mean())}


# ====================================================================== descriptive + H-ALTWK-1..9


def load_tw() -> pl.DataFrame:
    tw = pl.read_parquet(PANEL / "tw.parquet")
    tw = tw.filter((pl.col("age_d") >= C.MIN_AGE_D) & (pl.col("turn24") >= C.MIN_TURN_DESC) & (pl.col("nz96") >= C.MIN_NZ)
                   & pl.col("sigma15").is_not_null() & pl.col("rsk").is_finite())
    tw = tw.with_columns(
        grp=pl.when(pl.col("age_d") < C.NEW_D).then(pl.lit("NEW")).when(pl.col("age_d") < C.OLD_D).then(pl.lit("MID")).otherwise(pl.lit("OLD")),
        att=(pl.col("turn24") / pl.col("mcap")).log())
    # cross-sectional scores within each window (rank-gauss), trend terciles
    out = []
    for _, g in tw.group_by(["kind", "wid"], maintain_order=True):
        za = C.rank_gauss(g["att"].to_numpy().astype(float))
        zo = C.rank_gauss(g["ovh"].to_numpy().astype(float))
        zs = C.rank_gauss(g["surge"].to_numpy().astype(float))
        tr = g["trend"].to_numpy().astype(float)
        q1, q2 = np.nanquantile(tr, [1 / 3, 2 / 3]) if np.isfinite(tr).sum() >= 3 else (np.nan, np.nan)
        terc = np.where(tr >= q2, "UP", np.where(tr <= q1, "DOWN", "FLAT"))
        extra = {f"z_{c}": pl.Series(C.rank_gauss(g[c].cast(pl.Float64).to_numpy())) for c in ("doi", "amihud", "dd7", "fund", "turn24")}
        out.append(g.with_columns(z_att=pl.Series(za), z_ovh=pl.Series(zo), z_surge=pl.Series(zs), terc=pl.Series(terc), **extra))
    return pl.concat(out)


def hyp_tests(tw: pl.DataFrame, seg: str) -> dict:
    res = {}
    W = tw.filter((pl.col("kind") == "W") & (pl.col("segment") == seg))

    def X_age(d: pl.DataFrame, extra: list[np.ndarray] = (), names: list[str] = ()) -> tuple[np.ndarray, list[str]]:
        g = d["grp"].to_numpy()
        cols = [np.ones(d.height), (g == "NEW").astype(float), (g == "MID").astype(float), *extra]
        return np.column_stack(cols), ["const", "NEW", "MID", *names]

    def put(hid: str, r: dict, term: str, sign: int = 1) -> None:
        t = r["t"][term] * sign
        res[hid] = {"term": term, "coef": r["coef"][term], "t": r["t"][term], "p_one": one_sided(t), "n": r["n"], "n_win": r["n_g1"], "n_tok": r["n_g2"]}

    X, nm = X_age(W)
    put("H-ALTWK-1", ols2(W["rsk"].to_numpy(), X, W["wid"], W["symbol"], nm), "NEW")
    put("H-ALTWK-2", ols2(W["expl_up"].to_numpy(), X, W["wid"], W["symbol"], nm), "NEW")
    za = W["z_att"].to_numpy().astype(float)
    X, nm = X_age(W, [za], ["z_att"])
    put("H-ALTWK-3", ols2(W["rsk"].to_numpy(), X, W["wid"], W["symbol"], nm), "z_att")
    put("H-ALTWK-4", ols2(W["expl_up"].to_numpy(), X, W["wid"], W["symbol"], nm), "z_att")
    zo = W["z_ovh"].to_numpy().astype(float)
    X, nm = X_age(W, [za, zo, za * zo], ["z_att", "z_ovh", "att_x_ovh"])
    put("H-ALTWK-5", ols2(W["expl_up"].to_numpy(), X, W["wid"], W["symbol"], nm), "att_x_ovh")
    O = W.filter(pl.col("grp") == "OLD")
    r6 = ols2(O["vr"].to_numpy() - 1.0, np.ones((O.height, 1)), O["wid"], O["symbol"], ["const"])
    put("H-ALTWK-6", r6, "const", sign=-1)
    res["H-ALTWK-6"]["mean_vr"] = float(np.nanmean(O["vr"].to_numpy()))
    UD = W.filter(pl.col("terc").is_in(["UP", "DOWN"]))
    up = (UD["terc"] == "UP").to_numpy().astype(float)
    r7 = ols2(UD["rsk"].to_numpy(), np.column_stack([up, 1 - up]), UD["wid"], UD["symbol"], ["UP", "DOWN"])
    cv = np.array(r7["cov"])
    est = r7["coef"]["UP"] + r7["coef"]["DOWN"]
    se = math.sqrt(max(cv[0, 0] + cv[1, 1] + 2 * cv[0, 1], 1e-18))
    res["H-ALTWK-7"] = {"term": "UP+DOWN", "coef": est, "t": est / se, "p_one": one_sided(est / se), "n": r7["n"],
                        "rsk_up": r7["coef"]["UP"], "rsk_down": r7["coef"]["DOWN"], "n_win": r7["n_g1"], "n_tok": r7["n_g2"]}
    y8 = np.where(up == 1, UD["expl_up"].to_numpy(), UD["expl_dn"].to_numpy())
    r8 = ols2(y8, np.column_stack([np.ones(UD.height), up]), UD["wid"], UD["symbol"], ["const", "UP"])
    put("H-ALTWK-8", r8, "UP")
    res["H-ALTWK-8"].update({"p_dn_given_down": r8["coef"]["const"], "p_up_given_up": r8["coef"]["const"] + r8["coef"]["UP"]})
    B = tw.filter(pl.col("segment") == seg)
    g = B["grp"].to_numpy()
    wk = (B["kind"] == "W").to_numpy().astype(float)
    new, mid = (g == "NEW").astype(float), (g == "MID").astype(float)
    r9 = ols2(B["rsk"].to_numpy(), np.column_stack([np.ones(B.height), new, mid, wk, new * wk, mid * wk]),
              (B["kind"] + ":" + B["wid"]).to_numpy(), B["symbol"], ["const", "NEW", "MID", "WKND", "NEWxW", "MIDxW"])
    put("H-ALTWK-9", r9, "NEWxW")
    return res


def desc_tables(tw: pl.DataFrame) -> dict:
    out: dict = {}
    for seg in ("llm_in_sample", "clean_holdout"):
        S = tw.filter(pl.col("segment") == seg)
        tab = []
        for kind in ("W", "V"):
            for by in ("grp", "terc"):
                for key, g in S.filter(pl.col("kind") == kind).group_by(by):
                    tab.append({"kind": kind, "by": by, "bucket": key[0], "n": g.height, "rsk_mean": float(g["rsk"].mean()),
                                "rsk_median": float(g["rsk"].median()), "rW": dist(g["rW"].to_numpy()), "mfe_med": float(g["mfe"].median()),
                                "mae_med": float(g["mae"].median()), "p_expl_up": float(g["expl_up"].mean()), "p_expl_dn": float(g["expl_dn"].mean()),
                                "p_up20": float(g["expl_up_raw"].mean()), "p_dn20": float(g["expl_dn_raw"].mean()), "vr_mean": float(g["vr"].mean()),
                                "sig_w_med": float(g["sig_w"].median())})
            Wk = S.filter(pl.col("kind") == kind)
            for var in ("z_att", "z_ovh", "z_surge", "z_doi", "z_amihud", "z_dd7", "z_fund", "z_turn24"):
                v = Wk[var].to_numpy().astype(float)
                qb = np.digitize(v, [-0.8416, -0.2533, 0.2533, 0.8416])
                for b in range(5):
                    m = (qb == b) & np.isfinite(v)
                    if m.sum() < 30:
                        continue
                    g = Wk.filter(pl.Series(m))
                    tab.append({"kind": kind, "by": var, "bucket": f"Q{b + 1}", "n": g.height, "rsk_mean": float(g["rsk"].mean()),
                                "rsk_median": float(g["rsk"].median()), "rW": dist(g["rW"].to_numpy()), "p_expl_up": float(g["expl_up"].mean()),
                                "p_expl_dn": float(g["expl_dn"].mean()), "p_up20": float(g["expl_up_raw"].mean()), "p_dn20": float(g["expl_dn_raw"].mean()),
                                "vr_mean": float(g["vr"].mean())})
        out[seg] = tab
    return out


def bar_tables() -> dict:
    """Forward 15m / 1h / 4h log-return distributions on the 4h grid (bar % 16 == 0), weekend vs weekday, by age group; Sat/Sun UTC."""
    d = pl.read_parquet(PANEL / "bars4h.parquet")
    d = d.with_columns(seg=pl.when(pl.col("close_ms") >= C.CUTOFF_MS).then(pl.lit("clean_holdout")).otherwise(pl.lit("llm_in_sample")),
                       grp=pl.when(pl.col("age_d") < C.NEW_D).then(pl.lit("NEW")).when(pl.col("age_d") < C.OLD_D).then(pl.lit("MID")).otherwise(pl.lit("OLD")),
                       dow=pl.from_epoch(pl.col("close_ms"), time_unit="ms").dt.weekday())
    out = []
    for (seg, kind, grp), g in d.group_by(["seg", "kind", "grp"]):
        out.append({"seg": seg, "kind": kind, "grp": grp, **{h: dist(g[h].to_numpy().astype(float)) for h in ("fr1", "fr4", "fr16")}})
    for (seg, dow), g in d.filter(pl.col("kind") == "W").group_by(["seg", "dow"]):
        out.append({"seg": seg, "kind": "W_utc_day", "grp": {6: "Sat", 7: "Sun", 5: "Fri", 1: "Mon"}.get(dow, str(dow)),
                    **{h: dist(g[h].to_numpy().astype(float)) for h in ("fr16",)}})
    return {"rows": out}


def desc() -> dict:
    tw = load_tw()
    tests = {seg: hyp_tests(tw, seg) for seg in ("llm_in_sample", "clean_holdout")}
    ins = tests["llm_in_sample"]
    hp = holm({k: v["p_one"] for k, v in ins.items()})
    for k in ins:
        ins[k]["p_holm"] = hp[k]
    cov = {}
    for seg in ("llm_in_sample", "clean_holdout"):
        S = tw.filter((pl.col("segment") == seg) & (pl.col("kind") == "W"))
        cov[seg] = {"token_weekends": S.height, "weekends": S["wid"].n_unique(), "tokens": S["symbol"].n_unique(),
                    "delisted_tokens": S.filter(pl.col("status") != "Trading")["symbol"].n_unique(),
                    "innovation_tokens": S.filter(pl.col("type") == "innovation")["symbol"].n_unique(),
                    "by_grp": dict(S.group_by("grp").len().iter_rows()), "with_mcap": int(S["mcap"].is_not_null().sum() - S["mcap"].is_nan().sum()),
                    "mcap_pit": int(S["mcap_pit"].sum()), "with_ovh": int(S["ovh"].is_finite().sum())}
    struct = []
    for (seg, kind, grp), g in tw.group_by(["segment", "kind", "grp"]):
        for tag, col in (("up", "expl_up"), ("dn", "expl_dn")):
            e = g.filter(pl.col(col) == 1.0)
            if e.height < 10:
                continue
            ext = e["mfe"] if tag == "up" else e["mae"]
            struct.append({"seg": seg, "kind": kind, "grp": grp, "event": tag, "n": e.height, "share": e.height / g.height,
                           "ext_med": float(ext.median()), "rW_med": float(e["rW"].median()),
                           "keep_med": float((e["rW"] / ext).median()), "p_reverse": float(((e["rW"] * ext) < 0).mean()),
                           "rsk_med": float(e["rsk"].median())})
    out = {"as_of": datetime.now(UTC).isoformat(), "coverage": cov, "tests": tests, "tables": desc_tables(tw), "bars": bar_tables(),
           "structure": struct}
    (D.OUT / "desc.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    return out


# ====================================================================== strategies


def _cost_model(mult: float = 1.0) -> C.CostModel:
    snaps = sorted(D.OUT.glob("tickers_*.json"))
    t = json.loads(snaps[0].read_text(encoding="utf-8"))["list"]
    cm = C.fit_cost_model(t, set(D.universe()["symbols"]))
    return C.CostModel(cm.a, cm.b, mult)


def load_signals(src=None, scale: int = 1, grid: bool = False) -> pl.DataFrame:
    cols = ["symbol", "wid", "kind", "bar", "close_ms", "fill_ms", "exit4_ms", "e_ms", "g4", "gE", "f4", "fE", "age_d", "turn24",
            "surge", "nz96", "sigma15", "sigma_d", "trend", "brk", "max1h24"]
    if grid:
        cols += ["g8", "f8", "x8_ms", "g32", "f32", "x32_ms", "r24"]
    # only rows any book can act on: event triggers (loosest grid threshold), the window start and the 4h block starts
    thr = math.log(2.0) if grid else C.SURGE_MIN
    ev = (pl.col("surge") >= thr) & (pl.col("trend") > 0)
    if not grid:
        ev = ev & (pl.col("brk") == 1)
    need = ev | (pl.col("bar") % (16 * scale) == 0)
    return ((pl.scan_parquet(str(PANEL / "bars" / "*.parquet")) if src is None else src)
            .filter((pl.col("kind") == "W") & C.eligible(pl.DataFrame(), C.MIN_TURN_STRAT) & need)
            .select(cols).collect(engine="streaming"))


def simulate(sig: pl.DataFrame, cm: C.CostModel, scale: int = 1) -> pl.DataFrame:
    """Trades of S1..S4 (one row per trade): USD gross, cost, funding, net; Q = $300 per name."""
    sig = sig.with_columns(cost_side=pl.Series(cm.per_side(sig["turn24"].to_numpy().astype(float), sig["sigma_d"].to_numpy().astype(float))))
    trades = []
    for (wid,), g in sig.group_by(["wid"], maintain_order=True):
        g = g.sort(["bar", "surge"], descending=[False, True])
        e_ms = int(g["e_ms"].max())
        # S1 / S2
        trig = g.filter((pl.col("surge") >= C.SURGE_MIN) & (pl.col("brk") == 1) & (pl.col("trend") > 0) & (pl.col("fill_ms") < pl.col("e_ms")))
        for book, new_only in (("S1", False), ("S2", True)):
            t = trig.filter(pl.col("age_d") < C.NEW_D) if new_only else trig
            open_: dict[str, int] = {}
            for r in t.iter_rows(named=True):
                cm_ = r["close_ms"]
                open_ = {s: x for s, x in open_.items() if x > cm_}
                if r["symbol"] in open_ or len(open_) >= C.MAX_POS:
                    continue
                open_[r["symbol"]] = r["exit4_ms"]
                trades.append({"book": book, "wid": wid, "symbol": r["symbol"], "side": 1, "signal_ms": cm_, "gross": r["g4"],
                               "cost": 2 * r["cost_side"], "fund": r["f4"]})
        # S3: at s, short the 5 largest max1h24
        s0 = g.filter(pl.col("bar") == 0)
        for r in s0.filter(pl.col("max1h24").is_not_null()).sort("max1h24", descending=True).head(5).iter_rows(named=True):
            trades.append({"book": "S3", "wid": wid, "symbol": r["symbol"], "side": -1, "signal_ms": r["close_ms"], "gross": -r["gE"],
                           "cost": 2 * r["cost_side"], "fund": -r["fE"]})
        # S4: every 16 bars, long top 3 / short bottom 3 by rank-gauss(surge) + rank-gauss(trend); costs on changes only
        prev: set = set()
        blocks = sorted(b for b in g["bar"].unique().to_list() if b % (16 * scale) == 0 and b < 192 * scale)
        legs_by_block = []
        for b in blocks:
            q = g.filter((pl.col("bar") == b) & pl.col("surge").is_not_null() & pl.col("trend").is_not_null())
            if q.height < 6:
                legs_by_block.append({})
                continue
            sc = C.rank_gauss(q["surge"].to_numpy().astype(float)) + C.rank_gauss(q["trend"].to_numpy().astype(float))
            q = q.with_columns(score=pl.Series(sc)).sort("score", descending=True)
            rows = q.to_dicts()
            legs = {(r["symbol"], 1): r for r in rows[:3]}
            legs.update({(r["symbol"], -1): r for r in rows[-3:]})
            legs_by_block.append(legs)
        for j, legs in enumerate(legs_by_block):
            nxt = legs_by_block[j + 1] if j + 1 < len(legs_by_block) else {}
            for key, r in legs.items():
                c_in = 0.0 if key in prev else r["cost_side"]
                c_out = 0.0 if key in nxt else r["cost_side"]
                trades.append({"book": "S4", "wid": wid, "symbol": key[0], "side": key[1], "signal_ms": r["close_ms"],
                               "gross": key[1] * r["g4"], "cost": c_in + c_out, "fund": key[1] * r["f4"]})
            prev = set(legs)
        del e_ms
    t = pl.DataFrame(trades)
    return t.with_columns(gross_usd=C.Q_USD * pl.col("gross"), cost_usd=C.Q_USD * pl.col("cost"), fund_usd=-C.Q_USD * pl.col("fund"),
                          net_usd=C.Q_USD * (pl.col("gross") - pl.col("cost") - pl.col("fund")))


def nw_t(x: np.ndarray, lag: int = 1) -> float:
    x = np.asarray(x, float)
    n = len(x)
    if n < 5:
        return float("nan")
    d = x - x.mean()
    v = d @ d / n
    for k in range(1, lag + 1):
        v += 2 * (1 - k / (lag + 1)) * (d[k:] @ d[:-k]) / n
    return float(x.mean() / math.sqrt(max(v, 1e-18) / n))


def book_stats(wk: np.ndarray) -> dict:
    wk = np.asarray(wk, float)
    if len(wk) < 3:
        return {"n_weekends": int(len(wk))}
    cum = np.cumsum(wk)
    dd = float(np.min(cum - np.maximum.accumulate(np.r_[0.0, cum])[1:]))
    sd = wk.std(ddof=1)
    t = nw_t(wk, 1)
    return {"n_weekends": int(len(wk)), "mean_usd": float(wk.mean()), "sd_usd": float(sd), "sharpe_ann": float(wk.mean() / sd * math.sqrt(52)) if sd > 0 else float("nan"),
            "t_nw1": t, "p_one": one_sided(t), "total_usd": float(wk.sum()), "maxdd_usd": dd, "hit": float((wk > 0).mean())}


def strat() -> dict:
    from ai_trader.research.econ_gate import deflated_sharpe, pbo_cscv

    sig = load_signals()
    wids = sorted(C.windows(FIRST_W, LAST_W, "W"), key=lambda w: w.s_ms)
    seg_of = {w.wid: w.segment for w in wids}
    out: dict = {"n_signal_rows": sig.height, "books": {}}
    mats = {}
    for mult in (1.0, 2.0):
        cm = _cost_model(mult)
        tr = simulate(sig, cm)
        if mult == 1.0:
            tr.write_parquet(D.OUT / "trades_backtest.parquet")
            out["cost_model"] = {"a": cm.a, "b": cm.b, "hs_bp_at_1M": float(cm.half_spread(np.array([1e6]))[0] * 1e4),
                                 "hs_bp_at_10M": float(cm.half_spread(np.array([1e7]))[0] * 1e4)}
        for book in ("S1", "S2", "S3", "S4"):
            b = tr.filter(pl.col("book") == book)
            per = b.group_by("wid").agg(pl.col("net_usd").sum(), pl.col("gross_usd").sum(), pl.col("cost_usd").sum(), pl.col("fund_usd").sum(), pl.len().alias("n"))
            per = pl.DataFrame({"wid": [w.wid for w in wids]}).join(per, on="wid", how="left").fill_null(0)
            per = per.with_columns(segment=pl.Series([seg_of[w] for w in per["wid"]]))
            key = f"{book}_x{int(mult)}"
            res = {}
            for seg in ("llm_in_sample", "clean_holdout"):
                p = per.filter(pl.col("segment") == seg)
                st = book_stats(p["net_usd"].to_numpy())
                st.update({"gross_mean_usd": float(p["gross_usd"].mean()), "cost_mean_usd": float(p["cost_usd"].mean()),
                           "fund_mean_usd": float(p["fund_usd"].mean()), "trades_per_wk": float(p["n"].mean()),
                           "notional_per_wk_usd": float(p["n"].mean() * 2 * C.Q_USD), "gross_t": nw_t(p["gross_usd"].to_numpy(), 1)})
                halves = {}
                for h, hp in p.with_columns(half=pl.col("wid").str.slice(0, 4) + pl.when(pl.col("wid").str.slice(5, 2).cast(pl.Int32) <= 6).then(pl.lit("H1")).otherwise(pl.lit("H2"))).group_by("half"):
                    halves[h[0]] = float(hp["net_usd"].sum())
                st["by_half_usd"] = dict(sorted(halves.items()))
                res[seg] = st
            out["books"][key] = res
            mats[key] = per.filter(pl.col("segment") == "llm_in_sample")["net_usd"].to_numpy()
    keys = list(mats)
    M = np.column_stack([mats[k] for k in keys])
    srs = M.mean(0) / np.maximum(M.std(0, ddof=1), 1e-12)
    out["dsr"] = {k: deflated_sharpe(mats[k], n_trials=len(keys), var_sr=float(np.var(srs, ddof=1)), periods=52) for k in keys}
    out["pbo"] = pbo_cscv(np.column_stack([mats[f"S{i}_x1"] for i in range(1, 5)]), blocks=8)
    (D.OUT / "strat.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    return out


# ====================================================================== verdicts


NOTE = "ALTWK (research/reports/altwk_2026-12-18.md); two-way clustered (window, token); one-sided; holdout 2026-07-03..2026-12-11 read once"


def record_desc() -> None:
    from ai_trader.research.hypotheses import record as rec

    d = json.loads((D.OUT / "desc.json").read_text(encoding="utf-8"))
    note = NOTE
    ins, ho = d["tests"]["llm_in_sample"], d["tests"]["clean_holdout"]
    for hid in ins:
        sg = -1 if hid == "H-ALTWK-6" else 1
        v_in = "supports" if ins[hid]["p_holm"] < 0.05 else ("contradicts" if sg * ins[hid]["coef"] < 0 else "inconclusive")
        if sg * ho[hid]["coef"] < 0:
            v_ho = "contradicts"
        elif ho[hid]["p_one"] < 0.05 and hid != "H-ALTWK-5":
            v_ho = "supports"
        else:
            v_ho = "inconclusive"
        rec(hid, "llm_in_sample", v_in, ins[hid], note=note, data="data/research/altwk/desc.json")
        rec(hid, "clean_holdout", v_ho, ho[hid], note=note + ("; static supply: holdout capped at inconclusive" if hid == "H-ALTWK-5" else ""),
            data="data/research/altwk/desc.json")


def record_strat() -> None:
    from ai_trader.research.hypotheses import record as rec

    s = json.loads((D.OUT / "strat.json").read_text(encoding="utf-8"))
    note = NOTE
    ps = {f"H-ALTWK-{b}": s["books"][f"{b}_x1"]["llm_in_sample"]["p_one"] for b in ("S1", "S2", "S3", "S4")}
    hp = holm(ps)
    for b in ("S1", "S2", "S3", "S4"):
        hid = f"H-ALTWK-{b}"
        i, h = s["books"][f"{b}_x1"]["llm_in_sample"], s["books"][f"{b}_x1"]["clean_holdout"]
        m = {"in": {**i, "p_holm": hp[hid], "dsr": s["dsr"][f"{b}_x1"].get("dsr")}, "x2_cost": s["books"][f"{b}_x2"]}
        v_in = "supports" if hp[hid] < 0.05 else ("contradicts" if i["mean_usd"] < 0 else "inconclusive")
        v_ho = "contradicts" if h["mean_usd"] < 0 else ("supports" if h["p_one"] < 0.05 else "inconclusive")
        rec(hid, "llm_in_sample", v_in, m, note=note + "; weekend net P&L, NW(1)", data="data/research/altwk/strat.json")
        rec(hid, "clean_holdout", v_ho, {"ho": h}, note=note + "; weekend net P&L, NW(1)", data="data/research/altwk/strat.json")


# ====================================================================== 5m scan sensitivity (IX 1m cache, not a verdict)


def sens5m() -> dict:
    """S1/S2 scanned every 5 min (KPIs on 5m bars, same clock windows) vs every 15 min, same symbols and weekends.

    IX 1m cache: 198 survivors as of 2026-12-05 (survivorship bias), 2026-06-01..12-05 -> weekends 2026-06-05..11-27."""
    ix = D.ROOT / "data" / "research" / "ix" / "raw" / "k1m"
    u = D.universe()["symbols"]
    wins = C.windows(date(2026, 6, 5), date(2026, 11, 27), "W")
    wid_set = {w.wid for w in wins}
    rows = []
    syms = sorted(x.stem for x in ix.glob("*.parquet") if x.stem in u and x.stem not in C.EXCLUDE_ALT)
    for sym in syms:
        k1 = pl.read_parquet(ix / f"{sym}.parquet").with_columns(ms=pl.col("event_ts").dt.epoch("ms"))
        k5 = (k1.with_columns(ts=(pl.col("ms") // 300_000) * 300_000).group_by("ts").agg(
            pl.col("open").first(), pl.col("high").max(), pl.col("low").min(), pl.col("close").last(),
            pl.col("volume").sum().cast(pl.Float64), pl.col("turnover").sum()).sort("ts"))
        fp = D.RAW / "funding" / f"{sym}.parquet"
        fu = pl.read_parquet(fp) if fp.exists() else None
        f5 = C.features(C.regrid(k5, 300_000), u[sym]["launch_ms"], fu, None, scale=3)
        b = _bar_rows(f5, wins, fu, sym, scale=3)
        if b is not None:
            rows.append(load_signals(b.lazy(), scale=3))
    sig5 = pl.concat(rows)
    sig15 = load_signals().filter(pl.col("symbol").is_in(syms) & pl.col("wid").is_in(list(wid_set)))
    out = {"symbols": len(syms), "weekends": len(wins), "rows_5m": sig5.height, "rows_15m": sig15.height}
    for mult in (1.0, 2.0):
        cm = _cost_model(mult)
        for tag, sg, sc in (("15m", sig15, 1), ("5m", sig5, 3)):
            tr = simulate(sg.select(sig15.columns), cm, scale=sc)
            for book in ("S1", "S2"):
                bt = tr.filter(pl.col("book") == book)
                per = bt.group_by("wid").agg(pl.col("net_usd").sum(), pl.col("gross_usd").sum(), pl.len().alias("n"))
                per = pl.DataFrame({"wid": sorted(wid_set)}).join(per, on="wid", how="left").fill_null(0)
                st = book_stats(per["net_usd"].to_numpy())
                st.update({"gross_mean_usd": float(per["gross_usd"].mean()), "trades_per_wk": float(per["n"].mean()),
                           "gross_per_trade_bp": float(bt["gross"].mean() * 1e4) if bt.height else None,
                           "net_per_trade_bp": float((bt["net_usd"] / C.Q_USD).mean() * 1e4) if bt.height else None})
                out[f"{book}_{tag}_x{int(mult)}"] = st
    (D.OUT / "sens5m.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "desc", "strat", "record_desc", "record_strat", "sens5m"])
    a = ap.parse_args()
    r = {"build": build, "desc": desc, "strat": strat, "record_desc": record_desc, "record_strat": record_strat, "sens5m": sens5m}[a.cmd]()
    if r is not None:
        print(json.dumps(r if a.cmd in ("build", "sens5m") else {"ok": True}, default=float)[:3000])


if __name__ == "__main__":
    main()
