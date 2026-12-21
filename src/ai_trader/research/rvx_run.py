"""RVX walk-forward forecasts and evaluation: H-RVX-1 (M2 vs M0), H-RVX-2 (M0..M4 decomposition, MCS), tier breakdown.
Block RVX, registered 10e631d (definitions in its operational-clarification block).

    ARROW_DEFAULT_MEMORY_POOL=system PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.rvx_run fit
        -> data/research/rvx/pred_{1,4,24}.parquet, fits.json, data/models/rvx/{m0_4h,m2_4h}.json
    ... eval -> data/research/rvx/res/eval.json

Inputs: the RELX-R2b hourly panel (data/research/relx_r2b/h1.parquet: Bybit 5m hourly RV `rv`, Binance 1m hourly RV
`lrv_bn`, |TFI| and VPIN of H-RELX-26, member / tier), read one symbol at a time. Nothing is downloaded; data/lake untouched.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import time
from datetime import UTC, datetime

import numpy as np
import polars as pl

from ai_trader.research import relx_r2a_stats as S
from ai_trader.research import relx_r2b_data as B
from ai_trader.research import rvx_core as K

ROOT = B.ROOT
OUT = ROOT / "data" / "research" / "rvx"
RES = OUT / "res"
MODELS_DIR = ROOT / "data" / "models" / "rvx"
AS_OF = B.AS_OF                       # 2026-12-18 21:00 UTC
CUT = B.CUT                           # 2026-07-01
H1_COLS = ["sym", "ts", "member", "tier", "rv", "lrv_bn", "tfi", "vpin"]
PER_ASSET = ("M0", "M1")
POOLED = {"M2": ("M2", True), "M3": ("M3", True), "M4": ("M4", True), "M0p": ("M0", False), "M1p": ("M1", False)}
ALL = K.MODELS + K.EXTRA
T1 = ("BTCUSDT", "ETHUSDT")
NW_H = 6                              # dm_hln(h = 6) -> NW lag 5 days


def log(msg: str) -> None:
    print(f"{datetime.now(UTC):%H:%M:%S} {msg}", flush=True)


def _f(o):
    if isinstance(o, dict):
        return {str(k): _f(v) for k, v in o.items()}
    if isinstance(o, list | tuple):
        return [_f(v) for v in o]
    if isinstance(o, np.ndarray):
        return _f(o.tolist())
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, float | np.floating):
        v = float(o)
        return v if math.isfinite(v) else None
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def save_json(path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_f(obj), indent=1), encoding="utf-8")


# ------------------------------------------------------------------ calendar on a global hourly grid


class Cal:
    """(Sat/Sun UTC, TradFi weekend) at every hour from 2020-01-01 (voltf_vol.calendar_flags, computed once)."""

    def __init__(self):
        from ai_trader.research.voltf_vol import calendar_flags

        self.t0 = int(datetime(2020, 1, 1, tzinfo=UTC).timestamp() * 1000)
        n = (int(datetime(2027, 6, 1, tzinfo=UTC).timestamp() * 1000) - self.t0) // K.HOUR
        ms = self.t0 + np.arange(n, dtype=np.int64) * K.HOUR
        a, b = calendar_flags(ms)
        self.v = np.column_stack([a, b])

    def at(self, ms: np.ndarray) -> np.ndarray:
        return self.v[(ms - self.t0) // K.HOUR]


# ------------------------------------------------------------------ per-symbol arrays


def symbols() -> list[str]:
    from ai_trader.research.relx_r2b_hourly import h1_syms

    return [s for s in h1_syms() if "SPY" not in s.upper()]


def load_sym(sym: str) -> dict | None:
    from ai_trader.research.relx_r2b_hourly import h1

    g = h1(H1_COLS, sym=sym).sort("ts")
    if g.height < 24 * K.MIN_HIST_DAYS:
        return None
    ts = g["ts"].to_numpy().astype(np.int64)
    t0, n = int(ts[0]), int((ts[-1] - ts[0]) // K.HOUR + 1)
    idx = (ts - t0) // K.HOUR

    def put(c, fill=np.nan, dt=float):
        o = np.full(n, fill, dtype=dt)
        o[idx] = g[c].to_numpy()
        return o

    rv = put("rv")
    lbn = put("lrv_bn")
    fin = np.flatnonzero(np.isfinite(rv) & (rv > 0))
    if len(fin) == 0:
        return None
    return {"sym": sym, "ts": t0 + np.arange(n, dtype=np.int64) * K.HOUR, "rv_by": rv, "rv_bn": np.exp(lbn),
            "atfi": np.abs(put("tfi")), "vpin": put("vpin"), "member": put("member", False, bool),
            "tier": put("tier", 0, np.int8), "first_rv": int(t0 + fin[0] * K.HOUR)}


def sym_design(a: dict, h: int, cal: Cal) -> dict:
    """Designs, target and the common-row mask (before fit availability) for one symbol and horizon."""
    origin = a["ts"] + K.HOUR
    X = K.designs(h, origin, a["rv_by"], a["rv_bn"], a["atfi"], a["vpin"], cal.at(origin))
    with np.errstate(divide="ignore", invalid="ignore"):
        y = K.safe_log(K.fwd_sum_all(a["rv_by"], h))
    ok = a["member"] & np.isfinite(y) & (origin >= a["first_rv"] + K.MIN_HIST_DAYS * K.DAY) & (origin + h * K.HOUR <= AS_OF)
    for M in X.values():
        ok &= np.isfinite(M).all(1)
    return {"X": X, "y": y, "ok": ok, "origin": origin, "month": K.month_index(origin),
            "bucket": K.month_index(origin + h * K.HOUR)}


# ------------------------------------------------------------------ fit


def fit() -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    cal = Cal()
    syms = symbols()
    t_start = time.time()
    # pass A: pooled Gram statistics
    grams = {h: {} for h in K.HORIZONS}
    rows_a = {h: 0 for h in K.HORIZONS}
    for i, s in enumerate(syms):
        a = load_sym(s)
        if a is None:
            continue
        for h in K.HORIZONS:
            d = sym_design(a, h, cal)
            ok = d["ok"]
            if not ok.any():
                continue
            rows_a[h] += int(ok.sum())
            for nm, (src, _) in POOLED.items():
                X = d["X"][src][ok]
                if nm not in grams[h]:
                    grams[h][nm] = K.Gram(X.shape[1])
                grams[h][nm].add(X, d["y"][ok], d["bucket"][ok])
            del d
        del a
        gc.collect()
        if i % 20 == 0:
            log(f"pass A {i}/{len(syms)} {s} rows {rows_a}")
    m_all = list(range(K.month_index(np.array([int(datetime(2022, 1, 1, tzinfo=UTC).timestamp() * 1000)]))[0],
                       K.month_index(np.array([AS_OF]))[0] + 2))
    pooled_fits = {h: {nm: K.walk_forward(grams[h][nm], np.array(m_all), ridge, min_rows=10_000)
                       for nm, (_, ridge) in POOLED.items()} for h in K.HORIZONS}
    final_month = int(K.month_index(np.array([AS_OF]))[0]) + 1          # all buckets <= Dec 2026 (labels end <= AS_OF)
    log(f"pass A done {time.time() - t_start:.0f}s")
    # pass B: per-asset fits, pooled predictions, common rows
    writers = {h: [] for h in K.HORIZONS}
    m0_final = {}
    fit_info = {h: {"per_asset_fits": 0, "symbols": 0} for h in K.HORIZONS}
    for i, s in enumerate(syms):
        a = load_sym(s)
        if a is None:
            continue
        for h in K.HORIZONS:
            d = sym_design(a, h, cal)
            ok = d["ok"]
            if not ok.any():
                continue
            pred = {}
            for nm in PER_ASSET:
                g = K.Gram(d["X"][nm].shape[1])
                g.add(d["X"][nm][ok], d["y"][ok], d["bucket"][ok])
                fits = K.walk_forward(g, d["month"][ok], ridge=False)
                fit_info[h]["per_asset_fits"] += len(fits)
                pred[nm] = K.predict(d["X"][nm][ok], d["month"][ok], fits)
                if h == 4 and nm == "M0":
                    f = K.fit_at(g, final_month, ridge=False, min_rows=0)
                    if f is not None:
                        m0_final[s] = {"b": f["b"].tolist(), "s2": f["s2"], "n": f["n"]}
            for nm, (src, _) in POOLED.items():
                pred[nm] = K.predict(d["X"][src][ok], d["month"][ok], pooled_fits[h][nm])
            keep = np.all([np.isfinite(pred[nm][0]) for nm in ALL], 0)
            if not keep.any():
                continue
            fit_info[h]["symbols"] += 1
            org = d["origin"][ok][keep]
            tier = a["tier"][np.flatnonzero(ok)[keep]]
            grp = np.where(np.isin(s, T1), "T1", np.where(tier == 2, "T2", np.where(tier == 3, "T3", np.where(tier == 1, "T1", "prePIT"))))
            cols = {"sym": np.full(len(org), s), "origin": org, "day": org // K.DAY, "seg": (org >= CUT).astype(np.int8),
                    "grp": grp, "y": d["y"][ok][keep].astype(np.float32)}
            for nm in ALL:
                cols[f"m_{nm}"] = pred[nm][0][keep].astype(np.float32)
                cols[f"s2_{nm}"] = pred[nm][1][keep].astype(np.float32)
            writers[h].append(pl.DataFrame(cols))
            del d, pred
        del a
        gc.collect()
        if i % 20 == 0:
            log(f"pass B {i}/{len(syms)} {s}")
    info = {"rows_passA": rows_a, "fit_info": fit_info, "alphas": {}, "rows": {}}
    for h in K.HORIZONS:
        P = pl.concat(writers[h]).sort("origin", "sym")
        P.write_parquet(OUT / f"pred_{h}.parquet", compression="zstd")
        info["rows"][h] = {"total": P.height, "IS": int((P["seg"] == 0).sum()), "HO": int((P["seg"] == 1).sum()),
                           "symbols": P["sym"].n_unique(), "first": int(P["origin"].min()), "last": int(P["origin"].max())}
        info["alphas"][h] = {nm: {str(m): f["alpha"] for m, f in pooled_fits[h][nm].items()} for nm in ("M2", "M3", "M4")}
        writers[h] = None
    # frozen coefficients for the H-RVX-F forward shadow (final refit: all rows labelled by AS_OF)
    m2f = K.fit_at(grams[4]["M2"], final_month, ridge=True, min_rows=10_000)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    meta = {"block": "RVX", "registered": "10e631d", "as_of_ms": AS_OF, "horizon_h": 4, "frozen_utc": datetime.now(UTC).isoformat()}
    save_json(MODELS_DIR / "m0_4h.json", {**meta, "model": "M0 VOLTF log-HAR + diurnal (per asset)", "har_w": K.HAR_W[4],
                                          "columns": ["1", "har4", "har24", "har168", "s1", "c1", "s2", "c2", "s3", "c3", "satsun",
                                                      "tradfi_wk"], "fits": m0_final})
    save_json(MODELS_DIR / "m2_4h.json", {**meta, "model": "M2 pooled ridge: 48 hourly ln rv_bn lags (lag 0 = last hour) + 23 hod",
                                          "columns": ["1"] + [f"lbn{j}" for j in range(K.NLAG)] + [f"hod{j}" for j in range(1, 24)],
                                          "b": m2f["b"].tolist(), "s2": m2f["s2"], "alpha": m2f["alpha"], "n": m2f["n"]})
    info["forward_symbols_with_m0"] = len(m0_final)
    save_json(OUT / "fits.json", info)
    log(f"fit done {time.time() - t_start:.0f}s {info['rows']}")
    return info


# ------------------------------------------------------------------ evaluation


def load_pred(h: int) -> pl.DataFrame:
    return pl.read_parquet(OUT / f"pred_{h}.parquet")


def losses(P: pl.DataFrame) -> dict[str, dict[str, np.ndarray]]:
    y = P["y"].to_numpy().astype(float)
    rv = np.exp(y)
    out = {"qlike": {}, "mse": {}}
    for nm in ALL:
        m = P[f"m_{nm}"].to_numpy().astype(float)
        s2 = P[f"s2_{nm}"].to_numpy().astype(float)
        out["qlike"][nm] = K.qlike(rv, K.forecast_level(m, s2))
        out["mse"][nm] = (y - m) ** 2
    return out


def daily_losses(P: pl.DataFrame, L: dict[str, np.ndarray]) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    day = P["day"].to_numpy()
    out = {}
    ud = None
    for nm, v in L.items():
        ud, out[nm] = K.daily_mean(v, day)
    return ud, out


def dm(la: np.ndarray, lb: np.ndarray) -> dict:
    """a = comparator, b = challenger: > 0 / small p -> b better."""
    r = S.dm_hln(la - lb, NW_H)
    r["p_opp"] = float(1 - r["p"]) if np.isfinite(r["p"]) else np.nan
    return r


def mcs(Ld: dict[str, np.ndarray], names: tuple[str, ...]) -> dict:
    from arch.bootstrap import MCS

    Lm = np.column_stack([Ld[k] for k in names])
    m = MCS(Lm, size=0.10, reps=999, block_size=5, method="R", seed=K.SEED)
    m.compute()
    return {"included": [names[i] for i in m.included], "excluded": [names[i] for i in m.excluded],
            "pvalues": {names[int(i)]: float(p) for i, p in zip(m.pvalues.index, m.pvalues.iloc[:, 0], strict=True)}}


def evaluate() -> dict:
    out = {"horizons": {}}
    pairs = [(a, b) for i, a in enumerate(K.MODELS) for b in K.MODELS[i + 1:]]
    for h in K.HORIZONS:
        P = load_pred(h)
        L = losses(P)
        seg = P["seg"].to_numpy()
        rh = {}
        for sg, nm in ((0, "IS"), (1, "HO")):
            m = seg == sg
            Ps = P.filter(pl.Series(m))
            r = {"rows": int(m.sum()), "symbols": Ps["sym"].n_unique()}
            for lk in ("qlike", "mse"):
                ud, Ld = daily_losses(Ps, {k: v[m] for k, v in L[lk].items()})
                r[f"{lk}_mean"] = {k: float(np.mean(L[lk][k][m])) for k in ALL}
                r[f"{lk}_daymean"] = {k: float(np.mean(v)) for k, v in Ld.items()}
                r["days"] = len(ud)
                r[f"{lk}_dm"] = {f"{a}_vs_{b}": dm(Ld[a], Ld[b]) for a, b in pairs}
                r[f"{lk}_dm_extra"] = {f"{a}_vs_{b}": dm(Ld[a], Ld[b]) for a, b in (("M0", "M0p"), ("M1", "M1p"), ("M0p", "M2"),
                                                                                   ("M0p", "M1p"))}
                if lk == "qlike":
                    r["mcs"] = mcs(Ld, K.MODELS)
                    r["mcs_with_pooled_har"] = mcs(Ld, K.MODELS + K.EXTRA)
            # tier breakdown (descriptive)
            tiers = {}
            for gname in ("T1", "T2", "T3", "prePIT"):
                gm = m & (P["grp"].to_numpy() == gname)
                if gm.sum() < 500:
                    continue
                Pg = P.filter(pl.Series(gm))
                ud, Ld = daily_losses(Pg, {k: L["qlike"][k][gm] for k in K.MODELS})
                tiers[gname] = {"rows": int(gm.sum()), "symbols": Pg["sym"].n_unique(), "days": len(ud),
                                "qlike_mean": {k: float(np.mean(L["qlike"][k][gm])) for k in K.MODELS},
                                "dm_M0_vs_M2": dm(Ld["M0"], Ld["M2"]), "dm_M0_vs_M1": dm(Ld["M0"], Ld["M1"])}
            r["tiers"] = tiers
            rh[nm] = r
        out["horizons"][str(h)] = rh
        log(f"eval h={h} done")
    # Holm: H-RVX-1 (M0 vs M2) and H-RVX-2 decisive (M0 vs M1), m = 3 horizons per segment; pairwise table m = 30
    for sg in ("IS", "HO"):
        for key, pair in (("H-RVX-1", "M0_vs_M2"), ("H-RVX-2", "M0_vs_M1")):
            p = np.array([out["horizons"][str(h)][sg]["qlike_dm"][pair]["p"] for h in K.HORIZONS])
            po = np.array([out["horizons"][str(h)][sg]["qlike_dm"][pair]["p_opp"] for h in K.HORIZONS])
            out.setdefault("holm", {}).setdefault(key, {})[sg] = {
                "p": p.tolist(), "p_holm": S.holm_m(np.nan_to_num(p, nan=1.0), 3).tolist(),
                "p_opp": po.tolist(), "p_opp_holm": S.holm_m(np.nan_to_num(po, nan=1.0), 3).tolist()}
        allp = [(h, pr, out["horizons"][str(h)][sg]["qlike_dm"][f"{pr[0]}_vs_{pr[1]}"]["p"]) for h in K.HORIZONS for pr in pairs]
        ph = S.holm_m(np.nan_to_num(np.array([x[2] for x in allp]), nan=1.0), len(allp))
        out.setdefault("pairwise_holm30", {})[sg] = {f"{h}h:{a}_vs_{b}": float(q) for (h, (a, b), _), q in zip(allp, ph, strict=True)}
        allo = [out["horizons"][str(h)][sg]["qlike_dm"][f"{a}_vs_{b}"]["p_opp"] for h in K.HORIZONS for a, b in pairs]
        pho = S.holm_m(np.nan_to_num(np.array(allo), nan=1.0), len(allo))
        out.setdefault("pairwise_holm30_opp", {})[sg] = {f"{h}h:{a}_vs_{b}": float(q) for (h, (a, b), _), q in zip(allp, pho, strict=True)}
    save_json(RES / "eval.json", out)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["fit", "eval"])
    a = ap.parse_args()
    if a.cmd == "fit":
        fit()
    else:
        evaluate()


if __name__ == "__main__":
    main()
