"""HFFX P1 tests (forecast / precondition tests, one batch) and the H-HFFX-5 reproduction.

    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.hffx_p1 f1 | f2 | f3 | h5    -> data/research/hffx/p1/*.json

H-HFFX-1 (F1): pooled per cell (class x TF x W) logit of 1{rho1(next W/4) > 0} and OLS of VR(4)(next W/4) on H_t vs the
  intercept-only and the trailing-rho1 models; IS predictions from an expanding 5-block purged walk-forward, holdout from the
  all-IS fit; DM on per-day loss differentials (NW 5, one-sided); cell p = max of the four p-values; Holm over the cells
  of each class.
H-HFFX-3 (F2): Lo-MacKinlay VR(bar -> L) of within-window returns after the DST-correct opens, heteroskedasticity-robust z
  (pairs within windows only), one-sided for VR < 1; Holm across markets x L within each session.
H-HFFX-6 (F3): hit (take-profit exit) minus the cost-adjusted break-even, ADX > 45 fade, day-clustered; Holm over
  m x TF x class cells with >= 30 trades.
H-HFFX-5: the paper's exact US-open grid on SPX500 (fixed 14:30 UTC vs DST-correct), descriptive.
"""

from __future__ import annotations

import argparse
import json
import math
from datetime import UTC, datetime

import numpy as np
import polars as pl

from ai_trader.research import hffx_data as HD
from ai_trader.research import hffx_eval as E
from ai_trader.research import hffx_study as S

P1 = HD.OUT / "p1"
CUT = HD.CUTOFF_MS
DAY = E.DAY


def _meta() -> dict[int, dict]:
    m = json.loads((S.RUNS / "A_battery_meta.json").read_text(encoding="utf-8"))
    return {int(k): v for k, v in m.items()}


def _meta_df() -> pl.DataFrame:
    m = _meta()
    return pl.DataFrame({"item": list(m), "name": [v["name"] for v in m.values()], "tf": [v["tf"] for v in m.values()],
                         "cls": [v["cls"] for v in m.values()]})


# ------------------------------------------------------------------ F1 forecast test


def fit_logit(x: np.ndarray, y: np.ndarray, iters: int = 30) -> tuple[float, float, float, float]:
    """1-feature logistic regression by Newton (x standardised internally). Returns (a, b, mu, sd)."""
    mu, sd = float(np.mean(x)), float(np.std(x)) or 1.0
    z = (x - mu) / sd
    a, b = 0.0, 0.0
    for _ in range(iters):
        p = 1 / (1 + np.exp(-(a + b * z)))
        w = np.maximum(p * (1 - p), 1e-9)
        g = np.array([np.sum(y - p), np.sum((y - p) * z)])
        H = np.array([[np.sum(w), np.sum(w * z)], [np.sum(w * z), np.sum(w * z * z)]]) + 1e-9 * np.eye(2)
        step = np.linalg.solve(H, g)
        a, b = a + step[0], b + step[1]
        if np.abs(step).max() < 1e-10:
            break
    return a, b, mu, sd


def pred_logit(c: tuple, x: np.ndarray) -> np.ndarray:
    a, b, mu, sd = c
    return 1 / (1 + np.exp(-(a + b * (x - mu) / sd)))


def fit_ols(x: np.ndarray, v: np.ndarray) -> tuple[float, float]:
    X = np.c_[np.ones_like(x), x]
    beta, *_ = np.linalg.lstsq(X, v, rcond=None)
    return float(beta[0]), float(beta[1])


def logloss(p: np.ndarray, y: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def _models(tr: pl.DataFrame, te: pl.DataFrame) -> dict[str, np.ndarray]:
    y, v = tr["y"].to_numpy(), tr["vr_f"].to_numpy()
    yt, vt = te["y"].to_numpy(), te["vr_f"].to_numpy()
    out = {}
    out["ll_H"] = logloss(pred_logit(fit_logit(tr["H"].to_numpy(), y), te["H"].to_numpy()), yt)
    out["ll_R"] = logloss(pred_logit(fit_logit(tr["rho_tr"].to_numpy(), y), te["rho_tr"].to_numpy()), yt)
    out["ll_0"] = logloss(np.full(te.height, y.mean()), yt)
    a, b = fit_ols(tr["H"].to_numpy(), v)
    out["se_H"] = (vt - (a + b * te["H"].to_numpy())) ** 2
    a, b = fit_ols(tr["rho_tr"].to_numpy(), v)
    out["se_R"] = (vt - (a + b * te["rho_tr"].to_numpy())) ** 2
    out["se_0"] = (vt - v.mean()) ** 2
    out["day"] = te["day"].to_numpy()
    return out


def _cell_tests(o: dict) -> dict:
    r = {"n": len(o["day"])}
    for tgt, pre in (("logit", "ll"), ("ols", "se")):
        for ref in ("0", "R"):
            t = E.dm(o[f"{pre}_H"], o[f"{pre}_{ref}"], o["day"])
            r[f"{tgt}_vs_{ref}"] = t
    r["p_cell"] = max(r[k]["p"] for k in ("logit_vs_0", "logit_vs_R", "ols_vs_0", "ols_vs_R"))
    r["worse_than_rho"] = bool(r["logit_vs_R"]["mean_d"] < 0)
    r["favours_both"] = bool(all(r[k]["mean_d"] > 0 for k in ("logit_vs_0", "logit_vs_R", "ols_vs_0", "ols_vs_R")))
    return r


def f1() -> dict:
    d = S.load_f1p1(S.RUNS / "A_battery").join(_meta_df(), on="item")
    d = d.filter(pl.col("H").is_finite() & pl.col("rho_tr").is_finite() & pl.col("rho_f").is_finite() & pl.col("vr_f").is_finite())
    d = d.with_columns((pl.col("rho_f") > 0).cast(pl.Float64).alias("y"), (pl.col("ts") // DAY).alias("day"), (pl.col("ts") >= CUT).alias("ho"))
    cells = {}
    for (cls, tf, w), g in d.group_by(["cls", "tf", "w"]):
        g = g.sort("ts")
        ins, ho = g.filter(~pl.col("ho")), g.filter(pl.col("ho"))
        if ins.height < 300:
            continue
        emb = (w // 4) * HD.TF_MS[tf] + DAY
        edges = np.quantile(ins["ts"].to_numpy(), np.linspace(0, 1, 6))
        parts = []
        for f in range(1, 5):
            a, b = edges[f], edges[f + 1]
            te = ins.filter((pl.col("ts") >= a) & ((pl.col("ts") < b) if f < 4 else (pl.col("ts") <= b)))
            tr = ins.filter(pl.col("ts") < a - emb)
            if tr.height < 100 or te.height < 20:
                continue
            parts.append(_models(tr, te))
        if not parts:
            continue
        o = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
        res = {"is": _cell_tests(o), "is_n_fit": ins.height, "ho_n": ho.height}
        if ho.height >= 50:
            res["ho"] = _cell_tests(_models(ins, ho))
        cells[f"{cls}|{tf}|{w}"] = res
    # Holm within class
    by = {}
    for k in cells:
        by.setdefault(k.split("|")[0], []).append(k)
    for cls, ks in by.items():
        ph = E.holm([cells[k]["is"]["p_cell"] for k in ks])
        for k, p in zip(ks, ph, strict=True):
            cells[k]["is"]["p_holm"] = float(p)
    n = len(cells)
    n_pass = sum(1 for v in cells.values() if v["is"].get("p_holm", 1) < 0.05)
    n_worse = sum(1 for v in cells.values() if v["is"]["worse_than_rho"])
    ho_cells = [v for v in cells.values() if "ho" in v]
    n_ho_fav = sum(1 for v in ho_cells if v["ho"]["favours_both"])
    is_v = "supports" if n_pass >= n / 2 else "contradicts" if n_worse >= n / 2 else "inconclusive"
    ho_v = "inconclusive"
    if ho_cells:
        n_ho_worse = sum(1 for v in ho_cells if v["ho"]["worse_than_rho"])
        ho_v = ("supports" if (is_v == "supports" and n_ho_fav >= len(ho_cells) / 2) else
                "contradicts" if n_ho_worse >= len(ho_cells) / 2 else "inconclusive")
    per_cls = {}
    for cls, ks in by.items():
        npass = sum(1 for k in ks if cells[k]["is"].get("p_holm", 1) < 0.05)
        nw = sum(1 for k in ks if cells[k]["is"]["worse_than_rho"])
        per_cls[cls] = {"cells": len(ks), "pass": npass, "worse_than_rho": nw,
                        "verdict": "supports" if npass >= len(ks) / 2 else "contradicts" if nw >= len(ks) / 2 else "inconclusive"}
    out = {"cells": cells, "n_cells": n, "n_pass_is": n_pass, "n_worse_than_rho_is": n_worse, "n_ho_cells": len(ho_cells),
           "n_ho_favours_both": n_ho_fav, "verdict_is": is_v, "verdict_ho": ho_v, "per_class": per_cls}
    _save("f1", out)
    print(json.dumps({k: v for k, v in out.items() if k != "cells"}, indent=1))
    return out


# ------------------------------------------------------------------ F2 precondition


def window_returns(d: pl.DataFrame, sess: dict, L: int, bar_ms: int) -> list[tuple[int, np.ndarray]]:
    """(start_ms, within-window log returns) for every DST-correct session start with a contiguous window."""
    from zoneinfo import ZoneInfo
    tz = {"NY": "America/New_York", "LON": "Europe/London", "UTC": "UTC"}[sess["tz"]]
    k = L * 60_000 // bar_ms
    ts = d["ts"].to_numpy()
    o, c = d["o"].to_numpy(), d["c"].to_numpy()
    starts = clock_starts(tz, sess["minute"], sess["wd"], int(ts[0]), int(ts[-1]))
    idx = np.searchsorted(ts, starts)
    out = []
    for st, i in zip(starts, idx, strict=True):
        if i >= len(ts) or ts[i] != st or i + k > len(ts) or ts[i + k - 1] - ts[i] != (k - 1) * bar_ms:
            continue
        x = np.log(np.r_[o[i], c[i:i + k]])
        out.append((int(st), np.diff(x)))
    _ = ZoneInfo
    return out


def clock_starts(tz: str, minute: int, wd: int, t0: int, t1: int) -> list[int]:
    """Python twin of at_hffx::clock::session_starts (zoneinfo)."""
    from datetime import date, timedelta
    from zoneinfo import ZoneInfo
    z = ZoneInfo(tz)
    d = datetime.fromtimestamp(t0 / 1000, UTC).date() - timedelta(days=1)
    end = datetime.fromtimestamp(t1 / 1000, UTC).date() + timedelta(days=1)
    out = []
    while d <= end:
        if wd & (1 << d.weekday()):
            loc = datetime(d.year, d.month, d.day, minute // 60, minute % 60, tzinfo=z)
            u = int(loc.astimezone(UTC).timestamp() * 1000)
            if t0 <= u <= t1:
                out.append(u)
        d += timedelta(days=1)
    _ = date
    return out


def lo_mackinlay(wins: list[np.ndarray]) -> dict:
    """Window-limited VR(q) = (sum_w (sum r)^2) / (sum_w sum r^2) = 1 + 2 sum_j P_j / sum r^2 (P_j = within-window lag-j cross
    products) and the heteroskedasticity-robust z = sum_j P_j / sqrt(sum_j S_j), S_j = sum r_t^2 r_{t-j}^2 (Lo-MacKinlay
    delta_j weights; cross-lag covariances ignored as in LM 1988). Returns are demeaned by the pooled mean."""
    allr = np.concatenate(wins)
    mu = allr.mean()
    s2 = 0.0
    P = 0.0
    Ssum = 0.0
    for r in wins:
        e = r - mu
        s2 += e @ e
        q = len(e)
        for j in range(1, q):
            P += e[j:] @ e[:-j]
            Ssum += (e[j:] ** 2) @ (e[:-j] ** 2)
    vr = 1 + 2 * P / s2 if s2 > 0 else float("nan")
    z = P / math.sqrt(Ssum) if Ssum > 0 else float("nan")
    from scipy.stats import norm
    return {"windows": len(wins), "vr": float(vr), "z": float(z), "p_lt1": float(norm.cdf(z)), "p_gt1": float(norm.sf(z))}


def f2() -> dict:
    items = {it["name"].split("|")[0]: it for it in S.items_of(S.RUNS / "A_f2")}
    rows = []
    for sn, sp in S.SESSIONS.items():
        for m in sp["markets"]:
            it = items[m]
            d = S.load_dump(S.RUNS / "A_f2", it["id"])
            for L in S.F2_L:
                w = window_returns(d, sp, L, it["bar_ms"])
                ins = [r for st, r in w if st < CUT]
                ho = [r for st, r in w if st >= CUT]
                row = {"session": sn, "market": m, "L": L, "bar": it["tf"], "insample_only": m in S.INSAMPLE_ONLY_F2}
                row["is"] = lo_mackinlay(ins) if len(ins) >= 20 else None
                row["ho"] = lo_mackinlay(ho) if len(ho) >= 20 else None
                rows.append(row)
    for sn in S.SESSIONS:
        rs = [r for r in rows if r["session"] == sn and r["is"]]
        for key in ("p_lt1", "p_gt1"):
            ph = E.holm([r["is"][key] for r in rs])
            for r, p in zip(rs, ph, strict=True):
                r["is"][f"{key}_holm"] = float(p)
    units = {}
    for r in rows:
        if not r["is"]:
            continue
        u = units.setdefault((r["session"], r["market"]), {"pass": False, "contra": False, "ho_sign": [], "L_pass": []})
        if r["is"]["p_lt1_holm"] < 0.05:
            u["pass"] = True
            u["L_pass"].append(r["L"])
            if r["ho"]:
                u["ho_sign"].append(r["ho"]["vr"] < 1)
        if r["is"]["p_gt1_holm"] < 0.05:
            u["contra"] = True
    n = len(units)
    n_pass = sum(u["pass"] for u in units.values())
    n_con = sum(u["contra"] for u in units.values())
    ho_units = [u for u in units.values() if u["pass"] and u["ho_sign"]]
    ho_keep = sum(all(u["ho_sign"]) for u in ho_units)
    is_v = "supports" if n_pass >= n / 3 else "contradicts" if n_con >= n / 3 else "inconclusive"
    ho_v = ("supports" if is_v == "supports" and ho_units and ho_keep == len(ho_units) else
            "contradicts" if is_v == "supports" and ho_units and ho_keep == 0 else "inconclusive")
    gate = [(r["market"], r["session"], r["L"]) for r in rows if r["is"] and r["is"]["vr"] < 1]
    out = {"rows": rows, "n_units": n, "n_pass_is": n_pass, "n_contra_is": n_con, "n_ho_units": len(ho_units), "n_ho_keep": ho_keep,
           "verdict_is": is_v, "verdict_ho": ho_v, "p2_cells": gate}
    _save("f2", out)
    print(json.dumps({k: v for k, v in out.items() if k not in ("rows", "p2_cells")}), len(gate), "P2 cells")
    for r in rows:
        if r["is"]:
            print(f"{r['session']:4s} {r['market']:10s} L{r['L']:3d} IS VR {r['is']['vr']:.3f} z {r['is']['z']:+.2f} n {r['is']['windows']}"
                  + (f" | HO VR {r['ho']['vr']:.3f} z {r['ho']['z']:+.2f} n {r['ho']['windows']}" if r["ho"] else ""))
    return out


# ------------------------------------------------------------------ F3 hit-rate test


def fade_trades() -> pl.DataFrame:
    t = S.load_trades(S.RUNS / "A_battery").filter(pl.col("job") == 2).join(_meta_df(), on="item")
    t = E.with_r(t).with_columns((pl.col("var") // 10).alias("mi"), (pl.col("var") % 10).alias("gate"),
                                 (pl.col("reason") == 1).cast(pl.Float64).alias("hit"))
    return t.with_columns((pl.col("hit") - pl.col("extra")).alias("x"), pl.col("mi").replace_strict({0: 2, 1: 3}).alias("m"))


def f3() -> dict:
    t = fade_trades().filter(pl.col("gate") == 0)
    cells = {}
    for (cls, tf, m), g in t.group_by(["cls", "tf", "m"]):
        ins, ho = g.filter(pl.col("seg") == 0), g.filter(pl.col("seg") == 1)
        c = {"is_n": ins.height, "ho_n": ho.height}
        if ins.height >= 30:
            tm = E.trade_mean(ins, "x")
            c["is"] = {**tm, "hit": float(ins["hit"].mean()), "be": float(ins["extra"].mean()), "p_lower": float(1 - tm["p"]) if np.isfinite(tm["p"]) else float("nan")}
        if ho.height >= 10:
            tm = E.trade_mean(ho, "x")
            c["ho"] = {**tm, "hit": float(ho["hit"].mean()), "be": float(ho["extra"].mean())}
        cells[f"{cls}|{tf}|m{m:g}"] = c
    ks = [k for k, v in cells.items() if "is" in v]
    for key, nm in (("p", "p_holm"), ("p_lower", "p_lower_holm")):
        ph = E.holm([cells[k]["is"][key] for k in ks])
        for k, p in zip(ks, ph, strict=True):
            cells[k]["is"][nm] = float(p)
    n = len(ks)
    passed = [k for k in ks if cells[k]["is"]["p_holm"] < 0.05]
    below = [k for k in ks if cells[k]["is"]["p_lower_holm"] < 0.05]
    is_v = "supports" if n and len(passed) >= n / 3 else "contradicts" if n and len(below) >= n / 3 else "inconclusive"
    hos = [cells[k]["ho"] for k in passed if "ho" in cells[k]]
    ho_mean = float(np.average([h["mean"] for h in hos], weights=[h["n"] for h in hos])) if hos else float("nan")
    ho_v = "supports" if is_v == "supports" and hos and ho_mean > 0 else "inconclusive"
    # pooled description (all valid cells)
    ins_all = t.filter(pl.col("seg") == 0)
    pooled = {"is": {**E.trade_mean(ins_all, "x"), "hit": float(ins_all["hit"].mean()), "be": float(ins_all["extra"].mean())}}
    ho_all = t.filter(pl.col("seg") == 1)
    if ho_all.height:
        pooled["ho"] = {**E.trade_mean(ho_all, "x"), "hit": float(ho_all["hit"].mean()), "be": float(ho_all["extra"].mean())}
    out = {"cells": cells, "n_cells": n, "n_pass": len(passed), "n_below": len(below), "verdict_is": is_v, "verdict_ho": ho_v,
           "ho_mean_x_passing": ho_mean, "pooled": pooled}
    _save("f3", out)
    print(json.dumps({k: v for k, v in out.items() if k != "cells"}, indent=1, default=float))
    return out


# ------------------------------------------------------------------ H-HFFX-5


def h5() -> dict:
    items = {it["name"].split("|")[0]: it for it in S.items_of(S.RUNS / "A_f2")}
    t = S.load_trades(S.RUNS / "A_f2").filter((pl.col("job") == 5) & (pl.col("item") == items["SPX500"]["id"]))
    t = E.with_r(t)
    periods = {"IS 2024-08-01..2025-05-01": (S.ms(2024, 8, 1), S.ms(2025, 5, 1)), "OOS 2025-05-01..2025-08-06": (S.ms(2025, 5, 1), S.ms(2025, 8, 6))}
    out = {}
    for var, vname in ((0, "fixed 14:30 UTC (paper)"), (1, "DST-correct 09:30 NY")):
        for pn, (a, b) in periods.items():
            g = t.filter((pl.col("var") == var) & (pl.col("sig_ts") >= a) & (pl.col("sig_ts") < b))
            mk = g.filter(pl.col("reason") == 9)
            tr = g.filter(pl.col("reason") != 9)
            wins = tr.filter(pl.col("net") > 0)["net"].sum()
            loss = -tr.filter(pl.col("net") <= 0)["net"].sum()
            sess = tr.group_by("sig_ts").agg(pl.col("net").sum())
            out[f"{vname} | {pn}"] = {
                "sessions": mk.height, "trades": tr.height, "round_trips_tp": int((tr["reason"] == 1).sum()), "flat_at_end": int((tr["reason"] == 4).sum()),
                "pf": float(wins / loss) if loss > 0 else float("inf"), "net_sum_pct": float(tr["net"].sum() * 100) if tr.height else 0.0,
                "gross_sum_pct": float(tr["gross"].sum() * 100) if tr.height else 0.0, "cost_sum_pct": float(tr["cost"].sum() * 100) if tr.height else 0.0,
                "net_per_trade_bp": float(tr["net"].mean() * 1e4) if tr.height else float("nan"),
                "sessions_with_fill": sess.height, "hit": float((tr["net"] > 0).mean()) if tr.height else float("nan")}
    _save("h5", out)
    print(json.dumps(out, indent=1))
    return out


def _save(name: str, obj: dict) -> None:
    P1.mkdir(parents=True, exist_ok=True)
    (P1 / f"{name}.json").write_text(json.dumps(obj, indent=1, default=float), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["f1", "f2", "f3", "h5"])
    a = ap.parse_args()
    {"f1": f1, "f2": f2, "f3": f3, "h5": h5}[a.cmd]()


if __name__ == "__main__":
    main()
