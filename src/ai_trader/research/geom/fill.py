"""GEOM H-GEOM-5: does a 60-day trend pointing away from a barrier lower its touch probability beyond the frozen GLM-L/1h?

Rows: FPT hourly label rows (data/research/fpt/cache/data_{is,ho}.npz) at origins with UTC hour in {0, 6, 12, 18}; targets
k in {1, 1.5, 2, 3} sigma_24 up / down at h = 24. Offset: logit of the frozen GLM-L/1h (data/models/fpt/glm_l1h_v1.json, fit on
llm_in_sample only). Covariate: away = -side * z60, z60 from lake Bybit 1h closes known at the origin (bar t-1).

    .venv/Scripts/python.exe scripts/ops/governor.py run --mb 900 --slots light --name geom -- \
        .venv/Scripts/python.exe -m ai_trader.research.geom.fill
"""

from __future__ import annotations

import gc
import json
from datetime import UTC, datetime

import numpy as np
from scipy import special

from ai_trader.research.geom import common as G

HOURS = (0, 6, 12, 18)
T24 = ["1_up_24", "1_dn_24", "1.5_up_24", "1.5_dn_24", "2_up_24", "2_dn_24", "3_up_24", "3_dn_24"]
T4 = ["1_up_4", "1_dn_4", "2_up_4", "2_dn_4"]
W = 1440
AS_OF = datetime(2026, 12, 24, tzinfo=UTC)
H_US = 3_600_000_000


def _root():
    from ai_trader.core.config import load

    return load().root


def symbols() -> list[str]:
    a = np.load(_root() / "data" / "research" / "nne" / "cache" / "panel_is.npz")["symbols"]
    b = np.load(_root() / "data" / "research" / "fpt" / "cache" / "panel_ho.npz")["symbols"]
    assert list(a) == list(b), "IS / HO symbol order differs"
    return [str(s) for s in a]


def z60_table(syms: list[str]) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Per symbol: (close_ts in us, z60 known at that close)."""
    from ai_trader.storage.lake import Lake

    lake = Lake()
    out = {}
    for s in syms:
        b = lake.bars(s, "1h", AS_OF).select("close_ts", "close").sort("close_ts")
        cts = b["close_ts"].dt.epoch("us").to_numpy()
        lc = np.log(b["close"].to_numpy().astype(float))
        r = np.r_[np.nan, np.diff(lc)]
        r0 = np.nan_to_num(r)
        c1 = np.r_[0.0, np.cumsum(r0)]
        c2 = np.r_[0.0, np.cumsum(r0 * r0)]
        n = len(lc)
        z = np.full(n, np.nan)
        i = np.arange(W + 1, n)
        s1 = c1[i + 1] - c1[i + 1 - W]
        s2 = c2[i + 1] - c2[i + 1 - W]
        sd = np.sqrt(np.maximum(s2 / W - (s1 / W) ** 2, 0) * W / (W - 1))
        z[i] = np.clip((lc[i] - lc[i - W]) / (sd * np.sqrt(W)), -4, 4)
        out[s] = (cts, z)
    return out


def rows(seg: str, syms, ztab, model) -> dict:
    from ai_trader.research.fpt.forward import predict

    d = np.load(_root() / "data" / "research" / "fpt" / "cache" / f"data_{seg}.npz")
    ts = d["ts"]
    keep = np.isin((ts // H_US) % 24, HOURS)
    if seg == "is":
        keep &= ts + 24 * H_US <= G.CUT_US
    ts, sym = ts[keep], d["sym"][keep]
    names = [str(x) for x in d["names"]]
    Xall = d["X"]
    X = Xall[keep].astype(np.float32)
    del Xall
    Y = d["Y"][keep].astype(np.float32)
    col = [names.index(n) for n in model["names"]]
    X = X[:, col]
    r168 = X[:, model["names"].index("ret168_z")].astype(float)
    P = predict(model, X.astype(np.float64))
    del X
    gc.collect()
    z = np.full(len(ts), np.nan)
    for si, s in enumerate(syms):
        m = sym == si
        if not m.any():
            continue
        cts, zz = ztab[s]
        j = np.searchsorted(cts, ts[m])  # bar t-1 closes exactly at origin t
        ok = (j < len(cts)) & (cts[np.minimum(j, len(cts) - 1)] == ts[m])
        v = np.full(m.sum(), np.nan)
        v[ok] = zz[j[ok]]
        z[m] = v
    tg = model["targets"]
    return {"ts": ts, "sym": sym, "Y": Y, "P": P, "tg": tg, "z60": z, "r168": r168}


def fit(R: dict, targets: list[str], extra: str | None = None, per_k: bool = False) -> dict:
    ti = [R["tg"].index(t) for t in targets]
    n = len(R["ts"])
    ys, offs, Xs, cls = [], [], [], []
    for jj, t in enumerate(ti):
        side = 1.0 if "_up_" in targets[jj] else -1.0
        y = R["Y"][:, t].astype(float)
        p = np.clip(R["P"][:, t], 1e-6, 1 - 1e-6)
        away = -side * R["z60"]
        ok = np.isfinite(y) & np.isfinite(away) & np.isfinite(p)
        D = np.zeros((n, len(ti)))
        D[:, jj] = 1.0
        cols = [D, away[:, None]]
        if extra == "r168":
            cols.append((side * R["r168"])[:, None])
        if per_k:
            k = targets[jj].split("_")[0]
            ks = sorted({t.split("_")[0] for t in targets}, key=float)
            K = np.zeros((n, len(ks)))
            K[:, ks.index(k)] = away
            cols = [D, K]
        X = np.hstack(cols)
        ys.append(y[ok])
        offs.append(special.logit(p[ok]))
        Xs.append(X[ok])
        cls.append((R["ts"][ok] // G.DAY_US))
    y, off, X, cl = np.concatenate(ys), np.concatenate(offs), np.vstack(Xs), np.concatenate(cls)
    f = G.logit_cluster(X, y, cl, off)
    from scipy import stats

    nt = len(ti)
    out = {"n": f["n"], "days": f["clusters"]}
    if per_k:
        ks = sorted({t.split("_")[0] for t in targets}, key=float)
        out["per_k"] = {k: {"beta": float(f["beta"][nt + i]), "z": float(f["z"][nt + i])} for i, k in enumerate(ks)}
        return out
    b, se = float(f["beta"][nt]), float(f["se"][nt])
    out.update({"beta_away": b, "se": se, "z": b / se, "p_lt": float(stats.norm.cdf(b / se)), "p_gt": float(stats.norm.sf(b / se))})
    if extra == "r168":
        out["beta_r168_toward"] = float(f["beta"][nt + 1])
    # log-loss change vs the offset alone
    p0 = special.expit(off)
    p1 = special.expit(off + X @ f["beta"])
    ll = lambda p: -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))  # noqa: E731
    out["tls_offset"], out["tls_fit"] = float(ll(p0)), float(ll(p1))
    out["calib_mean_y"], out["calib_mean_p"] = float(y.mean()), float(p0.mean())
    return out


def main() -> dict:
    model = json.loads((_root() / "data" / "models" / "fpt" / "glm_l1h_v1.json").read_text(encoding="utf-8"))
    syms = symbols()
    ztab = z60_table(syms)
    out = {}
    for seg in ("is", "ho"):
        R = rows(seg, syms, ztab, model)
        o = {"rows": int(len(R["ts"])), "z60_coverage": float(np.isfinite(R["z60"]).mean()),
             "target_means": {t: float(np.nanmean(R["Y"][:, R["tg"].index(t)])) for t in T24}}
        o["primary"] = fit(R, T24)
        o["h4"] = fit(R, T4)
        o["per_k"] = fit(R, T24, per_k=True)["per_k"]
        o["with_r168"] = fit(R, T24, extra="r168")
        out[seg] = o
        del R
        gc.collect()
    out["verdict"] = {
        "llm_in_sample": G.rel_is(out["is"]["primary"]["p_lt"], out["is"]["primary"]["p_gt"]),
        "clean_holdout": G.rel_is(out["ho"]["primary"]["p_lt"], out["ho"]["primary"]["p_gt"]),
    }
    G.dump("fill.json", out)
    return out


if __name__ == "__main__":
    r = main()
    print(json.dumps({s: {"primary": r[s]["primary"], "rows": r[s]["rows"], "z60_coverage": r[s]["z60_coverage"]} for s in ("is", "ho")}
                     | {"verdict": r["verdict"]}, indent=1, default=G._j))
