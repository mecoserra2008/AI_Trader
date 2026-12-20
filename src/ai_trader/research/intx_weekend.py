"""INTX H-INTX-11: weekend time-series continuation (Sat 00:00 -> Sun 12:00 predicts Sun 12:00 -> Mon 00:00 UTC) and
the Sunday-evening vs Saturday-evening realised vol, crypto T1-T3 (DCX PIT tiers on the Saturday).

    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.intx_weekend run    -> data/research/intx/h11.json

Prices = closes of the 5m bars ending at the block boundaries (DCX k5). Block returns are divided by the symbol's
trailing 8-weekend rms of the same block (>= 6 of the previous 8 weekends present). Pooled OLS of block B on block A,
symbol-clustered SEs (CR1), BTC excluded from IS inference; weekend-clustered SEs reported. Vol: log(RV Sun 18-24 /
RV Sat 18-24) per symbol-weekend (5m bars), mean with weekend-clustered SEs (per-weekend means, NW).
BTC IS is contaminated (disclosure in the registration): reported but not used for the IS verdict.
"""

from __future__ import annotations

import argparse
from datetime import UTC, datetime

import numpy as np
import polars as pl
from scipy import stats

from ai_trader.research import intx_common as C
from ai_trader.research.intx_data import CUT_MS, DCX, refuse_spy

FIVE = 300_000
H = 3_600_000
DAY = 86_400_000
FIRST_SAT = datetime(2025, 1, 4, tzinfo=UTC)
LAST_SAT = datetime(2026, 12, 12, tzinfo=UTC)


def saturdays() -> np.ndarray:
    a = int(FIRST_SAT.timestamp() * 1000)
    b = int(LAST_SAT.timestamp() * 1000)
    return np.arange(a, b + 1, 7 * DAY, dtype=np.int64)


def cluster_ols(y: np.ndarray, x: np.ndarray, g: np.ndarray) -> dict:
    """OLS y = a + b x with CR1 cluster-robust SE of b (clusters g)."""
    X = np.column_stack([np.ones(len(y)), x])
    XtX_inv = np.linalg.inv(X.T @ X)
    b = XtX_inv @ X.T @ y
    e = y - X @ b
    u, inv = np.unique(g, return_inverse=True)
    S = np.zeros((len(u), 2))
    np.add.at(S, inv, X * e[:, None])
    G, n, k = len(u), len(y), 2
    V = XtX_inv @ (S.T @ S) @ XtX_inv * G / (G - 1) * (n - 1) / (n - k)
    se = float(np.sqrt(V[1, 1]))
    t = float(b[1] / se)
    return {"b": float(b[1]), "a": float(b[0]), "se": se, "t": t, "p_gt": float(stats.t.sf(t, G - 1)),
            "p_lt": float(stats.t.cdf(t, G - 1)), "n": int(n), "clusters": int(G)}


def symbol_blocks(sym: str, sats: np.ndarray, tier_row: np.ndarray, d0: int) -> list[dict]:
    p = DCX / "raw" / "k5" / f"{sym}.parquet"
    if not p.exists():
        return []
    k = pl.read_parquet(p, columns=["ts", "close"]).sort("ts")
    ts, cl = k["ts"].to_numpy(), k["close"].to_numpy()
    idx = {int(t): i for i, t in enumerate(ts)}

    def px(t_end):                                         # close of the bar ending at t_end
        i = idx.get(int(t_end - FIVE))
        return cl[i] if i is not None else np.nan

    def rv(a, b):
        lo, hi = np.searchsorted(ts, a - FIVE), np.searchsorted(ts, b - FIVE, side="right")
        seg = cl[lo:hi]
        if len(seg) < 0.8 * (b - a) / FIVE + 1:
            return np.nan
        r = np.diff(np.log(seg))
        return float((r * r).sum())

    out = []
    for s in sats:
        day = (s - d0) // DAY
        tier = int(tier_row[day]) if 0 <= day < len(tier_row) else 0
        pa, pm, pe = px(s), px(s + DAY + 12 * H), px(s + 2 * DAY)
        out.append({"sym": sym, "sat": int(s), "tier": tier, "A": np.log(pm / pa), "B": np.log(pe / pm),
                    "rv_sun": rv(s + DAY + 18 * H, s + 2 * DAY), "rv_sat": rv(s + 18 * H, s + DAY)})
    # standardise by the trailing 8-weekend rms of the same block
    A = np.array([o["A"] for o in out])
    B = np.array([o["B"] for o in out])
    for i, o in enumerate(out):
        for key, v in (("A", A), ("B", B)):
            w = v[max(0, i - 8):i]
            w = w[np.isfinite(w)]
            o[f"{key}s"] = o[key] / np.sqrt(np.mean(w ** 2)) if len(w) >= 6 and np.mean(w ** 2) > 0 else np.nan
    return [o for o in out if o["tier"] in (1, 2, 3)]


def run() -> dict:
    z = np.load(DCX / "tiers.npz")
    codes, names, d0 = z["codes"], [str(s) for s in z["symbols"]], int(z["day0_ms"])
    sats = saturdays()
    rows = []
    for i, s in enumerate(names):
        if "SPY" in s.upper() or not np.isin(codes[i], (1, 2, 3)).any():
            continue
        rows += symbol_blocks(s, sats, codes[i], d0)
    refuse_spy([r["sym"] for r in rows])
    df = pl.DataFrame(rows)
    df = df.filter(pl.col("As").is_finite() & pl.col("Bs").is_finite())
    out: dict = {"n_rows": df.height, "n_symbols": df["sym"].n_unique()}
    for seg, flt in (("is", pl.col("sat") < CUT_MS), ("ho", pl.col("sat") >= CUT_MS)):
        d = df.filter(flt)
        res = {}
        for lab, dd in (("ex_btc", d.filter(pl.col("sym") != "BTCUSDT")), ("all", d), ("btc_only", d.filter(pl.col("sym") == "BTCUSDT"))):
            if dd.height < 20:
                continue
            y, x = dd["Bs"].to_numpy(), dd["As"].to_numpy()
            r = {"by_symbol": cluster_ols(y, x, dd["sym"].to_numpy()) if dd["sym"].n_unique() > 2 else None,
                 "by_weekend": cluster_ols(y, x, dd["sat"].to_numpy()),
                 "n_weekends": dd["sat"].n_unique(), "n_symbols": dd["sym"].n_unique(),
                 "hit_same_sign": float(np.mean(np.sign(y) == np.sign(x)))}
            for t in (1, 2, 3):
                q = dd.filter(pl.col("tier") == t)
                if q.height >= 30 and q["sat"].n_unique() > 5:
                    r[f"tier{t}_by_weekend"] = cluster_ols(q["Bs"].to_numpy(), q["As"].to_numpy(), q["sat"].to_numpy())
            res[lab] = r
        # vol part
        v = d.filter(pl.col("rv_sun").is_finite() & pl.col("rv_sat").is_finite() & (pl.col("rv_sun") > 0) & (pl.col("rv_sat") > 0))
        for lab, vv in (("ex_btc", v.filter(pl.col("sym") != "BTCUSDT")), ("all", v)):
            lr = vv.with_columns((pl.col("rv_sun").log() - pl.col("rv_sat").log()).alias("lr")).group_by("sat").agg(
                pl.col("lr").mean()).sort("sat")
            res[f"vol_{lab}"] = C.dm(lr["lr"].to_numpy()) if lr.height >= 10 else None
            if res[f"vol_{lab}"]:
                res[f"vol_{lab}"]["ratio"] = float(np.exp(res[f"vol_{lab}"]["mean"]))
        out[seg] = res
    i = out["is"]["ex_btc"]["by_symbol"]
    h = out["ho"]["all"]["by_symbol"]
    if i["b"] > 0 and i["p_gt"] < 0.05:
        vi = "supports"
    elif i["b"] < 0 and i["p_lt"] < 0.05:
        vi = "contradicts"
    else:
        vi = "inconclusive"
    vh = "supports" if (vi == "supports" and h["b"] > 0) else ("contradicts" if (vi == "contradicts" and h["b"] < 0)
                                                               else "inconclusive")
    out["verdict"] = {"llm_in_sample": vi, "clean_holdout": vh}
    C.save_json("h11.json", out)
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run"])
    ap.parse_args(argv)
    print(run()["verdict"])


if __name__ == "__main__":
    main()
