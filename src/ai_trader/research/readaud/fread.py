"""H-AUD-FREAD (primary) and its arms H-AUD-FREAD-7D / -24H / -PRED: does the desk's funding run-rate read-out overstate the
holding cost when the last print sits in its trailing-90-day top or bottom decile?

Read-outs are built exactly as desk/xs.py funding_stats() would build them at the origin (prints with event_ts <= t, the
90-day window, the interval from the spacing of the last two prints, the 7-day mean); d0.repro_vectorised_funding checks
the equality against the live function. Realised cost = the paying side's signed sum of settled rates over (t, t + h].
"""

from __future__ import annotations

import math
import sys
from datetime import timedelta

import numpy as np
import polars as pl

from ai_trader.research.readaud import common as C

DAY = C.DAY
H1 = C.H1
WIN90 = 90 * DAY
WIN7 = 7 * DAY
ALTWK_START = C.ms(C.utc(2024, 12, 1))
HO_LAST_ORIGIN = C.ms(C.utc(2026, 12, 11))
THR = math.log(0.8)          # registered: the read-out overstates by >= 25 % iff median ln(realised / implied) < ln 0.8
PHI_8H = 0.85                # FUNDR published AR(1) per 8 h (fixed a priori, TW-1) for the decay-adjusted cost
DECILE_HI, DECILE_LO = 0.90, 0.10
B_BOOT = 2000
_LAKEF: dict[str, tuple[np.ndarray, np.ndarray]] | None = None


def _lake_series() -> dict[str, tuple[np.ndarray, np.ndarray]]:
    global _LAKEF
    if _LAKEF is None:
        d = C.lake_funding(None, None)
        _LAKEF = {}
        for (s,), g in d.group_by(["symbol"]):
            g = g.sort("event_ts")
            _LAKEF[s] = (g["event_ts"].dt.epoch("ms").to_numpy().astype(np.int64), g["rate"].to_numpy().astype(float))
    return _LAKEF


def merged_series(sym: str, lake_part=True) -> tuple[np.ndarray, np.ndarray]:
    """Lake prints before 2024-12-01 (lake perps) + altwk prints from 2024-12-01; lake-only perps keep the lake series."""
    alt = (C.ALTF / f"{sym}.parquet").is_file()
    lk = _lake_series().get(sym) if lake_part is not False else None
    if alt:
        ts, r = C.altwk_funding(sym)
        if lk is not None:
            m = lk[0] < ALTWK_START
            ts, r = np.r_[lk[0][m], ts[ts >= ALTWK_START]], np.r_[lk[1][m], r[ts >= ALTWK_START]]
        return ts, r
    if lk is not None:
        return lk
    return np.array([], np.int64), np.array([], float)


def origins(ts: np.ndarray) -> np.ndarray:
    """Indices of 00:00 UTC settlements with a full 90-day history before them."""
    ts = np.asarray(ts, np.int64)
    if not len(ts):
        return np.array([], np.int64)
    ok = (ts % DAY == 0) & (ts - ts[0] >= WIN90)
    return np.where(ok)[0]


def origin_features(ts: np.ndarray, r: np.ndarray, idx: np.ndarray, realised: bool = False) -> dict[str, np.ndarray]:
    n_o = len(idx)
    out = {k: np.full(n_o, np.nan) for k in ("pct", "n", "last", "mean_7d", "mean_90", "interval_h", "switch", "n7_exp", "n7_act",
                                            "n24_act", "real7", "real24", "decay7")}
    for j, i in enumerate(idx):
        t = ts[i]
        lo = np.searchsorted(ts, t - WIN90, "right")
        w = r[lo:i + 1]
        last = r[i]
        out["n"][j] = len(w)
        out["pct"][j] = round(float((np.sum(w < last) + 0.5 * np.sum(w == last)) / len(w)), 3)
        out["last"][j] = last
        j7 = np.searchsorted(ts, t - WIN7, "right")
        out["mean_7d"][j] = float(np.mean(r[j7:i + 1]))
        out["mean_90"][j] = float(np.mean(w))
        iv = (ts[i] - ts[i - 1]) / H1 if i > 0 else np.nan
        out["interval_h"][j] = iv
        if not realised:
            continue
        k7 = np.searchsorted(ts, t + WIN7, "right")
        k24 = np.searchsorted(ts, t + DAY, "right")
        sp = np.diff(ts[max(j7 - 1, 0):k7])
        out["switch"][j] = float(len(np.unique(sp)) > 1) if len(sp) else 1.0
        out["n7_exp"][j] = round(168 / iv) if iv > 0 else np.nan
        out["n7_act"][j] = k7 - i - 1
        out["n24_act"][j] = k24 - i - 1
        out["real7"][j] = float(np.sum(r[i + 1:k7]))
        out["real24"][j] = float(np.sum(r[i + 1:k24]))
        if iv > 0:
            n7 = int(round(168 / iv))
            mu = out["mean_90"][j]
            steps = np.arange(1, n7 + 1) * iv / 8.0
            out["decay7"][j] = float(np.sum(mu + PHI_8H ** steps * (last - mu)))
    return out


def segment_of(t: np.ndarray) -> np.ndarray:
    t = np.asarray(t, np.int64)
    s = np.full(len(t), "", dtype=object)
    s[t + WIN7 <= C.CUT_MS] = "IS"
    s[(t >= C.CUT_MS) & (t <= HO_LAST_ORIGIN)] = "HO"
    return s


def build_origins(counts_only: bool = False) -> dict | pl.DataFrame:
    syms = sorted(set(C.altwk_symbols()) | set(_lake_series()))
    rows = []
    cnt = {"symbols": 0, "origins": {"IS": 0, "HO": 0}, "extreme": {"IS": 0, "HO": 0}, "symbols_with_extreme": {"IS": set(), "HO": set()}}
    for sym in syms:
        ts, r = merged_series(sym)
        o = origins(ts)
        if not len(o):
            continue
        seg = segment_of(ts[o])
        keep = seg != ""
        o, seg = o[keep], seg[keep]
        if not len(o):
            continue
        cnt["symbols"] += 1
        f = origin_features(ts, r, o, realised=not counts_only)
        ext = (f["pct"] >= DECILE_HI) | (f["pct"] <= DECILE_LO)
        for sg in ("IS", "HO"):
            m = seg == sg
            cnt["origins"][sg] += int(m.sum())
            cnt["extreme"][sg] += int((m & ext).sum())
            if (m & ext).any():
                cnt["symbols_with_extreme"][sg].add(sym)
        if counts_only:
            continue
        d = {"symbol": [sym] * len(o), "t": ts[o], "seg": list(seg), "src": ["lake" if ts[i] < ALTWK_START else "altwk" for i in o]}
        d.update(f)
        rows.append(pl.DataFrame(d))
    cnt["symbols_with_extreme"] = {k: len(v) for k, v in cnt["symbols_with_extreme"].items()}
    if counts_only:
        return cnt
    return pl.concat(rows, how="vertical_relaxed")


# ------------------------------------------------------------------------------------------------ outcomes (post-registration)
def log_ratio(real: np.ndarray, implied: np.ndarray) -> np.ndarray:
    """ln(realised / implied); realised <= 0 (the payer was paid, or nothing paid) -> -inf (lowest rank); implied must be > 0."""
    real = np.asarray(real, float)
    implied = np.asarray(implied, float)
    y = np.full(len(real), -np.inf)
    pos = real > 0
    y[pos] = np.log(real[pos] / implied[pos])
    return y


def eligible(df: pl.DataFrame) -> pl.DataFrame:
    """Decile extremes, nonzero last, no interval switch in [t - 7 d, t + 7 d], every expected settlement present."""
    return df.filter(((pl.col("pct") >= DECILE_HI) | (pl.col("pct") <= DECILE_LO)) & (pl.col("last") != 0)
                     & (pl.col("switch") == 0) & (pl.col("n7_act") == pl.col("n7_exp")) & pl.col("interval_h").is_finite())


def arm_values(df: pl.DataFrame, arm: str) -> tuple[np.ndarray, np.ndarray]:
    """y and cluster (ISO week of origin) for an arm; drops rows whose implied cost is <= 0 (7D, DECAY)."""
    s = np.sign(df["last"].to_numpy())
    iv = df["interval_h"].to_numpy()
    if arm == "7D_LAST":
        imp, real = np.abs(df["last"].to_numpy()) * 168 / iv, s * df["real7"].to_numpy()
    elif arm == "24H_LAST":
        imp, real = np.abs(df["last"].to_numpy()) * 24 / iv, s * df["real24"].to_numpy()
    elif arm == "7D_MEAN7":
        imp, real = s * df["mean_7d"].to_numpy() * 168 / iv, s * df["real7"].to_numpy()
    elif arm == "7D_DECAY":
        imp, real = s * df["decay7"].to_numpy(), s * df["real7"].to_numpy()
    else:
        raise ValueError(arm)
    ok = imp > 0
    return log_ratio(real[ok], imp[ok]), C.iso_week(df["t"].to_numpy()[ok])


def test_median(y: np.ndarray, g: np.ndarray, thr: float = THR, B: int = B_BOOT) -> dict:
    if len(y) < 30:
        return {"n": int(len(y)), "median": float(np.median(y)) if len(y) else None, "p_reg": None, "p_opp": None}
    draws = C.boot_median(y, g, B=B)
    fin = draws[np.isfinite(draws)]
    med = float(np.median(y))
    return {"n": int(len(y)), "clusters": int(len(np.unique(g))), "median": med, "ratio_median": float(math.exp(med)) if np.isfinite(med) else 0.0,
            "ci90": [float(np.quantile(draws, 0.05)), float(np.quantile(draws, 0.95))] if len(fin) == len(draws) else None,
            "share_nonpositive_real": float(np.mean(~np.isfinite(y))), "p_reg": C.p_le(draws, thr), "p_opp": C.p_ge(draws, thr),
            "mean_abs_finite": float(np.mean(np.abs(y[np.isfinite(y)]))) if np.isfinite(y).any() else None}


def study() -> dict:
    df = build_origins()
    df.write_parquet(C.OUT / "fread_origins.parquet")
    el = eligible(df)
    res = {"counts": {"origins": df.group_by("seg").len().to_dicts(), "eligible": el.group_by("seg").len().to_dicts(),
                      "excluded_switch": df.filter((pl.col("switch") == 1) & ((pl.col("pct") >= DECILE_HI) | (pl.col("pct") <= DECILE_LO))).group_by("seg").len().to_dicts(),
                      "excluded_missing_settlements": df.filter((pl.col("n7_act") != pl.col("n7_exp")) & (pl.col("switch") == 0)).group_by("seg").len().to_dicts()}}
    for arm in ("7D_LAST", "24H_LAST", "7D_MEAN7", "7D_DECAY"):
        res[arm] = {}
        for sg in ("IS", "HO"):
            y, g = arm_values(el.filter(pl.col("seg") == sg), arm)
            res[arm][sg] = test_median(y, g)
            # descriptive splits: side of the payer, top vs bottom decile, source
        res[arm]["by_decile"] = {}
        for sg in ("IS", "HO"):
            for nm, cond in (("top", pl.col("pct") >= DECILE_HI), ("bottom", pl.col("pct") <= DECILE_LO)):
                y, g = arm_values(el.filter((pl.col("seg") == sg) & cond), arm)
                res[arm]["by_decile"][f"{sg}_{nm}"] = {"n": int(len(y)), "median": float(np.median(y)) if len(y) else None}
    # descriptive: interval mix and the read-out level
    res["desc"] = {"interval_mix": el.group_by(["seg", "interval_h"]).len().sort(["seg", "interval_h"]).to_dicts(),
                   "median_abs_ann_pct_last": {sg: float(np.median(np.abs(el.filter(pl.col("seg") == sg)["last"].to_numpy() * 24
                                                                           / el.filter(pl.col("seg") == sg)["interval_h"].to_numpy() * 365 * 100)))
                                               for sg in ("IS", "HO")}}
    C.save("fread.json", res)
    return res


# ------------------------------------------------------------------------------------------------ snapshot arm (PRED)
PART_B = C.utc(2026, 12, 21)


def pred_study() -> dict:
    """Recorded xs.json tokens of lake perps with printed pct >= 0.90 or <= 0.10 and a nonzero predicted rate: realised
    next-24 h funding of the paying side (sign of predicted) against |predicted| x 24 / interval_h (ann_pct_predicted / 365).
    Part A = snapshots before 2026-12-21, Part B = from 2026-12-21 (the premise step found almost no snapshots before 12-06)."""
    series: dict[str, tuple[np.ndarray, np.ndarray, int]] = {}
    lk = _lake_series()

    def ser(sym):
        if sym not in series:
            if sym in lk:                       # lake perps only: funding on disk through 2026-12-29 for both parts
                ts, r = lk[sym]
                series[sym] = (ts, r, int(ts[-1]))
            else:
                series[sym] = (np.array([], np.int64), np.array([]), 0)
        return series[sym]

    rows = []
    n_tok = n_ext = n_nodata = 0
    for _s, d in C.iter_xs():
        a = C.datetime.fromisoformat(d["as_of"])
        t = C.ms(a)
        for tok in d["tokens"]:
            fu = tok["funding"]
            n_tok += 1
            if fu.get("status") != "ok" or fu.get("pct") is None or not fu.get("predicted") or not fu.get("interval_h"):
                continue
            if not (fu["pct"] >= DECILE_HI or fu["pct"] <= DECILE_LO):
                continue
            n_ext += 1
            ts, r, end = ser(tok["symbol"])
            if not len(ts) or t + DAY > end:
                n_nodata += 1
                continue
            m = (ts > t) & (ts <= t + DAY)
            s = math.copysign(1.0, fu["predicted"])
            rows.append({"symbol": tok["symbol"], "t": t, "part": "A" if a < PART_B else "B", "asset_class": tok["asset_class"],
                         "implied": abs(fu["predicted"]) * 24 / fu["interval_h"], "real": s * float(r[m].sum()), "n_set": int(m.sum()),
                         "src": "lake" if tok["symbol"] in lk else "altwk"})
    df = pl.DataFrame(rows)
    res = {"tokens": n_tok, "extreme": n_ext, "no_data": n_nodata, "rows": df.height}
    for part in ("A", "B"):
        x = df.filter(pl.col("part") == part)
        y = log_ratio(x["real"].to_numpy(), x["implied"].to_numpy())
        res[part] = test_median(y, C.day_id(x["t"].to_numpy()))
        res[part]["symbols"] = x["symbol"].n_unique()
    df.write_parquet(C.OUT / "fread_pred.parquet")
    C.save("fread_pred.json", res)
    return res


if __name__ == "__main__":
    which = sys.argv[1:] or ["study", "pred"]
    if "study" in which:
        print(study())
    if "pred" in which:
        print(pred_study())
    _ = timedelta
