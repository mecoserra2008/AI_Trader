"""WKD: weekend x carried-over volatility (program BIAS part A, block WKD, H-WKD-1..4).

Registered before any data run: research/hypotheses.yaml block WKD (shared definitions in its header comment); diary
"WKD design registered before results" (2026-12-06). Research only: no orders, no venue calls; the LLM layer is never
tested here.

    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.wkd_study run [--as-of ISO]      # per-symbol tables
    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.wkd_study analyse [--record]     # statistics, verdicts

Definitions (fixed in the registration):
* W = Fri 22:00 UTC -> Sun 23:00 UTC (49 1h bars), T = Mon 00:00 -> Fri 22:00 UTC before it (118 bars).
* RV = mean squared 1h log return per hour; B = median daily RV per hour over the 90 complete UTC days before the
  Friday; q = RV_T / B; state HV / MID / LV from the symbol's expanding 1/3 and 2/3 quantiles of q over strictly
  earlier weekends (>= 26 of them).
* Spec A = STRESS zoo_ensemble (equal-weight 21-variant 4h zoo), theta 0.30, exit at s * side <= 0, 4 sigma exchange
  stop, peg entry / taker exit, funding paid; R = stress.r_net. Closed trades only (D7b).
* Weekday entry states (H-WKD-3): q_t = RV over the trailing 118 non-W hours before the entry / B of the entry date,
  classified with the same symbol's thresholds from weekends whose W started before the entry.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from datetime import UTC, date, datetime, timedelta
from pathlib import Path as FsPath
from typing import Any

import numpy as np
import polars as pl

ROOT = FsPath(__file__).resolve().parents[3]
OUT = ROOT / "data" / "research" / "wkd"
SEED = 20261206
N_BOOT = 5000
BLOCK = 4.0
MIN_PAST = 26
W_START_H = 22          # Friday hour (UTC) the window opens
W_BARS = 49
T_BARS = 118
NI_MARGIN = 0.10        # H-WKD-3 non-inferiority margin (R)
H_MS = 3_600_000
STATES = ("LV", "MID", "HV")


# ====================================================================== window geometry (pure)
def weekend_start(friday: date) -> datetime:
    return datetime(friday.year, friday.month, friday.day, W_START_H, tzinfo=UTC)


def in_window_ms(ms: np.ndarray) -> np.ndarray:
    """True where an epoch-ms time lies in some W = [Fri 22:00, Sun 23:00) UTC."""
    ms = np.asarray(ms, dtype=np.int64)
    # 1970-01-01 was a Thursday; minutes since Thu 00:00 modulo one week.
    m = ((ms // 60_000) % (7 * 1440)).astype(np.int64)
    lo = 1 * 1440 + W_START_H * 60            # Fri 22:00
    hi = 3 * 1440 + 23 * 60                   # Sun 23:00
    return (m >= lo) & (m < hi)


def friday_of_ms(ms: np.ndarray) -> np.ndarray:
    """Friday date (datetime64[D]) of the W containing each time (only meaningful where in_window_ms)."""
    ms = np.asarray(ms, dtype=np.int64)
    d = (ms // 86_400_000).astype("datetime64[D]")
    wd = (d.astype(np.int64) + 3) % 7         # Mon = 0 ... Fri = 4, Sat = 5, Sun = 6
    return d - ((wd - 4) % 7).astype("timedelta64[D]")


def expanding_state(q: np.ndarray, min_past: int = MIN_PAST) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(state, lo, hi) for a chronological q series: thresholds from strictly earlier finite values only."""
    n = len(q)
    lo, hi = np.full(n, np.nan), np.full(n, np.nan)
    st = np.array([""] * n, dtype=object)
    past: list[float] = []
    for i in range(n):
        if len(past) >= min_past:
            lo[i], hi[i] = np.quantile(past, [1 / 3, 2 / 3])
            if np.isfinite(q[i]):
                st[i] = "HV" if q[i] > hi[i] else ("LV" if q[i] < lo[i] else "MID")
        if np.isfinite(q[i]):
            past.append(float(q[i]))
    return st, lo, hi


def classify(q: float, lo: float, hi: float) -> str:
    if not (np.isfinite(q) and np.isfinite(lo) and np.isfinite(hi)):
        return ""
    return "HV" if q > hi else ("LV" if q < lo else "MID")


def variance_ratio(r: np.ndarray) -> float:
    r = r[np.isfinite(r)]
    s2 = float(np.sum(r * r))
    return float(np.sum(r) ** 2 / s2) if s2 > 0 else float("nan")


def lag1(r: np.ndarray) -> float:
    r = r[np.isfinite(r)]
    if len(r) < 10:
        return float("nan")
    a, b = r[:-1] - r[:-1].mean(), r[1:] - r[1:].mean()
    den = math.sqrt(float(np.sum(a * a) * np.sum(b * b)))
    return float(np.sum(a * b) / den) if den > 0 else float("nan")


# ====================================================================== per-symbol tables
def daily_baseline(ts_ms: np.ndarray, r: np.ndarray) -> dict[date, float]:
    """date D -> median daily RV per hour over the 90 calendar days [D-90, D-1] (complete days, >= 60 of them)."""
    d = (ts_ms // 86_400_000).astype("datetime64[D]")
    df = (pl.DataFrame({"d": d.astype("datetime64[ms]"), "r2": r * r, "ok": np.isfinite(r)})
          .with_columns(pl.col("d").cast(pl.Date))
          .group_by("d").agg(pl.col("r2").filter(pl.col("ok")).mean().alias("rv"), pl.col("ok").sum().alias("n")).sort("d"))
    df = df.filter(pl.col("n") >= 22)
    if df.height == 0:
        return {}
    cal = pl.DataFrame({"d": pl.date_range(df["d"].min(), df["d"].max() + timedelta(days=1), "1d", eager=True)})
    full = cal.join(df.select("d", "rv"), on="d", how="left").sort("d")
    rv = full["rv"].to_numpy().astype(float)
    out: dict[date, float] = {}
    days = full["d"].to_list()
    for i, dd in enumerate(days):
        win = rv[max(0, i - 90):i]
        win = win[np.isfinite(win)]
        if len(win) >= 60:
            out[dd] = float(np.median(win))
    return out


def weekend_rows(sym: str, ts_ms: np.ndarray, r: np.ndarray, base: dict[date, float], as_of: datetime) -> pl.DataFrame:
    """One row per complete W: RV_T, RV_W, B, q, VR_W, lag-1 autocorrelation (states added later)."""
    pos = {int(t): i for i, t in enumerate(ts_ms)}
    first = datetime.fromtimestamp(int(ts_ms[0]) / 1000, UTC).date()
    fri = first + timedelta(days=(4 - first.weekday()) % 7 + 7)
    rows = []
    as_ms = int(as_of.timestamp() * 1000)
    while True:
        ws = weekend_start(fri)
        w0 = int(ws.timestamp() * 1000)
        if w0 + W_BARS * H_MS > as_ms:
            break
        t0 = w0 - T_BARS * H_MS
        iw = [pos.get(w0 + k * H_MS) for k in range(W_BARS)]
        it = [pos.get(t0 + k * H_MS) for k in range(T_BARS)]
        rw = np.array([r[i] if i is not None else np.nan for i in iw])
        rt = np.array([r[i] if i is not None else np.nan for i in it])
        okw, okt = np.isfinite(rw).sum(), np.isfinite(rt).sum()
        b = base.get(fri, float("nan"))
        if okw >= 0.9 * W_BARS and okt >= 0.9 * T_BARS and np.isfinite(b) and b > 0:
            rv_w, rv_t = float(np.nanmean(rw * rw)), float(np.nanmean(rt * rt))
            rows.append({"symbol": sym, "friday": fri, "w0_ms": w0, "rv_t": rv_t, "rv_w": rv_w, "base": b, "q": rv_t / b,
                         "vr": variance_ratio(rw), "ac1": lag1(rw), "ret_w": float(np.nansum(rw))})
        fri += timedelta(days=7)
    return pl.DataFrame(rows)


def add_states(wk: pl.DataFrame) -> pl.DataFrame:
    if wk.height == 0:
        return wk
    wk = wk.sort("friday")
    st, lo, hi = expanding_state(wk["q"].to_numpy().astype(float))
    return wk.with_columns(pl.Series("state", st.astype(str)), pl.Series("q_lo", lo), pl.Series("q_hi", hi))


def trade_states(tr: pl.DataFrame, wk: pl.DataFrame, ts_ms: np.ndarray, r: np.ndarray, base: dict[date, float]) -> pl.DataFrame:
    """Per trade: weekend flag, the Friday of its W, q at entry and its state (weekend: the W's state)."""
    ems = tr["entry_ms"].to_numpy().astype(np.int64)
    inw = in_window_ms(ems)
    fr = friday_of_ms(ems)
    wmap = {row["friday"]: row for row in wk.iter_rows(named=True)}
    # trailing non-W hours (bars whose open is outside W), cumulative sums over that subsequence
    nonw = ~in_window_ms(ts_ms)
    r2 = np.where(np.isfinite(r), r * r, 0.0)
    ok = np.isfinite(r).astype(float)
    cs = np.concatenate([[0.0], np.cumsum(np.where(nonw, r2, 0.0))])
    cn = np.concatenate([[0.0], np.cumsum(np.where(nonw, ok, 0.0))])
    cidx = np.concatenate([[0], np.cumsum(nonw.astype(np.int64))])   # number of non-W bars among the first k bars
    nw_pos = np.flatnonzero(nonw)                                     # bar index of the j-th non-W bar
    w0 = wk["w0_ms"].to_numpy().astype(np.int64)
    q_out, st_out, fri_out = np.full(len(ems), np.nan), [], []
    for j, (e, w) in enumerate(zip(ems, inw, strict=True)):
        if w:
            f = fr[j].astype(object)
            row = wmap.get(f)
            fri_out.append(f)
            if row is None:
                st_out.append("")
                continue
            q_out[j] = row["q"]
            st_out.append(row["state"])
            continue
        fri_out.append(None)
        k = int(np.searchsorted(ts_ms, e - H_MS, side="right"))      # bars with open <= e - 1h (closed by e)
        m = int(cidx[k])
        if m < T_BARS:
            st_out.append("")
            continue
        a = int(nw_pos[m - T_BARS])
        b_end = int(nw_pos[m - 1]) + 1
        n_ok = cn[b_end] - cn[a]
        if n_ok < 0.9 * T_BARS:
            st_out.append("")
            continue
        rv = (cs[b_end] - cs[a]) / n_ok
        dd = datetime.fromtimestamp(int(e) / 1000, UTC).date()
        bb = base.get(dd, float("nan"))
        q = rv / bb if np.isfinite(bb) and bb > 0 else float("nan")
        q_out[j] = q
        past = np.flatnonzero(w0 < e)
        if len(past) == 0:
            st_out.append("")
            continue
        # thresholds known before this entry: those stored for the next weekend = quantiles over weekends <= past[-1]
        nxt = int(past[-1]) + 1
        if nxt < wk.height:
            lo, hi = wk["q_lo"][nxt], wk["q_hi"][nxt]
        else:
            qs = wk["q"].to_numpy()[: nxt]
            qs = qs[np.isfinite(qs)]
            lo, hi = (np.quantile(qs, [1 / 3, 2 / 3]) if len(qs) >= MIN_PAST else (np.nan, np.nan))
        st_out.append(classify(q, float(lo) if lo is not None else np.nan, float(hi) if hi is not None else np.nan))
    return tr.with_columns(pl.Series("in_w", inw), pl.Series("friday", fri_out, dtype=pl.Date), pl.Series("q", q_out),
                           pl.Series("state", st_out, dtype=pl.Utf8))


def run_symbol(sym: str, as_of_iso: str) -> dict[str, Any]:
    from ai_trader.research import stress as S

    t0 = time.time()
    as_of = datetime.fromisoformat(as_of_iso)
    ctx = S.load_ctx(sym, as_of, need_rb=False)
    if ctx is None:
        return {"symbol": sym, "skipped": "too little history"}
    f1 = ctx.f1.sort("event_ts")
    ts_ms = f1["event_ts"].dt.epoch("ms").to_numpy().astype(np.int64)
    r = f1["ret"].to_numpy().astype(float)
    base = daily_baseline(ts_ms, r)
    wk = add_states(weekend_rows(sym, ts_ms, r, base, as_of))
    u = S.units()["zoo_ensemble"]
    tr = S.run_unit(ctx, u, S.base_params("zoo_ensemble"))
    df = S._norm(S.annotate(tr, ctx, "zoo_ensemble", "base"))
    if df.height:
        df = df.with_columns(pl.Series("r", S.r_net(df)), pl.col("entry_ts").dt.epoch("ms").alias("entry_ms"))
        df = trade_states(df, wk, ts_ms, r, base)
    OUT.mkdir(parents=True, exist_ok=True)
    wk.write_parquet(OUT / f"wk_{sym}.parquet")
    df.write_parquet(OUT / f"tr_{sym}.parquet")
    # current (possibly incomplete) weekend: state of the latest Friday whose T is complete
    cur = current_state(sym, ts_ms, r, base, wk, as_of)
    sig = S.signal_of("zoo_ensemble", ctx.f4, S.base_params("zoo_ensemble"))
    cur.update({"zoo_s": float(sig[-1]) if len(sig) else float("nan"), "zoo_ts": str(ctx.f4["close_ts"][-1]),
                "open_trade": next(({"side": int(t["side"]), "entry_ts": str(t["entry_ts"]), "r_mark": float(t["r"])}
                                    for t in df.filter(pl.col("why") == "end").iter_rows(named=True)), None) if df.height else None})
    (OUT / f"cur_{sym}.json").write_text(json.dumps(cur, default=str), encoding="utf-8")
    return {"symbol": sym, "weekends": wk.height, "trades": df.height, "seconds": round(time.time() - t0, 1)}


def current_state(sym: str, ts_ms: np.ndarray, r: np.ndarray, base: dict[date, float], wk: pl.DataFrame, as_of: datetime) -> dict:
    d = as_of.date()
    fri = d - timedelta(days=(d.weekday() - 4) % 7)
    w0 = int(weekend_start(fri).timestamp() * 1000)
    if w0 > as_of.timestamp() * 1000:
        fri -= timedelta(days=7)
        w0 = int(weekend_start(fri).timestamp() * 1000)
    pos = {int(t): i for i, t in enumerate(ts_ms)}
    rt = np.array([r[pos[w0 - (T_BARS - k) * H_MS]] if (w0 - (T_BARS - k) * H_MS) in pos else np.nan for k in range(T_BARS)])
    b = base.get(fri, float("nan"))
    q = float(np.nanmean(rt * rt)) / b if np.isfinite(b) and b > 0 else float("nan")
    past = wk.filter(pl.col("w0_ms") < w0)["q"].to_numpy()
    past = past[np.isfinite(past)]
    lo, hi = (np.quantile(past, [1 / 3, 2 / 3]) if len(past) >= MIN_PAST else (np.nan, np.nan))
    pct = float((past < q).mean()) if len(past) else float("nan")
    rw = np.array([r[pos[w0 + k * H_MS]] for k in range(W_BARS) if (w0 + k * H_MS) in pos])
    return {"symbol": sym, "friday": str(fri), "q": q, "q_pct_past": pct, "q_lo": float(lo), "q_hi": float(hi),
            "state": classify(q, float(lo), float(hi)), "rv_t_ann": math.sqrt(float(np.nanmean(rt * rt)) * 24 * 365),
            "w_bars_so_far": int(len(rw)), "rv_w_so_far_ann": math.sqrt(float(np.mean(rw * rw)) * 24 * 365) if len(rw) else float("nan"),
            "ret_w_so_far": float(np.sum(rw)) if len(rw) else float("nan")}


# ====================================================================== statistics
def _seg_of(d: date) -> str:
    from ai_trader.research.evaluate import knowledge_cutoff

    return "llm_in_sample" if datetime(d.year, d.month, d.day, tzinfo=UTC) < knowledge_cutoff() else "clean_holdout"


def boot_idx(n: int, seed: int = SEED, n_boot: int = N_BOOT, block: float = BLOCK) -> np.ndarray:
    from ai_trader.sim.resample import stationary_indices

    return stationary_indices(n, n, block, n_boot, np.random.default_rng(seed))


def _p_one(boot: np.ndarray, null: float, greater: bool) -> float:
    b = boot[np.isfinite(boot)]
    if len(b) == 0:
        return float("nan")
    return float(np.mean(b <= null) if greater else np.mean(b >= null))


def unit_sums(t: pl.DataFrame, unit_col: str, units: list, mask_col: str | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(sum R, n) per unit on a fixed grid of units."""
    ix = {u: i for i, u in enumerate(units)}
    s, n = np.zeros(len(units)), np.zeros(len(units))
    for u, rr in zip(t[unit_col].to_list(), t["r"].to_numpy(), strict=True):
        i = ix.get(u)
        if i is not None and np.isfinite(rr):
            s[i] += rr
            n[i] += 1
    return s, n


def wkd1(wk: pl.DataFrame) -> dict:
    from ai_trader.research.trend_spec import dk_ols
    from scipy.stats import norm

    w = wk.filter(pl.col("q").is_finite() & (pl.col("q") > 0) & (pl.col("rv_w") > 0)).sort("friday")
    y = np.log(w["rv_w"].to_numpy() / w["base"].to_numpy())
    x = np.log(w["q"].to_numpy())
    fr = w["friday"].to_numpy()
    _, day = np.unique(fr, return_inverse=True)
    fit = dk_ols(np.column_stack([np.ones(len(x)), x]), y, day, lag=4)
    b, se, t = fit["b"][1], fit["se"][1], fit["t"][1]
    per = {}
    for s in STATES:
        g = w.filter(pl.col("state") == s)
        if g.height:
            per[s] = {"n": g.height, "median_rvW_over_rvT": float(np.median(g["rv_w"] / g["rv_t"])),
                      "median_rvW_over_B": float(np.median(g["rv_w"] / g["base"])), "share_rvW_gt_B": float((g["rv_w"] > g["base"]).mean())}
    return {"b": b, "se": se, "t": t, "p": float(norm.sf(t)), "a": fit["b"][0], "n": fit["n"], "weekends": fit["days"], "by_state": per}


def wkd2(tr: pl.DataFrame, fridays: list) -> dict:
    t = tr.filter(pl.col("in_w") & pl.col("state").is_in(["HV", "LV", "MID"]))
    sh, nh = unit_sums(t.filter(pl.col("state") == "HV"), "friday", fridays)
    sl, nl = unit_sums(t.filter(pl.col("state") == "LV"), "friday", fridays)
    sm, nm = unit_sums(t.filter(pl.col("state") == "MID"), "friday", fridays)
    idx = boot_idx(len(fridays))
    with np.errstate(invalid="ignore", divide="ignore"):
        mh = sh.sum() / nh.sum() if nh.sum() else float("nan")
        ml = sl.sum() / nl.sum() if nl.sum() else float("nan")
        bh = sh[idx].sum(1) / nh[idx].sum(1)
        bl = sl[idx].sum(1) / nl[idx].sum(1)
    d, bd = mh - ml, bh - bl
    return {"delta": d, "p": _p_one(bd, 0.0, True), "ci": np.nanpercentile(bd, [2.5, 97.5]).tolist(),
            "mean_hv": mh, "ci_hv": np.nanpercentile(bh, [2.5, 97.5]).tolist(), "p_hv_le0": _p_one(bh, 0.0, True), "n_hv": int(nh.sum()),
            "mean_lv": ml, "n_lv": int(nl.sum()), "mean_mid": (sm.sum() / nm.sum()) if nm.sum() else float("nan"), "n_mid": int(nm.sum()),
            "weekends_with_hv_trades": int((nh > 0).sum()), "weekends_with_lv_trades": int((nl > 0).sum()), "weekends": len(fridays),
            "boot_finite_share": float(np.isfinite(bd).mean())}


def wkd3(tr: pl.DataFrame) -> dict:
    t = tr.filter(pl.col("state").is_in(list(STATES))).with_columns(
        pl.col("entry_ts").dt.truncate("1w").dt.date().alias("week"))
    weeks = sorted(set(t["week"].to_list()))
    idx = boot_idx(len(weeks), seed=SEED + 3)
    parts = {}
    for s in STATES:
        for w, lab in ((True, "we"), (False, "wd")):
            parts[(s, lab)] = unit_sums(t.filter((pl.col("state") == s) & (pl.col("in_w") == w)), "week", weeks)

    def stat(ix: np.ndarray | None) -> np.ndarray | float:
        tot_we: Any = 0.0
        acc: Any = 0.0
        vals = []
        for s in STATES:
            swe, nwe = parts[(s, "we")]
            swd, nwd = parts[(s, "wd")]
            if ix is None:
                a, b_, c, d = swe.sum(), nwe.sum(), swd.sum(), nwd.sum()
            else:
                a, b_, c, d = swe[ix].sum(1), nwe[ix].sum(1), swd[ix].sum(1), nwd[ix].sum(1)
            vals.append((a, b_, c, d))
        with np.errstate(invalid="ignore", divide="ignore"):
            for a, b_, c, d in vals:
                diff = np.where((b_ > 0) & (d > 0), a / np.where(b_ > 0, b_, 1) - c / np.where(d > 0, d, 1), 0.0)
                acc = acc + diff * b_
                tot_we = tot_we + np.where((b_ > 0) & (d > 0), b_, 0.0)
            return acc / tot_we

    D = float(stat(None))
    bD = np.asarray(stat(idx))
    raw_we = t.filter(pl.col("in_w"))["r"].mean()
    raw_wd = t.filter(~pl.col("in_w"))["r"].mean()
    cells = {}
    for s in STATES:
        swe, nwe = parts[(s, "we")]
        swd, nwd = parts[(s, "wd")]
        cells[s] = {"we_mean": float(swe.sum() / nwe.sum()) if nwe.sum() else None, "we_n": int(nwe.sum()),
                    "wd_mean": float(swd.sum() / nwd.sum()) if nwd.sum() else None, "wd_n": int(nwd.sum())}
    return {"D": D, "p_ni": _p_one(bD, -NI_MARGIN, True), "ci": np.nanpercentile(bD, [2.5, 97.5]).tolist(),
            "raw_weekend_minus_weekday": (raw_we - raw_wd) if raw_we is not None and raw_wd is not None else None,
            "cells": cells, "weeks": len(weeks)}


def wkd4(wk: pl.DataFrame) -> dict:
    w = wk.filter(pl.col("state").is_in(list(STATES)) & pl.col("vr").is_finite())
    fridays = sorted(set(w["friday"].to_list()))
    ix = {f: i for i, f in enumerate(fridays)}
    sums = {s: (np.zeros(len(fridays)), np.zeros(len(fridays))) for s in STATES}
    for f, s, v in zip(w["friday"].to_list(), w["state"].to_list(), w["vr"].to_numpy(), strict=True):
        sums[s][0][ix[f]] += v
        sums[s][1][ix[f]] += 1
    idx = boot_idx(len(fridays), seed=SEED + 4)
    with np.errstate(invalid="ignore", divide="ignore"):
        m = {s: sums[s][0].sum() / sums[s][1].sum() for s in STATES}
        b = {s: sums[s][0][idx].sum(1) / sums[s][1][idx].sum(1) for s in STATES}
    d4 = m["LV"] - m["HV"]
    bd = b["LV"] - b["HV"]
    ac = {s: float(np.nanmean(w.filter(pl.col("state") == s)["ac1"].to_numpy())) for s in STATES}
    return {"delta4": float(d4), "p": _p_one(bd, 0.0, False), "ci": np.nanpercentile(bd, [2.5, 97.5]).tolist(),
            "vr": {s: float(m[s]) for s in STATES}, "p_vr_lv_ge1": _p_one(b["LV"], 1.0, False),
            "n": {s: int(sums[s][1].sum()) for s in STATES}, "ac1": ac, "weekends": len(fridays)}


def holm(ps: dict[str, float]) -> dict[str, float]:
    items = sorted(((p if np.isfinite(p) else 1.0, k) for k, p in ps.items()))
    m, out, run = len(items), {}, 0.0
    for i, (p, k) in enumerate(items):
        run = max(run, min(1.0, (m - i) * p))
        out[k] = run
    return out


def verdicts(res: dict[str, dict]) -> dict[str, dict[str, str]]:
    """Registered verdict rules (hypotheses.yaml block WKD)."""
    ins, ho = res["llm_in_sample"], res["clean_holdout"]
    v: dict[str, dict[str, str]] = {}
    # H-WKD-1
    pin = ins["H-WKD-1"]["b"] > 0 and ins["H-WKD-1"]["p"] < 0.05
    v["H-WKD-1"] = {"llm_in_sample": "supports" if pin else ("contradicts" if ins["H-WKD-1"]["b"] <= 0 else "inconclusive")}
    h = ho["H-WKD-1"]
    v["H-WKD-1"]["clean_holdout"] = ("supports" if pin and h["b"] > 0 and h["p"] < 0.05 else "contradicts" if h["b"] <= 0 else "inconclusive")
    # H-WKD-2
    a = ins["H-WKD-2"]
    pin = np.isfinite(a["delta"]) and a["delta"] > 0 and a["p"] < 0.05 and a["mean_hv"] > 0
    v["H-WKD-2"] = {"llm_in_sample": "supports" if pin else ("contradicts" if not (a["delta"] > 0) else "inconclusive")}
    h = ho["H-WKD-2"]
    v["H-WKD-2"]["clean_holdout"] = ("supports" if pin and h["delta"] > 0 and h["p"] < 0.05 else
                                     "contradicts" if not (h["delta"] > 0) else "inconclusive")
    # H-WKD-3
    a = ins["H-WKD-3"]
    pin = a["p_ni"] < 0.05
    v["H-WKD-3"] = {"llm_in_sample": "supports" if pin else ("contradicts" if a["D"] <= -NI_MARGIN else "inconclusive")}
    h = ho["H-WKD-3"]
    v["H-WKD-3"]["clean_holdout"] = ("supports" if pin and h["p_ni"] < 0.05 else "contradicts" if h["D"] <= -NI_MARGIN else "inconclusive")
    # H-WKD-4
    a = ins["H-WKD-4"]
    pin = a["delta4"] < 0 and a["p"] < 0.05 and a["vr"]["LV"] < 1
    v["H-WKD-4"] = {"llm_in_sample": "supports" if pin else ("contradicts" if a["delta4"] >= 0 else "inconclusive")}
    h = ho["H-WKD-4"]
    v["H-WKD-4"]["clean_holdout"] = ("supports" if pin and h["delta4"] < 0 and h["p"] < 0.05 else
                                     "contradicts" if h["delta4"] >= 0 else "inconclusive")
    return v


def analyse(record: bool = False) -> dict:
    wk = pl.concat([pl.read_parquet(f) for f in sorted(OUT.glob("wk_*.parquet")) if pl.read_parquet(f).height], how="vertical_relaxed")
    trs = [pl.read_parquet(f) for f in sorted(OUT.glob("tr_*.parquet"))]
    tr = pl.concat([t for t in trs if t.height], how="vertical_relaxed").filter(pl.col("why") != "end")
    wk = wk.with_columns(pl.col("friday").map_elements(_seg_of, return_dtype=pl.Utf8).alias("seg"))
    seg_tr = np.where(tr["in_w"].to_numpy(), [(_seg_of(f) if f is not None else "") for f in tr["friday"].to_list()], tr["seg"].to_list())
    tr = tr.with_columns(pl.Series("seg_wkd", seg_tr))
    res: dict[str, dict] = {}
    for seg in ("llm_in_sample", "clean_holdout"):
        w = wk.filter(pl.col("seg") == seg)
        t = tr.filter(pl.col("seg_wkd") == seg)
        fridays = sorted(set(w["friday"].to_list()))
        res[seg] = {"H-WKD-1": wkd1(w), "H-WKD-2": wkd2(t, fridays), "H-WKD-3": wkd3(t), "H-WKD-4": wkd4(w)}
        ps = {"H-WKD-1": res[seg]["H-WKD-1"]["p"], "H-WKD-2": res[seg]["H-WKD-2"]["p"], "H-WKD-3": res[seg]["H-WKD-3"]["p_ni"],
              "H-WKD-4": res[seg]["H-WKD-4"]["p"]}
        hp = holm(ps)
        for k in ps:
            res[seg][k]["holm_p"] = hp[k]
        res[seg]["_n"] = {"weekends": len(fridays), "symbols": int(w["symbol"].n_unique()), "trades": t.height,
                          "weekend_trades": int(t["in_w"].sum())}
    v = verdicts(res)
    cur = [json.loads(f.read_text(encoding="utf-8")) for f in sorted(OUT.glob("cur_*.json"))]
    out = {"results": res, "verdicts": v, "current": cur, "as_of": json.loads((OUT / "run.json").read_text())["as_of"]}
    (OUT / "results.json").write_text(json.dumps(out, indent=1, default=_js), encoding="utf-8")
    if record:
        from ai_trader.research.hypotheses import record as rec

        for hid in ("H-WKD-1", "H-WKD-2", "H-WKD-3", "H-WKD-4"):
            for seg in ("llm_in_sample", "clean_holdout"):
                m = json.loads(json.dumps(res[seg][hid], default=_js))
                rec(hid, seg, v[hid][seg], m, note="WKD (program BIAS part A); registered verdict rule; Holm over H-WKD-1..4 per segment in holm_p",
                    data=f"Bybit 1h/4h universe L ({res[seg]['_n']['symbols']} perps), {res[seg]['_n']['weekends']} weekends, lake as_of {out['as_of']}; "
                         "src/ai_trader/research/wkd_study.py; data/research/wkd/results.json")
    return out


def _js(o: Any) -> Any:
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (date, datetime)):
        return o.isoformat()
    return str(o)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="wkd_study")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--as-of", default=None)
    r.add_argument("--symbols", nargs="*", default=None)
    a = sub.add_parser("analyse")
    a.add_argument("--record", action="store_true")
    args = ap.parse_args(argv)
    if args.cmd == "run":
        from ai_trader.core.time import now
        from ai_trader.research.trend_zoo_study import UNIVERSE

        as_of = datetime.fromisoformat(args.as_of) if args.as_of else now().replace(minute=0, second=0, microsecond=0)
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / "run.json").write_text(json.dumps({"as_of": as_of.isoformat(), "symbols": args.symbols or list(UNIVERSE)}), encoding="utf-8")
        for sym in args.symbols or list(UNIVERSE):
            try:
                print(json.dumps(run_symbol(sym, as_of.isoformat())), flush=True)
            except Exception as ex:  # noqa: BLE001 - one symbol failing must not stop the panel; logged
                print(json.dumps({"symbol": sym, "error": repr(ex)}), flush=True)
    else:
        out = analyse(record=args.record)
        print(json.dumps({"verdicts": out["verdicts"]}, indent=1))


if __name__ == "__main__":
    main()
