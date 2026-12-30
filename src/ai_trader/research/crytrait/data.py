"""CRYTRAIT panels (frozen at the premise commit): allperp daily (crypto types only), TRX C 4h, the lake's crypto 1h bars, and
the per coin-half tables the tests read.

Return rule everywhere: r = ln(close_t / close_{t-1}) only when the previous bar opens exactly one step earlier; bars opening
within BURN_D days of the perp's launch_ms are dropped (listing-day partial bars and price discovery), and so is a closed
perp's last bar when it ends before the bar would close. A daily bar is used only when ts + 1 day <= the allperp universe's
as_of (complete bars). Weekend = the UTC Saturday / Sunday of the bar's open.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta

import numpy as np
import polars as pl

from ai_trader.research.crytrait import common as C

LAKE_AS_OF = datetime(2026, 12, 30, 1, 0, tzinfo=UTC)
LAKE_END = C.ms(2026, 12, 29)
DAILY_END = C.ms(2026, 12, 29)            # daily bars must close by 2026-12-29 00:00 UTC (allperp is refreshed daily by DATAOPS)
SNAP = C.OUT / "panel_daily.parquet"      # the premise's snapshot of the crypto daily panel; the run reads it (sha256-pinned)


def universe() -> dict:
    return json.loads((C.ALLPERP / "universe.json").read_text(encoding="utf-8"))


def _returns(t: np.ndarray, c: np.ndarray, step: int) -> tuple[np.ndarray, np.ndarray]:
    """Log returns with a contiguity flag: r[i] = ln(c[i] / c[i - 1]) iff t[i] - t[i - 1] == step and both closes > 0."""
    r = np.full(len(t), np.nan)
    if len(t) > 1:
        ok = (np.diff(t) == step) & (c[1:] > 0) & (c[:-1] > 0)
        r[1:][ok] = np.log(c[1:][ok] / c[:-1][ok])
    return r, np.isfinite(r)


def _trim(t: np.ndarray, launch_ms, end_ms, step: int, burn: bool) -> np.ndarray:
    keep = np.ones(len(t), bool)
    if burn and launch_ms:
        keep &= t >= int(launch_ms) + C.BURN_D * C.DAY
    if end_ms:
        keep &= t + step <= int(end_ms)
    return keep


# ============================================================================ allperp daily
def daily_panel(types=C.CRYPTO_TYPES, burn: bool = True, end_ms: int = DAILY_END) -> pl.DataFrame:
    """Stacked allperp daily rows: sym, t, r (log return, NaN if not contiguous), turnover, age_d, closed, type."""
    u = universe()
    as_of = int(datetime.fromisoformat(u["as_of"]).timestamp() * 1000)
    out = []
    for s, m in sorted(u["symbols"].items()):
        typ = m.get("type") or ""
        if types is not None and typ not in types:
            continue
        p = C.ALLPERP / "kline_1d" / f"{s}.parquet"
        if not p.exists():
            continue
        k = pl.read_parquet(p, columns=["ts", "close", "turnover"]).sort("ts").unique("ts", keep="last").sort("ts")
        k = k.filter((pl.col("ts") + C.DAY <= as_of) & (pl.col("ts") + C.DAY <= end_ms))
        if k.height < 2:
            continue
        t = k["ts"].to_numpy().astype(np.int64)
        c = k["close"].to_numpy().astype(float)
        r, _ = _returns(t, c, C.DAY)
        keep = _trim(t, m.get("launch_ms"), m.get("end_ms"), C.DAY, burn)
        if burn:
            # the first kept bar's return would reach back into the burn-in window: drop it too
            first = np.flatnonzero(keep)
            if len(first):
                r[first[0]] = np.nan
        lm = int(m["launch_ms"]) if m.get("launch_ms") else int(t[0])
        closed = bool(m.get("status") != "Trading" or m.get("end_ms") is not None)
        out.append(pl.DataFrame({"sym": s, "t": t[keep], "r": r[keep], "turnover": k["turnover"].to_numpy().astype(float)[keep],
                                 "age_d": (t[keep] - lm) / C.DAY, "closed": closed, "type": typ}))
    return pl.concat(out) if out else pl.DataFrame()


def snapshot_daily() -> dict:
    """Write the crypto daily panel (burn-in applied) to SNAP and return its sha256 (premise only)."""
    P = daily_panel()
    P.write_parquet(C.guard(SNAP), compression="zstd")
    return {"rows": P.height, "symbols": int(P["sym"].n_unique()), "sha256": C.sha256_file(SNAP)}


def load_daily(pr: dict) -> pl.DataFrame:
    """The premise's snapshot, refused unless its sha256 equals premise.json's."""
    if C.sha256_file(SNAP) != pr["panel_daily"]["sha256"]:
        raise SystemExit("CRYTRAIT: panel_daily.parquet does not match premise.json (RB-1)")
    return pl.read_parquet(SNAP)


def pit_counts() -> dict:
    """D-ALLPERP-PIT's eligibility count rebuilt from this module's raw loader (all symbol types, no burn-in, valid bars
    = not filler, >= 30 weekend and >= 60 weekday bars per half, halves as in ideation13.dchecks)."""
    u = universe()
    halves = {"IS1": (C.ms(2024, 12, 1), C.ms(2025, 9, 1)), "IS2": (C.ms(2025, 9, 1), C.ms(2026, 7, 1)),
              "HO1": (C.ms(2026, 7, 1), C.ms(2026, 10, 1)), "HO2": (C.ms(2026, 10, 1), C.ms(2026, 12, 29))}
    rows = []
    for s, m in u["symbols"].items():
        p = C.ALLPERP / "kline_1d" / f"{s}.parquet"
        if not p.exists():
            continue
        k = pl.read_parquet(p).sort("ts")
        t = k["ts"].to_numpy().astype(np.int64)
        o, h, lo_, c, v = (k[x].to_numpy().astype(float) for x in ("open", "high", "low", "close", "volume"))
        valid = ~((o == h) & (h == lo_) & (lo_ == c) & (v == 0))
        wk = C.is_weekend(t)
        closed = m.get("status") != "Trading" or m.get("end_ms") is not None
        r = {"sym": s, "closed": bool(closed), "type": m.get("type") or ""}
        for hk, (a, b) in halves.items():
            mm = (t >= a) & (t < b) & valid
            r[f"wk_{hk}"] = int((mm & wk).sum())
            r[f"wd_{hk}"] = int((mm & ~wk).sum())
        rows.append(r)
    df = pl.DataFrame(rows)

    def el(hk):
        return (pl.col(f"wk_{hk}") >= 30) & (pl.col(f"wd_{hk}") >= 60)

    both_is = df.filter(el("IS1") & el("IS2"))
    both_ho = df.filter(el("HO1") & el("HO2"))
    return {"perps": df.height, "closed": int(df["closed"].sum()), "eligible_per_half": {hk: int(df.filter(el(hk)).height) for hk in halves},
            "eligible_both_IS": both_is.height, "eligible_both_IS_closed": int(both_is["closed"].sum()), "eligible_both_HO": both_ho.height,
            "eligible_both_IS_by_type": dict(both_is.group_by("type").len().iter_rows())}


def half_agg(P: pl.DataFrame, lo: int, hi: int) -> pl.DataFrame:
    """Per symbol over rows with t in [lo, hi) and a finite return: weekend / weekday counts and mean r^2 / mean |r|, the
    controls lvol = ln mean |r| (all valid rows), lturn = ln mean turnover, lage = ln mean age (days), and the trait values."""
    g = P.filter((pl.col("t") >= lo) & (pl.col("t") < hi) & pl.col("r").is_finite())
    g = g.with_columns(pl.Series("wk", C.is_weekend(g["t"].to_numpy())), (pl.col("r") ** 2).alias("r2"), pl.col("r").abs().alias("ra"))
    a = g.group_by("sym").agg(
        pl.col("wk").sum().alias("n_wk"), (~pl.col("wk")).sum().alias("n_wd"),
        pl.col("r2").filter(pl.col("wk")).mean().alias("m2_wk"), pl.col("r2").filter(~pl.col("wk")).mean().alias("m2_wd"),
        pl.col("ra").filter(pl.col("wk")).mean().alias("ma_wk"), pl.col("ra").filter(~pl.col("wk")).mean().alias("ma_wd"),
        pl.col("ra").mean().alias("ma"), pl.col("r2").mean().alias("m2"), pl.col("turnover").mean().alias("turn"),
        pl.col("age_d").mean().alias("age"), pl.col("closed").first().alias("closed"), pl.col("age_d").min().alias("age_min"))
    pos = lambda c: pl.when(pl.col(c) > 0).then(pl.col(c)).otherwise(None)  # noqa: E731
    return a.with_columns(
        (2.0 * (pos("ma_wk").log() - pos("ma_wd").log())).alias("w_abs"), (pos("m2_wk").log() - pos("m2_wd").log()).alias("w_sq"),
        pos("ma").log().alias("lvol"), pos("ma_wd").log().alias("lvol_wd"), pos("turn").log().alias("lturn"), pos("age").log().alias("lage"))


CTRL = ("lvol", "lturn", "lage")            # variance-ratio controls
CTRL_W = ("lvol_wd", "lturn", "lage")       # weekend-ratio controls: the weekday vol level (an all-day level would contain the
                                            # weekend numerator and partial out part of the trait mechanically; premise check)


def wknd_table(P: pl.DataFrame, halves: tuple[int, int, int], fl: dict) -> pl.DataFrame:
    """Coins eligible in both halves (n_wk >= floor_wk and n_wd >= floor_wd per half; finite traits and controls)."""
    lo, mid, hi = halves
    a, b = half_agg(P, lo, mid), half_agg(P, mid, hi)
    j = a.join(b, on="sym", suffix="_2")
    keep = ((pl.col("n_wk") >= fl["wk1"]) & (pl.col("n_wd") >= fl["wd1"]) & (pl.col("n_wk_2") >= fl["wk2"]) & (pl.col("n_wd_2") >= fl["wd2"]))
    for c in ("w_abs", "w_sq") + CTRL_W:
        keep &= pl.col(c).is_finite() & pl.col(f"{c}_2").is_finite()
    return j.filter(keep).sort("sym")


def floors_daily(halves: tuple[int, int, int]) -> dict:
    lo, mid, hi = halves
    c1, c2 = C.calendar_days(lo, mid), C.calendar_days(mid, hi)
    return {"wk1": C.floor(C.SPEC_WK, c1["weekend"]), "wd1": C.floor(C.SPEC_WD, c1["weekday"]),
            "wk2": C.floor(C.SPEC_WK, c2["weekend"]), "wd2": C.floor(C.SPEC_WD, c2["weekday"]), "calendar": [c1, c2]}


def floors_hourly(halves: tuple[int, int, int]) -> dict:
    """1h arm: 75 % of the half's calendar weekend and weekday hours (no ideation floor)."""
    lo, mid, hi = halves
    c1, c2 = C.calendar_days(lo, mid), C.calendar_days(mid, hi)
    f = lambda n: int(np.ceil(C.FLOOR_SHARE * 24 * n))  # noqa: E731
    return {"wk1": f(c1["weekend"]), "wd1": f(c1["weekday"]), "wk2": f(c2["weekend"]), "wd2": f(c2["weekday"]), "calendar": [c1, c2]}


def X(t: pl.DataFrame, suffix: str = "", ctrl: tuple[str, ...] = CTRL) -> np.ndarray:
    return np.column_stack([t[f"{c}{suffix}"].to_numpy() for c in ctrl])


# ============================================================================ variance-ratio tables
def vr_rows(P: pl.DataFrame, lo: int, hi: int, q: int) -> pl.DataFrame:
    """Per symbol over [lo, hi): Lo-MacKinlay VR(q) of the finite returns (gaps break the q-sums), with controls."""
    g = P.filter((pl.col("t") >= lo) & (pl.col("t") < hi)).sort(["sym", "t"])
    rows = []
    for (s,), d in g.group_by("sym", maintain_order=True):
        r = d["r"].to_numpy()
        fin = np.isfinite(r)
        if fin.sum() < 2:
            continue
        rr = r[fin]
        # a finite return starts a new run when the row before it (in the half) was not a finite return
        prev = np.concatenate([[False], fin[:-1]])
        start = (~prev)[fin]
        v = C.lo_mackinlay(rr, start, q)
        ra = np.abs(rr)
        turn = d["turnover"].to_numpy()[fin] if "turnover" in d.columns else np.full(len(rr), np.nan)
        age = d["age_d"].to_numpy()[fin]
        mt, ma, mg = float(np.nanmean(turn)) if np.isfinite(turn).any() else np.nan, float(ra.mean()), float(np.mean(age))
        rows.append({"sym": s, "n": v["n"], "vr": v["vr"], "ln_vr": v["ln_vr"], "z_star": v["z_star"],
                     "lvol": np.log(ma) if ma > 0 else np.nan, "lturn": np.log(mt) if mt > 0 else np.nan, "lage": np.log(mg) if mg > 0 else np.nan,
                     "member_any": bool(d["member"].any()) if "member" in d.columns else None, "closed": bool(d["closed"][0]) if "closed" in d.columns else None})
    return pl.DataFrame(rows) if rows else pl.DataFrame()


def vr_table(P: pl.DataFrame, halves: tuple[int, int, int], q: int, min_n1: int, min_n2: int, member_h1: bool) -> pl.DataFrame:
    lo, mid, hi = halves
    a, b = vr_rows(P, lo, mid, q), vr_rows(P, mid, hi, q)
    if a.height == 0 or b.height == 0:
        return pl.DataFrame()
    j = a.join(b, on="sym", suffix="_2")
    keep = (pl.col("n") >= min_n1) & (pl.col("n_2") >= min_n2)
    if member_h1:
        keep &= pl.col("member_any")
    for c in ("ln_vr", "z_star") + CTRL:
        keep &= pl.col(c).is_finite() & pl.col(f"{c}_2").is_finite()
    return j.filter(keep).sort("sym")


def calendar_bars(lo: int, hi: int, step: int) -> int:
    return int((hi - lo) // step)


def c4_panel(burn: bool = True) -> pl.DataFrame:
    """TRX C 4h rows: sym, t, r, turnover, member (point-in-time DCX tier 1-3 from 2025), age_d (launch from allperp, else the
    symbol's first C bar), closed (allperp status; None if the symbol is not in allperp)."""
    u = universe()["symbols"]
    d = pl.read_parquet(C.C4H, columns=["sym", "ts", "close", "turnover", "member"]).sort(["sym", "ts"])
    out = []
    for (s,), g in d.group_by("sym", maintain_order=True):
        g = g.unique("ts", keep="last").sort("ts")
        t = g["ts"].to_numpy().astype(np.int64)
        c = g["close"].to_numpy().astype(float)
        r, _ = _returns(t, c, C.H4)
        m = u.get(s, {})
        keep = _trim(t, m.get("launch_ms"), m.get("end_ms"), C.H4, burn)
        if burn:
            first = np.flatnonzero(keep)
            if len(first):
                r[first[0]] = np.nan
        lm = int(m["launch_ms"]) if m.get("launch_ms") else int(t[0])
        closed = (m.get("status") != "Trading" or m.get("end_ms") is not None) if m else None
        out.append(pl.DataFrame({"sym": s, "t": t[keep], "r": r[keep], "turnover": g["turnover"].to_numpy().astype(float)[keep],
                                 "member": g["member"].to_numpy()[keep], "age_d": (t[keep] - lm) / C.DAY, "closed": closed,
                                 "in_allperp": bool(m)}))
    return pl.concat(out, how="diagonal_relaxed")


# ============================================================================ lake bars (the 1h arm; the 4h later read)
def lake_panel(syms: list[str], freq: str = "1h", as_of: datetime = LAKE_AS_OF, end_ms: int = LAKE_END, burn: bool = True) -> pl.DataFrame:
    """Lake bybit LAST bars (Lake.read_asof at as_of) for syms: sym, t, r, turnover, age_d, closed; bars closing after end_ms dropped."""
    from ai_trader.storage.lake import Lake

    step = {"1h": C.H1, "4h": C.H4}[freq]
    u = universe()["symbols"]
    lk = Lake()
    lk.con.execute("SET memory_limit = '500MB'")
    lk.con.execute("SET threads = 1")
    out = []
    for s in syms:                          # one symbol per read (the pit dedupe of the whole 1h table does not fit 1 GB)
        g = lk.read_asof("bars", as_of, symbols=[s], filters={"venue": "bybit", "price_type": "last", "freq": freq},
                         columns=["symbol", "event_ts", "close", "turnover"])
        if g.height == 0:
            continue
        g = g.with_columns(pl.col("event_ts").dt.epoch("ms").alias("t")).filter(pl.col("t") + step <= end_ms)
        g = g.sort("t").unique("t", keep="last").sort("t")
        t = g["t"].to_numpy().astype(np.int64)
        c = g["close"].to_numpy().astype(float)
        r, _ = _returns(t, c, step)
        m = u.get(str(s), {})
        keep = _trim(t, m.get("launch_ms"), m.get("end_ms"), step, burn)
        if burn:
            first = np.flatnonzero(keep)
            if len(first):
                r[first[0]] = np.nan
        lm = int(m["launch_ms"]) if m.get("launch_ms") else int(t[0])
        closed = bool(m.get("status") != "Trading" or m.get("end_ms") is not None) if m else False
        out.append(pl.DataFrame({"sym": str(s), "t": t[keep], "r": r[keep], "turnover": g["turnover"].to_numpy().astype(float)[keep],
                                 "age_d": (t[keep] - lm) / C.DAY, "closed": closed}))
    return pl.concat(out).sort(["sym", "t"]) if out else pl.DataFrame()


def lake_crypto_symbols(freq: str = "1h", as_of: datetime = LAKE_AS_OF) -> list[str]:
    """Crypto perps (allperp types '' / innovation) present in the lake's bybit LAST bars of this freq at as_of."""
    from ai_trader.storage.lake import Lake

    u = universe()["symbols"]
    lk = Lake()
    lk.con.execute("SET memory_limit = '500MB'")
    lk.con.execute("SET threads = 1")
    # symbols with a bar in the 7 days before as_of (a short window keeps the pit read small)
    L = lk.read_asof("bars", as_of, start=as_of - timedelta(days=7), filters={"venue": "bybit", "price_type": "last", "freq": freq}, columns=["symbol"])
    syms = sorted(set(L["symbol"].to_list()))
    return [s for s in syms if s in u and (u[s].get("type") or "") in C.CRYPTO_TYPES]
