"""EXECV1C per-coin job: spec A trades under every execution policy (Stage 2 inputs) and the decision-level fill /
markout table (Stage 1 inputs). Writes data/research/execv1c/coin/<SYM>/{trades.parquet, daily.parquet, decisions.parquet,
f3.parquet, meta.json}.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/ops/governor.py run --mb 900 --slots light --threads 1 --name execv1c_coins -- \
        .venv/Scripts/python.exe -W ignore -m ai_trader.research.execv1c.study [SYM ...]
"""

from __future__ import annotations

import json
import sys
import time
from datetime import UTC, datetime

import numpy as np
import polars as pl

from ai_trader.research.execv1c import common as C
from ai_trader.research.execv1c import flow as FL
from ai_trader.research.execv1c import walk as WK

AS_OF_F3 = datetime(2026, 12, 27, 12, 0, tzinfo=UTC)
F3_START_MS = 1_794_528_000_000      # 2026-11-07 00:00 UTC


def m5_panel(sym: str) -> tuple[dict | None, dict]:
    """BOS 5m + GEO ext (trend_spec.load_5m, < 2026-11-26 23:00) + flow_3s-derived 5m after the last cached bar."""
    from ai_trader.research import trend_spec as TS

    base = TS.load_5m(sym)
    fm = FL.load_m5_flow(sym)
    parts, info = [], {}
    if base is not None:
        parts.append(pl.DataFrame({"ts": base["ts"], "lo": base["lo"], "hi": base["hi"], "c": base["c"]}))
        info["cache_first"], info["cache_last"] = int(base["ts"][0]), int(base["ts"][-1])
    if fm is not None and fm.height:
        last = int(base["ts"][-1]) if base is not None else 0
        add = fm.filter(pl.col("ts") > last)
        parts.append(add.with_columns(pl.col("ts").cast(pl.Int64)))
        info["flow_bars_added"] = add.height
        if base is not None:     # overlap diagnostic: cache vs flow-derived 5m on common bars
            ov = pl.DataFrame({"ts": base["ts"], "lo0": base["lo"], "hi0": base["hi"]}).join(fm.with_columns(pl.col("ts").cast(pl.Int64)), on="ts")
            if ov.height:
                info["overlap_bars"] = ov.height
                info["overlap_med_abs_lo_bp"] = float((((ov["lo"] / ov["lo0"]).log().abs()) * 1e4).median())
                info["overlap_med_abs_hi_bp"] = float((((ov["hi"] / ov["hi0"]).log().abs()) * 1e4).median())
    if not parts:
        return None, info
    d = pl.concat([p.select(pl.col("ts").cast(pl.Int64), pl.col("lo").cast(pl.Float64), pl.col("hi").cast(pl.Float64), pl.col("c").cast(pl.Float64))
                   for p in parts]).unique("ts", keep="first").sort("ts")
    return {"ts": d["ts"].to_numpy(), "lo": d["lo"].to_numpy(), "hi": d["hi"].to_numpy(), "c": d["c"].to_numpy()}, info


def load(sym: str, as_of: datetime):
    from ai_trader.research import compare_build as CB
    from ai_trader.research import stress as S
    from ai_trader.research import trend_spec as TS

    CB._cap_duckdb()
    ctx = S.load_ctx(sym, as_of, need_rb=False)
    zs = TS.zoo_signals(ctx.f4)
    sig = TS.ensembles(zs, ctx.f4, None)["zoo_ew"]
    bars = TS.make_bars(ctx.f4, ctx.f1, ctx.path, None)
    f1 = ctx.f1.filter((pl.col("close_ts").dt.hour() == 0) & (pl.col("close_ts").dt.minute() == 0))
    mid_ms, mid_px = S._ms(f1["close_ts"]), f1["close"].to_numpy().astype(float)
    return ctx, sig, bars, mid_ms, mid_px


def trades_table(tr: list[dict], ctx, pol: C.Policy, sym: str, hs_bp: float) -> pl.DataFrame:
    from ai_trader.research import stress as S

    if not tr:
        return pl.DataFrame()
    n_skip = tr[0].pop("_n_skip", 0)
    df = S.annotate(tr, ctx, "execv1c", pol.name)
    kind, xkind = df["kind"].to_numpy(), df["xkind"].to_numpy()
    ci, co = WK.leg_costs(kind, xkind)
    ci_m, co_m = WK.leg_costs(kind, xkind, taker_bp=5.5 + hs_bp, maker_bp=2.0)
    args = [df[k].to_numpy().astype(float) for k in ("side", "entry", "stop", "exit")]
    f = df["funding"].cast(pl.Float64).fill_null(0.0).to_numpy()
    r = C.r_net(*args, ci, co, f)
    r_m = C.r_net(*args, ci_m, co_m, f)
    return df.select("symbol", "side", "entry_ms", "exit_ms", "entry", "stop", "exit", "why", "kind", "xkind", "dec_ms", "dec_px",
                     "xdec_ms", "xdec_px", "funding", "seg").with_columns(
        pl.lit(pol.name).alias("policy"), pl.Series("r", r), pl.Series("r_ms", r_m), pl.lit(int(n_skip)).alias("n_skip_total"),
        pl.col("side").cast(pl.Int8), pl.col("entry_ms").cast(pl.Int64), pl.col("exit_ms").cast(pl.Int64))


def daily(t: pl.DataFrame, mid_ms: np.ndarray, mid_px: np.ndarray, col: str = "r") -> pl.DataFrame:
    if t.height == 0:
        return pl.DataFrame({"day": [], col: []})
    g = {k: t[k].to_numpy() for k in ("entry_ms", "exit_ms", "side", "entry", "stop", "exit")}
    d, v = C.mtm(g["entry_ms"], g["exit_ms"], g["side"].astype(float), g["entry"], g["stop"], g["exit"], t[col].to_numpy(), mid_ms, mid_px)
    return pl.DataFrame({"day": d, col: v}).group_by("day").agg(pl.col(col).sum()).sort("day")


def markouts(path, ms: int, d: int, px: float, sigma: float) -> list[float]:
    a = int(np.searchsorted(path.ts, ms, side="left"))
    out = []
    for h in C.MARK_H:
        j = a + h - 1
        ok = j < len(path.ts) and a < len(path.ts) and path.ts[a] == ms and path.ts[j] == ms + (h - 1) * 3_600_000
        out.append(float(d * np.log(path.c[j] / px) / sigma) if ok and sigma > 0 else float("nan"))
    return out


def decision_rows(pop: str, ms: int, d: int, pos: int, px: float, sigma: float, dn: float, m5: dict | None, path, r_off: float, sym: str) -> dict:
    """One decision: d = +1 buy order / -1 sell order; pos = the trade's side (entries: pos = d; exits: pos = -d);
    dn = the trade's sizing denominator (entries / exits: the official den of the trade; population A: den at a 4-sigma stop)."""
    row = {"symbol": sym, "pop": pop, "ms": ms, "d": d, "pos": pos, "px": px, "sigma": sigma, "r_off": r_off}
    row["den_rel"] = dn / px if np.isfinite(dn) else float("nan")
    for T in C.T_GRID:
        for o in C.OFFSETS_BP:
            for rule in ("through", "touch"):
                if m5 is None:
                    row[f"f5_{T}_{int(o)}_{rule}"] = None
                    continue
                r = C.f5_fill(m5, ms, d > 0, px, T, o, rule)
                row[f"f5_{T}_{int(o)}_{rule}"] = None if r is None else bool(r[0])
                if o == 0 and rule == "through":
                    row[f"chase_{T}"] = None if r is None else r[2]
    for h, m in zip(C.MARK_H, markouts(path, ms, d, px, sigma), strict=True):
        row[f"m_{h}h"] = m
    return row


def f3_rows(decs: list[dict], W: dict | None, m5: dict | None, sym: str) -> list[dict]:
    if W is None:
        return []
    tick = C.TICK[sym]
    out = []
    ms3 = W["ms"]
    for dc in decs:
        t, d = int(dc["ms"]), int(dc["d"])
        j0 = int(np.searchsorted(ms3, t - C.S3))
        if j0 >= len(ms3) or ms3[j0] != t - C.S3:
            continue
        j1 = int(np.searchsorted(ms3, t + 3_600_000))
        n_win = j1 - (j0 + 1)
        mid0, sp0, cov0 = W["mid"][j0], W["sp"][j0], W["cov"][j0]
        row = {"symbol": sym, "pop": dc["pop"], "ms": t, "d": d, "pos": dc["pos"], "px": dc["px"], "sigma": dc["sigma"],
               "n_win": n_win, "cov0": float(cov0), "covered": bool(n_win >= 1080 and np.isfinite(mid0) and np.isfinite(sp0) and cov0 >= 0.5)}
        if not row["covered"]:
            out.append(row)
            continue
        bid0, ask0 = C.touch(float(mid0), float(sp0), tick)
        row.update({"mid0": float(mid0), "spread0_bp": float(sp0), "bid0": bid0, "ask0": ask0,
                    "touch_gap_bp": float(np.log(ask0 / bid0) * 1e4),
                    "taker_half_bp": float(d * np.log((ask0 if d > 0 else bid0) / mid0) * 1e4),
                    "maker_touch_bp": float(d * np.log((bid0 if d > 0 else ask0) / mid0) * 1e4)})
        sl = slice(j0 + 1, j1)
        ms_w, lo, hi = ms3[sl], W["lo"][sl], W["hi"][sl]
        for T in C.F3_T:
            m = ms_w < t + T * 60_000
            for k in C.F3_K:
                lim = (bid0 - k * tick) if d > 0 else (ask0 + k * tick)
                for strict in (True, False):
                    j = C.f3_fill(lo[m], hi[m], d > 0, lim, tick, strict)
                    row[f"f3_{T}_{k}_{'strict' if strict else 'at'}"] = bool(j >= 0)
            # the price at t + T (last trade close carried) for chase cost vs the decision mid
            jT = int(np.searchsorted(ms_w, t + T * 60_000)) - 1
            row[f"px3_{T}"] = float(W["c"][j0 + 1 + jT]) if jT >= 0 else float("nan")
        jr, pr = C.f3_repeg(lo, hi, W["mid"][sl], W["sp"][sl], d > 0, tick, bid0, ask0)
        row["repeg_filled"] = bool(jr >= 0)
        row["repeg_s"] = float((ms_w[jr] + C.S3 - t) / 1000) if jr >= 0 else float("nan")
        row["repeg_bp"] = float(d * np.log(pr / mid0) * 1e4) if jr >= 0 else float("nan")
        if m5 is not None:
            r = C.f5_fill(m5, t, d > 0, float(dc["px"]), 15, 0.0, "through")
            row["f5_15_0_through"] = None if r is None else bool(r[0])
        out.append(row)
    return out


def populations(tr_off: pl.DataFrame, sig: np.ndarray, bars, m5, path, sym: str, start_ms: int) -> list[dict]:
    rows = []
    sg = dict(zip(bars.close_ms.tolist(), bars.sigma.tolist(), strict=True))

    def dn_of(e: float, s: float) -> float:
        return float(C.den(np.array([e]), np.array([s]))[0])

    for r in tr_off.iter_rows(named=True):
        dn = dn_of(float(r["entry"]), float(r["stop"]))
        if r["dec_ms"] >= start_ms and r["kind"] in ("peg",):
            rows.append(decision_rows("E", int(r["dec_ms"]), int(r["side"]), int(r["side"]), float(r["dec_px"]), float(sg.get(int(r["dec_ms"]), np.nan)),
                                      dn, m5, path, float(r["r"]), sym))
        if r["why"] == "signal" and r["xdec_ms"] >= start_ms:
            rows.append(decision_rows("X", int(r["xdec_ms"]), -int(r["side"]), int(r["side"]), float(r["xdec_px"]), float(sg.get(int(r["xdec_ms"]), np.nan)),
                                      dn, m5, path, float(r["r"]), sym))
    s = np.nan_to_num(np.asarray(sig, float))
    for t in range(len(s) - 1):
        ms = int(bars.close_ms[t])
        if ms < start_ms or abs(s[t]) < C.THETA or not (np.isfinite(bars.sigma[t]) and bars.sigma[t] > 0):
            continue
        d = 1 if s[t] > 0 else -1
        px = float(bars.close[t])
        rows.append(decision_rows("A", ms, d, d, px, float(bars.sigma[t]), dn_of(px, px * float(np.exp(-d * C.STOP_K * bars.sigma[t]))), m5, path,
                                  float("nan"), sym))
    return rows


def half_spread(W: dict | None) -> float:
    if W is None:
        return 1.0
    ok = np.isfinite(W["sp"]) & (W["cov"] >= 0.5)
    return float(np.median(W["sp"][ok]) / 2) if ok.any() else 1.0


def run_symbol(sym: str) -> dict:
    from ai_trader.research import compare_build as CB

    t0 = time.time()
    od = C.OUT / "coin" / sym
    od.mkdir(parents=True, exist_ok=True)
    W = FL.load_windows(sym)
    hs = half_spread(W)
    m5, m5info = m5_panel(sym)
    ctx, sig, bars, mid_ms, mid_px = load(sym, CB.AS_OF)
    tables, dailies = [], []
    meta = {"symbol": sym, "half_spread_bp": hs, "m5": m5info, "policies": {}}
    for name, pol in {**C.POLICIES, **C.EXPLORATORY}.items():
        tr = WK.walk_policy(sig, bars, pol, m5)
        t = trades_table(tr, ctx, pol, sym, hs)
        tables.append(t)
        d = daily(t, mid_ms, mid_px, "r").join(daily(t, mid_ms, mid_px, "r_ms"), on="day", how="full", coalesce=True).fill_null(0.0)
        dailies.append(d.with_columns(pl.lit(name).alias("policy"), pl.lit(int(t["entry_ms"].min() // 86_400_000) if t.height else 0).alias("first_day")))
        vc = t.group_by("kind").len().to_dicts() if t.height else []
        xc = t.group_by("xkind").len().to_dicts() if t.height else []
        meta["policies"][name] = {"trades": t.height, "entry_kinds": {x["kind"]: x["len"] for x in vc}, "exit_kinds": {x["xkind"]: x["len"] for x in xc},
                                  "skipped_entries": int(t["n_skip_total"][0]) if t.height else 0}
    T = pl.concat(tables, how="vertical_relaxed")
    D = pl.concat(dailies, how="vertical_relaxed")
    T.write_parquet(od / "trades.parquet")
    D.write_parquet(od / "daily.parquet")
    # reproduction of the cached official stream (META2 rule 5)
    cache = pl.read_parquet(CB.CACHE / "specs" / f"{sym}.parquet").filter(pl.col("spec") == "spec_a").select("day", pl.col("r").alias("r_cache"))
    off = D.filter(pl.col("policy") == "OFFICIAL").select(pl.col("day").cast(pl.Int64), "r").join(cache.with_columns(pl.col("day").cast(pl.Int64)), on="day", how="full", coalesce=True).fill_null(0.0)
    meta["repro_max_abs_diff"] = float((off["r"] - off["r_cache"]).abs().max())
    meta["repro_days"] = off.height
    # Stage 1 decisions (F5, both segments)
    t_off = T.filter(pl.col("policy") == "OFFICIAL")
    decs = populations(t_off, sig, bars, m5, ctx.path, sym, C.START_MS)
    pl.DataFrame(decs, infer_schema_length=None).write_parquet(od / "decisions.parquet")
    meta["decisions"] = len(decs)
    # F3 (holdout, flow_3s): decisions from a walk at AS_OF_F3 so the last two weeks are included
    ctx2, sig2, bars2, mid_ms2, mid_px2 = load(sym, AS_OF_F3)
    pol = C.POLICIES["OFFICIAL"]
    t2 = trades_table(WK.walk_policy(sig2, bars2, pol, None), ctx2, pol, sym, hs)
    decs2 = populations(t2, sig2, bars2, m5, ctx2.path, sym, F3_START_MS)
    f3 = f3_rows(decs2, W, m5, sym)
    if f3:
        pl.DataFrame(f3, infer_schema_length=None).write_parquet(od / "f3.parquet")
    pl.DataFrame(decs2, infer_schema_length=None).write_parquet(od / "decisions_f3pop.parquet")
    meta["f3_rows"] = len(f3)
    meta["f3_covered"] = int(sum(1 for r in f3 if r.get("covered")))
    meta["seconds"] = round(time.time() - t0, 1)
    (od / "meta.json").write_text(json.dumps(meta, indent=1, default=float), encoding="utf-8")
    return meta


if __name__ == "__main__":
    syms = sys.argv[1:] or list(C.COINS)
    for s in syms:
        m = run_symbol(s)
        print(json.dumps({k: m[k] for k in ("symbol", "repro_max_abs_diff", "decisions", "f3_rows", "f3_covered", "seconds")}), flush=True)
