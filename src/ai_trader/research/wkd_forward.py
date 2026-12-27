"""WKD forward stream (BIAS stage 2, 2026-12-07): realised spec A weekend-entry outcomes keep H-WKD-3 updating forward.

The user wants the weekend view to keep updating (2026-12-06). H-WKD-3 (registered, block WKD): matched on the vol state
of the trailing week, weekend entries of spec A are within 0.10 R of weekday entries (non-inferiority); it was contradicted
in both segments (D -0.63 R in-sample, -0.42 R holdout) and backs the R-PX-9 weekend block through research/bias_links.yaml
(sign -1). This stream recomputes D on spec A trades ENTERED on or after FORWARD_FROM only, so every weekend from
2026-12-11 on adds forward evidence:

    uv run python -m ai_trader.research.wkd_forward [--as-of ISO]      # daily from the hourly bias loop

* shadow (the statistic): spec A exactly as in wkd_study (STRESS zoo_ensemble, theta 0.30, exit at s x side <= 0, 4 sigma
  stop, peg entry / taker exit, funding; R = stress.r_net), simulated on lake data known at as_of for universe L; closed
  trades only (D7b); weekend = entry inside W = [Fri 22:00, Sun 23:00) UTC; vol state from wkd_study.trade_states (the
  symbol's expanding past-only terciles). D = wkd_study.wkd3 (state-matched weekend minus weekday mean R, weighted by
  weekend counts), SE from its stationary block bootstrap over ISO weeks; t = (D + 0.10) / SE, criterion D + 0.10 > 0.
* paper (descriptive): trend_zoo_ew trades of the paper book whose entry lies in W (R-PX-9 blocks them today, so expect 0),
  and the decision-session shadow candidates of spec A in W (research.bias_shadow, 24 h / stop counterfactual).
Output data/research/wkd/forward/{status.json, status_history.jsonl, trades.parquet}; the ledger reads the newest status
line with as_of <= its own as_of (forward item weight 0.5 x min(1, weekends / NEED_WEEKENDS)). Never SPYUSDT; no orders.
"""

from __future__ import annotations

import argparse
import json
import math
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

FORWARD_FROM = datetime(2026, 12, 7, tzinfo=UTC)
NEED_WEEKENDS = 13
EXCLUDE = frozenset({"SPYUSDT"})
CRITERION = "D + 0.10 > 0 (spec A weekend minus weekday entry mean R matched on vol state, forward entries; non-inferiority, H-WKD-3)"


def out_dir() -> Path:
    from ai_trader.core.config import find_root

    return find_root() / "data" / "research" / "wkd" / "forward"


def symbol_trades(sym: str, as_of: datetime) -> pl.DataFrame:
    """Spec A trades of one symbol from lake data known at as_of, with wkd_study's weekend flag and vol state."""
    from ai_trader.research import stress as S
    from ai_trader.research import wkd_study as W

    ctx = S.load_ctx(sym, as_of, need_rb=False)
    if ctx is None:
        return pl.DataFrame()
    f1 = ctx.f1.sort("event_ts")
    ts_ms = f1["event_ts"].dt.epoch("ms").to_numpy().astype(np.int64)
    r = f1["ret"].to_numpy().astype(float)
    base = W.daily_baseline(ts_ms, r)
    wk = W.add_states(W.weekend_rows(sym, ts_ms, r, base, as_of))
    tr = S.run_unit(ctx, S.units()["zoo_ensemble"], S.base_params("zoo_ensemble"))
    df = S._norm(S.annotate(tr, ctx, "zoo_ensemble", "base"))
    if not df.height:
        return df
    df = df.with_columns(pl.Series("r", S.r_net(df)), pl.col("entry_ts").dt.epoch("ms").alias("entry_ms"))
    return W.trade_states(df, wk, ts_ms, r, base)


def forward_only(df: pl.DataFrame, as_of: datetime) -> pl.DataFrame:
    """Closed trades entered on or after FORWARD_FROM (and closed by as_of)."""
    if not df.height:
        return df
    return df.filter((pl.col("entry_ts") >= FORWARD_FROM) & (pl.col("why") != "end") & (pl.col("exit_ts") <= as_of))


def statistic(t: pl.DataFrame) -> dict[str, Any]:
    from ai_trader.research import wkd_study as W

    keep = ["symbol", "entry_ts", "r", "in_w", "state", "friday"]
    t = t.select([c for c in keep if c in t.columns]) if t.height else t
    we = t.filter(pl.col("in_w")) if t.height else t
    fridays = sorted({str(x) for x in we["friday"].to_list() if x is not None}) if we.height else []
    out: dict[str, Any] = {"n_trades": t.height, "n_weekend": we.height, "weekends": fridays,
                           "raw_weekend_mean": float(we["r"].mean()) if we.height else None,
                           "raw_weekday_mean": float(t.filter(~pl.col("in_w"))["r"].mean()) if t.height and t.filter(~pl.col("in_w")).height else None}
    matched = t.filter(pl.col("state").is_in(list(W.STATES))) if t.height else t
    if not matched.height or not matched.filter(pl.col("in_w")).height or not matched.filter(~pl.col("in_w")).height:
        return {**out, "D": None, "t": None, "se": None}
    res = W.wkd3(matched)
    D = res["D"]
    se = _boot_se(matched)
    t_ = (D + W.NI_MARGIN) / se if se and math.isfinite(D) and se > 0 else None
    return {**out, "D": D if math.isfinite(D) else None, "se": se, "t": t_, "p_ni": res.get("p_ni"), "ci": res.get("ci"), "cells": res.get("cells"),
            "weeks": res["weeks"]}


def _boot_se(t: pl.DataFrame) -> float | None:
    """Standard deviation of wkd3's bootstrap replicates of D (stationary block bootstrap over ISO weeks)."""
    from ai_trader.research import wkd_study as W

    t = t.with_columns(pl.col("entry_ts").dt.truncate("1w").dt.date().alias("week"))
    weeks = sorted(set(t["week"].to_list()))
    if len(weeks) < 2:
        return None
    idx = W.boot_idx(len(weeks), seed=W.SEED + 3)
    acc = np.zeros(idx.shape[0])
    tot = np.zeros(idx.shape[0])
    for s in W.STATES:
        swe, nwe = W.unit_sums(t.filter((pl.col("state") == s) & pl.col("in_w")), "week", weeks)
        swd, nwd = W.unit_sums(t.filter((pl.col("state") == s) & ~pl.col("in_w")), "week", weeks)
        a, b, c, d = swe[idx].sum(1), nwe[idx].sum(1), swd[idx].sum(1), nwd[idx].sum(1)
        ok = (b > 0) & (d > 0)
        with np.errstate(invalid="ignore", divide="ignore"):
            acc += np.where(ok, (a / np.where(b > 0, b, 1) - c / np.where(d > 0, d, 1)) * b, 0.0)
        tot += np.where(ok, b, 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        bd = acc / tot
    bd = bd[np.isfinite(bd)]
    return float(np.std(bd, ddof=1)) if len(bd) > 10 else None


def paper_weekend(as_of: datetime) -> dict[str, Any]:
    """Descriptive: paper-book spec A (trend_zoo_ew) trades entered in W, and the shadow-scored spec A weekend candidates."""
    from ai_trader.core.config import find_root
    from ai_trader.research.wkd_study import in_window_ms

    root = find_root()
    out: dict[str, Any] = {}
    p = root / "data" / "exec" / "paper_book" / "paper" / "ai" / "trades.jsonl"
    rs = []
    if p.exists():
        for ln in p.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            x = json.loads(ln)
            e = x.get("entry_ts") or x.get("opened_ts")
            c = x.get("exit_ts") or x.get("closed_ts")
            if x.get("strategy") != "trend_zoo_ew" or not isinstance(e, (int, float)) or (isinstance(c, (int, float)) and c > as_of.timestamp() * 1000):
                continue
            if int(e) >= FORWARD_FROM.timestamp() * 1000 and bool(in_window_ms(np.array([int(e)]))[0]):
                rs.append(float(x.get("r_multiple", float("nan"))))
    out["paper"] = {"n": len(rs), "mean_r": float(np.nanmean(rs)) if rs else None}
    try:
        from ai_trader.research.bias_shadow import load_scored

        sc = [x for x in load_scored() if x["weekend"] and x["sleeve"] == "trend_zoo_ew" and datetime.fromisoformat(x["t0"]) >= FORWARD_FROM
              and datetime.fromisoformat(x["t0"]) + timedelta(hours=24) <= as_of]
        out["shadow_24h"] = {"n": len(sc), "mean_r": float(np.mean([x["r"] for x in sc])) if sc else None}
    except Exception as e:  # noqa: BLE001
        out["shadow_24h"] = {"error": f"{type(e).__name__}: {e}"}
    return out


def run(as_of: datetime | None = None, *, symbols: list[str] | None = None, trades_fn=None, out: Path | None = None, write: bool = True,
        log=print) -> dict[str, Any]:
    from ai_trader.core.time import now
    from ai_trader.research.trend_zoo_study import UNIVERSE

    as_of = (as_of or now()).astimezone(UTC).replace(minute=0, second=0, microsecond=0)
    trades_fn = trades_fn or symbol_trades
    parts, errs = [], []
    for s in [x for x in (symbols or UNIVERSE) if x not in EXCLUDE]:
        try:
            df = forward_only(trades_fn(s, as_of), as_of)
        except Exception as e:  # noqa: BLE001
            errs.append(f"{s}: {type(e).__name__}: {e}")
            continue
        if df.height:
            parts.append(df.select([c for c in ("symbol", "side", "entry_ts", "exit_ts", "why", "r", "in_w", "state", "friday", "q") if c in df.columns]))
    t = pl.concat(parts, how="diagonal_relaxed") if parts else pl.DataFrame()
    st = statistic(t) if t.height else {"n_trades": 0, "n_weekend": 0, "weekends": [], "D": None, "t": None, "se": None}
    desc = paper_weekend(as_of)
    test = {"hypothesis": "H-WKD-3", "registered": "2026-12-06", "forward_from": FORWARD_FROM.isoformat(), "need": NEED_WEEKENDS,
            "unit": "forward weekends with a closed spec A weekend entry", "criterion": CRITERION, "n": len(st["weekends"]),
            "n_obs": st["n_trades"], "est": st["D"], "t": st["t"], "se": st["se"], "verdict": "pending",
            "status": "collecting" if len(st["weekends"]) < NEED_WEEKENDS else "ready", "as_of": as_of.isoformat()}
    doc = {"as_of": as_of.isoformat(), "source": "wkd_forward", "tests": [test], "stat": st, "descriptive": desc, "errors": errs}
    if write:
        d = out or out_dir()
        d.mkdir(parents=True, exist_ok=True)
        from ai_trader.core.atomic import atomic_write_parquet, atomic_write_text

        atomic_write_text(d / "status.json", json.dumps(doc, indent=1, default=str))
        hp = d / "status_history.jsonl"
        rows = [json.loads(x) for x in hp.read_text(encoding="utf-8").splitlines() if x.strip()] if hp.exists() else []
        rows = [r for r in rows if r["as_of"] != doc["as_of"]] + [{k: doc[k] for k in ("as_of", "source", "tests")}]
        rows.sort(key=lambda r: r["as_of"])
        atomic_write_text(hp, "".join(json.dumps(r, default=str) + "\n" for r in rows))
        if t.height:
            atomic_write_parquet(t, d / "trades.parquet")
    log(json.dumps({"as_of": doc["as_of"], "trades": st["n_trades"], "weekend_trades": st["n_weekend"], "weekends": st["weekends"], "D": st["D"],
                    "t": st["t"], "descriptive": desc, "errors": errs[:5]}, default=str))
    return doc


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="wkd_forward")
    ap.add_argument("--as-of", default=None)
    ap.add_argument("--symbols", nargs="*", default=None)
    a = ap.parse_args(argv)
    run(datetime.fromisoformat(a.as_of) if a.as_of else None, symbols=a.symbols)


if __name__ == "__main__":
    main()


__all__ = ["CRITERION", "FORWARD_FROM", "forward_only", "run", "statistic", "symbol_trades"]
