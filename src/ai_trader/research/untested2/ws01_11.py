"""H-WS01-11: forward harm test of the shock sleeve (shock_regime) through the stress trade layer (UNTESTED-2).

Trades: ai_trader.research.stress -- shock_regime with config/strategies.yaml params (stress.base_params), the generic
signal trade layer `walk_signal` (base execution: price stops, no latency; theta 0.3, stop 4 sigma_risk_next), universe L
(stress._universe), live costs and funding in net R (stress.r_net). Signals on the full history (protocol 3b); the
sample is trades with entry_ts >= 2026-11-27 00:00 UTC, closed only (why != 'end').

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.untested2.ws01_11 trades   # table + count
    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.untested2.ws01_11 repro    # D-UNT2-0 check
    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.untested2.ws01_11 look     # the registered look
"""

from __future__ import annotations

import sys
from datetime import UTC, datetime

import numpy as np
import polars as pl

from ai_trader.research import stress as S
from ai_trader.research.untested2.common import OUT, guard, save_json

UNIT = "shock_regime"
FWD_FROM = datetime(2026, 11, 27, tzinfo=UTC)
LOOKS = (200, 500, 1000)
BLOCK = 5.0
N_BOOT = 2000
SEED = 20261229


def trades(as_of: datetime, symbols: list[str] | None = None) -> pl.DataFrame:
    """All base-variant shock_regime trades on universe L at as_of (full history; annotated like the stress harness)."""
    u = S.units()[UNIT]
    p = S.base_params(UNIT)
    frames = []
    for sym in symbols or S._universe():
        ctx = S.load_ctx(sym, as_of, need_rb=False)
        if ctx is None:
            continue
        tr = S.run_unit(ctx, u, p, stop_mode="price", latency=0.0)
        frames.append(S._norm(S.annotate(tr, ctx, UNIT, "base")))
    frames = [f for f in frames if f.height]
    return pl.concat(frames, how="vertical_relaxed").sort("entry_ts") if frames else pl.DataFrame()


def forward_closed(t: pl.DataFrame) -> pl.DataFrame:
    f = t.filter(pl.col("entry_ts") >= FWD_FROM)
    return f.filter(pl.Series(S.closed_mask(f)))


def p_mean_pos(t: pl.DataFrame, r: np.ndarray, block: float = BLOCK, n_boot: int = N_BOOT, seed: int = SEED) -> dict:
    """Stationary bootstrap of entry days (mean block `block` days): P(mean > 0), mean, 95% CI (stress.boot_mean)."""
    b = S.boot_mean(t, r, n_boot=n_boot, seed=seed, block=block)
    return {"mean": b["mean"], "lo": b["lo"], "hi": b["hi"], "p_mean_gt0": 1.0 - b["p_le0"] if np.isfinite(b["p_le0"]) else float("nan"),
            "block_days": b["block_days"], "n": int(len(r))}


def look(t_closed: pl.DataFrame, k: int) -> dict:
    """The look at k closed trades: the first k trades in exit order (ties by entry, symbol)."""
    o = t_closed.sort(["exit_ts", "entry_ts", "symbol"]).head(k)
    r = S.r_net(o)
    res = p_mean_pos(o, r)
    res.update(k=k, last_exit=str(o["exit_ts"].max()), first_entry=str(o["entry_ts"].min()),
               hit=float((r > 0).mean()), funding_R_mean=float(np.mean(r - S.r_net(o, funding=False))))
    return res


def main() -> None:
    cmd = sys.argv[1] if len(sys.argv) > 1 else "trades"
    if cmd == "trades":
        from ai_trader.core.time import now

        as_of = now()
        t = trades(as_of)
        p = guard(OUT / "ws01_11_trades.parquet")
        t.write_parquet(p)
        fc = forward_closed(t)
        fo = t.filter(pl.col("entry_ts") >= FWD_FROM)
        info = {"as_of": as_of, "n_all": t.height, "n_forward_entries": fo.height, "n_forward_closed": fc.height,
                "n_forward_open": fo.height - fc.height, "last_exit": str(fc["exit_ts"].max()) if fc.height else None,
                "by_symbol": dict(fc.group_by("symbol").len().iter_rows())}
        save_json("ws01_11_count.json", info)
        print(info)
    elif cmd == "repro":
        # D-UNT2-0: the WS01 / stress holdout reference (-0.027 R on 618 closed trades) from the stored stress trades
        st = pl.concat([pl.read_parquet(p) for p in sorted((S.OUT / "trades").glob("*.parquet"))], how="vertical_relaxed")
        b = st.filter((pl.col("unit") == UNIT) & (pl.col("variant") == "base"))
        b = S.with_funding(b, as_of=datetime(2026, 11, 27, tzinfo=UTC))
        ho = b.filter(pl.col("seg") == "clean_holdout")
        m = S.metrics(ho, S.r_net(ho))
        # the same window re-run with today's code at the stress design as_of
        import json

        des = json.loads((S.OUT / "design.json").read_text(encoding="utf-8"))
        fresh = trades(datetime.fromisoformat(des["as_of"]))
        fho = fresh.filter(pl.col("seg") == "clean_holdout")
        mf = S.metrics(fho, S.r_net(fho))
        out = {"stored": {"n": m["n"], "mean": m.get("mean"), "open_end": m["open_end"]},
               "fresh_same_as_of": {"n": mf["n"], "mean": mf.get("mean"), "open_end": mf["open_end"], "as_of": des["as_of"]},
               "n_stored_rows": ho.height, "n_fresh_rows": fho.height}
        save_json("ws01_11_repro.json", out)
        print(out)
    elif cmd == "look":
        t = pl.read_parquet(OUT / "ws01_11_trades.parquet")
        fc = forward_closed(t)
        due = [k for k in LOOKS if fc.height >= k]
        res = {"n_forward_closed": fc.height, "looks_due": due, "looks": {str(k): look(fc, k) for k in due}}
        save_json("ws01_11_look.json", res)
        print(res)


if __name__ == "__main__":
    main()
