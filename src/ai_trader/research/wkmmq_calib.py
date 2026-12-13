"""WKMMQ calibration (H-WKMMQ-1): replay the live oil MM orders of session mm12101421 through the queue model.

    uv run python -m ai_trader.research.wkmmq_calib run      -> data/research/wkmmq/calib/<SYM>/ + calib.json

Inputs (read only; no account data is read or written):
  - data/journal_mainnet/2026-12-1{0,1}/order.jsonl: the session's place records (time, side, price, qty, order id) and
    cancel records (order id, time). Journal times are logged by `atx mm` around the REST call.
  - data/mm/mainnet-mm12101421/executions.json: the live executions (order id, qty, time, maker flag).
  - the public book and tape of the same days: quote-saver ob200 (12-10, 12-11) and public.bybit.com trades.
Each live order becomes an exogenous order of `atx-wkmmq` (strategy kind "orders"): sent at its journal place time,
cancelled at its journal cancel time (or at the session stop), and the engine reports its simulated fill under every fill
model. Live orders sit inside the recorded book (their own size is in the displayed level), so the queue model is
slightly pessimistic here by construction.
"""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ai_trader.research.wkmmq_data import OB_URL, OUT, RAW, book_grid, download, run_engine

ROOT = Path(__file__).resolve().parents[3]
SESSION = "mm12101421"
DAYS = ("2026-12-10", "2026-12-11")
SYMS = ("CLUSDT", "BZUSDT")
TR_URL = "https://public.bybit.com/trading/{s}/{s}{d}.csv.gz"
CAL = OUT / "calib"
STOP_MS = int(pd.Timestamp("2026-12-11T07:44:44Z").value // 10**6)
FILLS = [
    {"name": "Q", "model": "queue", "cancel": "prorata", "latency_ms": 100},
    {"name": "Qnone", "model": "queue", "cancel": "none", "latency_ms": 100},
    {"name": "Q0", "model": "queue", "cancel": "prorata", "latency_ms": 0},
    {"name": "Q50", "model": "queue", "cancel": "prorata", "latency_ms": 50},
    {"name": "Q200", "model": "queue", "cancel": "prorata", "latency_ms": 200},
    {"name": "Q300", "model": "queue", "cancel": "prorata", "latency_ms": 300},
    {"name": "TT", "model": "through", "cancel": "prorata", "latency_ms": 100},
    {"name": "TO", "model": "touch", "cancel": "prorata", "latency_ms": 100},
]


def ms(ts: str) -> int:
    return int(pd.Timestamp(ts).value // 10**6)


def live_orders() -> pd.DataFrame:
    place, cancel = {}, {}
    for d in DAYS:
        for line in (ROOT / "data" / "journal_mainnet" / d / "order.jsonl").open(encoding="utf-8"):
            r = json.loads(line)
            if r.get("session_id") != SESSION or r.get("dry_run"):
                continue
            if r["action"] == "place":
                place[r["order_id"]] = {"id": r["order_id"], "symbol": r["symbol"], "side": r["side"], "price": float(r["price"]),
                                        "qty": float(r["qty"]), "place_ms": ms(r["ts"]), "reduce_only": bool(r.get("reduce_only"))}
            elif r["action"] == "cancel":
                cancel.setdefault(r["order_id"], ms(r["ts"]))
    o = pd.DataFrame(place.values())
    o["cancel_ms"] = o.id.map(cancel)
    ex = pd.DataFrame(json.loads((ROOT / "data" / "mm" / f"mainnet-{SESSION}" / "executions.json").read_text(encoding="utf-8")))
    ex = ex[ex.isMaker.astype(bool)]
    ex["execQty"] = ex.execQty.astype(float)
    ex["execTime"] = ex.execTime.astype("int64")
    g = ex.groupby("orderId").agg(live_qty=("execQty", "sum"), live_first_ms=("execTime", "min"))
    o = o.merge(g, left_on="id", right_index=True, how="left")
    o["live_qty"] = o.live_qty.fillna(0.0)
    o["live_filled"] = o.live_qty > 0
    # an order with neither a cancel record nor a fill was cancelled by the session stop
    o["cancel_ms"] = o.cancel_ms.fillna(STOP_MS).astype("int64")
    o["n_maker_exec_unmatched"] = int((~ex.orderId.isin(o.id)).sum())
    return o.sort_values("place_ms").reset_index(drop=True)


def trades_csv(sym: str) -> Path:
    dest = RAW / f"calib_{sym}_trades.csv.gz"
    if dest.is_file():
        return dest
    parts = []
    for d in DAYS:
        p = download(TR_URL.format(s=sym, d=d), RAW / f"{sym}{d}.csv.gz")
        t = pd.read_csv(p, usecols=["timestamp", "side", "size", "price", "RPI"])
        parts.append(t)
    t = pd.concat(parts, ignore_index=True)
    with gzip.open(dest, "wt", encoding="utf-8", newline="") as g:
        t.to_csv(g, index=False)
    return dest


def run() -> dict:
    o = live_orders()
    res: dict = {"session": SESSION, "n_orders": int(len(o)), "n_live_filled": int(o.live_filled.sum()),
                 "maker_execs_without_place_record": int(o.n_maker_exec_unmatched.iloc[0]), "by_model": {}, "by_symbol": {}}
    rows = []
    for sym in SYMS:
        od = o[o.symbol == sym]
        zips = [download(OB_URL.format(s=sym, d=d), RAW / f"{d}_{sym}_ob200.data.zip") for d in DAYS]
        grid = book_grid(zips)
        out = CAL / sym
        out.mkdir(parents=True, exist_ok=True)
        spec = {"symbol": sym, "tick_size": grid["tick_size"], "qty_step": grid["qty_step"], "quote_tick": grid["tick_size"],
                "lot_qty": float(od.qty.min()), "start_ms": int(od.place_ms.min()) - 60_000, "end_ms": int(od.cancel_ms.max()) + 600_000,
                "book_files": [str(z) for z in zips], "trades_file": str(trades_csv(sym)), "depth": 200, "max_lots": 1000,
                "strategies": [{"name": "live", "kind": "orders"}], "fills": FILLS, "markouts_s": [1, 10, 60], "tail_ms": 0,
                "orders": [{"id": r.id, "side": r.side, "price": r.price, "qty": r.qty, "place_ms": int(r.place_ms),
                            "cancel_ms": int(r.cancel_ms)} for r in od.itertuples()]}
        (out / "spec.json").write_text(json.dumps(spec), encoding="utf-8")
        r = run_engine(out / "spec.json", out)
        if r.returncode != 0:
            raise RuntimeError(r.stderr[-2000:])
        sim = pd.read_csv(out / "orders.csv")
        sim["fill"] = sim.quoter.str.split("|").str[1]
        sim = sim.merge(od[["id", "live_qty", "live_filled", "live_first_ms", "place_ms", "cancel_ms", "side", "price", "qty"]], on="id")
        sim["symbol"] = sym
        rows.append(sim)
        res["by_symbol"][sym] = {"orders": int(len(od)), "live_filled": int(od.live_filled.sum()),
                                 "market": json.loads((out / "summary.json").read_text(encoding="utf-8"))["market"]}
    s = pd.concat(rows, ignore_index=True)
    s["sim_filled"] = s.filled_qty > 0
    s.to_parquet(CAL / "orders_sim.parquet", index=False)
    for f, g in s.groupby("fill"):
        both = g[g.sim_filled & g.live_filled]
        dt = (both.first_fill_ms - both.live_first_ms) / 1000
        n_live, n_sim = int(g.live_filled.sum()), int(g.sim_filled.sum())
        res["by_model"][f] = {
            "orders": int(len(g)), "live_filled": n_live, "sim_filled": n_sim, "ratio": n_sim / n_live if n_live else np.nan,
            "agreement": float((g.sim_filled == g.live_filled).mean()),
            "live_and_sim": int(len(both)), "live_only": int((g.live_filled & ~g.sim_filled).sum()),
            "sim_only": int((~g.live_filled & g.sim_filled).sum()),
            "recall": float(len(both) / n_live) if n_live else np.nan, "precision": float(len(both) / n_sim) if n_sim else np.nan,
            "fill_time_err_s_median": float(dt.median()) if len(dt) else np.nan,
            "fill_time_abs_err_s_median": float(dt.abs().median()) if len(dt) else np.nan,
            "live_qty": float(g.live_qty.sum()), "sim_qty": float(g.filled_qty.sum()),
            "by_symbol": {sym: {"live": int(x.live_filled.sum()), "sim": int(x.sim_filled.sum()), "agree": float((x.sim_filled == x.live_filled).mean())}
                          for sym, x in g.groupby("symbol")},
        }
    q = res["by_model"]["Q"]
    ok_n = abs(q["ratio"] - 1) <= 0.25
    ok_a = q["agreement"] >= 0.80
    bad = abs(q["ratio"] - 1) > 0.5 or q["agreement"] < 0.65
    res["verdict_H1"] = "supports" if (ok_n and ok_a) else ("contradicts" if bad else "inconclusive")
    (OUT / "calib.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    return res


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "orders"])
    a = ap.parse_args(argv)
    if a.cmd == "orders":
        o = live_orders()
        print(len(o), int(o.live_filled.sum()), o.groupby("symbol").size().to_dict())
        return 0
    r = run()
    print(json.dumps({k: v for k, v in r.items() if k != "by_symbol"}, indent=1, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
