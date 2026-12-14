"""XSEW descriptive snapshot: today's hierarchical-EWMA trend states and ranking (research only; NOT a signal: nothing in
block XSEW survived as a tradeable book unless the report says so).

    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.xsew_snapshot   -> data/research/xsew/snapshot.json

Reads the last ~200 days of lake 1h bars (Lake.read_asof at the last closed hour) for the trend perps and the TradFi perps,
computes the same features as the study (xsew_features.build_grid with an hourly signal grid, delay 0) and reports the
latest signal hour. BTC's v0 regime cell and the latest funding rates are added (house rule: always state the regime).
"""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta

import numpy as np
import polars as pl

from ai_trader.research import xsew_data as XD
from ai_trader.research import xsew_features as XF

OUT = XD.OUT / "snapshot.json"


def _mini_panel(name: str, syms: list[str], as_of: datetime, days: int = 200) -> XD.Panel:
    from ai_trader.storage.lake import Lake

    XD._cap_duckdb()
    lake = Lake()
    start = as_of - timedelta(days=days)
    rows = {}
    for s in XD.refuse_spy(syms):
        b = lake.bars(s, "1h", as_of, start=start).select("event_ts", "close_ts", "open", "high", "low", "close", "turnover")
        b = b.filter(pl.col("close_ts") <= as_of).unique("event_ts", keep="last").sort("event_ts")
        if b.height >= 24 * 40:
            rows[s] = b.select(pl.col("event_ts").dt.epoch("ms").alias("ts"), "open", "high", "low", "close", "turnover")
    f = lake.read_asof("funding", as_of, symbols=list(rows), start=start, filters={"venue": "bybit"}).select("symbol", "event_ts", "rate")
    fund = {}
    for s in rows:
        g = f.filter(pl.col("symbol") == s).unique("event_ts", keep="last").sort("event_ts")
        fund[s] = (g["event_ts"].dt.epoch("ms").to_numpy().astype(np.int64), g["rate"].cast(pl.Float64).to_numpy())
    end = int(as_of.timestamp() * 1000) // XD.H_MS * XD.H_MS
    return XD.assemble(name, rows, fund, XD.H_MS, end)


def snapshot(as_of: datetime | None = None) -> dict:
    as_of = as_of or datetime.now(UTC).replace(minute=0, second=0, microsecond=0)
    meta = json.loads((XD.OUT / "panels_meta.json").read_text(encoding="utf-8"))
    out = {"as_of": str(as_of), "note": "descriptive only, not a signal", "tables": {}}
    for name, syms in (("lake", list(XD.UNIVERSE_L)), ("tradfi", list(XD.TRADFI_T))):
        p = _mini_panel(name, syms, as_of)
        d = XF.build_grid(XF.Grid("snap", name, 1, 0), p, None)
        f = d["f64"]
        i = -1
        t_ms = int(d["i64"]["t_ms"][i])
        rows = []
        first = meta[name]["symbols"]
        for j, s in enumerate(p.syms):
            hist_days = (as_of - datetime.fromisoformat(first[s]["first"])).days if s in first else None
            fr = p.fund.get(s, (np.zeros(0), np.zeros(0)))[1]
            rows.append({"symbol": s, "state_1h": f["state_1h"][i, j], "state_4h": f["state_4h"][i, j], "state_1d": f["state_1d"][i, j],
                         "d_1h": f["dist_1h"][i, j], "d_4h": f["dist_4h"][i, j], "d_1d": f["dist_1d"][i, j],
                         **{a: f[f"score_{a}"][i, j] for a in XF.AGGS}, "tie": f["tie"][i, j],
                         "xsmom7": f["score_XSMOM7"][i, j], "xsmom30": f["score_XSMOM30"][i, j],
                         "medto_musd": f["medto"][i, j] / 1e6 if np.isfinite(f["medto"][i, j]) else None,
                         "funding_last": float(fr[-1]) if len(fr) else None, "history_days": hist_days})
        df = pl.DataFrame(rows).with_columns(pl.col("H2e").rank("ordinal", descending=True).alias("_r"))
        df = df.sort(["H2e", "tie"], descending=True, nulls_last=True)
        out["tables"][name] = {"signal_close": str(datetime.fromtimestamp(t_ms / 1000, UTC)), "rows": df.drop("_r").to_dicts()}
    try:
        from ai_trader.research.frame import market_frame
        from ai_trader.research.regimes import CELL_LABELS, label

        fr = label(market_frame("BTCUSDT", "4h", as_of, start=as_of - timedelta(days=900), oi=False)).drop_nulls("cell")
        c = fr["cell"][-1]
        out["btc_regime"] = {"cell": c, "label": CELL_LABELS.get(c), "at": str(fr["close_ts"][-1]), "dir_score": float(fr["dir_score"][-1])}
    except Exception as e:  # noqa: BLE001
        out["btc_regime"] = {"error": str(e)}
    OUT.write_text(json.dumps(out, indent=1, default=lambda o: None if isinstance(o, float) and not np.isfinite(o) else str(o)), encoding="utf-8")
    return out


if __name__ == "__main__":
    s = snapshot()
    print(s["as_of"], s.get("btc_regime"))
    for k, t in s["tables"].items():
        print(k, t["signal_close"])
        for r in t["rows"][:25]:
            print(f"  {r['symbol']:12s} H2e {r['H2e']!s:6.6s} H3e {r['H3e']!s:7.7s} states {r['state_1h']},{r['state_4h']},{r['state_1d']}")
