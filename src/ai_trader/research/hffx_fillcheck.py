"""HFFX F2 fill validation: the session grid on DCXT TC bars (1m bars built from the BlackBull t1 ticks: real mid, real
per-minute spreads) vs the same sessions on the BC bars used by H-HFFX-4 (m1 bid + spread model). Reports the bar-model
vs tick-bar fill error (fills per session, net R per session) on the common tick days. Descriptive.

    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.hffx_fillcheck      -> data/research/hffx/p2/fillcheck.json
"""

from __future__ import annotations

import json

import numpy as np
import polars as pl

from ai_trader.research import hffx_data as HD
from ai_trader.research import hffx_p2 as Q
from ai_trader.research import hffx_study as S

CHECK = {"SPX500": "US", "NAS100": "US", "XAUUSD": "EU", "EURUSD": "EU"}


def build_tc(sym: str) -> None:
    b = pl.read_parquet(HD.BC / f"TC_{sym}" / "1m.parquet").rename({"comm6": "comm"})
    cols = ["ts", "open", "high", "low", "close", "volume", "turnover", "hs_fill", "hs_med", "hs_p90", "comm"]
    p = HD.BARS / f"TC_{sym}"
    p.mkdir(parents=True, exist_ok=True)
    b.select(cols).with_columns(pl.lit(1, pl.Int64).alias("tier")).write_parquet(p / "1m.parquet")


def main() -> None:
    lgs = HD.legs()
    items = []
    for k, (sym, sn) in enumerate(CHECK.items()):
        build_tc(sym)
        sp = S.SESSIONS[sn]
        sess = [{"code": sp["code"], "tz": sp["tz"], "minute": sp["minute"], "wd": sp["wd"], "L": list(S.F2_L), "n": list(S.F2_N),
                 "c": list(S.F2_C), "placebo": False}]
        for j, src in enumerate((sym, f"TC_{sym}")):
            lg = {**lgs[sym]}
            it = {"id": 2 * k + j, "name": f"{src}|1m", "tf": "1m", "bar_ms": 60_000, "start_ms": 0,
                  "legs": [{"path": str(HD.bar_path(src, "1m")), "funding": lg["funding"], "tick": lg["tick"], "cost": lg["cost"],
                            "thr_hc": True, "max_tier": 1}], "sess": sess}
            items.append(it)
    stem = S.run_manifest(S.RUNS / "C_fillcheck", items, threads=1)
    t = S.load_trades(stem).filter(pl.col("job") == 4)
    mk = t.filter(pl.col("reason") == 9).select("item", "var", "sig_ts", pl.col("risk").alias("alpha"))
    tr = t.filter(pl.col("reason") != 9).with_columns((pl.col("gross") - pl.col("cost") - pl.col("fund")).alias("net")).group_by(
        "item", "var", "sig_ts").agg(pl.len().alias("fills"), pl.col("net").sum())
    o = mk.join(tr, on=["item", "var", "sig_ts"], how="left").fill_null(0).with_columns((pl.col("net") / pl.col("alpha")).alias("R"))
    out = {}
    for k, sym in enumerate(CHECK):
        a = o.filter(pl.col("item") == 2 * k).drop("item")
        b = o.filter(pl.col("item") == 2 * k + 1).drop("item")
        j = a.join(b, on=["var", "sig_ts"], suffix="_tc")
        if not j.height:
            out[sym] = {"common_sessions": 0}
            continue
        df = (j["fills"] - j["fills_tc"]).to_numpy()
        out[sym] = {"common_session_variants": j.height, "sessions": j["sig_ts"].n_unique(), "fills_bc": float(j["fills"].mean()),
                    "fills_tc": float(j["fills_tc"].mean()), "share_fill_count_differs": float(np.mean(df != 0)),
                    "R_bc": float(j["R"].mean()), "R_tc": float(j["R_tc"].mean()), "R_mean_abs_diff": float((j["R"] - j["R_tc"]).abs().mean()),
                    "corr_R": float(np.corrcoef(j["R"].to_numpy(), j["R_tc"].to_numpy())[0, 1]) if j.height > 2 else float("nan"),
                    "alpha_ratio_tc_bc": float((j["alpha_tc"] / j["alpha"]).median())}
        print(sym, json.dumps(out[sym]))
    Q.P2.mkdir(parents=True, exist_ok=True)
    (Q.P2 / "fillcheck.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
