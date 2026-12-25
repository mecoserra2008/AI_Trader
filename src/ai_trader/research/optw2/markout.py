"""OPTW2 family M (amendment 10): passive-side markout pilot on the BTC every-print files already on disk
(data/research/opx/raw/opt, 2026-09-25 .. 2026-12-04; all clean_holdout). UPPER BOUND: no queue position; our own passive
fills would be adversely selected.

Per non-block, non-combo print (taker side s = +1 buy / -1 sell): V = mark x index (USD per coin),
  es  = s x (price - mark) x index                    (the passive side's effective half-spread vs the mark)
  m_h = s x ((V_{t+h} - V_t) - Delta (index_{t+h} - index_t)), V_{t+h} from the instrument's first print at or after t + h
        within h / 2 + 5 min (else missing); Delta = Black-76 delta at the print IV with F = index
  markout_h = es - m_h - fee, fee = min(0.03 % x index, 12.5 % x price x index)
Reported in bp of the underlying, by horizon {1 m, 10 m, 1 h, 1 d} x tenor x |delta| bucket, day-clustered (t over day means).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.optw2.markout -> data/research/optw2/markout.json
"""

from __future__ import annotations

import json
import math

import numpy as np
import polars as pl

from ai_trader.research.optw2 import surface as SF

H = {"1m": 60_000, "10m": 600_000, "1h": 3_600_000, "1d": 86_400_000}


def load() -> pl.DataFrame:
    parts = []
    for f in sorted(SF.OPX_RAW.glob("*.parquet")):
        d = pl.read_parquet(f, columns=["ts", "instrument", "exp_ms", "K", "cp", "price", "mark", "iv", "index", "side", "block", "combo"])
        parts.append(d.filter(~pl.col("block") & ~pl.col("combo")).drop("block", "combo"))
    return pl.concat(parts).sort("ts")


def run() -> dict:
    from scipy.special import ndtr

    d = load()
    tau = (d["exp_ms"].to_numpy() - d["ts"].to_numpy()) / (365.0 * 86_400_000)
    iv = d["iv"].to_numpy() / 100.0
    S = d["index"].to_numpy()
    K = d["K"].to_numpy()
    with np.errstate(all="ignore"):
        v = iv * np.sqrt(np.maximum(tau, 1e-9))
        d1 = (np.log(S / K) + 0.5 * v * v) / v
        delta = np.where(d["cp"].to_numpy() > 0, ndtr(d1), ndtr(d1) - 1.0)
    d = d.with_columns(pl.Series("tau_d", tau * 365), pl.Series("delta", delta), (pl.col("mark") * pl.col("index")).alias("V"),
                       (pl.col("side") * (pl.col("price") - pl.col("mark")) * pl.col("index")).alias("es"),
                       pl.min_horizontal(0.0003 * pl.col("index"), 0.125 * pl.col("price") * pl.col("index")).alias("fee"),
                       pl.from_epoch("ts", time_unit="ms").dt.date().alias("day"))
    d = d.filter(pl.col("delta").is_finite() & (pl.col("tau_d") > 0))
    d = d.with_columns(pl.col("instrument").cast(pl.Categorical).to_physical().alias("iid")).drop("instrument", "exp_ms", "K", "iv", "mark")
    d = d.with_columns(pl.when(pl.col("tau_d") <= 2).then(pl.lit("t<=2d")).when(pl.col("tau_d") <= 10).then(pl.lit("t3-10d"))
                       .when(pl.col("tau_d") <= 45).then(pl.lit("t11-45d")).otherwise(pl.lit("t>45d")).alias("tb"),
                       pl.when(pl.col("delta").abs() >= 0.40).then(pl.lit("d40-60")).when(pl.col("delta").abs() >= 0.25).then(pl.lit("d25-40"))
                       .when(pl.col("delta").abs() >= 0.10).then(pl.lit("d10-25")).otherwise(pl.lit("d<10")).alias("db"))
    d = d.drop("price", "cp")
    fut = d.select("iid", pl.col("ts").alias("ts_f"), pl.col("V").alias("V_f"), pl.col("index").alias("idx_f")).sort("ts_f")
    res: dict = {"fee_check": "Deribit public/get_instruments 2026-12-25 ~01:30 UTC: BTC and ETH options maker_commission = taker_commission = 0.0003 (0.03 % of underlying); 12.5 % premium cap per the registered fee rule",
                 "n_prints": d.height, "days": d["day"].n_unique(), "first": str(d["day"].min()), "last": str(d["day"].max()),
                 "units": "bp of the underlying per print (unweighted); day-clustered t", "horizons": {}}
    for hk, hms in H.items():
        q = d.select("iid", "day", "tb", "db", "side", "V", "index", "delta", "es", "fee", (pl.col("ts") + hms).alias("tq")).sort("tq")
        j = q.join_asof(fut, left_on="tq", right_on="ts_f", by="iid", strategy="forward", tolerance=hms // 2 + 300_000, check_sortedness=False)
        j = j.filter(pl.col("V_f").is_not_null())
        j = j.with_columns((pl.col("side") * ((pl.col("V_f") - pl.col("V")) - pl.col("delta") * (pl.col("idx_f") - pl.col("index")))).alias("m"))
        j = j.with_columns(((pl.col("es") - pl.col("m") - pl.col("fee")) / pl.col("index") * 1e4).alias("mk_bp"),
                           (pl.col("es") / pl.col("index") * 1e4).alias("es_bp"),
                           ((pl.col("es") - pl.col("m")) / pl.col("index") * 1e4).alias("mk0_bp"), (pl.col("m") / pl.col("index") * 1e4).alias("m_bp"),
                           (pl.col("fee") / pl.col("index") * 1e4).alias("fee_bp"))
        j = j.filter(pl.col("mk_bp").is_finite() & pl.col("es_bp").is_finite())
        out = {"coverage": j.height / d.height}
        del q
        for key, g in [("all", j)] + [(f"{a}|{b}", gg) for (a, b), gg in j.group_by(["tb", "db"])]:
            dm = g.group_by("day").agg(pl.col("mk_bp").mean(), pl.col("mk0_bp").mean(), pl.col("es_bp").mean(), pl.col("m_bp").mean(), pl.col("fee_bp").mean(), pl.len())
            x = dm["mk_bp"].to_numpy()
            n = len(x)
            out[key] = {"n_prints": g.height, "n_days": n, "markout_bp": float(x.mean()) if n else float("nan"),
                        "t": float(x.mean() / (x.std(ddof=1) / math.sqrt(n))) if n > 2 and x.std(ddof=1) > 0 else float("nan"),
                        "markout_zero_fee_bp": float(dm["mk0_bp"].mean()) if n else float("nan"),
                        "t_zero_fee": float(dm["mk0_bp"].mean() / (dm["mk0_bp"].std() / math.sqrt(n))) if n > 2 and dm["mk0_bp"].std() > 0 else float("nan"),
                        "es_bp": float(dm["es_bp"].mean()), "move_bp": float(dm["m_bp"].mean()), "fee_bp": float(dm["fee_bp"].mean())}
        res["horizons"][hk] = out
    (SF.OUT / "markout.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    return res


if __name__ == "__main__":
    r = run()
    print(json.dumps({h: {k: v for k, v in x.items() if k in ("coverage", "all")} for h, x in r["horizons"].items()}, indent=1))
