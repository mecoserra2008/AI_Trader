"""D-SPECA-NOTIONAL: each spec A entry's notional against its entry hour's quote volume (bn and by streams), as registered
(a5e4f67). Frozen code imported read only: stopbn.data (bn_stream, bn_bars_1h), tstop.core.walk_symbol / tstop.data.BN_START
(the walk tstop.data.bn_trades runs, kept here with entry / stop), BYSTREAM's frozen stream parquet. No R or P&L read out.

    $G .venv/Scripts/python.exe -m ai_trader.research.dchk22.notional [bn|by]
"""

from __future__ import annotations

import gc
import sys
from datetime import UTC, datetime

import numpy as np
import polars as pl
import yaml

from . import common as C

H1 = 3_600_000
CUT = int(datetime(2026, 7, 1, tzinfo=UTC).timestamp() * 1000)
NOTIONALS = (10_000.0, 100_000.0, 1_000_000.0)
EQUITIES = (10_000.0, 100_000.0, 1_000_000.0)
THR = (0.005, 0.02)
QS = (0.05, 0.10, 0.25, 0.50)


def risk_pct() -> float:
    return float(yaml.safe_load((C.ROOT / "config" / "risk.yaml").read_text(encoding="utf-8"))["risk_per_trade_pct"])


def entry_qv(ts: np.ndarray, qv: np.ndarray, entry_ms: int) -> tuple[float | None, str, float | None]:
    i = int(np.searchsorted(ts, entry_ms, side="left"))
    how = "exact"
    if i < len(ts) and ts[i] == entry_ms:
        q = float(qv[i])
    else:
        j = i - 1
        if j >= 0 and ts[j] >= entry_ms - 4 * H1:
            q, how = float(qv[j]), "fallback"
        else:
            q, how = None, "none"
    lo = int(np.searchsorted(ts, entry_ms - 24 * H1, side="left"))
    med24 = float(np.median(qv[lo:i])) if i - lo >= 12 else None
    return q, how, med24


def bn_rows() -> tuple[list[dict], dict]:
    from ai_trader.agent import trend_sleeves as TS
    from ai_trader.research.stopbn.data import bn_bars_1h, bn_stream
    from ai_trader.research.tstop import common as TC
    from ai_trader.research.tstop import core as K
    from ai_trader.research.tstop.data import BN_START

    rows, info = [], {"symbols": [], "absent": []}
    for s in list(TS.UNIVERSE_L):
        st = bn_stream([s])
        if s not in st["symbols"]:
            info["absent"].append(s)
            continue
        d = st["data"][s]
        tr, op = K.walk_symbol(s, d, TC.BN_K, BN_START, TC.BN_END + 10 * TC.DAY)
        b1, _ = bn_bars_1h(s)
        ts, qv = b1["ts"].to_numpy().astype(np.int64), b1["turnover"].to_numpy().astype(float)
        trades = [dict(t, open=False) for t in tr] + ([dict(op, open=True)] if op else [])
        for t in trades:
            q, how, m24 = entry_qv(ts, qv, int(t["entry_ms"]))
            rows.append({"stream": "bn", "symbol": s, "entry_ms": int(t["entry_ms"]), "entry": float(t["entry"]), "stop": float(t["stop"]), "open": t["open"],
                         "qv": q, "qv_how": how, "qv_med24": m24})
        info["symbols"].append(s)
        C.log("bn", s, len(trades))
        del st, d, b1
        gc.collect()
    return rows, info


def by_rows() -> tuple[list[dict], dict]:
    p = C.ROOT / "data" / "research" / "bystream" / "stream.parquet"
    st = pl.read_parquet(p, columns=["symbol", "entry_ms", "entry", "stop", "exit_ms"])
    rows, info = [], {"stream_sha256": C.sha256_file(p)[:16], "trades": st.height, "missing_by1h": []}
    for (s,), g in st.group_by(["symbol"], maintain_order=True):
        f = C.ROOT / "data" / "research" / "casclong" / "by1h" / f"{s}.parquet"
        if not f.exists():
            info["missing_by1h"].append(s)
            continue
        b = pl.read_parquet(f, columns=["ts", "qv"]).sort("ts")
        ts, qv = b["ts"].to_numpy().astype(np.int64), b["qv"].cast(pl.Float64).fill_null(0.0).to_numpy()
        for t in g.iter_rows(named=True):
            q, how, m24 = entry_qv(ts, qv, int(t["entry_ms"]))
            rows.append({"stream": "by", "symbol": s, "entry_ms": int(t["entry_ms"]), "entry": t["entry"], "stop": t["stop"], "open": t["exit_ms"] is None,
                         "qv": q, "qv_how": how, "qv_med24": m24})
    return rows, info


def summarise(rows: list[dict], rp: float) -> dict:
    df = pl.DataFrame(rows)
    df = df.with_columns(pl.from_epoch("entry_ms", time_unit="ms").dt.year().alias("era"),
                         pl.when(pl.col("entry_ms") < CUT).then(pl.lit("IS")).otherwise(pl.lit("HO")).alias("seg"),
                         ((pl.col("entry") - pl.col("stop")).abs() / pl.col("entry")).alias("stop_frac"))
    out = {"trades": df.height, "qv_how": dict(df.group_by("qv_how").len().iter_rows()), "excluded_no_qv": df.filter(pl.col("qv").is_null() | (pl.col("qv") <= 0)).height}
    ok = df.filter(pl.col("qv").is_not_null() & (pl.col("qv") > 0))
    out["used"] = ok.height

    def cells(frame: pl.DataFrame, col: str) -> dict:
        res = {}
        for key, g in [("all", frame)] + [(str(k[0]), x) for k, x in frame.group_by([col], maintain_order=True)]:
            q = g["qv"].to_numpy()
            c = {"n": g.height, "qv_q": {str(k): float(np.quantile(q, k)) for k in QS}}
            for n in NOTIONALS:
                for t in THR:
                    c[f"fixed_{int(n)}_gt_{t}"] = int((n / q > t).sum())
            sf = g["stop_frac"].to_numpy()
            good = np.isfinite(sf) & (sf > 0)
            for e in EQUITIES:
                nn = e * rp / 100.0 / sf[good]
                for t in THR:
                    c[f"risk_{int(e)}_gt_{t}"] = int((nn / q[good] > t).sum())
                c[f"risk_{int(e)}_notional_median"] = float(np.median(nn)) if good.any() else None
            c["risk_judged"] = int(good.sum())
            res[key] = c
        return res

    out["by_era"] = cells(ok.sort("entry_ms"), "era")
    out["by_seg"] = {k: v for k, v in cells(ok, "seg").items() if k != "all"}
    q = ok["qv"].to_numpy()
    out["capacity_line"] = {f"{int(100 * p)}pct_exceed_{t}": float(t * np.quantile(q, p)) for p in (0.10, 0.25, 0.50) for t in THR}
    m24 = ok["qv_med24"].drop_nulls().to_numpy()
    out["arm_med24"] = {"n": len(m24), "qv_q": {str(k): float(np.quantile(m24, k)) for k in QS} if len(m24) else None,
                        **{f"fixed_{int(n)}_gt_{t}": int((n / m24 > t).sum()) for n in NOTIONALS for t in THR}}
    ho = ok.filter(pl.col("seg") == "HO")["qv"].to_numpy()
    out["capacity_line_HO"] = {f"{int(100 * p)}pct_exceed_{t}": float(t * np.quantile(ho, p)) for p in (0.10, 0.25, 0.50) for t in THR} if len(ho) else None
    out["stop_frac_q"] = {str(k): float(np.nanquantile(ok["stop_frac"].to_numpy(), k)) for k in (0.1, 0.5, 0.9)}
    return out


def main() -> dict:
    which = sys.argv[1:] or ["bn", "by"]
    rp = risk_pct()
    res = C.load("d_speca_notional.json") if (C.OUT / "d_speca_notional.json").exists() else {}
    res["risk_per_trade_pct"] = rp
    for w in which:
        rows, info = bn_rows() if w == "bn" else by_rows()
        res[w] = {"info": info, **summarise(rows, rp)}
        C.log(w, "trades", res[w]["trades"], "used", res[w]["used"], "capacity", {k: round(v) for k, v in res[w]["capacity_line"].items()})
        C.save("d_speca_notional.json", res)
    return res


if __name__ == "__main__":
    main()
