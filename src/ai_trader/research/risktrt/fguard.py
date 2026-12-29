"""H-TRT-FGUARD: is the funding guard's premise a per-coin trait? The desk tape says 'funding negative' when the last settled
rate known at the cycle is below zero (live/players.py funding / pattern); the guard (H-DESK-FG1) skips non-blocked crypto
shorts then. Per coin: among evaluation times whose last known print is negative, the share whose next-72 h settled funding
sums below zero (shorts keep paying). Persistence = Spearman of that share between two windows.

Evaluation times: every UTC hour + 10 minutes (the desk cycles run at hh:09 / hh:39). Last known print = the latest
settlement with ts + 2 s <= tau (lake known_ts = ts + 2,000 ms; altwk prints carry the same ts). Outcome: sum of the rates
settled in (tau, tau + 72 h] < 0. Series: readaud.fread.merged_series (lake before 2024-12-01, altwk Bybit funding after); crypto perps only
(fphi.crypto_symbols: the guard skips crypto shorts).
"""

from __future__ import annotations

import numpy as np
import polars as pl

from ai_trader.research.risktrt import common as C

TAU_OFF = 10 * 60_000
KNOWN_LAG = 2_000
H72 = 72 * C.H1
ALTWK_END = C.ms(2026, 12, 18, 16)
MIN_HOURS = 100
RHO_MIN, RHO_LB = 0.5, 0.3
WIN = {"IS": ((C.ms(2021, 1, 1), C.ms(2023, 1, 1)), (C.ms(2023, 1, 1), C.CUT - H72)),
       "HO": ((C.ms(2024, 12, 1), C.CUT - H72), (C.CUT, ALTWK_END - H72))}


def hours_of(ts: np.ndarray, r: np.ndarray, lo: int, hi: int) -> tuple[np.ndarray, np.ndarray]:
    """For tau = every hour + 10 min in [lo, hi) with a known print and the series covering tau + 72 h: (neg_last, neg_next72)."""
    ts = np.asarray(ts, np.int64)
    r = np.asarray(r, float)
    if len(ts) < 2:
        return np.zeros(0, bool), np.zeros(0, bool)
    start = max(lo, int(ts[0]) + C.H1) // C.H1 * C.H1
    tau = np.arange(start, hi, C.H1, dtype=np.int64) + TAU_OFF
    tau = tau[(tau < hi) & (tau + H72 <= ts[-1])]
    if not len(tau):
        return np.zeros(0, bool), np.zeros(0, bool)
    i_last = np.searchsorted(ts + KNOWN_LAG, tau, "right") - 1
    ok = i_last >= 0
    tau, i_last = tau[ok], i_last[ok]
    cs = np.r_[0.0, np.cumsum(r)]
    j0 = np.searchsorted(ts, tau, "right")
    j1 = np.searchsorted(ts, tau + H72, "right")
    nxt = cs[j1] - cs[j0]
    return r[i_last] < 0, nxt < 0


def panel(symbols: list[str] | None = None) -> pl.DataFrame:
    from ai_trader.research.readaud import fread as F
    from ai_trader.research.risktrt.fphi import crypto_symbols

    syms = symbols or crypto_symbols()
    rows = []
    for s in syms:
        ts, r = F.merged_series(s)
        for sg, wins in WIN.items():
            for half, (lo, hi) in zip(("A", "B"), wins, strict=True):
                neg, nxt = hours_of(ts, r, lo, hi)
                n = int(neg.sum())
                rows.append({"symbol": s, "seg": sg, "half": half, "hours": int(len(neg)), "neg_hours": n,
                             "share": float(nxt[neg].mean()) if n else None})
    return pl.DataFrame(rows)


def counts(p: pl.DataFrame) -> dict:
    out = {}
    for sg in WIN:
        a = p.filter((pl.col("seg") == sg) & (pl.col("half") == "A"))
        b = p.filter((pl.col("seg") == sg) & (pl.col("half") == "B"))
        j = a.join(b, on="symbol", suffix="_B")
        el = j.filter((pl.col("neg_hours") >= MIN_HOURS) & (pl.col("neg_hours_B") >= MIN_HOURS))
        out[sg] = {"coins_with_data": int(((j["hours"] > 0) & (j["hours_B"] > 0)).sum()), "eligible": el.height,
                   "neg_hours_A_median": float(el["neg_hours"].median()) if el.height else None,
                   "neg_hours_B_median": float(el["neg_hours_B"].median()) if el.height else None}
    return out


def study(p: pl.DataFrame | None = None) -> dict:
    from ai_trader.research.costaud import common as CC

    p = p if p is not None else panel()
    p.write_parquet(C.out("fguard_panel.parquet"))
    res = {}
    for sg in WIN:
        a = p.filter((pl.col("seg") == sg) & (pl.col("half") == "A"))
        b = p.filter((pl.col("seg") == sg) & (pl.col("half") == "B"))
        el = a.join(b, on="symbol", suffix="_B").filter((pl.col("neg_hours") >= MIN_HOURS) & (pl.col("neg_hours_B") >= MIN_HOURS))
        r = CC.spearman_boot(el["share"].to_numpy(), el["share_B"].to_numpy())
        if r.get("rho") is None:
            res[sg] = {"coins": el.height, "pass": False, "fail": False}
            continue
        r.update({"coins": el.height, "p_analytic": C.fisher_z_p(r["rho"], r["n"], RHO_LB),
                  "share_A_median": float(el["share"].median()), "share_B_median": float(el["share_B"].median()),
                  "pooled_share_A": float((el["share"] * el["neg_hours"]).sum() / el["neg_hours"].sum()),
                  "pooled_share_B": float((el["share_B"] * el["neg_hours_B"]).sum() / el["neg_hours_B"].sum()),
                  "pass": bool(r["rho"] >= RHO_MIN and r["p10"] > RHO_LB), "fail": bool(r["p95"] < RHO_MIN)})
        res[sg] = r
    C.save("res_fguard.json", res)
    return res
