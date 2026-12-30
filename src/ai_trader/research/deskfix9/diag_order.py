"""D-KILL-1R post-run diagnostic (NOT registered; disclosed in the report): why the day-bootstrap first-100 mean sits below
the shift. R against holding time; the first 100 trades by synthetic exit vs by synthetic entry (shift +0.10, 1,000
day-bootstrap sequences, seed [20261231, 7]); on the real history, the first 100 trades entered on / after every 30-day
start, ordered by exit vs by entry (shifted so the sleeve's full-sample mean is +0.10).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.deskfix9.diag_order
"""

from __future__ import annotations

import json

import numpy as np
import polars as pl

from ai_trader.research.deskfix9 import kill as K


def first_k_means(ent: np.ndarray, ext: np.ndarray, r: np.ndarray, k: int = 100) -> tuple[float, float]:
    """Mean R of the first k trades by exit time (the kill rule's order) and by entry time."""
    oe = np.lexsort((ent, ext))[:k]
    on = np.lexsort((ext, ent))[:k]
    return float(r[oe].mean()), float(r[on].mean())


def sleeve_diag(tr: list[dict], shift: float = 0.10, n_seq: int = 1000) -> dict:
    from ai_trader.agent import trend_sleeves as TS

    S = K.DaySampler(tr, TS.MIN_BLOCK_DAYS)
    r = np.array([t["R"] for t in tr])
    h = np.array([t["hold_days"] for t in tr])
    q = np.quantile(h, [0, 1 / 3, 2 / 3, 1])
    o = {"mean_R_by_hold_tercile": [float(r[(h >= a) & (h <= b)].mean()) for a, b in zip(q[:-1], q[1:], strict=True)],
         "hold_tercile_edges_days": [float(q[1]), float(q[2])], "corr_R_hold": float(np.corrcoef(r, h)[0, 1])}
    rng = np.random.default_rng([K.SEED, 7])
    nd = int(np.ceil(1.6 * 1000 / S.rate)) + 30
    ex, en, ex1000 = [], [], []
    for days in S.day_draws(nd, n_seq, rng):
        parts = [S.by_day[S.start[x]:S.start[x] + S.cnt[x]] for x in days]
        ix = np.concatenate(parts)
        sd = np.repeat(np.arange(len(days)), [len(p) for p in parts])
        ent = sd * K.DAY_MS + S.tod[ix]
        ext = ent + S.hold[ix]
        rr = S.r[ix] - S.mean + shift
        a, b = first_k_means(ent, ext, rr)
        ex.append(a)
        en.append(b)
        ex1000.append(float(rr[np.lexsort((ent, ext))[:1000]].mean()))
    ex, en = np.array(ex), np.array(en)
    o["synthetic_m+0.10"] = {"first100_by_exit_median": float(np.median(ex)), "first100_by_exit_mean": float(ex.mean()), "P_lt_-0.30_by_exit": float((ex < -0.3).mean()),
                             "first100_by_entry_median": float(np.median(en)), "first100_by_entry_mean": float(en.mean()), "P_lt_-0.30_by_entry": float((en < -0.3).mean()),
                             "first1000_by_exit_mean": float(np.mean(ex1000))}
    ent_r = np.array([t["entry_ms"] for t in tr])
    ext_r = np.array([t["exit_ms"] for t in tr])
    m_ex, m_en = [], []
    for st in np.arange(ent_r.min(), ent_r.max() - 400 * K.DAY_MS, 30 * K.DAY_MS):
        sel = np.where(ent_r >= st)[0]
        if len(sel) < 100:
            continue
        a, b = first_k_means(ent_r[sel], ext_r[sel], r[sel] - S.mean + shift)
        m_ex.append(a)
        m_en.append(b)
    m_ex, m_en = np.array(m_ex), np.array(m_en)
    o["history_starts_every_30d_shift_+0.10"] = {"n_starts": len(m_ex), "by_exit_median": float(np.median(m_ex)), "by_exit_P_lt_-0.30": float((m_ex < -0.3).mean()),
                                                 "by_entry_median": float(np.median(m_en)), "by_entry_P_lt_-0.30": float((m_en < -0.3).mean())}
    return o


def main() -> dict:
    from ai_trader.agent import trend_sleeves as TS

    d = pl.read_parquet(K.ER)
    fs = int(TS.FORWARD_START.timestamp() * 1000)
    out = {s: sleeve_diag(K.sleeve_trades(d, s, fs)) for s in K.SLEEVES}
    K._guard(K.OUT / "diag_order.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    main()
