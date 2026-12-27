"""TRENDX H-TRENDX-2: 4h spec A (the deployed frequency) on the DCX point-in-time tier 1-3 universe (TRX C_4h member flag)
vs 4h spec A on the six Book v1c coins (registered 4f75458).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/ops/governor.py run --mb 800 --slots light --threads 1 --name trendx_c4h -- \
        .venv/Scripts/python.exe -W ignore -m ai_trader.research.trendx.c4h      # -> data/research/trendx/q1_c4h.json, books_c4h.npz
"""

from __future__ import annotations

import json
from datetime import UTC, datetime

import numpy as np

from ai_trader.research.trendx import common as C
from ai_trader.research.trendx import data as DT

IS0_4H = int(datetime(2025, 3, 1, tzinfo=UTC).timestamp() * 1000) // C.DAY
OLD0 = int(datetime(2021, 1, 1, tzinfo=UTC).timestamp() * 1000) // C.DAY
OLD1 = int(datetime(2024, 12, 31, tzinfo=UTC).timestamp() * 1000) // C.DAY
LB6 = 414


def counts(insts: dict, mask_of) -> dict[int, float]:
    """cts -> number of symbols whose mask is true at the bar closing at cts."""
    allc, _allm = [], []
    for s, a in insts.items():
        m = mask_of(s, a)
        allc.append(a["cts"][m])
    c = np.concatenate(allc) if allc else np.zeros(0, np.int64)
    u, n = np.unique(c, return_counts=True)
    return dict(zip(u.tolist(), n.astype(float).tolist()))


def book(insts: dict, syms, allow_of, n_at: dict, key: str = "s_a", rows=None, tag="", **kw) -> np.ndarray:
    b = np.zeros(C.ND)
    for s in syms:
        a = insts.get(s)
        if a is None:
            continue
        allow = allow_of(s, a)
        if not allow.any():
            continue
        forced = int(a["bday"][-1]) < C.END - 1
        trs = C.walk(a["o"], a["h"], a["l"], a[key], a["sigma"], allow, forced_last=forced, **{k: v for k, v in kw.items() if k in ("theta", "stop_k")})
        if not trs:
            continue
        w = np.array([1.0 / max(n_at.get(int(a["cts"][t.di]), 1.0), 1.0) for t in trs])
        C.trade_pnl(DT.inst(s, a), trs, w, b, rows=rows, tag=tag, **{k: v for k, v in kw.items() if k in ("stress", "cost_mult", "funding")})
    return b


def run() -> dict:
    insts = DT.load_insts("c4h")
    meta = json.loads((C.OUT / "c4h_meta.json").read_text())
    res = {"ts": datetime.now(UTC).isoformat(timespec="seconds"), "reconcile_min_corr": meta.get("reconcile_min_corr"),
           "reconcile": meta.get("reconcile_zoo_vs_modx")}
    mem = lambda s, a: a["member"].astype(bool) & (np.arange(len(a["cts"])) >= LB6)
    six = lambda s, a: (np.arange(len(a["cts"])) >= LB6) if s in C.COINS6 else np.zeros(len(a["cts"]), bool)
    n_mem, n_six = counts(insts, mem), counts(insts, six)
    rows: list = []
    books = {"MEMBERS": book(insts, list(insts), mem, n_mem, rows=rows, tag="C4H-MEMBERS"),
             "COINS6": book(insts, C.COINS6, six, n_six, rows=rows, tag="C4H-COINS6")}
    books["MEMBERS|stress"] = book(insts, list(insts), mem, n_mem, stress=True)
    books["COINS6|stress"] = book(insts, C.COINS6, six, n_six, stress=True)
    res["H2"] = C.compare(books["MEMBERS"], books["COINS6"], is0=IS0_4H)
    res["H2_stress"] = C.compare(books["MEMBERS|stress"], books["COINS6|stress"], is0=IS0_4H)
    res["old_2021_2024_survivors"] = {"MEMBERS": C.sharpe_seg(books["MEMBERS"], OLD0, OLD1), "COINS6": C.sharpe_seg(books["COINS6"], OLD0, OLD1)}
    nm = np.array([v for k, v in n_mem.items() if k // C.DAY >= IS0_4H])
    res["members_per_bar"] = {"median": float(np.median(nm)) if len(nm) else None, "max": float(nm.max()) if len(nm) else None}
    df = C.trades_df(rows)
    res["trades"] = {t: {"IS": int(((df["tag"] == t) & (df["entry_day"] >= IS0_4H) & (df["exit_day"] < C.CUT)).sum()),
                         "HO": int(((df["tag"] == t) & (df["entry_day"] >= C.CUT)).sum())} for t in ("C4H-MEMBERS", "C4H-COINS6")}
    res["summaries"] = {k: C.summ(v, is0=IS0_4H) for k, v in books.items()}
    (C.OUT / "q1_c4h.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    np.savez_compressed(C.OUT / "books_c4h.npz", days=np.arange(C.D0, C.END + 1), **{k.replace("|", "__"): v for k, v in books.items()})
    return res


if __name__ == "__main__":
    r = run()
    print(json.dumps({"rec": r["reconcile_min_corr"], "H2": {s: (r["H2"][s]["alt"].get("sharpe"), r["H2"][s]["base"].get("sharpe"), r["H2"][s]["diff"]["diff"],
                                                                 r["H2"][s]["diff"]["p_le0"]) for s in ("llm_in_sample", "clean_holdout")},
                      "v": r["H2"]["verdict"], "old": r["old_2021_2024_survivors"], "n": r["members_per_bar"], "trades": r["trades"]}, indent=1, default=float))
