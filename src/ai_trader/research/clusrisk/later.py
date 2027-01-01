"""CLUSRISK IP-1 later reads (frozen at the premise commit; registered before any 2027 data; read once on or after the stated date).

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.clusrisk.later mec | osa

Both use EDGE20's frozen 2027 stream (edge20.later._stream_trades: the lake's Bybit universe-L bars, frames as of 2027-09-07 00:00
UTC, 1h paths from 2026-06-01, spec A walked by tstop.core.walk_symbol at k 4.0 from 2026-09-01) and EDGE20's frozen monthly
partitions on the lake's Bybit 1h (edge20.later.lake_rows: clusx.frozen._part_rows' 'lab' partition at the month starts
2027-01-01 .. 2027-06-01, trailing 720 h; btc_beta from the same rows; labels as committed before 2027-01-01 via
clusx.later._raw_labels_at, effective rule). Entries in [2027-01-04, 2027-06-28). Each refuses before 2027-09-14 and without the
premise's all_pass. The nulls are computed at the read by the premise's frozen construction on the 2027 pairs / books (the
thresholds cannot be stated before the 2027 pair set exists); data-failed reads are inconclusive.

mec  MEC-CLUS-JOINTSTOP-L: same-direction concurrent pairs with the later entry in the window, eligible under the 'lab' rows; J as
     the parent (24 h); pbar pooled over 400 persistent relabels; hi / lo = the widest q95 / q05 over 1,000 persistent-cluster,
     persistent-sector and renamed-cluster placebo worlds each; supports iff rho > 1.5 and rho > hi; contradicts iff rho < lo.
     Data-failed with fewer than 20 same-cluster pairs, fewer than 4 origins with a 'lab' partition, or no BTCUSDT 1h bar opening
     on or after 2027-09-06.
osa  OSA-CLUSRISK-BOOK-L: candidates (closed and open) entered from 2027-01-04, the 3-slot books with the sector clause and the
     'lab' cluster clause; daily book net R over the window's UTC days; D = ES5_clus - ES5_lab; hi / lo = the widest q95 / q05 of
     placebo-pair D over the three structures (500 / 250 / 250 pairs); supports iff D > 0 and D > hi; contradicts iff D < 0 and
     D < lo. Data-failed with fewer than 40 candidates, fewer than 4 'lab' origins or the BTCUSDT bar rule.
"""

from __future__ import annotations

import sys
from datetime import UTC, datetime

import numpy as np

from . import common as C

READ_ON = datetime(2027, 9, 14, tzinfo=UTC)
WIN = (C.ms(2027, 1, 4), C.ms(2027, 6, 28))
PINS = ("ai_trader.research.clusrisk.common", "ai_trader.research.clusrisk.premise", "ai_trader.research.clusrisk.later",
        "ai_trader.research.edge20.common", "ai_trader.research.edge20.book", "ai_trader.research.edge20.later", "ai_trader.research.edge19.later",
        "ai_trader.research.tstop.core", "ai_trader.research.clusx.frozen", "ai_trader.agent.trend_sleeves")


def pins() -> dict:
    import importlib
    import inspect

    return {m: C.sha_file(inspect.getsourcefile(importlib.import_module(m))) for m in PINS}


def _verdict(cell: dict) -> str:
    return "supports" if cell.get("pass") else ("contradicts" if cell.get("contra") else "inconclusive")


def load_2027() -> dict:
    from ai_trader.agent import trend_sleeves as TS
    from ai_trader.research.clusx.later import _raw_labels_at
    from ai_trader.research.edge20 import book as B
    from ai_trader.research.edge20 import later as E20L
    from ai_trader.research.redata import common as RC

    st, closed, opened = E20L._stream_trades()
    raw = _raw_labels_at()
    labels = {s: v for s, v in raw.items() if v and v not in RC.EXCLUDED_SECTORS and s not in RC.EXCLUDED_SYMBOLS and s != "BTCUSDT"}
    rows = E20L.lake_rows(st["symbols"], labels)
    n_lab = sum(1 for r in rows if (r["parts"].get("lab") or {}).get("members"))
    K = B.Classes(st["symbols"], labels, rows=rows)
    start = max(WIN[0], int(K.origin_ms[0])) if len(K.origin_ms) else WIN[0]
    cd = B.candidates(closed, opened, list(TS.UNIVERSE_L), start_ms=start)
    syms = list(st["symbols"])
    six = {s: i for i, s in enumerate(syms)}
    tr = cd["trades"]
    return {"st": st, "labels": labels, "rows": rows, "n_lab": n_lab, "K": K, "cd": cd, "syms": syms, "oidx": K.origin_index(cd["entry_ms"]),
            "sym_i": np.asarray([six[t["symbol"]] for t in tr], np.int64), "side": np.asarray([int(t["side"]) for t in tr], np.int64),
            "why": np.asarray([t.get("why") or "open" for t in tr]), "btc_ok": st["last_1h"].get("BTCUSDT", 0) >= C.ms(2027, 9, 6)}


def read_mec(now: datetime | None = None, record: bool = False) -> dict:
    from . import premise as PR

    now = now or datetime.now(UTC)
    if now < READ_ON:
        raise SystemExit(f"MEC-CLUS-JOINTSTOP-L reads on or after {READ_ON:%Y-%m-%d}")
    pr = C.gate()
    L = load_2027()
    cd = L["cd"]
    P = C.concurrent_pairs(L["sym_i"], L["side"], cd["entry_ms"], cd["exit_ms"])
    q = L["K"].origin_index(P["t"])
    T = C.id_table(L["rows"], L["syms"], C.PART)
    LB = C.label_table(T, L["syms"], L["labels"])
    PF = {**P, "q": q, "as": L["sym_i"][P["a"]], "bs": L["sym_i"][P["b"]]}
    J = C.joint_stop(L["why"], cd["exit_ms"], P["a"], P["b"], C.WIN_H)
    el, s = C.same_code(T, q, PF["as"], PF["bs"])
    m = (P["t"] >= WIN[0]) & (P["t"] < WIN[1]) & P["same"] & (q >= 0) & el
    n_same = int((s & m).sum())
    ok = bool(n_same >= 20 and L["n_lab"] >= 4 and L["btc_ok"])
    cell: dict = {"pass": False, "contra": False, "n_same": n_same, "origins_with_lab": L["n_lab"]}
    if ok:
        rng = np.random.default_rng(C.SEED + 900)
        pbar, _, _ = PR.den_pool(T, PF, J, m, rng, C.N_DEN)
        pbar_l, _, _ = PR.den_pool(LB, PF, J, m, rng, C.N_DEN)
        nz = [PR.null_ratios(T, PF, J, m, pbar, rng, C.N_NULL, "persistent")["rho"], PR.null_ratios(LB, PF, J, m, pbar_l, rng, C.N_NULL, "persistent")["rho"],
              PR.null_ratios(T, PF, J, m, pbar, rng, C.N_NULL, "rename")["rho"]]
        rho, n, x = C.ratio(J, s & m, pbar)
        cell = {**cell, **C.ratio_cell(rho, n, nz), "j_same": x, "pbar": pbar}
    out = {"id": "MEC-CLUS-JOINTSTOP-L", "data_ok": ok, "cell": cell, "verdict": _verdict(cell), "pins": pins(), "premise_all_pass": pr["all_pass"]}
    if record:
        C.record("MEC-CLUS-JOINTSTOP-L", "clean_holdout", out["verdict"], {**cell, "data_ok": ok}, note="CLUSRISK later read (clusrisk.later.read_mec)")
    return out


def read_osa(now: datetime | None = None, record: bool = False) -> dict:
    from ai_trader.research.edge20 import book as B

    from . import premise as PR

    now = now or datetime.now(UTC)
    if now < READ_ON:
        raise SystemExit(f"OSA-CLUSRISK-BOOK-L reads on or after {READ_ON:%Y-%m-%d}")
    pr = C.gate()
    L = load_2027()
    cd, K, oidx = L["cd"], L["K"], L["oidx"]
    ok = bool(len(cd["sym"]) >= 40 and L["n_lab"] >= 4 and L["btc_ok"])
    cell: dict = {"pass": False, "contra": False, "candidates": len(cd["sym"]), "origins_with_lab": L["n_lab"]}
    if ok:
        TD = PR.trade_days(L)
        d0, d1 = WIN[0] // C.DAY, WIN[1] // C.DAY
        a0 = B.run_book(cd, oidx, K.table("sector"))["admitted"]
        a1 = B.run_book(cd, oidx, K.table(C.PART))["admitted"]
        D = C.es(PR.book_series(TD, a1, d0, d1)) - C.es(PR.book_series(TD, a0, d0, d1))
        nz = []
        for arm, n_pair, off, pers in ((C.PART, C.N_PAIR, 0, False), ("sector", C.N_PAIR_SECTOR, 1, False), (C.PART, C.N_PAIR_PERS, 2, True)):
            rng = np.random.default_rng(C.SEED + 950 + off)
            x = np.full(n_pair, np.nan)
            for i in range(n_pair):
                ids0 = PR.persistent_ids(K, arm, rng) if pers else K.permuted(arm, rng)
                ids1 = PR.persistent_ids(K, arm, rng) if pers else K.permuted(arm, rng)
                b0 = B.run_book(cd, oidx, K.table(arm, ids0))["admitted"]
                b1 = B.run_book(cd, oidx, K.table(arm, ids1))["admitted"]
                x[i] = C.es(PR.book_series(TD, b1, d0, d1)) - C.es(PR.book_series(TD, b0, d0, d1))
            nz.append(x)
        cell = {**cell, **C.d_cell(D, nz), "diff_days_share": PR.diff_days(TD, a0, a1, d0, d1)}
    out = {"id": "OSA-CLUSRISK-BOOK-L", "data_ok": ok, "cell": cell, "verdict": _verdict(cell), "pins": pins(), "premise_all_pass": pr["all_pass"]}
    if record:
        C.record("OSA-CLUSRISK-BOOK-L", "clean_holdout", out["verdict"], {**cell, "data_ok": ok}, note="CLUSRISK later read (clusrisk.later.read_osa)")
    return out


if __name__ == "__main__":
    for part in sys.argv[1:]:
        print({"mec": read_mec, "osa": read_osa}[part]())
