"""VRPTR IP-1 later reads (frozen at the premise commit; registered before any 2027 data of the window; read once on or after the
stated date).

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.vrptr.later mec | ovl

Stream: EDGE20's frozen 2027 stream (edge20.later._stream_trades: the lake's Bybit universe-L bars, frames as of 2027-09-07 00:00 UTC,
1h paths from 2026-06-01, spec A walked by tstop.core.walk_symbol at k 4.0 from 2026-09-01).
State: S_d = ln(w1_d / RV24_d) as the premise (common.build_states), with w1 from OPTREL's day file through 2026-12-17 and, for later
days, O6F's estimator run in memory (optw3.common.Ctx3('BTC') + o6fomc.build.fix_ext + o6fomc.build.price_day; it needs the BTC option
fits extended through 2027-06-30, a user-approved refresh: ideation section 9 gap 7), RV24 from the stream's own BTCUSDT Bybit 1h bars
(the card's venue); trailing-year terciles (>= 180 valid days).
mec  MEC-IVTS-TRGATE-L: states (oiexh.common.state_idx) of every stream trade at 4h closes t in [2027-01-04, 2027-07-01); R168 =
     common.r_h; D = mean R168(LOW) - mean R168(HIGH), t over 30-day state-time blocks from 2027-01-04 (oiexh.common.contrast_t);
     supports iff D > 0 and t > the premise's HO hi, contradicts iff D < 0 and t < its HO lo (premise_a.json null_mec.HO.design_t).
     Data-failed (inconclusive) with fewer than 120 days holding a point-in-time w1 in [2027-01-04, 2027-07-01), fewer than 300 LOW or
     HIGH states with a finite R168, or no BTCUSDT 1h bar opening on or after 2027-09-06.
ovl  OVL-IVTS-GATE-L: the 3-slot book on the same stream (sector labels and btc_beta exactly as edge20.later.read_cluscap builds them:
     clusx.later._raw_labels_at, edge20.later.lake_rows, edge20.book.Classes 'sector'), candidates entered in [2027-01-04, 2027-06-28)
     (the book starts flat at 2027-01-04), gated = candidates whose entry-time S class is HIGH refused; D = S_gated - S_ungated (net R per
     day of admitted closed trades), t over every 30-day block from 2027-01-04; supports iff D > 0 and t > the premise's HO hi, contradicts
     iff D < 0 and t < lo (premise_g.json null_ovl.HO.design_t). Data-failed with fewer than 120 w1 days as above, fewer than 40
     candidates or fewer than 4 origins with a 'lab' partition.
Refuses before 2027-09-14 and without the premise's all_pass.
"""

from __future__ import annotations

import sys
from datetime import UTC, date, datetime, timedelta

import numpy as np

from . import common as C

READ_ON = datetime(2027, 9, 14, tzinfo=UTC)
AS_OF = datetime(2027, 9, 7, tzinfo=UTC)
WIN_MEC = (C.ms(2027, 1, 4), C.ms(2027, 7, 1))
WIN_OVL = (C.ms(2027, 1, 4), C.ms(2027, 6, 28))
W1_FROM = date(2026, 1, 1)
W1_TO = date(2027, 6, 30)
MIN_W1_DAYS = 120
PINS = ("ai_trader.research.vrptr.common", "ai_trader.research.vrptr.later", "ai_trader.research.oiexh.common", "ai_trader.research.edge20.common",
        "ai_trader.research.edge20.book", "ai_trader.research.edge20.later", "ai_trader.research.edge19.later", "ai_trader.research.tstop.core",
        "ai_trader.agent.trend_sleeves", "ai_trader.research.o6fomc.build", "ai_trader.research.optw3.common")


def pins() -> dict:
    import importlib
    import inspect

    return {m: C.sha_file(inspect.getsourcefile(importlib.import_module(m))) for m in PINS}


def later_days() -> dict:
    """OPTREL's rows through its last day, then O6F's estimator in memory for the later days (no file written)."""
    from ai_trader.research.o6fomc import build as OB
    from ai_trader.research.optw3 import common as CM

    base = C.load_days()
    keep = base["dn"] >= C.dnum(W1_FROM)
    dn, w1, fk = list(base["dn"][keep]), list(base["w1"][keep]), list(base["fit_known"][keep])
    last = int(base["dn"].max())
    ctx = CM.Ctx3("BTC")
    OB.fix_ext(ctx)
    d = date(1970, 1, 1) + timedelta(days=last + 1)
    while d <= W1_TO:
        pr = OB.price_day(ctx, d)
        ok = pr is not None and bool(pr.get("ok")) and pr.get("w1") is not None and np.isfinite(pr["w1"]) and pr["w1"] > 0
        dn.append(C.dnum(d))
        w1.append(float(pr["w1"]) if ok else np.nan)
        fd, fh = (pr or {}).get("fit_day"), (pr or {}).get("fit_hh")
        fk.append(C.dnum(fd) * C.DAY + (int(fh) + 1) * C.H1 if (ok and fd is not None and fh is not None) else -1)
        d += timedelta(days=1)
    return {"dn": np.asarray(dn, np.int64), "w1": np.asarray(w1, float), "fit_known": np.asarray(fk, np.int64)}


def _setup():
    from ai_trader.research.edge20 import later as EL

    st, closed, opened = EL._stream_trades()
    S = C.build_states(st, days=later_days())
    dw = C.day_of_state(np.asarray([WIN_MEC[0], WIN_MEC[1] - 1]))
    m = (S["grid"] >= dw[0]) & (S["grid"] <= dw[1])
    n_w1 = int((np.isfinite(S["w1_pit"]) & m).sum())
    btc_ok = C.DRIVER in st["symbols"] and st["last_1h"].get(C.DRIVER, 0) >= C.ms(2027, 9, 6)
    return st, closed, opened, S, n_w1, btc_ok


def _verdict(cell: dict) -> str:
    return "supports" if cell.get("pass") else ("contradicts" if cell.get("contra") else "inconclusive")


def read_mec(now: datetime | None = None, record: bool = False) -> dict:
    hid = "MEC-IVTS-TRGATE-L"
    now = now or datetime.now(UTC)
    if now < READ_ON:
        raise SystemExit(f"{hid} reads on or after {READ_ON:%Y-%m-%d}")
    pr = C.gate()
    thr = C.load("premise_a.json")["null_mec"]["HO"]["design_t"]
    st, closed, opened, S, n_w1, btc_ok = _setup()
    cell: dict = {"pass": False, "contra": False, "w1_days": n_w1, "n_low": 0, "n_high": 0}
    ok = bool(btc_ok and n_w1 >= MIN_W1_DAYS)
    if ok:
        P = C.panel(st, closed + opened, end_ms=int(AS_OF.timestamp() * 1000), with_beta=False)
        m = (P["t"] >= WIN_MEC[0]) & (P["t"] < WIN_MEC[1])
        lab = C.labels_at(S["cls_S"], S["d0"], P["t"][m])
        y = P["R"][m]
        nL, nH = int(((lab == C.LOW) & np.isfinite(y)).sum()), int(((lab == C.HIGH) & np.isfinite(y)).sum())
        cell.update({"n_low": nL, "n_high": nH})
        ok = bool(min(nL, nH) >= 300)
        if ok:
            u, inv = np.unique(C.block_ids(P["t"][m], WIN_MEC[0]), return_inverse=True)
            D, t = C.contrast(inv, lab, y, len(u))
            cell = {**cell, "D": D, "t": t, "lo": thr["lo"], "hi": thr["hi"], "blocks": int(len(u)),
                    "pass": bool(D > 0 and t > thr["hi"]), "contra": bool(D < 0 and t < thr["lo"])}
    out = {"id": hid, "data_ok": ok, "cell": cell, "verdict": _verdict(cell) if ok else "inconclusive", "pins": pins(), "premise_all_pass": pr["all_pass"]}
    if record:
        C.record(hid, "clean_holdout", out["verdict"], {**cell, "data_ok": ok}, note="VRPTR later read (vrptr.later.read_mec)")
    return out


def read_ovl(now: datetime | None = None, record: bool = False) -> dict:
    from ai_trader.agent import trend_sleeves as TS
    from ai_trader.research.clusx.later import _raw_labels_at
    from ai_trader.research.edge20 import book as B
    from ai_trader.research.edge20 import later as EL
    from ai_trader.research.redata import common as RC

    hid = "OVL-IVTS-GATE-L"
    now = now or datetime.now(UTC)
    if now < READ_ON:
        raise SystemExit(f"{hid} reads on or after {READ_ON:%Y-%m-%d}")
    pr = C.gate()
    thr = C.load("premise_g.json")["null_ovl"]["HO"]["design_t"]
    st, closed, opened, S, n_w1, btc_ok = _setup()
    raw = _raw_labels_at()
    labels = {s: v for s, v in raw.items() if v and v not in RC.EXCLUDED_SECTORS and s not in RC.EXCLUDED_SYMBOLS and s != "BTCUSDT"}
    rows = EL.lake_rows(st["symbols"], labels)
    n_lab = sum(1 for r in rows if (r["parts"].get("lab") or {}).get("members"))
    K = B.Classes(st["symbols"], labels, rows=rows)
    cd = B.candidates(closed, opened, list(TS.UNIVERSE_L), start_ms=max(WIN_OVL[0], int(K.origin_ms[0])) if len(K.origin_ms) else WIN_OVL[0])
    ok = bool(n_w1 >= MIN_W1_DAYS and n_lab >= 4 and len(cd["sym"]) >= 40)
    cell: dict = {"pass": False, "contra": False, "w1_days": n_w1, "origins_with_lab": n_lab, "candidates": len(cd["sym"])}
    if ok:
        bk = {"cd": cd, "oidx": K.origin_index(cd["entry_ms"]), "table": K.table("sector")}
        lab = C.labels_at(S["cls_S"], S["d0"], cd["entry_ms"])
        a0 = C.run_gated(bk, np.zeros(len(cd["sym"]), bool))
        a1 = C.run_gated(bk, lab == C.HIGH)
        m = (cd["entry_ms"] >= WIN_OVL[0]) & (cd["entry_ms"] < WIN_OVL[1]) & np.isfinite(cd["R"])
        nb = int(np.ceil((WIN_OVL[1] - WIN_OVL[0]) / C.DAY / C.BLOCK_D))
        b = C.block_ids(cd["entry_ms"], WIN_OVL[0])
        d = np.zeros(nb)
        np.add.at(d, b[m & a1], cd["R"][m & a1])
        np.add.at(d, b[m & a0], -cd["R"][m & a0])
        w = np.full(nb, float(C.BLOCK_D))
        w[-1] = (WIN_OVL[1] - WIN_OVL[0]) / C.DAY - C.BLOCK_D * (nb - 1)
        D, t = C.t_stat(d, w)
        cell = {**cell, "D": float(D[0]), "t": float(t[0]), "hi": thr["hi"], "lo": thr["lo"], "n_ungated": int((m & a0).sum()), "n_gated": int((m & a1).sum()),
                "pass": bool(D[0] > 0 and t[0] > thr["hi"]), "contra": bool(D[0] < 0 and t[0] < thr["lo"])}
    out = {"id": hid, "data_ok": ok, "cell": cell, "verdict": _verdict(cell) if ok else "inconclusive", "pins": pins(), "premise_all_pass": pr["all_pass"]}
    if record:
        C.record(hid, "clean_holdout", out["verdict"], {**cell, "data_ok": ok}, note="VRPTR later read (vrptr.later.read_ovl)")
    return out


if __name__ == "__main__":
    for part in sys.argv[1:]:
        print({"mec": read_mec, "ovl": read_ovl}[part]())
