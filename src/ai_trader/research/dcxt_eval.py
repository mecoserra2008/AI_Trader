"""DCXT evaluation: the DCX validation battery (dcx_eval) on the DCXT runs, with the registered DCXT deviations.

    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.dcxt_eval perps        -> data/research/dcxt/eval/A_<var>_<tf>.json
    ... perp1 --sym QQQUSDT                                                            -> eval/P_<SYM>_<tf>.json
    ... cfd --sym NAS100                                                               -> eval/B_<SYM>_<comm>_<tf>.json

Reuses dcx_eval (metrics, family_cv with in-fold selection, CPCV / PBO, fixed books, overshoot law, detection lags, trade
decomposition). Deviations (registered): walk-forward windows 60/20 and 90/30 days (the in-sample is <= 113 days), cells need
>= 30 in-sample days with a tier member ("holdout-only" otherwise), and a secondary late25 split of the whole sample.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
from pathlib import Path

import numpy as np

from ai_trader.research import dcx_eval as E
from ai_trader.research import dcx_study as S
from ai_trader.research import dcxt_data as D

RUNS = D.OUT / "runs"
EVAL = D.OUT / "eval"
NS = E.NS
COL = E.COL
FAMILIES = ("II", "I", "GPS")
A_CELLS = {"TT1": [0], "TT2": [1], "TT3": [2], "TT4": [3]}
MIN_IS_DAYS = 30
for _k, _v in {**A_CELLS, "SYM": [0]}.items():          # dcx_eval's overshoot / detection / decomposition look cells up here
    E.CELLS.setdefault(_k, _v)


def schemes_short(T: int, e: int) -> dict[str, list[tuple[np.ndarray, np.ndarray]]]:
    out = {}
    for k in (5, 10):
        out[f"K{k}"] = [(E._purge(te, T, e), te) for te in np.array_split(np.arange(T), k)]
    for tr_, te_ in ((60, 20), (90, 30)):
        for anch in (True, False):
            sp, t = [], tr_
            while t < T:
                te = np.arange(t, min(t + te_, T))
                tr = np.arange(0, max(t - e, 1)) if anch else np.arange(max(t - tr_, 0), max(t - e, 1))
                sp.append((tr, te))
                t += te_
            if sp:
                out[f"WF-{'A' if anch else 'R'}{tr_}/{te_}"] = sp
    return out


@contextlib.contextmanager
def patched(cutoff_ms: int):
    old = (E.schemes, S.CUTOFF_MS)
    E.schemes, S.CUTOFF_MS = schemes_short, cutoff_ms
    try:
        yield
    finally:
        E.schemes, S.CUTOFF_MS = old


def load(stem: Path) -> dict:
    h = json.loads(Path(f"{stem}.json").read_text(encoding="utf-8"))
    man = json.loads(Path(f"{stem}.manifest.json").read_text(encoding="utf-8"))
    nb, nd = h["n_books"], h["n_days"]
    daily = np.fromfile(f"{stem}.daily.bin", dtype="<f8").reshape(nb, 6, 2, nd, NS)
    nle, nw = h["n_leg_engines"], h["n_weeks"]
    legs = np.fromfile(f"{stem}.legs.bin", dtype="<f8").reshape(nle, 6, 3, 2, nw, E.NL)
    hist = np.fromfile(f"{stem}.hist.bin", dtype="<f8").reshape(nle, 6, 3, 2, h["hist_bins"])
    tr = np.fromfile(f"{stem}.trades.bin", dtype="<f8").reshape(-1, len(h["trade_cols"]))
    hl = np.fromfile(f"{stem}.hlegs.bin", dtype="<i8").reshape(-1, len(h["hleg_cols"]))
    books = json.loads((RUNS / "books.json").read_text(encoding="utf-8"))
    tiers = np.fromfile(man["tiers"], dtype=np.uint8).reshape(len(man["symbols"]), man["n_days"])
    return {"h": h, "man": man, "daily": daily, "legs": legs, "hist": hist, "trades": tr, "tcol": {c: i for i, c in enumerate(h["trade_cols"])},
            "hlegs": hl, "hcol": {c: i for i, c in enumerate(h["hleg_cols"])}, "books": books["books"], "leg_engines": books["leg_engines"],
            "tf": man["tf"], "tiers": tiers}


def day_index(man: dict, end_ms: int | None = None) -> tuple[int, int, int]:
    d0 = man["day0_ms"]
    sd = (man["start_ms"] - d0) // D.DAY
    cd = (man["cutoff_ms"] - d0) // D.DAY
    ed = ((end_ms or man.get("split", {}).get("end_ms") or D.HI_MS) - d0) // D.DAY
    return int(sd), int(cd), int(min(ed, man["n_days"] - 1))


def active_days(man: dict) -> np.ndarray | None:
    """CFD runs with export holes: only the calendar days inside a data segment count (None = every day counts)."""
    segs = man.get("split", {}).get("segments")
    if not segs:
        return None
    a = np.zeros(man["n_days"], bool)
    for lo, hi in segs:
        a[max((lo - man["day0_ms"]) // D.DAY, 0):(hi - man["day0_ms"]) // D.DAY + 1] = True
    return a


def _days(lo: int, hi: int, active: np.ndarray | None) -> np.ndarray:
    d = np.arange(lo, hi)
    return d if active is None else d[active[lo:hi]]


def split_x(x: np.ndarray, sd: int, cd: int, ed: int, active: np.ndarray | None) -> tuple[np.ndarray, np.ndarray]:
    """x [book, 2 seg, day, NS] -> (in-sample days, holdout days); in-sample trades exiting after the cutoff go on the last IS day."""
    di, dh = _days(sd, cd, active), _days(cd, ed + 1, active)
    ins = x[:, 0, di].copy()
    if ins.shape[1]:
        ins[:, -1] += x[:, 0, cd:].sum(1)
    return ins, x[:, 1, dh]


def late_x(xx: np.ndarray, sd: int, ed: int, active: np.ndarray | None) -> tuple[np.ndarray, np.ndarray, int]:
    """xx [book, day, NS] (both entry segments) -> the first 75 % / latest 25 % of the (active) days."""
    d = _days(sd, ed + 1, active)
    k = int(0.75 * len(d))
    return xx[:, d[:k]], xx[:, d[k:]], int(d[k]) if k < len(d) else ed


def cell_stats(Dd: dict, ti: list[int], sd: int, cd: int, ed: int) -> tuple[np.ndarray, np.ndarray]:
    return split_x(Dd["daily"][:, ti].sum(1), sd, cd, ed, active_days(Dd["man"]))


def late25_stats(Dd: dict, ti: list[int], sd: int, ed: int) -> tuple[np.ndarray, np.ndarray, int]:
    return late_x(Dd["daily"][:, ti].sum(1).sum(1), sd, ed, active_days(Dd["man"]))


def fixed_books(books: list[dict]) -> dict:
    return {b["kind"] + ("_agree" if b.get("agree") else "") + ("_tp" if b.get("tp_q") else ""): b["id"] for b in books
            if (b["kl"], b["hmult"], b["cusum_h"]) == S.E0 and not b.get("half") and (b["kind"] != "I" or b.get("lim_q") == 0.5)}


def evaluate_cell(Dd: dict, cell: str, ti: list[int], slots: float, with_is: bool) -> dict:
    man, tf = Dd["man"], Dd["tf"]
    sd, cd, ed = day_index(man)
    books = Dd["books"]
    fam = {f: [b["id"] for b in books if S.family(b) == f] for f in FAMILIES}
    e0 = fixed_books(books)
    e = E.embargo_days(Dd)
    r0 = E.RISK / slots
    out = {"cell": cell, "slots": slots, "embargo_days": e, "e0_books": e0, "with_is": with_is,
           "days": {"start": sd, "cutoff": cd, "end": ed}}
    with patched(man["cutoff_ms"]):
        if with_is:
            ins, ho = cell_stats(Dd, ti, sd, cd, ed)
            out["families"] = {f: E.family_cv(ins, ho, ids, r0, tf, e) for f, ids in fam.items()}
            out["fixed"] = {k: E.fixed_book(ins, ho, b, r0, tf) for k, b in e0.items()}
        a, b, split = late25_stats(Dd, ti, sd, ed)
        out["late25"] = {"split_day": split, "families": {f: E.family_cv(a, b, ids, r0, tf, e) for f, ids in fam.items()},
                         "fixed": {k: E.fixed_book(a, b, bb, r0, tf) for k, bb in e0.items()}}
        out["overshoot"] = E.overshoot(Dd, cell)
        out["detection"] = E.detection(Dd, cell)
        out["decomp"] = E.decomposition(Dd, cell)
    return out


def is_days_with_member(Dd: dict, code: int) -> int:
    sd, cd, _ = day_index(Dd["man"])
    t = Dd["tiers"][:, sd:cd]
    return int(np.sum((t == code).any(0)))


def slim(res: dict) -> dict:
    """Drop the per-day series of late25 (kept for primary families: the meta-books need them)."""
    return res


def eval_perps(var: str, tf: str) -> dict | None:
    stem = RUNS / f"A_{var}_{tf}"
    if not Path(f"{stem}.json").exists():
        return None
    Dd = load(stem)
    summ = json.loads((D.OUT / "tiers_summary.json").read_text(encoding="utf-8"))
    slots = {"TT1": 5, "TT2": 10, "TT3": 25, "TT4": max(summ["median_count"]["TT4"], 1.0)}
    cells = ["TT1"] if tf == "1m" else list(A_CELLS)
    out = {"set": f"A_{var}", "tf": tf, "cells": {}, "n_symbols": len(Dd["man"]["symbols"]), "errors": Dd["h"]["errors"]}
    for c in cells:
        n_is = is_days_with_member(Dd, A_CELLS[c][0] + 1)
        r = evaluate_cell(Dd, c, A_CELLS[c], slots[c], n_is >= MIN_IS_DAYS)
        r["is_days_with_member"] = n_is
        out["cells"][c] = r
    EVAL.mkdir(parents=True, exist_ok=True)
    (EVAL / f"A_{var}_{tf}.json").write_text(json.dumps(out, default=float), encoding="utf-8")
    for c, r in out["cells"].items():
        f = r.get("families", {}).get("II")
        l2 = r["late25"]["families"]["II"]
        p = (f"II K5 {f['schemes']['K5']['sharpe']:+.2f} CPCV {f['schemes']['CPCV']['median']:+.2f} HO {f['final_ho']['sharpe']:+.2f} "
             f"(n {f['final_ho']['trades']})") if f else "holdout-only"
        print(f"A {var} {tf} {c}: {p} | late25 HO {l2['final_ho']['sharpe']:+.2f} (n {l2['final_ho']['trades']}) is_days {r['is_days_with_member']}",
              flush=True)
    return out


def eval_single(prefix: str, tf: str) -> dict | None:
    stem = RUNS / f"{prefix}_{tf}"
    if not Path(f"{stem}.json").exists():
        return None
    Dd = load(stem)
    sp = Dd["man"].get("split", {})
    sd, cd, ed = day_index(Dd["man"])
    n_is = int(np.sum((Dd["tiers"][:, sd:cd] > 0).any(0)))
    r = evaluate_cell(Dd, "SYM", [0], 1.0, n_is >= MIN_IS_DAYS)
    r["split"] = sp
    r["day0_ms"] = Dd["man"]["day0_ms"]
    out = {"set": prefix, "tf": tf, "cells": {"SYM": r}, "errors": Dd["h"]["errors"], "bars": Dd["h"]["bars"]}
    EVAL.mkdir(parents=True, exist_ok=True)
    (EVAL / f"{prefix}_{tf}.json").write_text(json.dumps(out, default=float), encoding="utf-8")
    f = r.get("families", {}).get("II")
    if f:
        print(f"{prefix} {tf}: II K5 {f['schemes']['K5']['sharpe']:+.2f} CPCV {f['schemes']['CPCV']['median']:+.2f} HO {f['final_ho']['sharpe']:+.2f} "
              f"(n {f['final_ho']['trades']}); E0 IS {r['fixed']['II']['is']['sharpe']:+.2f} HO {r['fixed']['II']['ho']['sharpe']:+.2f}", flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["perps", "perp1", "cfd"])
    ap.add_argument("--var", nargs="+", default=["S24", "SESS"])
    ap.add_argument("--sym", nargs="+", default=[])
    ap.add_argument("--comm", nargs="+", default=["C6", "C0"])
    ap.add_argument("--tf", nargs="+", default=["1m", "5m", "15m", "1h", "4h"])
    a = ap.parse_args()
    if a.cmd == "perps":
        for v in a.var:
            for tf in a.tf:
                eval_perps(v, tf)
    elif a.cmd == "perp1":
        for s in a.sym:
            for tf in a.tf:
                eval_single(f"P_{s}", tf)
    else:
        for s in a.sym:
            for c in a.comm:
                for tf in a.tf:
                    eval_single(f"B_{s}_{c}", tf)


if __name__ == "__main__":
    main()
