"""OPTREL run (block rules as registered; RB-1 gate on premise.json).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.optrel.run
      -> data/research/optrel/res.json

Primary rows: MEC-IEV-NFP (NFP days) and MEC-IEV-CPI-ALL (every CPI day), stats.seg_rule per segment and stats.verdict.
Arms (no verdict weight): the strict matched rule (no calendar event within 3 days); O6F's iev metric; the D+2 expiry (w2 when
the next expiry after D+1 is D+2); CPI and NFP pooled; CPI without REP-IEV-CPI's 24 days; same-day hour-07 fits only; the
realised companion (ln rv1(D) - mean ln rv1(matched), perp 08:00 -> 08:00); leave-one-out ranges; Holm over the two ids.
"""

from __future__ import annotations

from datetime import timedelta

import numpy as np

from ai_trader.research.fomcx import stats as FS

from . import common as C
from . import stats as ST

ROWS = C.OUT / f"days_{C.COIN}.parquet"
SEGS = ("E1", "E2", "E3", "HO", "A2020")


def _min_ev(s: str) -> int:
    return C.MIN_EV_ERA if s in C.IS_ERAS else (C.MIN_EV_HO if s == "HO" else 2)


def primary(ev: list[dict], kind: str) -> dict:
    return {s: ST.seg_rule([x for x in ev if x["seg"] == s], kind, s, _min_ev(s)) for s in SEGS}


def loo(vals: list[float]) -> list[float] | None:
    v = np.asarray(vals, float)
    if len(v) < 3:
        return None
    m = [(v.sum() - x) / (len(v) - 1) for x in v]
    return [float(min(m)), float(max(m))]


def band(ev: list[dict], key: str, seed: int, nb: int = 2000) -> dict:
    out = {}
    for s in SEGS:
        q = [x[key] for x in ev if x["seg"] == s and x.get(key) is not None and np.isfinite(x[key])]
        r = FS.mean_rule(q, nb, seed, companions=False)
        out[s] = {k: r.get(k) for k in ("n", "mean", "lb95", "ub95", "share_pos")}
    return out


def main() -> dict:
    pr = C.gate()
    thr_p = C.load("premise_c.json")["thr"]
    rows = C.ok_rows(ROWS)
    cal = C.calendar()
    res: dict = {"premise_all_pass": pr["all_pass"]}
    rep24 = set(C.load("premise_b.json")["rep24_matched_counts"])
    for hid, kind in C.KINDS.items():
        ev = C.events(kind, rows, cal)["events"]
        R = primary(ev, kind)
        for s in SEGS:
            t = R[s].get("thr")
            tp = thr_p.get(f"{kind}_{s}")
            R[s]["thr_equals_premise"] = bool(t and tp and abs(t["pass_q95"] - tp["pass_q95"]) < 1e-12 and abs(t["fail_q05"] - tp["fail_q05"]) < 1e-12)
            R[s]["loo"] = loo(list(R[s]["events"].values()))
        V = ST.verdict(R)
        arms: dict = {}
        ev_s = C.events(kind, rows, cal, strict=True)["events"]
        arms["strict_matched"] = band(ev_s, "lev", C.SEED + 301)
        arms["iev_O6F_metric"] = band(ev, "iev", C.SEED + 302)
        rows2 = {d: r for d, r in rows.items() if r.get("e2") == d + timedelta(days=2) and r.get("w2") is not None and np.isfinite(r["w2"]) and r["w2"] > 0}
        arms["d2_expiry"] = band(C.events(kind, rows2, cal, metric_key="w2")["events"], "lev", C.SEED + 303)
        same = {d: r for d, r in rows.items() if r.get("fit_day") == d and r.get("fit_hh") == 7}
        arms["same_day_fit_only"] = band(C.events(kind, same, cal)["events"], "lev", C.SEED + 304)
        rvr = {d: r | {"w1": r["rv1"]} for d, r in rows.items() if r.get("rv1") is not None and np.isfinite(r["rv1"]) and r["rv1"] > 0}
        arms["realised_rv1"] = band(C.events(kind, rvr, cal)["events"], "lev", C.SEED + 305)
        if kind == "cpi":
            arms["cpi_without_rep24"] = band([x for x in ev if str(x["event"]) not in rep24], "lev", C.SEED + 306)
        arms["event_fit_same_day_share"] = float(np.mean([rows[x["event"]].get("fit_day") == x["event"] and rows[x["event"]].get("fit_hh") == 7 for x in ev]))
        res[hid] = {"kind": kind, "primary": R, "verdict": V, "arms": arms,
                    "per_event": [{"event": str(x["event"]), "seg": x["seg"], "lev": x["lev"], "iev": x["iev"], "n_matched": len(x["wm"])} for x in ev]}
        C.log(hid, V, {s: (R[s]["n"], R[s]["mean"]) for s in SEGS})
    # pooled CPI + NFP (arm): its own calibrated thresholds (kind 'pool')
    evp = C.events("nfp", rows, cal)["events"] + C.events("cpi", rows, cal)["events"]
    res["pooled_cpi_nfp"] = {s: {k: v for k, v in ST.seg_rule([x for x in evp if x["seg"] == s], "pool", s, _min_ev(s)).items() if k != "events"}
                             for s in SEGS}
    res["holm_IS"] = C.holm({h: res[h]["verdict"]["decisive_p_IS"] for h in C.KINDS})
    res["thr_equals_premise_all"] = all(res[h]["primary"][s]["thr_equals_premise"] for h in C.KINDS for s in SEGS)
    C.save("res.json", res)
    return res


if __name__ == "__main__":
    main()
