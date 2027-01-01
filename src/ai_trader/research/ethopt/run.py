"""ETHOPT run (block rules as registered; RB-1 gate on premise.json).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.ethopt.run
      -> data/research/ethopt/res.json

Primary rows: MEC-IEV-ETH-CPI, MEC-IEV-ETH-NFP, MEC-IEV-ETH-FOMC: stats.seg_rule per segment (IS, HO) and stats.verdict.
Arms (no verdict weight): the ETH / BTC comparison on the same days (BTC lev from OPTREL's rows with the same frozen
construction; difference and the ratio of mean bumps); strike-filtered fits (n_strikes >= 5, hour-07 D+1 trades >= 20, RMSE
<= the premise's IS q90); the D+2 expiry (w2 when the next expiry after D+1 is D+2); the strict matched rule; O6F's iev metric;
same-day hour-07 fits only; the realised companion (ln rv1(D) - mean ln rv1(matched)); CPI + NFP + FOMC pooled (own calibrated
thresholds, kind 'pool'); leave-one-out ranges; Holm over the three ids.
"""

from __future__ import annotations

from datetime import timedelta

import numpy as np

from ai_trader.research.fomcx import stats as FS
from ai_trader.research.optrel import common as OC

from . import common as C
from . import stats as ST

SEGS = ("IS", "HO")


def _min_ev(s: str) -> int:
    return C.MIN_EV_IS if s == "IS" else C.MIN_EV_HO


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


def eth_btc(ev: list[dict], kind: str, cal: dict, seed: int) -> dict:
    """BTC lev on the same event days (OPTREL's rows, the same frozen construction and calendar), paired with ETH's."""
    brows = OC.ok_rows(C.OPTREL_ROWS)
    bev = {x["event"]: x["lev"] for x in OC.events(kind, brows, cal)["events"]}
    out = {}
    for s in SEGS:
        pr = [(x["lev"], bev[x["event"]]) for x in ev if x["seg"] == s and x["event"] in bev]
        if len(pr) < 2:
            out[s] = {"n": len(pr)}
            continue
        e, b = np.array(pr).T
        d = FS.mean_rule(list(e - b), 2000, seed, companions=False)
        be, bb = float(np.exp(e.mean()) - 1), float(np.exp(b.mean()) - 1)
        out[s] = {"n": len(pr), "mean_lev_eth": float(e.mean()), "mean_lev_btc": float(b.mean()), "diff_mean": d["mean"],
                  "diff_lb95": d["lb95"], "diff_ub95": d["ub95"], "bump_eth": be, "bump_btc": bb,
                  "bump_ratio": be / bb if bb != 0 else None, "corr": float(np.corrcoef(e, b)[0, 1]) if len(pr) > 2 else None}
    return out


def main() -> dict:
    pr = C.gate()
    thr_p = C.load("premise_c.json")["thr"]
    sf = C.load("premise_a.json")["strike_filter"]
    rows = C.ok_rows(C.ROWS)
    cal = C.calendar()
    res: dict = {"premise_all_pass": pr["all_pass"], "strike_filter": sf}
    for hid, kind in C.KINDS.items():
        ev = C.events(kind, rows, cal)["events"]
        R = primary(ev, kind)
        for s in SEGS:
            t = R[s].get("thr")
            tp = thr_p.get(f"{kind}_{s}")
            R[s]["thr_equals_premise"] = bool(t and tp and abs(t["pass_q95"] - tp["pass_q95"]) < 1e-12 and abs(t["fail_q05"] - tp["fail_q05"]) < 1e-12)
            R[s]["loo"] = loo(list(R[s]["events"].values()))
        V = ST.verdict(R)
        k0 = C.SEED + 300 + 10 * ST.KIND_IX[kind]
        arms: dict = {}
        arms["eth_btc_same_days"] = eth_btc(ev, kind, cal, k0 + 1)
        filt = {d: r for d, r in rows.items() if (r.get("n_strikes") or 0) >= sf["n_strikes_min"]
                and (r.get("n_trades_e1") or 0) >= sf["n_trades_e1_min"] and C.finite(r.get("rmse")) and r["rmse"] <= sf["rmse_max"]}
        arms["strike_filtered"] = band(C.events(kind, filt, cal)["events"], "lev", k0 + 2)
        rows2 = {d: r for d, r in rows.items() if r.get("e2") == d + timedelta(days=2) and C.finite(r.get("w2")) and r["w2"] > 0}
        arms["d2_expiry"] = band(C.events(kind, rows2, cal, metric_key="w2")["events"], "lev", k0 + 3)
        arms["strict_matched"] = band(C.events(kind, rows, cal, strict=True)["events"], "lev", k0 + 4)
        arms["iev_O6F_metric"] = band(ev, "iev", k0 + 5)
        same = {d: r for d, r in rows.items() if r.get("fit_day") == d and r.get("fit_hh") == 7}
        arms["same_day_fit_only"] = band(C.events(kind, same, cal)["events"], "lev", k0 + 6)
        rvr = {d: r | {"w1": r["rv1"]} for d, r in rows.items() if C.finite(r.get("rv1")) and r["rv1"] > 0}
        arms["realised_rv1"] = band(C.events(kind, rvr, cal)["events"], "lev", k0 + 7)
        res[hid] = {"kind": kind, "primary": R, "verdict": V, "arms": arms,
                    "per_event": [{"event": str(x["event"]), "seg": x["seg"], "lev": x["lev"], "iev": x["iev"], "n_matched": len(x["wm"]),
                                   "src": rows[x["event"]].get("src"), "rmse": rows[x["event"]].get("rmse"),
                                   "n_strikes": rows[x["event"]].get("n_strikes"), "n_trades_e1": rows[x["event"]].get("n_trades_e1")}
                                  for x in ev]}
        C.log(hid, V, {s: (R[s]["n"], R[s]["mean"]) for s in SEGS})
    evp = [x for k in ("cpi", "nfp", "fomc") for x in C.events(k, rows, cal)["events"]]
    res["pooled_all"] = {s: {k: v for k, v in ST.seg_rule([x for x in evp if x["seg"] == s], "pool", s, _min_ev(s)).items() if k != "events"}
                         for s in SEGS}
    res["holm_IS"] = C.holm({h: res[h]["verdict"]["decisive_p_IS"] for h in C.KINDS})
    res["thr_equals_premise_all"] = all(res[h]["primary"][s]["thr_equals_premise"] for h in C.KINDS for s in SEGS)
    C.save("res.json", res)
    return res


if __name__ == "__main__":
    main()
