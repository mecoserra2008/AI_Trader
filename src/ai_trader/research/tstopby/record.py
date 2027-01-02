"""TSTOPBY bookkeeping (added after the run; not frozen): labelled post hoc diagnostics (no verdict weight), the result rows via
hypotheses.record and the diary entries (captured for the commit on origin's blobs).

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.tstopby.record posthoc | record
"""

from __future__ import annotations

import sys

import numpy as np

from ai_trader.research.bystream import common as BS

from . import common as C

HALVES = ((C.ms(2025, 1, 1), C.ms(2025, 7, 1), "2025H1"), (C.ms(2025, 7, 1), C.ms(2026, 1, 1), "2025H2"), (C.ms(2026, 1, 1), C.ms(2026, 7, 1), "2026H1"))


def posthoc() -> dict:
    """LABELLED POST HOC (chosen after the run; no verdict weight): (1) l - w per calendar half-year of IS and with the 20 coins
    with most trades open at 72 h removed; (2) each overlay's D per half-year, without its 5 largest |d| trades, and the share of
    touched trades with d > 0; (3) the backstop's D on the trades it touches by the sign of the signal R."""
    S = BS.read_stream()
    F = C.frame(S)
    res = {}
    for seg in C.SEG_LIST:
        out = {}
        ms_ = C.mec_sample(F, seg)
        u, win = ms_["r72"] < 0, ms_["win"]
        sym = S["symbol"][ms_["ix"]]
        su, cnt = np.unique(sym, return_counts=True)
        top = set(su[np.argsort(-cnt)[:20]].tolist())
        k = ~np.isin(sym, list(top))
        out["mec_without_top20_coins"] = {"lw": C.lw(u[k], win[k]), "n": int(k.sum())}
        if seg == "IS":
            for lo, hi, name in HALVES:
                m = (ms_["entry"] >= lo) & (ms_["entry"] < hi)
                out[f"mec_{name}"] = {"lw": C.lw(u[m], win[m]), "n": int(m.sum())}
        me = C.seg_mask(F, seg)
        for ov, d in (("deep", C.deep_r(F) - F["R_sig"]), ("backstop", C.backstop_r(F) - F["R_sig"])):
            touched = me & (d != 0)
            o = {"touched": int(touched.sum()), "share_d_pos": float((d[touched] > 0).mean()) if touched.any() else None}
            big = np.argsort(-np.abs(np.where(me, d, 0)))[:5]
            keep = me.copy()
            keep[big] = False
            st = C.t_se(*C.blk_sums(d[keep], F["entry"][keep], seg))
            o["without_top5_abs_d"] = {"D": st["D"], "t": st["t"], "removed_d": [float(x) for x in d[big]]}
            if seg == "IS":
                for lo, hi, name in HALVES:
                    m = me & (F["entry"] >= lo) & (F["entry"] < hi)
                    o[name] = {"D": float(d[m].mean()), "n": int(m.sum()), "sum_d": float(d[m].sum())}
            if ov == "backstop":
                pos = touched & (F["R_sig"] > 0)
                o["touched_winners"] = int(pos.sum())
                o["mean_d_touched_by_sign"] = {"R_sig>0": float(d[pos].mean()) if pos.any() else None,
                                               "R_sig<=0": float(d[touched & ~pos].mean()) if (touched & ~pos).any() else None}
            out[ov] = o
        res[seg] = out
        C.log(f"[posthoc] {seg}: {out}")
    C.save("posthoc.json", res)
    return res


def record() -> list[dict]:
    r = C.load("res.json")
    pr = C.load("premise.json")
    ph = C.load("posthoc.json")
    mu = r["multiplicity"]
    rows = [C.record("D-TSTOPBY-P", "pooled", "inconclusive",
                     {"result": "descriptive", "descriptive": True, "checks": pr["checks"], "all_pass": pr["all_pass"], "registered_lines": pr["registered"],
                      "power": pr["power"], "ip1": pr["ip1"], "premise_commit": "c49b06f"},
                     note="D-TSTOPBY-P 11 / 11 checks; RB-1 exact (D-BYSTREAM-P counts, TSTOP by cells, stream time-stop columns, TSTOPX universe-L cells); "
                          "overlay lines widest over sparse real-noise proxies (EDGE20's single proxy up to 10 % false) fixed before registration (f066114).",
                     data="data/research/tstopby/premise.json")]
    hid = {"mec": "MEC-TSTOP-R72SIGN-BY", "deep": "OVL-TSTOPDEEP-BY", "backstop": "OVL-BACKSTOP50-BY"}
    for key, h in hid.items():
        for seg in C.SEG_LIST:
            c = r[key]["cells"][seg]
            m = {**c, "arms": r[key]["arms"][seg], "extra": r[key]["extra"][seg], "posthoc_labelled": {k: v for k, v in ph[seg].items() if k.startswith(key[:3]) or k == key},
                 "decisive_p": mu["p_decisive_hi"][h], "holm": mu["holm_hi"][h], "sidak": mu["sidak_hi"][h], "ledger_family": mu["ledger_family"][h],
                 "n_trials": mu["n_trials"], "prior": C.PRIOR[h], "family": C.FAMILY[h], "kind": C.KIND[h], "tier3a": bool(r["tier3a"][h]),
                 "monte_carlo_floor": 1 / 1001, "one_regime": True}
            if key == "mec":
                note = (f"{seg}: l - w = {c['l']:.3f} - {c['w']:.3f} = {c['lw']:.3f} on {c['n']} closed trades open at 72 h ({c['winners']} winners); "
                        f"pass needs > max(0.20, {c['hi']:.4f}); lo {c['lo']:.4f}; p_hi {c['p_hi']:.4f}")
            elif key == "deep":
                note = (f"{seg}: D = mean R(deep, exit at 72 h if R < -0.5) - mean R(signal) = {c['D']:+.4f} R per trade on {c['n']} trades ({c['cut']} cut), "
                        f"se {c['se']:.4f}, t {c['t']:+.2f} vs lines {c['hi']:.3f} / {c['lo']:.3f}")
            else:
                note = (f"{seg}: D = mean R(signal + 1,200 h backstop) - mean R(signal) = {c['D']:+.4f} R per trade on {c['n']} trades ({c['fired']} backstopped), "
                        f"se {c['se']:.4f}, t_NI {c['t_ni']:+.2f} vs hi {c['hi']:.3f}; t0 {c['t0']:+.2f} vs lo {c['lo']:.3f}")
            rows.append(C.record(h, C.SEG_NAME[seg], r[key]["verdict"][C.SEG_NAME[seg]], m, note=note, data="data/research/tstopby/res.json"))
    C.log("[record]", [(x["id"] if "id" in x else x.get("hypothesis"), x.get("segment"), x.get("verdict")) for x in rows])
    return rows


if __name__ == "__main__":
    for part in sys.argv[1:] or ["posthoc", "record"]:
        {"posthoc": posthoc, "record": record}[part]()
