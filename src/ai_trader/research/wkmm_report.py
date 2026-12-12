"""WKMM: phase-B evaluation, Holm over the family, result recording, forward book check.

    uv run python -m ai_trader.research.wkmm_report eval      -> data/research/wkmm/phaseB.json (no recording)
    uv run python -m ai_trader.research.wkmm_report record    -> appends every H-WKMM row to research/hypotheses_results.jsonl
    uv run python -m ai_trader.research.wkmm_report books     -> weekend book / mid-VR check from the 1 s recorder
"""

from __future__ import annotations

import argparse
import glob
import json

import numpy as np
import pandas as pd

from ai_trader.research import wkmm_study as ws

OUT = ws.OUT
SEGS = ("llm_in_sample", "clean_holdout")
FAMILY = [f"H-WKMM-{i}" for i in range(1, 13)] + ["H-WKMM-1b", "H-WKMM-3b", "H-WKMM-5b", "H-WKMM-6b"]


def weekly(rep: pd.DataFrame, strat: str, col: str = "net", syms: set | None = None) -> pd.Series:
    r = rep[rep.strat == strat]
    if syms is not None:
        r = r[r.symbol.isin(syms)]
    return r.groupby("fri")[col].mean().sort_index()


def paired(rep: pd.DataFrame, a: str, b: str, syms: set | None = None, frs=None) -> dict:
    wa, wb = weekly(rep, a, syms=syms), weekly(rep, b, syms=syms)
    d = (wa - wb).dropna()
    if frs is not None:
        d = d[d.index.isin(frs)]
    m = ws.nw_mean(d.values)
    return {**m, "p_one": ws.p_upper(m["t"], m["n"])}


def summarize(rep: pd.DataFrame, strat: str) -> dict:
    r = rep[rep.strat == strat]
    w = r.groupby("fri").agg(net=("net", "sum"), dd=("w_dd", "first"))
    fills = r.fills.sum()
    out = {"net_per_symwk": float(r.net.mean()), "net_per_weekend_book": float(w.net.mean()),
           "worst_weekend_book": float(w.net.min()), "best_weekend_book": float(w.net.max()),
           "mean_intraweekend_dd": float(w.dd.mean()), "worst_dd": float(w.dd.min()),
           "hit_rate_symwk": float((r[r.fills > 0].net > 0).mean()) if (r.fills > 0).any() else np.nan,
           "hit_rate_weekend": float((w.net > 0).mean()), "fills_per_symwk": float(r.fills.mean()),
           "fees": float(r.fees.sum()), "exit_cost_per_symwk": float(r.exit_cost.mean()), "n_symwk": int(len(r)),
           "n_weekends": int(r.fri.nunique())}
    for h in (1, 5, 15, 60):
        out[f"markout{h}_bp_per_fill"] = float(r[f"mk{h}"].sum() / fills) if fills else np.nan
    out["net_bp_per_fill"] = float((r.net / r.lot_usd).sum() * 1e4 / fills) if fills else np.nan
    return out


def eval_replay() -> dict:
    rep = pd.read_parquet(OUT / "replay.parquet")
    rep["fri"] = pd.to_datetime(rep.fri).dt.date
    sel = json.loads((OUT / "selection.json").read_text(encoding="utf-8"))
    res: dict = {"selection": sel, "seg": {}}
    for seg in (*SEGS, "pooled"):
        q = rep if seg == "pooled" else rep[rep.segment == seg]
        hs: dict = {"summary": {s: summarize(q, s) for s in sorted(q.strat.unique())}}
        # H8: B1 > 0
        m = ws.nw_mean(weekly(q, "B1").values)
        p = ws.p_upper(m["t"], m["n"])
        hs["H-WKMM-8"] = {**m, "p_one": p, "verdict": _v(m["mean"] > 0, p, m["n"])}
        # H9: B2 - B1
        d = paired(q, "B2", "B1")
        hs["H-WKMM-9"] = {**d, "verdict": _v(d["mean"] > 0, d["p_one"], d["n"])}
        # H10: D > 0 and D - B1 > 0
        mD = ws.nw_mean(weekly(q, "D").values)
        pD = ws.p_upper(mD["t"], mD["n"])
        dD = paired(q, "D", "B1")
        p10 = max(pD, dD["p_one"])
        v = "inconclusive" if mD["n"] < 8 else ("contradicts" if mD["mean"] < 0 else ("supports" if p10 < 0.05 and dD["mean"] > 0 else "inconclusive"))
        hs["H-WKMM-10"] = {"D": {**mD, "p_one": pD}, "D_minus_B1": dD, "p_one": p10, "verdict": v}
        # H11: utility P vs D
        def util(s):
            r = q[q.strat == s]
            w = r.groupby("fri").agg(net=("net", "sum"), pv=("w_path_var", "first"))
            return w.net - 0.5 * w.pv
        du = (util("P") - util("D")).dropna()
        m = ws.nw_mean(du.values)
        p = ws.p_upper(m["t"], m["n"])
        hs["H-WKMM-11"] = {**m, "p_one": p, "verdict": _v(m["mean"] > 0, p, m["n"]),
                           "pathvar_P": float(q[q.strat == "P"].groupby("fri").w_path_var.first().mean()),
                           "pathvar_D": float(q[q.strat == "D"].groupby("fri").w_path_var.first().mean())}
        # H12: G - D on event weekends, S symbols
        evf = sorted(q[q.event].fri.unique())
        d = paired(q, "G", "D", syms=ws.SENSITIVE, frs=evf)
        mu = sel.get("mu_per_min", 0.0)
        v = "inconclusive" if mu <= 0 or d["n"] < 3 else _v(d["mean"] > 0, d["p_one"], d["n"], min_w=3)
        hs["H-WKMM-12"] = {**d, "verdict": v, "mu_per_min": mu, "n_event_weekends": len(evf)}
        # by class (D and B1)
        hs["by_class"] = {s: q[q.strat == s].groupby("aclass").net.mean().to_dict() for s in ("B1", "B2", "D", "P")}
        hs["top_symbols_D"] = q[q.strat == "D"].groupby("symbol").net.sum().sort_values().to_dict()
        res["seg"][seg] = hs
    return res


def _v(sign_ok: bool, p: float, n: int, min_w: int = 8) -> str:
    if n < min_w:
        return "inconclusive"
    if not sign_ok:
        return "contradicts"
    return "supports" if p < 0.05 else "inconclusive"


def collect() -> dict[str, dict[str, dict]]:
    """Per segment: {hid: {verdict, p_one, metrics}} from phaseA.json (+ factor) and phaseB.json."""
    a = json.loads((OUT / "phaseA.json").read_text(encoding="utf-8"))
    f = json.loads((OUT / "phaseA_factor.json").read_text(encoding="utf-8"))
    b = json.loads((OUT / "phaseB.json").read_text(encoding="utf-8"))
    out: dict = {}
    for seg in (*SEGS, "pooled"):
        d: dict = {}
        for h in ("H-WKMM-1", "H-WKMM-2", "H-WKMM-3", "H-WKMM-4", "H-WKMM-5", "H-WKMM-6"):
            d[h] = a["hyp"][seg][h]
        for h in ("H-WKMM-1", "H-WKMM-3", "H-WKMM-5", "H-WKMM-6"):
            d[h + "b"] = a["hyp_b"][seg][h]
        if seg in f["factor"]:
            fs = f["factor"][seg]
            d["H-WKMM-7"] = {**fs, "p_one": None}
        for h in ("H-WKMM-8", "H-WKMM-9", "H-WKMM-10", "H-WKMM-11", "H-WKMM-12"):
            d[h] = b["seg"][seg][h]
        out[seg] = d
    return out


def finalize(c: dict) -> dict:
    """Holm over the family within each segment; holdout 'supports' needs Holm p < 0.05; pooled per protocol D7a."""
    fin: dict = {}
    for seg in SEGS:
        ps = {h: (v.get("p_one") if isinstance(v.get("p_one"), (int, float)) else np.nan) for h, v in c[seg].items()}
        hp = ws.holm({h: (p if p is not None and np.isfinite(p) else np.nan) for h, p in ps.items()})
        fin[seg] = {}
        for h, v in c[seg].items():
            verdict = v["verdict"]
            if verdict == "supports" and h != "H-WKMM-7" and not (hp.get(h, np.nan) < 0.05):
                verdict = "inconclusive"
            fin[seg][h] = {"verdict": verdict, "raw_verdict": v["verdict"], "p_one": ps.get(h), "p_holm": hp.get(h)}
    fin["pooled"] = {}
    for h in c["clean_holdout"]:
        ins = fin["llm_in_sample"].get(h, {}).get("verdict")
        ho = fin["clean_holdout"][h]["verdict"]
        if ins == "supports" and ho == "supports":
            v = "supports"
        elif ho == "contradicts" or (ins == "contradicts" and ho != "supports"):
            v = "contradicts"
        else:
            v = "inconclusive"
        fin["pooled"][h] = {"verdict": v, "llm_in_sample": ins, "clean_holdout": ho}
    return fin


def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, list | tuple):
        return [_clean(x) for x in o]
    if isinstance(o, float | np.floating):
        return float(o) if np.isfinite(o) else None
    if isinstance(o, np.integer | np.bool_):
        return o.item()
    return o


NOTES = {
    "H-WKMM-1": "FLAWED estimator (MAD sigma_W collapses on tick-bound books; 28/37 weekends flagged as events); superseded by H-WKMM-1b",
    "H-WKMM-3": "FLAWED estimator (MAD sigma_W); superseded by H-WKMM-3b",
    "H-WKMM-5": "FLAWED estimator (MAD sigma_W drives E_price); superseded by H-WKMM-5b",
    "H-WKMM-6": "FLAWED estimator (MAD sigma_W drives E_price); superseded by H-WKMM-6b",
}


def record_all() -> None:
    from ai_trader.research.hypotheses import record
    c = collect()
    fin = finalize(c)
    for seg in (*SEGS, "pooled"):
        for h in FAMILY:
            if h not in c[seg] and h not in fin[seg]:
                continue
            met = _clean({k: v for k, v in c[seg].get(h, {}).items() if not isinstance(v, dict | list) or k in ("unscaled", "D", "D_minus_B1")})
            met.update(_clean(fin[seg].get(h, {})))
            note = NOTES.get(h, "") + ("; " if h in NOTES else "") + "WKMM 2026-12-12; Holm over 16 ids per segment; research/reports/wkmm_2026-12-12.md"
            record(h, seg, fin[seg][h]["verdict"], met, note=note, data="data/research/wkmm/phaseA.json, phaseB.json")
    (OUT / "verdicts.json").write_text(json.dumps(_clean(fin), indent=1), encoding="utf-8")
    print(json.dumps(_clean(fin), indent=1))


def books() -> dict:
    """Weekend (Sat from 01:00 UTC) vs Friday-US spreads, top depth and VR on mid vs last from the 1 s recorder."""
    fs = sorted(glob.glob(str(ws.ROOT / "data" / "research" / "spreadmm" / "forward" / "rec" / "2026-12-1[12]" / "*.parquet")))
    d = pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True)
    d = d[~d.symbol.str.upper().str.contains("SPY")]
    d["ts"] = pd.to_datetime(d.t, unit="s", utc=True)
    d = d[d.ts >= pd.Timestamp("2026-12-11 14:30", tz="UTC")]
    d["wk"] = d.ts >= pd.Timestamp("2026-12-12 01:00", tz="UTC")
    d["spr_bp"] = (d.ask - d.bid) / d.mid * 1e4
    d["top_usd"] = np.minimum(d.bid_size * d.bid, d.ask_size * d.ask)
    out = {}
    for (s, wk), g in d.groupby(["symbol", "wk"]):
        g = g.sort_values("ts").drop_duplicates("ts").set_index("ts")
        m5 = np.log(g.mid.resample("5min").last().dropna())
        r5 = np.diff(m5.values)
        vr, z = ws.variance_ratio(r5)
        out[f"{s}|{'weekend' if wk else 'fri_us'}"] = {"spread_bp_med": float(g.spr_bp.median()), "spread_bp_p90": float(g.spr_bp.quantile(.9)),
                                                      "top_usd_med": float(g.top_usd.median()), "vr_mid_60_5": vr, "vr_z": z,
                                                      "traded_usd_per_h": float((g.buy_notional.fillna(0) + g.sell_notional.fillna(0)).sum() / max((g.index[-1] - g.index[0]).total_seconds() / 3600, 1e-9)),
                                                      "hours": float((g.index[-1] - g.index[0]).total_seconds() / 3600)}
    (OUT / "books_forward.json").write_text(json.dumps(_clean(out), indent=1), encoding="utf-8")
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["eval", "record", "books"])
    a = ap.parse_args(argv)
    if a.cmd == "eval":
        r = eval_replay()
        (OUT / "phaseB.json").write_text(json.dumps(_clean(r), indent=1), encoding="utf-8")
        for seg, hs in r["seg"].items():
            print("==", seg)
            for s, sm in hs["summary"].items():
                print(f"  {s:3s} " + " ".join(f"{k}={v:.4g}" for k, v in sm.items() if isinstance(v, float)))
            for h in ("H-WKMM-8", "H-WKMM-9", "H-WKMM-10", "H-WKMM-11", "H-WKMM-12"):
                v = hs[h]
                print(f"  {h} mean={v.get('mean')} p={v.get('p_one')} n={v.get('n')} -> {v['verdict']}")
    elif a.cmd == "record":
        record_all()
    else:
        b = books()
        print(pd.DataFrame(b).T.round(3).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
