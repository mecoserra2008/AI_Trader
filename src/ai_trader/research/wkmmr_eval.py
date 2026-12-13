"""WKMMR evaluation: tests, Holm, recording and report tables (block WKMMR; every historical verdict is EXPLORATORY).

    uv run python -m ai_trader.research.wkmmr_eval eval     -> data/research/wkmmr/eval.json, tables/*.csv
    uv run python -m ai_trader.research.wkmmr_eval record   -> research/hypotheses_results.jsonl (H-WKMMR-1..11)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ai_trader.research import wkmm_study as ws
from ai_trader.research import wkmmr_run as rr

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "data" / "research" / "wkmmr"
TAB = OUT / "tables"
SEGS = ("llm_in_sample", "clean_holdout")
IDS = [f"H-WKMMR-{i}" for i in range(1, 12)]
E2C = rr.E2_CLASSES


def _js(o):
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return str(o)


def _d(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["fri"] = pd.to_datetime(df.fri).dt.date
    return df


def weekly(df: pd.DataFrame, col: str = "net") -> pd.Series:
    return df.groupby("fri")[col].mean().sort_index()


def nw(x) -> dict:
    m = ws.nw_mean(np.asarray(x, float))
    m["p_up"] = ws.p_upper(m["t"], m["n"])
    return m


def paired(a: pd.DataFrame, b: pd.DataFrame, col_a: str = "net", col_b: str = "net") -> pd.Series:
    m = a[["fri", "symbol", col_a]].merge(b[["fri", "symbol", col_b]], on=["fri", "symbol"], suffixes=("_a", "_b"))
    ca = col_a + "_a" if col_a == col_b else col_a
    cb = col_b + "_b" if col_a == col_b else col_b
    m["d"] = m[ca] - m[cb]
    return m.groupby("fri").d.mean().sort_index()


def verdict(sign_ok: bool, p_adj: float, n_w: int, min_w: int = 8) -> str:
    if n_w < min_w:
        return "inconclusive"
    if not sign_ok:
        return "contradicts"
    return "supports" if np.isfinite(p_adj) and p_adj < 0.05 else "inconclusive"


def book_stats(df: pd.DataFrame, net: str = "net") -> dict:
    """Book statistics in the WKMM table format (per symbol-weekend; markouts and net in bp per fill)."""
    if not len(df):
        return {}
    w = weekly(df, net)
    m = nw(w.values)
    book = df.groupby("fri")[net].sum()
    fills = df.fills.sum()
    usd = (df.fills * df.lot_usd).sum()
    out = {"net": m["mean"], "t": m["t"], "n_w": m["n"], "n_symwk": int(len(df)), "book_usd_wk": float(book.mean()),
           "worst_wk": float(book.min()), "wk_pos": float((book > 0).mean()), "fills_symwk": float(df.fills.mean()),
           "net_bp_fill": float(df[net].sum() / usd * 1e4) if usd > 0 else np.nan,
           "traded_share": float((df.fills > 0).mean()), "exit_cost_symwk": float(df.exit_cost.mean()),
           "inv_final_abs": float(df.inv_final.abs().mean())}
    for h in (1, 15, 60):
        c = f"mk{h}"
        if c in df and df[c].notna().any():
            out[f"mk{h}"] = float(df[c].sum() / fills) if fills > 0 else np.nan
        else:
            out[f"mk{h}"] = np.nan
    return out


# ---------------------------------------------------------------- references (frozen WKMM / WKMMF / WKMMQ books)

def references() -> pd.DataFrame:
    w = _d(pd.read_parquet(ws.OUT / "replay.parquet"))
    w = w[w.strat.isin(["B2", "D"])][["fri", "segment", "strat", "symbol", "aclass", "net", "fills", "lot_usd", "mk1", "mk15", "mk60",
                                     "exit_cost", "inv_final"]]
    h = _d(pd.read_parquet(ws.OUT / "hurst_replay.parquet"))
    h = h[h.strat == "DH"][["fri", "segment", "strat", "symbol", "net", "fills", "lot_usd", "mk15"]]
    g = _d(pd.read_parquet(ROOT / "data" / "research" / "wkmmf" / "grid_rep.parquet"))
    g = g[g.G_star.astype(bool)] if "G_star" in g else g.iloc[0:0]
    g = g.assign(strat="G*")[["fri", "segment", "strat", "symbol", "aclass", "net", "fills", "lot_usd", "mk1", "mk15", "mk60", "exit_cost", "inv_final"]]
    return pd.concat([w, h, g], ignore_index=True)


# ---------------------------------------------------------------- evaluation

def evaluate() -> dict:
    rep = _d(pd.read_parquet(OUT / "rep.parquet"))
    best, fn, fm, sel = rr.load_sel()
    R = rep[rep.strat == best.name]
    cell = {c: R[R.cell == c] for c in rr.CELLS}
    ref = references()
    B2 = ref[ref.strat == "B2"]
    qf = OUT / "q_rows.parquet"
    q = _d(pd.read_parquet(qf)) if qf.is_file() else pd.DataFrame()
    res: dict = {"selection": sel, "seg": {}}
    pv: dict = {s: {} for s in SEGS}
    for seg in SEGS:
        out = {}
        S = {c: d[d.segment == seg] for c, d in cell.items()}
        def one(hid, x, kind):
            m = nw(x.values)
            out[hid] = {**m, "kind": kind, "weekly": {str(k): float(v) for k, v in x.items()}}
            pv[seg][hid] = m["p_up"]
        one("H-WKMMR-1", weekly(S["F0"]), "earns")
        one("H-WKMMR-2", paired(S["F0"], B2[B2.segment == seg]), "diff vs B2")
        one("H-WKMMR-3", weekly(S["FN"]), "earns")
        one("H-WKMMR-4", paired(S["FN"], S["F0"]), "diff FN - F0")
        one("H-WKMMR-5", weekly(S["FM"]), "earns")
        one("H-WKMMR-6", paired(S["FM"], S["F0"]), "diff FM - F0")
        one("H-WKMMR-7", weekly(S["FNM"]), "earns")
        one("H-WKMMR-8", weekly(S["FNrev"]), "earns")
        e2 = S["F0"][S["F0"].aclass.isin(E2C)]
        one("H-WKMMR-9", (e2.assign(d=e2.net_e2 - e2.net)).groupby("fri").d.mean().sort_index(), "diff E2 - E1")
        if len(q):
            qs = q[(q.segment == seg) & (q.fill == "Q") & (q.exit == "E1")]
            one("H-WKMMR-10", weekly(qs[qs.cell == "F0"]), "earns (queue)")
            one("H-WKMMR-11", weekly(qs[qs.cell == "FM"]), "earns (queue)")
        else:
            for h in ("H-WKMMR-10", "H-WKMMR-11"):
                out[h] = {"mean": np.nan, "t": np.nan, "n": 0, "p_up": np.nan, "kind": "queue: not run"}
                pv[seg][h] = np.nan
        adj = ws.holm({h: pv[seg].get(h, np.nan) for h in IDS})
        for h in IDS:
            d = out[h]
            d["p_holm"] = adj.get(h, np.nan)
            d["verdict"] = verdict(np.isfinite(d["mean"]) and d["mean"] > 0, d["p_holm"], d.get("n", 0))
        res["seg"][seg] = out
    ov = {}
    for h in IDS:
        a, b = res["seg"]["llm_in_sample"][h], res["seg"]["clean_holdout"][h]
        ins_ok = np.isfinite(a["mean"]) and a["mean"] > 0 and np.isfinite(a["p_up"]) and a["p_up"] < 0.05
        if ins_ok and b["verdict"] == "supports":
            v = "supports"
        elif b["verdict"] == "contradicts" or (a["verdict"] == "contradicts" and b["verdict"] != "supports"):
            v = "contradicts"
        else:
            v = "inconclusive"
        ov[h] = {"verdict": v, "label": "EXPLORATORY", "llm_in_sample": a["verdict"], "clean_holdout": b["verdict"]}
    res["overall"] = ov
    res["tables"] = tables(rep, R, ref, q, best)
    (OUT / "eval.json").write_text(json.dumps(res, indent=1, default=_js), encoding="utf-8")
    return res


def tables(rep, R, ref, q, best) -> dict:
    TAB.mkdir(parents=True, exist_ok=True)
    out = {}
    rows = []
    for seg in SEGS:
        for c in rr.CELLS:
            d = R[(R.cell == c) & (R.segment == seg)]
            for ex, col in (("E1", "net"), ("E2", "net_e2")):
                rows.append({"segment": seg, "engine": "bars", "book": f"R* {c}", "exit": ex, **book_stats(d, col)})
        for nm in ("B2", "D", "DH", "G*"):
            d = ref[(ref.strat == nm) & (ref.segment == seg)]
            rows.append({"segment": seg, "engine": "bars", "book": nm, "exit": "E1", **book_stats(d)})
    main = pd.DataFrame(rows)
    main.to_csv(TAB / "replay_main.csv", index=False)
    out["replay_main"] = main.to_dict("records")
    # by class (bars, R* cells, E1 and E2)
    rows = []
    for seg in SEGS:
        for c in rr.CELLS:
            d = R[(R.cell == c) & (R.segment == seg)]
            for ac, g in d.groupby("aclass"):
                for ex, col in (("E1", "net"), ("E2", "net_e2")):
                    st = book_stats(g, col)
                    rows.append({"segment": seg, "cell": c, "exit": ex, "aclass": ac, "net": st.get("net"), "t": st.get("t"),
                                 "n_symwk": st.get("n_symwk"), "fills_symwk": st.get("fills_symwk"), "mk15": st.get("mk15"),
                                 "net_bp_fill": st.get("net_bp_fill")})
        for nm in ("B2", "D"):
            d = ref[(ref.strat == nm) & (ref.segment == seg)]
            for ac, g in d.groupby("aclass"):
                st = book_stats(g)
                rows.append({"segment": seg, "cell": nm, "exit": "E1", "aclass": ac, "net": st.get("net"), "t": st.get("t"),
                             "n_symwk": st.get("n_symwk"), "fills_symwk": st.get("fills_symwk"), "mk15": st.get("mk15"),
                             "net_bp_fill": st.get("net_bp_fill")})
    bc = pd.DataFrame(rows)
    bc.to_csv(TAB / "by_class.csv", index=False)
    out["by_class"] = bc.to_dict("records")
    # all 12 configs under F0 (descriptive; the stage-1 choice used llm_in_sample only)
    cf = rep[rep.cell == "F0"]
    rows = []
    for (strat, seg), d in cf.groupby(["strat", "segment"]):
        st = book_stats(d)
        rows.append({"config": strat, "segment": seg, "net": st["net"], "t": st["t"], "fills_symwk": st["fills_symwk"],
                     "mk15": st.get("mk15"), "net_e2": book_stats(d, "net_e2")["net"]})
    cg = pd.DataFrame(rows)
    cg.to_csv(TAB / "configs.csv", index=False)
    out["configs"] = cg.to_dict("records")
    # filter on / off maps (share of symbol-weekends skipped or gated)
    fm = []
    for c in ("FN", "FM", "FNM", "FNrev"):
        d = R[R.cell == c]
        cols = [x for x in ("skip_ws", "ro_t1", "ro_bid_share", "ro_ask_share", "event_start", "weekend_flag") if x in d]
        wk = d.groupby("fri").first()[cols] if cols else pd.DataFrame()
        wk["traded_share"] = d.groupby("fri").apply(lambda g: float((g.fills > 0).mean()), include_groups=False)
        wk["cell"] = c
        fm.append(wk.reset_index())
    fmap = pd.concat(fm, ignore_index=True)
    fmap.to_csv(TAB / "filter_map.csv", index=False)
    out["filter_map"] = fmap.to_dict("records")
    if len(q):
        rows = []
        for (seg, c, ex, fl), d in q.groupby(["segment", "cell", "exit", "fill"]):
            w = weekly(d)
            m = nw(w.values)
            rows.append({"segment": seg, "cell": c, "exit": ex, "fill": fl, "net": m["mean"], "t": m["t"], "n_w": m["n"],
                         "n_symwk": len(d), "fills_symwk": float(d.fills.mean()), "wk_pos": float((d.groupby("fri").net.sum() > 0).mean()),
                         "queue_fill_share": float(d.fills_queue.sum() / max(d.fills.sum(), 1))})
        qt = pd.DataFrame(rows)
        qt.to_csv(TAB / "queue.csv", index=False)
        out["queue"] = qt.to_dict("records")
        rows = []
        for (seg, c, ex, ac), d in q[q.fill == "Q"].groupby(["segment", "cell", "exit", "aclass"]):
            rows.append({"segment": seg, "cell": c, "exit": ex, "aclass": ac, "net": float(weekly(d).mean()), "n_symwk": len(d),
                         "fills_symwk": float(d.fills.mean())})
        pd.DataFrame(rows).to_csv(TAB / "queue_by_class.csv", index=False)
        out["queue_by_class"] = rows
    return out


def _f(v, nd=3, sign=True):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "-"
    return f"{v:+.{nd}f}" if sign else f"{v:.{nd}f}"


def markdown() -> str:
    """Markdown tables for the report (from eval.json and tables/)."""
    ev = json.loads((OUT / "eval.json").read_text(encoding="utf-8"))
    m = pd.read_csv(TAB / "replay_main.csv")
    out = []
    for seg in SEGS:
        out.append(f"### {seg}\n")
        out.append("| book | exit | net (t) | book USD / wk | worst wk | wk > 0 | fills / sym-wk | traded share | mk 1 / 15 / 60 m | net bp / fill |")
        out.append("|---|---|---|---|---|---|---|---|---|---|")
        for r in m[m.segment == seg].itertuples():
            out.append(f"| {r.book} | {r.exit} | {_f(r.net, 4)} ({_f(r.t, 1)}) | {_f(r.book_usd_wk, 2)} | {_f(r.worst_wk, 1)} | {r.wk_pos:.0%} | "
                       f"{r.fills_symwk:.2f} | {r.traded_share:.0%} | {_f(r.mk1, 1)} / {_f(r.mk15, 1)} / {_f(r.mk60, 1)} | {_f(r.net_bp_fill, 1)} |")
        out.append("")
    bc = pd.read_csv(TAB / "by_class.csv")
    for seg in SEGS:
        x = bc[bc.segment == seg]
        pv = x.pivot_table(index="aclass", columns=["cell", "exit"], values="net")
        n = x[(x.exit == "E1") & (x.cell == "F0")].set_index("aclass").n_symwk
        cols = [("B2", "E1"), ("D", "E1"), ("F0", "E1"), ("F0", "E2"), ("FN", "E1"), ("FM", "E1"), ("FNM", "E1"), ("FNM", "E2"), ("FNrev", "E1")]
        out.append(f"### by class, {seg}\n")
        out.append("| class | sym-wk | " + " | ".join(f"{c} {e}" for c, e in cols) + " |")
        out.append("|---|---|" + "---|" * len(cols))
        for ac in pv.index:
            out.append(f"| {ac} | {int(n.get(ac, 0))} | " + " | ".join(_f(pv.loc[ac].get((c, e), np.nan), 4) for c, e in cols) + " |")
        out.append("")
    u = TAB / "u150.csv"
    if u.is_file():
        t = pd.read_csv(u)
        out.append("### U150\n\n| segment | book | exit | net (t) | sym-wk | book USD / wk | wk > 0 | fills / sym-wk | mk15 | net bp / fill |\n|---|---|---|---|---|---|---|---|---|---|")
        for r in t.itertuples():
            out.append(f"| {r.segment} | {r.cell} | {r.exit} | {_f(r.net, 4)} ({_f(r.t, 1)}) | {r.n_symwk} | {_f(r.book_usd_wk, 2)} | {r.wk_pos:.0%} | {r.fills_symwk:.2f} | {_f(r.mk15, 1)} | {_f(r.net_bp_fill, 1)} |")
        out.append("")
    q = TAB / "queue.csv"
    if q.is_file():
        t = pd.read_csv(q)
        out.append("### queue\n\n| segment | cell | exit | fill | net (t) | weeks | sym-wk | fills / sym-wk | wk > 0 | queue-fill share |\n|---|---|---|---|---|---|---|---|---|---|")
        for r in t.sort_values(["segment", "fill", "exit", "cell"]).itertuples():
            out.append(f"| {r.segment} | {r.cell} | {r.exit} | {r.fill} | {_f(r.net, 4)} ({_f(r.t, 1)}) | {r.n_w} | {r.n_symwk} | {r.fills_symwk:.2f} | {r.wk_pos:.0%} | {r.queue_fill_share:.0%} |")
        out.append("")
    out.append("### verdicts\n\n| id | test | llm_in_sample (14 wk) | clean_holdout (23 wk) | overall |\n|---|---|---|---|---|")
    for h in IDS:
        a, b = ev["seg"]["llm_in_sample"][h], ev["seg"]["clean_holdout"][h]
        def cell(d):
            if d.get("mean") is None:
                return "-"
            return f"{d['verdict']} ({_f(d['mean'], 4)}, t {_f(d['t'], 1)}, p {d['p_up']:.3f}, Holm {d['p_holm']:.2f})"
        out.append(f"| {h} | {a.get('kind')} | {cell(a)} | {cell(b)} | {ev['overall'][h]['verdict']} (EXPLORATORY) |")
    return "\n".join(out)


def record_all() -> dict:
    from ai_trader.research.hypotheses import record
    ev = json.loads((OUT / "eval.json").read_text(encoding="utf-8"))
    note = ("EXPLORATORY (WKMMR): P_ref anchoring, the Hurst / news filters and the WKMMF grid leads were already seen on "
            "these 37 weekends; Holm over H-WKMMR-1..11 per segment; research/reports/wkmmr_2026-12-13.md")
    for seg in SEGS:
        for h in IDS:
            d = {k: v for k, v in ev["seg"][seg][h].items() if k != "weekly"}
            record(h, seg, d["verdict"], {**d, "label": "EXPLORATORY"}, note=note, data="data/research/wkmmr/eval.json")
    for h in IDS:
        d = ev["overall"][h]
        record(h, "pooled", d["verdict"], d, note=note, data="data/research/wkmmr/eval.json")
    return ev["overall"]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["eval", "record", "md"])
    a = ap.parse_args(argv)
    if a.cmd == "eval":
        r = evaluate()
        for seg in SEGS:
            for h in IDS:
                d = r["seg"][seg][h]
                print(f"{seg:14s} {h:11s} {d.get('kind',''):16s} mean={d['mean']:+.4f} t={d['t']:+.2f} n={d.get('n')} p={d['p_up']:.3g} holm={d['p_holm']:.3g} {d['verdict']}")
        print(json.dumps(r["overall"], indent=1))
    elif a.cmd == "md":
        print(markdown())
    else:
        print(json.dumps(record_all(), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
