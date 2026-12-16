"""WKMMT forward: tick / queue scoring of forward weekends (descriptive companion of H-WKMMR-F; H-WKMMT-F from 12-18).

    uv run python -m ai_trader.research.wkmmt_forward run   --fri 2026-12-11 [--s2f]   (quote-saver ob200 + tick archive)
    uv run python -m ai_trader.research.wkmmt_forward rec   --fri 2026-12-11           (WKMMQ recorder L2, 16 symbols)
    uv run python -m ai_trader.research.wkmmt_forward score --fri 2026-12-11           -> data/research/wkmmt/fwd/<fri>/score.json
    uv run python -m ai_trader.research.wkmmt_forward eval                             (H-WKMMT-F verdict after 8 weekends)

Inputs per forward weekend: WKMMR's forward book (wkmmr_forward.build on the forward klines; run `wkmmr_forward klines
--fri <FRI>` first), so P_ref, sigma_W, lot and fees are exactly H-WKMMR-F's. H-WKMMR-F and its F0 statistics are NOT
replaced: this is a second view of the same weekends. H-WKMMT-F scores only the frozen S2F symbols (selection.json),
from Fri 2026-12-18, 8 weekends. Research only: public data, no keys, no orders; SPY symbols are refused.
"""

from __future__ import annotations

import argparse
import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from ai_trader.research import wkmm_study as ws
from ai_trader.research import wkmmt_data as td
from ai_trader.research import wkmmt_eval as te

OUT = td.OUT / "fwd"
REC_RUNS = OUT / "rec_runs"
F_SINCE = date(2026, 12, 18)
N_WEEKENDS = 8
REC_VARIANTS = [v for v in td.VARIANTS if v["name"] in ("TT_250_1m", "TO_250_1m", "Q_250_1m")]


def s2f() -> list[str]:
    return json.loads((td.OUT / "selection.json").read_text(encoding="utf-8"))["symbols"]


def symbols(fri: date, only_s2f: bool) -> list[str]:
    syms = s2f() if only_s2f else sorted(td.hist_jobs().symbol.unique())
    return td.refuse_spy(syms)


def run(fri: date, only_s2f: bool = False, workers: int = 3) -> dict:
    assert fri >= td.FWD_SINCE
    c = td.Ctx()
    syms = symbols(fri, only_s2f)
    c.book(fri, syms[0])
    res = {}
    import concurrent.futures as cf
    with cf.ThreadPoolExecutor(workers) as ex:
        for s, r in zip(syms, ex.map(lambda s: _safe(c, s, fri), syms)):
            res[s] = r.get("status")
    OUT.mkdir(parents=True, exist_ok=True)
    return {"fri": str(fri), "n": len(syms), "status": pd.Series(res).value_counts().to_dict()}


def _safe(c, s, fri):
    try:
        return td.run_one(c, s, fri)
    except Exception as e:  # noqa: BLE001 - an archive not yet published is counted and re-run later
        return {"status": f"error {type(e).__name__}"}


def _first_ts(path: Path) -> int:
    import gzip
    with gzip.open(path, "rt", encoding="utf-8") as g:
        return int(json.loads(g.readline())["ts"])


def rec(fri: date) -> dict:
    """Data-source check on the WKMMQ forward recorder (orderbook.50 + publicTrade): the same engine on the recorder and on
    quote-saver ob200 + the public tape over the SAME window, [first recorder snapshot + 1 min (on the minute), T_e) (the
    recorder was armed after W_q had started), with the same P_ref / sigma / lot. RAW archives are deleted afterwards."""
    from ai_trader.research import wkmmq_data as qd
    from ai_trader.research import wkmmq_rec as qr
    from ai_trader.research import wkmmr_forward as wf
    c = td.Ctx()
    ws_ms, te_ms = td.times_ms(fri)
    stop = pd.Timestamp(te_ms + td.POST_MS, unit="ms", tz="UTC")
    u = ws.universe().set_index("symbol")
    res = {}
    for sym in td.refuse_spy(qr.SUBSET):
        bk = c.book(fri, sym)
        books = [b for b in wf.rec_files(sym, "book", stop) if b.parent.name >= (fri + pd.Timedelta(days=1)).isoformat()]
        if bk is None or not books:
            res[sym] = "no book / no recorder files"
            continue
        start = max(ws_ms, (_first_ts(books[0]) // 60_000 + 2) * 60_000)
        base = {"symbol": sym, "tick_size": float(u.tick[sym]), "qty_step": float(u.qty_step[sym]), "quote_tick": float(bk.tick[0]),
                "lot_qty": float(bk.lot[0]), "start_ms": start, "end_ms": te_ms, "p_ref": float(bk.p_ref[0]),
                "sigma": float(bk.sig[0]), "maker_fee": float(bk.maker[0]), "taker_fee": float(bk.taker[0]), "max_lots": 3,
                **td.R_STAR, "variants": REC_VARIANTS, "markouts_s": td.MARKOUTS_S, "tail_ms": td.POST_MS, "l1m": True}
        out = {}
        for src in ("rec", "qs"):
            od = REC_RUNS / fri.isoformat() / src / sym
            if (od / "summary.json").is_file():
                out[src] = "exists"
                continue
            od.mkdir(parents=True, exist_ok=True)
            tr = od / "trades.csv.gz"
            if src == "rec":
                n = wf.rec_trades_csv(sym, wf.rec_files(sym, "trade", stop), tr)
                spec = {**base, "book_files": [str(p) for p in books], "trades_file": str(tr), "depth": 50}
                zips = []
            else:
                zips = [qd.download(td.OB_URL.format(s=sym, d=d.isoformat()), td.RAW / f"{d.isoformat()}_{sym}_ob200.data.zip")
                        for d in (fri + pd.Timedelta(days=1), fri + pd.Timedelta(days=2))]
                n = td.tape_csv(td.tape(sym, fri), tr)
                spec = {**base, "book_files": [str(p) for p in zips], "trades_file": str(tr), "depth": 200}
            (od / "spec.json").write_text(json.dumps(spec), encoding="utf-8")
            r = td.run_engine(od / "spec.json", od)
            for p_ in [tr, *zips]:
                p_.unlink(missing_ok=True)
            out[src] = {"rc": r.returncode, "trades": n, "out": r.stdout.strip(), "err": r.stderr[-300:] if r.returncode else ""}
        res[sym] = {"start_ms": start, **out}
    (REC_RUNS / fri.isoformat() / "runs.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    return res


def _rows(root: Path, sub: str) -> pd.DataFrame:
    u = ws.universe().set_index("symbol")
    rows = []
    fri = date.fromisoformat(root.name)
    for f in sorted((root / sub).glob("*/summary.json")):
        s = json.loads(f.read_text(encoding="utf-8"))
        spec = json.loads((f.parent / "spec.json").read_text(encoding="utf-8"))
        fz = pd.read_csv(f.parent / "fills.csv.gz")
        lots = (fz[fz.kind != "exit"].groupby("variant").qty.sum() / spec["lot_qty"]) if len(fz) else pd.Series(dtype=float)
        for q in s["variants"]:
            rows.append({"fri": fri, "symbol": s["symbol"], "aclass": u.aclass.get(s["symbol"], ""), "variant": q["name"],
                         "net": q["net"], "fills": float(lots.get(q["name"], 0.0)), "fill_events": q["fills"],
                         "exit_cost": q["exit_cost"], "inv_final": q["exit_pos_lots"],
                         "lot_usd": spec["lot_qty"] * spec["p_ref"], "fills_queue": q["funnel"]["fills_queue"]})
    return pd.DataFrame(rows)


def score(fri: date) -> dict:
    """Descriptive per-weekend scoring: B (bars, forward klines) vs TT / TO / Q (quote-saver) on S0, S1 and S2F; the
    recorder-L2 queue run on the 16 recorder symbols beside the quote-saver run of the same symbols."""
    from ai_trader.research import wkmmr_sim as rs
    c = td.Ctx()
    T = _rows(td.RUNS / fri.isoformat(), "")
    out = {"fri": str(fri), "n_symwk_tick": int(T.symbol.nunique()) if len(T) else 0}
    brow = []
    for sym in sorted(T.symbol.unique()) if len(T) else []:
        bk = c.book(fri, sym)
        if bk is None:
            continue
        r = rs.simulate(bk, te.R_CFG)
        brow.append({"fri": fri, "symbol": sym, "aclass": bk.aclass[0], "variant": "B", "net": float(r["net"][0]),
                     "fills": float(r["fills"][0]), "exit_cost": float(r["exit_cost"][0]), "inv_final": float(r["inv_final"][0]),
                     "lot_usd": float(bk.lot[0] * bk.C[-1, 0]), "fills_queue": 0})
    allr = pd.concat([pd.DataFrame(brow), T], ignore_index=True)
    sel = set(s2f()) if (td.OUT / "selection.json").is_file() else set()
    cells = {}
    for v, g in allr.groupby("variant"):
        for un, x in (("S0", g), ("S1", g[g.aclass.isin(te.S1_CLASSES)]), ("S2F", g[g.symbol.isin(sel)])):
            if len(x):
                cells[f"{v}|{un}"] = {"net": float(x.net.mean()), "book_usd": float(x.net.sum()), "n": len(x),
                                      "fills_symwk": float(x.fills.mean()), "traded_share": float((x.fills > 0).mean()),
                                      "exit_cost_symwk": float(x.exit_cost.mean())}
    out["cells"] = cells
    R, Qs = _rows(REC_RUNS / fri.isoformat(), "rec"), _rows(REC_RUNS / fri.isoformat(), "qs")
    if len(R) and len(Qs):
        m = R.merge(Qs, on=["symbol", "variant"], suffixes=("_rec", "_qs"))
        out["recorder_vs_quote_saver"] = {v: {"n": len(g), "net_rec": float(g.net_rec.mean()), "net_qs": float(g.net_qs.mean()),
                                              "fills_rec": float(g.fills_rec.sum()), "fills_qs": float(g.fills_qs.sum()),
                                              "same_fills_share": float((g.fills_rec == g.fills_qs).mean())}
                                          for v, g in m.groupby("variant")}
    od = OUT / fri.isoformat()
    od.mkdir(parents=True, exist_ok=True)
    allr.to_parquet(od / "rows.parquet", index=False)
    out["scored_at"] = pd.Timestamp.now("UTC").isoformat(timespec="seconds")
    (od / "score.json").write_text(json.dumps(out, indent=1, default=te._js), encoding="utf-8")
    return out


def evaluate() -> dict:
    vals = []
    for f in sorted(OUT.glob("*/score.json")):
        d = json.loads(f.read_text(encoding="utf-8"))
        if date.fromisoformat(d["fri"]) < F_SINCE:
            continue
        c = d["cells"].get(f"{te.PRIMARY['Q']}|S2F")
        if c:
            vals.append((d["fri"], c["net"]))
    out = {"n_weekends": len(vals), "values": vals}
    if len(vals) < N_WEEKENDS:
        out["status"] = f"waiting ({len(vals)} of {N_WEEKENDS})"
        return out
    m = te.nw(np.array([v for _, v in vals[:N_WEEKENDS]]))
    out.update(m)
    out["verdict"] = "supports" if m["mean"] > 0 and m["p_up"] < 0.05 else ("contradicts" if m["mean"] < 0 else "inconclusive")
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "rec", "score", "eval"])
    ap.add_argument("--fri", default=td.FWD_SINCE.isoformat())
    ap.add_argument("--s2f", action="store_true")
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args(argv)
    fri = date.fromisoformat(a.fri)
    if a.cmd == "run":
        print(run(fri, a.s2f, a.workers))
    elif a.cmd == "rec":
        print(json.dumps(rec(fri), indent=1, default=str))
    elif a.cmd == "score":
        print(json.dumps(score(fri), indent=1, default=te._js))
    else:
        print(json.dumps(evaluate(), indent=1, default=te._js))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
