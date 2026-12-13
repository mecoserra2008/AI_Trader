"""WKMMR forward scoring (H-WKMMR-F, family WKMMR_F; confirmatory). No runner: this scores finished weekends only.

    uv run python -m ai_trader.research.wkmmr_forward klines --fri 2026-12-11   (Bybit public 1 m klines, re-fetches partial files)
    uv run python -m ai_trader.research.wkmmr_forward score  --fri 2026-12-11   -> data/research/wkmmr/fwd/<fri>/rows.parquet, score.json
    uv run python -m ai_trader.research.wkmmr_forward queue  --fri 2026-12-11   (WKMMQ recorder L2 -> atx-wkmmr; descriptive)
    uv run python -m ai_trader.research.wkmmr_forward eval                       (H-WKMMR-F once 8 weekends exist)

Frozen candidate: data/research/wkmmr/selection.json "forward_candidate" (stage 3, chosen on llm_in_sample only before any
forward weekend was scored). Books: the 97-book U97 universe; a book enters a weekend if its W_q coverage >= 0.8, sigma_W
(median sd of 1 m W_q returns over the previous <= 4 weekends, >= 2; WKMM panel rows before 2026-12-11, then forward
weekends) and P_ref exist, exactly as WKMMX's forward module. The E2 exit needs the Monday bars (KR 00:30, HK / CN
02:00 UTC); E1 is final once T_e (Sun 17:00 ET) has passed and the W_q bars are complete.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import gzip
import json
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from ai_trader.research import wkmm_data as wd
from ai_trader.research import wkmm_replay as wr
from ai_trader.research import wkmm_study as ws
from ai_trader.research import wkmmr_eval as re_
from ai_trader.research import wkmmr_run as rr
from ai_trader.research import wkmmr_sim as rs
from ai_trader.research import wkmmx_forward as xf

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "data" / "research" / "wkmmr"
FWD = OUT / "fwd"
SINCE = date(2026, 12, 11)
N_WEEKENDS = 8
REC = ROOT / "data" / "research" / "wkmmq" / "rec"


def kpath(fri: date, sym: str) -> Path:
    return FWD / "k1m" / fri.isoformat() / f"{sym}.parquet"


def klines(fri: date, workers: int = 3) -> dict:
    u = xf.universe()
    now = datetime.now(UTC)

    def one(sym):
        reg = u.region.get(sym, "")
        start, end = xf.window(fri, 0 if isinstance(reg, str) and reg in ("KR", "HK", "CN") else 12)
        end = min(end, now.replace(second=0, microsecond=0))
        df = wd.klines_1m(sym, start, end)
        if len(df):
            df = df[df.t + pd.Timedelta(minutes=1) <= pd.Timestamp(end)]
        p = kpath(fri, sym)
        p.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(p, index=False)
        return len(df)
    with cf.ThreadPoolExecutor(workers) as ex:
        n = list(ex.map(one, list(u.index)))
    meta = {"fri": str(fri), "fetched_at": now.isoformat(timespec="seconds"), "symbols": len(n), "bars": int(sum(n))}
    (FWD / "k1m" / fri.isoformat() / "_meta.json").write_text(json.dumps(meta), encoding="utf-8")
    return meta


def load_bars(sym: str, fri: date) -> pd.DataFrame:
    p = kpath(fri, sym)
    if not p.is_file():
        return pd.DataFrame()
    df = pd.read_parquet(p)
    if len(df):
        df["t"] = pd.to_datetime(df.t, utc=True)
    return df.sort_values("t").reset_index(drop=True) if len(df) else df


class FwdCtx:
    """Duck-typed stand-in for wkmmr_run.Ctx on a forward weekend (el / allp / e2 lookups)."""

    def __init__(self, el: pd.DataFrame, allp: pd.DataFrame, e2: pd.Series) -> None:
        self.el, self.allp, self.e2 = el, allp, e2


def _sig_hist(sym: str, fri: date, fwd: dict) -> float:
    panel = xf._panel()
    p = panel[(panel.symbol == sym) & (panel.fri < fri) & panel.complete & (panel.cover >= ws.MIN_COVER)]
    prev = [(r.fri, r.sig_wq_sd) for r in p.itertuples() if r.fri < SINCE]
    prev += [(f, d["sig_sd"]) for (s, f), d in fwd.items() if s == sym and f < fri and d["cover"] >= ws.MIN_COVER]
    prev = sorted(prev)[-4:]
    return float(np.median([x[1] for x in prev])) if len(prev) >= 2 else np.nan


def build(fri: date, fwd_stats: dict | None = None):
    """(Book, FwdCtx, info) for a forward weekend from the forward klines; None if no book."""
    fwd_stats = {} if fwd_stats is None else fwd_stats
    u = xf.universe()
    li = wr.lot_info()
    tw = xf.times(fri, "us_stock")
    idx = pd.date_range(tw["ws"], tw["te"] - pd.Timedelta(minutes=1), freq="1min")
    T = len(idx)
    keep, O, H, L, C, sig, pref, el, allp, e2 = [], [], [], [], [], [], [], [], [], {}
    for s in u.index:
        reg = u.region.get(s, "")
        reg = reg if isinstance(reg, str) else ""
        b = load_bars(s, fri)
        if not len(b):
            continue
        tt = xf.times(fri, u.aclass[s], reg)
        wq = b[(b.t >= tw["ws"]) & (b.t < tw["te"])]
        cover = len(wq) / T
        g = ws.grid_close(b, tw["ws"], tw["te"])
        r1 = np.diff(np.log(g.values))
        sig_sd = float(np.nanstd(r1)) if np.isfinite(r1).sum() > 30 else np.nan
        fwd_stats[(s, fri)] = {"cover": cover, "sig_sd": sig_sd}
        tc = (b.t.values.astype("datetime64[ns]").astype("int64"), b.c.values)
        p_ref = ws.price_at(tc, tt["t_c"], 15)
        sg = _sig_hist(s, fri, fwd_stats)
        row = {"fri": fri, "symbol": s}
        for k in ("ws", "t1"):
            pk = ws.price_at(tc, tt[k], 60)
            mn = (tt[k] - tt["t_c"]) / pd.Timedelta(minutes=1)
            row[f"min_{k}"] = mn
            row[f"z_{k}"] = np.log(pk / p_ref) / (sg * np.sqrt(mn)) if np.isfinite(sg) and sg > 0 and p_ref > 0 else np.nan
        allp.append(row)
        tf = rr.flatten_time(fri, u.aclass[s], reg)
        if tf is not None:
            e2[(fri, s)] = ws.price_at(tc, tf, 60)
        if cover < ws.MIN_COVER or not np.isfinite(sg) or sg <= 0 or not np.isfinite(p_ref):
            continue
        bb = b.set_index("t")
        bb = bb[~bb.index.duplicated()]
        gg = bb.reindex(idx)
        c = gg.c.copy()
        prev = bb[bb.index < idx[0]].c
        if pd.isna(c.iloc[0]) and len(prev):
            c.iloc[0] = prev.iloc[-1]
        c = c.ffill()
        if c.isna().any():
            continue
        has = (gg.v.fillna(0) > 0).values
        keep.append(s)
        O.append(np.where(has, gg.o.values, c.values))
        H.append(np.where(has, gg.h.values, c.values))
        L.append(np.where(has, gg.l.values, c.values))
        C.append(c.values)
        sig.append(sg)
        pref.append(p_ref)
        el.append(row)
    if not keep:
        return None, None, {}
    lk = li.loc[keep]
    fee = lk.fee.values
    t1 = int(np.searchsorted(idx, tw["t1"]))
    bk = wr.Book(keep, idx, np.array(O).T, np.array(H).T, np.array(L).T, np.array(C).T, np.array(sig), np.array(pref),
                 lk.lot.values.astype(float), lk.tick.values.astype(float), lk.half_spread.values.astype(float),
                 np.array([wr.MAKER[f] for f in fee]), np.array([wr.TAKER[f] for f in fee]), list(lk.aclass.values), t1_idx=t1)
    ctx = FwdCtx(pd.DataFrame(el).set_index(["fri", "symbol"]).sort_index(), pd.DataFrame(allp).set_index(["fri", "symbol"]).sort_index(),
                 pd.Series(e2, dtype=float))
    return bk, ctx, {"n_books": len(keep), "n_universe": len(u)}


def score(fri: date) -> dict:
    assert fri >= SINCE
    best, fn, fm, sel = rr.load_sel()
    cand = sel["forward_candidate"]
    fwd_stats: dict = {}
    for f in sorted(p for p in (FWD / "k1m").glob("*") if p.is_dir()):
        d = date.fromisoformat(f.name)
        if d < fri:
            build(d, fwd_stats)
    bk, ctx, info = build(fri, fwd_stats)
    if bk is None:
        return {"fri": str(fri), "status": "no books"}
    inp = rr.weekend_inputs(ctx, fri, bk)
    rows = []
    for cell in rr.CELLS:
        b, a, gi = rr.cell_gates(inp, bk, cell, fn, fm)
        r = rs.simulate(bk, best, b, a, p_e2=inp["p_e2"])
        rows += rr.rows_of(fri, bk, r, best.name, cell, gi)
    df = pd.DataFrame(rows)
    df["segment"] = "forward"
    od = FWD / fri.isoformat()
    od.mkdir(parents=True, exist_ok=True)
    df.to_parquet(od / "rows.parquet", index=False)
    c_cell, c_exit = cand.split("|")
    col = "net" if c_exit == "E1" else "net_e2"
    e2_missing = int(sum(1 for j, s in enumerate(bk.syms) if bk.aclass[j] in rr.E2_CLASSES and not np.isfinite(inp["p_e2"][j])))
    out = {"fri": str(fri), "candidate": cand, **info, "gri_ws": inp["gri_ws"], "gri_t1": inp["gri_t1"],
           "e2_books_missing_flatten_price": e2_missing,
           "candidate_net_per_symwk": float(df[df.cell == c_cell][col].mean()),
           "cells": {f"{c}|{ex}": re_.book_stats(df[df.cell == c], cl) for c in rr.CELLS for ex, cl in (("E1", "net"), ("E2", "net_e2"))},
           "scored_at": datetime.now(UTC).isoformat(timespec="seconds")}
    (od / "score.json").write_text(json.dumps(out, indent=1, default=re_._js), encoding="utf-8")
    return out


# ---------------------------------------------------------------- queue (recorder L2; descriptive)

def rec_trades_csv(sym: str, files: list[Path], dest: Path) -> int:
    rows = []
    for f in files:
        with gzip.open(f, "rt", encoding="utf-8") as g:
            for line in g:
                try:
                    msg = json.loads(line)
                except json.JSONDecodeError:
                    continue
                for d in msg.get("data") or []:
                    rows.append((int(d["T"]) / 1000.0, d["S"], d["v"], d["p"], int(bool(d.get("RPI", False)))))
    df = pd.DataFrame(rows, columns=["timestamp", "side", "size", "price", "RPI"]).sort_values("timestamp", kind="stable")
    df["timestamp"] = df.timestamp.map(lambda v: f"{v:.3f}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(dest, "wt", encoding="utf-8", newline="") as g:
        df.to_csv(g, index=False)
    return len(df)


def rec_files(sym: str, kind: str, before: pd.Timestamp | None = None) -> list[Path]:
    """Recorder files of one symbol in time order; with `before`, only hours starting before it (a file still being
    written after T_e is never read)."""
    fs = []
    for d in sorted(p for p in REC.glob("*") if p.is_dir()):
        for f in sorted(d.glob(f"{sym}.{kind}.*.jsonl.gz"), key=lambda p: int(p.name.split(".")[-3])):
            h = pd.Timestamp(f"{d.name}T{int(f.name.split('.')[-3]):02d}:00:00Z")
            if before is None or h < before:
                fs.append(f)
    return fs


def queue(fri: date) -> dict:
    from ai_trader.research import wkmmq_rec as qr
    from ai_trader.research import wkmmr_queue as rq
    best, fn, fm, sel = rr.load_sel()
    fwd_stats: dict = {}
    bk, ctx, info = build(fri, fwd_stats)
    inp = rr.weekend_inputs(ctx, fri, bk)
    tw = xf.times(fri, "us_stock")
    ws_ms, te_ms = int(tw["ws"].value // 10**6), int(tw["te"].value // 10**6)
    T = bk.C.shape[0]
    u = ws.universe().set_index("symbol")
    res = {}
    for sym in qr.SUBSET:
        if sym not in bk.syms:
            res[sym] = "not in book"
            continue
        j = bk.syms.index(sym)
        books = rec_files(sym, "book", tw["te"])
        if not books:
            res[sym] = "no recorder files"
            continue
        od = FWD / fri.isoformat() / "queue" / sym
        tr = od / "trades.csv.gz"
        n_tr = rec_trades_csv(sym, rec_files(sym, "trade", tw["te"]), tr)
        lad = []
        for cell in rr.CELLS:
            rb, ra, _ = rr.cell_gates(inp, bk, cell, fn, fm)
            g = rq.gate_rows(ws_ms, None if rb is None else rb[:, j], None if ra is None else ra[:, j], T)
            lad.append({"name": f"{cell}|E1", "d": best.D, "l": best.L, "m": best.m, "gates": g})
        lot = float(bk.lot[j])
        tick = float(u.tick[sym])
        qstep = float(u.qty_step[sym])
        spec = {"symbol": sym, "tick_size": tick, "qty_step": qstep, "quote_tick": tick, "lot_qty": lot,
                "start_ms": ws_ms, "end_ms": te_ms, "book_files": [str(p) for p in books], "trades_file": str(tr),
                "p_ref": float(bk.p_ref[j]), "sigma": float(bk.sig[j]), "maker_fee": float(bk.maker[j]),
                "taker_fee": float(bk.taker[j]), "depth": 50, "max_lots": wr.MAX_LOTS, "ladders": lad, "fills": rq.FILLS,
                "markouts_s": [60, 900, 3600], "tail_ms": 0}
        od.mkdir(parents=True, exist_ok=True)
        (od / "spec.json").write_text(json.dumps(spec), encoding="utf-8")
        r = rq.run_engine(od / "spec.json", od)
        res[sym] = {"rc": r.returncode, "trades": n_tr, "out": r.stdout.strip(), "err": r.stderr[-300:] if r.returncode else ""}
    (FWD / fri.isoformat() / "queue_runs.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    return res


def evaluate() -> dict:
    sc = []
    for f in sorted(FWD.glob("*/score.json")):
        d = json.loads(f.read_text(encoding="utf-8"))
        sc.append(d)
    n = len(sc)
    out = {"n_weekends": n, "weekends": [d["fri"] for d in sc], "values": [d["candidate_net_per_symwk"] for d in sc]}
    if n < N_WEEKENDS:
        out["status"] = f"waiting ({n} of {N_WEEKENDS})"
        return out
    x = np.array(out["values"][:N_WEEKENDS])
    m = re_.nw(x)
    out.update(m)
    out["verdict"] = "supports" if m["mean"] > 0 and m["p_up"] < 0.05 else ("contradicts" if m["mean"] < 0 else "inconclusive")
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["klines", "score", "queue", "eval"])
    ap.add_argument("--fri", default=SINCE.isoformat())
    a = ap.parse_args(argv)
    fri = date.fromisoformat(a.fri)
    if fri < SINCE:
        raise SystemExit("H-WKMMR-F is scored only on weekends with Friday >= 2026-12-11")
    if a.cmd == "klines":
        print(klines(fri))
    elif a.cmd == "score":
        print(json.dumps(score(fri), indent=1, default=re_._js))
    elif a.cmd == "queue":
        print(json.dumps(queue(fri), indent=1, default=str))
    else:
        print(json.dumps(evaluate(), indent=1, default=re_._js))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
