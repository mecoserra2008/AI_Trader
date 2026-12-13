"""WKMMR queue-aware replay of rule R on the WKMMQ subset (block WKMMR, H-WKMMR-10/11; EXPLORATORY).

    uv run python -m ai_trader.research.wkmmr_queue run [--workers 1] [--only SYM:FRI ...]   (resumable)
    uv run python -m ai_trader.research.wkmmr_queue collect                               -> data/research/wkmmr/q_rows.parquet

Per symbol-weekend (WKMMQ's 16 symbols x the WKMM replay Fridays with a D book, i.e. wkmmq_data.jobs()):
  1. the Saturday and Sunday UTC ob200 archives from quote-saver.bycsi.com (public; deleted after use) and the WKMMF tick
     tape (wkmmq_data.download / write_trades, reused unchanged);
  2. spec.json: P_ref, sigma_W, lot, fees, quote tick (WKMMQ's historical-spacing rule), the ladders of the frozen cells
     (R* with F0, FN*, FM*, FNM, FNrev; E1, plus E2 for metals and tokens) with their reduce-only gate rows computed by
     wkmmr_run from the same bars as the bar replay, fill models Q (primary) and TT;
  3. data/research/wkmmr/bin/atx-wkmmr.exe (crates/at-wkmmr) -> summary.json, fills.csv.gz.
Research only: public archives, no keys, no orders. SPY symbols are refused.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import subprocess
import threading
import time
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from ai_trader.research import wkmm_replay as wr
from ai_trader.research import wkmm_study as ws
from ai_trader.research import wkmmq_data as qd
from ai_trader.research import wkmmr_run as rr
from ai_trader.research import wkmmr_sim as rs

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "data" / "research" / "wkmmr"
QRUNS = OUT / "qruns"
RAW = ROOT / "data" / "raw" / "wkmmr"
BIN = OUT / "bin" / "atx-wkmmr.exe"
FILLS = [{"name": "Q", "model": "queue", "cancel": "prorata", "latency_ms": 100},
         {"name": "TT", "model": "through", "cancel": "prorata", "latency_ms": 100}]
_LOCK = threading.Lock()


def log(msg: str) -> None:
    with _LOCK:
        with (OUT / "qrun.log").open("a", encoding="utf-8") as f:
            f.write(f"{pd.Timestamp.now('UTC').isoformat(timespec='seconds')} {msg}\n")


def gate_rows(ws_ms: int, rb: np.ndarray | None, ra: np.ndarray | None, T: int) -> list[list[int]]:
    """[decision time B = ws + (t+1) min, bits] for t = 0..T-1 (bit 1 bid reduce-only, bit 2 ask reduce-only);
    only changes are emitted."""
    if rb is None and ra is None:
        return []
    bits = (np.asarray(rb, bool).astype(int) if rb is not None else 0) + 2 * (np.asarray(ra, bool).astype(int) if ra is not None else 0)
    bits = np.broadcast_to(bits, (T,))
    out, last = [], -1
    for t in range(T):
        b = int(bits[t])
        if b != last:
            out.append([ws_ms + (t + 1) * 60_000, b])
            last = b
    return out


def ladders_for(c: rr.Ctx, fri: date, sym: str, bk, best: rs.Cfg, fn, fm, e2_ms: int | None) -> list[dict]:
    inp = rr.weekend_inputs(c, fri, bk)
    T = bk.C.shape[0]
    ws_ms = int(ws.weekend_times(fri, "us_stock")["ws"].value // 10**6)
    out = []
    for cell in rr.CELLS:
        rb, ra, _ = rr.cell_gates(inp, bk, cell, fn, fm)
        g = gate_rows(ws_ms, None if rb is None else rb[:, 0], None if ra is None else ra[:, 0], T)
        base = {"d": best.D, "l": best.L, "m": best.m, "gates": g}
        out.append({**base, "name": f"{cell}|E1"})
        if e2_ms is not None:
            out.append({**base, "name": f"{cell}|E2", "flatten_ms": e2_ms})
    return out


def build_spec(c: rr.Ctx, sym: str, fri: date, zips: list[Path], trades: Path, out: Path, best, fn, fm) -> dict | None:
    assert "SPY" not in sym.upper()
    bk = wr.build_book(fri, [sym], c.panel, c.li)
    if bk is None:
        return None
    tt = ws.weekend_times(fri, "us_stock")
    ws_ms, te_ms = int(tt["ws"].value // 10**6), int(tt["te"].value // 10**6)
    assert ws_ms + bk.C.shape[0] * 60_000 == te_ms
    grid = qd.book_grid(zips)
    qt = float(bk.tick[0])
    if grid["min_gap"] > qt * 1.5:
        qt = float(round(grid["min_gap"] / grid["tick_size"]) * grid["tick_size"])
    u = ws.universe().set_index("symbol")
    reg = u.region[sym] if isinstance(u.region[sym], str) else ""
    tf = rr.flatten_time(fri, bk.aclass[0], reg)
    e2_ms = int(tf.value // 10**6) if tf is not None else None
    spec = {"symbol": sym, "tick_size": grid["tick_size"], "qty_step": grid["qty_step"], "quote_tick": qt,
            "lot_qty": float(bk.lot[0]), "start_ms": ws_ms, "end_ms": te_ms, "book_files": [str(p) for p in zips],
            "trades_file": str(trades), "p_ref": float(bk.p_ref[0]), "sigma": float(bk.sig[0]),
            "maker_fee": float(bk.maker[0]), "taker_fee": float(bk.taker[0]), "depth": 200, "max_lots": wr.MAX_LOTS,
            "ladders": ladders_for(c, fri, sym, bk, best, fn, fm, e2_ms), "fills": FILLS, "markouts_s": [60, 900, 3600],
            "tail_ms": 3_660_000}
    out.mkdir(parents=True, exist_ok=True)
    (out / "spec.json").write_text(json.dumps(spec), encoding="utf-8")
    return spec


def run_engine(spec_path: Path, out: Path) -> subprocess.CompletedProcess:
    p = subprocess.Popen([str(BIN), "--spec", str(spec_path), "--out", str(out)], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    qd.no_throttle(p)
    so, se = p.communicate()
    return subprocess.CompletedProcess(p.args, p.returncode, so, se)


def run_one(c: rr.Ctx, sym: str, fri: date, best, fn, fm) -> dict:
    out = QRUNS / fri.isoformat() / sym
    if (out / "summary.json").is_file():
        return {"sym": sym, "fri": str(fri), "status": "exists"}
    t0 = time.time()
    days = [fri + timedelta(days=1), fri + timedelta(days=2)]
    zips = [qd.download(qd.OB_URL.format(s=sym, d=d.isoformat()), RAW / f"{d.isoformat()}_{sym}_ob200.data.zip") for d in days]
    trades = RAW / f"{sym}_{fri.isoformat()}_trades.csv.gz"
    n_tr = qd.write_trades(sym, fri, trades)
    spec = build_spec(c, sym, fri, zips, trades, out, best, fn, fm)
    if spec is None:
        return {"sym": sym, "fri": str(fri), "status": "no book"}
    r = run_engine(out / "spec.json", out)
    if r.returncode != 0:
        log(f"FAIL {sym} {fri}: {r.stderr[-2000:]}")
        return {"sym": sym, "fri": str(fri), "status": "fail", "err": r.stderr[-500:]}
    for p in [*zips, trades]:
        p.unlink(missing_ok=True)
    msg = {"sym": sym, "fri": str(fri), "status": "ok", "secs": round(time.time() - t0, 1), "trades": n_tr, "out": r.stdout.strip()}
    log(json.dumps(msg))
    return msg


def run_all(workers: int = 1, only: list[str] | None = None) -> None:
    c = rr.Ctx()
    best, fn, fm, _ = rr.load_sel()
    todo = qd.jobs()
    if only:
        keep = {tuple(x.split(":")) for x in only}
        todo = [(s, f) for s, f in todo if (s, f.isoformat()) in keep]
    print(f"{len(todo)} symbol-weekends", flush=True)
    with cf.ThreadPoolExecutor(workers) as ex:
        futs = {ex.submit(run_one, c, s, f, best, fn, fm): (s, f) for s, f in todo}
        for i, fu in enumerate(cf.as_completed(futs)):
            s, f = futs[fu]
            try:
                r = fu.result()
            except Exception as e:  # noqa: BLE001
                r = {"sym": s, "fri": str(f), "status": f"error {e!r}"}
                log(json.dumps(r))
            if i % 20 == 0 or r.get("status") not in ("ok", "exists"):
                print(i, r, flush=True)


def collect(root: Path = QRUNS, segment_of=ws.segment) -> pd.DataFrame:
    u = ws.universe().set_index("symbol")
    rows = []
    for f in sorted(root.glob("*/*/summary.json")):
        fri = date.fromisoformat(f.parent.parent.name)
        s = json.loads(f.read_text(encoding="utf-8"))
        sym = s["symbol"]
        for q in s["quoters"]:
            cell, ex = q["strat"].split("|")
            rows.append({"fri": fri, "segment": segment_of(fri), "symbol": sym, "aclass": u.aclass.get(sym, ""), "cell": cell,
                         "exit": ex, "fill": q["fill"], "net": q["net"], "fees": q["fees"], "exit_cost": q["exit_cost"],
                         "fills": q["fills"], "buys": q["buys"], "sells": q["sells"], "exit_pos": q["exit_pos_lots"],
                         "max_dd": q["max_dd"], "mean_abs_lots": q["mean_abs_lots"],
                         "fills_queue": q["funnel"]["fills_queue"], "fills_through": q["funnel"]["fills_through"],
                         "fills_cross": q["funnel"]["fills_cross"]})
    df = pd.DataFrame(rows)
    return df


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "collect"])
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args(argv)
    if a.cmd == "run":
        RAW.mkdir(parents=True, exist_ok=True)
        run_all(a.workers, a.only)
    else:
        df = collect()
        df.to_parquet(OUT / "q_rows.parquet", index=False)
        print(len(df), df.groupby(["fri"]).symbol.nunique().sum())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
