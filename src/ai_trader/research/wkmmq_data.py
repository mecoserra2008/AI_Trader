"""WKMMQ data and replay driver: historical weekend books (Bybit quote-saver ob200) + the WKMMF tick tape -> `atx-wkmmq`.

    uv run python -m ai_trader.research.wkmmq_data run [--workers 2] [--only SYM:FRI ...]   (resumable)
    uv run python -m ai_trader.research.wkmmq_data bar                                     (bar baselines, same books)

Research only: public archives, no keys, no orders. SPY symbols are refused at every entry point.

Per symbol-weekend (the 16-symbol WKMMQ subset x every WKMM replay Friday with a D book):
  1. download the Saturday and Sunday UTC ob200 archives (quote-saver.bycsi.com) to data/raw/wkmmq/ (deleted after use);
  2. infer the book grid from the first snapshot (price / size decimals) and the smallest level spacing (historical tick);
  3. write the tape (data/research/wkmmf/ticks/<SYM>/<fri>.parquet -> public-archive CSV) for Fri 19:00 .. Mon 14:40 UTC;
  4. write spec.json (W_q clock, sigma_W, lot, fees, D's calibrated depths, the Hurst gate rows, strategies x fill models)
     and ctx.npz (the WKMM 1 m grid closes and H_local of the symbol-weekend) in data/research/wkmmq/runs/<fri>/<SYM>/;
  5. run data/research/wkmmq/bin/atx-wkmmq.exe (crates/at-wkmmq) -> summary.json, fills.csv.gz; delete the raw files.
The bar baseline re-runs the frozen WKMM / WKMMF bar simulators on single-symbol books of the same symbol-weekends.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import gzip
import json
import subprocess
import threading
import time
import zipfile
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from ai_trader.research import wkmm_hurst as wh
from ai_trader.research import wkmm_replay as wr
from ai_trader.research import wkmm_study as ws
from ai_trader.research import wkmmf_sim as fsim
from ai_trader.research.wkmmq_rec import SUBSET, refuse_spy

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "data" / "research" / "wkmmq"
RAW = ROOT / "data" / "raw" / "wkmmq"
RUNS = OUT / "runs"
BIN = OUT / "bin" / "atx-wkmmq.exe"
TICKS = ROOT / "data" / "research" / "wkmmf" / "ticks"
OB_URL = "https://quote-saver.bycsi.com/orderbook/linear/{s}/{d}_{s}_ob200.data.zip"
LOG = OUT / "run.log"
H_W = 240

# Fill models: Q is primary (registered); the rest are sensitivities.
FILLS = [
    {"name": "Q", "model": "queue", "cancel": "prorata", "latency_ms": 100},
    {"name": "Qnone", "model": "queue", "cancel": "none", "latency_ms": 100},
    {"name": "Q50", "model": "queue", "cancel": "prorata", "latency_ms": 50},
    {"name": "Q200", "model": "queue", "cancel": "prorata", "latency_ms": 200},
    {"name": "TT", "model": "through", "cancel": "prorata", "latency_ms": 100},
    {"name": "TO", "model": "touch", "cancel": "prorata", "latency_ms": 100},
]
G_STAR = fsim.Grid("G*", "geom", "bp", 50.0, "roll", "none")


def strategies(kb: float, ka: float) -> list[dict]:
    base = {"skew": wr.SKEW, "spacing_bp": 50.0, "roll_min": 60, "decision_ms": 1000}
    return [
        {**base, "name": "D", "kind": "mm", "k_bid": kb, "k_ask": ka},
        {**base, "name": "DH", "kind": "mm", "k_bid": kb, "k_ask": ka, "gate": "H"},
        {**base, "name": "DM", "kind": "mm", "k_bid": kb, "k_ask": ka, "mom": True},
        {**base, "name": "G", "kind": "grid"},
        {**base, "name": "TJ", "kind": "touch"},
        {**base, "name": "TJH", "kind": "touch", "gate": "H"},
        {**base, "name": "TJM", "kind": "touch", "mom": True},
    ]


_LOCK = threading.Lock()


def log(msg: str) -> None:
    with _LOCK:
        OUT.mkdir(parents=True, exist_ok=True)
        with LOG.open("a", encoding="utf-8") as f:
            f.write(f"{pd.Timestamp.now('UTC').isoformat(timespec='seconds')} {msg}\n")


# ---------------------------------------------------------------- context (frozen WKMM inputs)

class Ctx:
    def __init__(self) -> None:
        panel = pd.read_parquet(ws.OUT / "panel.parquet")
        panel["fri"] = pd.to_datetime(panel.fri).dt.date
        self.panel = ws.with_sd_sigma(panel)
        self.li = wr.lot_info()
        self.cal = json.loads((ws.OUT / "calib.json").read_text(encoding="utf-8"))
        self.sel = json.loads((ws.OUT / "selection.json").read_text(encoding="utf-8"))
        hz = json.loads((ws.OUT / "hurst.json").read_text(encoding="utf-8"))
        self.theta = float(hz["chosen"]["theta"])
        assert int(hz["chosen"]["W"]) == H_W
        self.k = float(self.sel["k_star"])

    def book(self, fri: date, sym: str):
        return wr.build_book(fri, [sym], self.panel, self.li)


def jobs(symbols=SUBSET) -> list[tuple[str, date]]:
    rep = pd.read_parquet(ws.OUT / "replay.parquet", columns=["fri", "strat", "symbol"])
    rep = rep[(rep.strat == "D") & rep.symbol.isin(refuse_spy(symbols))]
    rep["fri"] = pd.to_datetime(rep.fri).dt.date
    return sorted({(s, f) for s, f in rep[["symbol", "fri"]].itertuples(index=False)}, key=lambda x: (x[1], x[0]))


# ---------------------------------------------------------------- raw inputs

_TLS = threading.local()


def _session() -> requests.Session:
    if not hasattr(_TLS, "s"):
        _TLS.s = requests.Session()
    return _TLS.s


def download(url: str, dest: Path) -> Path:
    if dest.is_file() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".part")
    for attempt in range(5):
        try:
            with _session().get(url, timeout=120, stream=True) as r:
                r.raise_for_status()
                with tmp.open("wb") as f:
                    for ch in r.iter_content(1 << 20):
                        f.write(ch)
            tmp.replace(dest)
            return dest
        except Exception:  # noqa: BLE001
            time.sleep(2 + 3 * attempt)
    raise RuntimeError(f"download failed: {url}")


def _decimals(s: str) -> int:
    return len(s.split(".")[1].rstrip("0")) if "." in s else 0


def book_grid(paths: list[Path]) -> dict:
    """Tick / qty step from the decimals of the first snapshot of each file; smallest adjacent level spacing (prices)."""
    pdec, qdec, gaps = 0, 0, []
    for p in paths:
        with zipfile.ZipFile(p) as z, z.open(z.namelist()[0]) as f:
            line = f.readline()
        msg = json.loads(line)
        for side in ("b", "a"):
            lv = msg["data"][side]
            pdec = max([pdec, *(_decimals(x[0]) for x in lv)])
            qdec = max([qdec, *(_decimals(x[1]) for x in lv)])
            px = sorted(float(x[0]) for x in lv)
            gaps += list(np.diff(px)) if len(px) > 1 else []
    tick = 10.0 ** -pdec
    g = np.array(gaps)
    g = g[g > tick * 0.5]
    return {"tick_size": tick, "qty_step": 10.0 ** -qdec, "min_gap": float(g.min()) if len(g) else tick}


def write_trades(sym: str, fri: date, dest: Path) -> int:
    f = TICKS / sym / f"{fri.isoformat()}.parquet"
    if not f.is_file():
        return 0
    t = pd.read_parquet(f, columns=["ts_us", "side", "qty", "price", "rpi"])
    out = pd.DataFrame({"timestamp": (t.ts_us / 1e6).map(lambda v: f"{v:.6f}"), "side": np.where(t.side > 0, "Buy", "Sell"),
                        "size": t.qty, "price": t.price, "RPI": t.rpi.astype(int)})
    dest.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(dest, "wt", encoding="utf-8", newline="") as g:
        out.to_csv(g, index=False)
    return len(out)


# ---------------------------------------------------------------- one symbol-weekend

def build_spec(c: Ctx, sym: str, fri: date, zips: list[Path], trades: Path, out: Path) -> dict | None:
    assert "SPY" not in sym.upper()
    bk = c.book(fri, sym)
    if bk is None:
        return None
    D = wr.strat_set(c.cal, c.k, bk.aclass)["D"]
    kb, ka = float(np.ravel(D.k_bid)[0]), float(np.ravel(D.k_ask)[0])
    tt = ws.weekend_times(fri, "us_stock")
    ws_ms = int(tt["ws"].value // 10**6)
    te_ms = int(tt["te"].value // 10**6)
    T = bk.C.shape[0]
    assert ws_ms + T * 60_000 == te_ms, (sym, fri, T)
    H = wh.h_local(bk.C, H_W)[:, 0]
    gate = np.nan_to_num(H >= c.theta, nan=0).astype(int)
    grid = book_grid(zips)
    qt = float(bk.tick[0])
    if grid["min_gap"] > qt * 1.5:
        log(f"{sym} {fri}: historical level spacing {grid['min_gap']} > lot_info tick {qt}; quoting on the historical tick")
        qt = float(round(grid["min_gap"] / grid["tick_size"]) * grid["tick_size"])
    spec = {
        "symbol": sym, "tick_size": grid["tick_size"], "qty_step": grid["qty_step"], "quote_tick": qt,
        "lot_qty": float(bk.lot[0]), "start_ms": ws_ms, "end_ms": te_ms,
        "book_files": [str(p) for p in zips], "trades_file": str(trades),
        "sigma": float(bk.sig[0]), "maker_fee": float(bk.maker[0]), "taker_fee": float(bk.taker[0]), "depth": 200, "max_lots": wr.MAX_LOTS,
        "gate_h": [[ws_ms + (t + 1) * 60_000, int(gate[t])] for t in range(T)],
        "strategies": strategies(kb, ka), "fills": FILLS, "markouts_s": [60, 900, 3600], "tail_ms": 3_660_000,
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "spec.json").write_text(json.dumps(spec), encoding="utf-8")
    np.savez_compressed(out / "ctx.npz", C=bk.C[:, 0], H=H, ws_ms=ws_ms, te_ms=te_ms, sig=bk.sig[0], lot=bk.lot[0], tick=qt,
                        kb=kb, ka=ka, aclass=bk.aclass[0], gate=gate, grid_tick=grid["tick_size"], qty_step=grid["qty_step"])
    return spec


def run_engine(spec_path: Path, out: Path) -> subprocess.CompletedProcess:
    """Run atx-wkmmq, opting the child out of Windows EcoQoS throttling (the governor keeps it below normal priority;
    throttled, the engine stalled for minutes on a busy machine)."""
    p = subprocess.Popen([str(BIN), "--spec", str(spec_path), "--out", str(out)], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    no_throttle(p)
    so, se = p.communicate()
    return subprocess.CompletedProcess(p.args, p.returncode, so, se)


def no_throttle(p: subprocess.Popen) -> bool:
    import sys
    if sys.platform != "win32":
        return False
    import ctypes
    import ctypes.wintypes as wt

    class PPT(ctypes.Structure):
        _fields_ = [("Version", wt.ULONG), ("ControlMask", wt.ULONG), ("StateMask", wt.ULONG)]

    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.SetProcessInformation.argtypes = [wt.HANDLE, ctypes.c_int, ctypes.c_void_p, wt.DWORD]
    k.SetProcessInformation.restype = wt.BOOL
    s = PPT(1, 0x1, 0x0)  # PROCESS_POWER_THROTTLING_CURRENT_VERSION, EXECUTION_SPEED, off
    return bool(k.SetProcessInformation(wt.HANDLE(int(p._handle)), 4, ctypes.byref(s), ctypes.sizeof(s)))


def run_one(c: Ctx, sym: str, fri: date, keep_raw: bool = False) -> dict:
    out = RUNS / fri.isoformat() / sym
    if (out / "summary.json").is_file():
        return {"sym": sym, "fri": str(fri), "status": "exists"}
    t0 = time.time()
    days = [fri + timedelta(days=1), fri + timedelta(days=2)]
    zips = [download(OB_URL.format(s=sym, d=d.isoformat()), RAW / f"{d.isoformat()}_{sym}_ob200.data.zip") for d in days]
    trades = RAW / f"{sym}_{fri.isoformat()}_trades.csv.gz"
    n_tr = write_trades(sym, fri, trades)
    spec = build_spec(c, sym, fri, zips, trades, out)
    if spec is None:
        return {"sym": sym, "fri": str(fri), "status": "no book"}
    r = run_engine(out / "spec.json", out)
    if r.returncode != 0:
        log(f"FAIL {sym} {fri}: {r.stderr[-2000:]}")
        return {"sym": sym, "fri": str(fri), "status": "fail", "err": r.stderr[-500:]}
    if not keep_raw:
        for p in [*zips, trades]:
            p.unlink(missing_ok=True)
    msg = {"sym": sym, "fri": str(fri), "status": "ok", "secs": round(time.time() - t0, 1), "trades": n_tr, "out": r.stdout.strip()}
    log(json.dumps(msg))
    return msg


def run_all(workers: int = 2, only: list[str] | None = None) -> None:
    c = Ctx()
    todo = jobs()
    if only:
        keep = {tuple(x.split(":")) for x in only}
        todo = [(s, f) for s, f in todo if (s, f.isoformat()) in keep]
    print(f"{len(todo)} symbol-weekends", flush=True)
    with cf.ThreadPoolExecutor(workers) as ex:
        futs = {ex.submit(run_one, c, s, f): (s, f) for s, f in todo}
        for i, fu in enumerate(cf.as_completed(futs)):
            s, f = futs[fu]
            try:
                r = fu.result()
            except Exception as e:  # noqa: BLE001
                r = {"sym": s, "fri": str(f), "status": f"error {e!r}"}
                log(json.dumps(r))
            if i % 10 == 0 or r.get("status") not in ("ok", "exists"):
                print(i, r, flush=True)


# ---------------------------------------------------------------- bar baselines (frozen WKMM / WKMMF simulators)

def bar_all() -> None:
    c = Ctx()
    rows, fl = [], []
    for sym, fri in jobs():
        bk = c.book(fri, sym)
        if bk is None:
            continue
        D = wr.strat_set(c.cal, c.k, bk.aclass)["D"]
        H = wh.h_local(bk.C, H_W)
        g = np.nan_to_num(H >= c.theta, nan=0).astype(bool)
        C = bk.C[:, 0]
        r15 = np.full(len(C), np.nan)
        r15[15:] = np.log(C[15:] / C[:-15])
        mb = (r15 > 0)[:, None]
        ma = (r15 < 0)[:, None]
        # wkmmf_sim.simulate_mm reproduces wkmm_replay.simulate exactly (tests/test_wkmmf.py); a gate on both sides is the
        # WKMM reduce-only Hurst gate. Its fill log carries the price and the 1 / 5 / 15 / 60 min close markouts.
        runs = {"D": fsim.simulate_mm(bk, D.k_bid, D.k_ask),
                "DH": fsim.simulate_mm(bk, D.k_bid, D.k_ask, gate_bid=g, gate_ask=g),
                "DM": fsim.simulate_mm(bk, D.k_bid, D.k_ask, gate_bid=mb, gate_ask=ma),
                "G": fsim.simulate_grid(bk, G_STAR)}
        for name, r in runs.items():
            rows.append({"fri": fri, "symbol": sym, "segment": ws.segment(fri), "aclass": bk.aclass[0], "strat": name, "fill": "BAR",
                         "net": float(r["net"][0]), "fills": float(r["fills"][0]), "buys": float(r["buys"][0]), "sells": float(r["sells"][0]),
                         "fees": float(r["fees"][0]), "exit_cost": float(r["exit_cost"][0]), "max_dd": float(r["dd"]),
                         "lot_usd": float(bk.lot[0] * C[-1])})
            for (m, _j, side, px, mk1, _mk5, mk15, mk60) in r["fill_log"]:
                fl.append({"fri": fri, "symbol": sym, "segment": ws.segment(fri), "strat": name, "m": int(m), "side": int(side),
                           "px": float(px), "mk1": mk1, "mk15": mk15, "mk60": mk60,
                           "H": H[m - 1, 0] if m >= 1 else np.nan, "r15": r15[m - 1] if m >= 1 else np.nan})
    pd.DataFrame(rows).to_parquet(OUT / "bar_rows.parquet", index=False)
    pd.DataFrame(fl).to_parquet(OUT / "bar_fills.parquet", index=False)
    print(len(rows), len(fl))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "bar", "jobs"])
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args(argv)
    if a.cmd == "jobs":
        j = jobs()
        print(len(j), sum(ws.segment(f) == "llm_in_sample" for _, f in j))
    elif a.cmd == "run":
        run_all(a.workers, a.only)
    else:
        bar_all()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
