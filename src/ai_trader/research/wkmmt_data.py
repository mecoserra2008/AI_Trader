"""WKMMT data and engine driver: tick-by-tick and queue-aware replay of WKMMR rule R* F0 (block WKMMT; research only).

    uv run python -m ai_trader.research.wkmmt_data coverage            -> data/research/wkmmt/coverage.parquet
    uv run python -m ai_trader.research.wkmmt_data run [--workers 3] [--only SYM:FRI ...] [--fwd]   (resumable)
    uv run python -m ai_trader.research.wkmmt_data du                  -> disk use of the WKMMT folders

Sources (public, no keys):
  - ob200 L2 (snapshot + 100 ms deltas, 200 levels): quote-saver.bycsi.com/orderbook/linear/<S>/<D>_<S>_ob200.data.zip,
    one file per UTC day; W_q = Fri 20:00 ET .. Sun 17:00 ET lies inside the Saturday and Sunday UTC files.
  - tick trades with the true taker side: public.bybit.com/trading/<S>/<S><D>.csv.gz (one file per UTC day).
Per symbol-weekend: the two ob200 days and the Fri..Sun tick days are downloaded to data/raw/wkmmt/, the tape is cut to
[W_q start - 60 min, T_e + 65 min) and kept as a compact parquet (data/research/wkmmt/events/<fri>/<S>.trades.parquet;
the WKMMF tick parquet is reused where it exists), the spec is written, `atx-wkmmt` (crates/at-wkmmt) runs every engine
variant in one pass and also writes a 1-minute L1/L2 summary (l1m.csv.gz), and the raw archives are deleted.

Inputs are WKMMR's, unchanged: P_ref, sigma_W (median of the previous <= 4 weekends), lot, fees and the quote tick come from
wkmm_replay.build_book / lot_info (historical level spacing when wider, the WKMMQ rule); R* = D 32 sigma, L 1, m 1, F0.
SPY symbols are refused at every entry point.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import gzip
import json
import os
import re
import subprocess
import threading
import time
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from ai_trader.research import wkmm_replay as wr
from ai_trader.research import wkmm_study as ws
from ai_trader.research import wkmmq_data as qd

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "data" / "research" / "wkmmt"
RAW = ROOT / "data" / "raw" / "wkmmt"
RUNS = OUT / "runs"
EVENTS = OUT / "events"
BIN = OUT / "bin" / "atx-wkmmt.exe"
TICKS_F = ROOT / "data" / "research" / "wkmmf" / "ticks"
REP = ROOT / "data" / "research" / "wkmmr" / "rep.parquet"
OB_URL = qd.OB_URL
TR_URL = "https://public.bybit.com/trading/{s}/{s}{d}.csv.gz"
TR_DIR = "https://public.bybit.com/trading/{s}/"
FWD_SINCE = date(2026, 12, 11)
R_STAR = {"d": 32.0, "l": 1, "m": 1}
MARKOUTS_S = [60, 300, 900, 3600]
PRE_MS = 3_600_000
POST_MS = 3_900_000

# Engine variants (registered in WKMMT.yaml): fill model x order latency x decision clock.
#   TT = strictly through (a print at least one quote tick through our price), TO = a print at our price (taker side
#   hitting us) or through, Q = at-wkmmq queue model (join behind the displayed size, prints at our price eat the queue
#   ahead first, cancels ahead pro rata, prints through / crossing orders fill us).
#   clock 60000 = WKMMR's decision clock (1 m boundaries, clamp from the last 1 m close); 1000 = re-quote every second
#   from the last print (sensitivity).
VARIANTS = [
    {"name": f"{m}_{lat}_{clk}", "model": mod, "cancel": "prorata", "latency_ms": lat_ms, "clock_ms": clk_ms}
    for (m, mod) in (("TT", "through"), ("TO", "touch"), ("Q", "queue"))
    for (lat, lat_ms) in (("250", 250), ("1s", 1000))
    for (clk, clk_ms) in (("1m", 60_000), ("1s", 1000))
]
_LOCK = threading.Lock()


def refuse_spy(syms) -> list[str]:
    out = [s for s in syms if "SPY" not in s.upper()]
    assert len(out) == len(list(syms)), "SPY symbols are refused"
    return out


def log(msg: str, name: str = "run.log") -> None:
    with _LOCK:
        OUT.mkdir(parents=True, exist_ok=True)
        with (OUT / name).open("a", encoding="utf-8") as f:
            f.write(f"{pd.Timestamp.now('UTC').isoformat(timespec='seconds')} {msg}\n")


# ---------------------------------------------------------------- jobs and coverage

def hist_jobs() -> pd.DataFrame:
    """Every WKMMR R* F0 symbol-weekend of the U97 bar replay (37 weekends): fri, symbol, aclass, segment."""
    rep = pd.read_parquet(REP, columns=["fri", "strat", "cell", "symbol", "aclass", "segment"])
    rep = rep[(rep.strat == "R_D32_L1_m1") & (rep.cell == "F0")].drop(columns=["strat", "cell"])
    rep["fri"] = pd.to_datetime(rep.fri).dt.date
    refuse_spy(rep.symbol.unique())
    return rep.sort_values(["fri", "symbol"]).reset_index(drop=True)


def fwd_jobs(fri: date) -> pd.DataFrame:
    u = ws.universe().set_index("symbol")
    syms = refuse_spy(sorted(hist_jobs().symbol.unique()))
    return pd.DataFrame({"fri": fri, "symbol": syms, "aclass": [u.aclass[s] for s in syms], "segment": "forward"})


_TLS = threading.local()


def _session() -> requests.Session:
    if not hasattr(_TLS, "s"):
        _TLS.s = requests.Session()
    return _TLS.s


def _head(url: str) -> int:
    for attempt in range(4):
        try:
            r = _session().head(url, timeout=30)
            if r.status_code == 404 or r.status_code == 403:
                return 0
            r.raise_for_status()
            return int(r.headers.get("Content-Length", 0))
        except Exception:  # noqa: BLE001
            time.sleep(1 + 2 * attempt)
    return -1


def tick_days(sym: str) -> dict[str, int]:
    """Day -> 1 for every daily file in the public trade archive of `sym` (directory listing)."""
    assert "SPY" not in sym.upper()
    for attempt in range(4):
        try:
            r = _session().get(TR_DIR.format(s=sym), timeout=60)
            if r.status_code == 404:
                return {}
            r.raise_for_status()
            return {d: 1 for d in re.findall(rf"{sym}(\d{{4}}-\d{{2}}-\d{{2}})\.csv\.gz", r.text)}
        except Exception:  # noqa: BLE001
            time.sleep(1 + 2 * attempt)
    return {}


def coverage(workers: int = 16, fwd: tuple[date, ...] = (FWD_SINCE,)) -> pd.DataFrame:
    jobs = pd.concat([hist_jobs(), *[fwd_jobs(f) for f in fwd]], ignore_index=True)
    syms = sorted(jobs.symbol.unique())
    with cf.ThreadPoolExecutor(workers) as ex:
        td = dict(zip(syms, ex.map(tick_days, syms)))
    keys = [(s, f + timedelta(days=k)) for s, f in jobs[["symbol", "fri"]].itertuples(index=False) for k in (1, 2)]
    keys = sorted(set(keys))
    with cf.ThreadPoolExecutor(workers) as ex:
        sz = dict(zip(keys, ex.map(lambda k: _head(OB_URL.format(s=k[0], d=k[1].isoformat())), keys)))
    rows = []
    for r in jobs.itertuples(index=False):
        sat, sun = r.fri + timedelta(days=1), r.fri + timedelta(days=2)
        ob = [sz[(r.symbol, sat)], sz[(r.symbol, sun)]]
        tk = [td[r.symbol].get(d.isoformat(), 0) for d in (r.fri, sat, sun)]
        local = (TICKS_F / r.symbol / f"{r.fri.isoformat()}.parquet").is_file()
        rows.append({"fri": r.fri, "symbol": r.symbol, "aclass": r.aclass, "segment": r.segment,
                     "ob_sat_bytes": ob[0], "ob_sun_bytes": ob[1], "ob_ok": bool(ob[0] > 0 and ob[1] > 0),
                     "tick_fri": tk[0], "tick_sat": tk[1], "tick_sun": tk[2], "tick_local": local,
                     "tick_ok": bool(local or (tk[1] and tk[2]))})
    df = pd.DataFrame(rows)
    df["both"] = df.ob_ok & df.tick_ok
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT / "coverage.parquet", index=False)
    return df


def coverage_summary(df: pd.DataFrame) -> dict:
    out = {}
    for seg, g in df.groupby("segment"):
        out[seg] = {"sym_wk": len(g), "tick": int(g.tick_ok.sum()), "l2": int(g.ob_ok.sum()), "both": int(g.both.sum()),
                    "symbols_both": int(g[g.both].symbol.nunique()),
                    "gb_l2_zipped": round(float((g.ob_sat_bytes.clip(lower=0) + g.ob_sun_bytes.clip(lower=0))[g.both].sum()) / 1e9, 2)}
    by = df[df.segment != "forward"].groupby("aclass").agg(sym=("symbol", "nunique"), sym_wk=("symbol", "size"),
                                                          both=("both", "sum"), tick=("tick_ok", "sum"), l2=("ob_ok", "sum"))
    out["by_class"] = by.reset_index().to_dict("records")
    return out


# ---------------------------------------------------------------- disk use

def du() -> dict:
    def sz(p: Path) -> float:
        return sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) / 1e9 if p.exists() else 0.0
    return {"wkmmt_gb": round(sz(OUT), 3), "raw_gb": round(sz(RAW), 3)}


def raw_gb() -> float:
    tot = 0
    for f in RAW.glob("*") if RAW.exists() else []:
        try:
            tot += f.stat().st_size
        except OSError:  # deleted by a finishing worker while scanning
            pass
    return tot / 1e9


# ---------------------------------------------------------------- inputs (WKMMR's, unchanged)

class Ctx:
    """The frozen WKMM panel and lot table (exactly what wkmmr_run.Ctx feeds wkmm_replay.build_book)."""

    def __init__(self) -> None:
        panel = pd.read_parquet(ws.OUT / "panel.parquet")
        panel["fri"] = pd.to_datetime(panel.fri).dt.date
        self.panel = ws.with_sd_sigma(panel)
        self.li = wr.lot_info()
        self._fwd: dict = {}

    def book(self, fri: date, sym: str):
        assert "SPY" not in sym.upper()
        if fri >= FWD_SINCE:
            return fwd_book(self, fri, sym)
        return wr.build_book(fri, [sym], self.panel, self.li)


def sub_book(bk, j: int):
    """Column j of a multi-symbol wkmm_replay.Book as a one-symbol Book."""
    s = slice(j, j + 1)
    return wr.Book([bk.syms[j]], bk.t, bk.O[:, s], bk.H[:, s], bk.L[:, s], bk.C[:, s], bk.sig[s], bk.p_ref[s], bk.lot[s],
                   bk.tick[s], bk.half_spread[s], bk.maker[s], bk.taker[s], [bk.aclass[j]], d_t1=bk.d_t1[s], t1_idx=bk.t1_idx)


def fwd_book(c: Ctx, fri: date, sym: str):
    """Forward weekend: WKMMR's forward book (wkmmr_forward.build on the forward klines), one column."""
    from ai_trader.research import wkmmr_forward as wf
    if fri not in c._fwd:
        st: dict = {}
        for f in sorted(p for p in (wf.FWD / "k1m").glob("*") if p.is_dir()):
            d = date.fromisoformat(f.name)
            if d < fri:
                wf.build(d, st)
        c._fwd[fri] = wf.build(fri, st)[0]
    bk = c._fwd[fri]
    if bk is None or sym not in bk.syms:
        return None
    return sub_book(bk, bk.syms.index(sym))


def times_ms(fri: date) -> tuple[int, int]:
    tt = ws.weekend_times(fri, "us_stock")
    return int(tt["ws"].value // 10**6), int(tt["te"].value // 10**6)


# ---------------------------------------------------------------- tape

def tape(sym: str, fri: date) -> pd.DataFrame:
    """Compact tape of one symbol-weekend, [W_q start - 60 min, T_e + 65 min): ts_us, side (+1 buy taker), qty, price,
    usd, rpi. Cached in events/<fri>/<sym>.trades.parquet; the WKMMF tick parquet is reused where it exists."""
    assert "SPY" not in sym.upper()
    f = EVENTS / fri.isoformat() / f"{sym}.trades.parquet"
    if f.is_file():
        return pd.read_parquet(f)
    ws_ms, te_ms = times_ms(fri)
    lo, hi = (ws_ms - PRE_MS) / 1e3, (te_ms + POST_MS) / 1e3
    src = TICKS_F / sym / f"{fri.isoformat()}.parquet"
    if src.is_file():
        df = pd.read_parquet(src)
        df = df[(df.ts_us >= lo * 1e6) & (df.ts_us < hi * 1e6)]
    else:
        from ai_trader.research import wkmmf_ticks as ft
        parts = []
        for k in range(3):
            d = fri + timedelta(days=k)
            if pd.Timestamp(d.isoformat(), tz="UTC").value / 1e9 + 86400 <= lo:
                continue
            x = ft._fetch_day(sym, d, lo, hi)
            if x is not None and len(x):
                parts.append(x)
        if not parts:
            return pd.DataFrame(columns=["ts_us", "side", "qty", "price", "usd", "rpi"])
        df = pd.concat(parts, ignore_index=True).sort_values("ts_us", kind="stable")
    df = df.reset_index(drop=True)
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_suffix(".tmp")
    df.to_parquet(tmp, index=False, compression="zstd")
    tmp.replace(f)
    return df


def tape_csv(df: pd.DataFrame, dest: Path) -> int:
    """The tape in the public-archive CSV format that at_wkmmq::market::read_trades reads."""
    out = pd.DataFrame({"timestamp": (df.ts_us.to_numpy() / 1e6), "side": np.where(df.side.to_numpy() > 0, "Buy", "Sell"),
                        "size": df.qty.to_numpy(), "price": df.price.to_numpy(), "RPI": df.rpi.to_numpy().astype(int)})
    dest.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(dest, "wt", encoding="utf-8", newline="") as g:
        out.to_csv(g, index=False, float_format="%.6f")
    return len(out)


# ---------------------------------------------------------------- one symbol-weekend

_SCALE: dict | None = None


def price_scale(sym: str, fri: date) -> float:
    """As-traded / kline price ratio k for the symbol-weekends where WKMM's 1 m klines are corporate-action adjusted
    (found by WKMMT: SNDK x8, SNXX x1/8, SOXX x3 on 59 weekends; data/research/wkmmt/scale_check.parquet = the median
    window mid of the real book / P_ref). The tick engine needs the as-traded P_ref (P_ref x k); its USD P&L is divided
    by k in wkmmt_eval.collect, i.e. expressed at the bar engine's notional. 1.0 everywhere else."""
    global _SCALE
    if _SCALE is None:
        f = OUT / "scale_check.parquet"
        _SCALE = {}
        if f.is_file():
            df = pd.read_parquet(f)
            for r in df.itertuples(index=False):
                x = r.r_tape
                if np.isfinite(x) and (x > 1.5 or x < 1 / 1.5):
                    _SCALE[(r.sym, r.fri)] = float(round(x)) if x > 1 else 1.0 / round(1.0 / x)
    return _SCALE.get((sym, fri.isoformat()), 1.0)


def build_spec(bk, sym: str, fri: date, zips: list[Path], trades: Path, trace: dict | None = None) -> dict:
    ws_ms, te_ms = times_ms(fri)
    k = price_scale(sym, fri)
    assert ws_ms + bk.C.shape[0] * 60_000 == te_ms
    grid = qd.book_grid(zips)
    qt = float(bk.tick[0])
    if grid["min_gap"] > qt * 1.5:
        qt = float(round(grid["min_gap"] / grid["tick_size"]) * grid["tick_size"])
    return {"symbol": sym, "tick_size": grid["tick_size"], "qty_step": grid["qty_step"], "quote_tick": qt,
            "lot_qty": float(bk.lot[0]), "start_ms": ws_ms, "end_ms": te_ms, "book_files": [str(p) for p in zips],
            "trades_file": str(trades), "p_ref": float(bk.p_ref[0]) * k, "sigma": float(bk.sig[0]),
            "maker_fee": float(bk.maker[0]), "taker_fee": float(bk.taker[0]), "depth": 200, "max_lots": wr.MAX_LOTS,
            **R_STAR, "variants": VARIANTS, "markouts_s": MARKOUTS_S, "tail_ms": POST_MS, "l1m": True, "trace": trace,
            "_meta": {"fri": fri.isoformat(), "aclass": bk.aclass[0], "half_spread": float(bk.half_spread[0]),
                      "lot_tick": float(bk.tick[0]), "grid": grid, "p_scale": k,
                      "p_ref_panel": float(bk.p_ref[0])}}


def run_engine(spec_path: Path, out: Path) -> subprocess.CompletedProcess:
    p = subprocess.Popen([str(BIN), "--spec", str(spec_path), "--out", str(out)], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    qd.no_throttle(p)
    so, se = p.communicate()
    return subprocess.CompletedProcess(p.args, p.returncode, so, se)


def run_one(c: Ctx, sym: str, fri: date, trace: dict | None = None, out: Path | None = None, keep_raw: bool = False) -> dict:
    assert "SPY" not in sym.upper()
    out = out or RUNS / fri.isoformat() / sym
    if (out / "summary.json").is_file():
        return {"sym": sym, "fri": str(fri), "status": "exists"}
    out.mkdir(parents=True, exist_ok=True)
    try:  # one runner per symbol-weekend, also across concurrent driver processes
        fd = os.open(out / ".claim", os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.close(fd)
    except FileExistsError:
        return {"sym": sym, "fri": str(fri), "status": "claimed"}
    try:
        return _run_one(c, sym, fri, trace, out, keep_raw)
    finally:
        if not (out / "summary.json").is_file():
            (out / ".claim").unlink(missing_ok=True)


def _run_one(c: Ctx, sym: str, fri: date, trace: dict | None, out: Path, keep_raw: bool) -> dict:
    t0 = time.time()
    bk = c.book(fri, sym)
    if bk is None:
        return {"sym": sym, "fri": str(fri), "status": "no book"}
    days = [fri + timedelta(days=1), fri + timedelta(days=2)]
    zips = [qd.download(OB_URL.format(s=sym, d=d.isoformat()), RAW / f"{d.isoformat()}_{sym}_ob200.data.zip") for d in days]
    t_dl = time.time() - t0
    df = tape(sym, fri)
    trades = RAW / f"{sym}_{fri.isoformat()}_trades.csv.gz"
    n_tr = tape_csv(df, trades)
    del df
    spec = build_spec(bk, sym, fri, zips, trades, trace)
    out.mkdir(parents=True, exist_ok=True)
    (out / "spec.json").write_text(json.dumps(spec), encoding="utf-8")
    r = run_engine(out / "spec.json", out)
    if r.returncode != 0:
        log(f"FAIL {sym} {fri}: {r.stderr[-2000:]}")
        return {"sym": sym, "fri": str(fri), "status": "fail", "err": r.stderr[-500:]}
    if not keep_raw:
        for p in [*zips, trades]:
            p.unlink(missing_ok=True)
    msg = {"sym": sym, "fri": str(fri), "status": "ok", "secs": round(time.time() - t0, 1), "dl_secs": round(t_dl, 1),
           "trades": n_tr, "out": r.stdout.strip()}
    log(json.dumps(msg))
    return msg


def todo_jobs(fwd: bool = False) -> list[tuple[str, date]]:
    cov = pd.read_parquet(OUT / "coverage.parquet")
    cov["fri"] = pd.to_datetime(cov.fri).dt.date
    cov = cov[cov.both & ((cov.segment == "forward") if fwd else (cov.segment != "forward"))]
    return sorted(((s, f) for s, f in cov[["symbol", "fri"]].itertuples(index=False)), key=lambda x: (x[1], x[0]))


def run_all(workers: int = 3, only: list[str] | None = None, fwd: bool = False, max_raw_gb: float = 6.0) -> None:
    c = Ctx()
    todo = todo_jobs(fwd)
    if only:
        keep = {tuple(x.split(":")) for x in only}
        todo = [(s, f) for s, f in todo if (s, f.isoformat()) in keep]
    todo = [(s, f) for s, f in todo if not (RUNS / f.isoformat() / s / "summary.json").is_file()]
    print(f"{len(todo)} symbol-weekends to run", flush=True)
    if fwd and todo:
        c.book(todo[0][1], todo[0][0])  # build the forward book once, outside the threads
    it = iter(todo)
    futs: dict = {}
    done = 0
    with cf.ThreadPoolExecutor(workers) as ex:
        def submit_next() -> None:
            nxt = next(it, None)
            if nxt is None:
                return
            while raw_gb() > max_raw_gb:
                time.sleep(5)
            futs[ex.submit(run_one, c, nxt[0], nxt[1])] = nxt

        for _ in range(workers):
            submit_next()
        while futs:
            fin, _ = cf.wait(list(futs), return_when=cf.FIRST_COMPLETED)
            for fu in fin:
                s, f = futs.pop(fu)
                try:
                    r = fu.result()
                except Exception as e:  # noqa: BLE001
                    r = {"sym": s, "fri": str(f), "status": f"error {e!r}"}
                    log(json.dumps(r))
                done += 1
                if done % 25 == 0 or r.get("status") not in ("ok", "exists"):
                    print(done, r, f"raw {raw_gb():.2f} GB", flush=True)
                submit_next()


# ---------------------------------------------------------------- CLI

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["coverage", "run", "du"])
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--fwd", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd == "coverage":
        df = coverage()
        print(json.dumps(coverage_summary(df), indent=1, default=str))
    elif a.cmd == "du":
        print(du())
    else:
        RAW.mkdir(parents=True, exist_ok=True)
        run_all(a.workers, a.only, a.fwd)
        print("done", du())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
