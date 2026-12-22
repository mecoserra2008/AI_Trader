"""BOOKX forward marker: paper marks of the frozen BOOKX books (H-BOOKX-F1, H-BOOKX-F2), point in time. Research only.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/ops/governor.py run --mb 700 --slots light --threads 1 --name bookx_fwd -- \
        .venv/Scripts/python.exe -W ignore -m ai_trader.research.bookx.forward cycle
    .venv/Scripts/python.exe -m ai_trader.research.bookx.forward status
    .venv/Scripts/python.exe -m ai_trader.research.bookx.forward reconcile     # run ONCE before any forward data (done 2026-12-22)

No orders, no keys, no account or private endpoints; public data only (yfinance daily bars, the lake's Bybit public bars,
the CARRY-F paper runner's own log). No persistent process: `cycle` is idempotent and is meant to be called once a day
after 23:30 UTC by the desk loop (the command is in the module docstring of the BOOKX report).

What a cycle does
-----------------
1. For every PRODUCIBLE family (frozen in forward/producible.json by `reconcile`, before any forward data), re-run the
   parent producer's code point in time in a child process (one at a time, inside the caller's governor job):
     TRENDSR-FUT  trendsr engine V0 (+ class / per-instrument P&L / prior NAV) and V11, on the TRENDSR forward raw cache
                  (refreshed by the trendsr_fwd loop; refreshed here if older than 20 h);
     TRENDSR-ETF  trendsr engine E1 (+ classes) on 40 ETFs; XTA-ETF  xta spec A E1 base on USO / GLD / EWZ / DBC
                  (both read a BOOKX copy of the 40-ETF yfinance cache, refreshed with period=max each cycle);
     XTA-CRYPTO   xta.run_crypto (deployed spec A, lake bars) with its output redirected to forward/work;
     WS16-SPEC    compare_build.spec_symbol re-walk for the 23 perps (spec A per symbol, pooled spec A / B) into forward/work;
     CARRY        the CARRY-F paper runner's own daily log (data/research/carry/forward/daily.parquet), which IS the frozen
                  cell grid1_P_HAR_zero (data/models/carry/carry_f_v1.json h1_cell).
2. For each producible stream, store the latest recomputed series and append ONE row per new complete day to
   forward/marks.jsonl: {sid, day, cum, first, ...}: cum = sum of the latest recomputed daily net returns over
   [FORWARD_START, day]; first = that day's value as first seen. The point-in-time daily return of day d is
   cum(d) - cum(previous recorded day): later revisions of earlier days (trade MTM re-attributed at exit, data revisions)
   are booked on the day they are first known, never back-dated. Missed cycles lump into the next recorded day (flagged).

Weights (declared 2026-12-22 before any forward data; registration H-BOOKX-F2 block and diary):
  F1 = the frozen selection (frozen_book.json) restricted to producible streams, ERF weights recomputed on that subset
       (equal per remaining family, equal within family); each stream vol-scaled ex ante exactly as in BOOKX; book vol
       target 10 % (trailing 60 d, cap 4) over the backtest stream history followed by the point-in-time forward marks.
  F2 = HRP on the same producible subset, reselected (R15, dropping only) and re-weighted at 2026-12-23, 2027-01-01 and
       2027-04-01 from weekly vol-scaled returns of the trailing 156 weeks (backtest history + forward marks before tau).
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from ai_trader.research.bookx import streams as ST

FWD = ST.OUT / "forward"
WORK = FWD / "work"
LATEST = FWD / "latest"
RAW_X = FWD / "raw_xta"
MARKS = FWD / "marks.jsonl"
CYCLES = FWD / "cycles.jsonl"
PROD = FWD / "producible.json"
FROZEN = FWD / "frozen_book.json"
FORWARD_START = pd.Timestamp("2026-12-23")
READ_DAY = pd.Timestamp("2027-06-22")
F2_TAUS = [pd.Timestamp("2026-12-23"), pd.Timestamp("2027-01-01"), pd.Timestamp("2027-04-01")]
XTA_ETF = ("USO", "GLD", "EWZ", "DBC")
FAMILIES = ("TRENDSR-FUT", "TRENDSR-ETF", "XTA-ETF", "XTA-CRYPTO", "WS16-SPEC", "CARRY")
TRADFI = {"TRENDSR-FUT", "TRENDSR-ETF", "XTA-ETF"}
RECON_DAYS = 120
RECON_MIN_CORR = 0.90


def frozen() -> dict:
    return json.loads(FROZEN.read_text(encoding="utf-8"))


def family_of(sid: str) -> str:
    m = json.loads((ST.OUT / "manifest.json").read_text(encoding="utf-8"))["streams"]
    return {x["sid"]: x["family"] for x in m}[sid]


# ====================================================================== adapters (each returns {sid: daily pd.Series})
def _refresh_xta_raw() -> dict:
    """period=max yfinance daily bars (auto-adjusted, as XTA) for the 40 ETFs + ^IRX into forward/raw_xta."""
    import yfinance as yf

    from ai_trader.research import xta as X

    RAW_X.mkdir(parents=True, exist_ok=True)
    info = {}
    for tk in list(X.CLASS_OF) + ["^IRX"]:
        assert tk not in ST.FORBIDDEN
        h = pd.DataFrame()
        for _ in range(3):
            try:
                h = yf.Ticker(tk).history(period="max", interval="1d", auto_adjust=tk != "^IRX", actions=False)
                break
            except Exception:  # noqa: BLE001
                time.sleep(3)
        dst = RAW_X / f"{X._fname(tk)}.parquet"
        if h.empty:
            info[tk] = "no data"
            if not dst.exists():                                          # fall back to the frozen XTA cache
                (X.RAW / f"{X._fname(tk)}.parquet").exists() and dst.write_bytes((X.RAW / f"{X._fname(tk)}.parquet").read_bytes())
            continue
        h = h.reset_index()
        d = pd.DataFrame({"date": pd.to_datetime(h["Date"]).dt.tz_localize(None).dt.normalize(), "open": h["Open"].astype(float),
                          "high": h["High"].astype(float), "low": h["Low"].astype(float), "close": h["Close"].astype(float),
                          "volume": h["Volume"].astype(float)})
        d = d[d.close > 0].drop_duplicates("date", keep="last").sort_values("date")
        d["fetched_ts"] = pd.Timestamp.now(tz="UTC")
        d.to_parquet(dst, index=False)
        info[tk] = str(d.date.iloc[-1].date())
    return info


def _trendsr_raw(refresh_if_older_h: float = 20.0) -> None:
    from ai_trader.research.trendsr import data as D
    from ai_trader.research.trendsr import forward as TF

    p = TF.FRAW
    newest = max((f.stat().st_mtime for f in p.glob("*.parquet")), default=0.0) if p.exists() else 0.0
    if time.time() - newest > refresh_if_older_h * 3600:
        TF.refresh()
    TF._use_forward_raw()
    orig = D.raw_path

    def raw_path(tk: str):                                                # ETFs: the BOOKX refreshed copy first
        q = RAW_X / D._fname(tk)
        return q if (q.exists() and tk in D.ETF_CLASS) else orig(tk)

    D.raw_path = raw_path


def a_trendsr_fut() -> dict[str, pd.Series]:
    import gc

    from ai_trader.research.trendsr import data as D
    from ai_trader.research.trendsr import engine as E
    from ai_trader.research.trendsr import run as R

    _trendsr_raw()
    rf, fx = D.irx(), R.fx_dict()
    fr, meta0 = R.futures_frames("cal", "FS")
    meta = R.set_costs(meta0, "base")
    out = {}
    _, s = R.run_book(fr, meta, E.Cfg(), fx, rf, tag="V0 fwd")
    out["TRENDSR|FUT|V0"] = R.series(s)
    for c, v in R.class_streams(s, meta).items():
        out[f"TRENDSR|FUT|cls|{c}"] = v
    nav = pd.Series(s["nav"], index=s["dates"]).shift(1)
    ip = pd.DataFrame(s["inst_pnl"], index=s["dates"], columns=s["names"])
    for c in ip.columns:
        out[f"TRENDSR|FUT|inst|{c}"] = (ip[c] / nav).iloc[s["t0"]:]
    del s
    gc.collect()
    _, s = R.run_book(fr, meta, E.Cfg(sleeves=("trend",)), fx, rf, tag="V11 fwd")
    out["TRENDSR|FUT|V11_trendonly"] = R.series(s)
    return out


def a_trendsr_etf() -> dict[str, pd.Series]:
    from ai_trader.research.trendsr import data as D
    from ai_trader.research.trendsr import engine as E
    from ai_trader.research.trendsr import run as R

    _refresh_xta_raw()
    _trendsr_raw()
    rf = D.irx()
    frames, meta = {}, {}
    tiers = {t: bp for bp, ts in D.ETF_TIERS.items() for t in ts}
    for tk, cls in D.ETF_CLASS.items():                                   # == trendsr.run.run_etf (no file writes)
        f = D.etf_frame(tk)
        if f is None:
            continue
        bp = tiers[tk] * 1e-4
        f["cost"] = np.where(f.index < pd.Timestamp("2010-01-01"), 2 * bp, bp)
        rfd = rf.reindex(f.index, method="ffill").fillna(0.0)
        cal = np.r_[0, (f.index[1:] - f.index[:-1]).days]
        f["fin"] = (rfd / 360.0 * cal).to_numpy()
        f["short_fee"] = 0.005 / 360.0 * cal
        frames[tk], meta[tk] = f, {"mult": 1.0, "ccy": "USD", "cls": cls, "cost_side": (0.0, 0.0)}
    _, s = R.run_book(frames, meta, E.Cfg(integer=False), rf=rf, tag="ETF E1 fwd")
    out = {"TRENDSR|ETF|E1": R.series(s)}
    for c, v in R.class_streams(s, meta).items():
        out[f"TRENDSR|ETF|cls|{c}"] = v
    return out


def a_xta_etf() -> dict[str, pd.Series]:
    import polars as pl

    from ai_trader.research import xta as X

    if not any(RAW_X.glob("*.parquet")):
        _refresh_xta_raw()
    X.RAW = RAW_X
    ir = X.irx()
    out = {}
    for tk in XTA_ETF:                                                    # == xta.run_tradfi, E1 base only
        f = X.etf_frame(tk)
        s = X.zoo_signal(f, 1)
        sig = f["sigma_risk_next"].cast(pl.Float64).fill_null(float("nan")).to_numpy()
        w = X.walk_next_open(f["open"].to_numpy(), f["high"].to_numpy(), f["low"].to_numpy(), s, sig)
        _, daily = X.trade_rows(f, w, sym=tk, cls=X.CLASS_OF[tk], kind="base", cost_fn=X.e1_cost_fn(f, tk),
                                fin_fn=X.e1_fin_fn(f, "irx", irx_ser=ir))
        ser = pd.Series(daily, dtype=float)
        ser.index = [ST._i2d(i) for i in ser.index]
        out[f"XTA|E1|{tk}"] = ser.sort_index()
    return out


def _today0() -> datetime:
    return datetime.now(UTC).replace(hour=0, minute=0, second=0, microsecond=0)


def a_xta_crypto() -> dict[str, pd.Series]:
    from ai_trader.research import xta as X

    wd = WORK / "xta"
    wd.mkdir(parents=True, exist_ok=True)
    X.OUT = wd                                                            # never touch the study's persisted files
    X.run_crypto(as_of=_today0() + timedelta(hours=1))                   # the 00:00 close is known seconds after 00:00
    d = pd.read_parquet(wd / "daily_crypto.parquet")
    out = {}
    pooled = d.groupby("day")["r"].sum()
    pooled.index = [ST._i2d(i) for i in pooled.index]
    out["XTA|C|pooled"] = pooled.sort_index()
    for key, g in d.groupby("key"):
        s = g.set_index("day")["r"]
        s.index = [ST._i2d(i) for i in s.index]
        out[f"XTA|C|{key.split('|')[2]}"] = s.sort_index()
    return out


def a_ws16() -> dict[str, pd.Series]:
    from ai_trader.agent import trend_sleeves as T
    from ai_trader.research import compare_build as C

    wd = WORK / "specs_cache"
    wd.mkdir(parents=True, exist_ok=True)
    as_of = _today0()
    C.CACHE, C.AS_OF, C.BAR_AS_OF = wd, as_of, as_of + timedelta(hours=1)
    C.END = (as_of - timedelta(days=1)).date()
    for sym in T.UNIVERSE_L:
        C.spec_symbol(sym)
    out = {}
    sp = C.load_specs()
    for k in ("spec_a", "spec_b"):
        out[f"WS16|{k}|pooled"] = sp[k]["r"].dropna()
    for f in sorted((wd / "specs").glob("*.parquet")):
        d = pd.read_parquet(f)
        d = d[d.spec == "spec_a"]
        if d.empty:
            continue
        s = d.groupby("day")["r"].sum()
        idx = pd.RangeIndex(int(d["first_day"].min()), int(s.index.max()) + 1)
        s = s.reindex(idx).fillna(0.0)
        s.index = [ST._i2d(i) for i in s.index]
        out[f"WS16|spec_a|{d['symbol'].iloc[0]}"] = s
    return out


def a_carry() -> dict[str, pd.Series]:
    model = json.loads((ST.ROOT / "data" / "models" / "carry" / "carry_f_v1.json").read_text(encoding="utf-8"))
    assert model["h1_cell"] == "P_HAR_zero"
    d = pd.read_parquet(ST.R / "carry" / "forward" / "daily.parquet")
    return {"CARRY|grid1_P_HAR_zero": pd.Series(d["net"].to_numpy(), index=[ST._i2d(i) for i in d["day"]]).sort_index()}


ADAPTERS = {"TRENDSR-FUT": a_trendsr_fut, "TRENDSR-ETF": a_trendsr_etf, "XTA-ETF": a_xta_etf, "XTA-CRYPTO": a_xta_crypto,
            "WS16-SPEC": a_ws16, "CARRY": a_carry}


def run_family(fam: str) -> Path:
    """Child-process entry: run one adapter, keep the frozen streams of that family, write forward/latest/<fam>.parquet."""
    want = [s for s in frozen()["weights"] if family_of(s) == fam]
    res = ADAPTERS[fam]()
    rows = []
    for sid in want:
        if sid in res:
            s = res[sid].astype(float)
            s.index = pd.to_datetime(s.index).normalize()
            s = s.groupby(level=0).sum().sort_index()
            s = s[s.index >= pd.Timestamp("2025-01-01")]
            rows.append(pd.DataFrame({"sid": sid, "date": s.index, "r": s.to_numpy()}))
    LATEST.mkdir(parents=True, exist_ok=True)
    p = LATEST / f"{fam}.parquet"
    (pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=["sid", "date", "r"])).to_parquet(p, index=False)
    print(json.dumps({"family": fam, "streams": len(rows), "missing": sorted(set(want) - set(res))}), flush=True)
    return p


def _child(fam: str, timeout: int = 1500) -> dict:
    t0 = time.time()
    r = subprocess.run([sys.executable, "-W", "ignore", "-m", "ai_trader.research.bookx.forward", "family", fam],
                       capture_output=True, text=True, timeout=timeout, env=None)
    ok = r.returncode == 0 and (LATEST / f"{fam}.parquet").exists()
    return {"family": fam, "ok": ok, "secs": round(time.time() - t0), "err": (r.stderr or "")[-600:] if not ok else ""}


# ====================================================================== reconciliation (before any forward data)
def reconcile() -> dict:
    """Producibility rule (declared in the diary before this ran): a frozen stream is producible iff its family has an
    adapter, the adapter ran, and over the last RECON_DAYS days of overlap with the stored BOOKX stream (dates <= 2026-12-22)
    the recomputed series has correlation >= 0.90 with the stored one (>= 20 non-zero days) and a std ratio in [0.8, 1.25].
    CARRY: the forward runner logs the frozen cell itself; producible iff its log exists (no overlap with the backtest)."""
    if MARKS.exists():
        raise RuntimeError("forward marks exist: the producible list can no longer be changed")
    fz = frozen()
    res, runs = {}, {}
    for fam in FAMILIES:                                                  # children first: the parent stays small
        runs[fam] = _child(fam)
        print(runs[fam], flush=True)
    W, _ = ST.load()
    lat = _latest()
    for sid in fz["weights"]:
        fam = family_of(sid)
        if fam not in FAMILIES:
            res[sid] = {"family": fam, "producible": False, "reason": "no forward producer (adapter) in v1"}
            continue
        if not runs[fam]["ok"] or sid not in lat:
            res[sid] = {"family": fam, "producible": False, "reason": "adapter failed or stream missing", "err": runs[fam]["err"][-200:]}
            continue
        if fam == "CARRY":
            res[sid] = {"family": fam, "producible": True, "reason": "frozen cell logged by its own forward runner (no backtest overlap)"}
            continue
        a = W[sid].dropna()
        b = lat[sid]
        end = min(a.index.max(), pd.Timestamp("2026-12-22"), b.index.max())
        ix = pd.date_range(end - pd.Timedelta(days=RECON_DAYS - 1), end, freq="D")
        x, y = a.reindex(ix).fillna(0.0), b.reindex(ix).fillna(0.0)
        nz = int(((x != 0) | (y != 0)).sum())
        corr = float(np.corrcoef(x, y)[0, 1]) if x.std() > 0 and y.std() > 0 else float("nan")
        ratio = float(y.std() / x.std()) if x.std() > 0 else float("nan")
        ok = nz >= 20 and np.isfinite(corr) and corr >= RECON_MIN_CORR and 0.8 <= ratio <= 1.25
        res[sid] = {"family": fam, "producible": bool(ok), "corr": corr, "std_ratio": ratio, "nonzero_days": nz,
                    "overlap_end": str(end.date()), "reason": "reconciled" if ok else "failed reconciliation"}
    prod = [s for s, v in res.items() if v["producible"]]
    out = {"ts": datetime.now(UTC).isoformat(timespec="seconds"), "rule": reconcile.__doc__, "runs": runs, "streams": res,
           "producible": prod, "n_producible": len(prod), "n_frozen": len(fz["weights"]),
           "frozen_budget_share": float(sum(fz["weights"][s] for s in prod)),
           "weights_F1": f1_weights(prod)}
    FWD.mkdir(parents=True, exist_ok=True)
    PROD.write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("n_producible", "n_frozen", "frozen_budget_share")}, indent=1))
    return out


# ====================================================================== marks
def _latest() -> dict[str, pd.Series]:
    out = {}
    for p in sorted(LATEST.glob("*.parquet")):
        d = pd.read_parquet(p)
        for sid, g in d.groupby("sid"):
            out[sid] = pd.Series(g["r"].to_numpy(), index=pd.to_datetime(g["date"])).sort_index()
    return out


def complete_day(fam: str, now: datetime) -> pd.Timestamp:
    """Last complete day of a family's data at `now`: TradFi sessions close by 22:00 UTC; crypto days end at 00:00 UTC."""
    today = pd.Timestamp(now.date())
    if fam in TRADFI and now.hour >= 22:
        return today
    return today - pd.Timedelta(days=1)


def read_marks() -> pd.DataFrame:
    if not MARKS.exists():
        return pd.DataFrame(columns=["sid", "day", "cum", "first"])
    return pd.DataFrame([json.loads(x) for x in MARKS.read_text(encoding="utf-8").splitlines() if x.strip()])


def record_marks(lat: dict[str, pd.Series], prod: list[str], now: datetime, fams: dict[str, str]) -> list[dict]:
    """Append one row per producible stream per NEW complete day (idempotent)."""
    m = read_marks()
    last = m.groupby("sid")["day"].max().to_dict() if len(m) else {}
    seen_days = m.groupby("sid")["day"].apply(set).to_dict() if len(m) else {}
    rows = []
    ts = now.isoformat(timespec="seconds")
    for sid in prod:
        if sid not in lat:
            continue
        s = lat[sid]
        cd = min(complete_day(fams[sid], now), s.index.max()) if len(s) else None
        if cd is None or cd < FORWARD_START:
            continue
        if sid in last and pd.Timestamp(last[sid]) >= cd:
            continue
        fw = s[(s.index >= FORWARD_START) & (s.index <= cd)]
        new_days = [d for d in pd.date_range(FORWARD_START, cd, freq="D") if str(d.date()) not in seen_days.get(sid, set())]
        rows.append({"sid": sid, "day": str(cd.date()), "cum": float(fw.sum()),
                     "first": {str(d.date()): float(s.get(d, 0.0)) for d in new_days},
                     "lumped_days": len(new_days), "first_seen": ts})
    if rows:
        FWD.mkdir(parents=True, exist_ok=True)
        with MARKS.open("a", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
    return rows


def pit_returns(m: pd.DataFrame | None = None) -> pd.DataFrame:
    """Point-in-time daily forward returns (date x sid): cum(day) - cum(previous recorded day); unrecorded days 0."""
    m = read_marks() if m is None else m
    if len(m) == 0:
        return pd.DataFrame()
    out = {}
    for sid, g in m.groupby("sid"):
        g = g.sort_values("day")
        c = pd.Series(g["cum"].to_numpy(), index=pd.to_datetime(g["day"]))
        out[sid] = c.diff().fillna(c.iloc[0])
    df = pd.DataFrame(out).sort_index()
    return df.reindex(pd.date_range(FORWARD_START, df.index.max(), freq="D")).fillna(0.0)


def cycle() -> dict:
    if not PROD.exists():
        raise RuntimeError("run `reconcile` first (before any forward data)")
    pr = json.loads(PROD.read_text(encoding="utf-8"))
    prod = pr["producible"]
    fams = {s: pr["streams"][s]["family"] for s in prod}
    runs = [_child(f) for f in sorted(set(fams.values()))]
    lat = _latest()
    now = datetime.now(UTC)
    rows = record_marks(lat, prod, now, fams)
    out = {"ts": now.isoformat(timespec="seconds"), "runs": runs, "recorded": len(rows),
           "days": sorted({r["day"] for r in rows}), "failed": [r["family"] for r in runs if not r["ok"]]}
    with CYCLES.open("a", encoding="utf-8") as f:
        f.write(json.dumps(out) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k != "runs"} | {"secs": sum(r["secs"] for r in runs)}))
    return out


# ====================================================================== weights and books
def f1_weights(prod: list[str]) -> dict[str, float]:
    """ERF on the producible subset of the frozen selection (equal per family, equal within family)."""
    fz = frozen()["weights"]
    sel = [s for s in fz if s in set(prod)]
    fam = pd.Series({s: family_of(s) for s in sel})
    w = (1 / fam.nunique()) / fam.map(fam.value_counts())
    return {s: float(v) for s, v in w.items()}


def _history(prod: list[str], pit: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Backtest streams (<= 2026-12-22) followed by point-in-time forward returns."""
    W, meta = ST.load()
    H = W[prod].loc[:FORWARD_START - pd.Timedelta(days=1)]
    if len(pit):
        H = pd.concat([H, pit.reindex(columns=prod).fillna(0.0)])
    return H, meta.loc[prod]


def book_series(prod: list[str], pit: pd.DataFrame | None = None, which: str = "F1") -> pd.DataFrame:
    from ai_trader.research.bookx import book as B

    pit = pit_returns() if pit is None else pit
    H, meta = _history(prod, pit)
    V = B.vol_scale(H, B.kind_of(meta))
    if len(pit) == 0:
        return pd.DataFrame()
    end = H.index.max()
    if which == "F1":
        w = pd.Series(f1_weights(prod))
        segs = [(FORWARD_START, end, w)]
    else:
        D = B.Data(H, meta)
        taus = [t for t in F2_TAUS if t <= end]
        segs = []
        for k, tau in enumerate(taus):
            nxt = taus[k + 1] - pd.Timedelta(days=1) if k + 1 < len(taus) else end
            s = D.past_stats(tau)
            sel = [x for x in prod if s.loc[x, "eligible"] and s.loc[x, "mean"] > 0 and s.loc[x, "p"] < 0.15]
            segs.append((tau, nxt, B.weights(D, sel, "HRP", tau)))
    out = []
    for a, b, w in segs:
        span = V.loc[a - pd.Timedelta(days=90):b, w.index].fillna(0.0)
        pf = span @ w.to_numpy()
        sd = pf.rolling(60, min_periods=20).std().shift(1)
        mult = (B.TGT / sd.where(sd > 0)).clip(upper=4.0).fillna(0.0)
        out.append(pd.DataFrame({"raw": pf, "vt": pf * mult}).loc[a:b])
    return pd.concat(out)


def status() -> dict:
    from ai_trader.research.bookx import book as B

    if not PROD.exists():
        print(json.dumps({"state": "not reconciled"}))
        return {}
    pr = json.loads(PROD.read_text(encoding="utf-8"))
    m = read_marks()
    out = {"producible": pr["n_producible"], "frozen": pr["n_frozen"], "frozen_budget_share_producible": pr["frozen_budget_share"],
           "read_due": str(READ_DAY.date()), "n_mark_rows": int(len(m))}
    if len(m):
        pit = pit_returns(m)
        out["first_day"], out["last_day"] = str(pit.index.min().date()), str(pit.index.max().date())
        cov = (m.groupby("sid")["day"].nunique() / max(len(pit), 1)).reindex(pr["producible"]).fillna(0.0)
        out["streams_with_marks"] = int((cov > 0).sum())
        out["lumped_rows"] = int((m["lumped_days"] > 1).sum())
        for k in ("F1", "F2"):
            b = book_series(pr["producible"], pit, k)
            if len(b) > 2:
                x = b["vt"].to_numpy()
                t = B.nw_t(x) if len(x) >= 20 else float("nan")
                out[k] = {"days": int(len(x)), "cum_ret": float(np.prod(1 + x) - 1), "sharpe": B.sharpe(x) if len(x) > 5 else None,
                          "nw_t": t, "max_dd": B.max_dd(b["vt"])}
    print(json.dumps(out, indent=1, default=float))
    return out


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "status"
    if cmd == "family":
        run_family(sys.argv[2])
    elif cmd == "cycle":
        cycle()
    elif cmd == "reconcile":
        reconcile()
    else:
        status()
