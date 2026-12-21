"""XTA: WS16 spec A (trend_zoo_ew) carried unchanged to TradFi, its diversification next to the crypto book.

Registered before any statistic: research/hypotheses.yaml block XTA (H-XTA-1..4, H-XTA-F; pending draft 7ef69ac,
registration 29da586). Research only: no orders, no venue writes; never SPY / SPYUSDT; IBKR / cTrader are not called.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.xta fetch     # yfinance daily OHLCV (41 tickers)
    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.xta crypto    # spec A on universe L (lake), trades + daily R
    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.xta tradfi    # E1 (ETF daily) + F4 (CFD 4h) trades + daily R
    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.xta analyse [--record]

Spec A (agent.trend_sleeves): s = trend_zoo.ensemble(frame, bars_per_day); entry when flat, armed and |s| >= 0.30 at a
close, side sign(s); stop 4.0 x sigma_risk_next from the fill; exit at the first close with s x side <= 0; re-entry after
a stop only once s x stopped_side <= 0; fixed risk. Base execution on TradFi = the NEXT bar's open (walk_next_open);
S-close = trend_sleeves.walk unchanged (fills at the decision close, the same bars as the stop path).
"""

from __future__ import annotations

import json
import math
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "data" / "research" / "xta"
RAW = OUT / "raw"
CUTOFF = datetime(2026, 7, 1, tzinfo=UTC)
CUTOFF_MS = int(CUTOFF.timestamp() * 1000)
SEED = 20261221
N_BOOT = 4000
FORBIDDEN = frozenset({"SPY", "SPYUSDT"})
CLASSES = {
    "eq_index": ["QQQ", "IWM", "DIA", "MDY", "EFA", "EEM", "EWJ", "EWG", "EWZ"],
    "eq_sector": ["XLK", "XLF", "XLE", "XLV", "XLI", "XLY", "XLP", "XLU", "XLB", "VNQ"],
    "rates": ["SHY", "IEF", "TLT", "TIP", "LQD", "HYG"],
    "metals": ["GLD", "SLV", "CPER"],
    "energy": ["USO", "BNO", "UNG"],
    "fx": ["UUP", "FXE", "FXY", "FXB", "FXA", "FXC", "FXF"],
    "commod": ["DBA", "DBC"],
}
CLASS_OF = {t: c for c, ts in CLASSES.items() for t in ts}
TIER_BPS = {**{t: 2.0 for t in "QQQ IWM DIA EFA EEM EWJ XLK XLF XLE XLV XLI XLY XLP XLU XLB VNQ SHY IEF TLT TIP LQD HYG GLD".split()},
            **{t: 5.0 for t in "MDY EWG EWZ SLV USO UUP FXE DBC".split()},
            **{t: 10.0 for t in "FXY FXB FXA FXC FXF CPER BNO UNG DBA".split()}}
PRE2010_MULT = 2.0
PRE2010 = datetime(2010, 1, 1, tzinfo=UTC)
BORROW = 0.005
CFD_NIGHT = 2e-4
BURN_IN = 20
CAPITAL, R_USD = 10_000_000.0, 50_000.0
F4_SYMS = ["XAUUSD", "XAGUSD", "USOIL.F", "UKBRENT.F", "EURUSD", "USDJPY", "AUDUSD", "NAS100", "SPX500", "US500", "GER30"]
F4_CLASS = {"XAUUSD": "metals", "XAGUSD": "metals", "USOIL.F": "energy", "UKBRENT.F": "energy", "EURUSD": "fx", "USDJPY": "fx",
            "AUDUSD": "fx", "NAS100": "eq_index", "SPX500": "eq_index", "US500": "eq_index", "GER30": "eq_index"}
N_TRIALS = 207
DAY_MS = 86_400_000

assert len(CLASS_OF) == 40 and set(CLASS_OF) == set(TIER_BPS) and not (set(CLASS_OF) & FORBIDDEN)


def _fname(tk: str) -> str:
    return tk.replace("^", "IX_").replace("=", "")


# ====================================================================== data
def fetch() -> dict:
    """yfinance daily OHLCV, period max, auto_adjust (total-return OHLC) for the 40 ETFs; ^IRX unadjusted. One pass."""
    import pandas as pd
    import yfinance as yf

    RAW.mkdir(parents=True, exist_ok=True)
    info = {}
    for tk in list(CLASS_OF) + ["^IRX"]:
        if tk in FORBIDDEN:
            raise RuntimeError("forbidden ticker")
        h = yf.Ticker(tk).history(period="max", interval="1d", auto_adjust=tk != "^IRX", actions=False)
        if h.empty:
            info[tk] = {"rows": 0}
            continue
        h = h.reset_index()
        d = pd.DataFrame({"date": pd.to_datetime(h["Date"]).dt.tz_localize(None).dt.normalize(), "open": h["Open"].astype(float),
                          "high": h["High"].astype(float), "low": h["Low"].astype(float), "close": h["Close"].astype(float),
                          "volume": h["Volume"].astype(float)})
        d = d[(d.close > 0)].drop_duplicates("date", keep="last").sort_values("date")
        d["fetched_ts"] = pd.Timestamp.now(tz="UTC")
        d.to_parquet(RAW / f"{_fname(tk)}.parquet", index=False)
        info[tk] = {"rows": len(d), "first": str(d.date.iloc[0].date()), "last": str(d.date.iloc[-1].date())}
        print(tk, info[tk], flush=True)
    (OUT / "fetch_info.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    return info


def irx() -> tuple[np.ndarray, np.ndarray]:
    """(days as int days since epoch, annual rate as a fraction) of ^IRX, forward-filled by the caller."""
    d = pl.read_parquet(RAW / f"{_fname('^IRX')}.parquet")
    day = d["date"].cast(pl.Date).cast(pl.Int32).to_numpy()
    return day, d["close"].to_numpy() / 100.0


def etf_frame(tk: str) -> pl.DataFrame:
    """Daily frame of one ETF with the columns the zoo reads (enrich_bars + add_robust_vol without a symbol)."""
    from ai_trader.research.frame import add_robust_vol, enrich_bars

    d = pl.read_parquet(RAW / f"{_fname(tk)}.parquet").sort("date")
    d = d.filter(pl.col("open") > 0)
    # adjusted OHLC carry rounding: keep the bar, clip high / low to contain open and close
    d = d.with_columns(pl.max_horizontal("high", "open", "close").alias("high"), pl.min_horizontal("low", "open", "close").alias("low"))
    d = d.slice(BURN_IN)
    dt = pl.col("date").cast(pl.Datetime("ms"))
    d = d.with_columns(
        (dt + pl.duration(hours=9, minutes=30)).dt.replace_time_zone("America/New_York").dt.convert_time_zone("UTC").alias("event_ts"),
        (dt + pl.duration(hours=16)).dt.replace_time_zone("America/New_York").dt.convert_time_zone("UTC").alias("close_ts"),
        (pl.col("close") * pl.col("volume")).alias("turnover"),
    ).with_columns(pl.col("close_ts").alias("known_ts"))
    f = enrich_bars(d.select("date", "event_ts", "close_ts", "known_ts", "open", "high", "low", "close", "volume", "turnover"))
    return add_robust_vol(f)


def f4_frames() -> dict[str, pl.DataFrame]:
    """TRX F 4h composites per symbol (cache bars only), with the zoo columns."""
    from ai_trader.research.frame import add_robust_vol, enrich_bars

    d = pl.read_parquet(ROOT / "data" / "research" / "trx" / "bars" / "F_4h.parquet")
    out = {}
    for s in F4_SYMS:
        g = d.filter(pl.col("sym") == s).sort("ts")
        if g.height == 0:
            continue
        g = g.with_columns(pl.from_epoch("ts", time_unit="ms").dt.replace_time_zone("UTC").alias("event_ts"),
                           pl.from_epoch("cts", time_unit="ms").dt.replace_time_zone("UTC").alias("close_ts"),
                           pl.lit(0.0).alias("volume")).with_columns(pl.col("close_ts").alias("known_ts"))
        g = g.with_columns(pl.max_horizontal("high", "open", "close").alias("high"), pl.min_horizontal("low", "open", "close").alias("low"))
        f = enrich_bars(g.select("event_ts", "close_ts", "known_ts", "open", "high", "low", "close", "volume", "turnover", "cost", "cost_c0", "swap", "gap", "member"))
        out[s] = add_robust_vol(f)
    return out


def zoo_signal(f: pl.DataFrame, bpd: int) -> np.ndarray:
    """Spec A signal on the full history, zeroed before the zoo is warm (lookback_bars(bpd) rows)."""
    from ai_trader.strategies.trend_zoo import ensemble, lookback_bars

    s = ensemble(f, bpd).to_numpy().astype(float)
    s[: min(len(s), lookback_bars(bpd))] = 0.0
    return np.nan_to_num(s)


# ====================================================================== walkers
def walk_next_open(o: np.ndarray, h: np.ndarray, lo: np.ndarray, s: np.ndarray, sigma: np.ndarray, *, theta: float = 0.30,
                   stop_k: float = 4.0, exit_thr: float = 0.0) -> dict:
    """Spec A trade layer with decisions at the close of bar t and fills at the open of bar t+1.

    At the open of bar t: a pending exit fills at o[t]; a pending entry fills at o[t] with stop = o[t] exp(-side k sigma_dec).
    During bar t: the stop (if in a position) triggers when lo <= stop (long) / h >= stop (short): fill at the stop, or
    at o[t] if the open is already through it (gap; never on the entry bar). At the close of bar t: exit signal when
    s_t x side <= exit_thr (pending for t+1, and the position counts as flat for the entry decision, as walk()); re-arm
    after a stop when s_t x stopped_side <= 0; entry when flat, armed and |s_t| >= theta. Trades carry bar indices."""
    n = len(o)
    s = np.nan_to_num(np.asarray(s, float))
    trades, pos, entry, stop, ei, armed, stopped_side = [], 0, 0.0, 0.0, -1, True, 0
    pend_exit, pend_side, pend_sig = False, 0, 0.0
    for t in range(n):
        if pend_exit and pos != 0:
            trades.append({"side": pos, "ei": ei, "xi": t, "entry": entry, "stop": stop, "exit": float(o[t]), "why": "signal", "gap": False})
            pos = 0
        pend_exit = False
        if pend_side != 0:
            pos, entry, ei = pend_side, float(o[t]), t
            stop = entry * math.exp(-pos * stop_k * pend_sig)
            pend_side = 0
        if pos != 0:
            hit = (pos > 0 and lo[t] <= stop) or (pos < 0 and h[t] >= stop)
            if hit:
                gap = t > ei and ((pos > 0 and o[t] < stop) or (pos < 0 and o[t] > stop))
                trades.append({"side": pos, "ei": ei, "xi": t, "entry": entry, "stop": stop, "exit": float(o[t]) if gap else float(stop), "why": "stop", "gap": bool(gap)})
                armed, stopped_side, pos = False, pos, 0
        st = s[t]
        flat_for_entry = pos == 0
        if pos != 0 and st * pos <= exit_thr:
            pend_exit, flat_for_entry = True, True
        if not armed and st * stopped_side <= 0:
            armed = True
        if t < n - 1 and flat_for_entry and armed and abs(st) >= theta and np.isfinite(sigma[t]) and sigma[t] > 0:
            pend_side, pend_sig = (1 if st > 0 else -1), float(sigma[t])
    open_ = {"side": pos, "ei": ei, "entry": entry, "stop": stop} if pos != 0 else None
    return {"trades": trades, "open": open_}


def walk_close(f: pl.DataFrame, s: np.ndarray, sigma: np.ndarray) -> dict:
    """S-close: trend_sleeves.walk unchanged (fills at the decision close; stop path = the bars after the close)."""
    from ai_trader.agent.trend_sleeves import walk

    cms = f["close_ts"].dt.epoch("ms").to_numpy().astype(np.int64)
    path = {"ts": f["event_ts"].dt.epoch("ms").to_numpy().astype(np.int64), "o": f["open"].to_numpy(), "h": f["high"].to_numpy(),
            "l": f["low"].to_numpy(), "c": f["close"].to_numpy()}
    w = walk(cms, f["close"].to_numpy().astype(float), s, sigma, path)
    ems = path["ts"]
    out = []
    for tr in w["trades"]:
        ei = int(np.searchsorted(cms, tr["entry_ms"]))           # decision bar (fill at its close)
        xi = int(np.searchsorted(cms, tr["exit_ms"])) if tr["why"] == "signal" else int(np.searchsorted(ems, tr["exit_ms"] - 3_600_000, side="right") - 1)
        out.append({"side": tr["side"], "ei": ei, "xi": xi, "entry": tr["entry"], "stop": tr["stop"], "exit": tr["exit"], "why": tr["why"],
                    "gap": tr["gap"], "close_fill": True})
    op = w["open"]
    return {"trades": out, "open": ({"side": op["side"], "ei": int(np.searchsorted(cms, op["entry_ms"])), "entry": op["entry"], "stop": op["stop"]} if op else None)}


# ====================================================================== costs, R and the daily marked path
def _days(f: pl.DataFrame) -> np.ndarray:
    """Book day of each bar (int days since epoch): E1 = the NY date of the 16:00 close; F4 = the FX trade date (17:00 NY
    rollover: a close after 17:00 NY belongs to the next trade date, so Sunday-evening bars fall on Monday)."""
    ny = f["close_ts"].dt.convert_time_zone("America/New_York")
    if "cost_c0" in f.columns:                                   # F4 frame
        from datetime import timedelta

        ny = ny + timedelta(hours=7) - timedelta(milliseconds=1)   # a bar closing AT 17:00 NY stays on its day
    return ny.dt.date().cast(pl.Int32).to_numpy()


def trade_rows(f: pl.DataFrame, w: dict, *, sym: str, cls: str, kind: str, cost_fn, fin_fn, open_mark: bool = True) -> tuple[list[dict], dict[int, float]]:
    """Net R per closed trade and the daily marked R (closed + open at the end) for one instrument.

    cost_fn(bar_index) -> one-way cost fraction of a fill at that bar; fin_fn(side, ei, xi) -> (financing fraction of entry
    notional charged over the hold, positive = cost) and per-day split. Close-fill trades (S-close) fill at bar ei's close."""
    o, c = f["open"].to_numpy(), f["close"].to_numpy()
    day = _days(f)
    cts = f["close_ts"].dt.epoch("ms").to_numpy()
    rows, daily = [], {}
    items = [(t, True) for t in w["trades"]] + ([(dict(w["open"], xi=len(c) - 1, exit=float(c[-1]), why="open", gap=False), False)] if (w["open"] and open_mark) else [])
    for tr, closed in items:
        side, ei, xi, e, x, stp = tr["side"], tr["ei"], tr["xi"], tr["entry"], tr["exit"], tr["stop"]
        cf = tr.get("close_fill", False)
        ci, co = cost_fn(ei), (cost_fn(xi) if closed else cost_fn(xi))
        fin_total, fin_days = fin_fn(side, ei, xi)
        den = abs(e - stp) + e * (ci + co)
        if not (den > 0):
            continue
        R = (side * (x - e) - ci * e - (co * x if closed else 0.0) - fin_total * e) / den
        # daily path: marks at bar closes; the entry bar starts from the fill price
        prev = e
        for b in range(ei, xi + 1):
            px = x if (b == xi and closed) else c[b]
            if cf and b == ei:
                px = c[b]
            v = side * (px - prev) / den
            if b == ei:
                v -= ci * e / den
            if b == xi and closed:
                v -= co * x / den
            daily[int(day[b])] = daily.get(int(day[b]), 0.0) + v
            prev = px
        for dd, fv in fin_days.items():
            daily[dd] = daily.get(dd, 0.0) - fv * e / den
        if closed:
            hold = (cts[xi] - cts[ei]) / DAY_MS
            rows.append({"sym": sym, "cls": cls, "kind": kind, "side": side, "entry_day": int(day[ei]), "exit_day": int(day[xi]),
                         "entry_ms": int(cts[ei]), "exit_ms": int(cts[xi]), "entry": e, "stop": stp, "exit": x, "why": tr["why"], "gap": tr["gap"],
                         "R": float(R), "R_gross": float(side * (x - e) / abs(e - stp)), "hold_days": float(max(hold, 0.0)),
                         "stop_pct": float(abs(e - stp) / e), "cost_rt": float(ci + co), "fin": float(fin_total)})
    return rows, daily


def e1_cost_fn(f: pl.DataFrame, tk: str, mult: float = 1.0):
    pre = (f["close_ts"] < PRE2010).to_numpy()
    base = TIER_BPS[tk] / 1e4

    def fn(i: int) -> float:
        return base * (PRE2010_MULT if pre[i] else 1.0) * mult
    return fn


def e1_fin_fn(f: pl.DataFrame, mode: str, mult: float = 1.0, irx_ser=None):
    """Financing per trade (fraction of entry notional) and its per-day split (book day -> fraction)."""
    day = _days(f)
    if mode == "cfd":
        def fn(side, ei, xi):
            out, tot = {}, 0.0
            for b in range(ei + 1, xi + 1):
                nights = int(day[b] - day[b - 1])
                v = CFD_NIGHT * nights * mult
                out[int(day[b])] = out.get(int(day[b]), 0.0) + v
                tot += v
            return tot, out
        return fn
    idays, rates = irx_ser

    def rate(d: int) -> float:
        k = int(np.searchsorted(idays, d, side="right")) - 1
        return float(rates[max(k, 0)])

    def fn(side, ei, xi):
        out, tot = {}, 0.0
        for b in range(ei + 1, xi + 1):
            nd = int(day[b] - day[b - 1])
            r = rate(int(day[b - 1]))
            v = (r if side > 0 else -(r - BORROW)) * nd / 365.0 * mult
            out[int(day[b])] = out.get(int(day[b]), 0.0) + v
            tot += v
        return tot, out
    return fn


def f4_cost_fn(f: pl.DataFrame, mult: float = 1.0):
    cost = np.nan_to_num(f["cost"].to_numpy(), nan=float(np.nanmedian(f["cost"].to_numpy())))

    def fn(i: int) -> float:
        return float(cost[i]) * mult
    return fn


def f4_fin_fn(f: pl.DataFrame, mult: float = 1.0):
    sw = np.nan_to_num(f["swap"].to_numpy())
    day = _days(f)

    def fn(side, ei, xi):
        out, tot = {}, 0.0
        for b in range(ei + 1, xi + 1):
            v = abs(float(sw[b])) * mult
            if v:
                out[int(day[b])] = out.get(int(day[b]), 0.0) + v
                tot += v
        return tot, out
    return fn


# ====================================================================== runs
def run_tradfi() -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    ir = irx()
    trades, books, cover = [], {}, {}
    for tk, cls in CLASS_OF.items():
        f = etf_frame(tk)
        if f.height < 300:
            cover[tk] = {"rows": f.height, "skipped": True}
            continue
        s = zoo_signal(f, 1)
        sig = f["sigma_risk_next"].cast(pl.Float64).fill_null(float("nan")).to_numpy()
        o, h, lo = f["open"].to_numpy(), f["high"].to_numpy(), f["low"].to_numpy()
        w_no = walk_next_open(o, h, lo, s, sig)
        w_cl = walk_close(f, s, sig)
        dv = (f["close"] * f["volume"]).rolling_median(20).to_numpy()
        from ai_trader.strategies.trend_zoo import lookback_bars
        warm = min(f.height - 1, lookback_bars(1))
        cover[tk] = {"cls": cls, "rows": f.height, "first": str(f["date"][0]), "warm_from": str(f["date"][warm]), "last": str(f["date"][-1]),
                     "ho_rows": int((f["close_ts"] >= CUTOFF).sum()), "tier_bps": TIER_BPS[tk]}
        cfgs = {"base": (w_no, e1_cost_fn(f, tk), e1_fin_fn(f, "irx", irx_ser=ir)),
                "s_close": (w_cl, e1_cost_fn(f, tk), e1_fin_fn(f, "irx", irx_ser=ir)),
                "s_cfd": (w_no, e1_cost_fn(f, tk), e1_fin_fn(f, "cfd")),
                "s_15x": (w_no, e1_cost_fn(f, tk, 1.5), e1_fin_fn(f, "irx", 1.5, irx_ser=ir))}
        for kind, (w, cf, ff) in cfgs.items():
            rows, daily = trade_rows(f, w, sym=tk, cls=cls, kind=kind, cost_fn=cf, fin_fn=ff)
            if kind == "base":
                for r in rows:
                    i = int(np.searchsorted(f["close_ts"].dt.epoch("ms").to_numpy(), r["entry_ms"]))
                    notional = R_USD / max(r["stop_pct"], 1e-9)
                    r["notional_usd"] = notional
                    r["adv_share"] = float(notional / dv[i]) if np.isfinite(dv[i]) and dv[i] > 0 else float("nan")
            trades += [dict(r, book="E1") for r in rows]
            books[f"E1|{kind}|{tk}"] = daily
        print(tk, cls, f.height, len(w_no["trades"]), flush=True)
    for s, f in f4_frames().items():
        sv = zoo_signal(f, 6)
        sig = f["sigma_risk_next"].cast(pl.Float64).fill_null(float("nan")).to_numpy()
        mem = f["member"].to_numpy()
        sv = np.where(mem, sv, 0.0)
        o, h, lo = f["open"].to_numpy(), f["high"].to_numpy(), f["low"].to_numpy()
        w_no = walk_next_open(o, h, lo, sv, sig)
        w_cl = walk_close(f, sv, sig)
        from ai_trader.strategies.trend_zoo import lookback_bars
        warm = min(f.height - 1, lookback_bars(6))
        cover[f"F4:{s}"] = {"cls": F4_CLASS[s], "rows": f.height, "first": str(f["event_ts"][0])[:16], "warm_from": str(f["event_ts"][warm])[:16],
                            "last": str(f["event_ts"][-1])[:16], "ho_rows": int((f["close_ts"] >= CUTOFF).sum()), "holes": int(f["gap"].sum())}
        for kind, (w, cf, ff) in {"base": (w_no, f4_cost_fn(f), f4_fin_fn(f)), "s_close": (w_cl, f4_cost_fn(f), f4_fin_fn(f)),
                                  "s_15x": (w_no, f4_cost_fn(f, 1.5), f4_fin_fn(f, 1.5))}.items():
            rows, daily = trade_rows(f, w, sym=s, cls=F4_CLASS[s], kind=kind, cost_fn=cf, fin_fn=ff)
            trades += [dict(r, book="F4") for r in rows]
            books[f"F4|{kind}|{s}"] = daily
        print("F4", s, f.height, len(w_no["trades"]), flush=True)
    pl.DataFrame(trades).write_parquet(OUT / "trades_tradfi.parquet")
    _write_books(books, OUT / "daily_tradfi.parquet")
    (OUT / "coverage.json").write_text(json.dumps(cover, indent=1), encoding="utf-8")
    return cover


def _write_books(books: dict[str, dict[int, float]], path: Path) -> None:
    rows = [{"key": k, "day": d, "r": v} for k, dd in books.items() for d, v in dd.items()]
    pl.DataFrame(rows, schema={"key": pl.Utf8, "day": pl.Int32, "r": pl.Float64}).write_parquet(path)


def run_crypto(as_of: datetime | None = None) -> dict:
    """Spec A on universe L with the deployed code: market_frame 4h signals, full 1h stop path, walk from the first warm
    close, live costs (net_r 'peg'). Book day = UTC date of the 4h close (0:00 close -> the previous day)."""
    from ai_trader.agent import trend_sleeves as T
    from ai_trader.research.frame import market_frame

    as_of = as_of or datetime.now(UTC).replace(minute=0, second=0, microsecond=0)
    costs = T._costs()
    lk = T._lake()
    trades, books, info = [], {}, {}
    lb = T.lookback_bars()
    for sym in T.UNIVERSE_L:
        f4 = market_frame(sym, "4h", as_of, funding=False, oi=False, lake=lk)
        sg = T.signals_from_frame(sym, f4, as_of)
        p = T._path_from_bars(lk.bars(sym, "1h", as_of))
        if len(sg) <= lb:
            info[sym] = {"bars": len(sg), "skipped": True}
            continue
        k0 = lb
        cms, cl, s, sig = sg.close_ms[k0:], sg.close[k0:], sg.s["zoo_ew"][k0:], sg.sigma4[k0:]
        w = T.walk(cms, cl, s, sig, p)
        bday = ((cms - 1) // DAY_MS).astype(np.int64)            # a close at 00:00 belongs to the previous UTC day
        den_of = lambda tr: abs(tr["entry"] - tr["stop"]) + tr["entry"] * ((costs["maker"] + costs["peg_slip"]) + (costs["taker"] + costs["slip"])) / 1e4
        c_in, c_out = (costs["maker"] + costs["peg_slip"]) / 1e4, (costs["taker"] + costs["slip"]) / 1e4
        daily: dict[int, float] = {}
        items = [(t, True) for t in w["trades"]] + ([(dict(w["open"], exit_ms=int(cms[-1]), exit=float(cl[-1]), why="open", gap=False), False)] if w["open"] else [])
        for tr, closed in items:
            den = den_of(tr)
            side, e, x = tr["side"], tr["entry"], tr["exit"]
            i0 = int(np.searchsorted(cms, tr["entry_ms"]))
            i1 = int(np.searchsorted(cms, tr["exit_ms"], side="left"))      # the first close at / after the exit
            prev = e
            daily[int(bday[i0])] = daily.get(int(bday[i0]), 0.0) - c_in * e / den
            for b in range(i0 + 1, min(i1, len(cms) - 1) + 1):
                px = x if (b == i1 and closed) else cl[b]
                daily[int(bday[b])] = daily.get(int(bday[b]), 0.0) + side * (px - prev) / den
                prev = px
            if closed:
                xd = int((tr["exit_ms"] - 1) // DAY_MS)
                if i1 >= len(cms):                                  # exit after the last close (cannot happen for closed) - guard
                    daily[xd] = daily.get(xd, 0.0) + side * (x - prev) / den
                daily[xd] = daily.get(xd, 0.0) - c_out * x / den
                R = T.net_r(side, e, tr["stop"], x, "peg", costs)
                trades.append({"sym": sym, "cls": "crypto", "kind": "base", "book": "C", "side": side, "entry_ms": int(tr["entry_ms"]),
                               "exit_ms": int(tr["exit_ms"]), "entry_day": int((tr["entry_ms"] - 1) // DAY_MS), "exit_day": xd,
                               "entry": e, "stop": tr["stop"], "exit": x, "why": tr["why"], "gap": bool(tr["gap"]), "R": float(R),
                               "hold_days": (tr["exit_ms"] - tr["entry_ms"]) / DAY_MS, "stop_pct": abs(e - tr["stop"]) / e})
        books[f"C|base|{sym}"] = daily
        info[sym] = {"bars": len(sg), "warm_from": datetime.fromtimestamp(int(cms[0]) / 1000, UTC).isoformat()[:16],
                     "last_close": datetime.fromtimestamp(int(cms[-1]) / 1000, UTC).isoformat()[:16], "trades": len(w["trades"]),
                     "open": bool(w["open"])}
        print(sym, info[sym], flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(trades).write_parquet(OUT / "trades_crypto.parquet")
    _write_books(books, OUT / "daily_crypto.parquet")
    (OUT / "coverage_crypto.json").write_text(json.dumps({"as_of": as_of.isoformat(), "symbols": info}, indent=1), encoding="utf-8")
    return info


# ====================================================================== statistics
def _boot_means(day: np.ndarray, r: np.ndarray, block: float, n_boot: int = N_BOOT, seed: int = SEED) -> np.ndarray:
    """Stationary bootstrap of entry days (every day of the span, empty days included): mean R/trade per draw."""
    from ai_trader.sim.resample import stationary_indices

    d0 = int(day.min())
    nd = int(day.max()) - d0 + 1
    n = np.bincount(day - d0, minlength=nd).astype(float)
    sr = np.bincount(day - d0, weights=r, minlength=nd)
    rng = np.random.default_rng(seed)
    out = []
    for k in range(0, n_boot, 250):
        idx = stationary_indices(nd, nd, block, min(250, n_boot - k), rng)
        ns, ss = n[idx].sum(1), sr[idx].sum(1)
        out.append(np.where(ns > 0, ss / np.maximum(ns, 1), np.nan))
    m = np.concatenate(out)
    return m[np.isfinite(m)]


def nw_t(x: np.ndarray, lags: int) -> float:
    x = np.asarray(x, float)
    n = len(x)
    if n < 3:
        return float("nan")
    e = x - x.mean()
    v = float(e @ e) / n
    for k in range(1, min(lags, n - 1) + 1):
        v += 2 * (1 - k / (lags + 1)) * float(e[k:] @ e[:-k]) / n
    return float(x.mean() / math.sqrt(v / n)) if v > 0 else float("nan")


def trade_stats(t: pl.DataFrame, block: float | None = None) -> dict:
    if t.height == 0:
        return {"n": 0}
    r = t["R"].to_numpy()
    hold = t["hold_days"].to_numpy()
    blk = block if block is not None else max(5.0, float(np.quantile(hold, 0.9)))
    out = {"n": int(len(r)), "mean": float(r.mean()), "median": float(np.median(r)), "hit": float((r > 0).mean()),
           "p95": float(np.quantile(r, 0.95)), "p99": float(np.quantile(r, 0.99)), "sum": float(r.sum()),
           "top5_share": float(np.sort(r)[-5:].sum() / r.sum()) if r.sum() > 0 and len(r) >= 5 else float("nan"),
           "stop_share": float((t["why"] == "stop").mean()), "hold_med": float(np.median(hold)), "hold_p90": float(np.quantile(hold, 0.9)),
           "block_days": blk, "long_n": int((t["side"] == 1).sum()), "short_n": int((t["side"] == -1).sum()),
           "long_mean": float(r[t["side"].to_numpy() == 1].mean()) if (t["side"] == 1).any() else float("nan"),
           "short_mean": float(r[t["side"].to_numpy() == -1].mean()) if (t["side"] == -1).any() else float("nan")}
    if len(r) >= 5:
        m = _boot_means(t["entry_day"].to_numpy().astype(np.int64), r, blk)
        out.update(p_pos=float((m <= 0).mean()), p_neg=float((m >= 0).mean()), ci95=[float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))])
    return out


def daily_series(d: pl.DataFrame, keys: list[str], lo: int | None = None, hi: int | None = None, calendar: str = "bdays") -> tuple[np.ndarray, np.ndarray]:
    """Dense daily book R (sum over keys) on a day grid: all calendar days (C / combined) or the union of book days."""
    x = d.filter(pl.col("key").is_in(keys)).group_by("day").agg(pl.col("r").sum()).sort("day")
    if x.height == 0:
        return np.zeros(0, np.int64), np.zeros(0)
    a, b = int(x["day"].min()), int(x["day"].max())
    a = a if lo is None else max(a, lo)
    b = b if hi is None else min(b, hi)
    if calendar == "all":
        days = np.arange(a, b + 1)
    else:
        days = np.array([dd for dd in range(a, b + 1) if (dd + 3) % 7 < 5])     # Mon-Fri (1970-01-01 was a Thursday)
    if len(days) == 0:
        return np.zeros(0, np.int64), np.zeros(0)
    v = np.zeros(len(days))
    ix = np.searchsorted(days, x["day"].to_numpy())
    ok = (ix < len(days)) & (days[np.minimum(ix, len(days) - 1)] == x["day"].to_numpy())
    np.add.at(v, ix[ok], x["r"].to_numpy()[ok])
    return days, v


def sharpe(x: np.ndarray, ppy: float) -> float:
    sd = x.std(ddof=1) if len(x) > 2 else 0.0
    return float(x.mean() / sd * math.sqrt(ppy)) if sd > 0 else float("nan")


def dsr(x: np.ndarray, sr_var: float, n_trials: int = N_TRIALS) -> dict:
    from scipy import stats

    T = len(x)
    sd = x.std(ddof=1)
    sr = float(x.mean() / sd) if sd > 0 else 0.0
    sk, ku = float(stats.skew(x)), float(stats.kurtosis(x, fisher=False))
    v = max(sr_var, 1.0 / T)
    e = 0.5772156649
    sr0 = math.sqrt(v) * ((1 - e) * stats.norm.ppf(1 - 1 / n_trials) + e * stats.norm.ppf(1 - 1 / (n_trials * math.e)))
    den = math.sqrt(max(1 - sk * sr + (ku - 1) / 4 * sr ** 2, 1e-12))
    return {"sr_per_period": sr, "sr0": sr0, "var_used": v, "N": n_trials, "T": T, "dsr": float(stats.norm.cdf((sr - sr0) * math.sqrt(max(T - 1, 1)) / den))}


def holm(p: dict[str, float]) -> dict[str, float]:
    ks = sorted(p, key=lambda k: p[k])
    m, out, run = len(ks), {}, 0.0
    for i, k in enumerate(ks):
        run = max(run, min(1.0, (m - i) * p[k]))
        out[k] = run
    return out


def _seg(t: pl.DataFrame, seg: str) -> pl.DataFrame:
    if seg == "IS":
        return t.filter(pl.col("entry_ms") < CUTOFF_MS)
    if seg == "HO":
        return t.filter(pl.col("entry_ms") >= CUTOFF_MS)
    return t


def _ms(y: int, m: int = 1, d: int = 1) -> int:
    return int(datetime(y, m, d, tzinfo=UTC).timestamp() * 1000)


PERIODS = {"pre2008": (None, _ms(2008)), "2008_2019": (_ms(2008), _ms(2020)), "2020_2026H1": (_ms(2020), CUTOFF_MS), "pre2020": (None, _ms(2020))}


def book_stats(days: np.ndarray, v: np.ndarray, ppy: float, min_lag: int) -> dict:
    if len(v) < 30:
        return {"days": int(len(v))}
    lag = max(int(math.floor(4 * (len(v) / 100) ** (2 / 9))), int(min_lag))
    return {"days": int(len(v)), "mean_day": float(v.mean()), "sharpe": sharpe(v, ppy), "hac_t": nw_t(v, lag), "nw_lag": lag,
            "ann_R": float(v.mean() * ppy), "maxdd_R": float((np.maximum.accumulate(np.cumsum(v)) - np.cumsum(v)).max())}


def analyse(record: bool = False) -> dict:
    tt = pl.read_parquet(OUT / "trades_tradfi.parquet")
    tc = pl.read_parquet(OUT / "trades_crypto.parquet")
    dt_ = pl.read_parquet(OUT / "daily_tradfi.parquet")
    dc = pl.read_parquet(OUT / "daily_crypto.parquet")
    cut_day = int(CUTOFF.timestamp() // 86400)
    res: dict = {"as_of_run": datetime.now(UTC).isoformat(), "n_trials": N_TRIALS}
    keys_all = dt_["key"].unique().to_list()

    def cell(book: str, kind: str, cls: str | None = None, ppy: float = 252.0) -> dict:
        t = tt.filter((pl.col("book") == book) & (pl.col("kind") == kind) & ((pl.col("cls") == cls) if cls else pl.lit(True)))
        ks = [k for k in keys_all if k.startswith(f"{book}|{kind}|") and (cls is None or _cls_of_key(k) == cls)]
        blk = max(5.0, float(np.quantile(t["hold_days"].to_numpy(), 0.9))) if t.height else 5.0
        lag = int(math.ceil(blk))
        out = {"keys": len(ks)}
        for seg in ("ALL", "IS", "HO"):
            ts = _seg(t, seg)
            out[seg] = trade_stats(ts, blk)
            lo, hi = (None, cut_day - 1) if seg == "IS" else ((cut_day, None) if seg == "HO" else (None, None))
            days, v = daily_series(dt_, ks, lo, hi)
            out[seg]["book"] = book_stats(days, v, ppy, lag)
        for pn, (a, b) in PERIODS.items():
            ts = t.filter(((pl.col("entry_ms") >= a) if a else pl.lit(True)) & (pl.col("entry_ms") < b))
            st = trade_stats(ts, blk)
            lo = None if a is None else a // DAY_MS
            days, v = daily_series(dt_, ks, lo, b // DAY_MS - 1)
            st["book"] = book_stats(days, v, ppy, lag)
            out[pn] = st
        return out

    def _cls_of_key(k: str) -> str:
        s = k.split("|")[2]
        return CLASS_OF.get(s) or F4_CLASS.get(s, "?")

    for kind in ("base", "s_close", "s_cfd", "s_15x"):
        res[f"E1|{kind}"] = cell("E1", kind)
    for kind in ("base", "s_close", "s_15x"):
        res[f"F4|{kind}"] = cell("F4", kind)
    for c in CLASSES:
        res[f"E1|base|{c}"] = cell("E1", "base", c)
        res[f"E1|s_15x|{c}"] = cell("E1", "s_15x", c)
    # per symbol (descriptive)
    res["per_symbol"] = {}
    for (book, sym), g in tt.filter(pl.col("kind") == "base").group_by(["book", "sym"]):
        r = g["R"].to_numpy()
        res["per_symbol"][f"{book}|{sym}"] = {"cls": g["cls"][0], "n": len(r), "mean": float(r.mean()), "sum": float(r.sum()),
                                             "n_is": int((g["entry_ms"] < CUTOFF_MS).sum()), "n_ho": int((g["entry_ms"] >= CUTOFF_MS).sum()),
                                             "mean_ho": float(g.filter(pl.col("entry_ms") >= CUTOFF_MS)["R"].mean() or float("nan")) if (g["entry_ms"] >= CUTOFF_MS).any() else None}
    # crypto book (C)
    blk_c = max(5.0, float(np.quantile(tc["hold_days"].to_numpy(), 0.9)))
    lag_c = int(math.ceil(blk_c))
    ck = dc["key"].unique().to_list()
    res["C"] = {}
    for seg in ("ALL", "IS", "HO"):
        res["C"][seg] = trade_stats(_seg(tc, seg), blk_c)
        lo, hi = (None, cut_day - 1) if seg == "IS" else ((cut_day, None) if seg == "HO" else (None, None))
        days, v = daily_series(dc, ck, lo, hi, calendar="all")
        res["C"][seg]["book"] = book_stats(days, v, 365.0, lag_c)
    # combined (H-XTA-3): common window = first C day .. last day, all calendar days
    dcd, vc = daily_series(dc, ck, calendar="all")
    ek = [k for k in keys_all if k.startswith("E1|base|")]
    x = dt_.filter(pl.col("key").is_in(ek)).group_by("day").agg(pl.col("r").sum())
    ve = np.zeros(len(dcd))
    ix = np.searchsorted(dcd, x["day"].to_numpy())
    ok = (ix < len(dcd)) & (dcd[np.minimum(ix, len(dcd) - 1)] == x["day"].to_numpy())
    np.add.at(ve, ix[ok], x["r"].to_numpy()[ok])
    is_m = dcd < cut_day
    scale = float(vc[is_m].std(ddof=1) / ve[is_m].std(ddof=1)) if ve[is_m].std() > 0 else 1.0
    res["H-XTA-3"] = comb = {"window": [str(np.datetime64(int(dcd[0]), "D")), str(np.datetime64(int(dcd[-1]), "D"))], "w2_scale": scale}
    wk = (dcd - dcd[0]) // 7
    for seg, m in (("ALL", np.ones(len(dcd), bool)), ("IS", is_m), ("HO", ~is_m)):
        a, b = vc[m], ve[m]
        if len(a) < 30:
            comb[seg] = {"days": int(len(a))}
            continue
        from scipy import stats as _st
        wa = np.bincount(wk[m] - wk[m].min(), weights=a)
        wb = np.bincount(wk[m] - wk[m].min(), weights=b)
        nz = (a != 0) | (b != 0)
        row = {"days": int(len(a)), "corr_pearson": float(np.corrcoef(a, b)[0, 1]), "corr_spearman": float(_st.spearmanr(a, b)[0]),
               "corr_pearson_active_days": float(np.corrcoef(a[nz], b[nz])[0, 1]), "corr_weekly": float(np.corrcoef(wa, wb)[0, 1]),
               "sr_C": sharpe(a, 365), "sr_E1": sharpe(b, 365), "sr_W1": sharpe(a + b, 365), "sr_W2": sharpe(a + scale * b, 365)}
        for wname, comb_v in (("W1", a + b), ("W2", a + scale * b)):
            d_obs = sharpe(comb_v, 365) - sharpe(a, 365)
            dist = _paired_sharpe_boot(a, comb_v, blk_c)
            row[f"d_{wname}"] = d_obs
            row[f"p_{wname}_pos"] = float((dist <= 0).mean())
            row[f"p_{wname}_neg"] = float((dist >= 0).mean())
            row[f"ci_{wname}"] = [float(np.quantile(dist, 0.025)), float(np.quantile(dist, 0.975))]
        comb[seg] = row
    # DSR: trial variance from the XTA cells' daily Sharpe (per period)
    cells = [k for k in res if (k.startswith("E1|") or k.startswith("F4|")) and isinstance(res[k], dict) and "IS" in res[k]]
    srs = []
    for k in cells:
        b = res[k]["IS"].get("book", {})
        if "sharpe" in b and np.isfinite(b["sharpe"]):
            srs.append(b["sharpe"] / math.sqrt(252))
    sr_var = float(np.var(srs, ddof=1)) if len(srs) > 1 else 0.0
    res["dsr_trial_var"] = sr_var
    for k, ppy in (("E1|base", 252), ("F4|base", 252)):
        ks = [kk for kk in keys_all if kk.startswith(k + "|")]
        days, v = daily_series(dt_, ks, None, cut_day - 1)
        res[k]["IS"]["dsr"] = dsr(v, sr_var) if len(v) > 30 else None
    days, v = daily_series(dc, ck, None, cut_day - 1, calendar="all")
    res["C"]["IS"]["dsr"] = dsr(v, sr_var) if len(v) > 30 else None
    res["verdicts"] = verdicts(res)
    (OUT / "results.json").write_text(json.dumps(_clean(res), indent=1, default=str), encoding="utf-8")
    if record:
        _record(res)
    return res


def _paired_sharpe_boot(a: np.ndarray, c: np.ndarray, block: float, n_boot: int = N_BOOT, seed: int = SEED) -> np.ndarray:
    from ai_trader.sim.resample import stationary_indices

    rng = np.random.default_rng(seed + 3)
    n = len(a)
    out = []
    for k in range(0, n_boot, 250):
        idx = stationary_indices(n, n, block, min(250, n_boot - k), rng)
        A, C = a[idx], c[idx]
        sa = A.mean(1) / np.maximum(A.std(1, ddof=1), 1e-12)
        sc = C.mean(1) / np.maximum(C.std(1, ddof=1), 1e-12)
        out.append((sc - sa) * math.sqrt(365))
    return np.concatenate(out)


def _v_mean(st_is: dict, st_ho: dict, std_ok: bool, p_is_adj: float, p_is_neg: float) -> tuple[str, str]:
    if st_is.get("n", 0) == 0:
        vi = "inconclusive"
    elif std_ok:
        vi = "supports"
    elif st_is["mean"] < 0 and p_is_neg < 0.05:
        vi = "contradicts"
    else:
        vi = "inconclusive"
    if st_ho.get("n", 0) >= 5 and vi == "supports" and st_ho["mean"] > 0 and st_ho.get("p_pos", 1) < 0.05:
        vh = "supports"
    elif st_ho.get("n", 0) >= 5 and st_ho["mean"] < 0 and st_ho.get("p_neg", 1) < 0.05:
        vh = "contradicts"
    else:
        vh = "inconclusive"
    return vi, vh


def verdicts(res: dict) -> dict:
    out = {}
    p = {k: res[f"{k}|base"]["IS"].get("p_pos", 1.0) for k in ("E1", "F4")}
    pn = {k: res[f"{k}|base"]["IS"].get("p_neg", 1.0) for k in ("E1", "F4")}
    hp, hn = holm(p), holm(pn)
    for k, hid in (("E1", "H-XTA-1"), ("F4", "H-XTA-2")):
        b = res[f"{k}|base"]
        st, ho = b["IS"], b["HO"]
        d = (st.get("dsr") or {}).get("dsr", 0.0) or 0.0
        sens = ["s_15x"] + (["s_cfd"] if k == "E1" else [])
        sens_ok = all(res[f"{k}|{s}"]["IS"].get("mean", -1) > 0 for s in sens)
        std = bool(st.get("n", 0) > 0 and st["mean"] > 0 and hp[k] < 0.05 and (st.get("book", {}).get("hac_t") or -1) > 0 and d >= 0.95 and sens_ok)
        vi, vh = _v_mean(st, ho, std, hp[k], hn[k])
        if k == "F4" and st.get("n", 0) < 100:
            vi = "inconclusive"
        out[hid] = {"IS": vi, "HO": vh, "holm_p_pos": hp[k], "holm_p_neg": hn[k], "dsr": d, "sens_ok": sens_ok, "std": std}
    c = res["H-XTA-3"]
    ci, ch = c.get("IS", {}), c.get("HO", {})
    vi = "supports" if ci.get("p_W1_pos", 1) < 0.05 and ci.get("d_W1", 0) > 0 else ("contradicts" if ci.get("p_W1_neg", 1) < 0.05 and ci.get("d_W1", 0) < 0 else "inconclusive")
    vh = ("supports" if vi == "supports" and ch.get("d_W1", 0) > 0 and ch.get("p_W1_pos", 1) < 0.05 else
          ("contradicts" if ch.get("d_W1", 0) < 0 and ch.get("p_W1_neg", 1) < 0.05 else "inconclusive"))
    out["H-XTA-3"] = {"IS": vi, "HO": vh}
    pc = {c_: res[f"E1|base|{c_}"]["IS"].get("p_pos", 1.0) for c_ in CLASSES}
    pcn = {c_: res[f"E1|base|{c_}"]["IS"].get("p_neg", 1.0) for c_ in CLASSES}
    hc, hcn = holm(pc), holm(pcn)
    out["H-XTA-4"] = {}
    for c_ in CLASSES:
        st, ho = res[f"E1|base|{c_}"]["IS"], res[f"E1|base|{c_}"]["HO"]
        s15 = res[f"E1|s_15x|{c_}"]["IS"].get("mean", -1)
        if st.get("n", 0) and st["mean"] > 0 and hc[c_] < 0.05 and s15 > 0:
            vi = "supports"
        elif st.get("n", 0) and st["mean"] < 0 and hcn[c_] < 0.05:
            vi = "contradicts"
        else:
            vi = "inconclusive"
        vh = ("supports" if vi == "supports" and ho.get("n", 0) >= 5 and ho["mean"] > 0 and ho.get("p_pos", 1) < 0.05 else
              ("contradicts" if ho.get("n", 0) >= 5 and ho["mean"] < 0 and ho.get("p_neg", 1) < 0.05 else "inconclusive"))
        out["H-XTA-4"][c_] = {"IS": vi, "HO": vh, "holm_p_pos": hc[c_], "holm_p_neg": hcn[c_]}
    return out


def _clean(o):
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (float, np.floating)):
        return float(o) if math.isfinite(float(o)) else None
    if isinstance(o, np.integer):
        return int(o)
    return o


def _record(res: dict) -> None:
    from ai_trader.research.hypotheses import record as _rec

    def record(hid, seg, verdict, m, note="", data=""):
        return _rec(hid, seg, verdict, _clean(m), note=note, data=data)

    v = res["verdicts"]
    data = "data/research/xta/results.json"

    def slim(st: dict) -> dict:
        b = st.get("book", {})
        return {k: st.get(k) for k in ("n", "mean", "median", "hit", "p_pos", "p_neg", "ci95", "long_n", "long_mean", "short_n", "short_mean", "hold_p90")} | \
            {"sharpe": b.get("sharpe"), "hac_t": b.get("hac_t"), "days": b.get("days")}

    for k, hid in (("E1", "H-XTA-1"), ("F4", "H-XTA-2")):
        b = res[f"{k}|base"]
        for seg, sk in (("llm_in_sample", "IS"), ("clean_holdout", "HO")):
            m = {"book": k, "segment_stats": slim(b[sk]), "verdict_inputs": v[hid], "n_trials": N_TRIALS}
            if sk == "IS":
                m["dsr"] = b["IS"].get("dsr")
                m["periods"] = {pn: slim(b[pn]) for pn in PERIODS}
                m["sensitivities_IS"] = {s: slim(res[f"{k}|{s}"]["IS"]) for s in (("s_close", "s_cfd", "s_15x") if k == "E1" else ("s_close", "s_15x"))}
            else:
                m["sensitivities_HO"] = {s: slim(res[f"{k}|{s}"]["HO"]) for s in (("s_close", "s_cfd", "s_15x") if k == "E1" else ("s_close", "s_15x"))}
            record(hid, seg, v[hid][sk], m, note=f"XTA spec A on {'40 ETFs daily (yfinance)' if k == 'E1' else 'BlackBull CFD 4h cache (TRX F)'}", data=data)
    c = res["H-XTA-3"]
    for seg, sk in (("llm_in_sample", "IS"), ("clean_holdout", "HO")):
        record("H-XTA-3", seg, v["H-XTA-3"][sk], {"window": c["window"], **c.get(sk, {}), "C": slim(res["C"][sk]), "w2_scale": c["w2_scale"]},
               note="crypto spec A (universe L) + E1 spec A vs crypto alone; W1 equal risk per trade", data=data)
    for c_ in CLASSES:
        b = res[f"E1|base|{c_}"]
        for seg, sk in (("llm_in_sample", "IS"), ("clean_holdout", "HO")):
            m = {"class": c_, "tickers": CLASSES[c_], **slim(b[sk]), "verdict_inputs": v["H-XTA-4"][c_]}
            if sk == "IS":
                m["pre2020"] = slim(b["pre2020"])
                m["2020_2026H1"] = slim(b["2020_2026H1"])
                m["s_15x_mean"] = res[f"E1|s_15x|{c_}"]["IS"].get("mean")
            record("H-XTA-4", seg, v["H-XTA-4"][c_][sk], m, note=f"class cell {c_} (Holm over 7 classes)", data=data)


# ====================================================================== H-XTA-1b (post-hoc, registered 5952a4d)
K_TIME = 4.0 / math.sqrt(6.0)


def zoo_time_daily():
    """zoo(1) with the three cfg_* variants' bar parameters divided by 6 (spec A's lookbacks in days on daily bars)."""
    from ai_trader.strategies.base import REGISTRY
    from ai_trader.strategies.trend_zoo import _wrap, zoo

    z = zoo(1)
    z["cfg_tsmom"] = _wrap("cfg_tsmom", REGISTRY["tsmom"](horizons=[4, 12, 40]))
    z["cfg_ema_stack"] = _wrap("cfg_ema_stack", REGISTRY["ema_stack"](fast=2, mid=8, slow=32))
    z["cfg_donchian_breakout"] = _wrap("cfg_donchian_breakout", REGISTRY["donchian_breakout"](entry_window=20, exit_window=8))
    return z


def run_1b() -> None:
    from ai_trader.strategies.trend_zoo import ensemble, lookback_bars

    ir = irx()
    zt = zoo_time_daily()
    trades, books = [], {}
    for tk, cls in CLASS_OF.items():
        f = etf_frame(tk)
        if f.height < 300:
            continue
        s0 = zoo_signal(f, 1)
        st = np.nan_to_num(ensemble(f, 1, variants=zt).to_numpy().astype(float))
        st[: min(len(st), lookback_bars(1))] = 0.0
        sig = f["sigma_risk_next"].cast(pl.Float64).fill_null(float("nan")).to_numpy()
        o, h, lo = f["open"].to_numpy(), f["high"].to_numpy(), f["low"].to_numpy()
        w_t = walk_next_open(o, h, lo, st, sig, stop_k=K_TIME)
        w_s = walk_next_open(o, h, lo, s0, sig, stop_k=K_TIME)
        cfgs = {"b_time": (w_t, e1_cost_fn(f, tk), e1_fin_fn(f, "irx", irx_ser=ir)),
                "b_stop": (w_s, e1_cost_fn(f, tk), e1_fin_fn(f, "irx", irx_ser=ir)),
                "b_time_cfd": (w_t, e1_cost_fn(f, tk), e1_fin_fn(f, "cfd")),
                "b_time_15x": (w_t, e1_cost_fn(f, tk, 1.5), e1_fin_fn(f, "irx", 1.5, irx_ser=ir))}
        for kind, (w, cf, ff) in cfgs.items():
            rows, daily = trade_rows(f, w, sym=tk, cls=cls, kind=kind, cost_fn=cf, fin_fn=ff)
            trades += [dict(r, book="E1") for r in rows]
            books[f"E1|{kind}|{tk}"] = daily
        print(tk, len(w_t["trades"]), len(w_s["trades"]), flush=True)
    pl.DataFrame(trades).write_parquet(OUT / "trades_1b.parquet")
    _write_books(books, OUT / "daily_1b.parquet")


def analyse_1b(record: bool = False) -> dict:
    t = pl.read_parquet(OUT / "trades_1b.parquet")
    d = pl.read_parquet(OUT / "daily_1b.parquet")
    base = json.loads((OUT / "results.json").read_text(encoding="utf-8"))
    cut_day = int(CUTOFF.timestamp() // 86400)
    keys = d["key"].unique().to_list()
    res: dict = {"n_trials": N_TRIALS + 2, "k_stop": K_TIME}
    for kind in ("b_time", "b_stop", "b_time_cfd", "b_time_15x"):
        tk = t.filter(pl.col("kind") == kind)
        ks = [k for k in keys if k.startswith(f"E1|{kind}|")]
        blk = max(5.0, float(np.quantile(tk["hold_days"].to_numpy(), 0.9)))
        out = {}
        for seg in ("ALL", "IS", "HO"):
            out[seg] = trade_stats(_seg(tk, seg), blk)
            lo, hi = (None, cut_day - 1) if seg == "IS" else ((cut_day, None) if seg == "HO" else (None, None))
            dd, v = daily_series(d, ks, lo, hi)
            out[seg]["book"] = book_stats(dd, v, 252.0, int(math.ceil(blk)))
        for pn, (a, b) in PERIODS.items():
            ts = tk.filter(((pl.col("entry_ms") >= a) if a else pl.lit(True)) & (pl.col("entry_ms") < b))
            stt = trade_stats(ts, blk)
            dd, v = daily_series(d, ks, None if a is None else a // DAY_MS, b // DAY_MS - 1)
            stt["book"] = book_stats(dd, v, 252.0, int(math.ceil(blk)))
            out[pn] = stt
        out["stop_share"] = float((tk["why"] == "stop").mean()) if tk.height else None
        if kind == "b_time":
            out["by_class_IS"] = {c: trade_stats(_seg(tk.filter(pl.col("cls") == c), "IS"), blk) for c in CLASSES}
            out["by_class_HO"] = {c: trade_stats(_seg(tk.filter(pl.col("cls") == c), "HO"), blk) for c in CLASSES}
            dd, v = daily_series(d, ks, None, cut_day - 1)
            out["IS"]["dsr"] = dsr(v, base.get("dsr_trial_var") or 0.0, N_TRIALS + 2)
        res[kind] = out
    b = res["b_time"]
    st, ho = b["IS"], b["HO"]
    dval = (st.get("dsr") or {}).get("dsr", 0.0) or 0.0
    sens_ok = res["b_time_cfd"]["IS"].get("mean", -1) > 0 and res["b_time_15x"]["IS"].get("mean", -1) > 0
    std = bool(st.get("n", 0) and st["mean"] > 0 and st.get("p_pos", 1) < 0.05 and (st["book"].get("hac_t") or -1) > 0 and dval >= 0.95 and sens_ok)
    vi, vh = _v_mean(st, ho, std, st.get("p_pos", 1.0), st.get("p_neg", 1.0))
    res["verdict"] = {"IS": vi, "HO": vh, "std": std, "dsr": dval, "sens_ok": sens_ok}
    (OUT / "results_1b.json").write_text(json.dumps(_clean(res), indent=1, default=str), encoding="utf-8")
    if record:
        from ai_trader.research.hypotheses import record as _rec

        def slim(x: dict) -> dict:
            bb = x.get("book", {})
            return {k: x.get(k) for k in ("n", "mean", "median", "hit", "p_pos", "p_neg", "ci95", "long_n", "long_mean", "short_n", "short_mean", "hold_p90", "stop_share")} |                 {"sharpe": bb.get("sharpe"), "hac_t": bb.get("hac_t"), "days": bb.get("days")}
        for seg, sk in (("llm_in_sample", "IS"), ("clean_holdout", "HO")):
            m = {"segment_stats": slim(b[sk]), "verdict_inputs": res["verdict"], "n_trials": N_TRIALS + 2, "post_hoc": True,
                 "sensitivities": {k: slim(res[k][sk]) for k in ("b_time_cfd", "b_time_15x")}, "sub_reading_stop_only": slim(res["b_stop"][sk])}
            if sk == "IS":
                m["dsr"] = b["IS"].get("dsr")
                m["periods"] = {pn: slim(b[pn]) for pn in PERIODS}
                m["by_class"] = {c: slim(v) for c, v in b["by_class_IS"].items()}
            else:
                m["by_class"] = {c: slim(v) for c, v in b["by_class_HO"].items()}
            _rec("H-XTA-1b", seg, res["verdict"][sk], _clean(m), note="POST-HOC (registered 5952a4d after H-XTA-1..4): spec A in daily time units on 40 ETFs",
                 data="data/research/xta/results_1b.json")
    return res


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    cmd = argv[0] if argv else "analyse"
    if cmd == "fetch":
        fetch()
    elif cmd == "crypto":
        run_crypto()
    elif cmd == "tradfi":
        print(json.dumps(run_tradfi(), indent=1))
    elif cmd == "run1b":
        run_1b()
    elif cmd == "analyse1b":
        r = analyse_1b(record="--record" in argv)
        print(json.dumps(_clean(r["verdict"]), indent=1))
    elif cmd == "analyse":
        r = analyse(record="--record" in argv)
        print(json.dumps(r["verdicts"], indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
