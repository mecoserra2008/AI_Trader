"""Live liquidity watcher: where the resting size sits ("liquidity spots") and what takers are doing to it.

User 2026-12-05 (after UAIUSDT +10% in minutes): "an agent looking at the liquidity spots live, building its own tools
to check it, up every 30 seconds". Monitoring prototype: PUBLIC Bybit v5 market endpoints only, no keys, never places
or cancels orders, never reads data/live, never touches SPYUSDT.

Usage (repo root):
    .venv/Scripts/python.exe scripts/liq_watch.py                          # loop every 30 s, default watchlist
    .venv/Scripts/python.exe scripts/liq_watch.py --once --symbols UAIUSDT,SOLUSDT,DOGEUSDT
    .venv/Scripts/python.exe scripts/liq_watch.py --until 2026-12-06T22:00:00Z --oi-hist
Options: --config (MM yaml, default config/mm_weekend_auto.yaml), --symbols (always watched, default UAIUSDT),
--interval 30, --max-symbols 12, --rps 6 (hard cap 8: the MM, collector and vol engine share the IP), --flag-sd 3.

Watchlist per pass (cap --max-symbols, in this priority): --symbols; MM symbols paused by scripts/mm_news_guard.py
(data/mm/control/PAUSE_<SYM> or manual.json "pause"); MM symbols whose |ret5| or |ret15| in data/mm/vol.json exceeds
--flag-sd x sigma_1m x sqrt(n), largest z first.

Per symbol: orderbook (200 levels), recent trades (1000, merged across passes), ticker, optional 5-min OI history.
  map    : the book is bucketed on a fixed absolute grid (bin = max(10 bp of mid, 1 tick), fixed at first sight so
           walls are comparable pass to pass); top 3 bid / ask bins by USD = "walls", with distance from mid in % and
           in sd (sd = sqrt(3 min) x the median of vol.json prior_1m / garch_1m / egarch_1m, i.e. the MM's quote-horizon
           sigma made robust to one model blowing up; fallback sqrt(3) x 1m realised sd from 120 klines)
  depth  : USD resting within +-0.5/1/2 % of mid ("+" = the 200-level book ends inside that band)
  imb1   : (bid - ask) / (bid + ask) of the USD depth within 1 %
  flow   : taker buy / sell USD and net delta over 30 s and 5 min (coverage in seconds when trades do not reach back),
           largest print, sweeps (same-side burst, gaps <= 250 ms, >= 3 price levels)
  walls  : each previous top wall is re-checked (line codes P/E/M/A + B/A side + price): PULLED (size fell >= 50 % and
           takers hitting it since the last pass cover < half the drop), EATEN (takers selling into a bid wall / buying
           into an ask wall at or through its bin cover >= half the drop), MOVED (the size reappears within 2 bins: a
           re-pegged ladder, no alert), ADDED (new top wall)
  push   : mid move since the last pass (>= 0.1 sd) and the nearest top wall it is heading into: "->ASK <px> +d%" =
           rising into that ask wall (and away from the bids), "->BID <px> -d%" = falling into that bid wall; "flat"

Output: logs/liq_watch_<YYYYMMDD>.log (and stdout), one line per symbol per pass starting "<UTC> <SYM>", plus lines
starting "LIQ_ALERT" for:
  WALL_NEAR   a top-3 wall >= 3x the median bin USD within 1 sd of mid (size that can stop / absorb a move right now);
              once per wall, again if it doubles or after 10 min
  WALL_PULLED a top wall (>= 2x median bin, within 3 sd) lost >= 50 % without being traded and did not just move
              (spoof / liquidity withdrawn)
  WALL_EATEN  a top wall (>= 2x median bin, within 3 sd) was absorbed by takers hitting it (the level is breaking)
  SWEEP       a same-side burst >= 3 levels with notional >= 5x the symbol's median 30-s taker volume (floor $5k;
              $50k before that median is known)
  OI_JUMP     open interest changed >= 2 % since the previous pass
  FUND_FLIP   funding rate changed sign since the previous pass
State: data/mm/liq_watch.json (latest structured state, overwritten atomically each pass).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import sys
import threading
import time
import urllib.error
import urllib.request
from collections import deque
from datetime import UTC, datetime
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
CONTROL = ROOT / "data" / "mm" / "control"
VOL = ROOT / "data" / "mm" / "vol.json"
STATE_OUT = ROOT / "data" / "mm" / "liq_watch.json"
LOGS = ROOT / "logs"
API = "https://api.bybit.com/v5/market"
UA = {"User-Agent": "AI_Trader liq_watch (public market data)"}
FORBIDDEN = {"SPYUSDT"}  # the user's own position: never watched
BANDS = (0.005, 0.01, 0.02)
TRADE_KEEP_S = 360
BURST_GAP_MS = 250

try:  # PYTHONIOENCODING-safe: output is ASCII anyway, never crash on a console codec
    sys.stdout.reconfigure(errors="replace")  # type: ignore[attr-defined]
except Exception:
    pass


def now_s() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


class Out:
    def __init__(self) -> None:
        LOGS.mkdir(parents=True, exist_ok=True)

    def line(self, s: str) -> None:
        s = s.encode("ascii", "replace").decode("ascii")
        print(s, flush=True)
        try:
            with open(LOGS / f"liq_watch_{datetime.now(UTC):%Y%m%d}.log", "a", encoding="utf-8", newline="\n") as f:
                f.write(s + "\n")
        except OSError:
            pass


OUT = Out()


class Limiter:
    """Simple spacing limiter: at most `rps` public requests per second from this process."""

    def __init__(self, rps: float) -> None:
        self.gap = 1.0 / max(0.5, min(rps, 8.0))
        self.t = 0.0
        self.lock = threading.Lock()

    def wait(self) -> None:
        with self.lock:
            dt = self.t + self.gap - time.monotonic()
            if dt > 0:
                time.sleep(dt)
            self.t = time.monotonic()


LIM = Limiter(6.0)


def get(path: str, **params) -> dict | None:
    q = f"{API}/{path}?" + "&".join(f"{k}={v}" for k, v in params.items())
    for attempt in range(2):
        LIM.wait()
        try:
            with urllib.request.urlopen(urllib.request.Request(q, headers=UA), timeout=10) as r:
                d = json.load(r)
            if d.get("retCode") == 0:
                return d.get("result") or {}
            OUT.line(f"{now_s()} API_ERR {path} {params.get('symbol', '')} retCode={d.get('retCode')} {str(d.get('retMsg'))[:80]}")
            if d.get("retCode") == 10006:  # rate limit: back off
                time.sleep(2.0)
                continue
            return None
        except (urllib.error.URLError, TimeoutError, OSError, ValueError) as e:
            if attempt == 1:
                OUT.line(f"{now_s()} API_ERR {path} {params.get('symbol', '')} {type(e).__name__}: {str(e)[:80]}")
            time.sleep(0.5)
    return None


def fmt_usd(x: float) -> str:
    a = abs(x)
    s = "-" if x < 0 else ""
    if a >= 1e9:
        return f"{s}{a / 1e9:.2f}B"
    if a >= 1e6:
        return f"{s}{a / 1e6:.2f}M"
    if a >= 1e3:
        return f"{s}{a / 1e3:.1f}k"
    return f"{s}{a:.0f}"


def fmt_px(p: float) -> str:
    return f"{p:.6g}" if p < 1000 else f"{p:.2f}"


# ---------------------------------------------------------------- watchlist


def load_mm_symbols(cfg: Path) -> list[str]:
    try:
        return [s.upper() for s in yaml.safe_load(cfg.read_text(encoding="utf-8")).get("symbols", [])]
    except Exception as e:
        OUT.line(f"{now_s()} WARN config {cfg}: {e}")
        return []


def load_vol() -> dict:
    try:
        return json.loads(VOL.read_text(encoding="utf-8"))
    except Exception:
        return {}


def paused_symbols() -> set[str]:
    out: set[str] = set()
    try:
        for p in CONTROL.glob("PAUSE_*"):
            out.add(p.name[len("PAUSE_"):].upper())
    except OSError:
        pass
    try:
        m = json.loads((CONTROL / "manual.json").read_text(encoding="utf-8"))
        out.update(s.upper() for s in m.get("pause", []) if isinstance(s, str))
    except Exception:
        pass
    return out


def watchlist(a, vol: dict) -> list[tuple[str, str]]:
    mm = load_mm_symbols(ROOT / a.config)
    mmset = set(mm)
    picks: dict[str, list[str]] = {}
    order: list[str] = []

    def add(sym: str, why: str) -> None:
        if sym in FORBIDDEN or not sym:
            return
        if sym not in picks:
            picks[sym] = []
            order.append(sym)
        if why not in picks[sym]:
            picks[sym].append(why)

    for s in a.symbols:
        add(s, "cli")
    for s in sorted(paused_symbols()):
        if s in mmset:
            add(s, "paused")
    flagged = []
    for s in mm:
        v = vol.get(s) or {}
        s1 = robust_1m(v)
        if s1 <= 0:
            continue
        z5 = (v.get("ret5") or 0.0) / (s1 * math.sqrt(5))
        z15 = (v.get("ret15") or 0.0) / (s1 * math.sqrt(15))
        z = max(abs(z5), abs(z15))
        if z >= a.flag_sd:
            flagged.append((z, s, z5, z15))
    for z, s, z5, z15 in sorted(flagged, reverse=True):
        add(s, f"flag{z5:+.1f}/{z15:+.1f}sd")
    return [(s, ",".join(picks[s])) for s in order[: a.max_symbols]]


# ---------------------------------------------------------------- per-symbol state


class SymState:
    def __init__(self) -> None:
        self.bin_w: float | None = None
        self.trades: dict[str, tuple[int, float, float, int]] = {}  # execId -> (ms, px, usd, +1 buy / -1 sell)
        self.last_trade_ms = 0
        self.vol30_hist: deque[float] = deque(maxlen=240)
        self.prev: dict | None = None  # previous pass summary
        self.prev_t = 0.0
        self.sd_fallback: tuple[float, float] | None = None  # (sd fraction, fetched at)
        self.near_alerted: dict[tuple[str, int], tuple[float, float]] = {}  # (side, bin) -> (usd, time) of last WALL_NEAR


STATES: dict[str, SymState] = {}


def robust_1m(v: dict) -> float:
    """1m sigma from vol.json, robust to one model blowing up: median of prior / GARCH / EGARCH (sigma_1m otherwise).
    (2026-12-05 12:34: UAIUSDT egarch_1m = 0.60 pushed sigma_1m to 9.4 % / min; the median keeps 1.5 %.)"""
    comps = [float(v[k]) for k in ("prior_1m", "garch_1m", "egarch_1m") if v.get(k)]
    if len(comps) >= 2:
        return statistics.median(comps)
    return float(v.get("sigma_1m") or 0.0)


def symbol_sd(sym: str, vol: dict, st: SymState) -> tuple[float, str]:
    v = vol.get(sym) or {}
    s1 = robust_1m(v)
    if s1 > 0:
        return s1 * math.sqrt(float(v.get("horizon_min") or 3.0)), "vol"
    if st.sd_fallback and time.time() - st.sd_fallback[1] < 600:
        return st.sd_fallback[0], "kl"
    r = get("kline", category="linear", symbol=sym, interval=1, limit=120)
    sd = 0.0
    if r and r.get("list"):
        c = [float(x[4]) for x in sorted(r["list"], key=lambda x: int(x[0]))]
        rets = [math.log(c[i] / c[i - 1]) for i in range(1, len(c)) if c[i - 1] > 0 and c[i] > 0]
        if len(rets) > 10:
            sd = statistics.pstdev(rets) * math.sqrt(3)
    sd = max(sd, 0.002)
    st.sd_fallback = (sd, time.time())
    return sd, "kl"


def bin_book(levels: list[list[str]], w: float) -> dict[int, list[float]]:
    """Absolute-grid bins: key -> [usd, size-weighted price numerator, size]."""
    out: dict[int, list[float]] = {}
    for p_s, q_s in levels:
        p, q = float(p_s), float(q_s)
        if p <= 0 or q <= 0:
            continue
        k = int(math.floor(p / w))
        b = out.setdefault(k, [0.0, 0.0, 0.0])
        b[0] += p * q
        b[1] += p * q
        b[2] += q
    return out


def depth_bands(levels: list[list[str]], mid: float, side: int) -> tuple[list[float], list[bool]]:
    usd = [0.0] * len(BANDS)
    for p_s, q_s in levels:
        p, q = float(p_s), float(q_s)
        d = (p - mid) / mid * side
        for i, b in enumerate(BANDS):
            if 0 <= d <= b:
                usd[i] += p * q
    far = (float(levels[-1][0]) - mid) / mid * side if levels else 0.0
    return usd, [far < b for b in BANDS]


def sweeps_of(trades: list[tuple[int, float, float, int]]) -> list[dict]:
    """Same-side bursts (gap <= BURST_GAP_MS) touching >= 3 distinct prices."""
    out = []
    cur: list[tuple[int, float, float, int]] = []

    def flush() -> None:
        if len(cur) >= 2:
            pxs = {t[1] for t in cur}
            if len(pxs) >= 3:
                out.append({"ms": cur[0][0], "side": "BUY" if cur[0][3] > 0 else "SELL", "usd": sum(t[2] for t in cur),
                            "levels": len(pxs), "from": cur[0][1], "to": cur[-1][1], "n": len(cur)})

    for t in trades:
        if cur and (t[3] != cur[-1][3] or t[0] - cur[-1][0] > BURST_GAP_MS):
            flush()
            cur = []
        cur.append(t)
    flush()
    return out


def analyse(sym: str, why: str, vol: dict, a) -> tuple[str, list[str], dict] | None:
    st = STATES.setdefault(sym, SymState())
    ob = get("orderbook", category="linear", symbol=sym, limit=200)
    tr = get("recent-trade", category="linear", symbol=sym, limit=1000)
    tk = get("tickers", category="linear", symbol=sym)
    oih = get("open-interest", category="linear", symbol=sym, intervalTime="5min", limit=4) if a.oi_hist else None
    if not ob or not ob.get("b") or not ob.get("a"):
        OUT.line(f"{now_s()} {sym} no book (skipped)")
        return None
    bids, asks = ob["b"], ob["a"]
    bb, ba = float(bids[0][0]), float(asks[0][0])
    mid = 0.5 * (bb + ba)
    spread_bp = (ba - bb) / mid * 1e4
    tick = min((abs(float(bids[i][0]) - float(bids[i + 1][0])) for i in range(min(20, len(bids) - 1))), default=0.0) or (ba - bb)
    if st.bin_w is None or st.bin_w < tick or abs(math.log(mid * 0.001 / st.bin_w)) > math.log(3):
        st.bin_w = max(mid * 0.001, tick) if tick > 0 else mid * 0.001
        st.prev = None  # grid changed: walls are not comparable
    w = st.bin_w
    sd, sd_src = symbol_sd(sym, vol, st)
    tnow = time.time()
    prev = st.prev if (st.prev and tnow - st.prev_t < max(3 * a.interval, 120)) else None

    # ---- trades (merge with the buffer, dedup by execId)
    new_list = (tr or {}).get("list") or []
    gap = False
    if new_list:
        oldest_new = min(int(x["time"]) for x in new_list)
        gap = st.last_trade_ms > 0 and oldest_new > st.last_trade_ms
        for x in new_list:
            eid = x.get("execId")
            if not eid or eid in st.trades:
                continue
            p, q = float(x["price"]), float(x["size"])
            st.trades[eid] = (int(x["time"]), p, p * q, 1 if x.get("side") == "Buy" else -1)
    now_ms = int(tnow * 1000)
    cutoff = now_ms - TRADE_KEEP_S * 1000
    st.trades = {k: v for k, v in st.trades.items() if v[0] >= cutoff}
    trades = sorted(st.trades.values())
    prev_last = st.last_trade_ms
    if trades:
        st.last_trade_ms = max(st.last_trade_ms, trades[-1][0])
    oldest = trades[0][0] if trades else now_ms

    def flow(sec: int) -> tuple[float, float, int]:
        lo = now_ms - sec * 1000
        b = sum(t[2] for t in trades if t[0] >= lo and t[3] > 0)
        s = sum(t[2] for t in trades if t[0] >= lo and t[3] < 0)
        cov = min(sec, int((now_ms - max(lo, oldest)) / 1000))
        return b, s, cov

    b30, s30, cov30 = flow(30)
    b5, s5, cov5 = flow(300)
    if cov30 >= 25:
        st.vol30_hist.append(b30 + s30)
    # 30-s bins inside the buffer improve the median before history accumulates
    bins30: dict[int, float] = {}
    for t in trades:
        bins30[t[0] // 30000] = bins30.get(t[0] // 30000, 0.0) + t[2]
    full = [v for k, v in bins30.items() if oldest // 30000 < k < now_ms // 30000]
    if trades:
        full += [0.0] * max(0, (now_ms // 30000 - oldest // 30000 - 1) - len(full))  # empty 30-s bins count
    med_pool = list(st.vol30_hist) + full
    med30 = statistics.median(med_pool) if len(med_pool) >= 3 else None
    sweep_thr = max(5.0 * med30, 5000.0) if med30 else 50000.0
    recent = [t for t in trades if t[0] >= now_ms - 300_000]
    biggest = max(recent, key=lambda t: t[2]) if recent else None
    sw_all = sweeps_of(recent)
    sw_new = [s for s in sw_all if s["ms"] > prev_last and s["usd"] >= sweep_thr] if prev_last else [s for s in sw_all if s["usd"] >= sweep_thr]

    # ---- book map
    bbins = bin_book(bids, w)
    abins = bin_book(asks, w)
    all_usd = [v[0] for v in bbins.values()] + [v[0] for v in abins.values()]
    med_bin = statistics.median(all_usd) if all_usd else 0.0

    def walls(bins: dict[int, list[float]], side: int) -> list[dict]:
        out = []
        for k, (usd, pnum, q) in sorted(bins.items(), key=lambda kv: -kv[1][0])[:3]:
            px = pnum / q if q else k * w
            d = (px - mid) / mid
            out.append({"k": k, "px": px, "usd": usd, "dpct": d * 100, "dsd": d / sd if sd else 0.0,
                        "x_med": usd / med_bin if med_bin else 0.0, "side": "BID" if side > 0 else "ASK"})
        return out

    wb, wa = walls(bbins, 1), walls(abins, -1)
    db, tb = depth_bands(bids, mid, -1)
    da, ta = depth_bands(asks, mid, 1)
    imb1 = (db[1] - da[1]) / (db[1] + da[1]) if db[1] + da[1] > 0 else 0.0
    lo_bid, hi_ask = float(bids[-1][0]), float(asks[-1][0])

    alerts: list[str] = []
    ts = now_s()

    # WALL_NEAR: a top-3 wall >= 3x the median bin within 1 sd of mid; once per wall (again if it doubles / after 10 min)
    for wl in wb + wa:
        if wl["x_med"] >= 3 and abs(wl["dsd"]) <= 1:
            key = (wl["side"], wl["k"])
            last = st.near_alerted.get(key)
            if last and wl["usd"] < 2 * last[0] and tnow - last[1] < 600:
                continue
            st.near_alerted[key] = (wl["usd"], tnow)
            alerts.append(f"LIQ_ALERT {ts} {sym} WALL_NEAR {wl['side']} ${fmt_usd(wl['usd'])} @{fmt_px(wl['px'])} "
                          f"({wl['dpct']:+.2f}%, {wl['dsd']:+.2f}sd) = {wl['x_med']:.1f}x median bin")
    st.near_alerted = {k3: v3 for k3, v3 in st.near_alerted.items() if tnow - v3[1] < 600}

    # wall changes vs the previous pass
    changes: list[str] = []
    if prev:
        cur_keys = {("BID", wl["k"]) for wl in wb} | {("ASK", wl["k"]) for wl in wa}
        trades_since = [t for t in trades if t[0] > prev["last_trade_ms"]]
        for pw in prev["walls"]:
            side, k = pw["side"], pw["k"]
            bins = bbins if side == "BID" else abins
            now_usd = bins.get(k, [0.0])[0]
            if now_usd >= 0.5 * pw["usd"]:
                continue
            bin_lo, bin_hi = k * w, (k + 1) * w
            if side == "BID" and bin_hi < lo_bid or side == "ASK" and bin_lo > hi_ask:
                continue  # left the 200-level window: unknown
            # taker volume that hit this wall: sells at / below the bid bin's top, buys at / above the ask bin's bottom
            if side == "BID":
                traded_in = sum(t[2] for t in trades_since if t[3] < 0 and t[1] < bin_hi)
            else:
                traded_in = sum(t[2] for t in trades_since if t[3] > 0 and t[1] >= bin_lo)
            drop = pw["usd"] - now_usd
            kind = "EATEN" if traded_in >= 0.5 * drop else "PULLED"
            if kind == "PULLED" and any(bins.get(k + j, [0.0])[0] >= 0.5 * pw["usd"] for j in (-2, -1, 1, 2)):
                changes.append(f"M{side[0]}{fmt_px(pw['px'])}")  # re-pegged ladder: the size moved <= 2 bins, not pulled
                continue
            changes.append(f"{kind[0]}{side[0]}{fmt_px(pw['px'])}")
            if pw["usd"] >= 2 * prev["med_bin"] and abs(pw["dsd"]) <= 3:
                alerts.append(f"LIQ_ALERT {ts} {sym} WALL_{kind} {side} @{fmt_px(pw['px'])} ${fmt_usd(pw['usd'])} -> "
                              f"${fmt_usd(now_usd)} (taker hit ${fmt_usd(traded_in)}, mid {fmt_px(prev['mid'])}->{fmt_px(mid)})")
        prev_keys = {(pw["side"], pw["k"]) for pw in prev["walls"]}
        for wl in wb + wa:
            if (wl["side"], wl["k"]) not in prev_keys:
                changes.append(f"A{wl['side'][0]}{fmt_px(wl['px'])}")
        _ = cur_keys

    # push into / away from the nearest top wall
    push = ""
    if prev and wb and wa:
        dmid = (mid - prev["mid"]) / prev["mid"]
        if sd and abs(dmid) >= 0.1 * sd:
            if dmid > 0:
                tgt = min(wa, key=lambda x: x["dpct"])
                push = f"->ASK {fmt_px(tgt['px'])} {tgt['dpct']:+.2f}%"
            else:
                tgt = max(wb, key=lambda x: x["dpct"])
                push = f"->BID {fmt_px(tgt['px'])} {tgt['dpct']:+.2f}%"
            push += f" (mid {dmid * 100:+.2f}% = {dmid / sd:+.1f}sd)"
        else:
            push = "flat"

    # ---- ticker: OI, funding
    t0 = ((tk or {}).get("list") or [{}])[0]

    def f(key: str) -> float | None:
        try:
            return float(t0[key]) if t0.get(key) not in (None, "") else None
        except (TypeError, ValueError):
            return None

    oi, oiv, fund, mark, idx, ch24 = f("openInterest"), f("openInterestValue"), f("fundingRate"), f("markPrice"), f("indexPrice"), f("price24hPcnt")
    oi_ch = None
    if prev and oi and prev.get("oi"):
        oi_ch = oi / prev["oi"] - 1
        if abs(oi_ch) >= 0.02:
            alerts.append(f"LIQ_ALERT {ts} {sym} OI_JUMP {oi_ch * 100:+.2f}% in {tnow - st.prev_t:.0f}s "
                          f"({fmt_usd(prev['oi'])} -> {fmt_usd(oi)} contracts, ${fmt_usd(oiv or 0)})")
    if prev and fund is not None and prev.get("fund") is not None and fund * prev["fund"] < 0:
        alerts.append(f"LIQ_ALERT {ts} {sym} FUND_FLIP {prev['fund'] * 100:+.4f}% -> {fund * 100:+.4f}%")
    oi5 = ""
    if oih and oih.get("list") and len(oih["list"]) >= 2:
        L = sorted(oih["list"], key=lambda x: int(x["timestamp"]))
        try:
            o_last, o_prev, o_first = float(L[-1]["openInterest"]), float(L[-2]["openInterest"]), float(L[0]["openInterest"])
            oi5 = f" oi5m={(o_last / o_prev - 1) * 100:+.2f}% oi{5 * (len(L) - 1)}m={(o_last / o_first - 1) * 100:+.2f}%"
        except (KeyError, ValueError, ZeroDivisionError):
            pass

    for s in sw_new:
        alerts.append(f"LIQ_ALERT {ts} {sym} SWEEP {s['side']} ${fmt_usd(s['usd'])} {s['levels']} levels "
                      f"{fmt_px(s['from'])}->{fmt_px(s['to'])} ({s['n']} prints, thr ${fmt_usd(sweep_thr)})")

    # ---- line
    v = vol.get(sym) or {}
    s1 = robust_1m(v)
    rz = ""
    if s1 and v.get("ret5") is not None:
        rz = f" r5={v['ret5'] / (s1 * math.sqrt(5)):+.1f}sd r15={(v.get('ret15') or 0.0) / (s1 * math.sqrt(15)):+.1f}sd"

    def dep(u: list[float], trunc: list[bool]) -> str:
        return "/".join(fmt_usd(x) + ("+" if t else "") for x, t in zip(u, trunc))

    def wl_s(ws: list[dict]) -> str:
        return " ".join(f"{fmt_px(x['px'])}({x['dpct']:+.2f}%,{x['dsd']:+.1f}sd)${fmt_usd(x['usd'])}" for x in ws)

    big = f" big=${fmt_usd(biggest[2])}{'B' if biggest[3] > 0 else 'S'}@{fmt_px(biggest[1])}" if biggest else ""
    c5 = "" if cov5 >= 295 else f"({cov5}s)"
    c30 = "" if cov30 >= 29 else f"({cov30}s)"
    basis = f" mk-ix={(mark / idx - 1) * 1e4:+.0f}bp" if mark and idx else ""
    line = (f"{ts} {sym} mid={fmt_px(mid)} spr={spread_bp:.1f}bp sd={sd * 100:.2f}%{'' if sd_src == 'vol' else '(kl)'}{rz}"
            f" | dep.5/1/2% B={dep(db, tb)} A={dep(da, ta)} imb1={imb1:+.2f}"
            f" | BIDW {wl_s(wb)} | ASKW {wl_s(wa)} | medbin=${fmt_usd(med_bin)}"
            f" | 30s{c30} b/s={fmt_usd(b30)}/{fmt_usd(s30)} d={fmt_usd(b30 - s30)} 5m{c5} d={fmt_usd(b5 - s5)}"
            f" vol={fmt_usd(b5 + s5)}{big} sw={len(sw_new)}{'(gap)' if gap else ''}"
            f" | OI={fmt_usd(oiv or 0)}{'' if oi_ch is None else f'({oi_ch * 100:+.2f}%)'}{oi5}"
            f" fund={'' if fund is None else f'{fund * 100:+.4f}%'}{basis}"
            f" 24h={'' if ch24 is None else f'{ch24 * 100:+.1f}%'}"
            f" | walls {' '.join(changes) if changes else '-'} | push {push or 'n/a'} | why={why}")

    st.prev = {"mid": mid, "walls": wb + wa, "med_bin": med_bin, "oi": oi, "fund": fund, "last_trade_ms": st.last_trade_ms}
    st.prev_t = tnow
    state = {"ts": ts, "why": why, "mid": mid, "spread_bp": round(spread_bp, 2), "sd": sd, "sd_src": sd_src, "bin_w": w,
             "depth_usd": {"bid": [round(x) for x in db], "ask": [round(x) for x in da], "bands_pct": [b * 100 for b in BANDS]},
             "imb1": round(imb1, 4), "median_bin_usd": round(med_bin),
             "walls": [{k2: (round(v2, 6) if isinstance(v2, float) else v2) for k2, v2 in x.items() if k2 != "k"} for x in wb + wa],
             "wall_changes": changes, "push": push,
             "flow": {"buy30": round(b30), "sell30": round(s30), "cov30_s": cov30, "buy5m": round(b5), "sell5m": round(s5),
                      "cov5m_s": cov5, "largest": None if not biggest else {"usd": round(biggest[2]), "px": biggest[1],
                                                                            "side": "BUY" if biggest[3] > 0 else "SELL"},
                      "sweeps_new": sw_new, "sweep_thr_usd": round(sweep_thr), "median30_usd": None if med30 is None else round(med30)},
             "oi": oi, "oi_value": oiv, "oi_change": oi_ch, "funding": fund, "mark": mark, "index": idx, "chg24h": ch24,
             "alerts": alerts}
    return line, alerts, state


def write_state(states: dict) -> None:
    try:
        STATE_OUT.parent.mkdir(parents=True, exist_ok=True)
        tmp = STATE_OUT.with_suffix(".json.tmp")
        tmp.write_text(json.dumps({"ts": now_s(), "symbols": states}, separators=(",", ":"), default=str), encoding="utf-8")
        os.replace(tmp, STATE_OUT)
    except OSError as e:
        OUT.line(f"{now_s()} WARN state write: {e}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="config/mm_weekend_auto.yaml")
    ap.add_argument("--symbols", default="UAIUSDT", help="comma list, always watched")
    ap.add_argument("--interval", type=float, default=30.0)
    ap.add_argument("--max-symbols", type=int, default=12)
    ap.add_argument("--rps", type=float, default=6.0)
    ap.add_argument("--flag-sd", type=float, default=3.0)
    ap.add_argument("--oi-hist", action="store_true", help="also pull 5-min open-interest history (+1 request/symbol)")
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--until", default=None, help="RFC3339 UTC stop time, e.g. 2026-12-06T22:00:00Z")
    a = ap.parse_args()
    a.symbols = [s.strip().upper() for s in a.symbols.split(",") if s.strip() and s.strip().upper() not in FORBIDDEN]
    global LIM
    LIM = Limiter(a.rps)
    until = datetime.fromisoformat(a.until.replace("Z", "+00:00")).timestamp() if a.until else None
    OUT.line(f"{now_s()} liq_watch start interval={a.interval}s rps<={min(a.rps, 8)} max={a.max_symbols} cli={','.join(a.symbols)}"
             f" until={a.until or '-'} (public endpoints only, no orders)")
    latest: dict = {}
    while True:
        t0 = time.time()
        try:
            vol = load_vol()
            wl = watchlist(a, vol)
            for sym, why in wl:
                try:
                    res = analyse(sym, why, vol, a)
                except Exception as e:  # never crash the loop on one symbol
                    OUT.line(f"{now_s()} {sym} ERROR {type(e).__name__}: {str(e)[:120]}")
                    continue
                if res is None:
                    continue
                line, alerts, state = res
                OUT.line(line)
                for al in alerts:
                    OUT.line(al)
                latest[sym] = state
            watched = {s for s, _ in wl}
            for s in list(latest):  # keep the state small: drop names off the list for > 10 min
                if s not in watched and time.time() - STATES.get(s, SymState()).prev_t > 600:
                    latest.pop(s, None)
                    STATES.pop(s, None)
            write_state(latest)
        except Exception as e:
            OUT.line(f"{now_s()} PASS_ERROR {type(e).__name__}: {str(e)[:160]}")
        if a.once or (until and time.time() >= until):
            break
        dt = a.interval - (time.time() - t0)
        if until:
            dt = min(dt, until - time.time())
        if dt > 0:
            time.sleep(dt)
    OUT.line(f"{now_s()} liq_watch stop")


if __name__ == "__main__":
    main()
