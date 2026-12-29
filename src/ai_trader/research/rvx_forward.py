"""H-RVX-F forward shadow (block RVX, registered 10e631d): PAPER ONLY. Every hour, the frozen M0 (VOLTF log-HAR + diurnal,
per asset, Bybit 5m RV) and M2 (pooled ridge on 48 hourly Binance 1m log RVs + hour-of-day) 4h forecasts for the T1-T3
symbols, from public REST klines (no keys, no private endpoint, no orders); the realised Bybit 5m RV is filled in once the
4h window has closed. Day-60 read: one-sided DM on daily-averaged QLIKE (NW lag 5, HLN), as in the backtest.

    .venv/Scripts/python.exe -m ai_trader.research.rvx_forward symbols     # offline: forward symbol list from the frozen fits
    .venv/Scripts/python.exe -m ai_trader.research.rvx_forward cycle       # one cycle (idempotent per origin hour)
    .venv/Scripts/python.exe -m ai_trader.research.rvx_forward loop        # cycle every hour at hh:05 UTC (foreground)
    .venv/Scripts/python.exe -m ai_trader.research.rvx_forward read        # forward DM so far (day 60 = the verdict)

Not started by the RVX run and not part of scripts/ops/desk_start.sh. Files: data/models/rvx/{m0_4h,m2_4h,forward_symbols}.json
(frozen inputs), data/research/rvx/forward/{forecasts,realised}.jsonl and cache/ (rolling kline closes, ~8 days).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import threading
import time
import urllib.parse
import urllib.request
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from ai_trader.research import rvx_core as K

ROOT = Path(__file__).resolve().parents[3]
MODELS = ROOT / "data" / "models" / "rvx"
FWD = ROOT / "data" / "research" / "rvx" / "forward"
BYBIT = "https://api.bybit.com"
BINANCE = "https://fapi.binance.com"
ALLOWED = {BYBIT: frozenset({"/v5/market/kline"}), BINANCE: frozenset({"/fapi/v1/klines"})}
UA = "AI_Trader research (RVX forward shadow, public klines)"
M5, M1 = 300_000, 60_000
HIST_H = 170                          # hours of Bybit 5m history kept (M0 needs 168 h)
BN_H = 50                             # hours of Binance 1m history kept (M2 needs 48 h)
H = 4
FORWARD_DAYS = 60


# ------------------------------------------------------------------ public GET (whitelisted)


class Http:
    def __init__(self, get_raw: Callable[[str], bytes] | None = None, min_gap: float = 0.12, timeout: float = 15.0, attempts: int = 3):
        self._get_raw, self.min_gap, self.timeout, self.attempts = get_raw, min_gap, timeout, attempts
        self._lock, self._last, self.calls = threading.Lock(), 0.0, 0

    def get(self, base: str, path: str, params: dict) -> object:
        if base not in ALLOWED or path not in ALLOWED[base]:
            raise PermissionError(f"not a whitelisted public endpoint: {base}{path}")
        url = f"{base}{path}?{urllib.parse.urlencode(params)}"
        err = None
        for i in range(self.attempts):
            with self._lock:
                wait = self._last + self.min_gap - time.monotonic()
                if wait > 0:
                    time.sleep(wait)
                self._last = time.monotonic()
                self.calls += 1
            try:
                if self._get_raw is not None:
                    raw = self._get_raw(url)
                else:
                    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": UA}), timeout=self.timeout) as r:
                        raw = r.read()
                return json.loads(raw)
            except Exception as e:  # noqa: BLE001
                err = e
                time.sleep(1.0 + 2 * i)
        raise RuntimeError(f"GET failed {url}: {err}")


def _ok_bybit(d: object) -> bool:
    return isinstance(d, dict) and d.get("retCode", 0) == 0 and isinstance(d.get("result"), dict)


def bybit_5m(http: Http, sym: str, start: int, end: int, tries: int = 3) -> dict[int, float]:
    """Closed Bybit linear 5m closes {bar open ms: close} with open in [start, end). A page whose retCode is not 0 (e.g. a
    rate-limit reply with an empty list) is retried and then raises (fix 2026-12-22: it used to be skipped silently,
    leaving a hole)."""
    out, cur = {}, start
    while cur < end:
        params = {"category": "linear", "symbol": sym, "interval": "5", "start": cur, "end": min(end, cur + 1000 * M5) - 1, "limit": 1000}
        d = None
        for i in range(tries):
            d = http.get(BYBIT, "/v5/market/kline", params)
            if _ok_bybit(d):
                break
            time.sleep(1.0 + 2 * i)
        else:
            raise RuntimeError(f"Bybit kline {sym}: retCode {d.get('retCode') if isinstance(d, dict) else d!r}")
        for r in d["result"].get("list") or []:
            t = int(r[0])
            if start <= t < end:
                out[t] = float(r[4])
        cur += 1000 * M5
    return out


def binance_1m(http: Http, sym: str, start: int, end: int, tries: int = 3) -> dict[int, float]:
    """Closed Binance USD-M 1m closes {bar open ms: close} with open in [start, end). A non-list reply (an error object) is
    retried and then raises (fix 2026-12-22: it used to be skipped silently)."""
    out, cur = {}, start
    while cur < end:
        params = {"symbol": sym, "interval": "1m", "startTime": cur, "endTime": min(end, cur + 1500 * M1) - 1, "limit": 1500}
        rows = None
        for i in range(tries):
            rows = http.get(BINANCE, "/fapi/v1/klines", params)
            if isinstance(rows, list):
                break
            time.sleep(1.0 + 2 * i)
        else:
            raise RuntimeError(f"Binance klines {sym}: {str(rows)[:120]}")
        for r in rows:
            t = int(r[0])
            if start <= t < end:
                out[t] = float(r[4])
        cur += 1500 * M1
    return out


# ------------------------------------------------------------------ hourly RV (R2b definitions)


def hourly_rv(closes: dict[int, float], bar_ms: int, h0: int, nh: int, need: int) -> np.ndarray:
    """RV of hours h0 + k h (k < nh) = sum of squared consecutive-bar log returns of the bars opening in the hour (the
    first return uses the previous hour's last close); NaN unless >= need returns are finite (Bybit 12 / 12, Binance 57 / 60)."""
    per = K.HOUR // bar_ms
    n = nh * per
    c = np.full(n + 1, np.nan)                                     # index 0 = the bar before the first hour
    for t, v in closes.items():
        j = (t - h0) // bar_ms + 1
        if 0 <= j <= n and v > 0:
            c[j] = v
    r = np.diff(np.log(c))
    R = r.reshape(nh, per)
    cnt = np.isfinite(R).sum(1)
    return np.where(cnt >= need, np.nansum(R * R, 1), np.nan)


def features(origin: int, rv_by: np.ndarray, rv_bn: np.ndarray) -> dict[str, np.ndarray]:
    """M0 / M2 regressors at `origin` from hourly arrays whose last element is the hour [origin - 1h, origin): the backtest's
    rvx_core.designs on the same arrays, last row."""
    from ai_trader.research.voltf_vol import calendar_flags

    n = len(rv_by)
    org = origin - (n - 1 - np.arange(n)) * K.HOUR
    a, b = calendar_flags(np.array([origin]))
    cal = np.zeros((n, 2))
    cal[-1] = [a[0], b[0]]
    X = K.designs(H, org, rv_by, rv_bn, np.zeros(n), np.zeros(n), cal)
    return {"M0": X["M0"][-1], "M2": X["M2"][-1]}


# ------------------------------------------------------------------ state


def load_models() -> tuple[dict, dict, list[dict], str]:
    m0 = json.loads((MODELS / "m0_4h.json").read_text(encoding="utf-8"))
    m2 = json.loads((MODELS / "m2_4h.json").read_text(encoding="utf-8"))
    syms = json.loads((MODELS / "forward_symbols.json").read_text(encoding="utf-8"))["symbols"]
    ver = hashlib.sha256((MODELS / "m0_4h.json").read_bytes() + (MODELS / "m2_4h.json").read_bytes()).hexdigest()[:12]
    return m0, m2, syms, ver


def read_jsonl(p: Path) -> list[dict]:
    if not p.exists():
        return []
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]


def append_jsonl(p: Path, rows: list[dict]) -> None:
    if not rows:
        return
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, default=float) + "\n")


class Cache:
    """Rolling closes per (venue, symbol) as JSON {open ms: close}, trimmed to the needed window."""

    def __init__(self, root: Path):
        self.root = root

    def path(self, venue: str, sym: str) -> Path:
        return self.root / "cache" / f"{venue}_{sym}.json"

    def load(self, venue: str, sym: str) -> dict[int, float]:
        p = self.path(venue, sym)
        return {int(k): v for k, v in json.loads(p.read_text(encoding="utf-8")).items()} if p.exists() else {}

    def save(self, venue: str, sym: str, d: dict[int, float], keep_from: int) -> None:
        p = self.path(venue, sym)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({str(k): v for k, v in sorted(d.items()) if k >= keep_from}), encoding="utf-8")


def update(http: Http, cache: Cache, venue: str, sym: str, bar_ms: int, start: int, end: int) -> dict[int, float]:
    """Cached closes on [start, end). Refetches from the first missing bar of the window (the last cached bar is always
    refetched), so a hole left by a failed page is filled on a later cycle (fix 2026-12-22)."""
    d = {k: v for k, v in cache.load(venue, sym).items() if start <= k < end}
    miss = next((int(t) for t in range(start, end, bar_ms) if t not in d), end)
    have = sorted(d)
    s0 = min(miss, have[-1] if have else start)
    fn = bybit_5m if venue == "by" else binance_1m
    d.update(fn(http, sym, max(s0, start), end))
    cache.save(venue, sym, d, start)
    return d


# ------------------------------------------------------------------ cycle / read


def cycle_as_of(now_ms: int) -> str:
    """ISO-8601 UTC timestamp of a cycle (seconds), written next to now_ms in cycles.jsonl."""
    return datetime.fromtimestamp(now_ms / 1000, UTC).isoformat(timespec="seconds")


def cycle(now_ms: int | None = None, http: Http | None = None, root: Path = FWD) -> dict:
    """One shadow cycle for the origin at the top of the current hour (bars closed by then). Idempotent per origin."""
    m0, m2, syms, ver = load_models()
    http = http or Http()
    cache = Cache(root)
    now_ms = now_ms if now_ms is not None else int(time.time() * 1000)
    origin = now_ms // K.HOUR * K.HOUR
    done = {(r["origin"], r["sym"]) for r in read_jsonl(root / "forecasts.jsonl")}
    filled = {(r["origin"], r["sym"]) for r in read_jsonl(root / "realised.jsonl")}
    fc_rows, rl_rows, errors = [], [], {}
    pending = [r for r in read_jsonl(root / "forecasts.jsonl") if (r["origin"], r["sym"]) not in filled]
    b2 = np.array(m2["b"])
    for s in syms:
        by, bn = s["bybit"], s["binance"]
        try:
            h0 = origin - HIST_H * K.HOUR
            c5 = update(http, cache, "by", by, M5, h0 - M5, origin)
            rv_by = hourly_rv(c5, M5, h0, HIST_H, 12)
            if (origin, by) not in done:
                hb = origin - BN_H * K.HOUR
                c1 = update(http, cache, "bn", bn, M1, hb - M1, origin)
                rv_bn_s = hourly_rv(c1, M1, hb, BN_H, 57)
                rv_bn = np.r_[np.full(HIST_H - BN_H, np.nan), rv_bn_s]
                X = features(origin, rv_by, rv_bn)
                f0 = m0["fits"].get(by)
                row = {"origin": origin, "sym": by, "known_ms": now_ms, "models": ver}
                for nm, x, b, s2 in (("M0", X["M0"], np.array(f0["b"]) if f0 else None, f0["s2"] if f0 else np.nan),
                                     ("M2", X["M2"], b2, m2["s2"])):
                    ok = b is not None and bool(np.isfinite(x).all())
                    mm = float(x @ b) if ok else float("nan")
                    row[f"m_{nm}"], row[f"s2_{nm}"] = mm, s2
                    row[f"F_{nm}"] = float(math.exp(mm + s2 / 2)) if ok else float("nan")
                fc_rows.append(row)
            # realised for closed windows of this symbol (from the Bybit hourly RV just built)
            for r in pending:
                if r["sym"] != by or r["origin"] + H * K.HOUR > origin:
                    continue
                k0 = (r["origin"] - h0) // K.HOUR
                if k0 < 0:
                    rl_rows.append({"origin": r["origin"], "sym": by, "rv": None, "why": "window left the cache"})
                    continue
                v = rv_by[k0:k0 + H]
                rl_rows.append({"origin": r["origin"], "sym": by, "rv": float(v.sum()) if np.isfinite(v).all() else None,
                                "filled_ms": now_ms})
        except Exception as e:  # noqa: BLE001 - one symbol never stops the cycle
            errors[by] = str(e)[:200]
    append_jsonl(root / "forecasts.jsonl", fc_rows)
    append_jsonl(root / "realised.jsonl", rl_rows)
    out = {"origin": origin, "forecasts": len(fc_rows), "realised": len(rl_rows), "errors": errors, "calls": http.calls}
    # "as_of" (ISO UTC of now_ms) is additive (DCHK-6 D-FRH-10): readers of now_ms are unchanged
    append_jsonl(root / "cycles.jsonl", [{**out, "now_ms": now_ms, "as_of": cycle_as_of(now_ms)}])
    return out


def read(root: Path = FWD, days: int = FORWARD_DAYS) -> dict:
    from ai_trader.research import relx_r2a_stats as S

    flags = {(r["origin"], r["sym"]) for r in read_jsonl(root / "flags.jsonl")}       # audit exclusions (diary 2026-12-22)
    fc = {(r["origin"], r["sym"]): r for r in read_jsonl(root / "forecasts.jsonl") if (r["origin"], r["sym"]) not in flags}
    rl = {(r["origin"], r["sym"]): r["rv"] for r in read_jsonl(root / "realised.jsonl")
          if r.get("rv") is not None and (r["origin"], r["sym"]) not in flags}
    if not fc:
        return {"status": "no forecasts yet"}
    day0 = min(o for o, _ in fc) // K.DAY
    rows = [(o // K.DAY, K.qlike(np.array([rl[k]]), np.array([r["F_M0"]]))[0], K.qlike(np.array([rl[k]]), np.array([r["F_M2"]]))[0])
            for k, r in fc.items() if k in rl and rl[k] > 0 and np.isfinite(r["F_M0"]) and np.isfinite(r["F_M2"])
            for o in [k[0]] if day0 + 1 <= o // K.DAY <= day0 + days]
    if len(rows) < 10:
        return {"status": "too few scored rows", "rows": len(rows), "day0": int(day0)}
    a = np.array(rows)
    ud, q0 = K.daily_mean(a[:, 1], a[:, 0])
    _, q2 = K.daily_mean(a[:, 2], a[:, 0])
    dmr = S.dm_hln(q0 - q2, 6)
    n_days = len(ud)
    return {"day0_utc": datetime.fromtimestamp(day0 * 86400, UTC).date().isoformat(), "scored_days": n_days, "rows": len(rows),
            "qlike_M0": float(q0.mean()), "qlike_M2": float(q2.mean()), "dm": dmr,
            "verdict_if_final": ("supports" if dmr["p"] < 0.05 else "inconclusive") if n_days >= days else "pending (day < 60)"}


def make_symbols() -> dict:
    """Forward set = h1 members on the last panel day (= DCX PIT T1-T3 at that day) with a frozen per-asset M0 fit."""
    from ai_trader.research import relx_data as RD
    from ai_trader.research.relx_r2b_hourly import h1

    m0 = json.loads((MODELS / "m0_4h.json").read_text(encoding="utf-8"))
    d = h1(["sym", "ts", "member", "tier"])
    last = int(d["ts"].max())
    day0 = last // K.DAY * K.DAY                                   # the last PIT day (members on any hour of that UTC day)
    cur = d.filter((d["ts"] >= day0) & d["member"]).sort("ts").unique("sym", keep="last", maintain_order=True)
    u = {x["bybit"]: x["binance"] for x in json.loads((RD.OUT / "universe.json").read_text(encoding="utf-8"))["symbols"]}
    syms = [{"bybit": s, "binance": u[s], "tier": int(t)} for s, t in zip(cur["sym"].to_list(), cur["tier"].to_list(), strict=True)
            if s in m0["fits"] and s in u and "SPY" not in s.upper()]
    out = {"as_of_hour_ms": last, "pit_day_ms": day0, "symbols": sorted(syms, key=lambda x: (x["tier"], x["bybit"])), "n": len(syms)}
    (MODELS / "forward_symbols.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    return out


def loop() -> None:
    """Foreground loop: one cycle at every hh:05 UTC (bars of the closed hour are final by then)."""
    while True:
        now = time.time()
        nxt = now // 3600 * 3600 + 300
        if nxt <= now:
            nxt += 3600
        time.sleep(max(0.0, nxt - time.time()))
        try:
            print(json.dumps(cycle()), flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"cycle failed: {e}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["symbols", "cycle", "loop", "read"])
    a = ap.parse_args()
    if a.cmd == "symbols":
        print(json.dumps(make_symbols())[:2000])
    elif a.cmd == "cycle":
        print(json.dumps(cycle()))
    elif a.cmd == "loop":
        loop()
    else:
        print(json.dumps(read(), indent=1, default=float))


if __name__ == "__main__":
    main()
