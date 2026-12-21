"""H-OPTX-F: forward PAPER read of the OPTX book (registered block OPTX, commit 3c12936). Research / paper only.

Public market data only (Deribit public REST for options / index / delivery prices, Bybit public REST for the perp price and
funding). No API keys, no orders, no account calls: every fill is simulated at the live touch.

Book (registered rule): the std-passing OPTX book with the highest IS weekly Sharpe, else H-OPTX-1. The OPTX run
(research/reports/optx_2026-12-21.md) had no std-passing book, so the forward book is H-OPTX-1: per coin (BTC, ETH) a USD
250k cell that sells the Friday-weekly ATM straddle at 08:00 UTC (q = floor(250k / S / min) x min, min 0.1 BTC / 1 ETH;
strike = listed strike nearest the index; each leg sold at the live best bid), hedges once a day at 08:00 with the Bybit
perp (-delta at the entry IV, 5.5 bp taker + 2 bp per unit), accrues Bybit funding, settles at the Deribit delivery price.
Model cost at the same entry (VOLX half-spread model + fees) is logged next to the realised touch cost for the week-26
'within 1.5x' check.

    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.optx_forward cycle [--dry-run]   (idempotent; run hourly)
    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.optx_forward status

Starting it is the user's / desk's decision (it is NOT in scripts/ops/desk_start.sh). Week 1 = the first Friday 08:00
cycle after it is started. State: data/research/optx/forward/state.json; weeks.jsonl; log.jsonl.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.parse
import urllib.request
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np

from ai_trader.research import optx_core as C

ROOT = Path(__file__).resolve().parents[3]
FWD = ROOT / "data" / "research" / "optx" / "forward"
CAP = 250_000.0
COINS = ("BTC", "ETH")
BYBIT_SYM = {"BTC": "BTCUSDT", "ETH": "ETHUSDT"}
DERIBIT = "https://www.deribit.com/api/v2/public/"
BYBIT = "https://api.bybit.com/v5/market/"
ENTRY_HOUR = 8
WINDOW_MIN = 55                   # a Friday / daily action is taken in the first 55 minutes after 08:00 UTC


# ====================================================================== public data (no keys)
def _get(url: str, params: dict, tries: int = 4) -> dict:
    q = url + "?" + urllib.parse.urlencode(params)
    for i in range(tries):
        try:
            req = urllib.request.Request(q, headers={"User-Agent": "ai-trader-optx-paper/0.1"})
            with urllib.request.urlopen(req, timeout=20) as r:
                return json.loads(r.read())
        except Exception:  # noqa: BLE001
            if i == tries - 1:
                raise
            time.sleep(2 * (i + 1))
    raise RuntimeError("unreachable")


class PublicFeed:
    def index(self, coin: str) -> float:
        return float(_get(DERIBIT + "get_index_price", {"index_name": f"{coin.lower()}_usd"})["result"]["index_price"])

    def instruments(self, coin: str) -> list[dict]:
        return _get(DERIBIT + "get_instruments", {"currency": coin, "kind": "option", "expired": "false"})["result"]

    def ticker(self, name: str) -> dict:
        return _get(DERIBIT + "ticker", {"instrument_name": name})["result"]

    def delivery_price(self, coin: str, day: str) -> float | None:
        r = _get(DERIBIT + "get_delivery_prices", {"index_name": f"{coin.lower()}_usd", "count": 10})["result"]["data"]
        for x in r:
            if x["date"] == day:
                return float(x["delivery_price"])
        return None

    def perp(self, coin: str) -> float:
        r = _get(BYBIT + "tickers", {"category": "linear", "symbol": BYBIT_SYM[coin]})["result"]["list"][0]
        return float(r["lastPrice"])

    def funding(self, coin: str, start_ms: int, end_ms: int) -> list[tuple[int, float]]:
        r = _get(BYBIT + "funding/history", {"category": "linear", "symbol": BYBIT_SYM[coin], "startTime": start_ms, "endTime": end_ms,
                                            "limit": 200})["result"]["list"]
        return sorted((int(x["fundingRateTimestamp"]), float(x["fundingRate"])) for x in r)


# ====================================================================== pure logic (tested)
def in_window(now: datetime) -> bool:
    return now.hour == ENTRY_HOUR and now.minute < WINDOW_MIN


def pick_straddle(instruments: list[dict], index: float, expiry_ms: int) -> tuple[str, str, float] | None:
    """Call / put names of the listed strike nearest the index for the given expiry (both legs listed)."""
    by_k: dict[float, dict[str, str]] = {}
    for x in instruments:
        if int(x["expiration_timestamp"]) == expiry_ms:
            by_k.setdefault(float(x["strike"]), {})["C" if x["option_type"] == "call" else "P"] = x["instrument_name"]
    ks = [k for k, v in by_k.items() if len(v) == 2]
    if not ks:
        return None
    K = min(ks, key=lambda k: abs(k - index))
    return by_k[K]["C"], by_k[K]["P"], K


def size(coin: str, S: float) -> float:
    return C.contracts(CAP / S, coin)


def entry_legs(tickers: dict[str, dict], K: float, S: float, beta: list[float] | None) -> dict:
    """Paper short fill at the live best bid (coin price x index). Model cost logged for the week-26 check."""
    legs = {}
    for cp, t in tickers.items():
        bid_c = float(t.get("best_bid_price") or 0.0)
        mark_c = float(t["mark_price"])
        idx = float(t["underlying_price"]) if t.get("underlying_price") else S
        bid, mark = bid_c * idx, mark_c * idx
        iv = float(t["mark_iv"]) / 100.0
        fee = C.option_fee(idx, bid)
        model_half = C.half_from_model(beta, mark, idx, K, 7.0, iv) if beta else float("nan")
        legs[cp] = {"K": K, "iv": iv, "bid": bid, "mark": mark, "fee": fee, "real_cost": (mark - bid) + fee,
                    "model_cost": model_half + C.option_fee(idx, max(mark - model_half, 0.0)), "has_bid": bid_c > 0}
    return legs


def hedge_target(legs: dict, q: float, S: float, tau_days: float, coin: str) -> float:
    dlt = sum(-q * C.b76_delta(S, lg["K"], lg["iv"], tau_days / C.YEAR, cp) for cp, lg in legs.items())
    return C.hedge_round(-dlt, coin)


def settle(pos: dict, S_T: float) -> dict:
    q = pos["q"]
    pay = sum(max(S_T - lg["K"], 0.0) if cp == "C" else max(lg["K"] - S_T, 0.0) for cp, lg in pos["legs"].items())
    deliv = sum(C.delivery_fee(S_T, max(S_T - lg["K"], 0.0) if cp == "C" else max(lg["K"] - S_T, 0.0)) for cp, lg in pos["legs"].items())
    prem = sum(lg["bid"] - lg["fee"] for lg in pos["legs"].values())
    unwind = C.TAKER_HEDGE * S_T * abs(pos["hedge"])
    hedge_pnl = pos["hedge_pnl"] + pos["hedge"] * (S_T - pos["hedge_px"])
    net = q * (prem - pay - deliv) + hedge_pnl - pos["hedge_cost"] - unwind - pos["funding_paid"]
    return {"net_usd": net, "net_pct": net / CAP * 100, "payoff_usd": q * pay, "deliv_usd": q * deliv, "hedge_pnl": hedge_pnl,
            "hedge_cost": pos["hedge_cost"] + unwind, "funding_paid": pos["funding_paid"],
            "real_cost_usd": q * sum(lg["real_cost"] for lg in pos["legs"].values()),
            "model_cost_usd": q * sum(lg["model_cost"] for lg in pos["legs"].values())}


def summary(weeks: list[dict]) -> dict:
    from ai_trader.research.evaluate import newey_west_t

    out = {}
    for coin in COINS:
        x = np.array([w["net_pct"] for w in weeks if w["coin"] == coin])
        rc = sum(w["real_cost_usd"] for w in weeks if w["coin"] == coin)
        mc = sum(w["model_cost_usd"] for w in weeks if w["coin"] == coin)
        mu, t, n = newey_west_t(x) if len(x) else (float("nan"), float("nan"), 0)
        out[coin] = {"weeks": int(len(x)), "mean_pct": float(mu) if len(x) else None, "t": t, "cost_ratio": rc / mc if mc else None,
                     "week26_read": bool(len(x) >= 26 and mu > 0 and t >= 1.5 and mc and rc / mc <= 1.5) if len(x) >= 26 else None}
    return out


# ====================================================================== cycle
def _load(p: Path, default):
    return json.loads(p.read_text()) if p.exists() else default


def _log(row: dict) -> None:
    FWD.mkdir(parents=True, exist_ok=True)
    with (FWD / "log.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, default=str) + "\n")


def cycle(now: datetime | None = None, feed: PublicFeed | None = None, dry_run: bool = False) -> dict:
    now = now or datetime.now(UTC)
    feed = feed or PublicFeed()
    FWD.mkdir(parents=True, exist_ok=True)
    state = _load(FWD / "state.json", {"started": now.isoformat(), "book": "H-OPTX-1", "positions": {}, "last_hedge_day": {}})
    beta = None
    hm = ROOT / "data" / "research" / "volx" / "half_model.json"
    if hm.exists():
        beta = json.loads(hm.read_text())["beta"]
    acts = []
    if not in_window(now):
        return {"now": now.isoformat(), "actions": ["outside 08:00-08:55 UTC window"]}
    today = now.date().isoformat()
    for coin in COINS:
        pos = state["positions"].get(coin)
        S = feed.perp(coin)
        if pos is not None:
            # accrue funding since the last hedge update, then expiry or daily hedge
            fu = feed.funding(coin, pos["funding_ms"] + 1, int(now.timestamp() * 1000))
            for ts, rt in fu:
                pos["funding_paid"] += pos["hedge"] * S * rt
                pos["funding_ms"] = ts
            if today >= pos["expiry_day"]:
                ST = feed.delivery_price(coin, pos["expiry_day"]) or feed.index(coin)
                res = {"coin": coin, "entry_day": pos["entry_day"], "expiry_day": pos["expiry_day"], "S_T": ST, **settle(pos, ST)}
                if not dry_run:
                    with (FWD / "weeks.jsonl").open("a", encoding="utf-8") as f:
                        f.write(json.dumps(res) + "\n")
                acts.append({"settled": res})
                state["positions"].pop(coin)
                pos = None
            elif state["last_hedge_day"].get(coin) != today:
                tau = (datetime.fromisoformat(pos["expiry_day"]).replace(hour=8, tzinfo=UTC) - now).total_seconds() / 86400
                tgt = hedge_target(pos["legs"], pos["q"], S, tau, coin)
                pos["hedge_pnl"] += pos["hedge"] * (S - pos["hedge_px"])
                pos["hedge_cost"] += C.TAKER_HEDGE * S * abs(tgt - pos["hedge"])
                pos["hedge"], pos["hedge_px"] = tgt, S
                state["last_hedge_day"][coin] = today
                acts.append({"hedge": coin, "target": tgt, "S": S})
        if pos is None and now.weekday() == 4:
            idx = feed.index(coin)
            exp_dt = now.replace(hour=8, minute=0, second=0, microsecond=0) + timedelta(days=7)
            pk = pick_straddle(feed.instruments(coin), idx, int(exp_dt.timestamp() * 1000))
            if pk is None:
                acts.append({"skip": coin, "why": "no listed straddle for the next weekly"})
                continue
            cn, pn, K = pk
            legs = entry_legs({"C": feed.ticker(cn), "P": feed.ticker(pn)}, K, idx, beta)
            if not all(lg["has_bid"] for lg in legs.values()):
                acts.append({"skip": coin, "why": "no bid on a leg"})
                continue
            q = size(coin, idx)
            p = {"coin": coin, "entry_day": today, "expiry_day": exp_dt.date().isoformat(), "q": q, "S0": idx, "legs": legs,
                 "instruments": [cn, pn], "hedge": 0.0, "hedge_px": S, "hedge_pnl": 0.0, "hedge_cost": 0.0, "funding_paid": 0.0,
                 "funding_ms": int(now.timestamp() * 1000)}
            tgt = hedge_target(legs, q, S, 7.0, coin)
            p["hedge_cost"] += C.TAKER_HEDGE * S * abs(tgt)
            p["hedge"] = tgt
            state["positions"][coin] = p
            state["last_hedge_day"][coin] = today
            acts.append({"open": coin, "K": K, "q": q, "bids": {c: lg["bid"] for c, lg in legs.items()}, "hedge": tgt})
    out = {"now": now.isoformat(), "actions": acts}
    if not dry_run:
        (FWD / "state.json").write_text(json.dumps(state, indent=1, default=str))
        _log(out)
    return out


def status() -> dict:
    weeks = [json.loads(x) for x in (FWD / "weeks.jsonl").read_text().splitlines()] if (FWD / "weeks.jsonl").exists() else []
    st = _load(FWD / "state.json", {})
    return {"started": st.get("started"), "open": list(st.get("positions", {})), "summary": summary(weeks)}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["cycle", "status"])
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    r = cycle(dry_run=a.dry_run) if a.cmd == "cycle" else status()
    print(json.dumps(r, default=str, indent=1)[:4000])
    return 0


if __name__ == "__main__":
    sys.exit(main())
