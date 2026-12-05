"""Rotating market-making universe (user 2026-12-05: "extend this to other 200 assets", chosen: ~200 eligible, ~40 active).

1. Eligible universe (public Bybit v5 instruments-info + tickers): USDT linear perpetuals, status Trading, crypto only
   (no innovation zone, no stock / ETF / commodity / FX perps, never SPYUSDT), no stablecoin bases, listed >= 60 days,
   minimum order value <= --max-min-notional USD; the top --universe by 24h turnover.
2. Active set: the --active best by a transparent score among names with 24h turnover >= --min-turnover and a touch
   spread <= --max-spread-bp: score = rank of turnover (0..1) + 0.5 x min(spread_bp, 10) / 10 (a little wider touch is
   more to capture, liquidity first). Symbols carrying an MM position (--keep) stay in the set.
3. Writes data/mm/universe.json (all eligible with their stats) and an MM config: the template's quoting rules with the
   symbol list and the per-symbol slight-bias block regenerated for the active set.

    .venv/Scripts/python.exe scripts/mm_select.py --template config/mm_weekend.yaml --out config/mm_weekend_auto.yaml
"""

from __future__ import annotations

import argparse
import json
import math
import time
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
API = "https://api.bybit.com/v5/market"
UA = {"User-Agent": "AI_Trader mm_select (public market data)"}
STABLE = {"USDC", "USDE", "FDUSD", "DAI", "TUSD", "USD1", "PYUSD", "USDD", "BUSD", "USTC", "EURI", "RLUSD"}
NEVER = {"SPYUSDT", "ETHBTCUSDT"}  # never SPY (the user's own); no cross-rate contracts


def get(path: str) -> dict:
    with urllib.request.urlopen(urllib.request.Request(f"{API}{path}", headers=UA), timeout=20) as r:
        d = json.load(r)
    if d.get("retCode") != 0:
        raise RuntimeError(d.get("retMsg"))
    return d["result"]


def instruments() -> list[dict]:
    out, cursor = [], ""
    while True:
        r = get(f"/instruments-info?category=linear&limit=1000" + (f"&cursor={cursor}" if cursor else ""))
        out += r["list"]
        cursor = r.get("nextPageCursor") or ""
        if not cursor:
            return out
        time.sleep(0.2)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--template", default="config/mm_weekend.yaml")
    ap.add_argument("--out", default="config/mm_weekend_auto.yaml")
    ap.add_argument("--universe", type=int, default=200)
    ap.add_argument("--active", type=int, default=40)
    ap.add_argument("--min-turnover", type=float, default=5e6)
    ap.add_argument("--max-spread-bp", type=float, default=15.0)
    ap.add_argument("--max-min-notional", type=float, default=6.0)
    ap.add_argument("--keep", nargs="*", default=[])
    a = ap.parse_args()
    now_ms = time.time() * 1000
    tick = {t["symbol"]: t for t in get("/tickers?category=linear")["list"]}
    elig = []
    for i in instruments():
        s = i["symbol"]
        if s in NEVER or i.get("quoteCoin") != "USDT" or i.get("contractType") != "LinearPerpetual" or i.get("status") != "Trading":
            continue
        if (i.get("symbolType") or "crypto").lower() not in ("", "crypto") or i.get("baseCoin", "").upper() in STABLE:
            continue
        if now_ms - float(i.get("launchTime") or now_ms) < 60 * 86_400_000:
            continue
        mn = float((i.get("lotSizeFilter") or {}).get("minNotionalValue") or 5)
        t = tick.get(s)
        if not t or mn > a.max_min_notional:
            continue
        bid, ask, turn = float(t.get("bid1Price") or 0), float(t.get("ask1Price") or 0), float(t.get("turnover24h") or 0)
        if bid <= 0 or ask <= bid:
            continue
        elig.append({"symbol": s, "turnover24h": turn, "spread_bp": (ask / bid - 1) * 1e4, "min_notional": mn,
                     "last": float(t.get("lastPrice") or 0), "chg24h_pct": float(t.get("price24hPcnt") or 0) * 100})
    elig.sort(key=lambda x: -x["turnover24h"])
    uni = elig[: a.universe]
    n = len(uni)
    for k, x in enumerate(uni):
        x["turnover_rank"] = 1 - k / max(1, n - 1)
        x["score"] = x["turnover_rank"] + 0.5 * min(x["spread_bp"], 10) / 10
        x["eligible_active"] = x["turnover24h"] >= a.min_turnover and x["spread_bp"] <= a.max_spread_bp
    try:  # symbols the user / desk paused by hand never enter the active set
        manual = {s.upper() for s in json.loads((ROOT / "data" / "mm" / "control" / "manual.json").read_text(encoding="utf-8")).get("pause", [])}
    except Exception:
        manual = set()
    pool = sorted((x for x in uni if x["eligible_active"] and x["symbol"] not in manual), key=lambda x: -x["score"])
    active = [x["symbol"] for x in pool[: a.active]]
    for s in a.keep:
        if s not in active and any(x["symbol"] == s for x in uni):
            active.append(s)
    (ROOT / "data" / "mm").mkdir(parents=True, exist_ok=True)
    (ROOT / "data" / "mm" / "universe.json").write_text(json.dumps(
        {"as_of": datetime.now(UTC).isoformat(), "universe": uni, "active": active, "args": vars(a)}, indent=1), encoding="utf-8")
    tpl = (ROOT / a.template).read_text(encoding="utf-8")
    head, rest = tpl.split("symbols:", 1)
    rest = rest[rest.index("\n", rest.index("]")) + 1 :]  # drop the template's symbol list
    if "\nbias:" in rest:
        pre, post = rest.split("\nbias:", 1)
        post_lines = post.split("\n")
        k = 1
        while k < len(post_lines) and post_lines[k].startswith("  "):
            k += 1
        rest = pre + "\n" + "\n".join(post_lines[k:])
    lines = [f"# AUTO-GENERATED by scripts/mm_select.py at {datetime.now(UTC).strftime('%Y-%m-%dT%H:%MZ')} from {a.template}: "
             f"{len(active)} active of {n} eligible (score = turnover rank + 0.5 x min(spread_bp, 10) / 10).",
             head.rstrip("\n"), "symbols: [" + ", ".join(active) + "]", rest.rstrip("\n"), "bias:"]
    lines += [f'  {s}: {{sigma: 0.10, max_long_usd: 12, max_short_usd: 8, note: "user 2026-12-05: slight positive bias"}}' for s in active]
    (ROOT / a.out).write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(f"eligible {len(elig)}, universe {n}, active {len(active)} -> {a.out}")
    print("active:", " ".join(active))


if __name__ == "__main__":
    main()
