"""Market reaction prior around the Chair's previous pressers (descriptive, tiny n).

The lake has no 1-min bars for BTC / ETH / XAUT on the June-October 2026 presser days (flow_1m starts 2026-11-07;
binance 1m covers ETH to 2026-08-01 only), so the 17:30-21:00 UTC windows are read from Bybit's public v5 kline
endpoint (no keys) and cached under data/research/fomc_live/base/klines/ - not written to the lake.

All four Warsh pressers fell in US daylight time: statement 14:00 ET = 18:00 UTC, presser 14:30 ET = 18:30 UTC.

    python -m ai_trader.research.fomcbase.reactions
"""

from __future__ import annotations

import json
import math
import os
import time
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
BASE = ROOT / "data" / "research" / "fomc_live" / "base"
OUT = ROOT / "data" / "research" / "fomc_live" / "reactions.json"
SYMBOLS = ["BTCUSDT", "ETHUSDT", "XAUTUSDT"]
DATES = ["2026-06-17", "2026-07-29", "2026-09-16", "2026-10-28"]
STATEMENT_UTC, PRESSER_UTC = (18, 0), (18, 30)


def _klines(symbol: str, start: datetime, end: datetime) -> list[tuple[int, float]]:
    cache = BASE / "klines" / f"{symbol}_{start:%Y%m%d%H%M}_{end:%H%M}.json"
    if cache.exists():
        return [tuple(x) for x in json.loads(cache.read_text())]
    url = (f"https://api.bybit.com/v5/market/kline?category=linear&symbol={symbol}&interval=1"
           f"&start={int(start.timestamp() * 1000)}&end={int(end.timestamp() * 1000)}&limit=1000")
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "ai-trader-research"}), timeout=20) as r:
        js = json.load(r)
    rows = sorted((int(k[0]), float(k[4])) for k in js.get("result", {}).get("list", []))  # (open ms, close)
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(rows))
    time.sleep(0.2)
    return rows


def _lr(px: dict[int, float], a: datetime, b: datetime) -> float | None:
    """Log return from the close of the minute before a to the close of the minute before b."""
    ka, kb = int((a - timedelta(minutes=1)).timestamp() * 1000), int((b - timedelta(minutes=1)).timestamp() * 1000)
    if ka in px and kb in px:
        return math.log(px[kb] / px[ka])
    return None


def _rv(px: dict[int, float], a: datetime, b: datetime) -> float | None:
    ks = [k for k in sorted(px) if a.timestamp() * 1000 - 60000 <= k < b.timestamp() * 1000]
    if len(ks) < 10:
        return None
    r = np.diff(np.log([px[k] for k in ks]))
    return float(np.sqrt(np.sum(r ** 2)))


def run() -> dict:
    out = {"as_of": datetime.now(timezone.utc).isoformat(timespec="seconds"), "source": "bybit v5 public kline 1m (linear), close prices",
           "clock": "EDT on all four dates: statement 18:00 UTC, presser 18:30 UTC", "pressers": []}
    for d in DATES:
        day = datetime.fromisoformat(d).replace(tzinfo=timezone.utc)
        st = day.replace(hour=STATEMENT_UTC[0], minute=STATEMENT_UTC[1])
        ps = day.replace(hour=PRESSER_UTC[0], minute=PRESSER_UTC[1])
        rec = {"date": d, "statement_utc": st.isoformat(), "presser_utc": ps.isoformat(), "assets": {}}
        for s in SYMBOLS:
            px = dict(_klines(s, st - timedelta(minutes=35), st + timedelta(hours=3)))
            mpx = dict(_klines(s, st - timedelta(days=7, minutes=30), st - timedelta(days=7) + timedelta(hours=3)))
            if not px:
                rec["assets"][s] = None
                continue
            m = lambda a, b: _lr(px, a, b)  # noqa: E731
            rv_post = _rv(px, ps, ps + timedelta(minutes=60))
            rv_match = _rv(mpx, ps - timedelta(days=7), ps - timedelta(days=7) + timedelta(minutes=60))
            five = [m(ps + timedelta(minutes=5 * i), ps + timedelta(minutes=5 * i + 5)) for i in range(15)]
            rec["assets"][s] = {
                "n_minutes": len(px),
                "r_pre30_to_statement": m(st - timedelta(minutes=30), st),
                "r_statement_to_presser": m(st, ps),
                "r_presser_first30": m(ps, ps + timedelta(minutes=30)),
                "r_presser_to_+60": m(ps, ps + timedelta(minutes=60)),
                "r_statement_to_+150": m(st, st + timedelta(minutes=150)),
                "rv1m_presser_60": rv_post, "rv1m_matched_60_7d_before": rv_match,
                "log_rv_ratio": math.log(rv_post / rv_match) if rv_post and rv_match else None,
                "r5_from_presser": five,
            }
        out["pressers"].append(rec)
    out["hawk_vs_next5"] = _hawk_link(out)
    tmp = OUT.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(out, indent=1), encoding="utf-8")
    os.replace(tmp, OUT)
    return out


def _partial(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """Correlation of a and b after removing a linear fit on c from each (ranks in, so a partial Spearman)."""
    ra = a - np.polyval(np.polyfit(c, a, 1), c)
    rb = b - np.polyval(np.polyfit(c, b, 1), c)
    return float(np.corrcoef(ra, rb)[0, 1])


def _hawk_link(out: dict) -> dict:
    """Per 5-min block of the presser: Chair hawk_text (lexicon, ASR-timed windows if present) vs next 5-min return."""
    p = BASE / "windows_asr.jsonl"
    if not p.exists():
        return {"status": "skipped: needs ASR timing of the Chair's Q&A (base/windows_asr.jsonl)"}
    rows = [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]
    pairs = {s: [] for s in SYMBOLS}
    for pr in out["pressers"]:
        w = [r for r in rows if r["date"] == pr["date"] and r.get("hawk_text") is not None and r.get("clock_min") is not None]
        for i in range(14):
            hs = [r["hawk_text"] for r in w if 5 * i <= r["clock_min"] < 5 * i + 5]
            if not hs:
                continue
            for s in SYMBOLS:
                a = pr["assets"].get(s)
                if a and a["r5_from_presser"][i + 1] is not None:
                    pairs[s].append((float(np.mean(hs)), a["r5_from_presser"][i + 1], DATES.index(pr["date"]), i))
    res = {}
    for s, xy in pairs.items():
        if len(xy) >= 5:
            x, y, g, blk = np.array(xy).T
            rk = lambda v: np.argsort(np.argsort(v))  # noqa: E731
            xd = x - np.array([x[g == k].mean() for k in g])  # within-presser: removes presser-level mood / drift
            yd = y - np.array([y[g == k].mean() for k in g])
            res[s] = {"n_blocks": len(xy), "spearman": float(np.corrcoef(rk(x), rk(y))[0, 1]),
                      "spearman_within_presser": float(np.corrcoef(rk(xd), rk(yd))[0, 1]),
                      "spearman_hawk_vs_block": float(np.corrcoef(rk(x), rk(blk))[0, 1]),
                      "spearman_ret_vs_block": float(np.corrcoef(rk(y), rk(blk))[0, 1]),
                      "partial_rank_given_block": _partial(rk(x), rk(y), rk(blk)),
                      "spearman_by_presser": {DATES[int(k)]: float(np.corrcoef(rk(x[g == k]), rk(y[g == k]))[0, 1])
                                              for k in sorted(set(g)) if (g == k).sum() >= 4},
                      "hit_rate_sign(-hawk)=sign(r)": float(np.mean(np.sign(-x[x != 0]) == np.sign(y[x != 0]))) if (x != 0).any() else None}
    return {"status": "descriptive only (4 pressers, autocorrelated blocks); no inference", "x": "mean FinBERT-FOMC hawk_text of Chair windows in 5-min block i from presser start (video clock)", "y": "log return of block i+1", "by_asset": res}


if __name__ == "__main__":
    o = run()
    for pr in o["pressers"]:
        print(pr["date"], {s: (None if a is None else {k: (round(v * 1e4, 1) if isinstance(v, float) and k.startswith("r_") else v)
                                                     for k, v in a.items() if k.startswith("r_") or k == "log_rv_ratio"})
                           for s, a in pr["assets"].items()})
    print(o["hawk_vs_next5"])
