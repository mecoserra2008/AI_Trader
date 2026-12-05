"""GX stage 1: market facts for the XAUT options design (descriptive; public Bybit REST only, no keys).

    .venv/Scripts/python.exe scripts/gx_facts.py [--days 175] [--snapshot data/research/gx/snapshot/raw_<tag>.json.gz]

Writes data/research/gx/facts/ (git-ignored) and prints a JSON summary used by research/reports/gx_design_2026-12-05.md:
  1. settlement history: the delivery price of every past daily XAUT expiry (probed per day through one listed strike),
     checked against the 07:30-08:00 UTC mean of the XAUTUSDT index (1m index-price klines);
  2. the realised move per 08:00 -> 08:00 option day (settlement to settlement) and 5-minute realised vol per day,
     by weekday (Saturday/Sunday/Monday expiries span the gold weekend);
  3. the chain snapshot: two-sided share, spread (USD, % of mid, IV points) and touch sizes by expiry and delta bucket;
     the ATM mark-IV term structure; the last 1000 public option trades (rate, sizes, trade IV vs mark IV);
  4. hedge legs: funding of XAUTUSDT / XAUUSDT perps, the daily tracking error of each hedge against the XAUT index.
Nothing here is a test: the registered hypotheses (research/hypotheses_pending/GX.yaml) are decided on forward data.
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import statistics as stt
import sys
import time
import urllib.request
from collections import Counter, defaultdict
from datetime import UTC, datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "research" / "gx" / "facts"
API = "https://api.bybit.com"
MON = ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"]


def get(path: str, tries: int = 4) -> dict:
    for i in range(tries):
        try:
            req = urllib.request.Request(API + path, headers={"Accept-Encoding": "gzip", "User-Agent": "ai-trader-gx/0.1"})
            raw = urllib.request.urlopen(req, timeout=20).read()
            try:
                raw = gzip.decompress(raw)
            except OSError:
                pass
            d = json.loads(raw)
            time.sleep(0.12)
            return d
        except Exception:  # noqa: BLE001 - public endpoint retries
            time.sleep(1 + 2 * i)
    raise RuntimeError(path)


def klines(path: str, start_ms: int, end_ms: int, step_ms: int) -> list[tuple[int, float, float, float, float]]:
    """Paged klines -> sorted (ts, o, h, l, c)."""
    out: dict[int, tuple] = {}
    s = start_ms
    while s < end_ms:
        e = min(end_ms, s + 1000 * step_ms)
        d = get(f"{path}&start={s}&end={e - 1}&limit=1000")
        for r in d["result"]["list"]:
            out[int(r[0])] = (int(r[0]), float(r[1]), float(r[2]), float(r[3]), float(r[4]))
        s = e
    return [out[k] for k in sorted(out)]


def sym_date(d: datetime) -> str:
    return f"{d.day}{MON[d.month - 1]}{d.year % 100:02d}"


def q(xs: list[float], p: float) -> float:
    xs = sorted(x for x in xs if x == x)
    if not xs:
        return float("nan")
    k = (len(xs) - 1) * p
    lo, hi = math.floor(k), math.ceil(k)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def settlement_history(days: int) -> list[dict]:
    """Delivery price per past daily expiry (08:00 UTC), probing strikes around the prior day's close."""
    now = datetime.now(UTC)
    end = now.replace(hour=0, minute=0, second=0, microsecond=0)
    start = end - timedelta(days=days)
    daily = klines("/v5/market/kline?category=spot&symbol=XAUTUSDT&interval=D", int(start.timestamp() * 1000) - 86400000,
                   int(end.timestamp() * 1000) + 86400000, 86400000)
    close_by_day = {datetime.fromtimestamp(t / 1000, UTC).date(): c for t, _, _, _, c in daily}
    rows = []
    d = start
    while d <= end:
        exp = d.replace(hour=8)
        if exp < now:
            px = close_by_day.get((d - timedelta(days=1)).date()) or close_by_day.get(d.date())
            found = None
            if px:
                base = round(px / 50) * 50
                for k in [base, base - 50, base + 50, base - 100, base + 100, round(px / 100) * 100, base - 150, base + 150, base - 200, base + 200]:
                    for cp in ("C", "P"):
                        r = get(f"/v5/market/delivery-price?category=option&symbol=XAUT-{sym_date(d)}-{int(k)}-{cp}-USDT")
                        lst = r.get("result", {}).get("list", [])
                        if r.get("retCode") == 0 and lst:
                            found = lst[0]
                            break
                    if found:
                        break
            if found:
                rows.append({"date": d.date().isoformat(), "weekday": d.strftime("%a"), "symbol": found["symbol"],
                             "delivery": float(found["deliveryPrice"]), "delivery_ms": int(found["deliveryTime"])})
        d += timedelta(days=1)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=175)
    ap.add_argument("--snapshot", default=None, help="raw_<tag>.json.gz from `atx-gx snapshot` (default: newest)")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    summ: dict = {"generated": datetime.now(UTC).isoformat(timespec="seconds")}

    # 1. settlement history + index TWAP check
    sh = settlement_history(a.days)
    summ["settlement_days"] = len(sh)
    summ["settlement_first"] = sh[0]["date"] if sh else None
    devs, devs_last, devs_spot = [], [], []
    for r in sh:
        t8 = r["delivery_ms"]
        ix = klines("/v5/market/index-price-kline?category=linear&symbol=XAUTUSDT&interval=1", t8 - 3600000, t8, 60000)
        w = [c for t, _, _, _, c in ix if t8 - 1800000 <= t < t8]
        if len(w) >= 25:
            twap = sum(w) / len(w)
            r["index_twap_0730"] = twap
            r["index_last_0759"] = w[-1]
            devs.append(1e4 * math.log(r["delivery"] / twap))
            devs_last.append(1e4 * math.log(r["delivery"] / w[-1]))
    summ["settle_vs_index_twap_bp"] = {"n": len(devs), "median": q(devs, 0.5), "p5": q(devs, 0.05), "p95": q(devs, 0.95),
                                       "mean_abs": stt.mean(abs(x) for x in devs) if devs else None}
    summ["settle_vs_index_0759_bp"] = {"n": len(devs_last), "median": q(devs_last, 0.5), "mean_abs": stt.mean(abs(x) for x in devs_last) if devs_last else None}
    # settlement-to-settlement moves (consecutive calendar days only)
    moves = []
    for p, n in zip(sh, sh[1:]):
        if (datetime.fromisoformat(n["date"]) - datetime.fromisoformat(p["date"])).days == 1:
            moves.append({"date": n["date"], "weekday": n["weekday"], "r_bp": 1e4 * math.log(n["delivery"] / p["delivery"])})
    by_wd = defaultdict(list)
    for m in moves:
        by_wd[m["weekday"]].append(m["r_bp"])
    summ["settle_move_bp_by_expiry_weekday"] = {
        wd: {"n": len(v), "sd": stt.pstdev(v) if len(v) > 1 else None, "mean_abs": stt.mean(abs(x) for x in v),
             "p95_abs": q([abs(x) for x in v], 0.95), "max_abs": max(abs(x) for x in v), "ann_vol_from_sd": stt.pstdev(v) / 1e4 * math.sqrt(365) if len(v) > 1 else None}
        for wd, v in sorted(by_wd.items())}
    allm = [m["r_bp"] for m in moves]
    summ["settle_move_bp_all"] = {"n": len(allm), "sd": stt.pstdev(allm) if len(allm) > 1 else None, "p99_abs": q([abs(x) for x in allm], 0.99),
                                  "max_abs": max((abs(x) for x in allm), default=None), "ann_vol": stt.pstdev(allm) / 1e4 * math.sqrt(365) if len(allm) > 1 else None}
    clean = [m["r_bp"] for m in moves if m["date"] >= "2026-07-01"]
    summ["settle_move_bp_clean"] = {"n": len(clean), "sd": stt.pstdev(clean) if len(clean) > 1 else None}
    (OUT / "settlements.json").write_text(json.dumps({"rows": sh, "moves": moves}, indent=1))

    # 2. 5-minute realised vol per option day (08:00 -> 08:00), XAUT index
    now_ms = int(time.time() * 1000)
    t0 = now_ms - 45 * 86400000
    k5 = klines("/v5/market/index-price-kline?category=linear&symbol=XAUTUSDT&interval=5", t0, now_ms, 300000)
    rv_day = defaultdict(float)
    for (ta, _, _, _, ca), (tb, _, _, _, cb) in zip(k5, k5[1:]):
        if tb - ta != 300000:
            continue
        day = datetime.fromtimestamp((tb - 8 * 3600000 - 1) / 1000, UTC).date() + timedelta(days=1)  # option day ending 08:00
        rv_day[day] += math.log(cb / ca) ** 2
    rv_rows = [{"expiry": d.isoformat(), "weekday": d.strftime("%a"), "rv_ann": math.sqrt(v * 365)} for d, v in sorted(rv_day.items())]
    by = defaultdict(list)
    for r in rv_rows[1:-1]:
        by[r["weekday"]].append(r["rv_ann"])
    summ["rv5m_ann_by_expiry_weekday_45d"] = {k: {"n": len(v), "median": q(v, 0.5), "p90": q(v, 0.9)} for k, v in sorted(by.items())}
    summ["rv5m_ann_last7"] = [(r["expiry"], round(r["rv_ann"], 3)) for r in rv_rows[-8:]]
    # hourly profile of 5m variance share (where in the 24 h does the 0DTE's variance sit)
    hv = defaultdict(float)
    for (ta, _, _, _, ca), (tb, _, _, _, cb) in zip(k5, k5[1:]):
        if tb - ta == 300000:
            hv[datetime.fromtimestamp(ta / 1000, UTC).hour] += math.log(cb / ca) ** 2
    tot = sum(hv.values())
    summ["variance_share_by_utc_hour_45d"] = {h: round(hv[h] / tot, 4) for h in range(24)}

    # 3. chain snapshot
    snap = a.snapshot
    if snap is None:
        c = sorted((ROOT / "data" / "research" / "gx" / "snapshot").glob("raw_*.json.gz"))
        snap = str(c[-1]) if c else None
    if snap:
        raw = json.loads(gzip.decompress(Path(snap).read_bytes()))
        recv = raw["recv_ts"]
        chain = raw["chain"]["list"]
        summ["snapshot"] = Path(snap).name
        cells = defaultdict(lambda: {"n": 0, "two": 0, "spread_usd": [], "spread_pct": [], "spread_ivpt": [], "bid_sz": [], "ask_sz": [], "oi": 0.0})
        atm = {}
        for t in chain:
            p = t["symbol"].split("-")
            dd = datetime.strptime(p[1].upper(), "%d%b%y").replace(hour=8, tzinfo=UTC)
            tte_d = (dd.timestamp() * 1000 - recv) / 86400000
            dl = abs(float(t["delta"]))
            b = "a:0-0.10" if dl < 0.10 else "b:0.10-0.25" if dl < 0.25 else "c:0.25-0.40" if dl < 0.40 else "d:0.40-0.60" if dl <= 0.60 else "e:>0.60(ITM)"
            key = (p[1], round(tte_d, 2), b)
            cl = cells[key]
            cl["n"] += 1
            cl["oi"] += float(t["openInterest"])
            bid, ask = float(t["bid1Price"]), float(t["ask1Price"])
            if bid > 0 and ask > 0:
                cl["two"] += 1
                mid = (bid + ask) / 2
                cl["spread_usd"].append(ask - bid)
                cl["spread_pct"].append(100 * (ask - bid) / mid)
                bi, ai = float(t["bid1Iv"]), float(t["ask1Iv"])
                if bi > 0 and ai > 0:
                    cl["spread_ivpt"].append(100 * (ai - bi))
                cl["bid_sz"].append(float(t["bid1Size"]))
                cl["ask_sz"].append(float(t["ask1Size"]))
            # ATM: |delta| closest to 0.5 per expiry, average of call and put mark IV
            e = (p[1], round(tte_d, 3), float(t["underlyingPrice"]))
            atm.setdefault(e, []).append((abs(dl - 0.5), float(t["markIv"]), p[3]))
        summ["chain_cells"] = [
            {"expiry": k[0], "tte_d": k[1], "delta_bucket": k[2], "n": v["n"], "two_sided": v["two"],
             "spread_usd_med": q(v["spread_usd"], 0.5), "spread_pct_mid_med": q(v["spread_pct"], 0.5),
             "spread_ivpt_med": q(v["spread_ivpt"], 0.5), "bid_sz_med": q(v["bid_sz"], 0.5), "ask_sz_med": q(v["ask_sz"], 0.5), "oi": round(v["oi"], 1)}
            for k, v in sorted(cells.items(), key=lambda kv: (kv[0][1], kv[0][2]))]
        term = []
        for (e, tte, und), v in sorted(atm.items(), key=lambda kv: kv[0][1]):
            v.sort()
            ivs = [x[1] for x in v[:2]]
            term.append({"expiry": e, "tte_d": tte, "underlying": und, "atm_mark_iv": sum(ivs) / len(ivs)})
        summ["atm_term"] = term
        tr = raw["trades"]["list"]
        ts = [int(x["time"]) for x in tr]
        span_h = (max(ts) - min(ts)) / 3600000 if ts else float("nan")
        prem = [100 * (float(x["iv"]) - float(x["mIv"])) * (1 if x["side"] == "Buy" else -1) for x in tr if float(x["iv"]) > 0 and float(x["mIv"]) > 0]
        summ["trades"] = {"n": len(tr), "span_h": span_h, "per_h": len(tr) / span_h if span_h else None,
                          "by_expiry": Counter(x["symbol"].split("-")[1] for x in tr).most_common(),
                          "size_med": q([float(x["size"]) for x in tr], 0.5), "size_p90": q([float(x["size"]) for x in tr], 0.9),
                          "notional_oz": sum(float(x["size"]) for x in tr),
                          "buy_share": sum(x["side"] == "Buy" for x in tr) / max(1, len(tr)),
                          "taker_iv_minus_mark_ivpt_signed_med": q(prem, 0.5), "taker_iv_minus_mark_ivpt_signed_mean": stt.mean(prem) if prem else None,
                          "block": sum(bool(x["isBlockTrade"]) for x in tr)}
        books = raw.get("books", [])
        lv = [len(b.get("b", [])) + len(b.get("a", [])) for b in books]
        summ["books"] = {"n": len(books), "levels_med": q(lv, 0.5), "empty": sum(1 for x in lv if x == 0)}

    # 4. hedge legs: funding and daily tracking error vs the XAUT index (08:00 -> 08:00)
    t0 = now_ms - a.days * 86400000
    fund = {}
    for sym in ("XAUTUSDT", "XAUUSDT"):
        rows, end = [], now_ms
        while end > t0:
            d = get(f"/v5/market/funding/history?category=linear&symbol={sym}&endTime={end}&limit=200")["result"]["list"]
            if not d:
                break
            rows += d
            end = min(int(r["fundingRateTimestamp"]) for r in d) - 1
        fr = [float(r["fundingRate"]) for r in rows if int(r["fundingRateTimestamp"]) >= t0]
        clean = [float(r["fundingRate"]) for r in rows if int(r["fundingRateTimestamp"]) >= 1782864000000]
        fund[sym] = {"n": len(fr), "mean_bp_per_print": 1e4 * stt.mean(fr), "ann_pct": 100 * stt.mean(fr) * 6 * 365,
                     "clean_mean_bp": 1e4 * stt.mean(clean) if clean else None, "pos_share": sum(x > 0 for x in fr) / len(fr),
                     "abs_p99_bp": 1e4 * q([abs(x) for x in fr], 0.99)}
    summ["funding"] = fund
    t1 = now_ms - 60 * 86400000
    ix = {t: c for t, _, _, _, c in klines("/v5/market/index-price-kline?category=linear&symbol=XAUTUSDT&interval=60", t1, now_ms, 3600000)}
    legs = {"XAUTUSDT_perp": "/v5/market/kline?category=linear&symbol=XAUTUSDT&interval=60",
            "XAUUSDT_perp": "/v5/market/kline?category=linear&symbol=XAUUSDT&interval=60",
            "XAUT_spot": "/v5/market/kline?category=spot&symbol=XAUTUSDT&interval=60"}
    te = {}
    for name, path in legs.items():
        px = {t: c for t, _, _, _, c in klines(path, t1, now_ms, 3600000)}
        common = sorted(set(px) & set(ix))
        basis = [1e4 * math.log(px[t] / ix[t]) for t in common]
        b8 = {t: 1e4 * math.log(px[t] / ix[t]) for t in common if datetime.fromtimestamp(t / 1000, UTC).hour == 7}
        k8 = sorted(b8)
        d1 = [b8[b] - b8[a_] for a_, b in zip(k8, k8[1:]) if b - a_ == 86400000]
        h1 = [b - a_ for a_, b in zip(basis, basis[1:])]
        te[name] = {"basis_bp_med": q(basis, 0.5), "basis_bp_p5": q(basis, 0.05), "basis_bp_p95": q(basis, 0.95),
                    "daily_basis_change_sd_bp": stt.pstdev(d1) if len(d1) > 1 else None, "hourly_basis_change_sd_bp": stt.pstdev(h1) if len(h1) > 1 else None,
                    "n_days": len(d1)}
    summ["hedge_tracking_vs_xaut_index_60d"] = te
    (OUT / "summary.json").write_text(json.dumps(summ, indent=1, default=str))
    json.dump(summ, sys.stdout, indent=1, default=str)


if __name__ == "__main__":
    main()
