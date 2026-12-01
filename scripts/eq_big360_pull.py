"""EQ: read-only pull from the user's BiG360 API (http://127.0.0.1:8010), GET requests only, <= 2 requests / s.

    .venv/Scripts/python.exe scripts/eq_big360_pull.py map        # resolve every Bybit stock / ETF perp + overview / context
    .venv/Scripts/python.exe scripts/eq_big360_pull.py detail SYM ...   # earnings, sentiment, technicals, model for names
    .venv/Scripts/python.exe scripts/eq_big360_pull.py calendar   # earnings / corporate-events calendar 11-30 .. 01-15

Never POSTs, never triggers jobs, never asks the quotes service to poll (no /live/quotes ids). SPYUSDT is not in the input
universe. Raw replies -> data/research/eq/big360/raw/<symbol>__<endpoint>.json; the flat map -> data/research/eq/big360_map.csv.
"""

from __future__ import annotations

import csv
import json
import re
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "research" / "eq"
RAW = OUT / "big360" / "raw"
UNIV = ROOT / "data" / "research" / "bybit_universe" / "instruments_20261129.csv"
API = "http://127.0.0.1:8010"
MIN_GAP = 0.6  # s between request starts (<= ~1.7 req/s)
_last = [0.0]


def get(path: str, timeout: float = 60) -> tuple[int, dict | list | None]:
    wait = MIN_GAP - (time.time() - _last[0])
    if wait > 0:
        time.sleep(wait)
    _last[0] = time.time()
    req = urllib.request.Request(API + path, method="GET", headers={"Accept": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read().decode())
    except urllib.error.HTTPError as e:
        return e.code, None
    except Exception:  # noqa: BLE001
        return -1, None


def ref_for(row: dict) -> str:
    u, reg = row["underlying"].strip(), row["region"]
    if reg == "US":
        return f"{u} US"
    if reg == "KR":
        return f"{u} KS"
    if reg == "CN":
        return f"{u} CH"
    if reg == "HK":
        code = re.sub(r"HK$", "", u)
        return f"{int(code):04d} HK"
    return u


def save(sym: str, ep: str, obj) -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    tmp = RAW / f"{sym}__{ep}.json.part"
    tmp.write_text(json.dumps(obj), encoding="utf-8")
    tmp.replace(RAW / f"{sym}__{ep}.json")  # atomic: a sleep / kill never leaves a half-written file


def universe() -> list[dict]:
    rows = list(csv.DictReader(UNIV.open(encoding="utf-8")))
    return [r for r in rows if r["type"] in ("stock", "ETF") and r["symbol"] != "SPYUSDT"]


def load(sym: str, ep: str):
    p = RAW / f"{sym}__{ep}.json"
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001 - half-written: redo
        p.unlink(missing_ok=True)
        return None


def cmd_map() -> None:
    """Resumable: a symbol whose overview + context (or instrument) are on disk is not requested again."""
    out = []
    for r in universe():
        sym, ref = r["symbol"], ref_for(r)
        res = load(sym, "resolve")
        ov0, cx0, in0 = load(sym, "overview"), load(sym, "context"), load(sym, "instrument")
        if res is None and ov0 and cx0:
            res = {"security": ov0.get("security")}
        if res is None and in0:
            res = {"security": {k: in0.get(k) for k in ("security_id", "ticker", "name")}}
        st = 200 if res is not None else None
        if res is None:
            st, res = get("/api/v1/bql/resolve?q=" + urllib.parse.quote(ref))
            if res is not None:
                save(sym, "resolve", res)
        sec = (res or {}).get("security") if isinstance(res, dict) else None
        row = {"symbol": sym, "type": r["type"], "region": r["region"], "underlying": r["underlying"], "bybit_name": r["name"],
               "ref": ref, "resolve_status": st, "security_id": "", "big_ticker": "", "big_name": "", "sector": "", "subsector": "",
               "mcap_usd": "", "ov_status": "", "ctx_status": ""}
        if sec:
            sid = sec["security_id"]
            row.update(security_id=sid, big_ticker=sec.get("ticker"), big_name=sec.get("name"), sector=sec.get("sector_id") or "",
                       subsector=sec.get("subsector_id") or "", mcap_usd=sec.get("market_cap_usd") or "")
            if sid.startswith(("ETF:", "IDX:")):
                if in0 is not None:
                    row["ov_status"] = 200
                else:
                    st2, ov = get(f"/api/v1/instruments/{urllib.parse.quote(sid)}")
                    row["ov_status"] = st2
                    if ov is not None:
                        save(sym, "instrument", ov)
            else:
                if ov0 is not None:
                    row["ov_status"] = 200
                else:
                    st2, ov = get(f"/api/v1/companies/{sid}/overview")
                    row["ov_status"] = st2
                    if ov is not None:
                        save(sym, "overview", ov)
                if cx0 is not None:
                    row["ctx_status"] = 200
                else:
                    st3, cx = get(f"/api/v1/technicals/{sid}/context")
                    row["ctx_status"] = st3
                    if cx is not None:
                        save(sym, "context", cx)
        out.append(row)
        print(f"{sym:22} {ref:14} -> {row['security_id'] or '-'} {row['ov_status']} {row['ctx_status']}", flush=True)
    with (OUT / "big360_map.csv").open("w", newline="\n", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(out)
    print(f"mapped {sum(1 for o in out if o['security_id'])} / {len(out)}")


def cmd_detail(syms: list[str]) -> None:
    m = {r["symbol"]: r for r in csv.DictReader((OUT / "big360_map.csv").open(encoding="utf-8"))}
    for s in syms:
        sid = m.get(s, {}).get("security_id")
        if not sid or sid.startswith(("ETF:", "IDX:")):
            print(f"{s}: no company id, skipped")
            continue
        for ep, path in (("earnings", f"/api/v1/companies/{sid}/earnings?history=12"),
                         ("sentiment", f"/api/v1/companies/{sid}/sentiment?days=60"),
                         ("technicals", f"/api/v1/companies/{sid}/technicals"),
                         ("model", f"/api/v1/companies/{sid}/model?horizon=1M"),
                         ("scores", f"/api/v1/companies/{sid}/scores?history_days=120"),
                         ("prices", f"/api/v1/companies/{sid}/prices?from=2026-04-01")):
            if (RAW / f"{s}__{ep}.json").exists():
                continue
            st, obj = get(path)
            if obj is not None:
                save(s, ep, obj)
            print(f"{s} {ep} {st}", flush=True)


def cmd_calendar() -> None:
    st, obj = get("/api/v1/earnings/calendar?from=2026-11-30&to=2027-01-15&limit=20000&compact=true", timeout=120)
    print("calendar", st)
    if obj is not None:
        (OUT / "big360").mkdir(parents=True, exist_ok=True)
        (OUT / "big360" / "earnings_calendar_20261130_20270115.json").write_text(json.dumps(obj), encoding="utf-8")


if __name__ == "__main__":
    c = sys.argv[1]
    if c == "map":
        cmd_map()
    elif c == "detail":
        cmd_detail(sys.argv[2:])
    elif c == "calendar":
        cmd_calendar()
