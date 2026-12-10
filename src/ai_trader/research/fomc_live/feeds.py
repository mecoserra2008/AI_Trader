"""Side feeds: Bybit public prices (no keys) and the FOMC statement fetch/diff."""
from __future__ import annotations

import difflib
import html
import json
import re
import time
from datetime import datetime, timezone

import requests

UA = {"User-Agent": "Mozilla/5.0 (research; fomc_live; polite polling)"}
# Bybit linear perps (public REST). SPYUSDT intentionally excluded. SPXUSDT is a memecoin, not the S&P.
PRICE_SYMBOLS = {
    "BTCUSDT": "BTC", "ETHUSDT": "ETH", "XAUTUSDT": "gold (XAUT)", "XAUUSDT": "gold (XAU)",
    "QQQUSDT": "Nasdaq-100 (QQQ)", "IWMUSDT": "Russell 2000 (IWM)", "TLTUSDT": "20y+ UST (TLT)",
    "EURUSDUSDT": "EURUSD (USD inverse)", "USDJPYUSDT": "USDJPY",
}


def now_utc() -> datetime:
    return datetime.now(timezone.utc)


def fetch_prices() -> dict:
    out = {}
    for sym in PRICE_SYMBOLS:
        try:
            r = requests.get("https://api.bybit.com/v5/market/tickers",
                             params={"category": "linear", "symbol": sym}, timeout=5, headers=UA)
            t = r.json()["result"]["list"][0]
            out[sym] = {"last": float(t["lastPrice"]), "mark": float(t["markPrice"]),
                        "bid": float(t["bid1Price"] or 0), "ask": float(t["ask1Price"] or 0)}
        except Exception as e:
            out[sym] = {"err": str(e)[:80]}
    return out


# ----------------------------------------------------------------- statement
def statement_url(date: str) -> str:
    return f"https://www.federalreserve.gov/newsevents/pressreleases/monetary{date}a.htm"


def fetch_statement(date: str) -> str | None:
    try:
        r = requests.get(statement_url(date), timeout=10, headers=UA)
    except Exception:
        return None
    if r.status_code != 200:
        return None
    page = r.content.decode("utf-8", errors="replace")
    m = re.search(r'<div class="col-xs-12 col-sm-8 col-md-8">(.*?)</div>', page, re.S)
    body = m.group(1) if m else page
    paras = re.findall(r"<p[^>]*>(.*?)</p>", body, re.S)
    txt = "\n".join(html.unescape(re.sub(r"<[^>]+>", "", p)).strip() for p in paras)
    txt = re.sub(r"[ \t]+", " ", txt).strip()
    return txt if "Committee" in txt else None


def _sents(t: str) -> list[str]:
    t = t.split("For media inquiries")[0]
    return [s.strip() for s in re.split(r"(?<!\s[A-Z]\.)(?<![A-Z]\.[A-Z]\.)(?<=[.!?])\s+|\n", t) if len(s.split()) >= 4]


def parse_decision(t: str) -> dict:
    d = {}
    t = re.sub("[\u202f\u00a0\u2009]", " ", t)
    m = re.search(r"decided to (\w+) the target range for the federal funds rate"
                  r"(?: by ([\d/\-]+) percentage points?)? (?:to|at) ([\d\-/]+ to [\d\-/]+) percent", t)
    if m:
        d["action"], d["range"] = m.group(1), m.group(3).strip()
        if m.group(2):
            d["step"] = m.group(2) + " pp"
    m = re.search(r"Voting against[^\n]*", t)
    d["dissents"] = m.group(0) if m else None
    m = re.search(r"by a (\d+\s*[–-]\s*\d+) vote", t)
    d["vote"] = m.group(1) if m else None
    return d


def diff_statements(new: str, old: str) -> dict:
    ns, os_ = _sents(new), _sents(old)
    changed, removed = [], []
    sm = difflib.SequenceMatcher(a=os_, b=ns, autojunk=False)
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag in ("replace", "insert"):
            for s in ns[j1:j2]:
                best = difflib.get_close_matches(s, os_, n=1, cutoff=0.4)
                wd = None
                if best:
                    wd = [w for w in difflib.ndiff(best[0].split(), s.split()) if w[:1] in "+-"]
                changed.append({"new": s, "old": best[0] if best else None, "word_diff": wd})
        if tag in ("replace", "delete"):
            removed.extend(os_[i1:i2])
    return {"changed": changed, "removed": removed}


def write_json(path, obj):
    tmp = str(path) + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)
    import os
    os.replace(tmp, path)


def statement_loop(out_dir, date: str, prev_date: str, scorer_fn, start_at: datetime, stop_at: datetime,
                   log=print, stop_flag=None):
    """Poll every 15 s from start_at; write statement.json once found."""
    path = out_dir / "statement.json"
    if path.exists():
        return
    old = fetch_statement(prev_date) or ""
    while now_utc() < start_at and not (stop_flag and stop_flag()):
        time.sleep(5)
    while now_utc() < stop_at and not (stop_flag and stop_flag()):
        txt = fetch_statement(date)
        if txt:
            t0 = now_utc()
            dec = parse_decision(txt)
            dif = diff_statements(txt, old) if old else {"changed": [], "removed": []}
            ch = [c["new"] for c in dif["changed"]]
            sc = scorer_fn(" ".join(ch)) if ch else {}
            full = scorer_fn(txt)
            write_json(path, {"t_found": t0.isoformat(), "url": statement_url(date), "prev_url": statement_url(prev_date),
                              "decision": dec, "changed_sentences": dif["changed"], "removed_sentences": dif["removed"],
                              "hawk_changed": sc.get("hawk_text"), "tone_changed": sc.get("tone_text"),
                              "changed_sent_scores": sc.get("sent_scores"),
                              "hawk_full": full.get("hawk_text"), "tone_full": full.get("tone_text"),
                              "text": txt})
            log(f"statement found {t0.isoformat()} decision={dec} hawk_changed={sc.get('hawk_text')}")
            return
        time.sleep(15)
