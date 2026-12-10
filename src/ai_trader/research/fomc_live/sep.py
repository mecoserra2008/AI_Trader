"""Summary of Economic Projections (SEP / dot plot) fetch, parse and diff (FOMCV2).

Source: the accessible HTML version, https://www.federalreserve.gov/monetarypolicy/fomcprojtabl<YYYYMMDD>.htm, released
with the statement at SEP meetings (March, June, September, December).

- **Table 1** gives medians for real GDP growth, the unemployment rate, PCE and core PCE inflation and the federal funds
  rate (the "Memo: projected appropriate policy path") for each year and the longer run. Each variable has a row with the
  previous SEP's medians ("September projection" etc.), which is the diff base. A fetch of the previous SEP page is used
  only as a fallback when that row is missing.
- **Figure 2** (the dot plot as a table) gives the number of participants per 1/8-point rate level and year.
- **Hawkish score of the dot shift** (a documented prior, not fitted):
  ``score = clip(sum_h w_h * d_h / 50 bp, -1, 1)`` over the fed funds median changes d_h in bp. December meetings use
  next year 0.5, the year after 0.25 and the longer run 0.25, because the current-year median is fixed by then. Other
  meetings use current year 0.4, next year 0.3, the year after 0.1 and the longer run 0.2. A 50 bp weighted upward shift
  scores +1. On 2026-12-09 the shifts were +50 / +20 / +20 bp, so the score is +0.70.
"""

from __future__ import annotations

import html as _html
import re
from datetime import datetime, timezone
from html.parser import HTMLParser

import numpy as np

UA = {"User-Agent": "Mozilla/5.0 (research; fomc_live; polite polling)"}
VARS = {"change in real gdp": "gdp", "unemployment rate": "unemp", "pce inflation": "pce",
        "core pce inflation": "core_pce", "federal funds rate": "ffr"}
LR = "Longer run"


def sep_url(date: str) -> str:
    return f"https://www.federalreserve.gov/monetarypolicy/fomcprojtabl{date}.htm"


def is_sep_meeting(date: str) -> bool:
    return int(date[4:6]) in (3, 6, 9, 12)


class _Tables(HTMLParser):
    """Collects every <table> as rows of (tag, class, text) cells, with the preceding <h4> as the caption."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.tables, self._h4, self._in_h4, self._cell, self._sup = [], "", False, None, 0

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag == "h4":
            self._in_h4, self._h4 = True, ""
        elif tag == "table":
            self.tables.append({"caption": self._h4.strip(), "rows": []})
        elif tag == "tr" and self.tables:
            self.tables[-1]["rows"].append([])
        elif tag in ("td", "th") and self.tables and self.tables[-1]["rows"]:
            self._cell = [tag, a.get("class") or "", "", int(a.get("colspan") or 1)]
        elif tag == "sup":
            self._sup += 1

    def handle_endtag(self, tag):
        if tag == "h4":
            self._in_h4 = False
        elif tag in ("td", "th") and self._cell is not None:
            c = self._cell
            self.tables[-1]["rows"][-1].append((c[0], c[1], re.sub(r"\s+", " ", c[2]).strip(), c[3]))
            self._cell = None
        elif tag == "sup":
            self._sup = max(0, self._sup - 1)

    def handle_data(self, data):
        if self._in_h4:
            self._h4 += data
        if self._cell is not None and not self._sup:
            self._cell[2] += data


def _num(s: str):
    s = (s or "").replace("−", "-").replace("\xa0", "").strip()
    try:
        return float(s)
    except ValueError:
        return None


def parse_sep(page: str) -> dict:
    p = _Tables()
    p.feed(page)
    t1 = next((t for t in p.tables if t["caption"].lower().startswith("table 1")), None)
    if t1 is None:
        raise ValueError("SEP Table 1 not found")
    head = [c for c in t1["rows"][1] if c[0] == "th"]
    ncol = next(c[3] for c in t1["rows"][0] if c[2].lower().startswith("median"))
    cols = [c[2].replace("Longer Run", LR) for c in head[:ncol]]
    median, prev, prev_label, var = {}, {}, None, None
    for row in t1["rows"][2:]:
        stub = next((c for c in row if c[0] == "th"), None)
        if stub is None:
            continue
        cells = [c for c in row if c[0] == "td"]
        name = stub[2].lower()
        if "projection" in name and var is not None:
            prev_label = stub[2].replace(" projection", "")
            prev[var] = {y: _num(c[2]) for y, c in zip(cols, cells[:ncol])}
        elif name in VARS:
            var = VARS[name]
            median[var] = {y: _num(c[2]) for y, c in zip(cols, cells[:ncol])}
    dots = {}
    f2 = next((t for t in p.tables if t["caption"].lower().startswith("figure 2")), None)
    if f2 is not None:
        dcols = [c[2].replace("Longer Run", LR) for c in f2["rows"][0][1:]]
        for row in f2["rows"][1:]:
            rate = _num(row[0][2])
            if rate is None:
                continue
            for y, c in zip(dcols, row[1:]):
                n = _num(c[2])
                if n:
                    dots.setdefault(y, {})[f"{rate:.3f}"] = int(n)
    title = re.search(r"<title>(.*?)</title>", page, re.S)
    return {"columns": cols, "median": median, "prev_label": prev_label, "prev_median": prev, "dots": dots,
            "title": _html.unescape(title.group(1)).strip() if title else None}


def dot_stats(dots: dict) -> dict:
    out = {}
    for y, d in dots.items():
        v = np.repeat([float(k) for k in d], [int(n) for n in d.values()])
        if v.size:
            out[y] = {"n": int(v.size), "mean": round(float(v.mean()), 3), "median": float(np.median(v)),
                      "min": float(v.min()), "max": float(v.max())}
    return out


def hawk_score(median: dict, prev: dict, meeting_year: int, december: bool) -> dict:
    ffr, pffr = median.get("ffr") or {}, prev.get("ffr") or {}
    w = ({str(meeting_year + 1): 0.5, str(meeting_year + 2): 0.25, LR: 0.25} if december else
         {str(meeting_year): 0.4, str(meeting_year + 1): 0.3, str(meeting_year + 2): 0.1, LR: 0.2})
    d = {h: round(100 * (ffr[h] - pffr[h]), 1) for h in w if ffr.get(h) is not None and pffr.get(h) is not None}
    if not d:
        return {"score": None, "delta_bp": {}, "weights": w}
    ws = sum(w[h] for h in d)
    wbp = sum(w[h] * d[h] for h in d) / ws
    return {"score": round(float(np.clip(wbp / 50.0, -1, 1)), 3), "weighted_bp": round(wbp, 1), "delta_bp": d, "weights": w}


def diff(sep: dict, date: str, prev_sep: dict | None = None) -> dict:
    """Median changes vs the previous SEP (the page's own '<Month> projection' rows; prev_sep page as fallback)."""
    prev = dict(sep["prev_median"])
    if prev_sep is not None:
        for v, m in prev_sep["median"].items():
            prev.setdefault(v, m)
    y = int(date[:4])
    delta = {}
    for v, m in sep["median"].items():
        pm = prev.get(v) or {}
        delta[v] = {h: (round(m[h] - pm[h], 2) if m.get(h) is not None and pm.get(h) is not None else None) for h in m}
    hs = hawk_score(sep["median"], prev, y, date[4:6] == "12")
    return {"prev_median": prev, "delta": delta, "hawk": hs}


def summary_pt(sep: dict, d: dict) -> str:
    """One line (Portuguese, for the artifact): fed funds medians now vs previous and the score."""
    ffr, p = sep["median"].get("ffr") or {}, d["prev_median"].get("ffr") or {}
    parts = []
    for h in sep["columns"]:
        if ffr.get(h) is None:
            continue
        lab = "LR" if h == LR else h
        parts.append(f"{lab} {ffr[h]:.1f}" + (f" ({p[h]:.1f})" if p.get(h) is not None else ""))
    s = d["hawk"].get("score")
    return ("SEP fed funds mediana: " + ", ".join(parts) + f" [entre parênteses: {sep.get('prev_label') or 'anterior'}]"
            + (f"; score dos dots {s:+.2f}" if s is not None else ""))


def fetch(date: str, timeout: float = 10.0) -> str | None:
    import requests

    try:
        r = requests.get(sep_url(date), timeout=timeout, headers=UA)
    except Exception:
        return None
    if r.status_code != 200 or "Table 1" not in r.text:
        return None
    return r.content.decode("utf-8", errors="replace")


def build(date: str, page: str, prev_page: str | None = None) -> dict:
    sep = parse_sep(page)
    prev = parse_sep(prev_page) if prev_page else None
    d = diff(sep, date, prev)
    return {"t_found": datetime.now(timezone.utc).isoformat(), "url": sep_url(date), "date": date, **sep,
            "prev_median": d["prev_median"], "delta": d["delta"], "dot_stats": dot_stats(sep["dots"]),
            "hawk": d["hawk"], "summary_pt": summary_pt(sep, d)}


def sep_loop(out_dir, date: str, start_at: datetime, stop_at: datetime, log=print, stop_flag=None, prev_date: str | None = None):
    """Poll every 15 s from start_at; write sep.json once the SEP page is up."""
    import time

    from .feeds import now_utc, write_json

    path = out_dir / "sep.json"
    if path.exists():
        return
    while now_utc() < start_at and not (stop_flag and stop_flag()):
        time.sleep(5)
    while now_utc() < stop_at and not (stop_flag and stop_flag()):
        page = fetch(date)
        if page:
            try:
                doc = build(date, page, fetch(prev_date) if prev_date else None)
                write_json(path, doc)
                log(f"SEP found: {doc['summary_pt']}")
                return
            except Exception as e:
                log(f"SEP parse error: {e}")
        time.sleep(15)


if __name__ == "__main__":
    import json
    import sys

    from .feeds import write_json

    dt = sys.argv[1]
    pg = fetch(dt)
    if not pg:
        sys.exit(f"no SEP page for {dt}")
    doc = build(dt, pg)
    if len(sys.argv) > 2:
        from pathlib import Path
        write_json(Path(sys.argv[2]) / "sep.json", doc)
    print(json.dumps({k: doc[k] for k in ("median", "prev_label", "prev_median", "delta", "hawk", "summary_pt")}, indent=1))
