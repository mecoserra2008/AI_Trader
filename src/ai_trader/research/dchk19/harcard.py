"""D-HARCARD (DCHK19 exact check, descriptive): where a daily HAR sigma is computed and printed, and how often it is
unavailable per session, slot and coin, by listing age.

(1) code census at origin/main (git grep); (2) print census: data/sessions/S<date>-<hhmm>/ since 2026-11-15 (cards.txt,
PACKET.md, candidates.json; per session and coin, 'HAR day' a number or nan) and desk snapshots (every file of each slot, one
slot at a time, text hits); research/reports/market_state; (3) unavailable share by listing age (first Bybit 1h bar in the
lake, read_asof, read only); (4) arm: tools.market_state.state_card's har_sigma_day beside the printed 'HAR day' for the coins
of the last session (imported read only). The journal search for state.market_card calls is done with ripgrep outside this
module and passed in as a file (journal_hits.json), so this module never walks data/journal itself.

    $G .venv/Scripts/python.exe -m ai_trader.research.dchk19.harcard
"""

from __future__ import annotations

import json
import math
import re
import sys
from collections import defaultdict
from datetime import datetime, timezone

import polars as pl

from . import common as C

SESS = C.ROOT / "data" / "sessions"
DESK = C.ROOT / "research" / "desk"
UTC = timezone.utc
PATTERNS = ("har_sigma_day", "har_short_fit", "har_unavailable", "har_day", "daily_logHAR", "HAR day", "_daily_har", "loghar")
SNAP_PAT = re.compile(r"har_sigma_day|har_short_fit|har_unavailable|har_day|daily_logHAR|HAR day|HAR σ|HAR sigma")
CARD_HEAD = re.compile(r"^([A-Z0-9]{2,30}USDT?)\s")
HAR_TXT = re.compile(r"HAR day (nan|-?[0-9.]+)%")


def code_census() -> list[dict]:
    out = []
    for pat in PATTERNS:
        try:
            txt = C.git("grep", "-n", "-F", pat, "origin/main", "--", "src", "scripts")
        except Exception:  # noqa: BLE001
            continue
        for ln in txt.splitlines():
            _, path, no, *rest = ln.split(":", 3)
            if "/research/" in path and not path.endswith("research/frame.py"):
                continue
            out.append({"pattern": pat, "file": path, "line": int(no), "text": (rest[0] if rest else "").strip()[:200]})
    seen, uniq = set(), []
    for r in out:
        k = (r["file"], r["line"])
        if k not in seen:
            seen.add(k)
            uniq.append(r)
    return sorted(uniq, key=lambda r: (r["file"], r["line"]))


def parse_cards(txt: str) -> dict[str, str]:
    """{symbol: 'nan' | value} from cards.txt (header line 'SYMBOL price ...', then '  vol: ... HAR day x%')."""
    out, cur = {}, None
    for ln in txt.splitlines():
        m = CARD_HEAD.match(ln)
        if m and not ln.startswith(" "):
            cur = m.group(1)
            continue
        h = HAR_TXT.search(ln)
        if h and cur:
            out[cur] = h.group(1)
    return out


def parse_packet(txt: str) -> dict[str, str]:
    """{symbol: value} from PACKET.md ('- SYMBOL price | bar ...' then '- vol: ... HAR day x% (R-VOL-20)')."""
    out, cur = {}, None
    for ln in txt.splitlines():
        m = re.match(r"^- ([A-Z0-9]{2,30}USDT?) ", ln)
        if m:
            cur = m.group(1)
            continue
        h = HAR_TXT.search(ln)
        if h and cur:
            out[cur] = h.group(1)
    return out


def sessions() -> list[dict]:
    rows = []
    for d in sorted(SESS.iterdir()):
        m = re.fullmatch(r"S(\d{8})-(\d{4})", d.name)
        if not (d.is_dir() and m) or m.group(1) < "20261115":
            continue
        t = datetime.strptime(m.group(1) + m.group(2), "%Y%m%d%H%M").replace(tzinfo=UTC)
        r = {"session": d.name, "t": t.isoformat(), "cards": {}, "packet": {}, "cand_har_null": 0, "cand_n": 0, "files": sorted(p.name for p in d.iterdir())}
        if (d / "cards.txt").is_file():
            r["cards"] = parse_cards((d / "cards.txt").read_text(encoding="utf-8", errors="replace"))
        if (d / "PACKET.md").is_file():
            r["packet"] = parse_packet((d / "PACKET.md").read_text(encoding="utf-8", errors="replace"))
        if (d / "candidates.json").is_file():
            try:
                cands = json.loads((d / "candidates.json").read_text(encoding="utf-8"))
                cands = cands if isinstance(cands, list) else cands.get("candidates", [])
                for c in cands:
                    if "har_day" in c:
                        r["cand_n"] += 1
                        v = c.get("har_day")
                        r["cand_har_null"] += v is None or (isinstance(v, float) and not math.isfinite(v))
            except (json.JSONDecodeError, AttributeError):
                r["cand_err"] = True
        rows.append(r)
    return rows


def snapshot_hits() -> dict:
    per_day: dict = defaultdict(lambda: {"slots": 0, "slots_with_hit": 0, "hits": 0})
    files_hit: dict = defaultdict(int)
    for d in sorted(DESK.iterdir()):
        if not (d.is_dir() and re.fullmatch(r"\d{4}-\d{2}-\d{2}", d.name)):
            continue
        for s in sorted(d.iterdir()):
            if not (s.is_dir() and (s / "index.json").is_file()):
                continue
            n = 0
            for f in s.iterdir():                     # one slot at a time
                if f.is_file() and f.suffix in (".json", ".md"):
                    k = len(SNAP_PAT.findall(f.read_text(encoding="utf-8", errors="replace")))
                    if k:
                        files_hit[f.name] += k
                    n += k
            pd = per_day[d.name]
            pd["slots"] += 1
            pd["slots_with_hit"] += n > 0
            pd["hits"] += n
    return {"per_day": dict(per_day), "files_hit": dict(files_hit)}


def listing_age(symbols: list[str]) -> dict[str, str | None]:
    from ai_trader.storage.lake import Lake

    lake = Lake()
    out = {}
    for s in symbols:                       # one symbol at a time, two columns
        try:
            f = lake.read_asof("bars", datetime.now(UTC), symbols=[s], filters={"venue": "bybit", "price_type": "last", "freq": "1h"},
                               columns=["event_ts"])
            out[s] = f["event_ts"].min().isoformat() if f.height else None
        except Exception as e:  # noqa: BLE001
            out[s] = f"error: {type(e).__name__}"
    return out


def arm_compare(sess: dict) -> list[dict]:
    """tools.market_state's har_sigma_day at the session time, built exactly as state_card builds it (market_frame 1h without
    funding / OI, risk.sigma.pin_base, regimes.label 1.0, daily_measures known at as_of, _vol_block) but without the card's
    liquidation / instrument / flow reads (the full state_card hit the 600 MB cap), beside the printed 'HAR day' and
    agent.session._daily_har recomputed on the same frame. All imported read only."""
    from ai_trader.agent import session as SS
    from ai_trader.risk.sigma import pin_base
    from ai_trader.storage.lake import Lake
    from ai_trader.features.realized import daily_measures
    from ai_trader.research.frame import market_frame
    from ai_trader.research.regimes import label
    from ai_trader.tools import market_state as ms

    lake = Lake()
    t = datetime.fromisoformat(sess["t"])
    out = []
    printed = sess["cards"] or sess["packet"]
    for sym, v in sorted(printed.items()):
        try:
            f = market_frame(sym, "1h", t, lake=lake, funding=False, oi=False)
            f = label(pin_base(f), 1.0)
            daily = daily_measures(f.select("event_ts", "open", "high", "low", "close"), "1h").filter(pl.col("known_ts") <= t)
            flags: list[str] = []
            vol = ms._vol_block(f, daily, flags)
            h = vol.get("har_sigma_day")
            hs = SS._daily_har(f)
            out.append({"symbol": sym, "printed_har_day_pct": None if v == "nan" else float(v),
                        "session_daily_har_recomputed_pct": None if not math.isfinite(hs) else round(100 * hs, 3),
                        "market_state_har_sigma_day_pct": None if h is None else round(100 * h, 3),
                        "robust_sigma_day_pct": None if vol.get("robust_sigma_day") is None else round(100 * vol["robust_sigma_day"], 3),
                        "har_flags": [x for x in flags if x.startswith("har")], "har_for_day": vol.get("har_for_day"),
                        "last_complete_day": vol.get("last_complete_day"),
                        "zones_4h_width_source": "har_sigma_day" if h else "robust_sigma_day"})
        except Exception as e:  # noqa: BLE001
            out.append({"symbol": sym, "error": f"{type(e).__name__}: {str(e)[:120]}"})
    return out


def main() -> dict:
    code = code_census()
    S = sessions()
    coins = sorted({c for r in S for c in (r["cards"] or r["packet"])})
    first = listing_age(coins)
    per_coin: dict = defaultdict(lambda: {"sessions": 0, "nan": 0, "ages_days": []})
    bins = {"<180": [0, 0], "180-365": [0, 0], ">=365": [0, 0], "unknown": [0, 0]}
    n_sess_nan = 0
    for r in S:
        pr = r["cards"] or r["packet"]
        any_nan = False
        for sym, v in pr.items():
            pc = per_coin[sym]
            pc["sessions"] += 1
            nan = v == "nan"
            pc["nan"] += nan
            any_nan |= nan
            f0 = first.get(sym)
            if f0 and not str(f0).startswith("error"):
                age = (datetime.fromisoformat(r["t"]) - datetime.fromisoformat(f0)).total_seconds() / 86400
                pc["ages_days"].append(round(age, 1))
                b = "<180" if age < 180 else ("180-365" if age < 365 else ">=365")
            else:
                b = "unknown"
            bins[b][0] += 1
            bins[b][1] += nan
        n_sess_nan += any_nan
    pcs = {k: {"sessions": v["sessions"], "nan": v["nan"], "first_bar": first.get(k), "age_min_days": min(v["ages_days"]) if v["ages_days"] else None,
               "age_max_days": max(v["ages_days"]) if v["ages_days"] else None} for k, v in sorted(per_coin.items())}
    snaps = snapshot_hits()
    ms_reports = {}
    for p in sorted((C.ROOT / "research" / "reports" / "market_state").glob("*.json")):
        try:
            j = json.loads(p.read_text(encoding="utf-8"))
            ms_reports[p.name] = {"har_unavailable": j.get("har_unavailable") if isinstance(j, dict) else None,
                                  "n_cards": len(j.get("cards", [])) if isinstance(j, dict) else None}
        except json.JSONDecodeError:
            ms_reports[p.name] = {"error": "json"}
    jh = C.load("journal_hits.json") if (C.OUT / "journal_hits.json").exists() else None
    last = next((r for r in reversed(S) if (r["cards"] or r["packet"])), None)
    arm = arm_compare(last) if last else []
    out = {"code_sites": code, "sessions": len(S), "sessions_with_print": sum(bool(r["cards"] or r["packet"]) for r in S),
           "session_coin_prints": sum(len(r["cards"] or r["packet"]) for r in S), "session_coin_nan": sum(v["nan"] for v in pcs.values()),
           "sessions_with_any_nan": n_sess_nan, "candidates_with_har_day": sum(r["cand_n"] for r in S),
           "candidates_har_null": sum(r["cand_har_null"] for r in S), "first_session": S[0]["session"] if S else None,
           "last_session": S[-1]["session"] if S else None, "per_coin": pcs, "age_bins": {k: {"prints": v[0], "nan": v[1]} for k, v in bins.items()},
           "snapshots": snaps, "market_state_reports": ms_reports, "journal_market_card": jh,
           "arm_last_session": {"session": last["session"] if last else None, "rows": arm},
           "per_session": [{"session": r["session"], "coins": len(r["cards"] or r["packet"]), "nan": sum(v == "nan" for v in (r["cards"] or r["packet"]).values()),
                            "src": "cards.txt" if r["cards"] else ("PACKET.md" if r["packet"] else None)} for r in S]}
    C.save("d_harcard.json", out)
    C.log("sessions", out["sessions"], "prints", out["session_coin_prints"], "nan", out["session_coin_nan"], "arm", len(arm))
    return out


def exposure() -> dict:
    """Listing age of the desk's tokens in the latest snapshot slot (xs.json tokens, the cross-section universe) against the
    two HAR paths' history floors: market_state (>= 31 complete days, full fit from day 180, 60-day short fit) and
    agent.session._daily_har (180 days, no fallback). First-bar age only; market_frame's listing burn-in (14-30 days) shifts
    the floors later (disclosed)."""
    d = C.load("d_harcard.json")
    slots = sorted(p for p in DESK.glob("2026-12-*/[0-9][0-9][0-9][0-9]") if (p / "xs.json").is_file())
    s = slots[-1]
    xs = json.loads((s / "xs.json").read_text(encoding="utf-8"))
    as_of = C.utc(xs.get("as_of"))
    syms = sorted({t["symbol"] for t in xs.get("tokens", []) if t.get("symbol")})
    first = listing_age(syms)
    bins = {"<31d (both unavailable)": [], "31-60d (both unavailable)": [], "61-180d (market_state short fit; packet nan)": [], ">=181d (both available)": [], "unknown": []}
    for k, f0 in first.items():
        if not f0 or str(f0).startswith("error"):
            bins["unknown"].append(k)
            continue
        age = (as_of - datetime.fromisoformat(f0)).total_seconds() / 86400
        b = "<31d (both unavailable)" if age < 31 else "31-60d (both unavailable)" if age < 61 else "61-180d (market_state short fit; packet nan)" if age < 181 else ">=181d (both available)"
        bins[b].append(k)
    d["desk_exposure"] = {"slot": f"{s.parent.name}/{s.name}", "tokens": len(syms), "bins": {k: {"n": len(v), "symbols": v} for k, v in bins.items()}}
    C.save("d_harcard.json", d)
    C.log("exposure", {k: len(v) for k, v in bins.items()})
    return d


def arm_only() -> dict:
    d = C.load("d_harcard.json")
    last = next((r for r in reversed(sessions()) if (r["cards"] or r["packet"])), None)
    d["arm_last_session"] = {"session": last["session"] if last else None, "rows": arm_compare(last) if last else [],
                             "note": "rerun as arm_only: the first run's full state_card hit the 600 MB cap (OutOfMemory on every coin)"}
    C.save("d_harcard.json", d)
    C.log("arm", d["arm_last_session"]["rows"])
    return d


if __name__ == "__main__":
    {"arm": arm_only, "exposure": exposure}.get((sys.argv[1:] or ["main"])[0], main)()
