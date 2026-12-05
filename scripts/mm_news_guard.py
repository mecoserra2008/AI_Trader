"""News / risk guard for the live market maker (`atx mm`): writes control files the bot reads every tick.

    .venv/Scripts/python.exe scripts/mm_news_guard.py --config config/mm_mix20.yaml [--until 2026-11-29T22:30:00Z]

Files in data/mm/control/ (see crates/atx/src/mm.rs `read_control`):
  PAUSE            no new inventory on any symbol (exits and reduce-only orders continue)
  PAUSE_<SYMBOL>   the same for one symbol
The guard never writes STOP (a full wind-down is a person's decision or the bot's own loss limits / deadline).

Triggers (each pause has an expiry; the file is removed when every trigger on it has expired):
  - gates.json (scripts/live_gates.py) missing, unreadable or older than 3 min      -> PAUSE (fail safe)
  - a release window (CPI / NFP / FOMC) active in gates.json                        -> PAUSE until it ends
  - BTCUSDT jump intensity >= 2.5x its baseline                                       -> PAUSE 20 min (BTC drags every alt)
  - the symbol's own jump gate elevated                                              -> PAUSE_<SYMBOL> 30 min
  - a liquidation cascade >= $100k on the symbol in logs/tape.log                    -> PAUSE_<SYMBOL> 30 min
  - a Bybit announcement naming the symbol's coin with a risk keyword                -> PAUSE_<SYMBOL> 6 h
    (delist, suspend, maintenance, hack, exploit, outage, migration, upgrade, halt, rebrand, swap, redenomination)
Public data only; no keys, no orders. Log: logs/mm_news_guard.log.
"""
from __future__ import annotations

import argparse
import json
import re
import time
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
CTL = ROOT / "data" / "mm" / "control"
GATES = ROOT / "data" / "live" / "gates.json"
TAPE = ROOT / "logs" / "tape.log"
LOG = ROOT / "logs" / "mm_news_guard.log"
STATE = CTL / "guard_state.json"
ANN_URL = "https://api.bybit.com/v5/announcements/index?locale=en-US&limit=30"
RISK_WORDS = re.compile(r"\b(delist\w*|suspen\w*|maintenance|hack\w*|exploit\w*|outage|migrat\w*|upgrade\w*|halt\w*|rebrand\w*|"
                        r"token swap|redenominat\w*)\b", re.I)
BTC_ALL_RATIO = 2.5   # BTC jump intensity (x baseline) that pauses the whole book; the gate's own threshold (1.54) is
                      # met ~20% of minutes, so it would pause the book most of a quiet weekend
LIQ_RE = re.compile(r"ALERT (\d{2}:\d{2}:\d{2})\.\d+Z (\S+) LIQ_CASCADE .*?\$([0-9.]+)([kM])")


def log(msg: str) -> None:
    line = f"{datetime.now(UTC):%Y-%m-%dT%H:%M:%SZ} {msg}"
    print(line, flush=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def now_s() -> float:
    return time.time()


def load_state() -> dict:
    try:
        return json.loads(STATE.read_text(encoding="utf-8"))
    except Exception:
        return {"pauses": {}, "seen_ann": []}


def save_state(st: dict) -> None:
    tmp = STATE.with_suffix(".tmp")
    tmp.write_text(json.dumps(st), encoding="utf-8")
    tmp.replace(STATE)


def add_pause(st: dict, key: str, why: str, secs: float) -> None:
    """key = 'ALL' or a symbol; keeps the latest expiry per (key, reason)."""
    until = now_s() + secs
    cur = st["pauses"].setdefault(key, {})
    if why not in cur or cur[why] < until:
        if why not in cur:
            log(f"pause {key}: {why} for {secs / 60:.0f} min")
        cur[why] = until


def gates_triggers(st: dict, symbols: list[str], jump_gates: bool = True) -> None:
    try:
        g = json.loads(GATES.read_text(encoding="utf-8"))
        age_s = now_s() - g["written_ms"] / 1000
    except Exception as e:
        add_pause(st, "ALL", f"gates unreadable ({type(e).__name__})", 120)
        return
    if age_s > 180:
        add_pause(st, "ALL", f"gates stale ({age_s:.0f}s)", 120)
        return
    for w in g.get("release_windows") or []:
        if isinstance(w, dict) and w.get("active"):
            end = w.get("end_ms") or (now_s() * 1000 + 30 * 60_000)
            add_pause(st, "ALL", f"release window {w.get('event', '')}", max(60, end / 1000 - now_s()))
    if not (g.get("calendar") or {}).get("ok", True):
        add_pause(st, "ALL", "release calendar not ok", 120)
    if not jump_gates:  # --no-jump-gates (user 2026-12-05): only the MM's own shock / toxicity pauses react to jumps
        return
    jump = g.get("jump") or {}
    btc = jump.get("BTCUSDT") or {}
    if btc.get("elevated") and float(btc.get("ratio") or 0) >= BTC_ALL_RATIO:
        if "BTC jump intensity high" not in st["pauses"].get("ALL", {}):
            log(f"BTC jump intensity x{float(btc['ratio']):.1f} (>= {BTC_ALL_RATIO}x)")
        add_pause(st, "ALL", "BTC jump intensity high", 20 * 60)
    for s in symbols:
        if (jump.get(s) or {}).get("elevated"):
            add_pause(st, s, "jump gate elevated", 30 * 60)


def on_battery() -> bool | None:
    """True when Windows reports the AC line offline (GetSystemPowerStatus), None if unknown."""
    try:
        import ctypes

        class SPS(ctypes.Structure):
            _fields_ = [("ACLineStatus", ctypes.c_ubyte), ("BatteryFlag", ctypes.c_ubyte), ("BatteryLifePercent", ctypes.c_ubyte),
                        ("SystemStatusFlag", ctypes.c_ubyte), ("BatteryLifeTime", ctypes.c_ulong), ("BatteryFullLifeTime", ctypes.c_ulong)]
        s = SPS()
        if not ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(s)):
            return None
        return {0: True, 1: False}.get(s.ACLineStatus)
    except Exception:
        return None


def power_triggers(st: dict) -> None:
    # a PC on battery can hibernate at the critical level (2026-11-29 09:22-15:20 UTC): never add inventory on battery
    if on_battery():
        add_pause(st, "ALL", "PC on battery", 90)


def tape_triggers(st: dict, symbols: list[str]) -> None:
    try:
        with TAPE.open("rb") as f:
            f.seek(0, 2)
            f.seek(max(0, f.tell() - 400_000))
            text = f.read().decode("utf-8", "replace")
    except Exception:
        return
    now = datetime.now(UTC)
    for m in LIQ_RE.finditer(text):
        hhmmss, sym, num, unit = m.groups()
        if sym not in symbols:
            continue
        usd = float(num) * (1e6 if unit == "M" else 1e3)
        if usd < 100_000:
            continue
        t = datetime.strptime(now.strftime("%Y-%m-%d ") + hhmmss, "%Y-%m-%d %H:%M:%S").replace(tzinfo=UTC)
        age = (now - t).total_seconds()
        if 0 <= age <= 600:
            add_pause(st, sym, f"liquidation cascade ${usd / 1e3:.0f}k at {hhmmss}Z", 30 * 60 - age)


def announcement_triggers(st: dict, symbols: list[str]) -> None:
    try:
        with urllib.request.urlopen(ANN_URL, timeout=15) as r:
            items = json.load(r)["result"]["list"]
    except Exception as e:
        log(f"announcements fetch failed ({type(e).__name__}); retry next round")
        return
    coins = {s[:-4]: s for s in symbols if s.endswith("USDT")}
    seen = set(st.get("seen_ann", []))
    for it in items:
        title = it.get("title") or ""
        key = f"{it.get('dateTimestamp')}|{title}"
        if key in seen:
            continue
        seen.add(key)
        age_h = (now_s() * 1000 - float(it.get("dateTimestamp") or 0)) / 3.6e6
        if age_h > 24 or not RISK_WORDS.search(title):
            continue
        for coin, sym in coins.items():
            if re.search(rf"(?<![A-Z0-9]){re.escape(coin)}(?![A-Z0-9])", title.upper()):
                add_pause(st, sym, f"announcement: {title[:90]}", 6 * 3600)
    st["seen_ann"] = sorted(seen)[-400:]


def manual_triggers(st: dict) -> None:
    """data/mm/control/manual.json {"pause": ["UAIUSDT", ...]}: symbols the user / desk paused by hand (renewed each pass)."""
    try:
        m = json.loads((CTL / "manual.json").read_text(encoding="utf-8"))
    except Exception:
        return
    for s in m.get("pause", []):
        add_pause(st, str(s).upper(), "manual pause", 120)


def trend_triggers(st: dict, symbols: list[str], z_max: float) -> None:
    """Trend gate (user 2026-12-05: UAI +10% in minutes): |5 or 15 min log return| > z_max x the GARCH 1m sigma x sqrt(n)
    from data/mm/vol.json -> PAUSE_<SYMBOL> 30 min (no new inventory; reducing quotes keep working)."""
    try:
        v = json.loads((ROOT / "data" / "mm" / "vol.json").read_text(encoding="utf-8"))
    except Exception:
        return
    for s in symbols:
        x = v.get(s) or {}
        sig = float(x.get("sigma_1m") or 0)
        if sig <= 0 or now_s() * 1000 - float(x.get("ts_ms") or 0) > 300_000:
            continue
        for n, cap in ((5, 0.03), (15, 0.05)):
            r = x.get(f"ret{n}")
            # sd test on the GARCH sigma, or an absolute cap (3 % / 5 min, 5 % / 15 min): in a trend the GARCH sigma itself
            # inflates and hides the move (CKB +14.5 % in 15 min read 2.6 sd, 2026-12-05)
            if r is not None and (abs(float(r)) > z_max * sig * (n ** 0.5) or abs(float(r)) > cap):
                if s not in st["pauses"] or "trend gate" not in st["pauses"].get(s, {}):
                    log(f"trend gate {s}: {float(r) * 100:+.2f}% over {n} min = {abs(float(r)) / (sig * n ** 0.5):.1f} sd")
                add_pause(st, s, "trend gate", 30 * 60)
                break


def apply(st: dict) -> None:
    now = now_s()
    want = set()
    for key, reasons in list(st["pauses"].items()):
        live = {w: u for w, u in reasons.items() if u > now}
        for w in set(reasons) - set(live):
            log(f"resume {key}: {w} expired")
        if live:
            st["pauses"][key] = live
            want.add("PAUSE" if key == "ALL" else f"PAUSE_{key}")
        else:
            del st["pauses"][key]
    have = {p.name for p in CTL.glob("PAUSE*")}
    for name in want - have:
        (CTL / name).write_text(datetime.now(UTC).isoformat(), encoding="utf-8")
    for name in have - want:
        (CTL / name).unlink(missing_ok=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="News / risk guard for atx mm (control files)")
    ap.add_argument("--config", default="config/mm_mix20.yaml")
    ap.add_argument("--until", default=None, help="UTC end, e.g. 2026-11-29T22:30:00Z")
    ap.add_argument("--every", type=float, default=20.0)
    ap.add_argument("--ann-every", type=float, default=300.0)
    ap.add_argument("--no-jump-gates", action="store_true",
                    help="ignore the BTC jump-intensity and per-symbol jump-gate pauses (user 2026-12-05); release windows, "
                         "stale gates, battery, liquidation cascades and announcements still pause")
    ap.add_argument("--trend-z", type=float, default=4.0, help="trend gate: |5/15-min return| beyond this many sd pauses adds (0 = off)")
    a = ap.parse_args()
    symbols = [s.upper() for s in yaml.safe_load((ROOT / a.config).read_text(encoding="utf-8"))["symbols"]]
    end = datetime.fromisoformat(a.until.replace("Z", "+00:00")).timestamp() if a.until else None
    CTL.mkdir(parents=True, exist_ok=True)
    st = load_state()
    if a.no_jump_gates:
        for key in list(st["pauses"]):
            st["pauses"][key] = {w: u for w, u in st["pauses"][key].items() if "jump" not in w}
    log(f"start: {len(symbols)} symbols from {a.config}; every {a.every:.0f}s, announcements every {a.ann_every:.0f}s"
        + ("; jump gates OFF" if a.no_jump_gates else ""))
    last_ann = 0.0
    while end is None or now_s() < end:
        try:
            power_triggers(st)
            gates_triggers(st, symbols, jump_gates=not a.no_jump_gates)
            tape_triggers(st, symbols)
            manual_triggers(st)
            if a.trend_z > 0:
                trend_triggers(st, symbols, a.trend_z)
            if now_s() - last_ann >= a.ann_every:
                announcement_triggers(st, symbols)
                last_ann = now_s()
            apply(st)
            save_state(st)
        except Exception as e:  # never die silently: log and keep guarding
            log(f"error {type(e).__name__}: {e}")
        time.sleep(a.every)
    log("end")


if __name__ == "__main__":
    main()
