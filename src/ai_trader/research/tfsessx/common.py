"""TFSESSX shared pieces (IDEATION-15 2026-12-30d programme 1, charter v4): constants, the NYSE 2024-2026 calendar and the
session function, guarded writes, the RB-1 gate and the captured appends to the shared files.

Ids: D-TFSESSX-0 (premise outputs, incl. D-EXT1H-QA), REP-TFSESS-ES (primary), REP-TFOPEN-ETF, REP-TF4H-ES, OSA-TFSESS-XFER,
MEC-TFOPEN-SPAN (post hoc re-test).

Measurement only. Inputs are read-only: data/raw/ext/{ES_F,NQ_F,IVV,QQQ,NVDA,TQQQ}_1h.parquet (yfinance, fetched
2026-12-22 18:32 UTC; manifest.json), TFTRAIT's screened panel data/research/tftrait/bars_screen.parquet (OSA-TFSESS-XFER's
perp side; sha256-pinned in TFTRAIT's premise.json), and, for the RB-1 reproductions only, the lake (Lake.read_asof through
tfrisk / sessig code) and the parents' published res_*.json. Derived data go to data/research/tfsessx/ (guarded). Nothing is
downloaded or deleted. config/, crates/, the lake, desk loops, the engine and pinned / frozen functions (tfrisk, sessig,
tftrait, tflate, janrep) are imported at most, never edited. SPYUSDT / SPY is excluded everywhere (no file of it is read).

Principle 1: no LLM decision is evaluated.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import math
import subprocess
from datetime import UTC, date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "data" / "research" / "tfsessx"
CAP = OUT / "append"
EXT = ROOT / "data" / "raw" / "ext"
TFT_OUT = ROOT / "data" / "research" / "tftrait"
VERSION = "tfsessx.v1"
PROGRAMME = "TFSESSX"
SEED = 20261415
N_BOOT = 2000
BLOCK = 5.0                                 # stationary day bootstrap: mean block length in trading days (one week)
NW_LAG = 5                                  # Newey-West lag (days) of the analytic companions
H1 = 3_600_000
MIN = 60_000
DAY = 86_400_000
NY = ZoneInfo("America/New_York")
EXCLUDED = frozenset({"SPY", "SPYUSDT", "PAXGUSDT", "XAUTUSDT", "CORZUSDT", "MARAUSDT", "BTCUSDT"})

FUTURES = ("ES_F", "NQ_F")
ETFS = ("IVV", "QQQ", "NVDA", "TQQQ")
SPAN_ETFS = ("IVV", "QQQ")                 # MEC-TFOPEN-SPAN's registered cash-placement arm (NVDA / TQQQ reported)
FETCHED = {"ES_F": "2026-12-22T18:32:42", "NQ_F": "2026-12-22T18:32:40", "IVV": "2026-12-22T18:32:43", "QQQ": "2026-12-22T18:32:39",
           "NVDA": "2026-12-22T18:32:47", "TQQQ": "2026-12-22T18:32:45"}   # manifest.json 'fetched' (UTC); later bars are partial


def ms(y: int, m: int, d: int, h: int = 0, mi: int = 0) -> int:
    return int(datetime(y, m, d, h, mi, tzinfo=UTC).timestamp() * 1000)


def fetched_ms(name: str) -> int:
    return int(datetime.fromisoformat(FETCHED[name]).replace(tzinfo=UTC).timestamp() * 1000)


CUT = ms(2026, 7, 1)                       # research.knowledge_cutoff: llm_in_sample < CUT <= clean_holdout
SEGMENTS = ("IS", "HO")
SEG_NAME = {"IS": "llm_in_sample", "HO": "clean_holdout"}

# ---- NYSE calendar 2024-2026. Full closures = ai_trader.features.seasonality.NYSE_HOLIDAYS restricted to 2024-2026 (premise
# check: equal to it, and equal to tfrisk.common.HOLIDAYS on 2026). Early (13:00 ET) closes from the NYSE schedules: 2024-07-03,
# 2024-11-29, 2024-12-24, 2025-07-03, 2025-11-28, 2025-12-24, 2026-11-27, 2026-12-24 (2026 = tfrisk.common.EARLY). Premise check
# D-EXT1H-QA: the ETF bars end at the 12:30 ET bar on exactly these days and are absent on exactly the closures.
HOLIDAYS = frozenset({"2024-01-01", "2024-01-15", "2024-02-19", "2024-03-29", "2024-05-27", "2024-06-19", "2024-07-04", "2024-09-02",
                      "2024-11-28", "2024-12-25", "2025-01-01", "2025-01-09", "2025-01-20", "2025-02-17", "2025-04-18", "2025-05-26",
                      "2025-06-19", "2025-07-04", "2025-09-01", "2025-11-27", "2025-12-25", "2026-01-01", "2026-01-19", "2026-02-16",
                      "2026-04-03", "2026-05-25", "2026-06-19", "2026-07-03", "2026-09-07", "2026-11-26", "2026-12-25"})
EARLY = frozenset({"2024-07-03", "2024-11-29", "2024-12-24", "2025-07-03", "2025-11-28", "2025-12-24", "2026-11-27", "2026-12-24"})
SESS = ("us_cash", "extended", "closed_weekday", "weekend")
WEEKDAY_BUCKETS = ("us_cash", "extended", "closed_weekday")

# ---- registered constants (ideation section 6; fixed at the premise, before any statistic on a target)
H0_R = math.log(1.25)                       # REP-TFSESS-ES / REP-TF4H-ES: H0 R <= 1.25
EFFECT_R, EFFECT_R4 = 1.7, 1.6              # pre-stated smaller effects (power)
H0_G = math.log(2.0)                        # REP-TFOPEN-ETF: pooled G <= 2.0
G_SYMBOL_MIN = 1.5                          # each symbol's point G > 1.5
EFFECT_G = 3.0
CASH4H_MIN = 120                            # 4h bars with >= 2 h of NYSE cash
BAND = (math.log(0.8), math.log(1.25))      # OSA-TFSESS-XFER calibration band
SPAN_K, SPAN_H = 3, 4                       # MEC-TFOPEN-SPAN: k = 3 house-sigma stop, hit within 4 bars
SPAN_RATIO, SPAN_LB = 3.0, 1.5
G_HOURS = (10, 11, 12, 13, 14)              # ETF full intraday hours (bars opening 10:30 .. 14:30 ET) for the median cash hour
FUT_CASH_HOURS = (10, 11, 12, 13, 14, 15)   # ES / NQ bars opening 10:00 .. 15:00 ET (arm: 09:00 ET bar vs the median of these)

FAMILY = {"D-TFSESSX-0": "data_quality", "REP-TFSESS-ES": "DESKAUD", "REP-TFOPEN-ETF": "DESKAUD", "REP-TF4H-ES": "DESKAUD",
          "OSA-TFSESS-XFER": "DESKAUD", "MEC-TFOPEN-SPAN": "DESKAUD"}
PRIOR = {"REP-TFSESS-ES": 0.500, "REP-TFOPEN-ETF": 0.500, "REP-TF4H-ES": 0.467, "OSA-TFSESS-XFER": 0.200, "MEC-TFOPEN-SPAN": 0.030}
PRIMARY = "REP-TFSESS-ES"
SECONDARIES = ("REP-TFOPEN-ETF", "REP-TF4H-ES", "OSA-TFSESS-XFER")
POSTHOC = ("MEC-TFOPEN-SPAN",)


# ============================================================================ calendar (unit-tested)
def ny_parts(ev) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Per timestamp (ms UTC): ET hour, ET minute, ISO weekday and ET date string."""
    ev = np.asarray(ev, np.int64).ravel()
    hr = np.empty(len(ev), np.int16)
    mi = np.empty(len(ev), np.int16)
    wd = np.empty(len(ev), np.int8)
    ds = np.empty(len(ev), dtype=object)
    cache: dict[int, tuple] = {}
    for i, t in enumerate(ev):
        k = int(t) // (15 * MIN)
        if k not in cache:
            d = datetime.fromtimestamp(k * 900, UTC).astimezone(NY)
            cache[k] = (d.hour, d.minute, d.isoweekday(), d.date().isoformat())
        h, m, w, s = cache[k]
        hr[i], wd[i], ds[i] = h, w, s
        mi[i] = m + ((int(t) % (15 * MIN)) // MIN)
    return hr, mi, wd, ds


def session_of(ev) -> np.ndarray:
    """tfrisk.common.session_of with the NYSE 2024-2026 calendar (identical on 2026 timestamps; premise check): weekend
    (Fri 17:00 ET -> Sun 18:00 ET) first; on NYSE trading days us_cash 09:30-16:00 ET (13:00 on early closes), extended
    04:00-09:30 and close-20:00 ET; everything else (incl. holidays) closed_weekday."""
    hr, mi, wd, ds = ny_parts(ev)
    out = np.empty(len(hr), dtype=object)
    for i in range(len(hr)):
        w, mins, day = int(wd[i]), int(hr[i]) * 60 + int(mi[i]), ds[i]
        if (w == 5 and mins >= 17 * 60) or w == 6 or (w == 7 and mins < 18 * 60):
            out[i] = "weekend"
            continue
        if w >= 6 or day in HOLIDAYS:
            out[i] = "closed_weekday"
            continue
        close = 13 * 60 if day in EARLY else 16 * 60
        if 9 * 60 + 30 <= mins < close:
            out[i] = "us_cash"
        elif 4 * 60 <= mins < 9 * 60 + 30 or close <= mins < 20 * 60:
            out[i] = "extended"
        else:
            out[i] = "closed_weekday"
    return out


def bar_session(open_ms, bar_ms: int = H1) -> np.ndarray:
    """Session of a bar = session_of(bar midpoint) (TFRISK's bar class)."""
    return session_of(np.asarray(open_ms, np.int64) + bar_ms // 2)


def nyse_day(ds: str) -> bool:
    d = date.fromisoformat(ds)
    return d.isoweekday() <= 5 and ds not in HOLIDAYS


def trade_date(ev) -> np.ndarray:
    """Globex trade date of a futures bar (ET date of bar open + 6 h: 18:00 ET onwards belongs to the next day); for cash
    bars this is the calendar ET date. Returned as ISO strings."""
    _, _, _, ds = ny_parts(np.asarray(ev, np.int64) + 6 * H1)
    return ds


def expiry_weeks(years=(2024, 2025, 2026)) -> frozenset:
    """ET dates Monday .. Friday of each quarterly (Mar / Jun / Sep / Dec) expiry week, the week of the third Friday."""
    from datetime import timedelta

    out = set()
    for y in years:
        for m in (3, 6, 9, 12):
            d = date(y, m, 1)
            fr = [d + timedelta(days=i) for i in range(31) if (d + timedelta(days=i)).month == m and (d + timedelta(days=i)).isoweekday() == 5]
            third = fr[2]
            for k in range(5):
                out.add((third - timedelta(days=4 - k)).isoformat())
    return frozenset(out)


def seg_of(ts) -> np.ndarray:
    ts = np.asarray(ts, np.int64)
    return np.where(ts < CUT, "IS", "HO").astype(object)


# ============================================================================ IO, hashes, gate
def iso(t_ms) -> str | None:
    return None if t_ms is None else datetime.fromtimestamp(int(t_ms) / 1000, UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def guard(p: Path) -> Path:
    s = str(Path(p).resolve()).replace("\\", "/")
    if "/data/research/tfsessx" not in s:
        raise PermissionError(f"refusing to write {p} (outputs go to data/research/tfsessx/)")
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    return Path(p)


def jsonable(x):
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, set, frozenset)):
        return [jsonable(v) for v in x]
    if isinstance(x, (np.floating, float)):
        return float(x) if np.isfinite(x) else None
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    if isinstance(x, np.ndarray):
        return jsonable(x.tolist())
    if isinstance(x, (datetime, date)):
        return x.isoformat()
    return x


def save(name: str, obj) -> Path:
    p = guard(OUT / name)
    p.write_text(json.dumps(jsonable(obj), indent=1, default=str), encoding="utf-8", newline="\n")
    return p


def load(name: str):
    return json.loads((OUT / name).read_text(encoding="utf-8"))


def exists(name: str) -> bool:
    return (OUT / name).exists()


def log(*a) -> None:
    print(datetime.now(UTC).strftime("%H:%M:%S"), *a, flush=True)


def sha_file(p: Path) -> str:
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def src_sha(fn) -> str:
    return hashlib.sha256(inspect.getsource(fn).encode()).hexdigest()


def gate() -> dict:
    """RB-1: refuse to run a test before premise.json exists with every check passed and the input files unchanged."""
    p = OUT / "premise.json"
    if not p.is_file():
        raise SystemExit("TFSESSX: premise.json missing (run the premise step D-TFSESSX-P first; RB-1)")
    pr = json.loads(p.read_text(encoding="utf-8"))
    if not pr.get("all_pass"):
        bad = [k for k, v in pr.get("checks", {}).items() if not v]
        raise SystemExit(f"TFSESSX: premise checks did not pass (RB-1): {bad}")
    for rel, h in (pr.get("sha256") or {}).items():
        if sha_file(ROOT / rel) != h:
            raise SystemExit(f"TFSESSX: input {rel} changed since the premise (RB-1)")
    return pr


def holm(p: dict) -> dict:
    items = sorted((v, k) for k, v in p.items() if v is not None and np.isfinite(v))
    out, run = {}, 0.0
    for i, (v, k) in enumerate(items):
        run = max(run, min(1.0, (len(items) - i) * v))
        out[k] = run
    return {k: out.get(k) for k in p}


def sidak(p, n: int):
    if p is None or not np.isfinite(p):
        return None
    return float(1 - (1 - min(max(p, 0.0), 1.0)) ** max(int(n), 1))


# ============================================================================ origin's registry and captured appends
def origin_registry(rev: str = "origin/main") -> dict:
    import yaml

    txt = subprocess.run(["git", "show", f"{rev}:research/hypotheses.yaml"], cwd=ROOT, capture_output=True, check=True).stdout
    return yaml.safe_load(txt.decode("utf-8")).get("hypotheses", {})


def _append(name: str, b: bytes) -> None:
    with guard(CAP / name).open("ab") as g:
        g.write(b.replace(b"\r\n", b"\n"))


def diary(kind: str, title: str, body: str, hyps=(), tags=("TFSESSX",)) -> dict:
    """ai_trader.research.diary.entry, then the bytes it appended are captured (LF) for the commit on origin's blob."""
    from ai_trader.core.time import now
    from ai_trader.research import diary as D

    d = ROOT / "research" / "diary"
    md = d / f"{now():%Y-%m-%d}.md"
    ix = d / "index.jsonl"
    s_md = md.stat().st_size if md.exists() else 0
    s_ix = ix.stat().st_size if ix.exists() else 0
    row = D.entry(kind, title, body, tags=list(tags), hypotheses=list(hyps))
    with md.open("rb") as f:
        f.seek(s_md)
        b_md = f.read()
    with ix.open("rb") as f:
        f.seek(s_ix)
        b_ix = f.read()
    if b_md.count(b"\n## ") + b_md.startswith(b"## ") != 1 or b_ix.count(b"\n") != 1 or b_md.startswith(b"# Diary"):
        raise RuntimeError("diary capture picked up another writer's bytes (or a new file header); stop and rebuild by hand")
    _append(f"{md.name}.append", b_md)
    _append("index.jsonl.append", b_ix)
    return row


def record(hid: str, segment: str, verdict: str, metrics: dict, note: str, data: str = "", registry: dict | None = None) -> dict:
    """hypotheses.record with the registry patched in memory to origin's; the exact line it wrote is captured."""
    from ai_trader.research import hypotheses as H

    m = jsonable(metrics)
    m.setdefault("tier3a", False)
    m.setdefault("tier3a_eligible", False)
    m.setdefault("programme", PROGRAMME)
    m.setdefault("version", VERSION)
    reg = registry if registry is not None else origin_registry()
    old = H.registry
    H.registry = lambda: reg
    try:
        row = H.record(hid, segment, verdict, m, note=note, data=data)
    finally:
        H.registry = old
    _append("results.append", (json.dumps(row, default=float) + "\n").encode("utf-8"))
    return row
