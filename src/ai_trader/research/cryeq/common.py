"""CRYEQ shared pieces (IDEATION-17 2026-12-30f programme 3, charter v4): constants, guarded writes, the RB-1 gate and the
captured appends to the shared files.

Ids: D-CRYEQ-P (premise), MEC-CRYEQ-STRESS (primary), MEC-TFPERP-WKBTC, D-CRYEQ-CAP (exact check), and the IP-1 later reads
MEC-CRYEQ-STRESS-L / MEC-TFPERP-WKBTC-L when the premise's holdout power is below 0.5.

Measurement only. Inputs are read-only:
  * data/research/cotx/raw/{BTC-USD,QQQ,IVV,IWM}.parquet (yfinance daily; ETFs dividend-adjusted, read through tflong.data);
  * data/research/bookxr/eth_spot_daily.parquet (BOOKXR's ETH spot UTC-day log returns; arm);
  * the lake (Lake.read_asof, as of AS_OF): Bybit LAST 1h bars of BTCUSDT and the stock / ETF perps (and, for the RB-1
    reproduction of STRESSCORR's stress-hour counts, gateaud.corr's reader at STRESSCORR's own as-of);
  * data/research/eq/klines/1h/<perp>.parquet (Bybit 1h klines of the TradFi perps to 2026-12-01; D-CRYEQ-CAP's walk);
  * data/research/v1ccost/er_fund.parquet (the WS16 sleeves' entries; COSTOPX's D-COSTOP-CAP input) and data/sessions/*
    (the desk's 2026 candidates) for D-CRYEQ-CAP.
Derived data go to data/research/cryeq/ (guarded, < 20 MB). Nothing is downloaded or deleted. config/, crates/, the lake,
desk loops, the engine and pinned / frozen functions (stresscorr, gateaud, costopx, tflong, agent.trend_sleeves) are imported
at most, never edited. SPY / SPYUSDT is excluded everywhere; gold and pegged tokens (PAXG, XAUT, XAU, GDX, USDC, USDE,
FDUSD) and the bitcoin ETF perp IBITUSDT are not stock perps here. Principle 1: no LLM decision is evaluated (D-CRYEQ-CAP
counts the desk's candidates by asset class; no decision is scored).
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
OUT = ROOT / "data" / "research" / "cryeq"
CAP = OUT / "append"
COTX = ROOT / "data" / "research" / "cotx" / "raw"
ETH_DAILY = ROOT / "data" / "research" / "bookxr" / "eth_spot_daily.parquet"
EQK = ROOT / "data" / "research" / "eq" / "klines" / "1h"
SESSIONS = ROOT / "data" / "sessions"
VERSION = "cryeq.v1"
PROGRAMME = "CRYEQ"
SEED = 20261830
NY = ZoneInfo("America/New_York")
H1 = 3_600_000
DAY = 86_400_000
AS_OF = datetime(2026, 12, 30, 0, 0, tzinfo=UTC)          # every lake read of this programme (bars known by then)
EXCLUDED = frozenset({"SPY", "SPYUSDT"})
NOT_STOCK = frozenset({"PAXGUSDT", "XAUTUSDT", "XAUUSDT", "GDXUSDT", "USDCUSDT", "USDEUSDT", "FDUSDUSDT", "IBITUSDT"})
FORBIDDEN = ("data/research/options", "data/research/deribit_ticks", "data/lake/")   # never written; options never opened

CUT = "2026-07-01"                                          # research.knowledge_cutoff

# ---------------------------------------------------------------------------------------------- MEC-CRYEQ-STRESS
K_STRESS = 1.5                                  # BTC stress day: r_B(d) < -1.5 x trailing sd (arm -2.0)
K_ARM = 2.0
W_BTC = 60                                      # trailing calendar days of BTC UTC-day returns (d-60 .. d-1), >= 50 finite
W_BTC_MIN = 50
W_Q = 60                                        # trailing used rows of the ETF (the 60 rows before d), all 60 required
ETF_PRIMARY = "QQQ"
ETF_ARMS = ("IVV", "IWM")
ERAS = {"E1": ("2018-01-01", "2021-01-01"), "E2": ("2021-01-01", "2023-01-01"), "E3": ("2023-01-01", "2025-07-01")}
GAP = ("2025-07-01", CUT)                       # reported, no verdict weight
HO = (CUT, "2026-12-22")                        # cotx/raw QQQ ends 2026-12-21, BTC-USD 2026-12-22
EPISODE_GAP = 3                                 # stress days within 3 calendar days of each other form one episode (bootstrap cluster)
D_EFFECT = 0.20                                 # pre-stated
N_BOOT = 10_000
N_NULL = 20_000
SHIFT_MIN = 30                                  # circular-shift null: offsets in [30, n - 30] days
LATER_STRESS = ("2027-01-01", "2028-01-01")     # MEC-CRYEQ-STRESS-L (if registered)
LATER_STRESS_READ = "2028-01-10"

# ---------------------------------------------------------------------------------------------- MEC-TFPERP-WKBTC
BTC = "BTCUSDT"
PERP_PRIMARY = "QQQUSDT"
PERP_ARMS = ("NVDAUSDT", "AAPLUSDT", "TSLAUSDT", "MSTRUSDT", "IWMUSDT")
WK_SEG = {"IS": ("2026-05-07", CUT), "HO": (CUT, "2026-12-28")}           # by ET date of the bar open; split at the cutoff
WK_PARTS = {"A": ("2026-05-07", "2026-09-01"), "B": ("2026-09-01", "2026-12-28")}   # the ideation's parts (arm)
WK_DELTA = 0.10                                 # H1: difference > 0.10 with week-cluster lb90 > 0
WK_NBOOT = 2000
LATER_WK = ("2027-01-04", "2027-07-05")
LATER_WK_READ = "2027-07-12"

# ---------------------------------------------------------------------------------------------- D-CRYEQ-CAP
CAP_MAX = 3                                     # config/risk.yaml max_positions_per_cluster (read, not changed)
CAP_TF_WEIGHTS = (0.0, 0.3, 0.9, 1.0)           # TradFi weight in the stress cluster load (0 = outside, today's scope)

FAMILY = {"D-CRYEQ-P": "DESKAUD", "MEC-CRYEQ-STRESS": "DESKAUD", "MEC-TFPERP-WKBTC": "DESKAUD", "D-CRYEQ-CAP": "DESKAUD",
          "MEC-CRYEQ-STRESS-L": "DESKAUD", "MEC-TFPERP-WKBTC-L": "DESKAUD"}
LEDGER = {"DESKAUD": "FORECAST"}
PRIOR = {"MEC-CRYEQ-STRESS": 0.260, "MEC-TFPERP-WKBTC": 0.260, "MEC-CRYEQ-STRESS-L": 0.260, "MEC-TFPERP-WKBTC-L": 0.260}
SEG_NAME = {"IS": "llm_in_sample", "HO": "clean_holdout"}


# ============================================================================ calendar helpers (unit-tested)
def et_parts(t_ms: int) -> tuple[str, int, int]:
    """(ET date ISO, ET hour, ISO weekday 1..7) of a UTC epoch-ms bar open."""
    d = datetime.fromtimestamp(int(t_ms) / 1000, UTC).astimezone(NY)
    return d.date().isoformat(), d.hour, d.isoweekday()


def window_of(t_ms: int) -> str:
    """'weekend' for bars opening in [Fri 20:00 ET, Sun 18:00 ET); 'off' for bars opening in [20:00, 04:00 ET) of a night that
    starts Sunday .. Thursday (the weekday overnight session); else 'other'."""
    _, h, wd = et_parts(t_ms)
    if (wd == 5 and h >= 20) or wd == 6 or (wd == 7 and h < 18):
        return "weekend"
    if (h >= 20 and wd in (7, 1, 2, 3, 4)) or (h < 4 and wd in (1, 2, 3, 4, 5)):
        return "off"
    return "other"


def week_key(t_ms: int) -> int:
    """Cluster key: the ISO (year * 100 + week) of the ET date 6 hours after the bar open shifted back to the night's / weekend's
    Friday-to-Thursday block: a bar belongs to the week of the Friday that opens its weekend (Fri 20:00 ET .. next Fri 20:00 ET)."""
    d = datetime.fromtimestamp(int(t_ms) / 1000, UTC).astimezone(NY)
    from datetime import timedelta

    # shift so that Fri 20:00 ET becomes the start of a block: move back by (weekday distance to the last Friday 20:00)
    x = d - timedelta(hours=20)
    back = (x.isoweekday() - 5) % 7
    fri = (x - timedelta(days=back)).date()
    y, w, _ = fri.isocalendar()
    return y * 100 + w


def era_of(ds: str) -> str | None:
    for e, (a, b) in ERAS.items():
        if a <= ds < b:
            return e
    if GAP[0] <= ds < GAP[1]:
        return "GAP"
    if HO[0] <= ds < HO[1]:
        return "HO"
    return None


def wk_seg(ds: str, segs=None) -> str | None:
    for s, (a, b) in (segs or WK_SEG).items():
        if a <= ds < b:
            return s
    return None


def episodes(days: list[str], gap: int = EPISODE_GAP) -> np.ndarray:
    """Episode id per (sorted) stress day: a new episode starts when the gap to the previous stress day exceeds `gap` days."""
    out = np.zeros(len(days), np.int64)
    k = 0
    for i in range(1, len(days)):
        if (date.fromisoformat(days[i]) - date.fromisoformat(days[i - 1])).days > gap:
            k += 1
        out[i] = k
    return out


# ============================================================================ IO, hashes, gate
def guard(p: Path) -> Path:
    s = str(Path(p).resolve()).replace("\\", "/")
    if "/data/research/cryeq" not in s:
        raise PermissionError(f"refusing to write {p} (outputs go to data/research/cryeq/)")
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    return Path(p)


def check_read(p: Path) -> Path:
    s = str(Path(p).resolve()).replace("\\", "/")
    if "data/research/options" in s or "deribit_ticks" in s:
        raise PermissionError(f"CRYEQ never opens the option history ({p})")
    if Path(p).stem.upper() in EXCLUDED:
        raise PermissionError(f"{p} is excluded (SPY)")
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
        raise SystemExit("CRYEQ: premise.json missing (run the premise step D-CRYEQ-P first; RB-1)")
    pr = json.loads(p.read_text(encoding="utf-8"))
    if not pr.get("all_pass"):
        bad = [k for k, v in pr.get("checks", {}).items() if not v]
        raise SystemExit(f"CRYEQ: premise checks did not pass (RB-1): {bad}")
    for rel, h in (pr.get("sha256") or {}).items():
        if sha_file(ROOT / rel) != h:
            raise SystemExit(f"CRYEQ: input {rel} changed since the premise (RB-1)")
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


def norm_sf(z: float) -> float:
    return 0.5 * math.erfc(z / math.sqrt(2.0))


# ============================================================================ origin's registry and captured appends
def origin_text(rel: str, rev: str = "origin/main") -> str:
    return subprocess.run(["git", "show", f"{rev}:{rel}"], cwd=ROOT, capture_output=True, check=True).stdout.decode("utf-8")


def origin_registry(rev: str = "origin/main") -> dict:
    import yaml

    return yaml.safe_load(origin_text("research/hypotheses.yaml", rev)).get("hypotheses", {})


def _append(name: str, b: bytes) -> None:
    with guard(CAP / name).open("ab") as g:
        g.write(b.replace(b"\r\n", b"\n"))


def diary(kind: str, title: str, body: str, hyps=(), tags=("CRYEQ",)) -> dict:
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


def ledger_root() -> Path:
    root = OUT / "ledger_root"
    for rel in ("research/hypotheses.yaml", "research/hypotheses_results.jsonl", "research/ledger/trials.yaml"):
        p = guard(root / rel)
        p.write_text(origin_text(rel), encoding="utf-8", newline="\n")
    return root


def n_trials(family: str, as_of: str = "2026-12-30") -> int:
    from ai_trader.research import ledger as L

    return L.n_trials(family, as_of=as_of, root=ledger_root())


def ledger_family(label: str) -> str:
    from ai_trader.research import ledger as L

    return L.family_of(label, root=ledger_root())
