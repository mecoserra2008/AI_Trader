"""TFLATE shared pieces (IDEATION-14 2026-12-30c programme 1, charter v3): constants, the NYSE 2026-2027H1 calendar and ET
hour labels, guarded writes, the RB-1 gate and the captured appends to the shared files.

Ids: D-TFLATE-0 (premise outputs), TRT-TFPREMKT (primary), TRT-TFCLOSE, and the 2027 later reads REP-TFGAP-L, REP-VOV-TF-L,
TRT-TFCLOSE-L (IP-1) and MEC-TFPREOPEN-L (post hoc re-test of SESSIG's pre-open stop finding).

Measurement only. Inputs are read-only: TFTRAIT's premise tables data/research/tftrait/{bars_screen,days_screen,
daily_screen}.parquet and premise.json (sha256-pinned), TFTRAIT's res_gap.json / res_vov.json (RB-1), SESSIG's cached panel
data/research/sessig/panel_1h.parquet and posthoc_hit_by_hour.json (RB-1), data/research/eq/instruments_info.csv and
eq/klines/1h (D-TF-LAKE30), and the lake (Lake.read_asof, bybit LAST 1h; the premise and the later reads). Derived data go
to data/research/tflate/ (guarded). Nothing is downloaded or deleted. config/, crates/, the lake, desk loops, the engine and
pinned / frozen functions (tftrait, sessig, tfrisk, janrep) are imported at most, never edited. SPYUSDT is excluded
everywhere, and so are the gold tokens PAXGUSDT / XAUTUSDT (crypto tokens; none is a TradFi perp in the klines or the lake).

Principle 1: no LLM decision is evaluated.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

from ai_trader.research.tftrait import common as TC

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "data" / "research" / "tflate"
CAP = OUT / "append"
VERSION = "tflate.v1"
PROGRAMME = "TFLATE"
SEED = 20261306
N_BOOT = 2000
N_PERM = 10_000
H1 = 3_600_000
DAY = 86_400_000
NY = ZoneInfo("America/New_York")

TFT_OUT = ROOT / "data" / "research" / "tftrait"
SESSIG_OUT = ROOT / "data" / "research" / "sessig"
EXCLUDED = frozenset({"SPYUSDT", "BTCUSDT", "PAXGUSDT", "XAUTUSDT"})
TYPES = ("stock", "ETF")


def ms(y: int, m: int, d: int, h: int = 0) -> int:
    return int(datetime(y, m, d, h, tzinfo=UTC).timestamp() * 1000)


CUT = ms(2026, 7, 1)                       # research.knowledge_cutoff

# ---- NYSE calendar. 2026: tfrisk / janrep (NYSE press release). 2027 January-June (NYSE published schedule): New Year's
# Day Fri 01-01, Martin Luther King Jr. Day Mon 01-18, Washington's Birthday Mon 02-15, Good Friday 03-26 (Easter 2027-03-28),
# Memorial Day Mon 05-31, Juneteenth observed Fri 06-18 (06-19 is a Saturday). No early close falls in 2027-01 .. 06.
HOLIDAYS = frozenset({"2026-01-01", "2026-01-19", "2026-02-16", "2026-04-03", "2026-05-25", "2026-06-19", "2026-07-03",
                      "2026-09-07", "2026-11-26", "2026-12-25",
                      "2027-01-01", "2027-01-18", "2027-02-15", "2027-03-26", "2027-05-31", "2027-06-18"})
EARLY = frozenset({"2026-11-27", "2026-12-24"})
SESS = ("us_cash", "extended", "closed_weekday", "weekend")          # = tftrait.data.SESS (codes 0..3)

# ---- run-now traits (TFTRAIT's halves; tftrait premise vov_gap_split_ms = 2026-10-16)
HO_LO, HO_HI = CUT, ms(2026, 12, 1)
PRE_HOURS = (6, 7, 8)                      # bars opening 06:00, 07:00, 08:00 ET: the 06:00-09:00 ET pre-market
OPEN_HOUR, CLOSE_HOUR, POST_HOUR = 9, 15, 16
CASH_HOURS = (10, 11, 12, 13, 14, 15)      # 1h bars opening inside 09:30-16:00 ET (full days)
MIN_PRE = 30                               # valid pre-market bars per half (about 10 NYSE days)
MIN_CLOSE = 15                             # valid close bars per half (full NYSE days)
MIN_POST = 15
MIN_OPENS = 15                             # = tftrait MIN_OPENS (the open-bar control g)
MIN_CASH = 30                              # = tftrait MIN_CASH_BARS
TARGET, LB_BAR, CONTRA_BAR = 0.3, 0.1, 0.1
LEVEL = {"TRT-TFPREMKT": 0.10, "TRT-TFCLOSE": 0.10}
PREMKT_BREAKEVEN = 1.5                     # ideation: an allowance matters if the top quintile's pre-open |z| exceeds 1.5
CLOSE_BREAKEVEN = 0.5                      # sigma above the symbol's own ex-close cash-hour |z| proxy

# ---- 2027 later reads (lake 30 TradFi perps; a klines refresh would be a new id)
LATER_UNIVERSE = ("AAPLUSDT", "AMDSTOCKUSDT", "AVGOUSDT", "COINUSDT", "CORZUSDT", "CRCLUSDT", "CRWVUSDT", "GDXUSDT", "GOOGLUSDT",
                  "HOODUSDT", "IBITUSDT", "INTCUSDT", "IRENUSDT", "IWMUSDT", "MARAUSDT", "METAUSDT", "MSFTUSDT", "MSTRUSDT", "MUUSDT",
                  "NVDAUSDT", "ORCLUSDT", "QQQUSDT", "SMHUSDT", "SOXLUSDT", "SPCXUSDT", "TLTUSDT", "TSLAUSDT", "TSMUSDT", "UVXYUSDT",
                  "XLEUSDT")                # = tftrait premise.json later_universe (the lake's stock / ETF perps at 1h)
W1 = (ms(2026, 7, 1), ms(2026, 12, 1))     # predictor window (2026 H2 as stored): TFTRAIT's pinned klines tables, bar opens [lo, hi)
W2 = (ms(2027, 1, 4), ms(2027, 6, 26))     # target window 2027-01-04 .. 06-25, bar opens [lo, hi)
LATER_READ = ms(2027, 7, 6)                # reads refuse before 2027-07-06 00:00 UTC
LATER_AS_OF = ms(2027, 7, 6, 1)            # Lake.read_asof time; bars with event_ts + 1 h <= LATER_READ
LATEST_LAST_BAR = ms(2027, 6, 25)          # data-failed (run false) if no universe symbol has a bar at or after this
MIN_UNITS_L = 15                           # fewer eligible symbols -> inconclusive (run true)
MIN_ORIGINS_L = 30                         # REP-VOV-TF-L full daily origins per window
PREOPEN_HOURS, MID_HOURS = (6, 7, 8, 9), (10, 11, 12, 13, 14)    # bar opens in [06:00, 09:30) / [10:00, 15:00) ET
PREOPEN_K, PREOPEN_H = 3, 4                # SESSIG house stop: D = k sig sqrt(H), hit within H bars
PREOPEN_RATIO, PREOPEN_LB = 3.0, 1.5
MIN_PREOPEN_ORIGINS, MIN_PREOPEN_SYMBOLS = 1000, 15

FAMILY = {"D-TFLATE-0": "data_quality", "TRT-TFPREMKT": "TRAIT", "TRT-TFCLOSE": "TRAIT", "REP-TFGAP-L": "TRAIT", "REP-VOV-TF-L": "TRAIT",
          "TRT-TFCLOSE-L": "TRAIT", "MEC-TFPREOPEN-L": "DESKAUD"}
PRIOR = {"TRT-TFPREMKT": 0.150, "TRT-TFCLOSE": 0.133, "REP-TFGAP-L": 0.200, "REP-VOV-TF-L": 0.200, "TRT-TFCLOSE-L": 0.133, "MEC-TFPREOPEN-L": 0.030}
PRIMARY = "TRT-TFPREMKT"
SECONDARIES = ("TRT-TFCLOSE",)
LATER_IDS = ("REP-TFGAP-L", "REP-VOV-TF-L", "TRT-TFCLOSE-L", "MEC-TFPREOPEN-L")


# ============================================================================ calendar (unit-tested)
def ny_parts(ev) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Per bar-open timestamp (ms UTC): ET hour, ET minute, ISO weekday and ET date string."""
    ev = np.asarray(ev, np.int64).ravel()
    hr = np.empty(len(ev), np.int16)
    mi = np.empty(len(ev), np.int16)
    wd = np.empty(len(ev), np.int8)
    ds = np.empty(len(ev), dtype=object)
    cache: dict[int, tuple] = {}
    for i, t in enumerate(ev):
        k = int(t) // H1
        if k not in cache:
            d = datetime.fromtimestamp(k * 3600, UTC).astimezone(NY)
            cache[k] = (d.hour, d.isoweekday(), d.date().isoformat())
        h, w, s = cache[k]
        hr[i], wd[i], ds[i] = h, w, s
        mi[i] = (int(t) % H1) // 60_000
    return hr, mi, wd, ds


def nyse_day(wd: np.ndarray, ds: np.ndarray) -> np.ndarray:
    return (np.asarray(wd) <= 5) & ~np.isin(np.asarray(ds, dtype=object), list(HOLIDAYS))


def early_day(ds: np.ndarray) -> np.ndarray:
    return np.isin(np.asarray(ds, dtype=object), list(EARLY))


def session_of(ev) -> np.ndarray:
    """janrep.common.session_of with the full 2027-H1 NYSE calendar (identical on 2026 timestamps; premise check)."""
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


def session_codes(ev) -> np.ndarray:
    s = session_of(ev)
    return np.array([SESS.index(x) for x in s], np.int8) if len(s) else np.array([], np.int8)


def hour_labels(ev) -> dict[str, np.ndarray]:
    """et_hour, nyse (trading day), early (early-close day) and mon (Monday) per bar open."""
    hr, _mi, wd, ds = ny_parts(ev)
    return {"et_hour": hr.astype(np.int8), "nyse": nyse_day(wd, ds), "early": early_day(ds), "mon": np.asarray(wd) == 1}


# ============================================================================ IO, hashes, gate
def iso(t_ms) -> str | None:
    return None if t_ms is None else datetime.fromtimestamp(int(t_ms) / 1000, UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def guard(p: Path) -> Path:
    s = str(Path(p).resolve()).replace("\\", "/")
    if "/data/research/tflate" not in s:
        raise PermissionError(f"refusing to write {p} (outputs go to data/research/tflate/)")
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    return Path(p)


jsonable = TC.jsonable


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
    return TC.sha256_file(Path(p))


def src_sha(fn) -> str:
    return hashlib.sha256(inspect.getsource(fn).encode()).hexdigest()


def gate() -> dict:
    """RB-1: refuse to run a test before premise.json exists with every check passed."""
    p = OUT / "premise.json"
    if not p.is_file():
        raise SystemExit("TFLATE: premise.json missing (run the premise step D-TFLATE-P first; RB-1)")
    pr = json.loads(p.read_text(encoding="utf-8"))
    if not pr.get("all_pass"):
        bad = [k for k, v in pr.get("checks", {}).items() if not v]
        raise SystemExit(f"TFLATE: premise checks did not pass (RB-1): {bad}")
    return pr


def tftrait_inputs_ok() -> dict:
    """TFTRAIT's premise tables equal the sha256 its premise.json pinned (read-only inputs of the run-now traits)."""
    pr = json.loads((TFT_OUT / "premise.json").read_text(encoding="utf-8"))
    out = {}
    for name in ("bars_screen.parquet", "days_screen.parquet", "daily_screen.parquet"):
        out[name] = sha_file(TFT_OUT / name) == pr["sha256"][name]
    return out


# ============================================================================ statistics (thin wrappers over TFTRAIT's)
halves_trait = TC.halves_trait
spearman = TC.spearman
resid = TC.resid
fisher = TC.fisher
power_trait = TC.power_trait
holm = TC.holm
sidak = TC.sidak


def trait_rule(t: dict, level: float = 0.10) -> dict:
    """TRT-TFGAP's rule: supports iff rho >= 0.3 and the symbol-bootstrap P*(rho* <= 0.1) < level (lower 10 % bound above 0.1);
    contradicts iff the Fisher one-sided 95 % upper bound and the bootstrap 95th percentile are both below 0.1."""
    if t.get("rho") is None or not np.isfinite(t["rho"]):
        return {"verdict": "inconclusive", "pass_": False, "contra": False, "decisive_p": None, "decisive_p_analytic": None}
    dec = t["boot"]["p_le_bar"]
    ok = bool(t["rho"] >= TARGET and dec < level)
    contra = bool(t["fisher_contra"]["ub95"] is not None and t["fisher_contra"]["ub95"] < CONTRA_BAR and t["boot"]["p95"] < CONTRA_BAR)
    return {"verdict": "supports" if ok else "contradicts" if contra else "inconclusive", "pass_": ok, "contra": contra, "decisive_p": dec,
            "decisive_p_analytic": t["fisher_lb"]["p_le_bar"]}


def cluster_ratio(y: np.ndarray, pre: np.ndarray, mid: np.ndarray, cl: np.ndarray, reps: int = N_BOOT, seed: int = SEED) -> dict:
    """Ratio of mean hit rates R = mean(y | pre) / mean(y | mid) with a cluster bootstrap (clusters resampled with
    replacement; R recomputed from the cluster sums per draw) and a delta-method companion on ln R (cluster-robust)."""
    y, pre, mid = np.asarray(y, float), np.asarray(pre, bool), np.asarray(mid, bool)
    _, inv = np.unique(np.asarray(cl), return_inverse=True)
    G = int(inv.max()) + 1 if len(inv) else 0
    sp = np.bincount(inv, weights=y * pre, minlength=G)
    npre = np.bincount(inv, weights=pre.astype(float), minlength=G)
    sm = np.bincount(inv, weights=y * mid, minlength=G)
    nmid = np.bincount(inv, weights=mid.astype(float), minlength=G)
    out = {"n_pre": int(pre.sum()), "n_mid": int(mid.sum()), "clusters": G}
    if pre.sum() == 0 or mid.sum() == 0 or sm.sum() == 0:
        return out | {"ratio": None}
    rp, rm = sp.sum() / npre.sum(), sm.sum() / nmid.sum()
    out |= {"rate_pre": float(rp), "rate_mid": float(rm), "ratio": float(rp / rm)}
    rng = np.random.default_rng(seed)
    d = np.empty(reps)
    for i in range(reps):
        k = rng.integers(0, G, G)
        a, b, c, e = sp[k].sum(), npre[k].sum(), sm[k].sum(), nmid[k].sum()
        d[i] = (a / b) / (c / e) if b > 0 and e > 0 and c > 0 else np.nan
    d = d[np.isfinite(d)]
    out["boot"] = {"n_draws": int(len(d)), "p05": float(np.percentile(d, 5)), "p95": float(np.percentile(d, 95)), "median": float(np.median(d))}
    # delta method: ln R = ln(Sp / Np) - ln(Sm / Nm); influence per cluster
    up = (sp - rp * npre) / sp.sum()
    um = (sm - rm * nmid) / sm.sum()
    u = up - um
    se = float(np.sqrt(G / max(G - 1, 1) * np.sum(u ** 2)))
    out["analytic"] = {"se_log": se, "lb95": float(np.exp(np.log(rp / rm) - 1.6449 * se)), "ub95": float(np.exp(np.log(rp / rm) + 1.6449 * se))}
    return out


# ============================================================================ origin's registry and captured appends
def origin_registry(rev: str = "origin/main") -> dict:
    import yaml

    txt = subprocess.run(["git", "show", f"{rev}:research/hypotheses.yaml"], cwd=ROOT, capture_output=True, check=True).stdout
    return yaml.safe_load(txt.decode("utf-8")).get("hypotheses", {})


def _append(name: str, b: bytes) -> None:
    with guard(CAP / name).open("ab") as g:
        g.write(b.replace(b"\r\n", b"\n"))


def diary(kind: str, title: str, body: str, hyps=(), tags=("TFLATE",)) -> dict:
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
