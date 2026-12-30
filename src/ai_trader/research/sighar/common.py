"""SIGHAR shared pieces (IDEATION-19 2026-12-30h programme 2 SIGHAR, charter v4): constants, guarded writes, the RB-1 gate and
the captured appends to the shared files.

Ids: D-SIGHAR-P (premise, descriptive), OSA-HAR1D-BYNEW (primary, own structural vs alternative), OSA-SIGFAC-AGE (own
structural vs alternative) and the later read OSA-HAR1D-L (2027 H1 on bn1h).

Measurement only. Inputs are read-only: data/research/casclong/by1h (Bybit linear 1h, 2024-12-01 .. 2026-12-18) and bn1h /
bn1h_refresh (Binance USD-M 1h, through SIGNAT's frozen code), DESKXR's frozen frame builder (deskxr.data.frame_from_bars),
MRA-SIG-2's frozen origins (modelrisk.sig.origins_1h), the house HAR (features.vol_models.har_forecast on
features.realized.daily_measures, as tools.market_state._vol_block prints har_sigma_day), SIGNAT's outputs
(data/research/signat/res.json, RB-1) and listing times (stoptail.common.launch_sources). Derived data go to
data/research/sighar/ (guarded, < 20 MB). Nothing is downloaded or deleted. config/, crates/, the lake, src/ai_trader/desk/,
tools/, desk loops, the engine and pinned / frozen functions are imported at most, never edited. Principle 1: no LLM decision
is evaluated.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import math
import subprocess
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "data" / "research" / "sighar"
CAP = OUT / "append"
VERSION = "sighar.v1"
PROGRAMME = "SIGHAR"
SEED = 20261902
H1 = 3_600_000
DAY = 86_400_000

CUT = datetime(2026, 7, 1, tzinfo=UTC)                     # research.knowledge_cutoff
BY_FILE_START = datetime(2024, 12, 1, tzinfo=UTC)         # first bar of every early by1h file (no listing burn-in for these)
# by1h segments (one regime: by1h has no bar before 2024-12-01; with the 1,000-row house warm-up and HAR's history the IS rows
# start in 2025)
SEGS_BY = {"IS": (datetime(2024, 7, 1, tzinfo=UTC), CUT), "HO": (CUT, datetime(2027, 1, 1, tzinfo=UTC))}
# bn1h eras (SIGNAT's)
ERAS_BN = {"E1": (datetime(2021, 1, 1, tzinfo=UTC), datetime(2023, 1, 1, tzinfo=UTC)),
           "E2": (datetime(2023, 1, 1, tzinfo=UTC), datetime(2024, 7, 1, tzinfo=UTC)),
           "E3": (datetime(2024, 7, 1, tzinfo=UTC), CUT),
           "HO": (CUT, datetime(2027, 1, 1, tzinfo=UTC))}

FACTOR = 1.33          # DESKXR's universe-L variance factor (fixed; sigma x sqrt(1.33))
FACTOR_YOUNG = 1.50    # OSA-SIGFAC-AGE: factor for coins listed < 365 days at the origin (fixed by the ideation from DESKXR's arms)
AGE_DAYS = 365
MARGIN = 0.01          # HAR must beat the corrected house by >= 1 % QLIKE: z = QL_HAR - 0.99 QL_A
Z95 = 1.959963984540054
NW_LAG = 7
# Registered multipliers of the NW limits (premise PS-1(d) calibration, premise_c.json 'registered_multipliers'; floor 1.96):
# pass iff zbar + M_PASS SE < 0; contradicts iff dbar - M_CONTRA SE_d > 0.
# Per segment (IS designs, HO designs); OSA-HAR1D-L (bn1h 2027 H1, one half-year) uses OSA-HAR1D-BYNEW's HO pair.
M_PASS = {"OSA-HAR1D-BYNEW": {"IS": 1.96, "HO": 2.71}, "OSA-SIGFAC-AGE": {"IS": 1.96, "HO": 1.96}}
M_CONTRA = {"OSA-HAR1D-BYNEW": {"IS": 7.12, "HO": 2.00}, "OSA-SIGFAC-AGE": {"IS": 4.11, "HO": 3.95}}
WARM_1H = 1000
HAR_MIN = 180          # features.vol_models.har_forecast default
HAR_SHORT = 60         # tools.market_state._vol_block's fallback (flag har_short_fit)
LATER = (datetime(2027, 1, 1, tzinfo=UTC), datetime(2027, 7, 1, tzinfo=UTC))
LATER_READ = datetime(2027, 7, 8, tzinfo=UTC)
LAUNCH_AS_OF = datetime(2026, 12, 30, 5, 0, tzinfo=UTC)   # VOVREP's launch_sources read time (listing times are static facts)

SIGNAT_RES = ROOT / "data" / "research" / "signat" / "res.json"

IDS = ("D-SIGHAR-P", "OSA-HAR1D-BYNEW", "OSA-SIGFAC-AGE", "OSA-HAR1D-L")
FAMILY = {k: "DESKAUD" for k in IDS}
PRIOR = {"OSA-HAR1D-BYNEW": 0.200, "OSA-SIGFAC-AGE": 0.200, "OSA-HAR1D-L": 0.200}


# ============================================================================ io
def ms(t: datetime) -> int:
    return int(t.timestamp() * 1000)


def seg_of_ms(t_ms: np.ndarray, segs: dict) -> np.ndarray:
    t_ms = np.asarray(t_ms, np.int64)
    out = np.full(len(t_ms), "", dtype=object)
    for k, (lo, hi) in segs.items():
        out[(t_ms >= ms(lo)) & (t_ms < ms(hi))] = k
    return out.astype(str)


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
    if isinstance(x, datetime):
        return x.isoformat()
    return x


def guard(p: Path) -> Path:
    s = str(Path(p).resolve()).replace("\\", "/")
    if "/data/lake" in s:
        raise PermissionError("never write to the lake")
    if "/data/research/sighar" not in s:
        raise PermissionError(f"refusing to write {p} (outputs go to data/research/sighar/)")
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    return Path(p)


def save(name: str, obj) -> Path:
    p = guard(OUT / name)
    p.write_text(json.dumps(jsonable(obj), indent=1, default=str), encoding="utf-8", newline="\n")
    return p


def load(name: str):
    return json.loads((OUT / name).read_text(encoding="utf-8"))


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


def by1h_manifest() -> dict:
    from ai_trader.research.vovrep import common as VC

    files = {p.name: sha_file(p) for p in sorted(VC.BY1H.glob("*.parquet"))}
    comb = hashlib.sha256("\n".join(f"{k} {v}" for k, v in sorted(files.items())).encode()).hexdigest()
    return {"combined": comb, "n": len(files)}


def fn_pins() -> dict:
    from ai_trader.features import realized, vol_models
    from ai_trader.research import frame
    from ai_trader.research.deskxr import data as DXD
    from ai_trader.research.modelrisk import common as MC
    from ai_trader.research.modelrisk import sig as MS
    from ai_trader.research.sighar import data as SD
    from ai_trader.research.sighar import stats as SS
    from ai_trader.research.signat import data as GD
    from ai_trader.research.stresscorr import data as SCD
    from ai_trader.tools import market_state as MKT

    fns = {"deskxr.data.frame_from_bars": DXD.frame_from_bars, "deskxr.data.bn_bars_frame": DXD.bn_bars_frame,
           "stresscorr.data.read_by1h": SCD.read_by1h, "stresscorr.data.valid_bars": SCD.valid_bars, "stresscorr.data.read_bn1h": SCD.read_bn1h,
           "modelrisk.sig.origins_1h": MS.origins_1h, "modelrisk.common.nw_var_mean": MC.nw_var_mean,
           "research.frame.enrich_bars": frame.enrich_bars, "research.frame.add_robust_vol": frame.add_robust_vol,
           "features.vol_models.har_forecast": vol_models.har_forecast, "features.realized.daily_measures": realized.daily_measures,
           "tools.market_state._vol_block": MKT._vol_block, "signat.data.coin_origins": GD.coin_origins, "signat.data.har_series": GD.har_series,
           "signat.data.next24": GD.next24, "sighar.data.by_bars_frame": SD.by_bars_frame, "sighar.data.har_print": SD.har_print,
           "sighar.data.coin_origins": SD.coin_origins, "sighar.stats.ql": SS.ql, "sighar.stats.sup_rule": SS.sup_rule, "sighar.stats.seg_eval": SS.seg_eval}
    return {k: src_sha(v) for k, v in fns.items()}


def gate() -> dict:
    """RB-1: refuse to run a test before premise.json exists with every check passed and the inputs unchanged."""
    from ai_trader.research.signat.common import bn1h_manifest

    p = OUT / "premise.json"
    if not p.is_file():
        raise SystemExit("SIGHAR: premise.json missing (run the premise step D-SIGHAR-P first; RB-1)")
    pr = json.loads(p.read_text(encoding="utf-8"))
    if not pr.get("all_pass"):
        raise SystemExit(f"SIGHAR: premise checks did not pass (RB-1): {[k for k, v in pr.get('checks', {}).items() if not v]}")
    if by1h_manifest()["combined"] != pr["pins"]["by1h_combined"]:
        raise SystemExit("SIGHAR: by1h files changed since the premise (RB-1)")
    if bn1h_manifest()["combined"] != pr["pins"]["bn1h_combined"]:
        raise SystemExit("SIGHAR: bn1h files changed since the premise (RB-1)")
    now = fn_pins()
    for name, h in pr["pins"]["functions"].items():
        if now[name] != h:
            raise SystemExit(f"SIGHAR: frozen function {name} changed since the premise (RB-1)")
    return pr


def sidak(p, n: int):
    if p is None or not np.isfinite(p):
        return None
    return float(1 - (1 - min(max(float(p), 0.0), 1.0)) ** max(int(n), 1))


def norm_cdf(z: float) -> float:
    return 0.5 * math.erfc(-z / math.sqrt(2))


# ============================================================================ origin's registry and captured appends
def origin_text(rel: str, rev: str = "origin/main") -> str:
    return subprocess.run(["git", "show", f"{rev}:{rel}"], cwd=ROOT, capture_output=True, check=True).stdout.decode("utf-8")


def origin_registry(rev: str = "origin/main") -> dict:
    import yaml

    return yaml.safe_load(origin_text("research/hypotheses.yaml", rev)).get("hypotheses", {})


def _append(name: str, b: bytes) -> None:
    with guard(CAP / name).open("ab") as g:
        g.write(b.replace(b"\r\n", b"\n"))


def diary(kind: str, title: str, body: str, hyps=(), tags=("SIGHAR",)) -> dict:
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
    """Origin snapshot of the ledger inputs in a scratch folder (env SIGHAR_SCRATCH, else the system temp dir), never the repo."""
    import os
    import tempfile

    root = Path(os.environ.get("SIGHAR_SCRATCH") or tempfile.gettempdir()) / "sighar_ledger_root"
    for rel in ("research/hypotheses.yaml", "research/hypotheses_results.jsonl", "research/ledger/trials.yaml", "research/ledger/forward_reads.yaml"):
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(origin_text(rel), encoding="utf-8", newline="\n")
    return root


def n_trials(family: str, as_of: str = "2026-12-30") -> int:
    from ai_trader.research import ledger as L

    return L.n_trials(family, as_of=as_of, root=ledger_root())


def ledger_family(label: str) -> str:
    from ai_trader.research import ledger as L

    return L.family_of(label, root=ledger_root())
