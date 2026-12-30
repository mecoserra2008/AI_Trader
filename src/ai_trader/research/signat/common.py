"""SIGNAT shared pieces (IDEATION-18 2026-12-30g programme 7 SIGNAT, charter v4): constants, guarded writes, the RB-1 gate
and the captured appends to the shared files.

Ids: D-SIGNAT-P (premise, descriptive), OSA-SIG1D-NATIVE (primary, own structural vs alternative) and, if the premise's
holdout power is below 0.5, the IP-1 later read OSA-SIG1D-NATIVE-L.

Measurement only. Inputs are read-only: data/research/casclong/bn1h and bn1h_refresh (Binance USD-M 1h) through DESKXR's
frozen builder (deskxr.data.bn_bars_frame: READAUD / STRESSCORR's filler rule, market_frame's price sanity and listing
burn-in, research.frame.enrich_bars and add_robust_vol without a symbol = robust_bc, the house stop sigma), MRA-SIG-2's
frozen origin code (modelrisk.sig.origins_1h), the house HAR (features.vol_models.har_forecast on features.realized.
daily_measures, as tools.market_state prints har_sigma_day), DESKXR's outputs (data/research/deskxr/res_mrasig.json) and the
lake's Bybit BTCUSDT 1h / 1d bars (day-alignment check only, Lake.bars read-only). Derived data go to data/research/signat/
(guarded, < 20 MB). Nothing is downloaded or deleted. config/, crates/, the lake, src/ai_trader/desk/, desk loops, the
engine and pinned / frozen functions (deskxr, modelrisk, vovrep, stresscorr, features, research.frame) are imported at most,
never edited. Principle 1: no LLM decision is evaluated.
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
OUT = ROOT / "data" / "research" / "signat"
CAP = OUT / "append"
VERSION = "signat.v1"
PROGRAMME = "SIGNAT"
SEED = 20261870
H1 = 3_600_000
DAY = 86_400_000

CUT = datetime(2026, 7, 1, tzinfo=UTC)                     # research.knowledge_cutoff
ERAS = {"E1": (datetime(2021, 1, 1, tzinfo=UTC), datetime(2023, 1, 1, tzinfo=UTC)),        # 2021-22
        "E2": (datetime(2023, 1, 1, tzinfo=UTC), datetime(2024, 7, 1, tzinfo=UTC)),        # 2023-24H1
        "E3": (datetime(2024, 7, 1, tzinfo=UTC), CUT),                                      # 2024H2-26H1
        "HO": (CUT, datetime(2027, 1, 1, tzinfo=UTC))}                                     # clean_holdout (bn1h ends 2026-12-27)
IS_ERAS = ("E1", "E2", "E3")
SEGS = ("E1", "E2", "E3", "HO")

# ---------------------------------------------------------------------------------------------- OSA-SIG1D-NATIVE
FACTOR = 1.33          # DESKXR's universe-L variance factor (exp(B) ~ 1.33; fixed in advance; sigma x sqrt(1.33))
FACTOR_ARM = 1.45      # DESKXR's broad-universe factor (exp(0.370) ~ 1.45)
MARGIN = 0.01          # non-inferiority margin: 1 % of QLIKE(native)
Z95 = 1.959963984540054
NW_LAG = 7             # Newey-West lag (days), as MRA-SIG-2-QL
WARM_1D = 120          # native 1d warm-up rows (MRA-SIG-2-QL's modelrisk.sig.WARM['1d'])
WARM_1H = 1000         # house 1h warm-up rows (modelrisk.sig.WARM['1h'])
LATER = (datetime(2027, 1, 1, tzinfo=UTC), datetime(2027, 7, 1, tzinfo=UTC))
LATER_READ = datetime(2027, 7, 8, tzinfo=UTC)

DESKXR_RES = ROOT / "data" / "research" / "deskxr" / "res_mrasig.json"
DESKXR_B = {"IS": 0.3695, "HO": 0.3956}            # DESKXR's logged primary (4 dp); exact values from res_mrasig.json
DESKXR_COUNTS = {"IS": 2737547, "HO": 682503}

IDS = ("D-SIGNAT-P", "OSA-SIG1D-NATIVE", "OSA-SIG1D-NATIVE-L")
FAMILY = {k: "DESKAUD" for k in IDS}
LEDGER = {"DESKAUD": "FORECAST"}
PRIOR = {"OSA-SIG1D-NATIVE": 0.200, "OSA-SIG1D-NATIVE-L": 0.200}
SEG_NAME = {"IS": "llm_in_sample", "HO": "clean_holdout"}


# ============================================================================ io
def ms(t: datetime) -> int:
    return int(t.timestamp() * 1000)


def era_of_ms(t_ms: np.ndarray) -> np.ndarray:
    t_ms = np.asarray(t_ms, np.int64)
    out = np.full(len(t_ms), "", dtype=object)
    for k, (lo, hi) in ERAS.items():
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
    if "/data/research/signat" not in s:
        raise PermissionError(f"refusing to write {p} (outputs go to data/research/signat/)")
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    return Path(p)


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


def bn1h_manifest() -> dict:
    """sha256 of every bn1h main and refresh file, and one combined pin over the sorted (name, sha) list."""
    from ai_trader.research.vovrep import common as VC

    files = {}
    for d in (VC.BN1H, VC.BN1H.parent / "bn1h_refresh"):
        for p in sorted(d.glob("*.parquet")):
            files[f"{d.name}/{p.name}"] = sha_file(p)
    comb = hashlib.sha256("\n".join(f"{k} {v}" for k, v in sorted(files.items())).encode()).hexdigest()
    return {"files": files, "combined": comb, "n": len(files)}


def gate() -> dict:
    """RB-1: refuse to run a test before premise.json exists with every check passed and the inputs unchanged."""
    p = OUT / "premise.json"
    if not p.is_file():
        raise SystemExit("SIGNAT: premise.json missing (run the premise step D-SIGNAT-P first; RB-1)")
    pr = json.loads(p.read_text(encoding="utf-8"))
    if not pr.get("all_pass"):
        raise SystemExit(f"SIGNAT: premise checks did not pass (RB-1): {[k for k, v in pr.get('checks', {}).items() if not v]}")
    if bn1h_manifest()["combined"] != pr["pins"]["bn1h_combined"]:
        raise SystemExit("SIGNAT: bn1h files changed since the premise (RB-1)")
    for name, h in pr["pins"]["functions"].items():
        if fn_pins()[name] != h:
            raise SystemExit(f"SIGNAT: frozen function {name} changed since the premise (RB-1)")
    return pr


def fn_pins() -> dict:
    from ai_trader.features import realized, vol_models
    from ai_trader.research import frame
    from ai_trader.research.deskxr import data as DXD
    from ai_trader.research.modelrisk import common as MC
    from ai_trader.research.modelrisk import sig as MS
    from ai_trader.research.signat import data as SD
    from ai_trader.research.signat import stats as SS
    from ai_trader.research.stresscorr import data as SCD
    from ai_trader.research.vovrep import data as VD

    fns = {"deskxr.data.bn_bars_frame": DXD.bn_bars_frame, "deskxr.data.frame_from_bars": DXD.frame_from_bars, "deskxr.data.bn_panel": DXD.bn_panel,
           "vovrep.data.bn_bars": VD.bn_bars, "stresscorr.data.read_bn1h": SCD.read_bn1h, "stresscorr.data.valid_bars": SCD.valid_bars,
           "modelrisk.sig.origins_1h": MS.origins_1h, "modelrisk.sig.origins_1d": MS.origins_1d, "modelrisk.sig.analytic_logmean": MS.analytic_logmean,
           "modelrisk.sig.cells": MS.cells, "modelrisk.common.nw_var_mean": MC.nw_var_mean, "research.frame.enrich_bars": frame.enrich_bars,
           "research.frame.add_robust_vol": frame.add_robust_vol, "features.vol_models.run": vol_models.run, "features.vol_models.har_forecast": vol_models.har_forecast,
           "features.realized.daily_measures": realized.daily_measures, "signat.data.coin_origins": SD.coin_origins, "signat.data.daily_bars": SD.daily_bars,
           "signat.data.native_frame": SD.native_frame, "signat.data.har_series": SD.har_series, "signat.stats.ql": SS.ql, "signat.stats.ni_rule": SS.ni_rule,
           "signat.stats.day_means": SS.day_means}
    return {k: src_sha(v) for k, v in fns.items()}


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


def diary(kind: str, title: str, body: str, hyps=(), tags=("SIGNAT",)) -> dict:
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
    """Origin snapshot of the ledger inputs in a scratch folder (env SIGNAT_SCRATCH, else the system temp dir), never the repo."""
    import os
    import tempfile

    root = Path(os.environ.get("SIGNAT_SCRATCH") or tempfile.gettempdir()) / "signat_ledger_root"
    for rel in ("research/hypotheses.yaml", "research/hypotheses_results.jsonl", "research/ledger/trials.yaml"):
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
