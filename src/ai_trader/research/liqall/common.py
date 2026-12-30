"""LIQALL + BOOKNET exact checks (block LIQALL-BOOKNET, registered 6cbc6c6): paths, the write guard (data/research/liqall/
only), JSON helpers, the bookv1 frozen-hash check, the liquidation geometry shared by the checks, and captured appends to
the shared research files (results, diary) for AC-1 commits.

Read-only on everything operational: data/lake (Lake.read_asof only), stored research outputs, journals, config/ and
crates/ (read, never written). Nothing is downloaded, deleted, started or stopped; the exchange is never called. No
balance, equity, wallet, available or margin AMOUNT is written by any function here: only rates, distances, counts, flags.
"""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from ai_trader.research.ideation11.common import jsonable, origin_text  # noqa: F401  (re-exported)

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "data" / "research" / "liqall"
R = ROOT / "data" / "research"
VERSION = "liqall.v1"
PROGRAMME = "LIQALL"
REGISTERED = "6cbc6c6"
SEED = 20261230
CUT_MS = int(datetime(2026, 7, 1, tzinfo=UTC).timestamp() * 1000)     # research.knowledge_cutoff (IS < CUT <= HO)
CAP = OUT / "append"
MIN, H1, DAY = 60_000, 3_600_000, 86_400_000
TAKER_BP = 5.5
FROZEN_SPECS = (R / "bookv1" / "frozen_spec.json", R / "bookv1" / "frozen_spec_v1c.json", R / "bookv1_prime" / "frozen_spec_v1cprime.json")


def iso(t_ms) -> str | None:
    return None if t_ms is None else datetime.fromtimestamp(int(t_ms) / 1000, UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def guard(p: Path) -> Path:
    p = Path(p).resolve()
    if OUT.resolve() not in p.parents and p != OUT.resolve():
        raise SystemExit(f"LIQALL refuses to write {p}")
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def save(name: str, obj) -> Path:
    p = guard(OUT / name)
    p.write_text(json.dumps(jsonable(obj), indent=1, default=str), encoding="utf-8", newline="\n")
    return p


def load(name: str):
    return json.loads((OUT / name).read_text(encoding="utf-8"))


def exists(name: str) -> bool:
    return (OUT / name).exists()


def log(*a) -> None:
    print(*a, flush=True)


def risk_cfg() -> dict:
    return yaml.safe_load((ROOT / "config" / "risk.yaml").read_text(encoding="utf-8"))


def tier_slip_bp() -> dict[str, float]:
    return {t["name"]: float(t["stop_slip_bps"]) for t in risk_cfg()["live_small"]["tiers"]}


# ----------------------------------------------------------------------- bookv1 frozen hashes (must not change)
def frozen_hashes() -> dict:
    out = {"n": 0, "ok": 0, "bad": []}
    for f in FROZEN_SPECS:
        d = json.loads(f.read_text(encoding="utf-8"))
        for rel, h in (d.get("code_sha256") or {}).items():
            out["n"] += 1
            got = hashlib.sha256((ROOT / rel).read_bytes()).hexdigest() if (ROOT / rel).is_file() else None
            if got == h:
                out["ok"] += 1
            else:
                out["bad"].append(f"{f.name}:{rel}")
    return out


# ----------------------------------------------------------------------- liquidation geometry (RISKIN's formula)
def mmr_rows() -> dict:
    from ai_trader.research.riskin import liq as RL

    return RL.mmr_table()


def mmr_at(mt: dict, sym: str, t_ms: int) -> tuple | None:
    """(as_of_ms, mmr, max_lev, source, after_trade) for a symbol at a time: the latest vintage on or before t, else the
    earliest on disk (after_trade = True, disclosed); None if the symbol is unknown."""
    from ai_trader.research.riskin import liq as RL

    rows = mt.get(sym)
    if not rows:
        return None
    r = RL.pick_mmr(rows, int(t_ms))
    return (*r, bool(r[0] > int(t_ms)))


def liq_dist(L: float, mmr: float) -> float:
    """Isolated-margin liquidation distance from the entry, as a fraction of the entry (Bybit USDT perp, lowest tier)."""
    return 1.0 / L - mmr


# ----------------------------------------------------------------------- captured appends to shared files (AC-1)
def _capture(path: Path, s0: int, name: str) -> None:
    with path.open("rb") as f:
        f.seek(s0)
        b = f.read()
    with guard(CAP / name).open("ab") as g:
        g.write(b.replace(b"\r\n", b"\n"))


def diary(kind: str, title: str, body: str, hyps=(), tags=("LIQALL", "BOOKNET")) -> dict:
    from ai_trader.core.time import now
    from ai_trader.research import diary as D

    d = ROOT / "research" / "diary"
    md = d / f"{now():%Y-%m-%d}.md"
    ix = d / "index.jsonl"
    s_md = md.stat().st_size if md.exists() else 0
    s_ix = ix.stat().st_size if ix.exists() else 0
    row = D.entry(kind, title, body, tags=list(tags), hypotheses=list(hyps))
    _capture(md, s_md, f"{md.name}.append")
    _capture(ix, s_ix, "index.jsonl.append")
    return row


def registry_patch() -> dict:
    """Origin's registry in memory (the working-tree research/hypotheses.yaml lags origin; it is never edited here)."""
    from ai_trader.research import hypotheses as H

    reg = yaml.safe_load(origin_text("research/hypotheses.yaml"))["hypotheses"]
    H.registry = lambda: reg
    return reg


def record(hid: str, segment: str, verdict: str, metrics: dict, note: str, data: str = "") -> dict:
    from ai_trader.research import hypotheses as H

    p = ROOT / "research" / "hypotheses_results.jsonl"
    s0 = p.stat().st_size
    m: dict[str, Any] = jsonable(metrics)
    m.setdefault("tier3a", False)
    m.setdefault("tier3a_eligible", False)
    m.setdefault("run", True)
    m.setdefault("programme", PROGRAMME if hid in ("D-LIQ-ALL", "D-LIQ-FIX", "D-MM-LIQ") else "BOOKNET")
    m.setdefault("version", VERSION)
    row = H.record(hid, segment, verdict, m, note=note, data=data)
    _capture(p, s0, "results.append")
    return row
