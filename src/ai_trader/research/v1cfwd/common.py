"""Shared paths and readers for V1CFWD. Read-only on every book / BOOKX file; writes only to data/research/v1cfwd/.

Nothing here imports-and-modifies a frozen module: bookv1.{spec,forward,v1c,forward_prime}, bookx.forward and
compare_build are imported read-only (their module globals are never reassigned here).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd

from ai_trader.research.bookx import streams as ST

ROOT = ST.ROOT
OUT = ST.R / "v1cfwd"
EPOCH = pd.Timestamp("1970-01-01")
BOOKX_FWD = ST.OUT / "forward"
SPEC_CACHE = BOOKX_FWD / "work" / "specs_cache" / "specs"
BOOKV1_FWD = ST.R / "bookv1" / "forward"
PRIME_FWD = ST.R / "bookv1_prime" / "forward"
FB_START = pd.Timestamp("2026-12-24")
FC_START = pd.Timestamp("2026-12-27")
FCP_START = pd.Timestamp("2026-12-28")
WS16_FAMILY = "WS16-SPEC"
FROZEN_SPECS = (ST.R / "bookv1" / "frozen_spec.json", ST.R / "bookv1" / "frozen_spec_v1c.json",
                ST.R / "bookv1_prime" / "frozen_spec_v1cprime.json")


def jsonl(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()] if p.exists() else []


def sha(path: str | Path) -> str | None:
    p = Path(path)
    p = p if p.is_absolute() else ROOT / p
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else None


def frozen_hashes() -> dict:
    """Every code / data hash listed in the three frozen specs against the file on disk."""
    out = {}
    for f in FROZEN_SPECS:
        fz = json.loads(f.read_text(encoding="utf-8"))
        listed = dict(fz.get("code_sha256") or {})
        listed |= {k: v for k, v in (fz.get("data_sha256") or {}).items()}
        rows = {k: {"frozen": v, "now": sha(k), "match": v == sha(k)} for k, v in listed.items()}
        out[str(f.relative_to(ROOT)).replace("\\", "/")] = {"n": len(rows), "mismatch": [k for k, r in rows.items() if not r["match"]]}
    return out


def spec_cache(sym: str, path: Path | None = None) -> pd.DataFrame:
    """spec A rows of a BOOKX WS16 re-walk cache: date, r (daily MTM R), n_exit, r_exit; empty frame if absent."""
    p = path or SPEC_CACHE / f"{sym}.parquet"
    if not p.exists():
        return pd.DataFrame(columns=["date", "r", "n_exit", "r_exit"])
    d = pd.read_parquet(p)
    d = d[d.spec == "spec_a"].copy()
    d["date"] = [EPOCH + pd.Timedelta(days=int(x)) for x in d["day"]]
    return d.sort_values("date")[["date", "r", "n_exit", "r_exit"]].reset_index(drop=True)


def bookx_cycles() -> list[dict]:
    return jsonl(BOOKX_FWD / "cycles.jsonl")


def family_ok_by_date(cycles: list[dict], family: str = WS16_FAMILY) -> dict[str, bool]:
    """UTC date of a BOOKX cycle -> the family ran ok in EVERY cycle record of that date (in runs, ok, not in failed)."""
    out: dict[str, bool] = {}
    for c in cycles:
        d = str(c["ts"])[:10]
        ran = any(r.get("family") == family and r.get("ok") for r in c.get("runs", []))
        ok = ran and family not in c.get("failed", [])
        out[d] = out.get(d, True) and ok
    return out
