"""Shared pieces for META2: the frozen META module, the cutoff split, coding (frozen codebook + the registered STAGE code),
outcome resolution with META's rules, and the family-cluster bootstrap."""

from __future__ import annotations

import importlib.util
import json
import re
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "data" / "research" / "meta2"
META_SCRIPT = ROOT / "scripts" / "meta_study.py"
META_RESULTS = ROOT / "data" / "research" / "meta" / "results.json"
REV_ROWS = "ed2b87e"  # parent of the META2 registration commit 13dae1b: the rows META2 may use
REV_META = "2c005f0"  # META's results commit
N_CUT = 3227  # rows in research/hypotheses_results.jsonl at REV_META
SEED = 20261227
B_BOOT = 2000
META_BASE_RATE = 0.10526315789473684  # S_old strict rate (META results.json S_rate)

# registered STAGE rule (block META2 header)
RX_OVERLAY = re.compile(
    r"v1c|Book v1|overlay|\bgat(e|es|ed|ing)\b|\bfilter|sizing|resiz|size cut|normaliser|marginal contribution|"
    r"as a (4th|fourth) cluster|\bslots?\b|\bdelay|\btilt|replac(e|es|ing) the (perp|two)", re.IGNORECASE)


@lru_cache(maxsize=1)
def meta():
    """scripts/meta_study.py imported unchanged (the frozen codebook, MANUAL, outcome rules, statistics)."""
    spec = importlib.util.spec_from_file_location("meta_study_frozen", META_SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def git_rows(rev: str = REV_ROWS) -> list[dict]:
    txt = subprocess.run(["git", "show", f"{rev}:research/hypotheses_results.jsonl"], cwd=ROOT, capture_output=True,
                         check=True).stdout.decode("utf-8")
    return [json.loads(line) for line in txt.splitlines() if line.strip()]


def split_rows(rows: list[dict], n_cut: int = N_CUT) -> tuple[list[dict], list[dict], list[str], list[str]]:
    """(old rows, new rows, old ids in first-seen order, new ids = ids whose first row is a new row)."""
    old, new = rows[:n_cut], rows[n_cut:]
    old_ids = list(dict.fromkeys(r["id"] for r in old))
    seen = set(old_ids)
    new_ids = list(dict.fromkeys(r["id"] for r in new if r["id"] not in seen))
    return old, new, old_ids, new_ids


def resolve(rows: list[dict]) -> pd.DataFrame:
    """META's resolve_outcomes (latest row per (id, segment), Y_strict / Y_soft) on a given list of rows."""
    M = meta()
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "rows.jsonl"
        p.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        saved = M.RES
        try:
            M.RES = p
            return M.resolve_outcomes(False)
        finally:
            M.RES = saved


def stage_of(turnover: str, title: str, statement: str) -> str:
    if turnover == "na":
        return "measure"
    return "monetise_overlay" if RX_OVERLAY.search(f"{title} || {statement}") else "monetise_standalone"


def code_ids(ids: list[str], reg: dict, order: list[str]) -> pd.DataFrame:
    """Frozen META codes (code_one + MANUAL) plus the registered STAGE code."""
    M = meta()
    pos = {h: i for i, h in enumerate(order)}
    df = pd.DataFrame([M.code_one(h, reg[h], "") for h in ids])
    df["reg_pos"] = df["id"].map(pos)
    df = M.apply_manual(df)
    df["stage"] = [stage_of(t, str(reg[h].get("title", "")), str(reg[h].get("statement", "")))
                   for h, t in zip(df["id"], df["turnover"])]
    df["stage2"] = np.where(df["stage"] == "measure", "measure", "monetise")
    return df


def frames(rows: list[dict] | None = None, n_cut: int = N_CUT) -> dict:
    """Coded + resolved frames: df_old (META's ids on META's rows), df_new (new ids on new rows)."""
    M = meta()
    rows = git_rows() if rows is None else rows
    old, new, old_ids, new_ids = split_rows(rows, n_cut)
    reg, _block, order = M.load_registry()
    old_ids = [h for h in order if h in set(old_ids)]  # META codes registry ids only, in registry order
    df_old = code_ids(old_ids, reg, order).merge(resolve(old), on="id", how="left")
    new_ids_reg = [h for h in new_ids if h in reg]
    df_new = code_ids(new_ids_reg, reg, order).merge(resolve(new), on="id", how="left")
    return {"df_old": df_old, "df_new": df_new, "n_rows": len(rows), "n_old_rows": len(old), "n_new_rows": len(new),
            "n_new_ids": len(new_ids), "new_ids_missing_in_registry": sorted(set(new_ids) - set(new_ids_reg)),
            "reg": reg}


def S(df: pd.DataFrame, y: str = "y_strict") -> pd.DataFrame:
    """META's primary sample: effect claims with a non-descriptive target and a defined outcome."""
    return df[(df["claim_type"] == "effect") & (df["target"] != "descriptive") & df[y].notna()].copy()


def wilson(k: float, n: float) -> tuple[float, float, float]:
    return meta().wilson(k, n)


def cluster_boot(df: pd.DataFrame, stat: Callable[[pd.DataFrame], float], B: int = B_BOOT, seed: int = SEED) -> np.ndarray:
    """Family-cluster bootstrap draws of stat (clusters resampled with replacement; nan draws kept as nan)."""
    df = df.reset_index(drop=True)
    cl = df["cluster"].to_numpy()
    uniq = np.unique(cl)
    idx_by = {c: np.where(cl == c)[0] for c in uniq}
    rng = np.random.default_rng(seed)
    out = np.empty(B)
    for b in range(B):
        ii = np.concatenate([idx_by[c] for c in rng.choice(uniq, size=len(uniq), replace=True)])
        try:
            out[b] = stat(df.iloc[ii])
        except (ValueError, ZeroDivisionError):
            out[b] = np.nan
    return out


def clean(x):
    """JSON-safe: numpy -> python, non-finite -> None."""
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating, float)):
        return float(x) if np.isfinite(x) else None
    if isinstance(x, np.bool_):
        return bool(x)
    return x
