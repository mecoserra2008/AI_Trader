"""D-META2-12: process counts since META's cutoff (corrections, diary mistakes, post hoc ids, ledger N inconsistencies)."""

from __future__ import annotations

import json
import re
import subprocess

import pandas as pd
import yaml

from ai_trader.research.meta2.common import REV_ROWS, ROOT

CUTOFF_TS = "2026-12-26T13:53"
RX_POSTHOC = re.compile(r"post[- ]hoc|\bEXPLORATORY\b|exploratory|picked after|after (the )?results", re.IGNORECASE)


def _git_text(path: str, rev: str = REV_ROWS) -> str:
    return subprocess.run(["git", "show", f"{rev}:{path}"], cwd=ROOT, capture_output=True, check=True).stdout.decode("utf-8")


def corrections(new_rows: list[dict]) -> dict:
    c = [r for r in new_rows if str(r.get("note", "")).upper().startswith("CORRECTION")]
    return {"n": len(c), "ids": sorted({r["id"] for r in c})}


def diary_mistakes(index_text: str | None = None, since: str = CUTOFF_TS) -> list[dict]:
    txt = _git_text("research/diary/index.jsonl") if index_text is None else index_text
    out = []
    for line in txt.splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("kind") == "mistake" and r.get("ts", "") >= since:
            out.append({"ts": r["ts"], "title": r["title"], "hypotheses": r.get("hypotheses", [])})
    return out


def post_hoc_new(df_new: pd.DataFrame, reg: dict) -> dict:
    flag = [h for h in df_new["id"] if RX_POSTHOC.search(f"{reg[h].get('title', '')} || {reg[h].get('statement', '')}")]
    d = df_new[df_new["id"].isin(flag)]
    eff = d[(d["claim_type"] == "effect") & (d["target"] != "descriptive") & d["y_strict"].notna()]
    return {"n_flagged": len(flag), "ids": flag, "n_effect_defined": int(len(eff)), "k_survived": int(eff["y_strict"].sum())}


def ledger_inconsistencies() -> dict:
    t = yaml.safe_load((ROOT / "research" / "ledger" / "trials.yaml").read_text(encoding="utf-8"))
    inc = t.get("inconsistencies") or []
    return {"n": len(inc), "ids": [i.get("id") for i in inc]}
