"""D-META2-9: which research directions are exhausted (registered rule over ledger families and frozen codes)."""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

from ai_trader.research import ledger
from ai_trader.research.meta2.common import wilson

RX_GAMMA = re.compile(r"\bGEX\b|dealer gamma|gamma regime|net buying pressure|\bNBP\b|max[- ]pain|\bpin(s|ning)?\b|"
                      r"vega (buy|flow)|taker vega|option flow", re.IGNORECASE)
RX_VOLMON_USE = re.compile(r"VOLMON-[1-9]")
ML_CLASSES = {"tree_ml", "neural", "state_space", "llm"}

# name: (label, selector over S_all rows with columns ledger_family, text, ...; trading-only flag)
DIRECTIONS: dict[str, tuple[str, object, bool]] = {
    "E1": ("clock / calendar rules", lambda d: d["ledger_family"] == "CALENDAR", True),
    "E2": ("carry vs cash", lambda d: d["ledger_family"] == "CARRY", True),
    "E3": ("option monetisation", lambda d: d["ledger_family"] == "OPTIONS", True),
    "E4": ("market making", lambda d: (d["ledger_family"] == "MM") | (d["target_detail"] == "market_making"), True),
    "E5": ("gamma / flow-based option signals", lambda d: d["text"].str.contains(RX_GAMMA), False),
    "E6": ("vol-forecast risk uses", lambda d: (d["target_detail"] == "risk_use") | d["family"].str.fullmatch(RX_VOLMON_USE), False),
    "E7": ("direction models with ML / state space", lambda d: (d["target"] == "direction") & d["model_class"].isin(ML_CLASSES), False),
    "E8": ("trend overlays (gates, filters, sizing)", lambda d: d["ledger_family"] == "TREND_OVERLAY", True),
    "E9": ("external strategies", lambda d: d["ledger_family"] == "EXTERNAL", True),
    "E10": ("relative value (pairs, spreads)", lambda d: d["ledger_family"] == "RV", True),
    "E11": ("cross-section", lambda d: d["ledger_family"] == "XS", True),
    "E12": ("geometry / levels", lambda d: d["ledger_family"] == "GEOMETRY", True),
    "E13": ("trend (contrast)", lambda d: d["ledger_family"] == "TREND", True),
}


# EXPLORATORY (written after unblinding, not part of the registered rule): strict survivors that the later record shows
# are not tradable evidence for their direction. Reported beside the registered count; the rule's classification is
# computed on the registered count only.
AUDIT = {
    "H-OPTW2-B6": "overturned by SVIX (selection look-ahead and a free surface hedge; real executions lose)",
    "H-SVIX-6": "null polarity filed as an effect: 'supports' means the LOSS is robust across the neighbourhood",
    "H-MKOUT-2": "gross (zero-fee) markout, a measurement; net of the 0.03 % fee every cell loses (H-MKOUT-4)",
    "H-CARRYX-1": "funding collected exceeds trading costs, not cash; the same basket loses on price (CARRYX r1)",
    "H-CARRYX-16": "post hoc round 3a; Sharpe gain of a cash-like sleeve measured against zero, not excess of cash",
    "H-CARRYX-20": "post hoc round 3b; Sharpe gain of a cash-like sleeve measured against zero, not excess of cash",
    "H-WKMM-2": "variance-ratio fact filed as trading (META section 2 audit)",
    "H-FUNDR-F1": "a funding-regime forecast (measure stage) filed as a trade by the frozen turnover code",
    "H-FUNDR-F2": "a funding-regime forecast (measure stage) filed as a trade by the frozen turnover code",
    "H-O6F-P2": "pre-FOMC drift supports by the registered rule but is about 0 since 2024 (BTC z -0.02, 2024-26H1)",
}


def annotate(S_all: pd.DataFrame, reg: dict) -> pd.DataFrame:
    fams = ledger.families()
    d = S_all.copy()
    d["ledger_family"] = [ledger.family_of(str(f), fams) for f in d["family"]]
    d["text"] = [f"{reg[h].get('title', '')} || {reg[h].get('statement', '')}" for h in d["id"]]
    d["family"] = d["family"].astype(str)
    return d


def classify(n: int, clusters: int, k: int, upper: float, new_k: int) -> str:
    if n >= 15 and clusters >= 3 and upper <= 0.10 and new_k == 0:
        return "EXHAUSTED"
    if upper <= 0.15 or (n >= 8 and k == 0):
        return "LOW-YIELD"
    return "OPEN"


def table(S_all: pd.DataFrame, reg: dict, new_ids: set[str]) -> dict:
    d = annotate(S_all, reg)
    out = {}
    for key, (label, sel, trading_only) in DIRECTIONS.items():
        mask = np.array(sel(d), dtype=bool)
        if trading_only:
            mask &= (d["turnover"] != "na").to_numpy()
        g = d[mask]
        k, n = int(g["y_strict"].sum()), len(g)
        w = wilson(k, n) if n else (np.nan, np.nan, np.nan)
        surv = g[g["y_strict"] == 1]
        gn = g[g["id"].isin(new_ids)]
        soft = g[g["y_soft"].notna()]
        out[key] = {"label": label, "trading_only": trading_only, "n": n, "clusters": int(g["cluster"].nunique()),
                    "k": k, "rate": w[0], "lo": w[1], "hi": w[2], "survivors": sorted(surv["id"]),
                    "n_new": int(len(gn)), "k_new": int(gn["y_strict"].sum()),
                    "soft_rate": float(soft["y_soft"].mean()) if len(soft) else None,
                    "k_audited_exploratory": int(len([h for h in surv["id"] if h not in AUDIT])),
                    "audit_removed": sorted(h for h in surv["id"] if h in AUDIT),
                    "classification": classify(n, int(g["cluster"].nunique()), k, w[2] if n else 1.0,
                                               int(gn["y_strict"].sum()))}
    return out
