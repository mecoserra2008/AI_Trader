"""PAYSCAN result rows (descriptive): one llm_in_sample and one clean_holdout row per D-PAY id with every table row it
covers, a data-blocked row for D-PAY-6 and a pooled row for the D-PAY-R screen.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.payscan.record
"""

from __future__ import annotations

import json
import math

from ai_trader.research.payscan import common as C
from ai_trader.research.payscan import journal as J

IDS = {"D-PAY-1": ["FUND-DN"], "D-PAY-2": ["FUND-N"], "D-PAY-3": ["BASIS-Q-BTC", "BASIS-Q-ETH"],
       "D-PAY-4": ["VRP-1D-ATM-BTC", "VRP-7D-ATM-BTC", "VRP-7D-25D-BTC", "VRP-7D-ATM-ETH", "VRP-7D-25D-ETH", "VRP-28D-ATM-BTC",
                   "VRP-28D-25D-BTC", "VRP-28D-ATM-ETH", "VRP-28D-25D-ETH"],
       "D-PAY-5": ["CBP-Z2-7D"], "D-PAY-7": ["CASC-FADE-24H", "CASC-CONT-24H", "CASC-FADE-4H", "CASC-CONT-4H"],
       "D-PAY-8": ["MAKER-PERP-1M"], "D-PAY-9": ["TREND-L20", "TREND-V1C"]}
KEYS = ("n", "gross", "cost", "margin", "margin_lo", "margin_hi", "screen_mean", "screen_lo", "risk_gross", "risk_margin",
        "gross_ann_pct_notional", "cost_ann_pct_notional", "margin_ann_pct_capital", "screen_ann_pct_capital", "first_day", "last_day")


def _clean(x):
    if isinstance(x, float):
        return None if not math.isfinite(x) else round(x, 7)
    if isinstance(x, dict):
        return {k: _clean(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_clean(v) for v in x]
    return x


def main() -> None:
    T = json.loads((C.OUT / "table.json").read_text())
    rows = T["rows"]
    for hid, rids in IDS.items():
        for seg, key in (("llm_in_sample", "IS"), ("clean_holdout", "HO")):
            met = {"descriptive": True}
            for rid in rids:
                s = rows[rid]
                m = {k: s[key].get(k) for k in KEYS if k in s[key]}
                m["class"] = s["class"]
                m["unit"] = s["unit"]
                if key == "IS":
                    m["persistence"] = s["persistence"]
                    if "screen" in s:
                        m["screen"] = {k: s["screen"].get(k) for k in ("status", "failed", "S3_detail", "is_lo", "is_mean", "ho_n", "ho_mean")}
                        m["subrows"] = {k: v.get("status") for k, v in s.get("subrows", {}).items()}
                met[rid] = m
            if hid == "D-PAY-5" and key == "IS":
                met["premium"] = rows["CBP-Z2-7D"]["extra"]["premium"]
                met["KIMCHI-BTC"] = T["descriptive"].get("KIMCHI-BTC")
            if hid == "D-PAY-8" and key == "HO":
                ex = rows["MAKER-PERP-1M"]["extra"]
                met["gross_bp_by_horizon"] = ex["gross_bp_by_horizon"]
                met["breakeven_fee_bp"] = ex["breakeven_fee_bp"]
            J.record(hid, seg, "inconclusive", _clean(met), note="descriptive (PAYSCAN); see research/reports/payscan_2026-12-27.md",
                     data="data/research/payscan/table.json")
    J.record("D-PAY-6", "pooled", "inconclusive", {"descriptive": True, "data_blocked": True,
             "missing": "daily NAV + market close for the 11 US spot BTC ETFs 2024-01-11 .. (issuer CSVs, free, ~2 MB); intraday iNAV (paid)"},
             note="data-blocked; nothing downloaded")
    ss = T["screen_summary"]
    J.record("D-PAY-R", "pooled", "inconclusive", _clean({"descriptive": True, **ss,
             "rule": "S1 IS lower 80 % NW bound > 0 (after cash for C-cash / L); S2 HO point > 0 with min n; S3 persistence; sub-rows Bonferroni over six"}),
             note="screen result: 0 / 17 screenable rows clear; 2 regime sub-rows clear against ~6 expected false clears under a zero-margin null",
             data="data/research/payscan/table.json")


if __name__ == "__main__":
    main()
