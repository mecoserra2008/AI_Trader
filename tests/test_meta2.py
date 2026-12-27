"""META2 offline tests (synthetic data): cutoff split, STAGE code, outcome resolution through the frozen META rules,
forward classifications, frozen-moment scoring, direction and candidate rules."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ai_trader.research.meta2 import common as C
from ai_trader.research.meta2 import directions as DIR
from ai_trader.research.meta2 import forward as F
from ai_trader.research.meta2 import odds as OD


def _row(hid, seg, verdict, metrics=None, note=""):
    return {"ts": "2026-12-27T00:00:00+00:00", "id": hid, "segment": seg, "verdict": verdict, "metrics": metrics or {},
            "data": "", "note": note}


def test_split_rows_new_ids_are_first_seen_after_cutoff():
    rows = [_row("H-A", "llm_in_sample", "supports"), _row("H-B", "llm_in_sample", "inconclusive"),
            _row("H-A", "clean_holdout", "supports"), _row("H-C", "llm_in_sample", "contradicts")]
    old, new, old_ids, new_ids = C.split_rows(rows, n_cut=2)
    assert old_ids == ["H-A", "H-B"] and new_ids == ["H-C"] and len(new) == 2


def test_stage_code():
    assert C.stage_of("na", "QLIKE forecast beats HAR", "") == "measure"
    assert C.stage_of("low", "Book v1c plus metals beats v1c", "") == "monetise_overlay"
    assert C.stage_of("medium", "Delay entries while funding is extreme", "") == "monetise_overlay"
    assert C.stage_of("medium", "The weekly straddle earns net of costs", "") == "monetise_standalone"


def test_resolve_uses_meta_rules():
    rows = [_row("H-A", "llm_in_sample", "supports"), _row("H-A", "clean_holdout", "supports"),
            _row("H-B", "llm_in_sample", "supports"), _row("H-B", "clean_holdout", "inconclusive"),
            _row("H-C", "llm_in_sample", "supports (3a, p 0.1)"), _row("H-C", "clean_holdout", "inconclusive"),
            _row("H-D", "llm_in_sample", "supports", {"tier3a": True}), _row("H-D", "clean_holdout", "contradicts"),
            _row("H-E", "llm_in_sample", "contradicts"), _row("H-E", "clean_holdout", "supports"),
            _row("H-E", "clean_holdout", "inconclusive")]  # latest row per segment wins
    oc = C.resolve(rows).set_index("id")
    assert oc.loc["H-A", "y_strict"] == 1 and oc.loc["H-B", "y_strict"] == 0
    assert oc.loc["H-C", "y_strict"] == 1  # 3a tier, HO not contradicting
    assert oc.loc["H-D", "y_strict"] == 0  # 3a flag but HO contradicts
    assert oc.loc["H-E", "ho"] == "inconclusive" and oc.loc["H-E", "y_soft"] == 0


def test_classify_predictor_branches():
    assert F.classify_predictor(0.05, 0.01, 0.99, +1, True) == "HOLDS"
    assert F.classify_predictor(0.05, 0.20, 0.80, +1, True) == "CONSISTENT"
    assert F.classify_predictor(-0.05, 0.99, 0.01, +1, True) == "REVERSED"
    assert F.classify_predictor(-0.05, 0.70, 0.30, +1, True) == "FLAT"
    assert F.classify_predictor(-0.05, 0.01, 0.99, -1, True) == "HOLDS"
    assert F.classify_predictor(0.05, 0.01, 0.99, +1, False) == "UNTESTABLE"
    assert F.classify_m2({"p_auc_le_half": 0.01, "brier_skill_vs_meta_base": 0.02}) == "PREDICTS"
    assert F.classify_m2({"p_auc_le_half": 0.01, "brier_skill_vs_meta_base": -0.02}) == "RANKS-ONLY"
    assert F.classify_m2({"p_auc_le_half": 0.30, "brier_skill_vs_meta_base": 0.02}) == "FAILS"
    assert F.charter_verdict("FAILS", {"a": "CONSISTENT", "b": "UNTESTABLE"}) == "partly"
    assert F.charter_verdict("PREDICTS", {"a": "HOLDS"}) == "held"
    assert F.charter_verdict("PREDICTS", {"a": "REVERSED"}) == "failed"


def _synthetic(n_per=12, clusters=8, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for c in range(clusters):
        for i in range(n_per):
            pers = "persistent" if i % 2 == 0 else "near_martingale"
            y = float(rng.random() < (0.6 if pers == "persistent" else 0.05))
            rows.append({"id": f"H-X{c}-{i}", "cluster": f"K{c}", "persistence": pers, "y_strict": y, "y_soft": y,
                         "mechanism": "payer" if i % 3 == 0 else "pattern", "turnover": "low", "source": "internal",
                         "complexity": i % 3, "complexity_tier": "low" if i % 3 < 2 else "high",
                         "stage2": "measure" if i % 4 == 0 else "monetise", "horizon": "daily_weekly",
                         "breadth": "multi_same_class", "prior": 0.3, "target": "direction"})
    return pd.DataFrame(rows)


def test_predictor_test_detects_effect_and_untestable():
    df = _synthetic()
    r = F.predictor_test(df, "persistence", B=300)
    assert r["classification"] == "HOLDS" and r["y_strict"]["diff"] > 0.3
    r2 = F.predictor_test(df, "external", B=100)  # nobody is external
    assert r2["classification"] == "UNTESTABLE"


def test_predict_frozen_uses_old_moments():
    df = _synthetic().assign(complexity=3)
    X, names = C.meta().design(df.reset_index(drop=True), "M2")
    fit = {"names": names, "coef": [1.0] + [0.0] * (len(names) - 1), "intercept": 0.0, "c_mean": 1.0, "c_sd": 2.0}
    p = F.predict_frozen(df, fit)
    assert np.allclose(p, 1 / (1 + np.exp(-1.0)))  # z = (3 - 1) / 2 = 1, even though C has no variance in df


def test_prior_calibration_classification():
    df = _synthetic()
    df["prior"] = 0.9
    df["y_strict"] = (np.arange(len(df)) % 10 == 0).astype(float)
    r = F.prior_calibration_new(df, B=200)
    assert r["classification"] == "STILL-OPTIMISTIC" and r["ratio"] > 1.5
    df["prior"] = df["y_strict"].mean()
    assert F.prior_calibration_new(df, B=200)["classification"] == "CALIBRATED"


def test_direction_rule():
    assert DIR.classify(n=40, clusters=5, k=1, upper=0.08, new_k=0) == "EXHAUSTED"
    assert DIR.classify(n=40, clusters=5, k=1, upper=0.08, new_k=1) == "LOW-YIELD"
    assert DIR.classify(n=10, clusters=2, k=0, upper=0.28, new_k=0) == "LOW-YIELD"
    assert DIR.classify(n=30, clusters=5, k=6, upper=0.37, new_k=0) == "OPEN"


def test_candidate_rule_and_queue():
    dirs = {"E3": {"classification": "LOW-YIELD"}, "E9": {"classification": "EXHAUSTED"}, "E13": {"classification": "OPEN"},
            "E2": {"classification": "OPEN"}, "E8": {"classification": "OPEN"}}
    by = {c.key: c for c in OD.CANDIDATES}
    assert OD.multiplier(by["C2"], dirs)[0] == 0.5
    assert OD.multiplier(by["C1a"], dirs)[0] == 1.5
    assert OD.multiplier(by["C4"], dirs)[0] == 1.0
    cells = {f"{c.target} | {c.stage}": {"rate": 0.1, "n": 50, "pooled_to_target": False} for c in OD.CANDIDATES}
    ranked = OD.score(cells, dirs)
    assert all(r["prior"] <= 0.30 for r in ranked)
    q = OD.queue(ranked)
    assert 3 <= len(q) <= 5 and all(r["data"] != "paid" for r in q)
