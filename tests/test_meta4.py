"""META4 (offline, synthetic): the sample rule, strict / deciding-verdict coding, the kind codebook's rule order, the
ideation power parser and the exact statistics."""

from __future__ import annotations

import math

import numpy as np
import pytest

from ai_trader.research.meta4 import codes as K
from ai_trader.research.meta4 import common as C


def _row(hid, seg, verdict, **metrics):
    return {"ts": "2026-12-30T00:00:00+00:00", "id": hid, "segment": seg, "verdict": verdict, "metrics": metrics}


IS, HO = C.SEG_IS, C.SEG_HO


def test_sample_rule_new_keys_with_rows_in_registry_order():
    rows = [_row("H-B", HO, "supports"), _row("H-OLD", HO, "supports"), _row("H-A", IS, "inconclusive")]
    order = ["H-OLD", "H-A", "H-B", "H-NOROWS"]
    assert C.sample(rows, order, frozenset({"H-OLD"})) == ["H-A", "H-B"]


def test_strict_two_segments_and_overall_override():
    seg = C.segments([_row("X", IS, "supports"), _row("X", HO, "supports")], "X")
    assert C.strict_of(seg) is True
    seg = C.segments([_row("X", IS, "supports"), _row("X", HO, "supports", overall="inconclusive")], "X")
    assert C.strict_of(seg) is False
    seg = C.segments([_row("X", IS, "supports"), _row("X", HO, "inconclusive")], "X")
    assert C.strict_of(seg) is False


def test_strict_ho_only_and_undefined():
    assert C.strict_of(C.segments([_row("X", HO, "supports")], "X")) is True
    assert C.strict_of(C.segments([_row("X", HO, "contradicts")], "X")) is False
    assert C.strict_of(C.segments([_row("X", IS, "supports")], "X")) is None
    assert C.strict_of({}) is None


def test_latest_row_per_segment_wins():
    rows = [_row("X", HO, "inconclusive"), _row("X", HO, "supports")]
    assert C.segments(rows, "X")[HO]["verdict"] == "supports"


def test_deciding_verdict():
    two = lambda a, b, **m: C.segments([_row("X", IS, a), _row("X", HO, b, **m)], "X")
    assert C.deciding_verdict(two("supports", "contradicts")) == "contradicts"
    assert C.deciding_verdict(two("supports", "inconclusive")) == "inconclusive"
    assert C.deciding_verdict(two("contradicts", "inconclusive", overall="inconclusive")) == "inconclusive"
    assert C.decisive_dummy("contradicts") is True and C.decisive_dummy("inconclusive") is False
    assert C.decisive_dummy(None) is None


def test_not_run_flags():
    assert C.not_run(C.segments([_row("X", HO, "inconclusive", run=False)], "X"))
    assert C.not_run(C.segments([_row("X", HO, "inconclusive", void=True)], "X"))
    assert not C.not_run(C.segments([_row("X", HO, "inconclusive", run=True, void=False)], "X"))


def test_kind_rule_order():
    seen: dict[str, str] = {}
    # 1. a 0.02 prior beats every other rule
    assert K.code_kind("AUD-Y", {"prior": 0.02, "title": "Desk audit"}, "audit", seen) == ("incremental", "prior<=0.02")
    # 2. a title label beats the ideation kind
    assert K.code_kind("AUD-Z", {"prior": 0.2, "title": "Own structural vs alternative: x"}, "desk audit", seen)[0] == "own_structural"
    # 3. ideation kind
    assert K.code_kind("MEC-Q", {"prior": 0.1, "title": "t"}, "replication of a strict survivor", seen)[0] == "replication"
    # 4. parent inheritance, 5. prefix
    seen["H-AUD-P"] = "audit"
    assert K.code_kind("H-AUD-P-24H", {"prior": 0.15, "title": "Arm of H-AUD-P: the same"}, None, seen) == ("audit", "parent H-AUD-P")
    assert K.code_kind("TRT-NEW", {"prior": 0.15, "title": "t"}, None, seen) == ("trait", "prefix")
    assert K.prefix_kind("WEIRD-1") == "other"


def test_caps_and_own_structural_cap():
    assert K.cap_of("own_structural", 0.183) == 0.20
    assert K.cap_of("own_structural", 0.10) == 0.10
    assert K.cap_of("audit", 0.25) == 0.30
    assert set(K.CAP) == set(K.KINDS)


def test_judged_power_parser():
    assert K.judged_power_min("0.9 IS / 0.6 HO") == 0.6
    assert K.judged_power_min("0.80") == 0.8
    assert K.judged_power_min("") is None
    assert K.judged_power_min(None) is None


def test_poisson_binomial_tails_match_binomial():
    lo, hi = C.pb_tails(3, [0.2] * 10)
    blo, bhi = C.binom_tails(3, 10, 0.2)
    assert lo == pytest.approx(blo) and hi == pytest.approx(bhi)
    lo0, hi0 = C.pb_tails(0, [0.5, 0.5])
    assert lo0 == pytest.approx(0.25) and hi0 == pytest.approx(1.0)


def test_holm_and_wilson():
    h = C.holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert h["a"] == pytest.approx(0.03) and h["c"] == pytest.approx(0.06) and h["b"] == pytest.approx(0.06)
    p, lo, hi = C.wilson(0, 20)
    assert p == 0 and lo == 0 and 0.1 < hi < 0.2
    assert math.isnan(C.wilson(0, 0)[0])


def test_auc_and_cluster_boot():
    assert C.auc([3, 2, 1, 0], [1, 1, 0, 0]) == 1.0
    assert C.auc([1, 1], [1, 0]) == 0.5
    assert math.isnan(C.auc([1, 2], [1, 1]))
    cl = np.array(["a", "a", "b", "c"])
    x = np.array([1.0, 1.0, 0.0, 0.0])
    d1 = C.cluster_boot(cl, lambda ii: x[ii].mean(), B=200)
    d2 = C.cluster_boot(cl, lambda ii: x[ii].mean(), B=200)
    assert np.array_equal(d1, d2) and 0 <= d1.min() and d1.max() <= 1


def test_premise_codes_complete():
    assert all(v[0] in (0, 1, None) for v in K.PREMISE_CHANGED.values())
    assert all(v[0] is None or 0 < v[0] <= 1 for v in K.PREMISE_POWER.values())
    for name, rx in K.MISTAKE_TYPES:
        assert rx.pattern
    assert K.RX_NOTOUCH.search("no verdict changed") and K.RX_TOUCH.search("the verdict changed after the fix")


def _P(n_per_kind=12, k_strict=None, prior=0.1):
    import pandas as pd

    rows = []
    for kind, ks in (k_strict or {"audit": 4, "trait": 6}).items():
        for i in range(n_per_kind):
            rows.append({"id": f"{kind}-{i}", "programme": f"{kind}-P{i % 4}", "kind": kind, "prior": prior,
                         "cap": K.cap_of(kind, prior), "strict": i < ks, "layout": "two" if i % 2 else "ho_only",
                         "ideation_primary": i == 0, "persistence": "persistent" if i % 3 else "near_martingale",
                         "claim_type": "effect", "is_v": "supports", "ho_v": "supports" if i < ks else "inconclusive",
                         "deciding": "supports" if i < ks else "inconclusive", "decisive": i < ks,
                         "premise_changed": i % 2, "judged_power": 0.5 + 0.03 * i})
    return pd.DataFrame(rows)


def test_calibration_overall_pessimistic_on_synthetic():
    from ai_trader.research.meta4 import analysis as A

    r = A.calibration_overall(_P())
    assert r["s"] == 10 and r["sum_prior"] == pytest.approx(2.4)
    assert r["verdict"] == "supports" and r["classification"] == "PESSIMISTIC"


def test_proposed_cap_rule():
    from ai_trader.research.meta4 import analysis as A

    x = A.proposed_cap("trait", 18, 34)
    assert x["proposed"] == pytest.approx((1 + 18 + 10 * 0.15) / (4 + 34 + 10))
    assert A.proposed_cap("replication", 45, 45)["proposed"] == 0.5  # capped at CAP_MAX


def test_caps_and_kind_tests_run_on_synthetic():
    from ai_trader.research.meta4 import analysis as A

    P = _P()
    c = A.caps(P)
    assert set(c["tested"]) == {"audit", "trait"} and c["verdict"] == "supports"
    k = A.calibration_by_kind(P, B=2000)
    assert 0 < k["p_mc"] <= 1 and set(k["per_group"]) == {"audit", "trait"}
    p = A.persistence(P)
    assert p["classification"] in ("HOLDS", "CONSISTENT", "FLAT", "REVERSED", "UNTESTABLE")
