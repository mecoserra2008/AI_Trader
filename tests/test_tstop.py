"""TSTOP offline tests (no data files): hold-time recovery through the Stepper, the censoring rule, the block bootstrap, the
design-null pieces and the verdict rule."""

from __future__ import annotations

import numpy as np

from ai_trader.research.tstop import common as C
from ai_trader.research.tstop import core as K
from ai_trader.research.tstop.premise import synthetic_stream


def _walk(holds, tail=0):
    d, planted = synthetic_stream(holds, open_tail_4h=tail)
    tr, op = K.walk_symbol("SYN", d, 4.0, 0, int(d["close_ms"][-1]) + 10 * C.DAY)
    closed = [K.enrich(t, d) for t in tr]
    opened = [K.enrich_open(op, d)] if op else []
    return closed, opened, planted


def test_hold_recovery_exact():
    closed, opened, planted = _walk([2, 18, 19, 40])
    assert [t["hold_h"] for t in closed] == planted
    assert not opened
    assert all(t["net_r"] > 0 and t["why"] == "signal" for t in closed)
    # 72 h exactly is not 'more than 72 h'
    s = K.cell_sample(closed, opened, 0, 2**62)
    assert float((s["hold_h"] > C.TS_H).mean()) == 0.5


def test_censoring_rule():
    closed, opened, _ = _walk([2, 30], tail=25)
    assert len(opened) == 1 and opened[0]["elapsed_h"] > C.TS_H and opened[0]["m2m_r"] > 0
    s = K.cell_sample(closed, opened, 0, 2**62)
    assert s["n_open_added"] == 1 and len(s["hold_h"]) == 3
    s2 = K.cell_sample(closed, opened, 0, 2**62, censor_rule=False)
    assert s2["n_open_added"] == 0 and len(s2["hold_h"]) == 2
    closed, opened, _ = _walk([2], tail=10)             # open 40 h < 72 h: excluded
    s3 = K.cell_sample(closed, opened, 0, 2**62)
    assert s3["n_open_added"] == 0 and s3["n_open_excluded"] == 1


def test_t80_and_r72():
    closed, _, _ = _walk([30])
    t = closed[0]
    assert t["t80_h"] is not None and 0 < t["t80_h"] <= t["hold_h"]
    assert t["r72"] is not None and 0 < t["r72"] < t["net_r"]
    assert 0 < K.share_after_72(closed) < 1


def test_boot_share_blocks():
    rng = np.random.default_rng(1)
    e = np.sort(rng.integers(0, 300, 600)).astype(np.int64) * C.DAY
    ind = (rng.random(600) < 0.5).astype(float)
    b1 = K.boot_share(ind, e, 1, n_boot=400, seed=2)
    b30 = K.boot_share(ind, e, 30, n_boot=400, seed=2)
    assert b1["blocks"] > b30["blocks"] and b30["blocks"] == 10
    assert b1["q05"] < ind.mean() < b1["q95"]


def test_rank_scores_uniform_and_world_draw():
    rng = np.random.default_rng(3)
    h = np.r_[np.full(50, 72.0), rng.random(50) * 200]
    u = K.rank_scores(h, rng)
    assert np.isclose(np.sort(u), (np.arange(100) + 0.5) / 100).all()
    e = np.sort(rng.integers(0, 100, 100)).astype(np.int64) * C.DAY
    ii, en = K.world_draw(e, 30, rng)
    span = int(e.max() // C.DAY - e.min() // C.DAY + 1)
    assert len(ii) == len(en) and en.max() // C.DAY < span


def test_world_null_size_iid():
    rng = np.random.default_rng(4)
    e = np.sort(rng.integers(0, 400, 800)).astype(np.int64) * C.DAY
    h = rng.random(800)
    r = K.world_null(e, h, p_true=0.5, world_days=30, block_days=(1,), n_world=60, n_boot=200, seed=5)
    assert r["b1"]["p_pass"] <= 0.2 and abs(np.mean(r["shares"]) - 0.5) < 0.02


def test_verdict_rules():
    thr = {"hi": 0.62, "lo": 0.37}
    assert K.thr_verdict(0.63, thr) == {"pass": True, "contra": False}
    assert K.thr_verdict(0.36, thr) == {"pass": False, "contra": True}
    assert K.thr_verdict(0.5, thr) == {"pass": False, "contra": False}
    p, n, c = {"pass": True, "contra": False}, {"pass": False, "contra": False}, {"pass": False, "contra": True}
    assert K.segment_verdicts({"E1": p, "E2": p, "E3": p, "HO": p}, C.IS_ERAS)["clean_holdout"] == "supports"
    assert K.segment_verdicts({"E1": p, "E2": n, "E3": p, "HO": p}, C.IS_ERAS)["llm_in_sample"] == "inconclusive"
    v = K.segment_verdicts({"E1": p, "E2": c, "E3": p, "HO": n}, C.IS_ERAS)
    assert v["llm_in_sample"] == "contradicts" and v["clean_holdout"] == "inconclusive"
    assert K.p_null(0.7, [0.5, 0.6, 0.65]) == 0.25


def test_guard_refuses_outside():
    import pytest

    with pytest.raises(PermissionError):
        C.guard(C.ROOT / "data" / "lake" / "x.json")
    with pytest.raises(PermissionError):
        C.guard(C.ROOT / "research" / "x.json")
