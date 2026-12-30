"""DESKFIX-9 (D-KILL-1R): offline tests of the day-bootstrap sequences and the re-run plumbing (synthetic trades only)."""

from __future__ import annotations

import numpy as np
import polars as pl

from ai_trader.research.deskfix9 import kill as K

DAY = K.DAY_MS
T0 = 1_700_000_000_000 - (1_700_000_000_000 % DAY)


def _trades(n=400, days=500, seed=3, mean=0.0):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        e = T0 + int(rng.integers(0, days)) * DAY + int(rng.integers(0, 6)) * 4 * 3_600_000
        h = int(rng.integers(1, 20)) * DAY
        out.append({"entry_ms": e, "exit_ms": e + h, "R": float(mean + rng.standard_normal()), "hold_days": h / DAY})
    return sorted(out, key=lambda t: (t["exit_ms"], t["entry_ms"]))


def test_sampler_days_and_block():
    tr = _trades()
    S = K.DaySampler(tr, 5.0)
    assert S.nd == (max(t["entry_ms"] for t in tr) // DAY) - (min(t["entry_ms"] for t in tr) // DAY) + 1
    assert S.cnt.sum() == len(tr)
    assert S.block == max(5.0, float(np.quantile([t["hold_days"] for t in tr], 0.9)))


def test_sequence_identity_days_reproduces_trades():
    tr = _trades(n=200, days=300)
    S = K.DaySampler(tr, 5.0)
    seq = S.sequence(np.arange(S.nd), None, len(tr))
    assert seq is not None and len(seq) == len(tr)
    assert sorted(round(t["R"], 12) for t in seq) == sorted(round(t["R"], 12) for t in tr)   # unshifted: R kept
    hold_in = sorted(t["exit_ms"] - t["entry_ms"] for t in tr)
    assert sorted(t["exit_ms"] - t["entry_ms"] for t in seq) == hold_in                        # holding times kept
    assert all(seq[i]["exit_ms"] <= seq[i + 1]["exit_ms"] for i in range(len(seq) - 1))      # sorted by synthetic exit


def test_sequence_shift_and_short():
    tr = _trades(n=200, days=300, mean=0.7)
    S = K.DaySampler(tr, 5.0)
    seq = S.sequence(np.arange(S.nd), -0.10, len(tr))
    assert abs(np.mean([t["R"] for t in seq]) - (-0.10)) < 1e-9                             # de-meaned and shifted
    assert S.sequence(np.arange(3), 0.0, len(tr)) is None                                      # too few days -> None


def test_synthetic_days_are_draw_positions():
    tr = _trades(n=100, days=50)
    S = K.DaySampler(tr, 5.0)
    days = np.array([7, 7, 3])
    seq = S.sequence(days, 0.0, 1)
    n = int(S.cnt[7] * 2 + S.cnt[3])
    full = S.sequence(days, 0.0, n)
    assert seq is not None and full is not None
    assert max(t["entry_ms"] for t in full) // DAY <= 2                                        # synthetic days 0, 1, 2


def test_simulate_strong_negative_mean_kills_and_positive_does_not():
    tr = _trades(n=900, days=900, seed=5)
    s = K.simulate(tr, shifts=(1.0, -1.5), n_seq=6, k=320, dense=())
    assert s["m_+1.00"]["P_killed_by_300"] == 0.0
    assert s["m_-1.50"]["P_mean_100"] == 1.0 and s["m_-1.50"]["P_ub95_300"] == 1.0


def test_ub_normal_monotone_in_shift():
    tr = _trades(n=600, days=700)
    u = K.ub_normal(tr, shifts=(0.10, 0.0, -0.10), ks=(300,), n_boot=200)
    p = u["k300"]
    assert p["P_ub95_lt0_given_+0.10"] < p["P_ub95_lt0_given_+0.00"] < p["P_ub95_lt0_given_-0.10"]
    assert abs(p["P_ub95_lt0_given_+0.00"] - 0.05) < 1e-9                                       # zero mean -> 5 %


def test_sleeve_trades_filter_order_and_net_r():
    from ai_trader.agent import trend_sleeves as TS

    d = pl.DataFrame({"symbol": ["B", "A", "A", "C"], "sleeve": ["trend_zoo_ew", "trend_zoo_ew", "trend_tsmom30", "trend_zoo_ew"],
                      "side": [1, -1, 1, 1], "entry_ms": [10, 5, 1, 2], "exit_ms": [100, 100, 50, 10_000],
                      "entry": [100.0, 50.0, 10.0, 1.0], "stop": [95.0, 52.0, 9.0, 0.9], "exit": [110.0, 49.0, 11.0, 1.1]})
    out = K.sleeve_trades(d, "trend_zoo_ew", 1_000)
    assert [t["symbol"] for t in out] == ["A", "B"]                                            # exit, entry, symbol order; late exit dropped
    assert abs(out[1]["R"] - TS.net_r(1, 100.0, 95.0, 110.0)) < 1e-12


def test_guard_refuses_outside_outputs(tmp_path):
    import pytest

    with pytest.raises(PermissionError):
        K._guard(tmp_path / "x.json")


def test_first_k_means_exit_vs_entry_order():
    from ai_trader.research.deskfix9.diag_order import first_k_means

    ent = np.array([0, 1, 2, 3])
    ext = np.array([100, 2, 3, 4])            # the first-entered trade closes last (a long winner)
    r = np.array([9.0, -1.0, -1.0, -1.0])
    by_exit, by_entry = first_k_means(ent, ext, r, k=2)
    assert by_exit == -1.0 and by_entry == 4.0
