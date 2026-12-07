"""PORT study helpers: daily mark-to-market sums to r_net; statistics helpers."""

from datetime import UTC, datetime

import numpy as np
import polars as pl

from ai_trader.research import port_study as P


def _ms(y, m, d, h=0):
    return int(datetime(y, m, d, h, tzinfo=UTC).timestamp() * 1000)


def test_mtm_sums_to_r_net_and_dates():
    from ai_trader.research import stress as S

    mids = np.array([_ms(2024, 1, d) for d in range(2, 8)], dtype=np.int64)  # 00:00 closes, Jan 2..7
    px = np.array([101.0, 103.0, 99.0, 104.0, 106.0, 107.0])
    t = pl.DataFrame({
        "kind": ["peg", "taker"], "entry": [100.0, 103.0], "stop": [96.0, 107.0], "exit": [105.0, 103.5], "side": [1, -1],
        "why": ["signal", "stop"], "tier": ["liquid", "liquid"], "funding": [0.0001, -0.0002],
        "entry_ts": [datetime(2024, 1, 1, 12, tzinfo=UTC), datetime(2024, 1, 3, 4, tzinfo=UTC)],
        "exit_ts": [datetime(2024, 1, 5, 8, tzinfo=UTC), datetime(2024, 1, 3, 20, tzinfo=UTC)],
    })
    rn = S.r_net(t)
    d, v = P.mtm(t, rn, mids, px)
    assert np.isclose(v.sum(), rn.sum())
    day0 = (datetime(2024, 1, 1, tzinfo=UTC) - datetime(1970, 1, 1, tzinfo=UTC)).days
    # trade 1: Jan 1 (to the Jan 2 00:00 close), Jan 2, 3, 4, then exit on Jan 5; trade 2 inside Jan 3
    assert sorted(set((d - day0).tolist())) == [0, 1, 2, 3, 4]
    assert np.isclose(v[0], (101.0 - 100.0) / (4.0 + 100.0 * S.base_budget(np.array(["peg"]))[0]))


def test_stats_helpers():
    rng = np.random.default_rng(0)
    Z = rng.standard_normal((500, 4))
    assert abs(P.mean_offdiag(P.corr(Z))) < 0.1
    assert 3.5 < P.enb(P.corr(Z)) <= 4.0
    idx = P.cbb_idx(100, rng)
    assert len(idx) == 100 and idx.max() < 100
    assert P.holm({"a": 0.01, "b": 0.04}) == {"a": 0.02, "b": 0.04}
    x = rng.standard_normal(400) + 0.1
    assert P.sharpe_ann(x) > 0
