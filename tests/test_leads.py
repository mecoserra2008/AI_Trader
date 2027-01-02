"""Offline tests for LEADS (IDEATION-24 programme 3): pure helpers, the contrast and its exact power shift, the same-bet code table,
the cascade labels, the random-walk worlds, guards and the later reads' refusal."""

from __future__ import annotations

from datetime import UTC, datetime

import numpy as np
import pytest

from ai_trader.research.leads import common as C


def test_state_times_grid_and_bounds():
    e = C.ms(2025, 3, 1, 4)
    t = C.state_times(e, e + 60 * C.H1, C.INF)
    assert t[0] == e + 24 * C.H1 and np.all(np.diff(t) == C.H4) and t[-1] < e + 60 * C.H1
    assert len(C.state_times(e, e + 20 * C.H1, C.INF)) == 0
    assert C.state_times(e, C.INF, e + 32 * C.H1).tolist() == [e + 24 * C.H1, e + 28 * C.H1]


def test_roll_sd_matches_numpy():
    rng = np.random.default_rng(0)
    c = np.exp(np.cumsum(rng.normal(0, 0.01, 400)))
    sd = C.roll_sd(c, 168)
    r = np.diff(np.log(c))
    assert np.isnan(sd[10])
    assert sd[300] == pytest.approx(np.std(r[300 - 168:300], ddof=1), rel=1e-9)


def test_cstat_matches_oiexh_contrast():
    rng = np.random.default_rng(1)
    n, G = 500, 12
    blk, lab, y = rng.integers(0, G, n), rng.choice([C.ON, C.OFF], n), rng.normal(size=n)
    cb = C.blocks_cb(blk, lab, y, G, C.ON, C.OFF)
    D, se, t = C.cstat(cb)
    D2, t2 = C.DX.contrast_t(*cb)
    assert D[0] == pytest.approx(D2[0]) and t[0] == pytest.approx(t2[0])


def test_planted_shift_is_exact():
    rng = np.random.default_rng(2)
    n, G = 800, 15
    blk, lab, y = rng.integers(0, G, n), rng.choice([C.ON, C.OFF], n), rng.standard_t(3, n)
    D, se, _ = C.cstat(C.blocks_cb(blk, lab, y, G, C.ON, C.OFF))
    D2, se2, _ = C.cstat(C.blocks_cb(blk, lab, y - 0.3 * (lab == C.ON), G, C.ON, C.OFF))
    assert D2[0] == pytest.approx(D[0] - 0.3) and se2[0] == pytest.approx(se[0])


def test_lines_pvals_and_reading():
    tn = {"a": np.linspace(-2, 2, 101), "b": np.linspace(-3, 1, 101)}
    th = C.lines(tn)
    assert th["lo"] == pytest.approx(np.percentile(tn["b"], 5)) and th["hi"] == pytest.approx(np.percentile(tn["a"], 95))
    c = C.cell_reading(-0.5, 0.1, th, tn)
    assert c["pass"] and not c["contra"] and c["p_lo"] <= 0.05
    assert C.seg_verdicts(c, {"pass": False, "contra": False}) == {"llm_in_sample": "supports", "clean_holdout": "inconclusive"}


def test_resample_centred_is_null():
    rng = np.random.default_rng(3)
    n, G = 3000, 30
    blk, lab, y = rng.integers(0, G, n), rng.choice([C.ON, C.OFF], n), rng.normal(size=n) + 1.0
    cc = C.DX.centred(C.blocks_cb(blk, lab, y, G, C.ON, C.OFF))
    D, se, t = C.resample(cc, 400, rng)
    assert abs(np.mean(t)) < 0.2 and 0.7 < np.std(t) < 1.4


def test_rw_r72_floor_and_centre():
    rng = np.random.default_rng(4)
    n = 20000
    d, s1, den = np.full(n, 0.03), np.full(n, 0.01), np.full(n, 0.05)
    r = C.rw_r72(d, s1, den, rng)
    # hourly monitoring fills at the stop itself (as R72 does), so the centre carries a small positive mechanical bias
    assert np.nanmin(r) >= -0.6 - 1e-9 and 0.0 < np.nanmean(r) < 0.15


def test_era_block_unique_and_cells():
    t = np.asarray([C.ERAS["E1"][0], C.ERAS["E2"][0], C.ERAS["HO"][0] + 31 * C.DAY])
    b = C.era_block(t)
    assert len(set(b.tolist())) == 3 and b[2] == 3001
    assert C.bn_cell(t, "IS").tolist() == [True, True, False]


def _rows():
    return [{"origin_ms": C.ms(2024, 1, 1), "btc_beta": ["ETHUSDT"],
             "parts": {"lab": {"members": {"SOLUSDT": "c1", "AVAXUSDT": "c1", "XRPUSDT": "c2", "XLMUSDT": "c2", "DOGEUSDT": "c3", "ZZZUSDT": "c3"}},
                       "all": {"members": {"SOLUSDT": "c1", "AVAXUSDT": "c1", "XRPUSDT": "c2", "XLMUSDT": "c2", "DOGEUSDT": "c3", "ADAUSDT": "c4", "ZZZUSDT": "c3"}}}}]


def test_class_table_btc_beta_class():
    syms = ["ADAUSDT", "AVAXUSDT", "BTCUSDT", "DOGEUSDT", "ETHUSDT", "SOLUSDT", "XLMUSDT", "XRPUSDT"]
    T = C.class_table(syms, _rows(), "lab")
    code = dict(zip(syms, T[0].tolist(), strict=True))
    assert code["BTCUSDT"] == code["ETHUSDT"] == 0                  # btc_beta class (BTC and its beta coins)
    assert code["SOLUSDT"] == code["AVAXUSDT"] > 0 and code["XRPUSDT"] == code["XLMUSDT"] > 0 and code["SOLUSDT"] != code["XRPUSDT"]
    assert code["DOGEUSDT"] > 0                                     # its cluster mate is outside the list (not a singleton)
    assert code["ADAUSDT"] == -1 or code["ADAUSDT"] == 0            # not in 'lab'; 'all' member -> no class
    Tn = C.class_table(syms, _rows(), "lab_nobb")
    assert Tn[0][syms.index("BTCUSDT")] == -1 and Tn[0][syms.index("ETHUSDT")] == -1


def test_cascade_labels_and_relabel():
    syms = ["A", "B", "C", "D"]
    S = {"symbol": np.asarray(syms + ["A"], dtype=object), "side": np.ones(5, np.int64),
         "entry_ms": np.asarray([0, 0, 0, 0, 0], np.int64) + C.ms(2024, 2, 1),
         "exit_i": np.asarray([C.ms(2024, 2, 5, 1), C.ms(2024, 2, 5, 2), C.INF, C.ms(2024, 2, 5, 3), C.INF], np.int64),
         "why": np.asarray(["stop", "stop", "open", "stop", "open"], dtype=object)}
    rows = [{"origin_ms": C.ms(2024, 1, 1)}]
    T = np.asarray([[0, 0, 0, -1]])
    sym_i = np.asarray([0, 1, 2, 3, 0])
    P = C.bn_pairs(S)
    z = C.bn_states(S, P, T, rows, sym_i)
    c = C.ms(2024, 2, 5, 4)
    k = np.flatnonzero((z["so"] == 2) & (z["sc"] == c))
    assert len(k) == 1 and z["nsame"][k[0]] == 2 and z["lab"][k[0]] == C.CASC
    lab2 = C.relabel_lab(T, z, np.random.default_rng(0), "persistent")
    assert lab2.shape == z["lab"].shape


def test_guard_refuses_outside():
    with pytest.raises(PermissionError):
        C.guard(C.ROOT / "data" / "lake" / "x.json")
    with pytest.raises(PermissionError):
        C.guard(C.ROOT / "data" / "research" / "sideh" / "x.json")


def test_later_refuses_before_read_date():
    from ai_trader.research.leads import later as LT

    with pytest.raises(SystemExit):
        LT.read_casc2(datetime(2027, 9, 13, tzinfo=UTC))
