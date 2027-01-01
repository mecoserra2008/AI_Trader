"""TSTOPX offline tests: l - w, the circular-shift rank worlds, the conditional stop, time-stop exit times, hours with every slot
full, the block vector and the planted recycling stream (synthetic data only)."""

from __future__ import annotations

import numpy as np

from ai_trader.research.tstopx import common as C
from ai_trader.research.tstopx import premise as P

H = C.H1
D0 = C.ms(2023, 1, 1)


def test_lw():
    u = np.array([1, 1, 0, 1, 0, 0], bool)
    win = np.array([0, 0, 0, 1, 1, 1], bool)
    assert abs(C.lw(u, win) - (2 / 3 - 1 / 3)) < 1e-12
    assert C.lw(u, np.ones(6, bool)) is None


def test_admissible_shifts_and_null_centred():
    rng = np.random.default_rng(0)
    day = np.sort(rng.integers(0, 400, 300))
    ks, b = C.admissible_shifts(day, 30)
    assert b == 30 and len(ks) > 100
    assert C.admissible_shifts(np.array([0, 1, 2, 3]), 90)[1] == 1      # span 4 -> B capped at span // 4 = 1
    win = rng.random(300) < 0.35
    z = C.shift_null(win, lambda r: r.random(300), day, 30, 0.5, 400, rng)
    assert abs(np.mean(z["stats"])) < 0.02 and z["n_shifts"] == len(ks)
    alt = C.shift_null(win, lambda r: r.random(300), day, 30, (0.65, 0.35), 400, rng)
    assert abs(np.mean(alt["stats"]) - 0.30) < 0.03


def test_mec_cell_rule():
    nulls = [np.linspace(-0.2, 0.2, 101)]
    thr = {"hi": 0.1, "lo": -0.1}
    assert C.mec_cell(0.15, thr, nulls)["pass"] is False                # above hi but below the 0.20 floor
    c = C.mec_cell(0.25, thr, nulls)
    assert c["pass"] and not c["contra"] and c["p_hi"] < 0.02
    assert C.mec_cell(-0.15, thr, nulls)["contra"]
    assert C.mec_cell(None, thr, nulls)["pass"] is False


def test_cond_r():
    assert C.cond_r(2.0, -0.3, True) == -0.3
    assert C.cond_r(2.0, 0.3, True) == 2.0
    assert C.cond_r(-1.0, -0.3, False) == -1.0
    assert C.cond_r(2.0, -0.3, True, cut=-0.5) == 2.0


def test_exit_times():
    ts = np.arange(D0, D0 + 400 * H, H, dtype=np.int64)             # 1h bar opens
    paths = {"X": {"ts": ts}}
    tr = [{"symbol": "X", "entry_ms": D0 + 4 * H, "exit_ms": D0 + 200 * H},   # fires: 4h close at entry + 72 h
          {"symbol": "X", "entry_ms": D0 + 4 * H, "exit_ms": D0 + 40 * H},    # own exit first
          {"symbol": "X", "entry_ms": D0 + 8 * H, "exit_ms": None}]           # open at the end: fires
    ex = C.exit_times(paths, tr, 72.0)
    assert ex.tolist() == [D0 + 76 * H, D0 + 40 * H, D0 + 80 * H]
    exc = C.exit_times(paths, tr, 72.0, cond={0: False, 2: True})
    assert exc[0] == D0 + 200 * H and exc[2] == D0 + 80 * H
    assert C.exit_times(paths, tr, None)[2] == np.iinfo(np.int64).max


def test_hours_full_and_block_vec():
    e = np.array([D0, D0, D0, D0 + 10 * H], np.int64)
    x = np.array([D0 + 5 * H, D0 + 20 * H, D0 + 20 * H, D0 + 30 * H], np.int64)
    adm = np.ones(4, bool)
    hf = C.hours_full(e, x, adm, D0, D0 + 40 * H)
    assert abs(hf["share_full"] - 15 / 40) < 1e-12                    # hours 0-4 and 10-19
    ent = np.array([D0 + C.DAY, D0 + 40 * C.DAY], np.int64)
    R0, R1 = np.array([1.0, 2.0]), np.array([0.5, np.nan])
    seg = "E2"
    v = C.block_vec(ent, R0, np.ones(2, bool), R1, np.ones(2, bool), seg)
    assert v["d"][0] == -0.5 and v["d"][1] == -2.0 and v["n1"] == 1 and abs(v["w"].sum() - v["days"]) < 1e-9


def test_planted_recycling():
    assert P.planted_recycling()["ok"]
