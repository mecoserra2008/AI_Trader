"""XSFUT IP-1 later reads (frozen at the premise commit): MEC-FUT-XS121-CLS-L, DIR-FUT-XSSLV-L, OVL-V11-XSTILT-L.

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.xsfut.later [as_of]

Data: V11's official 46 markets from the trendsr.forward producer's merged cache (trendhs.panel.inputs('forward') via
v11hrp.later.setup_forward; yfinance revisions kept, disclosed); the frozen fast engine with an all-ones mask; the V11SIG panel rebuilt
on that data by v11sig.common.build_panel (frozen) and FUTHZ's weekly panel (frozen). Window: calendar 2027 (weekly rows whose
target week ends in [2027-01-04, 2027-12-31]; daily sessions in the same span for the tilt). Lines recomputed on the window with the
parents' families. Refuses before 2028-01-15. DATA-FAILED (inconclusive) if the merged panel ends before 2027-12-24 or the window
holds fewer than 40 weeks. Nothing is downloaded here.

  * MEC-FUT-XS121-CLS-L: the within-class 12-1 rank slope (week x class FE) on the window; lines = widest q05 / q95 over 200
    own-series shift, 200 sign-flip (13-week blocks), 200 within-class permutation and 200 planted (centred) worlds and the window's
    week-block and class-stratified market-block bootstraps (1,000 each, centred); supports iff b > hi; contradicts iff b < lo.
  * DIR-FUT-XSSLV-L: the sleeve's net weekly Sharpe on the window vs 200 shifted-level and 200 block-permuted-label worlds and the
    window's centred week-block bootstrap (2,000), the fixed families raw and centred, at the premise's registered quantiles;
    supports iff S > 0 and S > hi; contradicts iff S < lo.
  * OVL-V11-XSTILT-L: D = net Sharpe(XS share 0.75) - net Sharpe(V11) on the window's sessions vs 30 random-reweight worlds (XS share 0.50 +- 0.25, raw), 30 turnover-matched ones
    (0.75 +- 0.25, centred) and
    the pair's centred stationary bootstrap (mean block 65 sessions, 2,000); supports iff D > hi; contradicts iff D < lo.
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from ai_trader.research.v11u import fastv11 as F

from . import common as C
from . import premise as PR

W0 = pd.Timestamp("2027-01-04")
W1 = pd.Timestamp("2027-12-31")
NEED_END = pd.Timestamp("2027-12-24")
READ_FROM = pd.Timestamp("2028-01-15")
MIN_WEEKS = 40


def read(as_of: str | None = None) -> dict:
    as_of = pd.Timestamp(as_of or pd.Timestamp.now("UTC").tz_localize(None).normalize())
    if as_of < READ_FROM:
        raise SystemExit(f"XSFUT-L: refuses before {READ_FROM.date()}")
    from ai_trader.research.v11hrp import later as LT
    from ai_trader.research.v11sig import common as VS

    pre, M = LT.setup_forward()
    SIG = F.signals(pre, M)
    V = VS.build_panel(pre, M, SIG, with_features=False)
    P = C.panel(pre, V=V)
    e = pd.DatetimeIndex(P["e"])
    rows = np.asarray((e >= W0) & (e <= W1))
    if pre.dates[-1] < NEED_END or rows.sum() < MIN_WEEKS:
        out = {"verdict": "inconclusive", "data_failed": True, "panel_end": str(pre.dates[-1].date())}
        C.save("later.json", out)
        return out
    rng = np.random.default_rng(C.SEED + 2027)
    grp = P["cls"]
    X = C.ranks(P["L121"], P["live"], grp)
    Y = P["Y"]
    W = len(P["d"])
    out = {"as_of": str(as_of.date()), "panel_end": str(pre.dates[-1].date()), "weeks": int(rows.sum())}
    # MEC-FUT-XS121-CLS-L
    b = C.fe_b(X, Y, rows, grp)
    beta = C.load("premise_nulls.json")["planted_beta_rank"]
    sh = [C.fe_b(C.shifted_ranks(P["L121"], P["live"], grp, int(s)), Y, rows, grp) for s in rng.integers(C.MIN_SHIFT_W, W - C.MIN_SHIFT_W, 200)]
    Sg = C.block_signs(W, 200, rng)
    fl = [C.fe_b(X * Sg[j][:, None], Y, rows, grp) for j in range(200)]
    pm = [C.fe_b(C.perm_within(X, grp, rng), Y, rows, grp) for _ in range(200)]
    nl = W - C.live_start(Y)
    pl = [C.fe_b(X, C.planted_Y(X, Y, int(s), beta), rows, grp) for s in rng.integers(C.MIN_SHIFT_W, nl - C.MIN_SHIFT_W, 200)]
    fams = {"shift": sh, "flip": fl, "perm": pm, "planted": pl, "wboot": C.week_boot(X, Y, rows, grp, 1000, rng),
            "mboot": C.market_boot(X, Y, rows, grp, 1000, rng)}
    lo, hi, _ = C.lines_from(fams, {"planted", "wboot", "mboot"})
    out["MEC-FUT-XS121-CLS-L"] = {"verdict": "supports" if b > hi else ("contradicts" if b < lo else "inconclusive"), "b": b, "lo": lo, "hi": hi}
    # DIR-FUT-XSSLV-L
    ann = P["SD"] * 16.0
    wmask = lambda s: s[(s.index >= W0) & (s.index <= W1)].dropna()
    book = lambda Lv: C.xs_book(P, C.sleeve_weights(Lv, P["live"], grp, ann))["net"]
    net = wmask(book(P["L121"]))
    S = C.sharpe_w(net.to_numpy())
    shw = [C.sharpe_w(wmask(book(np.roll(P["L121"], int(s), axis=0))).to_numpy()) for s in rng.integers(C.MIN_SHIFT_W, W - C.MIN_SHIFT_W, 200)]
    bpw = [C.sharpe_w(wmask(book(C.block_perm_level(P["L121"], grp, rng))).to_numpy()) for _ in range(200)]
    bt = C.boot_sharpe_centred(net.to_numpy(), C.N_BOOT, rng)
    qs = tuple(C.load("premise.json")["sleeve"]["registered_q"])
    lo, hi = PR.lines_q({"shift": shw, "shift_c": shw, "bperm": bpw, "bperm_c": bpw, "boot": bt}, {"shift_c", "bperm_c", "boot"}, qs)
    out["DIR-FUT-XSSLV-L"] = {"verdict": "supports" if (S > 0 and S > hi) else ("contradicts" if S < lo else "inconclusive"),
                              "sharpe": S, "lo": lo, "hi": hi}
    # OVL-V11-XSTILT-L
    off = F.simulate(pre, M, SIGNAL=SIG)["net"]

    def win_d(x):
        j = pd.concat({"t": x, "v": off}, axis=1).dropna()
        j = j[(j.index >= W0) & (j.index <= W1)]
        return j, C.sharpe_d(j["t"]) - C.sharpe_d(j["v"])

    j, D = win_d(C.tilt_stream(pre, M, C.XS_TILT))
    K = len(pre.names)
    rw = [win_d(C.tilt_stream(pre, M, 0.5 + C.RW_DELTA * rng.choice([-1.0, 1.0], size=K)))[1] for _ in range(30)]
    rw75 = [win_d(C.tilt_stream(pre, M, 0.75 + C.RW_DELTA * rng.choice([-1.0, 1.0], size=K)))[1] for _ in range(30)]
    a = j.to_numpy()
    idx = C.sb_index(len(a), C.N_BOOT, 65.0, rng)
    bs = np.array([C.sharpe_d(a[i][:, 0]) - C.sharpe_d(a[i][:, 1]) for i in idx]) - D
    lo, hi, _ = C.lines_from({"rw": rw, "rw75_c": rw75, "boot": bs}, {"rw75_c", "boot"})
    out["OVL-V11-XSTILT-L"] = {"verdict": "supports" if D > hi else ("contradicts" if D < lo else "inconclusive"), "D": D, "lo": lo, "hi": hi}
    C.save("later.json", out)
    return out


if __name__ == "__main__":
    print(read(sys.argv[1] if len(sys.argv) > 1 else None))
