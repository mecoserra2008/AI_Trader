"""VRPTR shared pieces (IDEATION-25 2027-01-02d, commit d9ee6dd, programme 6 VRPTR; charter v4): constants, BTC's front-end option
states (point in time), the trailing-year tercile classes, the open-state panel with R168 and its companions, the two-class contrast
(OIEXH's frozen contrast_blocks / contrast_t, imported), the null worlds (shifted state classes, circular re-pairing, stop-geometry
random-walk price worlds, run-length-matched random gates), the gated 3-slot book, guarded writes, the RB-1 gate and the captured
appends.

Ids: D-VRPTR-P (premise, descriptive), MEC-IVTS-TRGATE (mechanical, prior 0.133: at the 4h closes of open spec A positions open
>= 24 h, mean R168 of states whose BTC front-end state S is in its trailing-year bottom tercile - mean R168 of states in the top
tercile > 0, in E2 and E3), OVL-IVTS-GATE (overlay, prior 0.03: EDGE20's 3-slot book with new entries refused while S is in its
trailing-year top tercile vs the ungated book, R per day, pooled E1-E3) and, where the premise's holdout power is below 0.5, their IP-1
later reads.

The state (ideation section 6 item 7). Day d's state time T_d = d 09:00 UTC.
  w1_d     OPTREL's D+1-expiry ATM total implied variance at d 08:00 UTC (data/research/optrel/days_BTC.parquet, O6F's estimator on the
           OPTW2 svi smiles of the option history's hour-07 trades, then the SVIX tick fits; fit known at fit_day (fit_hh + 1):00 <= d
           08:00, checked); only rows with ok and w1 > 0. The file's rv1 / rv2 are FORWARD realised variances and are never read.
  RV24_d   the trailing 24-hour realised variance of BTC at d 08:00: the sum of the 24 squared hourly log close-to-close returns of the
           stream's BTCUSDT 1h bars (bn_stream's screened Binance path) closing in (d 08:00 - 24 h, d 08:00]; all 25 closes required.
  S_d      ln(w1_d / RV24_d) (both one-day total variances; S high = options price more movement than just happened).
  arms     slope_d = ln(w1_d / (DVOL_d / 100)^2 x 1/365) with DVOL_d the last lake Deribit BTC dvol_close print known by T_d under
           DCHK19b's W view (late rows known at their write time) and no older than 3 h; vrp_d = DVOL_d - RV30_d (annualised vol points;
           RV30 from the 720 hourly returns closing by d 08:00, >= 700 required); rr_d = the lake deribit_svi BTC iv_rr25_30 row of event
           d 08:00 known by T_d under the W view (aligned with the trade: side x rr).
  class    trailing-year tercile (H-TR-22's convention): pct_d = share of the valid values over the days (d - 365, d] that are <= x_d
           (>= 180 valid days required); LOW iff pct_d < 1/3, HIGH iff pct_d > 2/3, MID otherwise, NA when x_d or the window is missing.
           Arm: era-pooled terciles (cut points from the era's own daily values).
  at 4h close t the state is day d's with T_d <= t < T_d + 24 h (d = floor((t - 9 h) / 1 day)); no carry-over across a missing day.

R168: side x (ln P_x - ln P_t) / |ln(stop / entry)| (H-CH3D-1's unit, OIEXH's r72 at 168 h): P_x = the stop if a 1h bar opening at or
after t and ending by t + 168 h touches it (the bar's open if it gapped through), else the close of the last 1h bar ending by t + 168 h;
the rule exit is ignored. Rfix168 (the fixed-horizon direction arm): the stop ignored.

Inputs are read-only: EDGE20's frozen stream (edge20.book.stream / walk), OIEXH's frozen state / R72 / contrast functions and DRVEXT's
frozen beta replica (imported), OPTREL's day file and O6F's estimator (RB-1), the lake's Deribit DVOL and SVI rows with DCHK19b's frozen
late-key table and adjust() (W view), FEEDQA's frozen DVOL input (RB-1). The irreplaceable option history (data/research/options*,
deribit_ticks) is never opened. Derived data go to data/research/vrptr/ (guarded, < 20 MB). Nothing is downloaded or deleted; no lake
write; config/, crates/, desk code, desk loops, the engine and gates are read at most. Principle 1: no LLM decision is evaluated.
"""

from __future__ import annotations

import json
import math
import os
import tempfile
from datetime import UTC, date, datetime
from pathlib import Path

import numpy as np

from ai_trader.research.edge19 import common as E19
from ai_trader.research.edge20 import common as E20
from ai_trader.research.oiexh import common as O

jsonable = E19.jsonable
sha_file = E19.sha_file
holm = E19.holm
sidak = E19.sidak
origin_text = E19.origin_text
block_ids = E20.block_ids
t_stat = E20.t_stat
ms = E20.ms
iso = E20.iso
contrast_blocks = O.contrast_blocks
contrast_t = O.contrast_t
centred = O.centred
resample_t = O.resample_t
state_idx = O.state_idx

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "data" / "research" / "vrptr"
CAP = OUT / "append"
DAYS_FILE = ROOT / "data" / "research" / "optrel" / "days_BTC.parquet"
VERSION = "vrptr.v1"
PROGRAMME = "VRPTR"
SEED = 20270226
DAY, H1, H4 = E20.DAY, E20.H1, E20.H4
CUT, BN_END = E20.CUT, E20.BN_END
ERAS = {"A2020": (ms(2020, 1, 1), ms(2021, 1, 1)), **E20.ERAS}
SEGS = ("A2020", "E1", "E2", "E3", "HO")
IS = ("E2", "E3")                               # MEC-IVTS-TRGATE's verdict eras (both); E1 and 2020 arms
OVL_IS = ("E1", "E2", "E3")                     # OVL-IVTS-GATE: pooled E1-E3 (the book starts 2021-01-01)
BLOCK_D = E20.BLOCK_D                           # 30-day state-time blocks
DRIVER = "BTCUSDT"
H_R = 168
STATE_H = 9                                     # T_d = d 09:00 UTC
RV_END_H = 8                                    # RV24 / RV30 end at d 08:00 UTC (w1's instant)
WIN_D, MIN_WIN = 365, 180
DVOL_STALE_H = 3
NA, LOW, MID, HIGH = 0, 1, 2, 3
LABELS = {NA: "n/a", LOW: "low", MID: "mid", HIGH: "high"}
VARS = ("S", "slope", "vrp", "rr")              # the registered state and its three arms
# PS-1(d), MEC: families A (the day-class series shifted by >= 90 days, centred, resampled as 30-day blocks), B (circular re-pairing,
# B 30 / 90), C (raw shifted worlds, both signs and one-sided), RW (stop-geometry random-walk price worlds: each calendar day's hourly
# bar moves of every coin sign-flipped together with probability 1/2, the stop distance kept; labels and blocks real; both signs and
# one-sided).
N_PLACEBO = 40
N_RAW = 200
N_PLACEBO_OOD = 60
N_OOD_RESAMPLED = 20
N_BOOT_PLACEBO = 250
PLACEBO_MIN_D = 90
REPAIR_B = (30, 90)
N_REPAIR_GRID = 400
# amendment A1 (premise run 1, before registration, disclosed): with 150 RW worlds in design and 40 fresh ones, 5 of 40 fresh RW
# worlds passed E3's line (12.5 % > the 10 % bound; RW t sd 1.22 in E3): the RW family's q95 was estimated too coarsely. Run 2 uses 400
# worlds in design and 100 fresh ones.
N_RW = 400
N_RW_OOD = 100
EFFECTS_MEC = (0.10, 0.20, 0.30)                # IP-1 effects on D (R168 units); pre-stated 0.20
EFFECT_MEC = 0.20
# PS-1(d), OVL: placebo gates with the real gate's on-fraction and persistence: G1 the day-class series shifted by >= 90 days (the
# gate = its HIGH days), G2 run-length-matched random gates (the real daily gate's on-runs and off-runs shuffled separately and
# re-interleaved); the widest q05 / q95 of the studentized t per cell.
N_GATE = 400
N_GATE_OOD = 100
EFFECTS_OVL = (0.01, 0.02, 0.04)                # R per day; pre-stated 0.02
EFFECT_OVL = 0.02

FAMILY = {"D-VRPTR-P": "DESKAUD", "MEC-IVTS-TRGATE": "tr_bias", "MEC-IVTS-TRGATE-L": "tr_bias",
          "OVL-IVTS-GATE": "TRISK", "OVL-IVTS-GATE-L": "TRISK"}
PRIOR = {"MEC-IVTS-TRGATE": 0.133, "MEC-IVTS-TRGATE-L": 0.133, "OVL-IVTS-GATE": 0.03, "OVL-IVTS-GATE-L": 0.03}
KIND = {"MEC-IVTS-TRGATE": "mechanical", "OVL-IVTS-GATE": "overlay"}


# ============================================================================ days and state times (pure)
def dnum(d: date) -> int:
    return (datetime(d.year, d.month, d.day, tzinfo=UTC) - datetime(1970, 1, 1, tzinfo=UTC)).days


def day_of_state(t_ms) -> np.ndarray:
    """The day d whose state covers the instant t: T_d = d 09:00 <= t < T_d + 24 h."""
    return ((np.asarray(t_ms, np.int64) - STATE_H * H1) // DAY).astype(np.int64)


def t_state(dn) -> np.ndarray:
    return np.asarray(dn, np.int64) * DAY + STATE_H * H1


def trailing_class(x: np.ndarray, win: int = WIN_D, min_n: int = MIN_WIN) -> tuple[np.ndarray, np.ndarray]:
    """x on a contiguous day grid (NaN = missing). pct_i = mean(valid x over days (i - win, i] <= x_i) with >= min_n valid values;
    class LOW iff pct < 1/3, HIGH iff pct > 2/3, MID otherwise, NA when x_i is NaN or the window is short. Returns (class, pct)."""
    x = np.asarray(x, float)
    n = len(x)
    cls = np.zeros(n, np.int8)
    pct = np.full(n, np.nan)
    for i in range(n):
        if not np.isfinite(x[i]):
            continue
        w = x[max(0, i - win + 1):i + 1]
        w = w[np.isfinite(w)]
        if len(w) < min_n:
            continue
        p = float(np.mean(w <= x[i]))
        pct[i] = p
        cls[i] = LOW if p < 1 / 3 else (HIGH if p > 2 / 3 else MID)
    return cls, pct


def pooled_class(x: np.ndarray, seg_of_day: np.ndarray) -> np.ndarray:
    """Arm: era-pooled terciles (each era's own daily cut points at 1/3 and 2/3)."""
    x = np.asarray(x, float)
    cls = np.zeros(len(x), np.int8)
    for e in np.unique(seg_of_day):
        if e == "":
            continue
        m = (seg_of_day == e) & np.isfinite(x)
        if m.sum() < 30:
            continue
        q1, q2 = np.quantile(x[m], [1 / 3, 2 / 3])
        cls[m] = np.where(x[m] <= q1, LOW, np.where(x[m] >= q2, HIGH, MID))
    return cls


def seg_of_ms(t_ms) -> np.ndarray:
    t = np.asarray(t_ms, np.int64)
    e = np.full(len(t), "", dtype=object)
    for k, (lo, hi) in ERAS.items():
        e[(t >= lo) & (t < hi)] = k
    return e


def labels_at(cls_grid: np.ndarray, d0: int, t_ms) -> np.ndarray:
    dn = day_of_state(t_ms) - d0
    ok = (dn >= 0) & (dn < len(cls_grid))
    return np.where(ok, np.asarray(cls_grid)[np.clip(dn, 0, max(len(cls_grid) - 1, 0))], NA).astype(np.int8)


def shift_grid(cls: np.ndarray, k_days: int) -> np.ndarray:
    """The day-class series rolled by k days, circular over its span (first .. last non-NA day); NA outside."""
    c = np.asarray(cls)
    out = np.zeros(len(c), c.dtype)
    ok = np.flatnonzero(c != NA)
    if len(ok) == 0:
        return out
    seg = c[ok[0]:ok[-1] + 1]
    out[ok[0]:ok[-1] + 1] = np.roll(seg, int(k_days) % len(seg))
    return out


def runs(g: np.ndarray) -> list[tuple[bool, int]]:
    g = np.asarray(g, bool)
    if len(g) == 0:
        return []
    cut = np.flatnonzero(np.diff(g.astype(np.int8))) + 1
    starts = np.r_[0, cut]
    ends = np.r_[cut, len(g)]
    return [(bool(g[a]), int(b - a)) for a, b in zip(starts, ends, strict=True)]


def runlength_gate(g: np.ndarray, rng) -> np.ndarray:
    """A random gate with the real gate's on-fraction and run-length distribution: on-run lengths and off-run lengths shuffled
    separately and re-interleaved, starting with the real first run's value."""
    rr = runs(g)
    if not rr:
        return np.zeros(0, bool)
    on = [n for v, n in rr if v]
    off = [n for v, n in rr if not v]
    on = [on[i] for i in rng.permutation(len(on))]
    off = [off[i] for i in rng.permutation(len(off))]
    out, v = [], rr[0][0]
    while on or off:
        src = on if v else off
        if src:
            out.append(np.full(src.pop(), v))
        v = not v
    return np.concatenate(out)


def verdicts(cells: dict, is_eras: tuple[str, ...]) -> dict:
    """MEC-IVTS-TRGATE (ideation): IS supports iff every IS era passes; contradicts iff every IS era contradicts; HO supports iff IS
    supports and HO passes; HO contradicts iff HO contradicts."""
    if all((cells.get(e) or {}).get("pass") for e in is_eras):
        v_is = "supports"
    elif all((cells.get(e) or {}).get("contra") for e in is_eras):
        v_is = "contradicts"
    else:
        v_is = "inconclusive"
    h = cells.get("HO") or {}
    v_ho = "supports" if (v_is == "supports" and h.get("pass")) else ("contradicts" if h.get("contra") else "inconclusive")
    return {"llm_in_sample": v_is, "clean_holdout": v_ho}


# ============================================================================ the state inputs
def load_days(path: Path = DAYS_FILE) -> dict:
    """OPTREL's rows: day number, w1 (NaN unless ok and w1 > 0), the fit's known instant (fit_day (fit_hh + 1):00) and n_strikes."""
    import polars as pl

    d = pl.read_parquet(path, columns=["day", "ok", "w1", "fit_day", "fit_hh", "n_strikes", "tau1"]).sort("day")
    dn = np.asarray([dnum(x) for x in d["day"].to_list()], np.int64)
    ok = d["ok"].fill_null(False).to_numpy()
    w1 = d["w1"].fill_null(float("nan")).to_numpy().astype(float)
    w1 = np.where(ok & np.isfinite(w1) & (w1 > 0), w1, np.nan)
    fk = np.asarray([-1 if (fd is None or fh is None) else dnum(fd) * DAY + (int(fh) + 1) * H1
                     for fd, fh in zip(d["fit_day"].to_list(), d["fit_hh"].to_list(), strict=True)], np.int64)
    return {"dn": dn, "w1": w1, "fit_known": fk, "n_strikes": d["n_strikes"].fill_null(0).to_numpy(),
            "tau1": d["tau1"].fill_null(float("nan")).to_numpy().astype(float)}


def rv_at(path: dict, t_end: np.ndarray, n: int) -> np.ndarray:
    """Sum of the n squared hourly log close-to-close returns of the 1h bars closing in (t_end - n h, t_end] (n + 1 consecutive closes
    required, else NaN)."""
    bcl = np.asarray(path["ts"], np.int64) + H1
    lc = np.log(np.asarray(path["c"], float))
    r2 = np.r_[np.nan, np.diff(lc) ** 2]
    cs = np.r_[0.0, np.cumsum(np.where(np.isfinite(r2), r2, 0.0))]
    t_end = np.asarray(t_end, np.int64)
    j = np.searchsorted(bcl, t_end, side="left")
    out = np.full(len(t_end), np.nan)
    ok = (j < len(bcl)) & (j - n >= 0)
    jj = np.where(ok, j, 0)
    ok &= bcl[jj] == t_end
    ok &= bcl[np.maximum(jj - n, 0)] == t_end - n * H1
    out[ok] = cs[jj[ok] + 1] - cs[jj[ok] - n + 1]
    return out


def read_alt_w(source: str, series_id: str, entity: str = "BTC", as_of: datetime | None = None) -> tuple[dict, dict]:
    """A lake alt series under DCHK19b's W view (dchk19b.wrap.adjust, frozen, with its late-key table): event_ms, known_ms, value
    sorted by known_ms; plus the B-view frame's row counts for RB-1."""
    import polars as pl

    from ai_trader.research.dchk19b import wrap as W
    from ai_trader.storage.lake import Lake

    as_of = as_of or datetime.now(UTC)
    lk = Lake()
    lk.con.execute("SET threads = 1")
    lk.con.execute("SET memory_limit = '512MB'")
    df = lk.read_asof("alt_series", as_of, filters={"source": source, "series_id": series_id, "entity": entity})
    late = W.load_late()["alt_series"]
    cnt: dict = __import__("collections").defaultdict(int)
    wv = W.adjust(df, "alt_series", as_of, "W", late, None, cnt)
    wv = wv.drop_nulls("value").sort(["known_ts", "event_ts"])
    tz = pl.Datetime("ms", "UTC")
    out = {"event_ms": wv["event_ts"].cast(tz).cast(pl.Int64).to_numpy(), "known_ms": wv["known_ts"].cast(tz).cast(pl.Int64).to_numpy(),
           "value": wv["value"].to_numpy().astype(float)}
    lm = late.filter((pl.col("source") == source) & (pl.col("series_id") == series_id) & (pl.col("entity") == entity))
    info = {"rows_B": int(df.height), "rows_W": int(wv.height), "late_keys": int(lm.height), "adjust_counts": dict(cnt),
            "first_event": iso(int(out["event_ms"].min())) if len(out["event_ms"]) else None,
            "last_event": iso(int(out["event_ms"].max())) if len(out["event_ms"]) else None}
    return out, info


def asof_value(fr: dict, t: np.ndarray, max_age_ms: int | None = None, same_event: np.ndarray | None = None) -> np.ndarray:
    """The value of the last row with known_ms <= t (ties: the latest event); NaN when none, older than max_age_ms by event time, or
    (same_event given) its event_ms differs from same_event."""
    kn, ev, v = fr["known_ms"], fr["event_ms"], fr["value"]
    t = np.asarray(t, np.int64)
    if len(kn) == 0:
        return np.full(len(t), np.nan)
    j = np.searchsorted(kn, t, side="right") - 1
    ok = j >= 0
    jj = np.maximum(j, 0)
    # the latest EVENT among rows known by t (rows are sorted by known, a late row may carry an older event)
    runmax = np.maximum.accumulate(ev)
    best = np.where(ok, runmax[jj], -1)
    idx = np.full(len(t), -1)
    pos = {int(e): i for i, e in enumerate(ev)}
    for k in np.flatnonzero(ok):
        idx[k] = pos.get(int(best[k]), -1)
    out = np.where(idx >= 0, v[np.maximum(idx, 0)], np.nan)
    if max_age_ms is not None:
        out = np.where(ok & (t - best <= max_age_ms), out, np.nan)
    if same_event is not None:
        out = np.where(best == np.asarray(same_event, np.int64), out, np.nan)
    return out


def build_states(st: dict, days: dict | None = None, dvol: dict | None = None, rr: dict | None = None) -> dict:
    """The daily state table on a contiguous day grid from the first OPTREL row to the last: w1, RV24, S, DVOL, slope, RV30, vrp, rr,
    the fit-time check, trailing classes and pct for each variable, and the era-pooled class arm for S."""
    days = days or load_days()
    d0, d1 = int(days["dn"].min()), int(days["dn"].max())
    grid = np.arange(d0, d1 + 1, dtype=np.int64)
    n = len(grid)
    w1 = np.full(n, np.nan)
    fk = np.full(n, -1, np.int64)
    w1[days["dn"] - d0] = days["w1"]
    fk[days["dn"] - d0] = days["fit_known"]
    t_rv = grid * DAY + RV_END_H * H1
    Ts = t_state(grid)
    path = st["data"][DRIVER]["path"]
    rv24 = rv_at(path, t_rv, 24)
    rv720 = rv_at(path, t_rv, 720)
    # >= 700 of 720 returns: accept a short gap by summing the available ones in the window
    bcl = np.asarray(path["ts"], np.int64) + H1
    lc = np.log(np.asarray(path["c"], float))
    rv30 = np.full(n, np.nan)
    for i in range(n):
        if np.isfinite(rv720[i]):
            rv30[i] = math.sqrt(rv720[i] * 365 / 30) * 100
            continue
        a, b = np.searchsorted(bcl, t_rv[i] - 720 * H1, side="right"), np.searchsorted(bcl, t_rv[i], side="right")
        if b - a >= 701 and b > 0 and bcl[b - 1] == t_rv[i]:
            seg = bcl[a:b]
            r = np.diff(lc[a:b])
            r = r[np.diff(seg) == H1]
            if len(r) >= 700:
                rv30[i] = math.sqrt(float(np.sum(r ** 2)) * (720 / len(r)) * 365 / 30) * 100
    pit_fit = (fk >= 0) & (fk <= grid * DAY + RV_END_H * H1)
    w1_pit = np.where(pit_fit, w1, np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        S = np.where(np.isfinite(w1_pit) & (rv24 > 0), np.log(w1_pit / rv24), np.nan)
    out = {"d0": d0, "grid": grid, "w1": w1, "w1_pit": w1_pit, "fit_known": fk, "pit_fit": pit_fit, "rv24": rv24, "rv30": rv30, "S": S}
    dv = asof_value(dvol, Ts, max_age_ms=DVOL_STALE_H * H1) if dvol is not None else np.full(n, np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        out["dvol"] = dv
        out["slope"] = np.where(np.isfinite(w1_pit) & (dv > 0), np.log(w1_pit / ((dv / 100) ** 2 / 365)), np.nan)
        out["vrp"] = dv - rv30
    out["rr"] = asof_value(rr, Ts, same_event=grid * DAY + 8 * H1) if rr is not None else np.full(n, np.nan)
    seg_day = seg_of_ms(Ts)
    out["seg"] = seg_day
    for v in VARS:
        c, p = trailing_class(out[v])
        out[f"cls_{v}"], out[f"pct_{v}"] = c, p
    out["cls_S_pooled"] = pooled_class(out["S"], seg_day)
    return out


# ============================================================================ the panel
def r_h(tr: dict, d: dict, idx: np.ndarray, btc_path: dict | None, H: int = H_R) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(R_H, Rfix_H, dlnB) at the 4h closes idx: R_H as oiexh.common.r72 with horizon H (equal to it at H = 72, checked); Rfix_H the
    stop ignored (the close of the last 1h bar ending by t + H); dlnB BTC's log change from t to the end of the bar that set P_x (NaN
    when BTC lacks a bar closing at either instant, or btc_path is None)."""
    p = d["path"]
    ts = np.asarray(p["ts"], np.int64)
    end = ts + H1
    lo_, hi_, op, cl = (np.asarray(p[k], float) for k in ("l", "h", "o", "c"))
    side, e, st = int(tr["side"]), float(tr["entry"]), float(tr["stop"])
    den = abs(math.log(st / e))
    cm = np.asarray(d["close_ms"], np.int64)
    px = np.asarray(d["close"], float)
    if btc_path is not None:
        bcl = np.asarray(btc_path["ts"], np.int64) + H1
        bc = np.asarray(btc_path["c"], float)
    out = np.full(len(idx), np.nan)
    fix = np.full(len(idx), np.nan)
    dlb = np.full(len(idx), np.nan)
    last_end = int(end[-1]) if len(end) else -1
    for k, i in enumerate(np.asarray(idx, np.int64)):
        t = int(cm[i])
        t2 = t + H * H1
        if last_end < t2:
            continue
        i0 = int(np.searchsorted(ts, t, side="left"))
        i1 = int(np.searchsorted(end, t2, side="right"))
        if i1 <= i0:
            continue
        lp = math.log(float(px[i]))
        fix[k] = side * (math.log(float(cl[i1 - 1])) - lp) / den
        hit = np.flatnonzero(lo_[i0:i1] <= st) if side > 0 else np.flatnonzero(hi_[i0:i1] >= st)
        if len(hit):
            j = i0 + int(hit[0])
            gap = (side > 0 and op[j] < st) or (side < 0 and op[j] > st)
            x = float(op[j]) if gap else st
        else:
            j = i1 - 1
            x = float(cl[j])
        out[k] = side * (math.log(x) - lp) / den
        if btc_path is not None:
            b0 = int(np.searchsorted(bcl, t, side="left"))
            b1 = int(np.searchsorted(bcl, int(end[j]), side="left"))
            if b0 < len(bcl) and b1 < len(bcl) and bcl[b0] == t and bcl[b1] == end[j]:
                dlb[k] = math.log(float(bc[b1]) / float(bc[b0]))
    return out, fix, dlb


def panel(st: dict, trades: list[dict], end_ms: int = BN_END, with_beta: bool = True, with_r72: bool = False) -> dict:
    """One row per (trade, 4h close) state of every stream trade (oiexh.common.state_idx: >= 24 h after entry, before the own exit):
    trade, sym, t, side, R (R168), Rfix, dlnB, beta (DRVEXT's frozen replica of the card's 30-day 1h beta on BTC; NaN for BTC), den,
    dist (side x (ln P_t - ln stop): the stop distance in log units), idx; R72 (oiexh r72 replica) when with_r72."""
    from ai_trader.research.drvext import common as DV

    btc_path = st["data"][DRIVER]["path"]
    keys = ("trade", "sym", "t", "side", "R", "Rfix", "dlnB", "beta", "den", "dist", "idx", "R72")
    cols = {k: [] for k in keys}
    syms = st["symbols"]
    Js: dict = {}
    for n, tr in enumerate(trades):
        s = tr["symbol"]
        d = st["data"][s]
        ix = state_idx(tr, d, end_ms)
        if len(ix) == 0:
            continue
        t = np.asarray(d["close_ms"], np.int64)[ix]
        side = int(tr["side"])
        den = abs(math.log(float(tr["stop"]) / float(tr["entry"])))
        r, fx, dl = r_h(tr, d, ix, btc_path, H_R)
        cols["trade"].append(np.full(len(ix), n))
        cols["sym"].append(np.full(len(ix), syms.index(s)))
        cols["t"].append(t)
        cols["side"].append(np.full(len(ix), side))
        cols["R"].append(r)
        cols["Rfix"].append(fx)
        cols["dlnB"].append(dl)
        cols["den"].append(np.full(len(ix), den))
        cols["dist"].append(side * (np.log(np.asarray(d["close"], float)[ix]) - math.log(float(tr["stop"]))))
        cols["idx"].append(ix)
        if with_beta and s != DRIVER:
            if s not in Js:
                Js[s] = DV.joined(d["path"], btc_path)
            cols["beta"].append(DV.beta_at(Js[s], t))
        else:
            cols["beta"].append(np.full(len(ix), np.nan))
        cols["R72"].append(r_h(tr, d, ix, None, 72)[0] if with_r72 else np.full(len(ix), np.nan))
    out = {k: (np.concatenate(v) if v else np.zeros(0)) for k, v in cols.items()}
    for k in ("trade", "sym", "t", "side", "idx"):
        out[k] = out[k].astype(np.int64)
    out["seg"] = seg_of_ms(out["t"])
    return out


def hedged(P: dict) -> np.ndarray:
    """BTC-hedged R168 (arm, SPECLIQ's lesson): R - beta x side x dlnB / den; NaN for BTC's own states and where beta or dlnB is NaN."""
    return P["R"] - P["beta"] * P["side"] * P["dlnB"] / P["den"]


def seg_blocks(t: np.ndarray, e: str) -> tuple[np.ndarray, int]:
    lo, _ = ERAS[e]
    blk = block_ids(t, lo)
    _, inv = np.unique(blk, return_inverse=True)
    return inv, int(inv.max() + 1) if len(inv) else 0


def contrast(blk: np.ndarray, lab: np.ndarray, y: np.ndarray, G: int, a: int = LOW, b: int = HIGH) -> tuple[float, float]:
    D, t = contrast_t(*contrast_blocks(blk, lab, y, G, a, b))
    return float(D[0]), float(t[0])


def aligned(lab_rr: np.ndarray, side: np.ndarray) -> np.ndarray:
    """The 25d RR class aligned with the trade: HIGH (calls rich in the trade's direction) = long & RR HIGH or short & RR LOW; LOW the
    mirror; MID and NA kept."""
    lab = np.asarray(lab_rr)
    sd = np.asarray(side)
    out = lab.copy()
    out[(sd < 0) & (lab == HIGH)] = LOW
    out[(sd < 0) & (lab == LOW)] = HIGH
    return out


# ============================================================================ nulls
def repair_worlds(t: np.ndarray, lab: np.ndarray, y: np.ndarray, blk: np.ndarray, G: int, B_days: float, delta: float = 0.0) -> tuple[np.ndarray, int]:
    """TSTOPX-style circular re-pairing of y (in time order) against the real labels (DRVEXT's / OIEXH's construction, LOW vs HIGH);
    t of every admissible shift on a grid (>= 95 % of re-paired states >= B days apart); delta added to LOW states' y (power)."""
    o = np.argsort(t, kind="stable")
    tt, ll, yy, bb = t[o], lab[o], y[o], blk[o]
    n = len(tt)
    if n < 10:
        return np.zeros(0), 0
    grid = np.unique(np.linspace(1, n - 1, min(N_REPAIR_GRID, n - 1)).astype(int))
    out = []
    for m in grid:
        sep = np.abs(np.roll(tt, -m) - tt) >= B_days * DAY
        if sep.mean() < 0.95:
            continue
        yk = np.roll(yy, -m) + delta * (ll == LOW)
        out.append(float(contrast_t(*contrast_blocks(bb, ll, yk, G, LOW, HIGH))[1][0]))
    return np.asarray(out), len(out)


def rw_prep(st: dict, P: dict) -> dict:
    """Per symbol: the states with a finite R168, their 1h bar index at t, and the path's bar moves relative to the previous close."""
    out = {}
    for k, s in enumerate(st["symbols"]):
        m = np.flatnonzero((P["sym"] == k) & np.isfinite(P["R"]))
        if len(m) == 0:
            continue
        p = st["data"][s]["path"]
        ts = np.asarray(p["ts"], np.int64)
        lo_, lh, ll, lc = (np.log(np.asarray(p[x], float)) for x in ("o", "h", "l", "c"))
        prev = np.r_[lc[0], lc[:-1]]
        it = np.searchsorted(ts + H1, P["t"][m], side="left")
        good = (it < len(ts)) & (ts[np.minimum(it, len(ts) - 1)] + H1 == P["t"][m]) & (it + H_R < len(ts))
        out[s] = {"m": m[good], "it": it[good], "ro": lo_ - prev, "rh": lh - prev, "rl": ll - prev, "rc": lc - prev, "day": ts // DAY,
                  "side": P["side"][m[good]].astype(float), "dist": P["dist"][m[good]], "den": P["den"][m[good]]}
    return out


def rw_world(prep: dict, n: int, sign_of_day, chunk: int = 4000) -> np.ndarray:
    """R168 of every prepared state in one random-walk world: each calendar day's hourly bar moves (open, high, low, close relative to
    the previous close) multiplied by that day's common sign (a flip maps high <-> low), so every coin keeps its volatility path, gaps
    and the cross-coin co-movement within the day while direction across days is random; the stop kept at the real log distance from
    the state's close; stop on 1h bars, the bar's open when it gapped through, else the close 168 bars on."""
    R = np.full(n, np.nan)
    ar = np.arange(1, H_R + 1)
    for q in prep.values():
        sg = sign_of_day(q["day"])
        rc = sg * q["rc"]
        ro = sg * q["ro"]
        rh = np.where(sg > 0, q["rh"], -q["rl"])
        rl = np.where(sg > 0, q["rl"], -q["rh"])
        Lc = np.cumsum(rc)
        Lp = Lc - rc
        Lh, Ll, Lo = Lp + rh, Lp + rl, Lp + ro
        for a in range(0, len(q["it"]), chunk):
            it = q["it"][a:a + chunk]
            side, dist, den = q["side"][a:a + chunk], q["dist"][a:a + chunk], q["den"][a:a + chunk]
            L0 = Lc[it]
            stop = L0 - side * dist
            rows = it[:, None] + ar[None, :]
            hit = np.where(side[:, None] > 0, Ll[rows] <= stop[:, None], Lh[rows] >= stop[:, None])
            anyh = hit.any(1)
            j = np.argmax(hit, 1)
            oj = Lo[rows[np.arange(len(it)), j]]
            gap = np.where(side > 0, oj < stop, oj > stop)
            x = np.where(anyh, np.where(gap, oj, stop), Lc[it + H_R])
            R[q["m"][a:a + chunk]] = side * (x - L0) / den
    return R


# ============================================================================ the gated book
def book_setup(st: dict, closed: list[dict], opened: list[dict]) -> dict:
    """EDGE20's 3-slot book inputs: candidates from 2021-01-01 in first-come order (UNIVERSE_L ties), the live sector-label same-bet
    clause with btc_beta (edge20.book.Classes on redata.sect.effective_labels), origins."""
    from ai_trader.agent import trend_sleeves as TS
    from ai_trader.research.edge20 import book as B
    from ai_trader.research.redata import sect as RS

    K = B.Classes(st["symbols"], RS.effective_labels())
    cd = B.candidates(closed, opened, list(TS.UNIVERSE_L))
    return {"cd": cd, "oidx": K.origin_index(cd["entry_ms"]), "table": K.table("sector")}


def run_gated(bk: dict, refuse: np.ndarray) -> np.ndarray:
    """Admitted mask of the book when the candidates in `refuse` are refused before the slot / clause check (they never take a slot)."""
    from ai_trader.research.edge20 import book as B

    cd = bk["cd"]
    keep = ~np.asarray(refuse, bool)
    sub = {"sym": [s for s, k in zip(cd["sym"], keep, strict=True) if k], "entry_ms": cd["entry_ms"][keep], "exit_ms": cd["exit_ms"][keep]}
    a = B.run_book(sub, bk["oidx"][keep], bk["table"])["admitted"]
    out = np.zeros(len(keep), bool)
    out[keep] = a
    return out


def gate_cells(bk: dict, adm0: np.ndarray, adm1: np.ndarray, segs=("E1", "E2", "E3", "HO"), pooled=OVL_IS) -> dict:
    """Per era D = S_1 - S_0 (net R per day of admitted closed trades, by entry; every 30-day block of the era) and t (CR1 over the
    blocks, edge20.common.t_stat); 'IS' pools the blocks of the pooled eras."""
    from ai_trader.research.edge20 import book as B

    cd = bk["cd"]
    out, dd, ww = {}, [], []
    for e in segs:
        ev = B.era_block_vec(cd, adm0, adm1, e)
        D, t = t_stat(ev["d_all"], ev["w_all"])
        out[e] = {"D": float(D[0]), "t": float(t[0]), "S0": ev["S0"], "S1": ev["S1"], "n0": ev["n0"], "n1": ev["n1"], "d": ev["d_all"], "w": ev["w_all"]}
        if e in pooled:
            dd.append(ev["d_all"])
            ww.append(ev["w_all"])
    d, w = np.concatenate(dd), np.concatenate(ww)
    D, t = t_stat(d, w)
    out["IS"] = {"D": float(D[0]), "t": float(t[0]), "S0": float(sum(out[e]["S0"] * out[e]["w"].sum() for e in pooled) / w.sum()),
                 "S1": float(sum(out[e]["S1"] * out[e]["w"].sum() for e in pooled) / w.sum()),
                 "n0": int(sum(out[e]["n0"] for e in pooled)), "n1": int(sum(out[e]["n1"] for e in pooled)), "d": d, "w": w}
    return out


# ============================================================================ IO, gate
def guard(p: Path) -> Path:
    s = str(Path(p).resolve()).replace("\\", "/")
    if "/data/research/vrptr" not in s or "/data/research/options" in s or "/data/lake" in s:
        raise PermissionError(f"refusing to write {p} (outputs go to data/research/vrptr/)")
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    return Path(p)


def save(name: str, obj) -> Path:
    p = guard(OUT / name)
    p.write_text(json.dumps(jsonable(obj), indent=1, default=str), encoding="utf-8", newline="\n")
    return p


def load(name: str):
    return json.loads((OUT / name).read_text(encoding="utf-8"))


def log(*a) -> None:
    print(datetime.now(UTC).strftime("%H:%M:%S"), *a, flush=True)


def gate() -> dict:
    """RB-1: refuse to run a test before premise.json exists with every check passed and the input files unchanged."""
    p = OUT / "premise.json"
    if not p.is_file():
        raise SystemExit("VRPTR: premise.json missing (run the premise D-VRPTR-P first; RB-1)")
    pr = json.loads(p.read_text(encoding="utf-8"))
    if not pr.get("all_pass"):
        raise SystemExit(f"VRPTR: premise checks did not pass (RB-1): {[k for k, v in pr.get('checks', {}).items() if not v]}")
    for rel, h in (pr.get("sha256") or {}).items():
        if sha_file(ROOT / rel) != h:
            raise SystemExit(f"VRPTR: input {rel} changed since the premise (RB-1)")
    return pr


# ============================================================================ origin's registry and captured appends
def origin_registry(rev: str = "origin/main") -> dict:
    import yaml

    return yaml.safe_load(origin_text("research/hypotheses.yaml", rev)).get("hypotheses", {})


def _append(name: str, b: bytes) -> None:
    with guard(CAP / name).open("ab") as g:
        g.write(b.replace(b"\r\n", b"\n"))


def diary(kind: str, title: str, body: str, hyps=(), tags=("VRPTR",)) -> dict:
    """ai_trader.research.diary.entry, then only this entry's block and index line are captured (LF) for the commit on origin's blob."""
    from ai_trader.core.time import now
    from ai_trader.research import diary as D

    d = ROOT / "research" / "diary"
    md = d / f"{now():%Y-%m-%d}.md"
    ix = d / "index.jsonl"
    s_md = md.stat().st_size if md.exists() else 0
    s_ix = ix.stat().st_size if ix.exists() else 0
    row = D.entry(kind, title, body, tags=list(tags), hypotheses=list(hyps))
    md = d / f"{datetime.fromisoformat(row['ts']):%Y-%m-%d}.md"
    with md.open("rb") as f:
        f.seek(s_md if md.name == f"{now():%Y-%m-%d}.md" else 0)
        b_md = f.read()
    with ix.open("rb") as f:
        f.seek(s_ix)
        b_ix = f.read()
    head = f"## {row['ts'][11:16]} UTC [{kind}] {title}".encode()
    i = b_md.find(head)
    if i < 0:
        raise RuntimeError("diary capture: own entry not found; stop and rebuild by hand")
    j = b_md.find(b"\n## ", i + 1)
    blk = b_md[i:] if j < 0 else b_md[i:j + 1]
    lines = [ln for ln in b_ix.splitlines(keepends=True) if json.loads(ln).get("ts") == row["ts"] and json.loads(ln).get("title") == title]
    if len(lines) != 1:
        raise RuntimeError("diary capture: own index line not found exactly once; stop and rebuild by hand")
    _append(f"{md.name}.append", blk)
    _append("index.jsonl.append", lines[0])
    return row


def record(hid: str, segment: str, verdict: str, metrics: dict, note: str, data: str = "", registry: dict | None = None) -> dict:
    """hypotheses.record with the registry patched in memory to origin's; the exact line it wrote is captured."""
    from ai_trader.research import hypotheses as H

    m = jsonable(metrics)
    m.setdefault("tier3a", False)
    m.setdefault("programme", PROGRAMME)
    m.setdefault("version", VERSION)
    reg = registry if registry is not None else origin_registry()
    old = H.registry
    H.registry = lambda: reg
    try:
        row = H.record(hid, segment, verdict, m, note=note, data=data)
    finally:
        H.registry = old
    _append("results.append", (json.dumps(row, default=float) + "\n").encode("utf-8"))
    return row


def ledger_root() -> Path:
    root = Path(os.environ.get("VRPTR_LEDGER_ROOT") or (Path(tempfile.gettempdir()) / "vrptr_ledger_root"))
    for rel in ("research/hypotheses.yaml", "research/hypotheses_results.jsonl", "research/ledger/trials.yaml",
                "research/ledger/forward_reads.yaml"):
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(origin_text(rel), encoding="utf-8", newline="\n")
    return root


def n_trials(family: str, as_of: str = "2027-01-02") -> int:
    from ai_trader.research import ledger as L

    return L.n_trials(family, as_of=as_of, root=ledger_root())


def ledger_family(label: str) -> str:
    from ai_trader.research import ledger as L

    return L.family_of(label, root=ledger_root())
