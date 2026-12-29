"""MARKSTOP units: per coin, the synthetic stop positions and crossing units every MARKSTOP id is computed on.

Data completeness (premise finding): the flow_3s archive has collector outages on 28 of 50 days (laptop sleep), so a 3 s
path cannot decide by itself whether last crossed a level. The design therefore uses each source only where it is complete:
- WHETHER and in WHICH HOUR last crosses: lake 1h last klines (complete; an hour bar's low / high is the exact trade extreme);
- WHERE inside that hour, and the last-price fills: the 3 s extract, used only when it has no missing row from the start of
  the crossing hour to the located crossing candle ('located'); otherwise the unit is excluded ('last_unlocated'), and if
  the 3 s data hold no crossing in that hour at all ('last_missed': an outage or a print the collector did not see);
- WHETHER and in WHICH MINUTE mark crosses: 1m mark klines (complete);
- the last-price bracket inside the mark's crossing minute: the 3 s extract, used only when >= 18 of that minute's 20 rows
  exist ('mark_fill_missing' otherwise).
Exclusions depend on when the collector was down (exogenous to prices); every count is reported.

Grids: 3 s slots from DAY0 (2026-11-07); 3 s minutes q = slot // 20; hours hr = slot // 1200; mark minutes m = q + OFF.
Entry price E at a close T = the lake 1h last close of the bar ending at T. Stop level L = E exp(-side k sigma), side +1 long
(sell stop below), -1 short. Search window [T, T + 24 h).
Fills: last trigger = the close of the first 3 s candle whose trade low / high crosses L; mark trigger = conservative: the
worst last trade inside the mark's crossing minute (low for a long; the minute's last close if it had no trade); lenient:
the minute's first 3 s close. Horizon exit (no stop within 24 h) = the lake 1h close at T + 24 h, the same for both arms.
R = side ln(fill / E) / (k sigma) (stop units). Each arm exits once with a taker order, so fees and the tier walk at a fixed
notional cancel in the difference.
"""

from __future__ import annotations

import gc

import numpy as np
import polars as pl

from ai_trader.research.markstop import common as C

OFF = (C.ms(C.DAY0) - C.ms(C.MARK0)) // C.MIN        # 8,640 minutes
NQ = C.N3 // 20
NH = C.N3 // 1200
LEVELS_M = 11                                       # 2^10 < 1,440 < 2^11
LEVELS_H = 5                                        # 2^4 < 24 < 2^5
LEVELS_IN_H = 11                                    # 2^10 < 1,200 < 2^11
MIN_ROWS_MINUTE = 18
TRIG_GEOMS = (("4s4h", 4.0, "4h"), ("1s1h", 1.0, "1h"), ("2s1h", 2.0, "1h"))
LAG_LEVELS = (("1s1h", 1.0, "1h"), ("2s1h", 2.0, "1h"), ("4s1h", 4.0, "1h"), ("4s4h", 4.0, "4h"))
WICK_KS = (1.5, 2.5, 4.0)
OUTCOME_MIN = 15
RECOVER_CAP = 240


class Coin:
    """Every array one coin needs and the crossing tables."""

    def __init__(self, sym: str, bars1h: pl.DataFrame):
        self.sym = sym
        la = C.last_arrays(sym)
        self.c3, self.pres = la["c"], la["present"]
        self.miss_cum = np.r_[0, np.cumsum(~la["present"])]
        self.ml = C.minute_last(la)
        self.rows_min = la["present"][: NQ * 20].reshape(NQ, 20).sum(axis=1)
        self.first_slot_min = np.argmax(la["present"][: NQ * 20].reshape(NQ, 20), axis=1)
        self.t3min, self.t3max = C.tables(la["l"], la["h"], LEVELS_IN_H)
        del la
        self.mk = C.mark_arrays(sym)
        self.tmmin, self.tmmax = C.tables(self.mk["low"], self.mk["high"], LEVELS_M)
        b = bars1h.filter(pl.col("symbol") == sym)
        self.c1_ms, self.c1, self.sig1 = C.sigma1h_at(b)
        bt = b["event_ts"].dt.epoch("ms").to_numpy().astype(np.int64)
        hi = ((bt - C.ms(C.DAY0)) // C.H1).astype(np.int64)
        ok = (hi >= 0) & (hi < NH)
        self.h_lo, self.h_hi, self.h_cl = (np.full(NH, np.nan) for _ in range(3))
        self.h_lo[hi[ok]], self.h_hi[hi[ok]], self.h_cl[hi[ok]] = (b[c].to_numpy().astype(float)[ok] for c in ("low", "high", "close"))
        self.thmin, self.thmax = C.tables(self.h_lo, self.h_hi, LEVELS_H)
        self.h_bad_cum = np.r_[0, np.cumsum(~(np.isfinite(self.h_lo) & np.isfinite(self.h_hi) & np.isfinite(self.h_cl)))]
        self.c4_ms, self.c4, self.sig4 = C.sigma4h(sym)
        mfin = np.isfinite(self.mk["low"]) & np.isfinite(self.mk["high"])
        self.mark_bad_cum = np.r_[0, np.cumsum(~mfin)]

    def free(self) -> None:
        for k in list(vars(self)):
            if k != "sym":
                setattr(self, k, None)
        gc.collect()

    # ------------------------------------------------------------------ entries
    def entries(self, step_ms: int) -> pl.DataFrame:
        """Closes T on the step grid with E, sigma_1h and sigma_4h (latest 4h close <= T) known at T, and data flags."""
        t0, t1 = C.ms(C.DAY0), C.ms(C.END3) - C.HZ
        T = np.arange(t0 + (-t0) % step_ms, t1 + 1, step_ms, dtype=np.int64)
        i1 = np.searchsorted(self.c1_ms, T)
        i1c = np.minimum(i1, len(self.c1_ms) - 1)
        ok1 = (i1 < len(self.c1_ms)) & (self.c1_ms[i1c] == T)
        E = np.where(ok1, self.c1[i1c], np.nan)
        s1 = np.where(ok1, self.sig1[i1c], np.nan)
        i4 = np.searchsorted(self.c4_ms, T, side="right") - 1
        i4c = np.maximum(i4, 0)
        s4 = np.where(i4 >= 0, self.sig4[i4c], np.nan)
        c4_at = np.where((i4 >= 0) & (self.c4_ms[i4c] == T), self.c4[i4c], np.nan)
        hr0 = (T - t0) // C.H1
        hours_ok = self.h_bad_cum[hr0 + 24] - self.h_bad_cum[hr0] == 0
        mq0 = (T - t0) // C.MIN + OFF
        mark_ok = (mq0 + 1440 <= C.NM) & (self.mark_bad_cum[np.minimum(mq0 + 1440, C.NM)] - self.mark_bad_cum[mq0] == 0)
        X = self.h_cl[np.minimum(hr0 + 23, NH - 1)]
        return pl.DataFrame({"symbol": self.sym, "t": T, "E": E, "sig1": s1, "sig4": s4, "c4_at": c4_at, "hr0": hr0, "X": X,
                             "hours_ok": hours_ok, "mark_ok": mark_ok})

    # ------------------------------------------------------------------ triggers
    def last_cross(self, hr0: np.ndarray, L: np.ndarray, side: np.ndarray) -> dict[str, np.ndarray]:
        """hL = first hour (1h klines) crossing within 24 h (-1 none); jL = the located 3 s crossing slot in that hour;
        status 0 none, 1 located, 2 last_unlocated (missing rows before the crossing), 3 last_missed (no 3 s crossing)."""
        hL = C.first_cross(self.thmin, self.thmax, hr0, L, side, 24)
        has = hL >= 0
        jL = np.full(len(hr0), -1, np.int64)
        st = np.zeros(len(hr0), np.int8)
        if has.any():
            sh = hL[has] * 1200
            j = C.first_cross(self.t3min, self.t3max, sh, L[has], side[has], 1200)
            miss = np.where(j >= 0, self.miss_cum[np.maximum(j, 0) + 1] - self.miss_cum[sh], 1)
            s = np.where(j < 0, 3, np.where(miss > 0, 2, 1))
            jL[has] = np.where(s == 1, j, -1)
            st[has] = s
        fill = np.where(st == 1, self.c3[np.maximum(jL, 0)], np.nan)
        return {"hL": hL, "jL": jL, "st_L": st, "fill_L": fill}

    def mark_cross(self, mq0: np.ndarray, L: np.ndarray, side: np.ndarray) -> dict[str, np.ndarray]:
        """qM = the mark's first crossing minute on the 3 s-minute grid (-1 none); brackets when the minute has rows;
        status 0 none, 1 ok, 4 mark_fill_missing."""
        mM = C.first_cross(self.tmmin, self.tmmax, mq0, L, side, 1440)
        qM = np.where(mM >= 0, mM - OFF, -1)
        has = qM >= 0
        qc = np.clip(qM, 0, NQ - 1)
        rows_ok = self.rows_min[qc] >= MIN_ROWS_MINUTE
        worst = np.where(side > 0, self.ml["low"][qc], self.ml["high"][qc])
        worst = np.where(np.isfinite(worst), worst, self.ml["close"][qc])
        first = self.c3[qc * 20 + self.first_slot_min[qc]]
        st = np.where(~has, 0, np.where(rows_ok, 1, 4)).astype(np.int8)
        return {"qM": qM, "st_M": st, "fill_Mc": np.where(st == 1, worst, np.nan), "fill_Ml": np.where(st == 1, first, np.nan)}


def _r(side, fill, E, dist):
    return side * np.log(fill / E) / dist


def _beyond(side, L, p):
    return side * (L - p) / L * 1e4


def trig_positions(cn: Coin) -> tuple[pl.DataFrame, dict]:
    """AUD-TRIG-NET: entries at every 4h close, long and short, the three live geometries. status: 'none' (neither
    trigger fires), 'ok', or the exclusion reason (last_unlocated / last_missed / mark_fill_missing)."""
    e = cn.entries(C.H4)
    rows = []
    E_all, hr_all, X_all = e["E"].to_numpy(), e["hr0"].to_numpy(), e["X"].to_numpy()
    base_ok = e["hours_ok"].to_numpy() & e["mark_ok"].to_numpy() & np.isfinite(E_all) & np.isfinite(X_all)
    for geom, k, unit in TRIG_GEOMS:
        sig = e["sig4"].to_numpy() if unit == "4h" else e["sig1"].to_numpy()
        valid = base_ok & np.isfinite(sig) & (sig > 0)
        for side in (1, -1):
            Ev, sv, hr0, X = E_all[valid], sig[valid], hr_all[valid], X_all[valid]
            dist = k * sv
            L = Ev * np.exp(-side * dist)
            sd = np.full(len(hr0), side)
            lc = cn.last_cross(hr0, L, sd)
            mc = cn.mark_cross(hr0 * 60 + OFF, L, sd)
            fin_L = np.where(lc["st_L"] == 0, X, lc["fill_L"])
            fin_Mc = np.where(mc["st_M"] == 0, X, mc["fill_Mc"])
            fin_Ml = np.where(mc["st_M"] == 0, X, mc["fill_Ml"])
            status = np.where((lc["st_L"] == 0) & (mc["st_M"] == 0), "none",
                              np.where(lc["st_L"] == 2, "last_unlocated", np.where(lc["st_L"] == 3, "last_missed",
                                       np.where(mc["st_M"] == 4, "mark_fill_missing", "ok"))))
            RL, RMc, RMl = _r(side, fin_L, Ev, dist), _r(side, fin_Mc, Ev, dist), _r(side, fin_Ml, Ev, dist)
            rows.append(pl.DataFrame({
                "symbol": cn.sym, "t": e["t"].to_numpy()[valid], "geom": geom, "side": side, "k": k, "sig": sv, "E": Ev, "L": L,
                "hL": lc["hL"], "jL": lc["jL"], "qM": mc["qM"], "status": status, "R_L": RL, "R_Mc": RMc, "R_Ml": RMl,
                "d_c": RMc - RL, "d_l": RMl - RL}))
    out = pl.concat(rows)
    excl = {"entries": e.height, "no_E_or_sigma1h": int((~(e["E"].is_finite() & e["sig1"].is_finite())).sum()),
            "hours_missing": int((~e["hours_ok"]).sum()), "mark_missing": int((~e["mark_ok"]).sum()),
            "c4_vs_c1_mismatch": int((e["c4_at"].is_finite() & ((e["c4_at"] - e["E"]).abs() / e["E"] > 1e-12)).fill_null(False).sum()),
            "c4_vs_c1_checked": int(e["c4_at"].is_finite().sum())}
    return out, excl


def lag_units(cn: Coin) -> pl.DataFrame:
    """MEC-MARKLAG: entries at every 1h close, levels 1 / 2 / 4 sigma_1h and 4 sigma_4h, long and short; units where both
    the last (1h klines) and the mark cross within 24 h, with their status."""
    e = cn.entries(C.H1)
    rows = []
    E_all, hr_all = e["E"].to_numpy(), e["hr0"].to_numpy()
    base_ok = e["hours_ok"].to_numpy() & e["mark_ok"].to_numpy() & np.isfinite(E_all)
    for lv, k, unit in LAG_LEVELS:
        sig = e["sig4"].to_numpy() if unit == "4h" else e["sig1"].to_numpy()
        valid = base_ok & np.isfinite(sig) & (sig > 0)
        for side in (1, -1):
            Ev, sv, hr0 = E_all[valid], sig[valid], hr_all[valid]
            L = Ev * np.exp(-side * k * sv)
            sd = np.full(len(hr0), side)
            lc = cn.last_cross(hr0, L, sd)
            mc = cn.mark_cross(hr0 * 60 + OFF, L, sd)
            both = (lc["hL"] >= 0) & (mc["qM"] >= 0)
            st = np.where(lc["st_L"] == 2, "last_unlocated", np.where(lc["st_L"] == 3, "last_missed", np.where(mc["st_M"] == 4, "mark_fill_missing", "ok")))
            qL = np.where(lc["jL"] >= 0, lc["jL"] // 20, -1)
            rows.append(pl.DataFrame({
                "symbol": cn.sym, "t": e["t"].to_numpy()[valid][both], "level": lv, "side": side, "status": st[both],
                "t_cross": (C.ms(C.DAY0) + np.maximum(lc["jL"], 0) * C.S3)[both], "lag_min": (mc["qM"] - qL)[both],
                "beyond_L": _beyond(side, L, lc["fill_L"])[both], "beyond_Ml": _beyond(side, L, mc["fill_Ml"])[both],
                "beyond_Mc": _beyond(side, L, mc["fill_Mc"])[both]}))
    out = pl.concat(rows)
    return out.with_columns((pl.col("beyond_Ml") - pl.col("beyond_L")).alias("extra_l"), (pl.col("beyond_Mc") - pl.col("beyond_L")).alias("extra_c"))


def wick_units(cn: Coin) -> pl.DataFrame:
    """REP-WICK-1M / MEC-MARKTF: entries at every 1h close, k in {1.5, 2.5, 4} sigma_1h, long and short; qL = the minute of
    the located last crossing (first crossing hour from 1h klines, located on the 3 s data); ctype by the mark's first
    crossing minute qM: last_only (never, or qM > qL + 1), both (qM = qL), next_minute (qM = qL + 1, excluded), mark_first
    (qM < qL). safe15 = the last close of minute qL + 15 on the safe side (that minute needs >= 18 rows: outcome_ok);
    recover = minutes to the first safe minute close among minutes with rows (<= 240; -1 none seen)."""
    e = cn.entries(C.H1)
    rows = []
    E, s1, hr_all, T_all = e["E"].to_numpy(), e["sig1"].to_numpy(), e["hr0"].to_numpy(), e["t"].to_numpy()
    valid = e["hours_ok"].to_numpy() & e["mark_ok"].to_numpy() & np.isfinite(E) & np.isfinite(s1) & (s1 > 0)
    Ev, sv, hr0, Tv = E[valid], s1[valid], hr_all[valid], T_all[valid]
    mcl = cn.ml["close"]
    rows_ok_min = cn.rows_min >= MIN_ROWS_MINUTE
    for k in WICK_KS:
        for side in (1, -1):
            L = Ev * np.exp(-side * k * sv)
            sd = np.full(len(hr0), side)
            lc = cn.last_cross(hr0, L, sd)
            has = lc["hL"] >= 0
            mc = cn.mark_cross(hr0 * 60 + OFF, L, sd)
            st = np.where(lc["st_L"] == 1, "ok", np.where(lc["st_L"] == 2, "last_unlocated", "last_missed"))[has]
            ql = np.where(lc["jL"] >= 0, lc["jL"] // 20, -1)[has]
            qm, Lh, Th = mc["qM"][has], L[has], Tv[has]
            ctype = np.where(ql < 0, "unlocated", np.where((qm < 0) | (qm > ql + 1), "last_only", np.where(qm == ql, "both",
                             np.where(qm == ql + 1, "next_minute", "mark_first"))))
            qo = np.clip(ql + OUTCOME_MIN, 0, NQ - 1)
            okq = (ql >= 0) & (ql + OUTCOME_MIN < NQ) & rows_ok_min[qo]
            safe15 = np.where(side > 0, mcl[qo] > Lh, mcl[qo] < Lh)
            Rm = np.clip(np.maximum(ql, 0)[:, None] + np.arange(1, RECOVER_CAP + 1)[None, :], 0, NQ - 1)
            safe = ((mcl[Rm] > Lh[:, None]) if side > 0 else (mcl[Rm] < Lh[:, None])) & rows_ok_min[Rm]
            rec = np.where((ql >= 0) & safe.any(axis=1), safe.argmax(axis=1) + 1, -1)
            rows.append(pl.DataFrame({"symbol": cn.sym, "t": Th, "k": k, "side": side, "status": st,
                                      "t_cross": C.ms(C.DAY0) + np.where(ql >= 0, ql, lc["hL"][has] * 60) * C.MIN,
                                      "qL": ql, "qM": qm, "ctype": ctype, "outcome_ok": okq, "safe15": safe15, "recover_min": rec}))
            del Rm, safe
    return pl.concat(rows)


# ============================================================================ US cash hours (MEC-MARKTF)
HOLIDAYS = {"2026-11-26", "2026-12-25"}
HALF_DAYS = {"2026-11-27", "2026-12-24"}          # NYSE closes 13:00 ET = 18:00 UTC


def us_cash(t_ms) -> np.ndarray:
    """NYSE regular session in UTC for 2026-11-02 .. 12-31 (EST: 14:30-21:00 UTC; half days to 18:00), Mon-Fri, holidays
    closed."""
    from datetime import UTC, datetime

    out = np.zeros(len(t_ms), bool)
    for i, t in enumerate(np.asarray(t_ms, np.int64)):
        d = datetime.fromtimestamp(int(t) / 1000, UTC)
        ds = d.strftime("%Y-%m-%d")
        if d.weekday() >= 5 or ds in HOLIDAYS:
            continue
        mins = d.hour * 60 + d.minute
        close = 18 * 60 if ds in HALF_DAYS else 21 * 60
        out[i] = 14 * 60 + 30 <= mins < close
    return out
