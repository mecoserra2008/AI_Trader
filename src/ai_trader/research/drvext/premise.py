"""D-DRVEXT-P (DRVEXT premise; descriptive): RB-1 reproductions, the card's driver point on stored cards and on history, point-on /
off state counts (no R72 contrast), firing shares on eventual winners, PS-1(d) nulls and IP-1 power for MEC-DRVEXT-R72, committed alone
before registration and before any DRVEXT statistic.

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.drvext.premise b a assemble

b  RB-1 on stored desk cards: the primary-driver row rebuilt by the desk's frozen challenge.driver_block from the lake's Bybit 1h bars
   (read_asof(as_of), 200 days, public.closed(as_of), as Data.bars_1h; when the lake was stale at as_of the card used REST klines:
   proxied by the lake's later rows closed by as_of, flagged) for BTC and the card's coin, on every stored open card whose primary
   driver is BTC; the named cards (DOGEUSDT and ETCUSDT shorts of 2027-01-01 .. 01-02, the ideation's lead) must match exactly
   (at_extreme_in_our_favour, fav_dir, hi72, lo72, to_hi72_sig24, to_lo72_sig24, beta_30d_1h, price).
a  RB-1: (i) EDGE20's stream and counts (closed 560 / 469 / 790 / 131) vs data/research/edge20/premise_a.json; (ii) OIEXH's open-state
   counts (states, trades, finite R72, states by OI class per era) from OIEXH's frozen code vs data/research/oiexh/premise_a.json;
   (iii) common.r72x's R72 equals oiexh.common.r72 on every non-BTC state; (iv) common.btc_series + beta_at + point (the replica used
   on history) equal the frozen driver_block on 400 random (coin, 4h close, side) points of the stream's bn1h bars.
   Counts (no R72 contrast): states by point per era, longs / shorts, trades with a point-on state, the L_driver VAR flag, and the
   share of closed winners / losers with a point-on state (FCROWD / OIEXH's 'fires on most winners' lesson).
   PS-1(d): (A) placebo worlds: BTC's two gap series shifted by the same whole number of days (>= 90, circular over BTC's span; 40
   shifts), every trade's side, beta sign and real R72 kept; per era the two classes' block sums centred and resampled as whole 30-day
   blocks (250 per shift), both signs; (B) TSTOPX-style circular re-pairing worlds (B 30 / 90 days, capped at a quarter of the era's
   span), both signs; (C) the raw placebo worlds (200 shifts, the first 40 being A's), both signs AND one-sided (amendment A1: run 1
   with OIEXH's symmetric construction left 4-5 of 60 raw worlds below lo in every era; the raw worlds are not centred). Registered
   lines: lo = the smallest q05, hi = the largest q95 over the families. Out-of-design checks on 60 fresh shifts (raw; the first 20
   also resampled); the ideation's forbidden within-trade permutation (on 60 raw worlds) and a bare normal t (+-1.645, on all 260)
   (their false rates, disclosed). IP-1 power at D = -0.10 / -0.20 / -0.30 R72 (pre-stated -0.20), the smallest over the families
   A, B and C (delta added to the 'on' states).
assemble  checks, the registered choices, sha256 of the inputs -> premise.json.
"""

from __future__ import annotations

import json
import math
import sys
from datetime import UTC, datetime, timedelta

import numpy as np

from ai_trader.research.edge20 import book as B
from ai_trader.research.oiexh import common as O

from . import common as C

RB1_E20 = {"E1": 560, "E2": 469, "E3": 790, "HO": 131}
NAMED = ("DOGEUSDT", "ETCUSDT")
NAMED_FROM = datetime(2027, 1, 1, tzinfo=UTC)
FIELDS = ("price", "hi72", "lo72", "to_hi72_sig24", "to_lo72_sig24", "beta_30d_1h", "fav_dir", "at_extreme_in_our_favour")
BAR_PAD = 215


def _load():
    st = B.stream()
    closed, opened = B.walk(st)
    C.log(f"[premise] stream {len(st['symbols'])} symbols; closed {len(closed)}, open {len(opened)}")
    return st, closed, opened


def _dt(x) -> datetime:
    return x if isinstance(x, datetime) else datetime.fromisoformat(str(x))


# ============================================================================ b: stored cards
def part_b() -> dict:
    import polars as pl

    from ai_trader.desk import challenge as CH
    from ai_trader.desk.public import closed as closed_at
    from ai_trader.storage.lake import Lake

    cards = []
    for f in sorted(C.CARD_DIR.glob("2*.json")):
        c = json.loads(f.read_text(encoding="utf-8"))
        for k in c.get("cards") or []:
            prim = [r for r in (k.get("drivers") or []) if r.get("primary")]
            if k.get("kind") == "open" and prim and prim[0].get("symbol") == C.DRIVER:
                cards.append((f.name, k, prim[0]))
    syms = sorted({k["symbol"] for _, k, _ in cards} | {C.DRIVER})
    lk = Lake()
    lk.con.execute("SET threads = 1")
    lk.con.execute("SET memory_limit = '512MB'")
    now = datetime.now(UTC)
    t_first = min(_dt(k["as_of"]) for _, k, _ in cards)
    bars = lk.read_asof("bars", now, symbols=syms, start=t_first - timedelta(days=BAR_PAD), filters={"venue": "bybit", "price_type": "last", "freq": "1h"},
                        columns=["symbol", "event_ts", "close_ts", "open", "high", "low", "close", "volume", "known_ts"])
    bg = {s[0]: g.drop("symbol").sort("event_ts").with_columns(pl.col("close_ts").cast(pl.Datetime("us", "UTC")), pl.col("event_ts").cast(pl.Datetime("us", "UTC")),
                                                              pl.col("known_ts").cast(pl.Datetime("us", "UTC")))
          for s, g in bars.group_by(["symbol"])}
    C.log(f"[b] {len(cards)} open cards with BTC as primary driver, {len(syms)} symbols; lake bars {bars.height}")

    def b1_of(s: str, as_of: datetime) -> tuple[pl.DataFrame | None, str]:
        b = bg.get(s)
        if b is None:
            return None, "none"
        w = b.filter((pl.col("known_ts") <= as_of) & (pl.col("event_ts") >= as_of - timedelta(days=C.BAR_DAYS)))
        hour = as_of.replace(minute=0, second=0, microsecond=0)
        if w.height < 72 or w["close_ts"].max() < hour - timedelta(hours=1):
            return closed_at(b.filter(pl.col("close_ts") <= as_of).tail(1000), as_of), "rest_proxy"
        return closed_at(w, as_of), "lake"

    res = {"n": 0, "no_bars": 0, "rest_proxy": 0, "match_all": 0, "match_flag": 0, "match_by_field": {k: 0 for k in FIELDS}, "mismatch": [],
           "stored_on": 0, "stored_not_scored": 0, "n_lake_only": 0, "match_all_lake_only": 0, "match_flag_lake_only": 0}
    named = []
    for fname, k, row0 in cards:
        s = k["symbol"]
        as_of = _dt(k["as_of"])
        side = 1 if k["side"] == "long" else -1
        if "at_extreme_in_our_favour" not in row0:
            res["stored_not_scored"] += 1
            continue
        res["stored_on"] += int(bool(row0["at_extreme_in_our_favour"]))
        bb, src_b = b1_of(C.DRIVER, as_of)
        ba, src_a = b1_of(s, as_of)
        if bb is None or ba is None:
            res["no_bars"] += 1
            continue
        proxy = "rest_proxy" in (src_b, src_a)
        res["rest_proxy"] += int(proxy)
        b1 = {C.DRIVER: bb, s: ba}
        _, prim = CH.driver_block(s, side, b1, {}, as_of)
        if prim is None:
            res["no_bars"] += 1
            continue
        eq = {f: prim.get(f) == row0.get(f) for f in FIELDS}
        res["n"] += 1
        for f in FIELDS:
            res["match_by_field"][f] += int(eq[f])
        allm = all(eq.values())
        res["match_all"] += int(allm)
        res["match_flag"] += int(eq["at_extreme_in_our_favour"])
        if not proxy:
            res["n_lake_only"] += 1
            res["match_all_lake_only"] += int(allm)
            res["match_flag_lake_only"] += int(eq["at_extreme_in_our_favour"])
        if not allm and len(res["mismatch"]) < 20:
            res["mismatch"].append({"file": fname, "symbol": s, "side": k["side"], "src": [src_b, src_a],
                                    "stored": {f: row0.get(f) for f in FIELDS}, "rebuilt": {f: prim.get(f) for f in FIELDS}})
        if s in NAMED and side < 0 and as_of >= NAMED_FROM:
            named.append({"file": fname, "symbol": s, "side": k["side"], "as_of": k["as_of"], "src": [src_b, src_a], "equal": allm,
                          "stored": {f: row0.get(f) for f in FIELDS}, "rebuilt": {f: prim.get(f) for f in FIELDS},
                          "L_driver": (k.get("points") or {}).get("L_driver")})
    out = {"named": named, "all_open_cards": res}
    C.log("[b] named", len(named), sum(x["equal"] for x in named), json.dumps(named[:2], default=str))
    C.log("[b] all", {kk: v for kk, v in res.items() if kk != "mismatch"}, res["mismatch"][:3])
    C.save("premise_b.json", out)
    return out


# ============================================================================ a
def rb1_replica(st: dict, bs: dict, rng) -> dict:
    """btc_series + beta_at + point vs the frozen driver_block on random (coin, 4h close, side) points of the stream's bars."""
    import polars as pl

    from ai_trader.desk import challenge as CH

    tz = pl.Datetime("us", "UTC")
    bp = st["data"][C.DRIVER]["path"]

    def frame(p: dict, t: int) -> pl.DataFrame:
        ts = np.asarray(p["ts"], np.int64)
        m = (ts + C.H1 <= t) & (ts >= t - C.BAR_DAYS * C.DAY)
        return pl.DataFrame({"event_ts": ts[m], "close_ts": ts[m] + C.H1, "open": np.asarray(p["o"], float)[m], "high": np.asarray(p["h"], float)[m],
                             "low": np.asarray(p["l"], float)[m], "close": np.asarray(p["c"], float)[m]}).with_columns(
            pl.col("event_ts").cast(pl.Datetime("ms", "UTC")).cast(tz), pl.col("close_ts").cast(pl.Datetime("ms", "UTC")).cast(tz))

    syms = [s for s in st["symbols"] if s != C.DRIVER]
    n, eq_flag, eq_beta, eq_gap, eq_lvl, eq_fav, bad = 0, 0, 0, 0, 0, 0, []
    for _ in range(400):
        s = syms[int(rng.integers(0, len(syms)))]
        d = st["data"][s]
        cm = np.asarray(d["close_ms"], np.int64)
        okc = np.flatnonzero((cm > int(np.asarray(d["path"]["ts"])[0]) + 10 * C.DAY) & (cm < C.BN_END))
        t = int(cm[okc[int(rng.integers(0, len(okc)))]])
        side = 1 if rng.random() < 0.5 else -1
        as_of = datetime.fromtimestamp(t / 1000, UTC)
        _, prim = CH.driver_block(s, side, {C.DRIVER: frame(bp, t), s: frame(d["path"], t)}, {}, as_of)
        b1 = C.btc_series(bp, np.asarray([t]))
        beta = C.beta_at(C.joined(d["path"], bp), np.asarray([t]))
        fav = C.fav_dir(np.asarray([side]), beta)
        lab = int(C.point(b1["gap_up"], b1["gap_dn"], fav)[0])
        ref_on = None if prim is None else prim.get("at_extreme_in_our_favour")
        mine_on = None if lab == C.NA else (lab == C.ON)
        n += 1
        eq_flag += int(ref_on == mine_on)
        rb = None if prim is None else prim.get("beta_30d_1h")
        eq_beta += int((rb is None and not np.isfinite(beta[0])) or (rb is not None and np.isfinite(beta[0]) and CH._r(beta[0], 2) == rb))
        rf = None if prim is None else prim.get("fav_dir")
        eq_fav += int(rf == ("up" if fav[0] > 0 else "down") or (prim is None and lab == C.NA))
        g_ok = (prim is not None and np.isfinite(b1["s24"][0]) and prim.get("to_hi72_sig24") == CH._r(math.log(b1["hi72"][0] / b1["c"][0]) / b1["s24"][0], 2)
                and prim.get("to_lo72_sig24") == CH._r(math.log(b1["lo72"][0] / b1["c"][0]) / b1["s24"][0], 2))
        eq_gap += int(g_ok or (prim is None and lab == C.NA))
        eq_lvl += int(prim is not None and prim.get("hi72") == b1["hi72"][0] and prim.get("lo72") == b1["lo72"][0] and prim.get("price") == b1["c"][0])
        if ref_on != mine_on and len(bad) < 10:
            bad.append({"symbol": s, "t": C.iso(t), "side": side, "ref": None if prim is None else {f: prim.get(f) for f in FIELDS},
                        "mine": {"gap_up": float(b1["gap_up"][0]), "gap_dn": float(b1["gap_dn"][0]), "beta": float(beta[0]), "lab": lab}})
    return {"n": n, "flag_equal": eq_flag, "beta_equal": eq_beta, "fav_equal": eq_fav, "gap_equal": eq_gap, "levels_equal": eq_lvl, "mismatch": bad}


def part_a() -> dict:
    rng = np.random.default_rng(C.SEED)
    st, closed, opened = _load()
    trades = closed + opened
    # ---- RB-1 (i): EDGE20's counts
    pa20 = json.loads((C.ROOT / "data" / "research" / "edge20" / "premise_a.json").read_text(encoding="utf-8"))
    ent = np.asarray([t["entry_ms"] for t in closed], np.int64)
    rb_e = {e: {"closed": int(((ent >= C.ERAS[e][0]) & (ent < C.ERAS[e][1])).sum()), "closed_stored": pa20["counts"][e]["closed"],
                "open": sum(C.ERAS[e][0] <= o["entry_ms"] < C.ERAS[e][1] for o in opened), "open_stored": pa20["counts"][e]["open"]} for e in C.SEGS}
    C.log("[a] RB-1 EDGE20 counts", rb_e)
    # ---- RB-1 (ii): OIEXH's open-state counts from its frozen code
    oi = {s: O.load_oi(s) for s in st["symbols"]}
    series = {s: O.card_series(np.asarray(st["data"][s]["close_ms"], np.int64), oi[s], st["data"][s]["path"]) for s in st["symbols"]}
    Po = O.panel(st, trades, series)
    era_o = O.era_of(Po["t"])
    pao = json.loads((C.ROOT / "data" / "research" / "oiexh" / "premise_a.json").read_text(encoding="utf-8"))
    rb_o = {}
    for e in C.SEGS:
        m = era_o == e
        mine = {"states": int(m.sum()), "trades": int(len(np.unique(Po["trade"][m]))), "R72_finite": int(np.isfinite(Po["R72"][m]).sum()),
                "by_class": {O.LABELS[k]: int(((Po["lab"] == k) & m).sum()) for k in O.LABELS}}
        ref = {k: pao["counts"][e][k] for k in ("states", "trades", "R72_finite", "by_class")}
        rb_o[e] = {"mine": mine, "stored": ref, "equal": mine == ref}
    C.log("[a] RB-1 OIEXH counts", {e: v["equal"] for e, v in rb_o.items()})
    del series, oi
    # ---- the driver point on the panel
    bs = C.btc_grid(st)
    P = C.panel(st, trades, bs)
    btc_i = st["symbols"].index(C.DRIVER)
    mo = Po["sym"] != btc_i
    r_o = Po["R72"][mo]
    r72_eq = bool(len(r_o) == len(P["R72"]) and np.array_equal(np.isfinite(r_o), np.isfinite(P["R72"]))
                  and np.array_equal(r_o[np.isfinite(r_o)], P["R72"][np.isfinite(P["R72"])]) and np.array_equal(Po["t"][mo], P["t"]))
    del Po, era_o
    C.log(f"[a] panel {len(P['t'])} non-BTC states; r72 equals OIEXH's {r72_eq}; grid mapped {(P['gi'] >= 0).mean():.5f}")
    rb_r = rb1_replica(st, bs, rng)
    C.log("[a] RB-1 replica", {k: v for k, v in rb_r.items() if k != "mismatch"}, rb_r["mismatch"][:3])
    era = C.era_of(P["t"])
    y = P["R72"]
    fad = C.fading(bs["s"], P["gi"], P["fav"])
    ldrv = np.where(P["lab"] == C.NA, C.NA, np.where((P["lab"] == C.ON) | fad, C.ON, C.OFF))
    # ---- counts (no R72 contrast)
    cnt = {}
    for e in C.SEGS:
        m = era == e
        cnt[e] = {"states": int(m.sum()), "trades": int(len(np.unique(P["trade"][m]))), "R72_finite": int(np.isfinite(y[m]).sum()),
                  "by_point": {C.LABELS[k]: int(((P["lab"] == k) & m).sum()) for k in C.LABELS},
                  "by_point_R72_finite": {C.LABELS[k]: int(((P["lab"] == k) & m & np.isfinite(y)).sum()) for k in (C.ON, C.OFF)},
                  "on_share_scored": float((P["lab"][m] == C.ON).sum() / max(1, (P["lab"][m] != C.NA).sum())),
                  "coverage": float((P["lab"][m] != C.NA).mean()) if m.any() else None,
                  "on_longs_shorts": [int(((P["lab"] == C.ON) & m & (P["side"] > 0)).sum()), int(((P["lab"] == C.ON) & m & (P["side"] < 0)).sum())],
                  "off_longs_shorts": [int(((P["lab"] == C.OFF) & m & (P["side"] > 0)).sum()), int(((P["lab"] == C.OFF) & m & (P["side"] < 0)).sum())],
                  "beta_negative_states": int((np.isfinite(P["beta"]) & (P["beta"] < 0) & m).sum()), "beta_missing_states": int((~np.isfinite(P["beta"]) & m).sum()),
                  "trades_with_on": int(len(np.unique(P["trade"][m & (P["lab"] == C.ON)]))),
                  "L_driver_var_on": int(((ldrv == C.ON) & m).sum()), "L_driver_var_off": int(((ldrv == C.OFF) & m).sum()),
                  "blocks": int(len(np.unique(C.block_ids(P["t"][m], C.ERAS[e][0])))) if m.any() else 0,
                  "distinct_on_closes": int(len(np.unique(P["t"][m & (P["lab"] == C.ON)])))}
    C.log("[a] counts", cnt)
    # ---- firing on eventual winners (closed trades; counts, no R72)
    fire = {}
    tr_on = {}
    for n in np.unique(P["trade"][P["lab"] == C.ON]):
        mm = (P["trade"] == n) & (P["lab"] == C.ON)
        tr_on[int(n)] = int(P["t"][mm].min())
    for e in C.SEGS:
        ix = [i for i, t in enumerate(closed) if C.ERAS[e][0] <= t["entry_ms"] < C.ERAS[e][1] and t["symbol"] != C.DRIVER]
        win = np.asarray([float(closed[i]["net_r"]) > 0 for i in ix])
        on = np.asarray([i in tr_on for i in ix])
        hrs = [(tr_on[i] - closed[i]["entry_ms"]) / C.H1 for i in ix if i in tr_on]
        fire[e] = {"closed_non_btc": len(ix), "winners": int(win.sum()), "winners_with_on": int((win & on).sum()), "losers": int((~win).sum()),
                   "losers_with_on": int((~win & on).sum()), "share_winners_on": float((win & on).sum() / max(1, win.sum())),
                   "share_losers_on": float((~win & on).sum() / max(1, (~win).sum())),
                   "hours_to_first_on_q25_q50_q75": [float(np.percentile(hrs, q)) for q in (25, 50, 75)] if hrs else None}
    C.log("[a] firing", fire)
    # ---- PS-1(d) shifts
    # amendment A1 (premise run 1, before registration, disclosed): OIEXH's symmetric lines left 5 / 4 / 4 / 4 of 60 raw placebo
    # worlds below lo (E1 / E2 / E3 / HO; 1 / 2 / 2 / 0 above hi): the raw worlds are not centred (the point's on-share differs by side and the sides' mean R72 differ, a
    # composition the shifted BTC series keeps), so the raw family enters ALSO one-sided (its own q05 / q95, not sign-flipped), with
    # 200 in-design shifts instead of 60 and 60 fresh shifts for the out-of-design raw check.
    vidx = np.flatnonzero(bs["valid"])
    span_d = int((vidx[-1] - vidx[0] + 1) // 6)
    shifts = [int(x) for x in rng.integers(C.PLACEBO_MIN_D, span_d - C.PLACEBO_MIN_D, size=C.N_RAW)]
    shifts_ood = [int(x) for x in np.random.default_rng(C.SEED + 999).integers(C.PLACEBO_MIN_D, span_d - C.PLACEBO_MIN_D, size=C.N_PLACEBO_OOD)]
    pl_lab = []
    for k in shifts + shifts_ood:
        gu, gd = C.placebo_gaps(bs, k)
        pl_lab.append(C.labels(gu, gd, P["gi"], P["fav"]))
    C.log("[a] placebo labels built", len(pl_lab), "span_d", span_d)
    null_m, power_m, tn_m = {}, {}, {}
    for k_e, e in enumerate(C.SEGS):
        m = era == e
        blk, G = C.era_blocks(P["t"][m], e)
        ym, tm, labm = y[m], P["t"][m], P["lab"][m]
        rng_e = np.random.default_rng(C.SEED + 300 + k_e)
        fam, fam_cc, tA = {}, [], []
        for j in range(C.N_PLACEBO):
            cc = C.centred(C.contrast_blocks(blk, pl_lab[j][m], ym, G, C.ON, C.OFF))
            fam_cc.append(cc)
            tA.append(C.resample_t(cc, C.N_BOOT_PLACEBO, rng_e))
        tA = np.concatenate(tA)
        fam["placebo"] = np.concatenate([tA, -tA])
        sp = (tm.max() - tm.min()) / C.DAY if m.any() else 0
        nsh = {}
        for Bd in C.REPAIR_B:
            Bc = min(Bd, sp / 4)
            tb, nk = C.repair_worlds(tm, labm, ym, blk, G, Bc)
            fam[f"repair_{Bd}"] = np.concatenate([tb, -tb])
            nsh[f"repair_{Bd}"] = {"B_days": float(Bc), "admissible_shifts": nk}

        def raw_of(js):
            r = []
            for j in js:
                D_, t_ = C.contrast_t(*C.contrast_blocks(blk, pl_lab[j][m], ym, G, C.ON, C.OFF))
                r.append((float(D_[0]), float(t_[0])))
            return np.asarray(r)

        raw = raw_of(range(C.N_RAW))
        raw_ood = raw_of(range(C.N_RAW, C.N_RAW + C.N_PLACEBO_OOD))
        fam["placebo_raw"] = np.concatenate([raw[:, 1], -raw[:, 1]])
        fam["placebo_raw_onesided"] = raw[:, 1].copy()
        fin = {kk: v[np.isfinite(v)] for kk, v in fam.items()}
        thr = {"hi": float(max(np.percentile(v, 95) for v in fin.values() if len(v))), "lo": float(min(np.percentile(v, 5) for v in fin.values() if len(v)))}
        sym_fams = [kk for kk in fin if kk != "placebo_raw_onesided"]
        thr_oiexh = {"hi": float(max(np.percentile(fin[kk], 95) for kk in sym_fams)), "lo": float(min(np.percentile(fin[kk], 5) for kk in sym_fams))}
        ood = []
        for j in range(C.N_RAW, C.N_RAW + C.N_OOD_RESAMPLED):
            cc = C.centred(C.contrast_blocks(blk, pl_lab[j][m], ym, G, C.ON, C.OFF))
            ood.append(C.resample_t(cc, 100, rng_e))
        ood = np.concatenate(ood)
        ood = np.concatenate([ood, -ood])
        grp = P["trade"][m] * 1000 + blk
        id_pass = id_contra = 0
        for j in range(C.N_PERM_WORLDS):
            Dp = C.perm_within(grp, pl_lab[j][m], ym, rng_e)
            D0 = raw[j, 0]
            Dp = Dp[np.isfinite(Dp)]
            if not np.isfinite(D0) or len(Dp) == 0:
                continue
            id_pass += int(D0 < 0 and (1 + np.sum(Dp <= D0)) / (len(Dp) + 1) < 0.05)
            id_contra += int(D0 > 0 and (1 + np.sum(Dp >= D0)) / (len(Dp) + 1) < 0.05)

        def rates(r, th):
            return {"pass": float(np.mean((r[:, 0] < 0) & (r[:, 1] < th["lo"]))), "contra": float(np.mean((r[:, 0] > 0) & (r[:, 1] > th["hi"]))), "n": int(len(r))}

        rall = np.vstack([raw, raw_ood])
        null_m[e] = {"design_t": thr, "oiexh_symmetric_lines": thr_oiexh, "blocks": G, "states": int(m.sum()), "shifts": nsh,
                     "family_q05_q95": {kk: [float(np.percentile(v, 5)), float(np.percentile(v, 95))] for kk, v in fin.items() if len(v)},
                     "false_pass_in_design": {kk: float(np.mean(v < thr["lo"])) for kk, v in fin.items() if len(v)},
                     "false_contra_in_design": {kk: float(np.mean(v > thr["hi"])) for kk, v in fin.items() if len(v)},
                     "ood_resampled": {"pass": float(np.mean(ood < thr["lo"])), "contra": float(np.mean(ood > thr["hi"])), "n": int(len(ood))},
                     "raw_placebo": rates(raw, thr), "raw_placebo_ood": rates(raw_ood, thr),
                     "raw_placebo_under_oiexh_symmetric_lines": rates(rall, thr_oiexh),
                     "raw_t_mean_sd": [float(np.mean(rall[:, 1])), float(np.std(rall[:, 1], ddof=1))],
                     "bare_normal_t_on_raw_placebo": {"pass": float(np.mean(rall[:, 1] < -1.645)), "contra": float(np.mean(rall[:, 1] > 1.645)), "n": int(len(rall))},
                     "ideation_perm_on_raw_placebo": {"pass": id_pass / C.N_PERM_WORLDS, "contra": id_contra / C.N_PERM_WORLDS, "n": C.N_PERM_WORLDS, "n_perm": C.N_PERM}}
        tn_m[e] = {kk: np.round(v, 4).tolist() for kk, v in fin.items()}
        pw = {}
        for eff in C.EFFECTS_MEC:
            pA = float(np.mean(np.concatenate([C.resample_t(cc, 100, np.random.default_rng(C.SEED + 500 + j), delta=-eff) for j, cc in enumerate(fam_cc)]) < thr["lo"]))
            pB = []
            for Bd in C.REPAIR_B:
                tb, _ = C.repair_worlds(tm, labm, ym, blk, G, min(Bd, sp / 4), delta=-eff)
                if len(tb):
                    pB.append(float(np.mean(tb < thr["lo"])))
            pC = []
            for j in range(C.N_RAW):
                cb = C.contrast_blocks(blk, pl_lab[j][m], ym, G, C.ON, C.OFF)
                cb[1] -= eff * cb[0]
                pC.append(float(C.contrast_t(*cb)[1][0]) < thr["lo"])
            pC = float(np.mean(pC))
            pw[f"pass_at_-{eff}"] = min([pA, pC] + pB)
            pw[f"pass_at_-{eff}_by_family"] = {"placebo": pA, "placebo_raw": pC, **{f"repair_{Bd}": v for Bd, v in zip(C.REPAIR_B, pB, strict=False)}}
            pw[f"contra_at_+{eff}"] = float(np.mean(np.concatenate([C.resample_t(cc, 100, np.random.default_rng(C.SEED + 700 + j), delta=+eff) for j, cc in enumerate(fam_cc)]) > thr["hi"]))
        power_m[e] = pw
        C.log(f"[a] MEC {e}: G {G}, thr {thr} (OIEXH symmetric {thr_oiexh}), q {null_m[e]['family_q05_q95']}, shifts {nsh}, ood {null_m[e]['ood_resampled']}, "
              f"raw {null_m[e]['raw_placebo']}, raw_ood {null_m[e]['raw_placebo_ood']}, raw@oiexh {null_m[e]['raw_placebo_under_oiexh_symmetric_lines']}, "
              f"raw t {null_m[e]['raw_t_mean_sd']}, bare {null_m[e]['bare_normal_t_on_raw_placebo']}, ideation {null_m[e]['ideation_perm_on_raw_placebo']}, "
              f"power {({kk: v for kk, v in pw.items() if 'family' not in kk})}")
    for eff in C.EFFECTS_MEC:
        power_m[f"joint_IS_pass_at_-{eff}"] = float(np.prod([power_m[e][f"pass_at_-{eff}"] for e in C.IS]))
        power_m[f"joint_IS_pass_at_-{eff}_dchk22_haircut"] = 0.5 * power_m[f"joint_IS_pass_at_-{eff}"]
    out = {"symbols": st["symbols"], "n_closed": len(closed), "n_open": len(opened), "rb1_edge20": rb_e, "rb1_oiexh": rb_o, "r72_equals_oiexh": r72_eq,
           "grid_mapped": float((P["gi"] >= 0).mean()), "n_states": int(len(P["t"])), "rb1_replica": rb_r, "counts": cnt, "firing": fire,
           "btc_span_days": span_d, "null_mec": null_m, "power_mec": power_m, "placebo_shifts_days": shifts, "placebo_shifts_ood": shifts_ood,
           "challenge_version": __import__("ai_trader.desk.challenge", fromlist=["VERSION"]).VERSION}
    C.save("premise_a.json", out)
    C.save("premise_nulls.json", {"mec": tn_m})
    return out


# ============================================================================ assemble
def assemble() -> dict:
    pa, pb = C.load("premise_a.json"), C.load("premise_b.json")
    ac = pb["all_open_cards"]
    checks = {
        "stream_20": len(pa["symbols"]) == 20,
        "rb1_edge20_counts_exact": all(pa["rb1_edge20"][e]["closed"] == pa["rb1_edge20"][e]["closed_stored"] == RB1_E20[e]
                                       and pa["rb1_edge20"][e]["open"] == pa["rb1_edge20"][e]["open_stored"] for e in C.SEGS),
        "rb1_oiexh_state_counts_exact": all(v["equal"] for v in pa["rb1_oiexh"].values()),
        "r72_equals_oiexh_r72_every_state": bool(pa["r72_equals_oiexh"]),
        "rb1_named_cards_exact": len(pb["named"]) >= 2 and all(v["equal"] for v in pb["named"]),
        "rb1_flag_on_every_lake_rebuilt_card": ac["n_lake_only"] > 0 and ac["match_flag_lake_only"] == ac["n_lake_only"],
        "rb1_replica_equals_frozen_400": all(pa["rb1_replica"][k] == pa["rb1_replica"]["n"] == 400 for k in ("flag_equal", "beta_equal", "fav_equal", "gap_equal")),
        "grid_mapped_every_state": pa["grid_mapped"] == 1.0,
        "coverage_ge_0.98_E2_E3": all((pa["counts"][e]["coverage"] or 0) >= 0.98 for e in C.IS),
        "on_and_off_ge_300_states_per_IS_era": all(min(pa["counts"][e]["by_point_R72_finite"].values()) >= 300 for e in C.IS),
        "repair_worlds_ge_15_shifts": all(v["admissible_shifts"] >= 15 for e in C.SEGS for v in pa["null_mec"][e]["shifts"].values()),
        "mec_null_ood_le_0.06": all(pa["null_mec"][e]["ood_resampled"]["pass"] <= 0.06 and pa["null_mec"][e]["ood_resampled"]["contra"] <= 0.06 for e in C.SEGS),
        "raw_placebo_in_design_le_0.05": all(pa["null_mec"][e]["raw_placebo"]["pass"] <= 0.05 and pa["null_mec"][e]["raw_placebo"]["contra"] <= 0.05 for e in C.SEGS),
        "raw_placebo_ood_le_0.10": all(pa["null_mec"][e]["raw_placebo_ood"]["pass"] <= 0.10 and pa["null_mec"][e]["raw_placebo_ood"]["contra"] <= 0.10 for e in C.SEGS),
    }
    rel = ["data/research/edge20/premise_a.json", "data/research/oiexh/premise_a.json", "src/ai_trader/desk/challenge.py", "src/ai_trader/desk/public.py",
           "src/ai_trader/research/oiexh/common.py"]
    rel += [f"data/research/casclong/bn1h/{s}.parquet" for s in pa["symbols"]]
    out = {"id": "D-DRVEXT-P", "checks": checks, "all_pass": all(checks.values()), "n_checks": len(checks), "n_pass": sum(checks.values()),
           "registered": {"mec_reading": "t = D / se, D = mean R72(point on) - mean R72(point off) over the era's non-BTC states with finite R72, se CR1 over "
                                         "30-day state-time blocks (oiexh.common.contrast_t); supports iff D < 0 and t < lo; contradicts iff D > 0 and t > hi; "
                                         "lo / hi = premise_a.json null_mec[e].design_t",
                          "block_days": C.BLOCK_D},
           "power_mec": pa["power_mec"], "sha256": {r: C.sha_file(C.ROOT / r) for r in rel}}
    out["ip1"] = {"MEC-DRVEXT-R72-L": pa["power_mec"]["HO"][f"pass_at_-{C.EFFECT_MEC}"] < 0.5}
    C.save("premise.json", out)
    C.log("[assemble]", out["n_pass"], "/", out["n_checks"], {k: v for k, v in checks.items() if not v}, out["ip1"])
    return out


if __name__ == "__main__":
    for part in sys.argv[1:] or ["b", "a", "assemble"]:
        {"a": part_a, "b": part_b, "assemble": assemble}[part]()
