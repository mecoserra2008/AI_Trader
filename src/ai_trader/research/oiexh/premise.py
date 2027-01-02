"""D-OIEXH-P (OIEXH premise; descriptive): RB-1 reproductions, OI coverage, state counts by class (no R72 contrast), PS-1(d) nulls
and IP-1 power for MEC-OIEXH-R72 and OVL-OIEXH-EXIT-WS16, committed alone before registration and before any OIEXH statistic.

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.oiexh.premise b a assemble

b  RB-1 on stored desk cards: the card's OI block rebuilt by the desk's frozen challenge.oi_features + sigma_1h from the lake's Bybit
   1h OI (the last 200 snapshots with event_ts <= as_of, as Data.oi fetches them) and the lake's Bybit 1h bars (read_asof(as_of),
   200 days; when the lake was stale at as_of the card used REST klines: proxied by the lake's later rows, flagged) on every stored
   open card; three named cards (ENAUSDT long 2027-01-01 17:24 and 20:16, 'exhausting'; ENAUSDT long 2026-12-28 08:15) must match
   exactly (class, dln_oi_24h, fav_sig_24h).
a  RB-1: (i) EDGE20's stream and counts (closed 560 / 469 / 790 / 131) vs data/research/edge20/premise_a.json; (ii) FCROWD's P_funding
   firing counts (fired per era, longs / shorts, at the first close) from FCROWD's frozen premise code vs
   data/research/fcrowd/premise_a.json; (iii) common.card_series + klass (the vectorised replica used on history) equal the frozen
   oi_features / sigma_1h / oi_class on 400 random (symbol, 4h close, side) points of bn1h; (iv) klass equals oi_class on every state.
   Coverage and counts (no R72 contrast): OI coverage per symbol per era, states by class per era, OI_SUSPECT states, trades with an
   'exhausting' state, first 'exhausting' close per closed trade (the overlay's trigger; hours from entry).
   PS-1(d) MEC: (A) placebo worlds: every symbol's OI-change series shifted by the same whole number of days (>= 90, circular over its
   OI span; 40 shifts), real price side and real R72; per era the two classes' block sums are centred and resampled as whole 30-day
   blocks (250 per shift), both signs; (B) circular re-pairing worlds (TSTOPX's construction): the era's states in time order, R72
   re-paired to the labels by a circular shift admitted only when >= 95 % of re-paired states are >= B days apart (B 30 / 90, capped
   at a quarter of the era's span), both signs. Registered lines: lo = the smallest q05, hi = the largest q95 of t over the families.
   Out-of-design check on 20 fresh shifts (resampled) and on the raw placebo worlds; the ideation's within-trade 30-day-block label
   permutation on the 60 raw placebo worlds (its false rates). IP-1 power at D = -0.10 / -0.20 / -0.30 (pre-stated -0.20).
   PS-1(d) OVL: FCROWD's construction with the OI trigger: EDGE20's real-noise worlds regenerated with EDGE20's seeds (thresholds must
   come back exactly) and placebo-structure worlds (the same 40 shifts; per-trade d centred per era; 250 block resamples; both signs).
assemble  checks, the registered choices, sha256 of the inputs -> premise.json.
"""

from __future__ import annotations

import json
import math
import sys
from datetime import UTC, datetime, timedelta

import numpy as np

from ai_trader.research.edge20 import book as B
from ai_trader.research.edge20 import common as E20

from . import common as C

CARDS3 = (("20270101T2016Z.json", "ENAUSDT"), ("20261230T1215Z.json", "ENAUSDT"), ("20261230T2015Z.json", "SUIUSDT"))
RB1_E20 = {"E1": 560, "E2": 469, "E3": 790, "HO": 131}


def _load():
    st = B.stream()
    closed, opened = B.walk(st)
    C.log(f"[premise] stream {len(st['symbols'])} symbols; closed {len(closed)}, open {len(opened)}")
    return st, closed, opened


# ============================================================================ b: stored cards
def _dt(x) -> datetime:
    return x if isinstance(x, datetime) else datetime.fromisoformat(str(x))


def part_b() -> dict:
    import polars as pl

    from ai_trader.desk import challenge as CH
    from ai_trader.storage.lake import Lake

    cards = []
    for f in sorted(C.CARD_DIR.glob("2*.json")):
        c = json.loads(f.read_text(encoding="utf-8"))
        for k in c.get("cards") or []:
            oi0 = (k.get("positioning") or {}).get("oi")
            if k.get("kind") == "open" and isinstance(oi0, dict):
                cards.append((f.name, k))
    syms = sorted({k["symbol"] for _, k in cards})
    lk = Lake()
    lk.con.execute("SET threads = 1")
    lk.con.execute("SET memory_limit = '512MB'")
    now = datetime.now(UTC)
    t_first = min(_dt(k["as_of"]) for _, k in cards)
    oi = lk.read_asof("open_interest", now, symbols=syms, start=t_first - timedelta(days=12), filters={"venue": "bybit", "interval": "1h"},
                      columns=["symbol", "event_ts", "open_interest", "known_ts"])
    bars = lk.read_asof("bars", now, symbols=syms, start=t_first - timedelta(days=BAR_PAD), filters={"venue": "bybit", "price_type": "last", "freq": "1h"},
                        columns=["symbol", "event_ts", "close_ts", "open", "high", "low", "close", "volume", "known_ts"])
    oi4 = lk.read_asof("open_interest", now, symbols=syms, start=t_first - timedelta(days=12), filters={"venue": "bybit", "interval": "4h"},
                       columns=["symbol", "event_ts", "open_interest", "known_ts"])
    C.log(f"[b] {len(cards)} open cards, {len(syms)} symbols; lake OI rows 1h {oi.height}, 4h {oi4.height}, bars {bars.height}")
    oig = {s[0]: g.sort("event_ts") for s, g in oi.group_by(["symbol"])}
    oig4 = {s[0]: g.sort("event_ts") for s, g in oi4.group_by(["symbol"])}
    bg = {s[0]: g.drop("symbol").sort("event_ts") for s, g in bars.group_by(["symbol"])}
    res = {"n": 0, "no_lake_oi": 0, "rest_proxy": 0, "match_class": 0, "match_dln": 0, "match_fav": 0, "match_all": 0, "mismatch": [],
           "stored_classes": {}, "n_suspect_stored": 0, "n_suspect_rebuilt": 0}
    three = {}
    for fname, k in cards:
        s = k["symbol"]
        as_of = _dt(k["as_of"])
        side = 1 if k["side"] == "long" else -1
        st = k["positioning"]["oi"]
        lab0 = st.get("read_24h") or st.get("status")
        res["stored_classes"][str(lab0).split(":")[0].split(" (")[0]] = res["stored_classes"].get(str(lab0).split(":")[0].split(" (")[0], 0) + 1
        res["n_suspect_stored"] += int("suspect" in st)
        b = bg.get(s)
        o, oisrc = oig.get(s), "1h"
        last0 = _dt(st["last_ts"]) if st.get("last_ts") else None
        if o is None or o.filter(pl.col("event_ts") <= as_of).height == 0 or o.filter(pl.col("event_ts") <= as_of)["event_ts"].max() != last0:
            o, oisrc = oig4.get(s), "4h"   # the 4h snapshots equal the 1h snapshot at the same timestamp: usable when the card's t1 is on the 4h grid
            if o is not None and (last0 is None or last0.hour % 4 or o.filter(pl.col("event_ts") <= as_of).height == 0
                                  or o.filter(pl.col("event_ts") <= as_of)["event_ts"].max() != last0):
                o = None
        if o is None or b is None:
            res["no_lake_oi"] += 1
            continue
        res[f"oi_{oisrc}"] = res.get(f"oi_{oisrc}", 0) + 1
        o = o.filter(pl.col("event_ts") <= as_of).tail(C.OI_PRINTS).select(pl.col("event_ts"), pl.col("open_interest").alias("oi"))
        o = o.with_columns(pl.lit(as_of).cast(pl.Datetime("us", "UTC")).alias("known_ts"), pl.col("event_ts").cast(pl.Datetime("us", "UTC")))
        b1 = b.filter((pl.col("known_ts") <= as_of) & (pl.col("event_ts") >= as_of - timedelta(days=C.BAR_DAYS)))
        hour = as_of.replace(minute=0, second=0, microsecond=0)
        src = "lake"
        if b1.height < 72 or b1["close_ts"].max() < hour - timedelta(hours=1):
            b1 = b.filter(pl.col("close_ts") <= as_of).tail(1000)
            src = "rest_proxy"
            res["rest_proxy"] += 1
        b1 = b1.with_columns(pl.col("close_ts").cast(pl.Datetime("us", "UTC")), pl.col("event_ts").cast(pl.Datetime("us", "UTC")))
        s1 = CH.sigma_1h(b1)
        s24 = s1 * math.sqrt(24) if s1 else None
        r = CH.oi_features(o, b1, as_of, side, s24)
        lab1 = r.get("read_24h") or r.get("status")
        res["n_suspect_rebuilt"] += int("suspect" in r)
        mc = str(lab1).split(":")[0] == str(lab0).split(":")[0]
        md = r.get("dln_oi_24h") == st.get("dln_oi_24h")
        mf = r.get("fav_sig_24h") == st.get("fav_sig_24h")
        res["n"] += 1
        res["match_class"] += int(mc)
        res["match_dln"] += int(md)
        res["match_fav"] += int(mf)
        res["match_all"] += int(mc and md and mf)
        if not (mc and md and mf) and len(res["mismatch"]) < 15:
            res["mismatch"].append({"file": fname, "symbol": s, "src": src, "oi_src": oisrc, "stored": {x: st.get(x) for x in ("last_ts", "dln_oi_24h", "fav_sig_24h", "dln_px_24h")},
                                    "rebuilt": {x: r.get(x) for x in ("last_ts", "dln_oi_24h", "fav_sig_24h", "dln_px_24h")},
                                    "stored_class": str(lab0).split(":")[0], "rebuilt_class": str(lab1).split(":")[0]})
        if (fname, s) in CARDS3:
            three[f"{fname}|{s}"] = {"side": k["side"], "as_of": k["as_of"], "src": src, "oi_src": oisrc,
                                     "stored": {x: st.get(x) for x in ("last_ts", "dln_oi_24h", "dln_px_24h", "fav_sig_24h")} | {"class": str(lab0).split(":")[0]},
                                     "rebuilt": {x: r.get(x) for x in ("last_ts", "dln_oi_24h", "dln_px_24h", "fav_sig_24h")} | {"class": str(lab1).split(":")[0]},
                                     "points": (k.get("points") or {}).get("P_oi"),
                                     "equal": bool(mc and md and mf)}
    out = {"three": three, "all_open_cards": res}
    C.log("[b] three", json.dumps(three, default=str))
    C.log("[b] all", {kk: v for kk, v in res.items() if kk != "mismatch"})
    C.save("premise_b.json", out)
    return out


BAR_PAD = 215


# ============================================================================ a
def rb1_replica(st: dict, oi: dict, series: dict, rng) -> dict:
    """card_series + fav_of + klass vs the frozen oi_features / sigma_1h / oi_class on random (symbol, 4h close, side) points."""
    import polars as pl

    from ai_trader.desk import challenge as CH

    n, cls_eq, dln_eq, fav_eq, s24_eq, bad = 0, 0, 0, 0, 0, []
    syms = [s for s in st["symbols"] if oi[s] is not None]
    for _ in range(400):
        s = syms[int(rng.integers(0, len(syms)))]
        d, o = st["data"][s], oi[s]
        cm = np.asarray(d["close_ms"], np.int64)
        okc = np.flatnonzero((cm > o["ts"][0] + 10 * C.DAY) & (cm < C.BN_END))
        i = int(okc[int(rng.integers(0, len(okc)))])
        t = int(cm[i])
        side = 1 if rng.random() < 0.5 else -1
        as_of = datetime.fromtimestamp(t / 1000, UTC)
        j = int(np.searchsorted(o["known"], t, side="right"))
        a = max(0, j - C.OI_PRINTS)
        tz = pl.Datetime("us", "UTC")
        odf = pl.DataFrame({"event_ts": o["ts"][a:j], "oi": o["oi"][a:j], "known_ts": o["known"][a:j]}).with_columns(
            pl.col("event_ts").cast(pl.Datetime("ms", "UTC")).cast(tz), pl.col("known_ts").cast(pl.Datetime("ms", "UTC")).cast(tz))
        p = d["path"]
        pts = np.asarray(p["ts"], np.int64)
        m = (pts + C.H1 <= t) & (pts >= t - C.BAR_DAYS * C.DAY)
        bdf = pl.DataFrame({"close_ts": pts[m] + C.H1, "close": np.asarray(p["c"], float)[m]}).with_columns(
            pl.col("close_ts").cast(pl.Datetime("ms", "UTC")).cast(tz))
        s1 = CH.sigma_1h(bdf) if bdf.height >= 30 else None
        s24 = s1 * math.sqrt(24) if s1 else None
        ref = CH.oi_features(odf, bdf, as_of, side, s24) if bdf.height >= 30 else {"status": "no 1h bars"}
        k_ref = C.klass_frozen(ref.get("fav_sig_24h"), ref.get("dln_oi_24h"))
        se = series[s]
        fav = C.fav_of(se["dpx24"][i:i + 1], se["s24"][i:i + 1], side)[0]
        dln = se["dln24"][i]
        k_me = int(C.klass(np.asarray([fav]), np.asarray([dln]))[0])
        n += 1
        cls_eq += int(k_me == k_ref)
        r_d = ref.get("dln_oi_24h")
        dln_eq += int((r_d is None and not np.isfinite(dln)) or (r_d is not None and np.isfinite(dln) and r_d == dln))
        r_f = ref.get("fav_sig_24h")
        fav_eq += int((r_f is None and not np.isfinite(fav)) or (r_f is not None and np.isfinite(fav) and r_f == fav))
        s24_eq += int((s24 is None and not np.isfinite(se["s24"][i])) or (s24 is not None and abs(s24 - se["s24"][i]) < 1e-15))
        if k_me != k_ref and len(bad) < 10:
            bad.append({"symbol": s, "t": C.iso(t), "side": side, "ref": {x: ref.get(x) for x in ("dln_oi_24h", "fav_sig_24h", "status", "suspect")},
                        "mine": {"dln": None if not np.isfinite(dln) else float(dln), "fav": None if not np.isfinite(fav) else float(fav)}})
    return {"n": n, "class_equal": cls_eq, "dln_equal": dln_eq, "fav_equal": fav_eq, "s24_equal": s24_eq, "mismatch": bad}


def _blocks(t: np.ndarray, e: str) -> tuple[np.ndarray, int]:
    lo, _ = C.ERAS[e]
    blk = C.block_ids(t, lo)
    _, inv = np.unique(blk, return_inverse=True)
    return inv, int(inv.max() + 1) if len(inv) else 0


def placebo_dln(st: dict, series: dict, k: int) -> dict:
    return {s: C.shift_series(series[s]["dln24"], series[s]["oi_ok"], k) for s in st["symbols"]}


def repair_worlds(t: np.ndarray, lab: np.ndarray, y: np.ndarray, blk: np.ndarray, G: int, B_days: float, rng, delta: float = 0.0) -> tuple[np.ndarray, int]:
    """Circular re-pairing of y (in time order) against the real labels; t of every admissible shift on a grid (delta added to the
    class-A states' y after re-pairing, for power)."""
    o = np.argsort(t, kind="stable")
    tt, ll, yy, bb = t[o], lab[o], y[o], blk[o]
    n = len(tt)
    if n < 10:
        return np.zeros(0), 0
    grid = np.unique(np.linspace(1, n - 1, min(C.N_REPAIR_GRID, n - 1)).astype(int))
    out = []
    for m in grid:
        sep = np.abs(np.roll(tt, -m) - tt) >= B_days * C.DAY
        if sep.mean() < 0.95:
            continue
        yk = np.roll(yy, -m) + delta * (ll == C.EXH)
        cb = C.contrast_blocks(bb, ll, yk, G)
        out.append(float(C.contrast_t(*cb)[1][0]))
    return np.asarray(out), len(out)


def part_a() -> dict:
    from ai_trader.agent import trend_sleeves as TS
    from ai_trader.research.fcrowd import premise as FP

    rng = np.random.default_rng(C.SEED)
    st, closed, opened = _load()
    costs = TS._costs()
    # ---- RB-1 (i): EDGE20's counts
    pa20 = json.loads((C.ROOT / "data" / "research" / "edge20" / "premise_a.json").read_text(encoding="utf-8"))
    ent = np.asarray([t["entry_ms"] for t in closed], np.int64)
    rb_e = {e: {"closed": int(((ent >= C.ERAS[e][0]) & (ent < C.ERAS[e][1])).sum()), "closed_stored": pa20["counts"][e]["closed"],
                "open": sum(C.ERAS[e][0] <= o["entry_ms"] < C.ERAS[e][1] for o in opened), "open_stored": pa20["counts"][e]["open"]} for e in C.SEGS}
    C.log("[a] RB-1 EDGE20 counts", rb_e)
    # ---- RB-1 (ii): FCROWD's firing counts from its frozen premise code
    fund = {s: C.load_funding(s) for s in st["symbols"]}
    rows_f, _ = FP.per_trade(st, closed, fund, costs)
    cnt_f = FP.counts(rows_f)
    paf = json.loads((C.ROOT / "data" / "research" / "fcrowd" / "premise_a.json").read_text(encoding="utf-8"))
    keys_f = ("closed", "fired", "fired_long", "fired_short", "fired_at_first_close", "hours_to_fire_q25_q50_q75", "arm_90d_window_fired")
    rb_f = {e: {k: [cnt_f[e][k], paf["counts"][e][k]] for k in keys_f} for e in C.SEGS}
    C.log("[a] RB-1 FCROWD counts", rb_f)
    # ---- the card's OI series per symbol
    oi = {s: C.load_oi(s) for s in st["symbols"]}
    series = {s: C.card_series(np.asarray(st["data"][s]["close_ms"], np.int64), oi[s], st["data"][s]["path"]) for s in st["symbols"]}
    C.log("[a] series built")
    rb_r = rb1_replica(st, oi, series, rng)
    C.log("[a] RB-1 replica", {k: v for k, v in rb_r.items() if k != "mismatch"}, rb_r["mismatch"][:3])
    # ---- coverage per symbol per era (4h closes with a scored dln24)
    cov = {}
    for s in st["symbols"]:
        cm = np.asarray(st["data"][s]["close_ms"], np.int64)
        se = series[s]
        cov[s] = {"oi_first": None if oi[s] is None else C.iso(oi[s]["ts"][0]), "oi_rows": 0 if oi[s] is None else int(len(oi[s]["ts"]))}
        for e in C.SEGS:
            m = (cm >= C.ERAS[e][0]) & (cm < C.ERAS[e][1])
            cov[s][e] = {"closes": int(m.sum()), "dln24_scored": float(np.isfinite(se["dln24"][m]).mean()) if m.any() else None,
                         "suspect": int(se["suspect"][m].sum())}
    # ---- the open-state panel (R72 computed in memory for the null worlds only)
    trades = closed + opened
    P = C.panel(st, trades, series)
    era = C.era_of(P["t"])
    # frozen oi_class on every state
    k_frozen = np.asarray([C.klass_frozen(None if not np.isfinite(f) else float(f), None if not np.isfinite(x) else float(x))
                           for f, x in zip(P["fav"], P["dln"], strict=True)], np.int8)
    klass_eq = int((k_frozen == P["lab"]).sum())
    susp_state = np.zeros(len(P["t"]), bool)
    for n_s, s in enumerate(st["symbols"]):
        m = P["sym"] == n_s
        susp_state[m] = series[s]["suspect"][P["idx"][m]]
    cnt = {}
    for e in C.SEGS:
        m = era == e
        tr_e = np.unique(P["trade"][m])
        cnt[e] = {"states": int(m.sum()), "trades": int(len(tr_e)), "R72_finite": int(np.isfinite(P["R72"][m]).sum()),
                  "by_class": {C.LABELS[k]: int(((P["lab"] == k) & m).sum()) for k in C.LABELS},
                  "by_class_R72_finite": {C.LABELS[k]: int(((P["lab"] == k) & m & np.isfinite(P["R72"])).sum()) for k in (C.EXH, C.FUEL)},
                  "oi_suspect_states": int((susp_state & m).sum()),
                  "class_coverage": float((P["lab"][m] != C.NA).mean()) if m.any() else None,
                  "trades_with_exhausting": int(len(np.unique(P["trade"][m & (P["lab"] == C.EXH)]))),
                  "trades_with_fuelled": int(len(np.unique(P["trade"][m & (P["lab"] == C.FUEL)]))),
                  "blocks": int(len(np.unique(C.block_ids(P["t"][m], C.ERAS[e][0])))) if m.any() else 0,
                  "longs_exh_fuel": [int(((P["lab"] == k) & m & (P["side"] > 0)).sum()) for k in (C.EXH, C.FUEL)]}
    C.log("[a] counts", cnt)
    # ---- overlay: per closed trade the first 'exhausting' close (>= 24 h), counts only
    rows = []
    for t in closed:
        s = t["symbol"]
        d = st["data"][s]
        mk = C.trade_marks(t, d, fund[s], costs)
        rows.append({"tr": t, "mk": mk})

    def ovl_fires(dln_by_sym: dict) -> list[int | None]:
        out = []
        for r in rows:
            t, mk = r["tr"], r["mk"]
            se = series[t["symbol"]]
            ix = mk["idx"]
            lab = C.klass(C.fav_of(se["dpx24"][ix], se["s24"][ix], int(t["side"])), dln_by_sym[t["symbol"]][ix])
            ok = (lab == C.EXH) & (mk["t"] - int(t["entry_ms"]) >= C.MIN_AGE_H * C.H1)
            out.append(C.first_fire(ok))
        return out

    real_dln = {s: series[s]["dln24"] for s in st["symbols"]}
    fires = ovl_fires(real_dln)
    ovl_cnt = {}
    for e in C.SEGS:
        ix = np.flatnonzero((ent >= C.ERAS[e][0]) & (ent < C.ERAS[e][1]))
        fr = [fires[i] for i in ix]
        side = np.asarray([closed[i]["side"] for i in ix])
        fb = np.asarray([k is not None for k in fr])
        hrs = [float(rows[i]["mk"]["t"][k] - closed[i]["entry_ms"]) / C.H1 for i, k in zip(ix, fr, strict=True) if k is not None]
        ovl_cnt[e] = {"closed": int(len(ix)), "fired": int(fb.sum()), "fired_long": int((fb & (side > 0)).sum()), "fired_short": int((fb & (side < 0)).sum()),
                      "hours_to_fire_q25_q50_q75": [float(np.percentile(hrs, q)) for q in (25, 50, 75)] if hrs else None}
    C.log("[a] overlay counts", ovl_cnt)
    # ---- PS-1(d) shifts
    span = {s: int(series[s]["oi_ok"].sum() // 6) for s in st["symbols"]}
    min_span = min(v for v in span.values() if v > 0)
    shifts = [int(x) for x in rng.integers(C.PLACEBO_MIN_D, max(C.PLACEBO_MIN_D + 1, min_span - C.PLACEBO_MIN_D), size=C.N_PLACEBO)]
    shifts_ood = [int(x) for x in np.random.default_rng(C.SEED + 999).integers(C.PLACEBO_MIN_D, max(C.PLACEBO_MIN_D + 1, min_span - C.PLACEBO_MIN_D), size=C.N_PLACEBO_OOD)]
    pl_lab, pl_fires = [], []
    for k in shifts + shifts_ood:
        sh = placebo_dln(st, series, k)
        dl = np.empty(len(P["t"]))
        for n_s, s in enumerate(st["symbols"]):
            m = P["sym"] == n_s
            dl[m] = sh[s][P["idx"][m]]
        pl_lab.append(C.klass(P["fav"], dl))
        pl_fires.append(ovl_fires(sh))
    C.log("[a] placebo labels built", len(pl_lab))
    # ---- MEC nulls per era
    y = P["R72"]
    null_m, power_m, tn_m = {}, {}, {}
    for k_e, e in enumerate(C.SEGS):
        m = era == e
        blk, G = _blocks(P["t"][m], e)
        ym, tm, labm = y[m], P["t"][m], P["lab"][m]
        rng_e = np.random.default_rng(C.SEED + 300 + k_e)
        fam, fam_cc = {}, []
        tA = []
        for j in range(C.N_PLACEBO):
            cc = C.centred(C.contrast_blocks(blk, pl_lab[j][m], ym, G))
            fam_cc.append(cc)
            tA.append(C.resample_t(cc, C.N_BOOT_PLACEBO, rng_e))
        tA = np.concatenate(tA)
        fam["placebo"] = np.concatenate([tA, -tA])
        span_d = (tm.max() - tm.min()) / C.DAY if m.any() else 0
        nsh = {}
        for Bd in C.REPAIR_B:
            Bc = min(Bd, span_d / 4)
            tb, nk = repair_worlds(tm, labm, ym, blk, G, Bc, rng_e)
            fam[f"repair_{Bd}"] = np.concatenate([tb, -tb])
            nsh[f"repair_{Bd}"] = {"B_days": float(Bc), "admissible_shifts": nk}
        # amendment (premise, before registration): the raw placebo worlds (the 40 in-design shifts, not resampled, both signs) are a
        # family too (all 60 shifts): on the first run the resampled family alone left 6 / 60 raw placebo worlds below lo in E3 and 5 / 60
        # above hi in HO; with only the 40 in-design raw worlds E3 still had 6 / 60 (second run), so all 60 enter the lines
        raw = []
        for j in range(C.N_PLACEBO + C.N_PLACEBO_OOD):
            cb = C.contrast_blocks(blk, pl_lab[j][m], ym, G)
            D_, t_ = C.contrast_t(*cb)
            raw.append((float(D_[0]), float(t_[0])))
        raw = np.asarray(raw)
        fam["placebo_raw"] = np.concatenate([raw[:, 1], -raw[:, 1]])   # all 60 raw worlds (the 40 in-design + the 20 fresh shifts)
        fin = {kk: v[np.isfinite(v)] for kk, v in fam.items()}
        thr = {"hi": float(max(np.percentile(v, 95) for v in fin.values() if len(v))), "lo": float(min(np.percentile(v, 5) for v in fin.values() if len(v)))}
        # out-of-design: fresh shifts resampled, and raw placebo worlds (in-design 40 + fresh 20)
        ood = []
        for j in range(C.N_PLACEBO, C.N_PLACEBO + C.N_PLACEBO_OOD):
            cc = C.centred(C.contrast_blocks(blk, pl_lab[j][m], ym, G))
            ood.append(C.resample_t(cc, 100, rng_e))
        ood = np.concatenate(ood)
        ood = np.concatenate([ood, -ood])
        # the ideation's rule on the raw placebo worlds: within-trade 30-day-block permutation, one-sided 5 %
        grp = P["trade"][m] * 1000 + blk
        id_pass = id_contra = 0
        for j in range(C.N_PLACEBO + C.N_PLACEBO_OOD):
            Dp = C.perm_within(grp, pl_lab[j][m], ym, rng_e)
            D0 = raw[j, 0]
            Dp = Dp[np.isfinite(Dp)]
            if not np.isfinite(D0) or len(Dp) == 0:
                continue
            p_lo = (1 + np.sum(Dp <= D0)) / (len(Dp) + 1)
            p_hi = (1 + np.sum(Dp >= D0)) / (len(Dp) + 1)
            id_pass += int(D0 < 0 and p_lo < 0.05)
            id_contra += int(D0 > 0 and p_hi < 0.05)
        nraw = len(raw)
        null_m[e] = {"design_t": thr, "blocks": G, "states": int(m.sum()), "shifts": nsh,
                     "family_q05_q95": {kk: [float(np.percentile(v, 5)), float(np.percentile(v, 95))] for kk, v in fin.items() if len(v)},
                     "false_pass_in_design": {kk: float(np.mean((v < thr["lo"]))) for kk, v in fin.items() if len(v)},
                     "false_contra_in_design": {kk: float(np.mean((v > thr["hi"]))) for kk, v in fin.items() if len(v)},
                     "ood_resampled": {"pass": float(np.mean(ood < thr["lo"])), "contra": float(np.mean(ood > thr["hi"])), "n": int(len(ood))},
                     "raw_placebo": {"pass": float(np.mean((raw[:, 0] < 0) & (raw[:, 1] < thr["lo"]))), "contra": float(np.mean((raw[:, 0] > 0) & (raw[:, 1] > thr["hi"]))), "n": nraw},
                     "raw_placebo_ood": {"pass": float(np.mean((raw[C.N_PLACEBO:, 0] < 0) & (raw[C.N_PLACEBO:, 1] < thr["lo"]))),
                                         "contra": float(np.mean((raw[C.N_PLACEBO:, 0] > 0) & (raw[C.N_PLACEBO:, 1] > thr["hi"]))), "n": C.N_PLACEBO_OOD},
                     "ideation_perm_on_raw_placebo": {"pass": id_pass / nraw, "contra": id_contra / nraw, "n": nraw, "n_perm": C.N_PERM}}
        tn_m[e] = {kk: np.round(v, 4).tolist() for kk, v in fin.items()}
        pw = {}
        for eff in C.EFFECTS_MEC:
            pA = float(np.mean(np.concatenate([C.resample_t(cc, 100, np.random.default_rng(C.SEED + 500 + j), delta=-eff) for j, cc in enumerate(fam_cc)]) < thr["lo"]))
            pB = []
            for Bd in C.REPAIR_B:
                Bc = min(Bd, span_d / 4)
                tb, _ = repair_worlds(tm, labm, ym, blk, G, Bc, rng_e, delta=-eff)
                if len(tb):
                    pB.append(float(np.mean(tb < thr["lo"])))
            pw[f"pass_at_-{eff}"] = min([pA] + pB)
            pw[f"pass_at_-{eff}_by_family"] = {"placebo": pA, **{f"repair_{Bd}": v for Bd, v in zip(C.REPAIR_B, pB, strict=False)}}
            cA = float(np.mean(np.concatenate([C.resample_t(cc, 100, np.random.default_rng(C.SEED + 700 + j), delta=+eff) for j, cc in enumerate(fam_cc)]) > thr["hi"]))
            pw[f"contra_at_+{eff}"] = cA
        power_m[e] = pw
        C.log(f"[a] MEC {e}: G {G}, thr {thr}, q {null_m[e]['family_q05_q95']}, shifts {nsh}, ood {null_m[e]['ood_resampled']}, raw {null_m[e]['raw_placebo']}, "
              f"ideation {null_m[e]['ideation_perm_on_raw_placebo']}, power {({kk: v for kk, v in pw.items() if 'family' not in kk})}")
    for eff in C.EFFECTS_MEC:
        power_m[f"joint_IS_pass_at_-{eff}"] = float(np.prod([power_m[e][f"pass_at_-{eff}"] for e in C.IS]))
    # ---- OVL nulls per era (FCROWD's construction)
    pa_e20 = pa20["null"]
    null_o, power_o, tn_o = {}, {}, {}
    R_own = np.asarray([C.exit_r(r["mk"], None) for r in rows], float)
    pl_d = [np.asarray([C.exit_r(r["mk"], k) for r, k in zip(rows, f, strict=True)], float) - R_own for f in pl_fires[:C.N_PLACEBO]]
    for k_e, e in enumerate(C.SEGS):
        lo, hi = C.ERAS[e]
        m = (ent >= lo) & (ent < hi)
        blk = C.block_ids(ent[m], lo)
        _, inv = np.unique(blk, return_inverse=True)
        n_b = np.bincount(inv).astype(float)
        R = np.asarray([t["net_r"] for t in closed], float)[m]
        fam_t, fam_W = {}, {}
        for sgn, name in ((-1.0, "left"), (1.0, "right")):
            d_b = np.bincount(inv, weights=sgn * (R - R.mean()))
            W, Wn = C.boot_worlds(d_b, n_b, 1000, np.random.default_rng(E20.SEED + 100 + 10 * k_e + (sgn > 0)))
            fam_W[f"edge20_{name}"] = (W, Wn)
            fam_t[f"edge20_{name}"] = C.t_stat(W, Wn)[1]
        thr20 = C.design_thresholds([fam_t["edge20_left"], fam_t["edge20_right"]])
        rb_thr = {"hi": thr20["hi"], "hi_stored": pa_e20[e]["design_t"]["hi"], "lo": thr20["lo"], "lo_stored": pa_e20[e]["design_t"]["lo"]}
        rng_p = np.random.default_rng(C.SEED + 200 + k_e)
        for sgn, name in ((-1.0, "left"), (1.0, "right")):
            Ws, Wns = [], []
            for dv in pl_d:
                x = dv[m]
                d_b = np.bincount(inv, weights=sgn * (x - x.mean()))
                W, Wn = C.boot_worlds(d_b, n_b, C.N_BOOT_PLACEBO, rng_p)
                Ws.append(W)
                Wns.append(Wn)
            W, Wn = np.vstack(Ws), np.vstack(Wns)
            fam_W[f"placebo_{name}"] = (W, Wn)
            fam_t[f"placebo_{name}"] = C.t_stat(W, Wn)[1]
        thr = C.design_thresholds(list(fam_t.values()))
        pl_rate = [float(np.mean([f is not None for f, mm in zip(fs, m, strict=True) if mm])) for fs in pl_fires[:C.N_PLACEBO]]
        Wl, Wln = fam_W["placebo_left"]
        Wr, Wrn = fam_W["placebo_right"]
        sel = rng_p.choice(len(Wl), size=300, replace=False)
        Pf = E20.calib_p(Wl[sel], Wln[sel], rng_p, "flip", 1000)
        Pfr = E20.calib_p(Wr[sel], Wrn[sel], rng_p, "flip", 1000)
        null_o[e] = {"design_t": thr, "edge20_thresholds_regenerated": rb_thr, "blocks": int(len(n_b)), "n": int(m.sum()),
                     "family_q05_q95": {kk: [float(np.percentile(v, 5)), float(np.percentile(v, 95))] for kk, v in fam_t.items()},
                     "false_pass": {kk: float(np.mean(v > thr["hi"])) for kk, v in fam_t.items()},
                     "false_contra": {kk: float(np.mean(v < thr["lo"])) for kk, v in fam_t.items()},
                     "flip_0.05_placebo": {"left": E20.rates(Pf, 0.05), "right": E20.rates(Pfr, 0.05)},
                     "placebo_fire_rate_q05_q50_q95": [float(np.percentile(pl_rate, q)) for q in (5, 50, 95)],
                     "real_fire_rate": ovl_cnt[e]["fired"] / max(ovl_cnt[e]["closed"], 1)}
        tn_o[e] = {kk: np.round(v, 5).tolist() for kk, v in fam_t.items()}
        pw = {}
        for eff in C.EFFECTS_OVL:
            ps, cs = [], []
            for kk, (W, Wn) in fam_W.items():
                ps.append(float(np.mean(C.t_stat(W + eff * Wn, Wn)[1] > thr["hi"])))
                cs.append(float(np.mean(C.t_stat(W - eff * Wn, Wn)[1] < thr["lo"])))
            pw[f"pass_at_+{eff}"] = min(ps)
            pw[f"contra_at_-{eff}"] = min(cs)
            pw[f"contra_at_-{eff}_by_family"] = dict(zip(fam_W, cs, strict=True))
        power_o[e] = pw
        C.log(f"[a] OVL {e}: thr {thr['lo']:.3f}/{thr['hi']:.3f} (EDGE20 {rb_thr}); flip placebo {null_o[e]['flip_0.05_placebo']}; fire real {null_o[e]['real_fire_rate']:.3f} "
              f"placebo {null_o[e]['placebo_fire_rate_q05_q50_q95']}; power {({kk: v for kk, v in pw.items() if 'family' not in kk})}")
    out = {"symbols": st["symbols"], "n_closed": len(closed), "n_open": len(opened), "costs": costs, "rb1_edge20": rb_e, "rb1_fcrowd": rb_f,
           "rb1_replica": rb_r, "klass_equal_frozen": {"equal": klass_eq, "n": int(len(P["t"]))}, "coverage": cov, "counts": cnt, "overlay_counts": ovl_cnt,
           "null_mec": null_m, "power_mec": power_m, "null_ovl": null_o, "power_ovl": power_o, "placebo_shifts_days": shifts, "placebo_shifts_ood": shifts_ood,
           "challenge_version": __import__("ai_trader.desk.challenge", fromlist=["VERSION"]).VERSION}
    C.save("premise_a.json", out)
    C.save("premise_nulls.json", {"mec": tn_m, "ovl": tn_o})
    return out


# ============================================================================ assemble
def assemble() -> dict:
    pa, pb = C.load("premise_a.json"), C.load("premise_b.json")
    checks = {
        "stream_20": len(pa["symbols"]) == 20,
        "rb1_edge20_counts_exact": all(pa["rb1_edge20"][e]["closed"] == pa["rb1_edge20"][e]["closed_stored"] == RB1_E20[e]
                                       and pa["rb1_edge20"][e]["open"] == pa["rb1_edge20"][e]["open_stored"] for e in C.SEGS),
        "rb1_fcrowd_firing_counts_exact": all(v[0] == v[1] for e in C.SEGS for v in pa["rb1_fcrowd"][e].values()),
        "rb1_three_cards_exact": len(pb["three"]) == 3 and all(v["equal"] for v in pb["three"].values()),
        "rb1_replica_equals_frozen": pa["rb1_replica"]["class_equal"] == pa["rb1_replica"]["n"] == 400
                                     and pa["rb1_replica"]["dln_equal"] == 400 and pa["rb1_replica"]["fav_equal"] == 400,
        "klass_equals_oi_class_on_every_state": pa["klass_equal_frozen"]["equal"] == pa["klass_equal_frozen"]["n"],
        "class_coverage_ge_0.90_E2_E3": all((pa["counts"][e]["class_coverage"] or 0) >= 0.90 for e in C.IS),
        "exhausting_and_fuelled_ge_300_states_per_IS_era": all(min(pa["counts"][e]["by_class_R72_finite"].values()) >= 300 for e in C.IS),
        "repair_worlds_ge_15_shifts": all(v["admissible_shifts"] >= 15 for e in C.SEGS for v in pa["null_mec"][e]["shifts"].values()),
        "mec_null_ood_le_0.06": all(pa["null_mec"][e]["ood_resampled"]["pass"] <= 0.06 and pa["null_mec"][e]["ood_resampled"]["contra"] <= 0.06 for e in C.SEGS),
        "rb1_edge20_thresholds_exact": all(abs(pa["null_ovl"][e]["edge20_thresholds_regenerated"]["hi"] - pa["null_ovl"][e]["edge20_thresholds_regenerated"]["hi_stored"]) < 1e-9
                                           and abs(pa["null_ovl"][e]["edge20_thresholds_regenerated"]["lo"] - pa["null_ovl"][e]["edge20_thresholds_regenerated"]["lo_stored"]) < 1e-9
                                           for e in C.SEGS),
        "ovl_design_null_calibrated": all(max(pa["null_ovl"][e]["false_pass"].values()) <= 0.05 and max(pa["null_ovl"][e]["false_contra"].values()) <= 0.05 for e in C.SEGS),
        "ovl_fires_ge_30_per_IS_era": all(pa["overlay_counts"][e]["fired"] >= 30 for e in C.IS),
    }
    rel = ["data/research/edge20/premise_a.json", "data/research/fcrowd/premise_a.json", "src/ai_trader/desk/challenge.py", "src/ai_trader/desk/public.py"]
    rel += [f"data/research/casclong/bn1h/{s}.parquet" for s in pa["symbols"]]
    rel += [p.relative_to(C.ROOT).as_posix() for s in pa["symbols"] for d in (C.FC.FUND_DIR, C.FC.FUND_REST) for p in [d / f"{s}.parquet"] if p.is_file()]
    out = {"id": "D-OIEXH-P", "checks": checks, "all_pass": all(checks.values()), "n_checks": len(checks), "n_pass": sum(checks.values()),
           "registered": {"mec_reading": "t = D / se, D = mean R72(exhausting) - mean R72(fuelled) over the era's states with finite R72, se CR1 over 30-day "
                                         "state-time blocks (common.contrast_t); supports iff D < 0 and t < lo; contradicts iff D > 0 and t > hi; "
                                         "lo / hi = premise_a.json null_mec[e].design_t",
                          "ovl_reading": "t = D / se (CR1 over 30-day entry blocks); pass iff D > 0 and t > hi; contra iff D < 0 and t < lo; "
                                         "hi / lo = premise_a.json null_ovl[e].design_t",
                          "block_days": C.BLOCK_D},
           "power_mec": pa["power_mec"], "power_ovl": pa["power_ovl"], "sha256": {r: C.sha_file(C.ROOT / r) for r in rel}}
    out["ip1"] = {"MEC-OIEXH-R72-L": pa["power_mec"]["HO"][f"pass_at_-{C.EFFECT_MEC}"] < 0.5,
                  "OVL-OIEXH-EXIT-WS16-L": max(pa["power_ovl"]["HO"][f"pass_at_+{C.EFFECT_OVL}"], pa["power_ovl"]["HO"][f"contra_at_-{C.EFFECT_OVL}"]) < 0.5}
    C.save("premise.json", out)
    C.log("[assemble]", out["n_pass"], "/", out["n_checks"], {k: v for k, v in checks.items() if not v}, out["ip1"])
    return out


if __name__ == "__main__":
    for part in sys.argv[1:] or ["b", "a", "assemble"]:
        {"a": part_a, "b": part_b, "assemble": assemble}[part]()
