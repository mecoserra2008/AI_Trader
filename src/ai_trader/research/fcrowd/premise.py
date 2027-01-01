"""D-FCROWD-P (FCROWD premise; descriptive): RB-1 reproductions, coverage, trigger counts (no R), PS-1(d) real-noise and
placebo-structure nulls and IP-1 power for OVL-FCROWD-EXIT-WS16, committed alone before registration and before any FCROWD
statistic.

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.fcrowd.premise a | assemble

a  RB-1: (i) EDGE20's stream and trade counts (closed 560 / 469 / 790 / 131, open per era) from the frozen edge20.book walk vs
   data/research/edge20/premise_a.json; (ii) the card's P_funding on three stored desk cards (SOLUSDT short 2026-12-11 01:39, p7,
   1 point; UNIUSDT short 2026-12-15 00:21, p100, 0 points; ENAUSDT long 2026-12-28 08:15, 4 h interval, p100, 1 point) rebuilt by
   the desk's frozen challenge.funding_features + score_points from allperp Bybit funding (the last 200 prints at the card's as_of,
   as Data.funding fetches them): last rate, interval, window days, pct and points equal; the same rebuild over every stored open
   card with Bybit funding on disk (match rate, descriptive); (iii) common.pct_at (the vectorised replica used on history) equals
   challenge.funding_features' pct on 400 random (symbol, 4h close) points of Binance funding.
   Coverage: Binance prints per symbol (first / last, intervals), share of the stream trades' candidate closes with a pct.
   Counts (no R): per era, closed trades on which the trigger fires before the trade's own exit (longs / shorts), at the first
   close after entry, hours from entry to the first firing; arms (the literal 90-day window; the core reversal verdict).
   PS-1(d): (1) EDGE20's real-noise worlds regenerated with EDGE20's seeds (+-(R - mean R) of the signal-exit arm, 30-day block
   sums resampled; identical trades and blocks) -> EDGE20's registered t thresholds must come back exactly; (2) PLACEBO-STRUCTURE
   worlds: the trigger series of every symbol shifted by the same whole number of days (>= 90, circular over each symbol's funding
   span; 40 shifts), the resulting per-trade d = R(placebo exit) - R(signal exit) (funding paid included) centred per era, both
   signs, 250 block resamples per shift (placebo D values are never printed or stored). Registered thresholds: hi = the largest
   q95, lo = the smallest q05 of t over the four families; false rates of the ideation's block label-swap test on the placebo
   worlds (companion). IP-1 power: each family shifted by +-0.05 / +-0.10 R per trade; the smaller over families.
assemble  checks, the registered choices, sha256 of the inputs -> premise.json.
"""

from __future__ import annotations

import json
import sys
from datetime import UTC, datetime

import numpy as np

from ai_trader.research.edge20 import book as B
from ai_trader.research.edge20 import common as E20

from . import common as C

CARDS = (("20261211T0139Z.json", "SOLUSDT"), ("20261215T0021Z.json", "UNIUSDT"), ("20261228T0815Z.json", "ENAUSDT"))
RB1_E20 = {"E1": 560, "E2": 469, "E3": 790, "HO": 131}


def _load():
    st = B.stream()
    closed, opened = B.walk(st)
    C.log(f"[premise] stream {len(st['symbols'])} symbols; closed {len(closed)}, open {len(opened)}")
    return st, closed, opened


def _frame(ts: np.ndarray, known: np.ndarray, rate: np.ndarray):
    import polars as pl

    return pl.DataFrame({"event_ts": ts.astype(np.int64), "known_ts": known.astype(np.int64), "rate": rate}).with_columns(
        pl.col("event_ts").cast(pl.Datetime("ms", "UTC")).cast(pl.Datetime("us", "UTC")),
        pl.col("known_ts").cast(pl.Datetime("ms", "UTC")).cast(pl.Datetime("us", "UTC")))


def bybit_funding(sym: str) -> dict | None:
    import polars as pl

    p = C.BYBIT_FUND / f"{sym}.parquet"
    if not p.is_file():
        return None
    f = pl.read_parquet(p).unique("ts").sort("ts")
    ts = f["ts"].to_numpy().astype(np.int64)
    return {"ts": ts, "known": ts.copy(), "rate": f["rate"].to_numpy().astype(float)}


def card_rebuild(fu: dict, as_of: datetime, side: int) -> dict:
    """The desk's frozen funding_features + score_points on the last 200 prints known at as_of."""
    from ai_trader.desk import challenge as CH

    a = int(as_of.timestamp() * 1000)
    j = int(np.searchsorted(fu["known"], a, side="right"))
    i = max(0, j - C.CARD_PRINTS)
    ff = CH.funding_features(_frame(fu["ts"][i:j], fu["known"][i:j], fu["rate"][i:j]), as_of)
    pts = CH.score_points({"side": side, "fund_pct": ff.get("pct")}).get("P_funding", {}).get("pts")
    return {**ff, "pts": pts}


def rb1_cards() -> dict:
    out, allc = {}, {"n": 0, "match_pct": 0, "match_pts": 0, "no_bybit_file": 0, "mismatch": []}
    fus: dict = {}
    for f in sorted(C.CARD_DIR.glob("2*.json")):
        c = json.loads(f.read_text(encoding="utf-8"))
        for k in c.get("cards") or []:
            fu0 = (k.get("positioning") or {}).get("funding") or {}
            if k.get("kind") != "open" or fu0.get("pct") is None:
                continue
            s = k["symbol"]
            if s not in fus:
                fus[s] = bybit_funding(s)
            if fus[s] is None:
                allc["no_bybit_file"] += 1
                continue
            as_of = datetime.fromisoformat(k["as_of"])
            side = 1 if k["side"] == "long" else -1
            r = card_rebuild(fus[s], as_of, side)
            stored_pts = (k.get("points") or {}).get("P_funding", {}).get("pts")
            allc["n"] += 1
            allc["match_pct"] += int(r.get("pct") == fu0.get("pct"))
            allc["match_pts"] += int(r.get("pts") == stored_pts)
            if r.get("pct") != fu0.get("pct") and len(allc["mismatch"]) < 12:
                allc["mismatch"].append({"file": f.name, "symbol": s, "as_of": k["as_of"], "stored": fu0.get("pct"), "rebuilt": r.get("pct"),
                                         "stored_last": fu0.get("last_rate"), "rebuilt_last": r.get("last_rate")})
            if (f.name, s) in CARDS:
                out[f"{f.name}|{s}"] = {"side": k["side"], "as_of": k["as_of"], "stored": {**fu0, "pts": stored_pts},
                                        "rebuilt": {kk: r.get(kk) for kk in ("last_rate", "interval_h", "pct", "window_days", "pts")},
                                        "equal": all(r.get(kk) == (stored_pts if kk == "pts" else fu0.get(kk)) for kk in ("last_rate", "interval_h", "pct", "window_days", "pts"))}
    return {"three": out, "all_open_cards": allc}


def rb1_replica(st: dict, fund: dict, rng) -> dict:
    """pct_at vs challenge.funding_features on random (symbol, 4h close) points of Binance funding."""
    from ai_trader.desk import challenge as CH

    diffs, nan_mismatch, n = [], 0, 0
    syms = st["symbols"]
    for _ in range(400):
        s = syms[int(rng.integers(0, len(syms)))]
        d, fu = st["data"][s], fund[s]
        cm = np.asarray(d["close_ms"], np.int64)
        ok = cm[(cm > fu["ts"][0] + 2 * C.DAY) & (cm < C.BN_END)]
        t = int(ok[int(rng.integers(0, len(ok)))])
        mine = float(C.pct_at(fu, np.asarray([t]))[0])
        j = int(np.searchsorted(np.maximum.accumulate(fu["known"]), t, side="right"))
        i = max(0, j - C.CARD_PRINTS)
        ff = CH.funding_features(_frame(fu["ts"][i:j], fu["known"][i:j], fu["rate"][i:j]), datetime.fromtimestamp(t / 1000, UTC))
        ref = ff.get("pct")
        n += 1
        if ref is None or not np.isfinite(mine):
            nan_mismatch += int((ref is None) != (not np.isfinite(mine)))
            continue
        diffs.append(abs(mine - ref))
    return {"n": n, "max_abs_diff": float(max(diffs)) if diffs else None, "nan_mismatch": nan_mismatch, "n_compared": len(diffs)}


def per_trade(st: dict, closed: list[dict], fund: dict, costs: dict) -> tuple[list[dict], dict]:
    """Marks, the real trigger and the arms' triggers per closed trade (in memory only)."""
    pct, pct90 = {}, {}
    for s in st["symbols"]:
        cm = np.asarray(st["data"][s]["close_ms"], np.int64)
        pct[s] = C.pct_at(fund[s], cm)
        pct90[s] = C.pct_at(fund[s], cm, n_prints=None)
    rows = []
    for t in closed:
        d = st["data"][t["symbol"]]
        mk = C.trade_marks(t, d, fund[t["symbol"]], costs)
        p = pct[t["symbol"]][mk["idx"]]
        rows.append({"tr": t, "mk": mk, "pct": p, "trig": C.crowded(p, int(t["side"])),
                     "trig90": C.crowded(pct90[t["symbol"]][mk["idx"]], int(t["side"]))})
    return rows, {"pct": pct, "pct90": pct90}


def counts(rows: list[dict], core: dict | None = None) -> dict:
    ent = np.asarray([r["tr"]["entry_ms"] for r in rows], np.int64)
    out = {}
    for e in C.SEGS:
        lo, hi = C.ERAS[e]
        ix = np.flatnonzero((ent >= lo) & (ent < hi))
        fired = [C.first_fire(rows[i]["trig"]) for i in ix]
        f90 = [C.first_fire(rows[i]["trig90"]) for i in ix]
        side = np.asarray([rows[i]["tr"]["side"] for i in ix])
        fb = np.asarray([k is not None for k in fired])
        hrs = [float(rows[i]["mk"]["t"][k] - rows[i]["tr"]["entry_ms"]) / C.H1 for i, k in zip(ix, fired, strict=True) if k is not None]
        cover = np.concatenate([np.isfinite(rows[i]["pct"]) for i in ix]) if len(ix) else np.zeros(0)
        row = {"closed": int(len(ix)), "fired": int(fb.sum()), "fired_long": int((fb & (side > 0)).sum()), "fired_short": int((fb & (side < 0)).sum()),
               "longs": int((side > 0).sum()), "shorts": int((side < 0).sum()), "fired_at_first_close": int(sum(k == 0 for k in fired)),
               "no_candidate_close": int(sum(len(rows[i]["mk"]["idx"]) == 0 for i in ix)),
               "hours_to_fire_q25_q50_q75": [float(np.percentile(hrs, q)) for q in (25, 50, 75)] if hrs else None,
               "candidate_closes": int(len(cover)), "pct_coverage": float(cover.mean()) if len(cover) else None,
               "arm_90d_window_fired": int(sum(k is not None for k in f90))}
        if core is not None:
            row["arm_core_reversal_fired"] = int(sum(C.first_fire(core[i]) is not None for i in ix))
        out[e] = row
    return out


def d_vec(rows: list[dict], fires: list[int | None]) -> np.ndarray:
    return np.asarray([C.exit_r(r["mk"], k) - C.exit_r(r["mk"], None) for r, k in zip(rows, fires, strict=True)], float)


def placebo_fires(st: dict, rows: list[dict], pct: dict, shift_days: int) -> list[int | None]:
    """Trigger series shifted by shift_days (circular over each symbol's finite-pct span), first firing per trade."""
    sh = {}
    for s in st["symbols"]:
        p = pct[s]
        ok = np.flatnonzero(np.isfinite(p))
        seg = p[ok[0]:ok[-1] + 1] if len(ok) else p[:0]
        q = np.full(len(p), np.nan)
        if len(seg):
            q[ok[0]:ok[-1] + 1] = np.roll(seg, 6 * int(shift_days) % len(seg))
        sh[s] = q
    out = []
    for r in rows:
        q = sh[r["tr"]["symbol"]][r["mk"]["idx"]]
        out.append(C.first_fire(C.crowded(q, int(r["tr"]["side"]))))
    return out


def _blocks(ent: np.ndarray, e: str):
    lo, _ = C.ERAS[e]
    blk = C.block_ids(ent, lo)
    _, inv = np.unique(blk, return_inverse=True)
    return inv, np.bincount(inv).astype(float)


# ============================================================================ a
def part_a() -> dict:
    from ai_trader.agent import trend_sleeves as TS

    rng = np.random.default_rng(C.SEED)
    st, closed, opened = _load()
    costs = TS._costs()
    fund = {s: C.load_funding(s) for s in st["symbols"]}
    cov = {s: (None if fu is None else {"n": int(len(fu["ts"])), "first": C.iso(fu["ts"][0]), "last": C.iso(fu["ts"][-1]),
                                         "intervals": {str(int(k)): int(v) for k, v in zip(*np.unique(fu["interval_h"], return_counts=True), strict=True)},
                                         "max_known_lag_ms": int((fu["known"] - fu["ts"]).max())}) for s, fu in fund.items()}
    # ---- RB-1 (i): EDGE20's counts
    pa20 = json.loads((C.ROOT / "data" / "research" / "edge20" / "premise_a.json").read_text(encoding="utf-8"))
    ent = np.asarray([t["entry_ms"] for t in closed], np.int64)
    rb_e = {e: {"closed": int(((ent >= C.ERAS[e][0]) & (ent < C.ERAS[e][1])).sum()), "closed_stored": pa20["counts"][e]["closed"],
                "open": sum(C.ERAS[e][0] <= o["entry_ms"] < C.ERAS[e][1] for o in opened), "open_stored": pa20["counts"][e]["open"]} for e in C.SEGS}
    C.log("[a] RB-1 EDGE20 counts", rb_e)
    # ---- RB-1 (ii), (iii): the card
    rb_c = rb1_cards()
    C.log("[a] RB-1 cards", json.dumps(rb_c["three"], default=str), {k: v for k, v in rb_c["all_open_cards"].items() if k != "mismatch"})
    rb_r = rb1_replica(st, fund, rng)
    C.log("[a] RB-1 replica", rb_r)
    # ---- per trade (in memory), counts
    rows, P = per_trade(st, closed, fund, costs)
    core = [C.core_reversal(r["tr"], st["data"][r["tr"]["symbol"]], r["mk"], r["pct"]) for r in rows]
    cnt = counts(rows, core)
    C.log("[a] counts", cnt)
    ho_open = []
    for o in opened:
        if C.ERAS["HO"][0] <= o["entry_ms"] < C.ERAS["HO"][1]:
            d = st["data"][o["symbol"]]
            mk = C.trade_marks(o, d, fund[o["symbol"]], costs)
            ho_open.append({"symbol": o["symbol"], "side": int(o["side"]), "fires": C.first_fire(C.crowded(P["pct"][o["symbol"]][mk["idx"]], int(o["side"]))) is not None})
    # ---- PS-1(d)
    pa_e20 = pa20["null"]
    null, power, nulls = {}, {}, {}
    span_days = {s: int(np.isfinite(P["pct"][s]).sum() // 6) for s in st["symbols"]}
    min_span = min(v for v in span_days.values() if v > 0)
    shifts = [int(x) for x in rng.integers(C.PLACEBO_MIN_D, max(C.PLACEBO_MIN_D + 1, min_span - C.PLACEBO_MIN_D), size=C.N_PLACEBO)]
    pl_fires = [placebo_fires(st, rows, P["pct"], k) for k in shifts]
    pl_d = [d_vec(rows, f) for f in pl_fires]
    real_rate = {}
    for k, e in enumerate(C.SEGS):
        lo, hi = C.ERAS[e]
        m = (ent >= lo) & (ent < hi)
        inv, n_b = _blocks(ent[m], e)
        R = np.asarray([t["net_r"] for t in closed], float)[m]
        fam_t, fam_W = {}, {}
        # (1) EDGE20's worlds, EDGE20's seeds (tstopx.premise.edge20_worlds's construction)
        for sgn, name in ((-1.0, "left"), (1.0, "right")):
            d_b = np.bincount(inv, weights=sgn * (R - R.mean()))
            W, Wn = C.boot_worlds(d_b, n_b, 1000, np.random.default_rng(E20.SEED + 100 + 10 * k + (sgn > 0)))
            fam_W[f"edge20_{name}"] = (W, Wn)
            fam_t[f"edge20_{name}"] = C.t_stat(W, Wn)[1]
        thr20 = C.design_thresholds([fam_t["edge20_left"], fam_t["edge20_right"]])
        rb_thr = {"hi": thr20["hi"], "hi_stored": pa_e20[e]["design_t"]["hi"], "lo": thr20["lo"], "lo_stored": pa_e20[e]["design_t"]["lo"]}
        # (2) placebo-structure worlds
        rng_p = np.random.default_rng(C.SEED + 200 + k)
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
        pl_rate = [float(np.mean([f is not None for f, mm in zip(fs, m, strict=True) if mm])) for fs in pl_fires]
        real_rate[e] = cnt[e]["fired"] / max(cnt[e]["closed"], 1)
        # companion: the ideation's label-swap test on 300 placebo worlds of each sign
        Wl, Wln = fam_W["placebo_left"]
        Wr, Wrn = fam_W["placebo_right"]
        sel = rng_p.choice(len(Wl), size=300, replace=False)
        Pf = E20.calib_p(Wl[sel], Wln[sel], rng_p, "flip", 1000)
        Pfr = E20.calib_p(Wr[sel], Wrn[sel], rng_p, "flip", 1000)
        null[e] = {"design_t": thr, "edge20_thresholds_regenerated": rb_thr, "blocks": int(len(n_b)), "n": int(m.sum()),
                   "family_q05_q95": {kk: [float(np.percentile(v, 5)), float(np.percentile(v, 95))] for kk, v in fam_t.items()},
                   "false_pass": {kk: float(np.mean(v > thr["hi"])) for kk, v in fam_t.items()},
                   "false_contra": {kk: float(np.mean(v < thr["lo"])) for kk, v in fam_t.items()},
                   "flip_0.05_placebo": {"left": E20.rates(Pf, 0.05), "right": E20.rates(Pfr, 0.05)},
                   "flip_0.05_edge20": {"left": pa_e20[e]["left"]["flip_0.05"], "right": pa_e20[e]["right"]["flip_0.05"]},
                   "placebo_fire_rate_q05_q50_q95": [float(np.percentile(pl_rate, q)) for q in (5, 50, 95)], "real_fire_rate": real_rate[e]}
        nulls[e] = {kk: np.round(v, 5).tolist() for kk, v in fam_t.items()}
        pw = {}
        for eff in C.EFFECTS:
            ps, cs = [], []
            for kk, (W, Wn) in fam_W.items():
                ps.append(float(np.mean(C.t_stat(W + eff * Wn, Wn)[1] > thr["hi"])))
                cs.append(float(np.mean(C.t_stat(W - eff * Wn, Wn)[1] < thr["lo"])))
            pw[f"pass_at_+{eff}"] = min(ps)
            pw[f"contra_at_-{eff}"] = min(cs)
            pw[f"pass_at_+{eff}_by_family"] = dict(zip(fam_W, ps, strict=True))
            pw[f"contra_at_-{eff}_by_family"] = dict(zip(fam_W, cs, strict=True))
        power[e] = pw
        C.log(f"[a] {e}: thr {thr['lo']:.3f}/{thr['hi']:.3f} (EDGE20 {rb_thr}); q05/q95 {null[e]['family_q05_q95']}; flip placebo {null[e]['flip_0.05_placebo']}; "
              f"fire rate real {real_rate[e]:.3f} placebo {null[e]['placebo_fire_rate_q05_q50_q95']}; power {({kk: v for kk, v in pw.items() if 'family' not in kk})}")
    for eff in C.EFFECTS:
        power[f"joint_IS_pass_at_+{eff}"] = float(np.prod([power[e][f"pass_at_+{eff}"] for e in C.IS]))
        power[f"any_IS_contra_at_-{eff}"] = float(1 - np.prod([1 - power[e][f"contra_at_-{eff}"] for e in C.IS]))
    out = {"symbols": st["symbols"], "n_closed": len(closed), "n_open": len(opened), "costs": costs, "coverage": cov, "rb1_edge20": rb_e, "rb1_cards": rb_c,
           "rb1_replica": rb_r, "counts": cnt, "ho_open": ho_open, "null": null, "power": power, "placebo_shifts_days": shifts,
           "challenge_version": __import__("ai_trader.desk.challenge", fromlist=["VERSION"]).VERSION}
    C.save("premise_a.json", out)
    C.save("premise_nulls.json", nulls)
    return out


# ============================================================================ assemble
def assemble() -> dict:
    pa = C.load("premise_a.json")
    checks = {
        "stream_20": len(pa["symbols"]) == 20,
        "rb1_edge20_counts_exact": all(pa["rb1_edge20"][e]["closed"] == pa["rb1_edge20"][e]["closed_stored"] == RB1_E20[e]
                                       and pa["rb1_edge20"][e]["open"] == pa["rb1_edge20"][e]["open_stored"] for e in C.SEGS),
        "rb1_three_cards_exact": len(pa["rb1_cards"]["three"]) == 3 and all(v["equal"] for v in pa["rb1_cards"]["three"].values()),
        "rb1_replica_equals_frozen": pa["rb1_replica"]["max_abs_diff"] == 0.0 and pa["rb1_replica"]["nan_mismatch"] == 0 and pa["rb1_replica"]["n_compared"] >= 300,
        "funding_every_symbol": all(v is not None for v in pa["coverage"].values()),
        "pct_coverage_ge_0.95": all((pa["counts"][e]["pct_coverage"] or 0) >= 0.95 for e in C.SEGS),
        "trigger_fires_ge_30_per_IS_era": all(pa["counts"][e]["fired"] >= 30 for e in C.IS),
        "rb1_edge20_thresholds_exact": all(abs(pa["null"][e]["edge20_thresholds_regenerated"]["hi"] - pa["null"][e]["edge20_thresholds_regenerated"]["hi_stored"]) < 1e-9
                                           and abs(pa["null"][e]["edge20_thresholds_regenerated"]["lo"] - pa["null"][e]["edge20_thresholds_regenerated"]["lo_stored"]) < 1e-9
                                           for e in C.SEGS),
        "design_null_calibrated": all(max(pa["null"][e]["false_pass"].values()) <= 0.05 and max(pa["null"][e]["false_contra"].values()) <= 0.05 for e in C.SEGS),
    }
    rel = ["data/research/edge20/premise_a.json", "src/ai_trader/desk/challenge.py", "src/ai_trader/desk/public.py"]
    rel += [f"data/research/casclong/bn1h/{s}.parquet" for s in pa["symbols"]]
    rel += [p.relative_to(C.ROOT).as_posix() for s in pa["symbols"] for p in [C.ROOT / "data" / "research" / "casclong" / "bn1h_refresh" / f"{s}.parquet"] if p.is_file()]
    rel += [p.relative_to(C.ROOT).as_posix() for s in pa["symbols"] for d in (C.FUND_DIR, C.FUND_REST) for p in [d / f"{s}.parquet"] if p.is_file()]
    out = {"id": "D-FCROWD-P", "checks": checks, "all_pass": all(checks.values()), "n_checks": len(checks), "n_pass": sum(checks.values()),
           "registered": {"reading": "t = D / se (CR1 over 30-day entry blocks); pass iff D > 0 and t > hi; contra iff D < 0 and t < lo; hi / lo = premise_a.json null[e].design_t",
                          "window": "the card as coded: last 200 prints known at the close, event_ts > close - 90 d, >= 5 prints",
                          "block_days": C.BLOCK_D},
           "power": pa["power"], "sha256": {r: C.sha_file(C.ROOT / r) for r in rel}}
    out["ip1"] = {"OVL-FCROWD-EXIT-WS16-L": max(pa["power"]["HO"][f"pass_at_+{C.EFFECT_PRESTATED}"], pa["power"]["HO"][f"contra_at_-{C.EFFECT_PRESTATED}"]) < 0.5}
    C.save("premise.json", out)
    C.log("[assemble]", out["n_pass"], "/", out["n_checks"], {k: v for k, v in checks.items() if not v}, out["ip1"])
    return out


if __name__ == "__main__":
    for part in sys.argv[1:] or ["a", "assemble"]:
        {"a": part_a, "assemble": assemble}[part]()
