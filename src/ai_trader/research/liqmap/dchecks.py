"""LIQMAP exact checks (IDEATION-9 section 7.1): D-LQM-1 (relative-grid jitter), D-LQM-2 (forming-hour sweeps), D-LQM-3
(printed totals vs OI notional), D-LQ-SIDE (the collector's side label), D-LQ-CARD (the tape card's cluster_60m vs R-FLOW-2).
Counts on the archive; no prior, no trial count."""

from __future__ import annotations

import math
from datetime import UTC, datetime

import numpy as np
import polars as pl

from . import cal
from . import common as C
from . import data as D

PAIR_GAP_MS = 35 * C.MIN


def _snap_ok(mp: pl.DataFrame) -> pl.DataFrame:
    return mp.filter(pl.col("snap") < C.AS_OF - C.H1)


# ============================================================================ D-LQM-1
def lqm1() -> dict:
    """Consecutive snapshots (<= 35 min apart) of a symbol: does the top-1 bin per side move by more than half a bin?
    Printed: on every symbol. Replay (BTC + LQ2-cache sample): the same pairs on the live relative grid and on a fixed
    absolute log grid (bins floor(ln p / step)); grid-only = moved on the relative grid but not on the absolute grid."""
    mp = _snap_ok(D.maps()).filter(pl.col("rank") == 0).sort("symbol", "side", "snap")
    prs = mp.with_columns(pl.col("snap").shift(1).over("symbol", "side").alias("s0"), pl.col("center").shift(1).over("symbol", "side").alias("c0"),
                          pl.col("est").shift(1).over("symbol", "side").alias("e0"))
    prs = prs.filter(pl.col("s0").is_not_null() & ((pl.col("snap") - pl.col("s0")) <= PAIR_GAP_MS))
    mv = (prs["center"] / prs["c0"]).log().abs().to_numpy()
    printed = {"pairs": int(prs.height), "moved_half_bin": int((mv > C.STEP / 2).sum()), "moved_lt_1_5_bins": int(((mv > C.STEP / 2) & (mv < 1.5 * C.STEP)).sum()),
               "moved_ge_1_5_bins": int((mv >= 1.5 * C.STEP).sum())}
    # replay arm
    btc = cal.btc_source()
    toks = _snap_ok(D.tokens()).sort("symbol", "snap")
    rel_top, abs_top = {}, {}
    for r in toks.iter_rows(named=True):
        src = cal.source_for(r["symbol"], r["snap"], btc)
        if src is None:
            continue
        b, o = cal.frames_from_source(src)
        a = datetime.fromtimestamp(r["snap"] / 1000, UTC)
        g = cal.replay(b, o, a, r["price"], net=False)
        ga = replay_abs(b, o, a, r["price"])
        if g is None or ga is None:
            continue
        for si, side in enumerate(("long", "short")):
            if g[si] and ga[si]:
                k = max(g[si], key=g[si].get)
                ka = max(ga[si], key=ga[si].get)
                rel_top[(r["symbol"], side, r["snap"])] = r["price"] * math.exp((k + 0.5) * C.STEP)
                abs_top[(r["symbol"], side, r["snap"])] = math.exp((ka + 0.5) * C.STEP)
    keys = sorted(rel_top)
    n = rel_m = abs_m = grid_only = 0
    for k0, k1 in zip(keys[:-1], keys[1:]):
        if k0[:2] != k1[:2] or k1[2] - k0[2] > PAIR_GAP_MS:
            continue
        n += 1
        rm = abs(math.log(rel_top[k1] / rel_top[k0])) > C.STEP / 2
        am = abs(math.log(abs_top[k1] / abs_top[k0])) > C.STEP / 2
        rel_m += rm
        abs_m += am
        grid_only += rm and not am
    replay_arm = {"pairs": n, "moved_relative": rel_m, "moved_absolute": abs_m, "grid_only": grid_only,
                  "grid_only_share_of_relative_moves": grid_only / rel_m if rel_m else None}
    res = {"printed": printed, "replay": replay_arm,
           "result": "mismatch" if grid_only > 0 else "match", "bug": grid_only > 0,
           "rate": replay_arm["grid_only_share_of_relative_moves"]}
    return res


def replay_abs(b1h, oi, as_of, price, days: int = 7, leverage=(10.0, 25.0, 50.0), mmr: float = 0.005):
    """cal.replay's gross map on a fixed absolute log grid (bin index floor(ln p / step))."""
    from datetime import timedelta

    from ai_trader.desk.public import closed

    b = closed(b1h, as_of).filter(pl.col("event_ts") >= as_of - timedelta(days=days))
    o = oi.filter((pl.col("event_ts") <= as_of) & (pl.col("known_ts") <= as_of)).sort("event_ts")
    if b.height < 24 or o.height < 24:
        return None
    om = dict(zip(o["event_ts"].to_list(), o["oi"].to_list(), strict=True))
    ev = b["event_ts"].to_list()
    h, lo, c = b["high"].to_numpy(), b["low"].to_numpy(), b["close"].to_numpy()
    tp = (h + lo + c) / 3
    hi_after = np.r_[np.maximum.accumulate(h[::-1])[::-1][1:], -np.inf]
    lo_after = np.r_[np.minimum.accumulate(lo[::-1])[::-1][1:], np.inf]
    w = 1.0 / len(leverage)
    longs, shorts = {}, {}
    for i, t in enumerate(ev):
        a, z = om.get(t), om.get(t + timedelta(hours=1))
        if a is None or z is None or z <= a:
            continue
        usd = (z - a) * tp[i]
        for L in leverage:
            pl_, ps_ = tp[i] * (1 - 1 / L + mmr), tp[i] * (1 + 1 / L - mmr)
            if lo_after[i] > pl_ and pl_ < price:
                k = math.floor(math.log(pl_) / C.STEP)
                longs[k] = longs.get(k, 0.0) + 0.5 * w * usd
            if hi_after[i] < ps_ and ps_ > price:
                k = math.floor(math.log(ps_) / C.STEP)
                shorts[k] = shorts.get(k, 0.0) + 0.5 * w * usd
    return longs, shorts


# ============================================================================ D-LQM-2
def lqm2() -> dict:
    """Printed bins already traded through in the forming hour (between the forming hour's extreme so far and the price)."""
    mp = _snap_ok(D.maps())
    rows = []
    for sym in sorted(set(mp["symbol"].unique().to_list()) & set(D.flow_symbols())):
        fm = D.flow_minutes(sym)
        m = fm["minute"].to_numpy().astype(np.int64)
        hi = fm["high"].fill_null(np.nan).to_numpy().astype(float)
        lo = fm["low"].fill_null(np.nan).to_numpy().astype(float)
        g = mp.filter(pl.col("symbol") == sym)
        for snap in g["snap"].unique().to_list():
            a = snap // C.MIN
            h0 = (snap // C.H1 * C.H1) // C.MIN
            i0, i1 = np.searchsorted(m, h0), np.searchsorted(m, a)
            if i1 <= i0:
                continue
            fh, fl = np.nanmax(hi[i0:i1]) if np.isfinite(hi[i0:i1]).any() else np.nan, np.nanmin(lo[i0:i1]) if np.isfinite(lo[i0:i1]).any() else np.nan
            b = g.filter(pl.col("snap") == snap)
            for side, c, est, rk in zip(b["side"].to_list(), b["center"].to_list(), b["est"].to_list(), b["rank"].to_list(), strict=True):
                inside = (side == "long" and np.isfinite(fl) and fl <= c) or (side == "short" and np.isfinite(fh) and fh >= c)
                rows.append({"symbol": sym, "snap": snap, "side": side, "rank": rk, "swept": bool(inside), "est": est, "minutes": int(i1 - i0)})
    df = pl.DataFrame(rows)
    ts = df.group_by("symbol", "snap").agg(pl.col("swept").any())
    res = {"bins": df.height, "bins_swept": int(df["swept"].sum()), "share_bins": float(df["swept"].mean()),
           "usd_share": float(df.filter(pl.col("swept"))["est"].sum() / df["est"].sum()),
           "token_snapshots": ts.height, "token_snapshots_with_swept": int(ts["swept"].sum()), "share_token_snapshots": float(ts["swept"].mean()),
           "top1_bins_swept": int(df.filter(pl.col("swept") & (pl.col("rank") == 0)).height)}
    res["result"] = "mismatch" if res["bins_swept"] > 0 else "match"
    res["bug"] = res["bins_swept"] > 0
    res["rate"] = res["share_token_snapshots"]
    return res


# ============================================================================ D-LQM-3
def lqm3() -> dict:
    """Printed long_below + short_above total against the OI notional known at the snapshot (latest lake OI x price;
    1h for BTC, 4h otherwise). OI is one-sided (contracts)."""
    tk = _snap_ok(D.tokens()).filter(pl.col("status") == "ok")
    o4 = D.oi("4h", start_ms=C.ms(2026, 11, 1))
    o1 = D.oi("1h", ["BTCUSDT"], start_ms=C.ms(2026, 11, 1))
    rows = []
    for sym, g in tk.group_by("symbol"):
        sym = sym[0]
        o = o1 if sym == "BTCUSDT" else o4.filter(pl.col("symbol") == sym)
        if o.height == 0:
            continue
        t, k, v = o["t"].to_numpy(), o["k"].to_numpy(), o["oi"].to_numpy()
        for snap, price, tl, ts_ in zip(g["snap"].to_list(), g["price"].to_list(), g["tot_long"].to_list(), g["tot_short"].to_list(), strict=True):
            ok = (t <= snap) & (k <= snap)
            if not ok.any():
                continue
            i = np.flatnonzero(ok)[-1]
            oin = float(v[i]) * float(price)
            tot = float(tl or 0) + float(ts_ or 0)
            rows.append({"symbol": sym, "snap": snap, "tot": tot, "oi_usd": oin, "ratio": tot / oin if oin > 0 else None})
    df = pl.DataFrame(rows)
    r = df["ratio"].drop_nulls().to_numpy()
    res = {"token_snapshots": df.height, "symbols": df["symbol"].n_unique(), "exceeds": int((r > 1).sum()), "share_exceeds": float((r > 1).mean()),
           "ratio_median": float(np.median(r)), "ratio_q10_q90": [float(np.quantile(r, 0.1)), float(np.quantile(r, 0.9))],
           "by_part": {p: float((df.filter(pl.Series(C.part_of(df["snap"].to_numpy(), C.SNAP_PARTS)) == p)["ratio"].drop_nulls() > 1).mean())
                       for p in ("A", "B")}}
    res["result"] = "mismatch" if res["exceeds"] > 0 else "match"
    res["bug"] = False
    res["rate"] = res["share_exceeds"]
    return res


# ============================================================================ D-LQ-SIDE
def lq_side() -> dict:
    """Share of 'long' liquidation USD in covered minutes whose 1-minute return (close vs the previous minute's close) is
    negative, and of 'short' USD in minutes with a positive return; by month. Match iff both > 0.5 in both parts."""
    liq = D.liq_prints()
    hours = D.covered_hours(liq)
    agg = {p: {"long_neg": 0.0, "long_all": 0.0, "short_pos": 0.0, "short_all": 0.0, "long_zero": 0.0, "short_zero": 0.0} for p in ("A", "B")}
    lm = liq.with_columns((pl.col("ts") // C.MIN).alias("minute")).group_by("symbol", "minute", "side").agg(pl.col("usd").sum())
    for sym in sorted(set(lm["symbol"].unique().to_list()) & set(D.flow_symbols())):
        fm = D.flow_minutes(sym).with_columns(pl.col("close").shift(1).alias("prev"), pl.col("minute").shift(1).alias("pm"))
        fm = fm.filter((pl.col("pm") == pl.col("minute") - 1) & pl.col("close").is_not_null() & pl.col("prev").is_not_null())
        cm = set(D.covered_minutes(fm, hours).tolist())
        fm = fm.filter(pl.col("minute").is_in(list(cm))).with_columns((pl.col("close") / pl.col("prev")).log().alias("r"))
        x = lm.filter(pl.col("symbol") == sym).join(fm.select("minute", "r"), on="minute", how="inner")
        for p, (lo, hi) in C.MONTH_PARTS.items():
            y = x.filter((pl.col("minute") * C.MIN >= lo) & (pl.col("minute") * C.MIN < hi))
            L, S = y.filter(pl.col("side") == "long"), y.filter(pl.col("side") == "short")
            agg[p]["long_all"] += float(L["usd"].sum())
            agg[p]["long_neg"] += float(L.filter(pl.col("r") < 0)["usd"].sum())
            agg[p]["long_zero"] += float(L.filter(pl.col("r") == 0)["usd"].sum())
            agg[p]["short_all"] += float(S["usd"].sum())
            agg[p]["short_pos"] += float(S.filter(pl.col("r") > 0)["usd"].sum())
            agg[p]["short_zero"] += float(S.filter(pl.col("r") == 0)["usd"].sum())
    out = {}
    for p, a in agg.items():
        out[p] = {"share_long_usd_neg": a["long_neg"] / a["long_all"] if a["long_all"] else None,
                  "share_short_usd_pos": a["short_pos"] / a["short_all"] if a["short_all"] else None,
                  "share_long_usd_flat": a["long_zero"] / a["long_all"] if a["long_all"] else None,
                  "share_short_usd_flat": a["short_zero"] / a["short_all"] if a["short_all"] else None,
                  "long_usd": a["long_all"], "short_usd": a["short_all"]}
    ok = all((out[p]["share_long_usd_neg"] or 0) > 0.5 and (out[p]["share_short_usd_pos"] or 0) > 0.5 for p in out)
    return {"parts": out, "result": "match" if ok else "mismatch", "bug": not ok,
            "rate": min(min(out[p]["share_long_usd_neg"] or 0, out[p]["share_short_usd_pos"] or 0) for p in out)}


# ============================================================================ D-LQ-CARD
def lq_card_agree() -> dict:
    """The archived tape card's cluster_60m.fired against R-FLOW-2 (gates.liquidation_flags on the symbol's covered minutes,
    trailing 24 h q99 with zeros, >= 3 prints; deduplicated prints): fired iff a cluster minute starts in the 60 minutes
    up to and including the as_of minute. Token-snapshots of symbols with flow_1m whose as_of minute is covered. Match iff agreement
    >= 0.95 and Cohen's kappa >= 0.8 in both parts."""
    from ai_trader.research.liqgate import data as LD

    tp = D.tape().filter(pl.col("snap") < C.AS_OF)
    liq = D.liq_prints()
    hours = D.covered_hours(liq)
    t0, t1 = C.LIQ_START // C.MIN, C.AS_OF // C.MIN
    rows = []
    for sym in sorted(set(tp["symbol"].unique().to_list()) & set(D.flow_symbols())):
        fm = D.flow_minutes(sym)
        fmm = fm["minute"].to_numpy().astype(np.int64)
        cm = D.covered_minutes(fm, hours)
        cm = cm[(cm >= t0) & (cm < t1)]
        cl = LD.cluster_minutes(sym, liq.filter(pl.col("symbol") == sym), cm, t0, t1)
        cset = np.sort(cl)
        covset = set(cm.tolist())
        g = tp.filter(pl.col("symbol") == sym)
        for snap, fired, status in zip(g["snap"].to_list(), g["fired"].to_list(), g["status"].to_list(), strict=True):
            a = snap // C.MIN
            if a not in covset:
                continue
            lo_, hi_ = np.searchsorted(cset, a - 59), np.searchsorted(cset, a, "right")   # tape.py: minute >= as_of - 60 min
            ref = bool(hi_ > lo_)
            win = np.arange(a - 59, a + 1)
            covw = float(np.isin(win, cm).mean())
            rows.append({"symbol": sym, "snap": snap, "card": bool(fired), "ref": ref, "status": status, "cov_window": covw,
                         "flow_rows": int(len(fmm))})
    df = pl.DataFrame(rows)
    df = df.with_columns(pl.Series("part", C.part_of(df["snap"].to_numpy(), C.SNAP_PARTS)))
    out = {}
    for p in ("A", "B", "all"):
        x = df if p == "all" else df.filter(pl.col("part") == p)
        a, b = x["card"].to_numpy(), x["ref"].to_numpy()
        n = len(a)
        if n == 0:
            out[p] = {"n": 0}
            continue
        po = float((a == b).mean())
        pe = float(a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean()))
        kappa = (po - pe) / (1 - pe) if pe < 1 else None
        out[p] = {"n": n, "agree": po, "kappa": kappa, "card_only": int((a & ~b).sum()), "ref_only": int((~a & b).sum()),
                  "both": int((a & b).sum()), "neither": int((~a & ~b).sum()), "card_rate": float(a.mean()), "ref_rate": float(b.mean())}
    ok = all(out[p].get("n", 0) and out[p]["agree"] >= 0.95 and (out[p]["kappa"] or 0) >= 0.8 for p in ("A", "B"))
    full = df.filter(pl.col("cov_window") >= 1.0)
    out["fully_covered_window"] = {"n": full.height, "agree": float((full["card"] == full["ref"]).mean()) if full.height else None}
    return {"parts": out, "result": "match" if ok else "mismatch", "bug": not ok, "rate": out["all"].get("agree")}
