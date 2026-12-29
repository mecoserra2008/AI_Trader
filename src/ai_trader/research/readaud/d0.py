"""D-READAUD-0: the PS-1 premise step. Reproduces the desk numbers from live code, runs point-in-time spot checks
(>= 10 per source) and counts the mechanics each H-id rests on. Counts and comparators only: no target statistic.

    .venv/Scripts/python.exe scripts/ops/governor.py run --mb 900 --slots light --threads 1 --name readaud_d0 -- \
        .venv/Scripts/python.exe -m ai_trader.research.readaud.d0 [part ...]
"""

from __future__ import annotations

import json
import os
import math
import sys
from datetime import timedelta

import numpy as np
import polars as pl

from ai_trader.research.readaud import common as C
from ai_trader.research.readaud import fread as F

RNG = np.random.default_rng(C.SEED)


def _pick(seq, k):
    seq = list(seq)
    if len(seq) <= k:
        return seq
    idx = RNG.choice(len(seq), k, replace=False)
    return [seq[i] for i in sorted(idx)]


# ------------------------------------------------------------------------------------------------ reproductions
def repro_funding_stats(n_snap: int = 4) -> dict:
    """Live desk.xs.funding_stats on lake funding at the recorded snapshot time vs the printed block (lake-sourced tokens)."""
    from ai_trader.desk import xs as X

    dirs = C.snapshot_dirs()
    out, checked = [], 0
    for s in _pick(dirs, n_snap):
        d = json.loads((s / "xs.json").read_text(encoding="utf-8"))
        as_of = C.datetime.fromisoformat(d["as_of"])
        toks = [t for t in d["tokens"] if t["funding"].get("status") == "ok" and t["funding"].get("n") not in (200,)]
        syms = [t["symbol"] for t in toks]
        lf = C.lake_funding(syms, as_of - timedelta(days=91), as_of=as_of)
        by = {k[0]: g.drop("symbol") for k, g in lf.group_by(["symbol"])} if lf.height else {}
        for t in toks:
            if t["symbol"] not in by:
                continue
            fu = t["funding"]
            r = X.funding_stats(by[t["symbol"]], as_of, predicted=fu.get("predicted"), interval_h=fu.get("interval_h"))
            keys = ("pct", "z", "n", "window_days", "ann_pct_last", "ann_pct_7d", "last")
            diff = {k: (r.get(k), fu.get(k)) for k in keys if r.get(k) != fu.get(k)}
            checked += 1
            out.append({"snap": str(s.relative_to(C.DESK)), "symbol": t["symbol"], "equal": not diff, "diff": diff})
    return {"checked": checked, "equal": sum(x["equal"] for x in out), "rows": out[:40]}


def repro_vectorised_funding(n: int = 300) -> dict:
    """fread.origin_features (vectorised) against live funding_stats on random origins of the merged series."""
    from ai_trader.desk import xs as X

    syms = _pick(C.altwk_symbols(), 40)
    rows, bad = 0, []
    for sym in syms:
        ts, r = F.merged_series(sym, lake_part=None)
        if len(ts) < 400:
            continue
        o = F.origins(ts)
        if not len(o):
            continue
        feats = F.origin_features(ts, r, o)
        pick = RNG.choice(len(o), min(8, len(o)), replace=False)
        hist = pl.DataFrame({"event_ts": pl.Series((ts * 1000).astype("datetime64[us]")).dt.replace_time_zone("UTC"),
                             "known_ts": pl.Series(((ts + 2000) * 1000).astype("datetime64[us]")).dt.replace_time_zone("UTC"),
                             "rate": r})
        for i in pick:
            t = int(ts[o[i]])
            as_of = C.datetime.fromtimestamp((t + 2000) / 1000, C.UTC)
            live = X.funding_stats(hist, as_of)
            mine = {k: feats[k][i] for k in ("pct", "n", "last", "mean_7d", "interval_h")}
            ok = (live.get("n") == mine["n"] and abs(live["last"] - mine["last"]) < 1e-15
                  and abs((live.get("pct") or -1) - round(mine["pct"], 3)) < 1e-9
                  and abs((live.get("mean_7d") or 0) - mine["mean_7d"]) < 1e-12 and live.get("interval_h") == mine["interval_h"])
            rows += 1
            if not ok:
                bad.append({"sym": sym, "t": t, "live": {k: live.get(k) for k in mine}, "mine": mine})
    return {"checked": rows, "mismatch": len(bad), "examples": bad[:5]}


def repro_regime_cells(n_snap: int = 4) -> dict:
    """Live desk.xs.regime_cells on the desk's own lake read (desk.snapshot.lake_bars_1h, 200 days) at the snapshot time."""
    from ai_trader.desk import xs as X
    from ai_trader.desk.snapshot import lake_bars_1h

    out = []
    for s in _pick(C.snapshot_dirs(), n_snap):
        d = json.loads((s / "xs.json").read_text(encoding="utf-8"))
        toks = {t["symbol"]: t["regime"] for t in d["tokens"] if t["regime"].get("status") == "ok"}
        bc = {v["bar_close"] for v in toks.values()}
        as_of = max(C.datetime.fromisoformat(b) for b in bc) + timedelta(minutes=1) if bc else C.datetime.fromisoformat(d["as_of"])
        lb = lake_bars_1h(C.lake(), list(toks), as_of)
        rc = X.regime_cells(lb, as_of)
        for sym, pr in toks.items():
            mine = rc.get(sym, {})
            out.append({"snap": str(s.relative_to(C.DESK)), "symbol": sym, "printed": pr.get("cell"), "repro": mine.get("cell"),
                        "bar_close_equal": mine.get("bar_close") == pr.get("bar_close"), "equal": mine.get("cell") == pr.get("cell")})
    return {"checked": len(out), "equal": sum(x["equal"] for x in out), "bar_close_equal": sum(x["bar_close_equal"] for x in out),
            "mismatches": [x for x in out if not x["equal"]][:10]}


def repro_relative_strength(n_dates: int = 3) -> dict:
    """rsf.rs_sigma_panel (vectorised) against live desk.xs.relative_strength on the same lake close grid."""
    from ai_trader.desk import xs as X
    from ai_trader.research.readaud import rsf

    types = C.lake_symbol_types()
    bars = C.lake_bars("last", None, C.utc(2026, 9, 1))
    syms = sorted(s for s in bars["symbol"].unique().to_list() if not C.is_tradfi(s, types))
    grid_ts, L = rsf.close_matrix(bars.filter(pl.col("symbol").is_in(syms)), syms)
    pan = rsf.rs_sigma_panel(L)
    out = []
    for T in _pick(range(400, L.shape[1]), n_dates):
        closes = {s: np.exp(L[i, T - 336:T + 1]) for i, s in enumerate(syms)}
        live = X.relative_strength(closes, set(syms))
        for h, key in ((24, "24h"), (4, "4h")):
            for i, s in enumerate(syms):
                a = live["tokens"][s]["rs_sigma"].get(key)
                b = pan[h][i, T]
                ok = (a is None and not np.isfinite(b)) or (a is not None and np.isfinite(b) and abs(a - b) < 1e-6)
                out.append(ok)
    return {"checked": len(out), "equal": int(sum(out)), "symbols": len(syms)}


def repro_flags_annualise() -> dict:
    """Every printed token: flags_for(printed fields) == printed flags; ann_pct_last == round(annualise(last, interval_h), 1)."""
    from ai_trader.desk import xs as X

    n = fl_ok = an_n = an_ok = 0
    for _s, d in C.iter_xs():
        for t in d["tokens"]:
            n += 1
            fl_ok += X.flags_for(t) == t.get("flags")
            fu = t["funding"]
            if fu.get("status") == "ok" and fu.get("last") is not None and fu.get("interval_h"):
                an_n += 1
                v = X.annualise(fu["last"], fu["interval_h"])
                an_ok += round(v, 1) == fu.get("ann_pct_last")
    return {"tokens": n, "flags_equal": fl_ok, "annualise_checked": an_n, "annualise_equal": an_ok}


# ------------------------------------------------------------------------------------------------ PIT spot checks
def pit_checks(k: int = 12) -> dict:
    lk = C.lake()
    res = {}
    # funding: altwk vs lake, read_asof at ts + 60 s returns it, at ts - 1 s does not
    syms = [s for s in C.altwk_symbols() if s in {"BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "DOGEUSDT", "LINKUSDT", "AVAXUSDT",
                                                  "ADAUSDT", "BNBUSDT", "LTCUSDT", "SUIUSDT", "ENAUSDT"}]
    rows = []
    for sym in syms[:k]:
        ts, r = C.altwk_funding(sym)
        i = int(RNG.integers(len(ts) // 2, len(ts)))
        t = C.datetime.fromtimestamp(ts[i] / 1000, C.UTC)
        a = lk.read_asof("funding", t + timedelta(seconds=60), symbols=[sym], start=t, end=t + timedelta(seconds=1), filters={"venue": "bybit"})
        b = lk.read_asof("funding", t - timedelta(seconds=1), symbols=[sym], start=t, end=t + timedelta(seconds=1), filters={"venue": "bybit"})
        rows.append(a.height == 1 and abs(float(a["rate"][0]) - r[i]) < 1e-12 and b.height == 0)
    res["funding_altwk_vs_lake"] = {"checked": len(rows), "ok": int(sum(rows))}
    # bars: last / mark / index 1h: a bar is invisible before its close, visible after, known_ts >= close_ts
    for pt, start in (("last", C.utc(2021, 1, 1)), ("mark", C.utc(2026, 10, 2)), ("index", C.utc(2020, 4, 1))):
        d = C.lake_bars(pt, None, start)
        rows = []
        for i in RNG.choice(d.height, k, replace=False):
            row = d.row(int(i), named=True)
            ok_known = row["known_ts"] >= row["close_ts"]
            pre = lk.read_asof("bars", row["close_ts"] - timedelta(seconds=1), symbols=[row["symbol"]], start=row["event_ts"],
                               end=row["event_ts"] + timedelta(seconds=1), filters={"venue": "bybit", "price_type": pt, "freq": "1h"})
            post = lk.read_asof("bars", row["known_ts"], symbols=[row["symbol"]], start=row["event_ts"],
                                end=row["event_ts"] + timedelta(seconds=1), filters={"venue": "bybit", "price_type": pt, "freq": "1h"})
            rows.append(bool(ok_known and pre.height == 0 and post.height == 1 and float(post["close"][0]) == row["close"]))
        res[f"bars_{pt}_1h"] = {"checked": len(rows), "ok": int(sum(rows))}
        del d
    # liquidations (TEST3 window): visible at known_ts, not before event_ts
    lq = lk.read_asof("liquidations", C.LAKE_AS_OF, start=C.utc(2026, 12, 9, 12), end=C.utc(2026, 12, 29), filters={"venue": "bybit"})
    rows = []
    for i in RNG.choice(lq.height, k, replace=False):
        row = lq.row(int(i), named=True)
        pre = lk.read_asof("liquidations", row["event_ts"] - timedelta(milliseconds=1), symbols=[row["symbol"]], start=row["event_ts"],
                           end=row["event_ts"] + timedelta(milliseconds=1), filters={"venue": "bybit"})
        post = lk.read_asof("liquidations", row["known_ts"], symbols=[row["symbol"]], start=row["event_ts"],
                            end=row["event_ts"] + timedelta(milliseconds=1), filters={"venue": "bybit"})
        rows.append(bool(row["known_ts"] >= row["event_ts"] and pre.height == 0 and post.height >= 1))
    res["liquidations"] = {"checked": len(rows), "ok": int(sum(rows)), "sides": lq.group_by("side").len().to_dicts()}
    # recorded snapshots: printed funding last_ts and regime bar_close <= as_of; geometry as_of within 30 min of xs as_of
    rows = []
    for s in _pick(C.snapshot_dirs(), k):
        d = json.loads((s / "xs.json").read_text(encoding="utf-8"))
        g = json.loads((s / "geometry.json").read_text(encoding="utf-8")) if (s / "geometry.json").is_file() else None
        a = C.datetime.fromisoformat(d["as_of"])
        ok = all(C.datetime.fromisoformat(t["funding"]["last_ts"]) <= a for t in d["tokens"] if t["funding"].get("last_ts"))
        ok &= all(C.datetime.fromisoformat(t["regime"]["bar_close"]) <= a for t in d["tokens"] if t["regime"].get("bar_close"))
        if g:
            ok &= abs((C.datetime.fromisoformat(g["as_of"]) - a).total_seconds()) < 1800
        rows.append(bool(ok))
    res["snapshots"] = {"checked": len(rows), "ok": int(sum(rows))}
    return res


# ------------------------------------------------------------------------------------------------ mechanics / counts
def counts_fread() -> dict:
    tab = F.build_origins(counts_only=True)
    return tab


def counts_mark() -> dict:
    types = C.lake_symbol_types()
    m = C.lake_bars("mark", None, C.utc(2026, 10, 1))
    la = C.lake_bars("last", None, C.utc(2026, 10, 1))
    j = m.join(la, on=["symbol", "event_ts"], suffix="_l", how="inner")
    flat = int((m["high"] == m["low"]).sum())
    per = m.group_by("symbol").len()
    return {"mark_rows": m.height, "last_rows_since_1001": la.height, "joined": j.height, "symbols": per.height,
            "rows_per_symbol_min_med_max": [int(per["len"].min()), int(per["len"].median()), int(per["len"].max())],
            "flat_mark_bars": flat, "tradfi_symbols": sum(C.is_tradfi(s, types) for s in per["symbol"].to_list()),
            "mark_high_lt_close": int((m["high"] < m["close"]).sum()), "mark_low_gt_close": int((m["low"] > m["close"]).sum())}


def counts_basis() -> dict:
    from collections import Counter

    A, B = C.utc(2026, 12, 21), C.utc(2026, 12, 30)
    cnt = {"A": Counter(), "B": Counter()}
    cls = {}
    for s, d in C.iter_xs():
        a = C.datetime.fromisoformat(d["as_of"])
        part = "A" if a < A else ("B" if a < B else None)
        if part is None:
            continue
        for t in d["tokens"]:
            if t.get("basis_bp", {}).get("mark_index") is not None:
                cnt[part][t["symbol"]] += 1
                cls[t["symbol"]] = t["asset_class"]
    both = [s for s in cls if cnt["A"][s] >= 100 and cnt["B"][s] >= 100]
    return {"tokens_seen": len(cls), "tokens_ge100_both": len(both),
            "crypto_ge100_both": sum(cls[s] == "crypto" for s in both), "tradfi_ge100_both": sum(cls[s] == "tradfi" for s in both)}


def counts_lq4f() -> dict:
    from ai_trader.research.readaud import lq4f

    return lq4f.counts()


def counts_wknd() -> dict:
    from ai_trader.research.readaud import wknd

    return wknd.counts()


def counts_rsf() -> dict:
    from ai_trader.research.readaud import rsf

    return rsf.counts()


PARTS = {
    "funding_stats": repro_funding_stats, "vec_funding": repro_vectorised_funding, "regime_cells": repro_regime_cells,
    "relative_strength": repro_relative_strength, "flags": repro_flags_annualise, "weekday": C.weekday_factors,
    "pit": pit_checks, "fread": counts_fread, "mark": counts_mark, "basis": counts_basis, "lq4f": counts_lq4f,
    "wknd": counts_wknd, "rsf": counts_rsf,
}


def main(argv: list[str]) -> None:
    parts = argv or list(PARTS)
    fname = "d0_b.json" if os.environ.get("READAUD_D0B") else "d0.json"
    path = C.OUT / fname
    res = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    for p in parts:
        t0 = C.datetime.now(C.UTC)
        try:
            res[p] = PARTS[p]()
        except Exception as e:  # noqa: BLE001
            import traceback

            res[p] = {"error": f"{type(e).__name__}: {e}", "tb": traceback.format_exc()[-1500:]}
        res[p + "_secs"] = round((C.datetime.now(C.UTC) - t0).total_seconds(), 1)
        C.save(fname, res)
        print(p, json.dumps(C.jsonable(res[p]), default=float)[:1500], flush=True)
    _ = math


if __name__ == "__main__":
    main(sys.argv[1:])
