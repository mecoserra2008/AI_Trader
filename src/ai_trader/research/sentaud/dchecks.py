"""SENTAUD exact checks (block SENTAUD-D in research/hypotheses.yaml, registered 06fe4d8 before any check). Light.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/ops/governor.py run --mb 400 --slots light --threads 1 --name sentaud -- \\
        .venv/Scripts/python.exe -W ignore -m ai_trader.research.sentaud.dchecks [d_sent_1 d_sent_2 d_sent_4 d_news_1 d_news_2 d_news_3]

Writes data/research/sentaud/<id>.json. Deterministic counts only.
"""

from __future__ import annotations

import sys
from collections import Counter
from datetime import timedelta

import numpy as np

from ai_trader.desk import sentiment as S

from . import common as C
from . import data as D


def _q(x, qs=(0.5, 0.9)) -> dict:
    x = np.asarray([v for v in x if v is not None and np.isfinite(v)], float)
    if not len(x):
        return {"n": 0}
    return {"n": int(len(x)), **{f"q{int(q * 100)}": float(np.quantile(x, q)) for q in qs}, "max": float(x.max()), "min": float(x.min())}


def dedup_events(rows: list[tuple], hours: int = C.DEDUP_H) -> list[tuple]:
    """rows (ticker, t, ...) sorted by t: keep a row iff no kept row of the same ticker lies in (t - hours, t)."""
    last: dict[str, object] = {}
    keep = []
    for r in sorted(rows, key=lambda r: r[1]):
        tk, t = r[0], r[1]
        if tk in last and (t - last[tk]) < timedelta(hours=hours):
            continue
        last[tk] = t
        keep.append(r)
    return keep


# ============================================================================ D-SENT-1
def d_sent_1(snaps=None, store=None) -> dict:
    snaps = snaps or D.snapshots()
    store = store or D.Store()
    since_status = D.collected_since()
    n_rows = agree = 0
    flips = {"how": Counter(), "hod": Counter()}
    created = {"how": Counter(), "hod": Counter()}
    insuff_how = 0
    printed = Counter()
    for s in snaps:
        t = s["as_of"]
        since = C.ts(s["sent"].get("collected_since")) or since_status
        rows = s["sent"].get("tickers", [])
        tks = [r["ticker"] for r in rows]
        live = D.replay_labels(store, t, tks, since)
        items = store.items_for(t, days=31)
        panel = S.hourly_panel(items, t, hours=4 * 168 + C.RECENT_H + 2)
        for r in rows:
            tk, lab = r["ticker"], r.get("trend")
            n_rows += 1
            agree += int(live[tk]["trend"] == lab and live[tk]["z_mentions"] == r.get("z_mentions"))
            printed[lab] += 1
            how = D.alt_trend(panel.get(tk, {}), t, since, 168, 4, 12)
            hod = D.alt_trend(panel.get(tk, {}), t, since, 24, 7, 18)
            insuff_how += int(how["trend"] == "insufficient")
            for nm, alt in (("how", how), ("hod", hod)):
                if alt["trend"] == "insufficient":
                    continue
                if lab in ("rising", "falling"):
                    flips[nm][(lab, "n")] += 1
                    flips[nm][(lab, "flip")] += int(alt["trend"] != lab)
                    flips[nm][(lab, f"to_{alt['trend']}")] += 1
                elif lab == "flat" and alt["trend"] in ("rising", "falling"):
                    created[nm][alt["trend"]] += 1
    out = {"snapshots": len(snaps), "rows": n_rows, "replay_agreement": agree / n_rows if n_rows else None, "replay_agree_rows": agree,
           "printed_labels": dict(printed), "insufficient_how_rows": insuff_how}
    for nm in ("how", "hod"):
        f = flips[nm]
        out[nm] = {lab: {"n": f[(lab, "n")], "flip": f[(lab, "flip")], "flip_share": f[(lab, "flip")] / f[(lab, "n")] if f[(lab, "n")] else None,
                         "to": {k[1][3:]: v for k, v in f.items() if k[0] == lab and k[1].startswith("to_")}}
                   for lab in ("rising", "falling")}
        out[nm]["created_from_flat"] = dict(created[nm])
    out["result"] = "descriptive"
    out["rate"] = out["how"]["rising"]["flip_share"]
    return out


# ============================================================================ D-SENT-2
def d_sent_2(snaps=None) -> dict:
    snaps = snaps or D.snapshots()
    rising = []
    for s in snaps:
        for r in s["sent"].get("tickers", []):
            if r.get("trend") == "rising":
                m = r.get("mentions_recent_per_h")
                n6 = int(round(6 * m)) if m is not None else None
                rising.append((r["ticker"], s["as_of"], n6))
    ev = dedup_events(rising)

    def dist(rows):
        n6 = [r[2] for r in rows if r[2] is not None]
        b = Counter("0" if v == 0 else "1" if v == 1 else "2" if v == 2 else "3-5" if v <= 5 else "6+" for v in n6)
        le2 = sum(1 for v in n6 if v <= 2)
        grp = {}
        for g, f in (("BTC", lambda tk: tk == "BTC"), ("ETH", lambda tk: tk == "ETH"), ("other", lambda tk: tk not in ("BTC", "ETH"))):
            sub = [r for r in rows if f(r[0]) and r[2] is not None]
            grp[g] = {"n": len(sub), "le2": sum(1 for r in sub if r[2] <= 2)}
        return {"n": len(rows), "n6_dist": dict(b), "le2": le2, "le2_share": le2 / len(n6) if n6 else None, "by_group": grp}

    out = {"snapshots": len(snaps), "rows": dist(rising), "events": dist(ev),
           "tickers_with_rising": len({r[0] for r in rising})}
    out["result"] = "descriptive"
    out["rate"] = out["rows"]["le2_share"]
    return out


# ============================================================================ D-SENT-4
def d_sent_4(t=None) -> dict:
    import polars as pl

    t = D.tuples() if t is None else t
    docs = t.sort("k").unique("doc_id", keep="first", maintain_order=True)
    docs = docs.with_columns(((pl.col("knowledge_ts") - pl.col("source_ts")).dt.total_seconds() / 3600).alias("lat_k"),
                             ((pl.col("extracted_ts") - pl.col("source_ts")).dt.total_seconds() / 3600).alias("lat_x"))

    def summ(d):
        lk = d["lat_k"].drop_nulls().to_numpy()
        lx = d["lat_x"].drop_nulls().to_numpy()
        return {"docs": d.height, "lat_knowledge_h": _q(lk, (0.1, 0.5, 0.9)), "lat_extracted_h": _q(lx, (0.5, 0.9)),
                "share_gt6h": float(np.mean(lk > 6)) if len(lk) else None, "share_gt24h": float(np.mean(lk > 24)) if len(lk) else None,
                "negative": int(np.sum(lk < 0))}

    fwd = docs.filter(pl.col("knowledge_ts") >= C.FORWARD_FROM)
    out = {"tuples": t.height, "all": summ(docs), "forward": summ(fwd),
           "by_source_kind": {k: summ(docs.filter(pl.col("source_kind") == k)) for k in sorted(docs["source_kind"].unique().to_list())},
           "forward_by_source_kind": {k: summ(fwd.filter(pl.col("source_kind") == k)) for k in sorted(fwd["source_kind"].unique().to_list())},
           "knowledge_ts_range": [str(docs["knowledge_ts"].min()), str(docs["knowledge_ts"].max())]}
    out["result"] = "descriptive"
    out["rate"] = out["forward"]["share_gt24h"]
    return out


# ============================================================================ D-NEWS-1
def d_news_1(snaps=None) -> dict:
    snaps = snaps or D.snapshots()
    polls = D.parse_collect_log()
    pts = np.array([int(p["ts"].timestamp()) for p in polls], np.int64)
    ok = np.array([p["feed_errors"] < 7 for p in polls], bool)
    log_end = polls[-1]["ts"] if polls else None
    n = stale = stale_alive = stale_polled = stale_dead = fresh_dead = in_log = 0
    gaps_stale_alive = []
    for s in snaps:
        nj = D.read_json(s["dir"] / "news.json")
        if not nj:
            continue
        n += 1
        t = s["as_of"]
        col = nj.get("collector") or {}
        lc = C.ts(s["sent"].get("last_collect"))
        alive = lc is not None and timedelta(0) <= t - lc <= timedelta(minutes=20)
        covered = log_end is not None and t <= log_end
        in_log += int(covered)
        a, b = int((t - timedelta(minutes=45)).timestamp()), int(t.timestamp())
        sel = (pts > a) & (pts <= b)
        polled = bool(np.any(sel & ok))
        if col.get("stale"):
            stale += 1
            stale_alive += int(alive)
            stale_polled += int(polled)
            stale_dead += int(not alive)
            if alive:
                li = C.ts(col.get("last_item_seen"))
                gaps_stale_alive.append((t - li).total_seconds() / 60 if li else None)
        elif lc is None or t - lc > timedelta(minutes=45):
            fresh_dead += 1
    out = {"snapshots": n, "stale": stale, "stale_alive": stale_alive, "stale_polled_ok_logged": stale_polled, "stale_not_alive": stale_dead,
           "not_stale_but_last_collect_old": fresh_dead, "log_passes": len(polls), "log_passes_all_feeds_failed": int((~ok).sum()) if len(ok) else 0,
           "log_end": log_end, "snapshots_within_log": in_log, "minutes_since_item_when_stale_alive": _q(gaps_stale_alive, (0.5, 0.9))}
    out["result"] = "mismatch" if stale_alive > 0 else "match"
    out["bug"] = stale_alive > 0
    out["rate"] = stale_alive / stale if stale else None
    return out


# ============================================================================ D-NEWS-2
def d_news_2(cards=None, t_all=None) -> dict:
    """As registered (tuples as challenge.Data.tuples reads them today), plus a disclosed sensitivity added after the first
    run showed replay agreement 0.72: the same with tuples extracted by the card's as_of (extracted_ts <= as_of, the
    store's availability rule, amendment A1), i.e. what the card could see."""
    cards = cards if cards is not None else D.cards()
    t_all = D.tuples_with_dir() if t_all is None else t_all
    out = _d_news_2(cards, t_all, pit=False)
    out["pit_sensitivity"] = {k: v for k, v in _d_news_2(cards, t_all, pit=True).items() if k not in ("result", "bug", "rate")}
    return out


def _d_news_2(cards, t_all, pit: bool) -> dict:
    import polars as pl

    from ai_trader.desk import challenge as CH

    n_cards = with_tuples = agree = evaluated = flips = printed_fired = printed_pts = 0
    share_scope, share_macro, share_cw, share_old = [], [], [], []
    flip_rows = []
    for f in cards:
        a = f["as_of"]
        tt = D.tuples_as_card(t_all, a)
        if pit and tt is not None:
            tt = tt.filter(pl.col("extracted_ts") <= a)
            tt = tt if tt.height else None
        for c in f["cards"]:
            n_cards += 1
            sym, side = c["symbol"], (1 if c.get("side") == "long" else -1)
            cls = c.get("asset_class") or CH.asset_class(sym)
            drv = CH.drivers_for(sym)[1]
            nw = CH.news_features(tt, sym, drv, cls, side, a)
            pr = c.get("news") or {}
            pp = (c.get("points") or {}).get("N_net")
            printed_pts += int(pp is not None)
            printed_fired += int(pp is not None and pp.get("pts") == 1)
            agree += int(nw.get("n_24h") == pr.get("n_24h") and nw.get("net_24h") == pr.get("net_24h"))
            if tt is None or not nw.get("n_24h"):
                continue
            with_tuples += 1
            x = tt.with_columns(pl.col("assets").list.eval(pl.element().is_in(list({sym, *drv}))).list.any().fill_null(False).alias("_hit"))
            if cls == "oil":
                mask = pl.col("_hit") | pl.col("title").fill_null("").str.contains(r"(?i)\b(oil|crude|opec|brent|wti|barrel|petroleum|gasoline)\b")
            elif cls == "crypto":
                mask = pl.col("_hit") | pl.col("scope").is_in(["crypto_wide", "macro"])
            else:
                mask = pl.col("_hit") | pl.col("scope").is_in(["macro"])
            x = x.filter(mask).with_columns((pl.col("magnitude").fill_null(0.5) * pl.col("certainty").fill_null(0.5) * pl.col("novelty").fill_null(1.0)).alias("w"))
            b = x.filter((pl.col("knowledge_ts") > a - timedelta(hours=24)) & (pl.col("knowledge_ts") <= a))
            sw = float(b["w"].sum())
            if b.height != nw["n_24h"] or not sw > 0:
                continue
            so = b.filter(~pl.col("_hit"))
            mac = so.filter(pl.col("scope") == "macro")
            cw = so.filter(pl.col("scope") == "crypto_wide")
            share_scope.append(float(so["w"].sum()) / sw)
            share_macro.append(float(mac["w"].sum()) / sw)
            share_cw.append(float(cw["w"].sum()) / sw)
            share_old.append(float(b.filter(pl.col("source_ts") < a - timedelta(hours=24))["w"].sum()) / sw)
            if b.height >= CH.NEWS_MIN:
                evaluated += 1
                nn = float((b["w"] * b["polarity"]).sum()) / sw
                bad = nn * side < CH.NEWS_AGAINST
                r = b.filter(~(~pl.col("_hit") & (pl.col("scope") == "macro")))
                sw2 = float(r["w"].sum())
                bad2 = r.height >= CH.NEWS_MIN and sw2 > 0 and (float((r["w"] * r["polarity"]).sum()) / sw2) * side < CH.NEWS_AGAINST
                if bad != bad2:
                    flips += 1
                    flip_rows.append({"file": f["file"], "symbol": sym, "side": c.get("side"), "net": nn, "n": b.height,
                                      "net_wo_macro": (float((r["w"] * r["polarity"]).sum()) / sw2) if sw2 > 0 else None, "n_wo_macro": r.height})
    out = {"card_files": len(cards), "cards": n_cards, "replay_agreement": agree / n_cards if n_cards else None, "replay_agree": agree,
           "cards_with_0_24h_tuples": with_tuples, "weight_share_scope_only": _q(share_scope, (0.5, 0.9)),
           "weight_share_macro_scope_only": _q(share_macro, (0.5, 0.9)), "mean_share_macro_scope_only": float(np.mean(share_macro)) if share_macro else None,
           "weight_share_crypto_wide_scope_only": _q(share_cw, (0.5, 0.9)),
           "weight_share_source_older_24h": _q(share_old, (0.5, 0.9)), "mean_share_source_older_24h": float(np.mean(share_old)) if share_old else None,
           "n_net_points_evaluated": evaluated, "n_net_points_changed": flips, "changed": flip_rows[:20],
           "printed_n_net_points": printed_pts, "printed_n_net_fired": printed_fired}
    out["result"] = "mismatch" if flips > 0 else "match"
    out["bug"] = flips > 0
    out["rate"] = flips / evaluated if evaluated else None
    return out


# ============================================================================ D-NEWS-3
def d_news_3(snaps=None) -> dict:
    import polars as pl

    snaps = snaps or D.snapshots()
    cache: dict = {}

    def fwd(cur: str, t):
        key = (cur, t.date().isoformat(), t.hour)
        if key not in cache:
            p = C.FWD / t.date().isoformat() / f"{cur}_{t.hour:02d}.parquet"
            cache[key] = pl.read_parquet(p, columns=["snap_ts", "expiry_ts", "underlying_price", "open_interest"]) if p.is_file() else None
        return cache[key]

    errs, n_snap, oi_rel = [], 0, []
    per_snap_max = []
    unmatched = 0
    for s in snaps:
        t = s["as_of"]
        if t < C.NEWS3_FROM:
            continue
        nj = D.read_json(s["dir"] / "news.json")
        opts = (nj or {}).get("options") or {}
        got = False
        for cur in ("BTC", "ETH"):
            o = opts.get(cur) or {}
            if o.get("status") != "ok" or not o.get("underlying"):
                continue
            frames = [f for f in (fwd(cur, t), fwd(cur, t - timedelta(hours=1))) if f is not None]
            if not frames:
                unmatched += len(o.get("expiries", []))
                continue
            fr = pl.concat(frames).filter((pl.col("snap_ts") <= t) & (pl.col("snap_ts") >= t - timedelta(minutes=10)))
            if fr.height == 0:
                unmatched += len(o.get("expiries", []))
                continue
            last = fr.filter(pl.col("snap_ts") == fr["snap_ts"].max())
            mx = 0.0
            for e in o.get("expiries", []):
                ex = C.ts(e["expiry"])
                m = last.filter(pl.col("expiry_ts") == ex)
                if m.height == 0 or not m["underlying_price"][0]:
                    unmatched += 1
                    continue
                err = 1e4 * (float(o["underlying"]) / float(m["underlying_price"][0]) - 1)
                errs.append(err)
                mx = max(mx, abs(err))
                if m["open_interest"][0]:
                    oi_rel.append(float(e["oi_coins"]) / float(m["open_interest"][0]) - 1)
                got = True
            per_snap_max.append(mx)
        n_snap += int(got)
    ae = np.abs(np.asarray(errs, float))
    out = {"snapshots_matched": n_snap, "snapshot_expiries": int(len(ae)), "unmatched_expiries": unmatched,
           "abs_err_bp": _q(ae, (0.5, 0.9)), "share_gt10bp": float(np.mean(ae > 10)) if len(ae) else None,
           "share_gt1bp": float(np.mean(ae > 1)) if len(ae) else None, "per_snapshot_max_bp": _q(per_snap_max, (0.5, 0.9)),
           "signed_err_bp": _q(errs, (0.1, 0.5, 0.9)), "oi_coins_vs_fwd_rel": _q(oi_rel, (0.1, 0.5, 0.9))}
    mx = float(ae.max()) if len(ae) else 0.0
    out["result"] = "mismatch" if mx > 1 else "match"
    out["bug"] = mx > 1
    out["rate"] = out["share_gt10bp"]
    return out


STEPS = ("d_sent_1", "d_sent_2", "d_sent_4", "d_news_1", "d_news_2", "d_news_3")
IDS = {"d_sent_1": "D-SENT-1", "d_sent_2": "D-SENT-2", "d_sent_4": "D-SENT-4", "d_news_1": "D-NEWS-1", "d_news_2": "D-NEWS-2", "d_news_3": "D-NEWS-3"}


def main(steps) -> None:
    snaps = D.snapshots()
    store = None
    for st in steps:
        if st == "d_sent_1":
            store = store or D.Store()
            r = d_sent_1(snaps, store)
        elif st in ("d_sent_2", "d_news_1", "d_news_3"):
            r = globals()[st](snaps)
        else:
            r = globals()[st]()
        C.save(f"{IDS[st]}.json", r)
        C.log(st, {k: r[k] for k in ("result", "rate") if k in r})


if __name__ == "__main__":
    main(sys.argv[1:] or STEPS)
