"""LATEREAD2 frozen statistics and data access (frozen at the LATEREAD2 premise commit, before any 2027 data exists).

MEC-RV4-LEG-L      MEC-RV4-LEG's leg statistic on January 2027. Minutes: the xvenue journal 2026-12-31 22:00 .. 2027-02-01 01:01
                   through janrep.frozen.xv_extract_window (MICROREP's extractor with the window as a parameter); spikes:
                   janrep.frozen.window_events (microrep.common.xv_events, REP-RV4-XV7's rule) with spike minute in January;
                   legs: leg_table (xvbasis.legs.grids + event_legs on the given minutes; xvbasis.common.legs / consensus_legs).
                   Statistic: event-level mean C_by_rel_60 pooled over the six XV7 venues (consensus of >= 3 other venues),
                   coin-day cluster bootstrap (xvbasis.common.seg_test = microrep.common.seg_test, 2,000 draws): supports iff
                   p(mean > 1 bp) < 0.05 and mean >= 2 bp; contradicts iff p(mean < 2 bp) < 0.05. Arms: per venue (Holm over
                   six), h = 5 / 15, consensus >= 2, tick-bound coins excluded, Bybit share S.
TRT-BASISCTR-L     TRT-BASISCTR's statistic (xvbasis.ctr: eligible, median centre, v1ccost.common.trait_test, ctr_rule) with
                   December 2026 first-seen xs.json snapshots as the base and January 2027 as the target.
REP-AS1-SPOT-L     REP-AS1-SPOT's statistic: microrep AS1Stream over the 20 Bybit spot books (untested2.flow3s.SPOT), flow_3s
                   spot days 2026-12-31 (warm-up) .. 2027-02-01 (tail; lake, else data/archive through the same reader), hours
                   scored in January (the last hour's 60 / 300 s markouts complete on 02-01); event-level mean 30 s markout, symbol-day cluster seg_test(h0 0, material 0.2 bp):
                   supports iff p(mean > 0) < 0.05 and mean >= 0.2 bp; contradicts iff p(mean < 0.2) < 0.05. 60 / 300 s arms.
AUD-PEGT-L         AUD-PEGT's comparison on January 2027: a c3 cache of the 23 Universe L coins rebuilt from flow_3s with
                   c3_build_day (costaud.build.compact, the same columns and late flag), COSTAUD's peg_rows through
                   costsess.pegt.sim_symbol at each 4h close of January (anchor 'close') and at close + 13 min ('m13',
                   registered), the recorded AI decided_at ('post', arm), close + 9 / 39 min (arms); pairs costsess.pegt
                   .pair_table; one part: costsess.common.mean_vs_bar per component (fill bar 0.03, cost bar 0.5 bp, pigeonhole
                   symbol x day bootstrap); supports iff a component's Holm-adjusted p_gt < 0.05; contradicts iff both p_lt <
                   0.05.
MEC-TFOPEN-SLIP-L  tfrep.slip's ratio R = p99(S | trigger in [09:30, 09:35) ET) / p99(S | other us_cash) on stock / ETF perps,
                   UTC-day block bootstrap (tfrep.slip.ratio_cell, min 100 events and 10 days inside), on STOPTAPE-format events
                   with triggers in 2027-01-01 .. 02-28 (the user's MSTAPE extraction, data/research/mstape/events_2027, with
                   stype); sessions by janrep.common.session_of (2027 NYSE closures). supports iff lb95 > 1, R >= 2 and p < 0.05;
                   contradicts iff ub95 < 1.25.
SURF-POOL-L        The 1d 50 / 50 linear pool of SURF's RND* and log-HAR-t densities against log-HAR-t on log score at the 08:00
                   UTC origins of 2027-01-01 .. 06-30 (surf.data.origins at 2027-07-02 00:00 UTC, surf.run.forecasts with the
                   fit-period parameters), per-date mean over BTC and ETH of ls_MIX - ls_HAR-t (surf.run.date_avg's rule),
                   surf.scoring.dm_one_sided(h = 1): supports iff p_gt < 0.05; contradicts iff p_lt < 0.05.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl

from . import common as C


# ============================================================================================ MEC-RV4-LEG-L
def leg_table(df: pl.DataFrame, E: pl.DataFrame, t0_ms: int, t1_ms: int) -> pl.DataFrame:
    """xvbasis.legs.grids + event_legs on the given minute frame (xv_minutes schema) and events (venue, coin, ms, exc_bp, R):
    relative and absolute legs at h = 5 / 15 / 60 (the 1h sigma arm is not computed)."""
    from ai_trader.research.xvbasis import common as X

    n = (t1_ms - t0_ms) // C.MIN
    G: dict[str, dict[str, np.ndarray]] = {}
    for coin in X.COINS:
        d = df.filter(pl.col("coin") == coin)
        if d.height == 0:
            continue
        i = ((d["ms"].to_numpy() - t0_ms) // C.MIN).astype(np.int64)
        k = (i >= 0) & (i < n)
        g = {}
        mb = np.full(n, np.nan)
        mb[i[k]] = np.where(d["by_ok"].to_numpy(), d["mid_by"].to_numpy(), np.nan)[k]
        g["mid_by"] = mb
        for v in ("bn", *X.VENUES_XV7):
            a = np.full(n, np.nan)
            a[i[k]] = d[f"b_{v}"].cast(pl.Float64).fill_null(np.nan).to_numpy()[k]
            g[v] = a
        G[coin] = g
    rows = []
    for (v, coin), g in E.group_by(["venue", "coin"], maintain_order=True):
        if coin not in G or v not in G[coin]:
            continue
        i = ((g["ms"].to_numpy() - t0_ms) // C.MIN).astype(np.int64)
        gg = G[coin]
        b, mb = gg[v], gg["mid_by"]
        rec = {"venue": [v] * len(i), "coin": [coin] * len(i), "ms": g["ms"].to_numpy(), "exc_bp": g["exc_bp"].to_numpy(), "R": g["R"].to_numpy(),
               "day": g["ms"].to_numpy() // C.DAY}
        for h in X.LEG_H:
            j = i + h
            okj = j < n
            jj = np.where(okj, j, 0)
            L = X.legs(g["exc_bp"].to_numpy(), b[i], np.where(okj, b[jj], np.nan), mb[i], np.where(okj, mb[jj], np.nan))
            for k, a in L.items():
                rec[f"{k}_{h}"] = a
            K = [k for k in X.CONSENSUS_VENUES if k != v]
            Bt = np.column_stack([gg[k][i] for k in K])
            Bh = np.column_stack([np.where(okj, gg[k][jj], np.nan) for k in K])
            R = X.consensus_legs(g["exc_bp"].to_numpy(), b[i], np.where(okj, b[jj], np.nan), Bt, Bh)
            for k in ("C_by_rel", "C_v_rel", "n_consensus"):
                rec[f"{k}_{h}"] = R[k]
            R2 = X.consensus_legs(g["exc_bp"].to_numpy(), b[i], np.where(okj, b[jj], np.nan), Bt, Bh, min_n=2)
            rec[f"C_by_rel2_{h}"] = R2["C_by_rel"]
        rows.append(pl.DataFrame(rec))
    return pl.concat(rows).sort(["venue", "coin", "ms"]) if rows else pl.DataFrame()


def rv4_cell(L: pl.DataFrame, col: str, seed: int) -> dict:
    """One part: coin-day cluster sums of `col` -> seg_test(h0 1 bp, material 2 bp); verdict by the registered rule."""
    from ai_trader.research.xvbasis import common as X

    sub = L.filter(pl.col(col).is_finite())
    g = sub.group_by(["coin", "day"]).agg(pl.col(col).sum().alias("s"), pl.len().alias("n"))
    r = X.seg_test(g["s"].to_numpy(), g["n"].to_numpy(), C.RV4_H0, C.RV4_MAT, seed=seed)
    r.update(events=sub.height, verdict="supports" if r.get("pass") else "contradicts" if r.get("contra") else "inconclusive")
    return r


def rv4_parts(L: pl.DataFrame, col: str, seed: int) -> dict:
    """Parent form (xvbasis.legs._seg): Part A / B, seed + part index (RB-1 reproduction only)."""
    from ai_trader.research.xvbasis import common as X

    out = {}
    for i, p in enumerate(("A", "B")):
        sub = L.filter((pl.col("part") == p) & pl.col(col).is_finite())
        g = sub.group_by(["coin", "day"]).agg(pl.col(col).sum().alias("s"), pl.len().alias("n"))
        out[p] = X.seg_test(g["s"].to_numpy(), g["n"].to_numpy(), C.RV4_H0, C.RV4_MAT, seed=seed + i)
    return out


def rv4_stat(L: pl.DataFrame, seed: int = C.SEED + 11) -> dict:
    from ai_trader.research.xvbasis import common as X

    Xv = L.filter(pl.col("venue").is_in(list(X.VENUES_XV7)))
    out = {"primary": rv4_cell(Xv, "C_by_rel_60", seed), "venues": {}}
    for k, v in enumerate(X.VENUES_XV7):
        out["venues"][v] = rv4_cell(Xv.filter(pl.col("venue") == v), "C_by_rel_60", seed + 10 * (k + 1))
    hp = X.holm({v: (out["venues"][v].get("p_gt") if out["venues"][v].get("p_gt") is not None else 1.0) for v in X.VENUES_XV7})
    for v in X.VENUES_XV7:
        out["venues"][v]["holm"] = hp[v]
    out["horizons"] = {h: rv4_cell(Xv, f"C_by_rel_{h}", seed + 100 + h) for h in (5, 15)}
    out["consensus_ge2"] = rv4_cell(Xv, "C_by_rel2_60", seed + 60)
    out["excluding_tick_bound"] = rv4_cell(Xv.filter(~pl.col("coin").is_in(list(C.TICK_BOUND))), "C_by_rel_60", seed + 400)
    q = Xv.filter(pl.col("C_by_rel_60").is_finite())
    out["share_S"] = X.bybit_share(q["C_by_rel_60"].to_numpy(), q["closure_60"].to_numpy()) if q.height else None
    out["verdict"] = out["primary"]["verdict"]
    return out


def rv4_extract_events(lo: datetime, hi: datetime, keep: tuple[datetime, datetime], days: list[str]) -> tuple[pl.DataFrame, pl.DataFrame]:
    from ai_trader.research.janrep import frozen as JF

    t0, t1 = C.ms(lo), C.ms(hi)
    df = JF.xv_extract_window(t0, t1, days)
    if df.height == 0:
        return df, pl.DataFrame()
    ev = JF.window_events(df, t0, t1, C.ms(keep[0]))
    ev = ev.filter(pl.col("ms") < C.ms(keep[1])) if ev.height else ev
    return df, ev


# ============================================================================================ TRT-BASISCTR-L
def basisctr_trait(base_files, target_files, seed: int = C.SEED + 21) -> dict:
    from ai_trader.research.microrep.premise import basis_values
    from ai_trader.research.v1ccost.common import trait_test
    from ai_trader.research.xvbasis import ctr as XC

    vA, vB = basis_values(base_files), basis_values(target_files)
    elig, tf = XC.eligible(vA, vB)
    if len(elig) < 6:
        return {"n_tokens": len(elig), "verdict": "inconclusive", "why": "fewer than 6 eligible tokens"}
    cA = np.array([np.median(vA[s]["b"]) for s in elig])
    cB = np.array([np.median(vB[s]["b"]) for s in elig])
    tA = np.array([np.nanmean(vA[s]["lt"]) for s in elig])
    tB = np.array([np.nanmean(vB[s]["lt"]) for s in elig])
    r = XC.ctr_rule(trait_test(cA, cB, tA, tB, seed=seed, rho_min=0.3))
    return {"test": r, "n_tokens": len(elig), "tokens": elig, "snapshots": {"base": len(base_files), "target": len(target_files)},
            "centre_median_bp": {"base": float(np.median(cA)), "target": float(np.median(cB))},
            "verdict": "supports" if r["pass_rule"] else "contradicts" if r["contra_rule"] else "inconclusive"}


# ============================================================================================ REP-AS1-SPOT-L
def as1_spot_hours(day_list: list[datetime], end_day: datetime, as_of: datetime, lakes: list) -> pl.DataFrame:
    """microrep.flow.run_as1 over the 20 spot books, each day from the first lake (live, then archive) holding its partition."""
    from ai_trader.research.microrep import flow as F
    from ai_trader.research.untested2 import flow3s as U

    def src(d):
        lk = next((x for x in lakes if F.day_symbols(x, d, "spot", as_of)), None)
        if lk is None:
            return iter(())
        return F.read_day(lk, d, "spot", list(U.SPOT), as_of=as_of)

    return F.run_as1(src, lambda d: list(U.SPOT), day_list, end_day)


def as1_spot_stat(H: pl.DataFrame, lo_ms: int, hi_ms: int, seed: int = C.SEED + 31) -> dict:
    from ai_trader.research.microrep import common as MC

    H = H.filter((pl.col("hour") * C.H1 >= lo_ms) & (pl.col("hour") * C.H1 < hi_ms))
    out = {}
    for h in (30, 60, 300):
        G = MC.symday(H, h)
        mat = C.AS1_MAT if h == 30 else C.AS1_H0
        r = MC.seg_test(G["s"].to_numpy(), G["n"].to_numpy(), C.AS1_H0, mat, seed=seed + h)
        r.update(symbols=int(G["symbol"].n_unique()) if G.height else 0, symbol_days=G.height)
        out[f"h{h}"] = r
    p = out["h30"]
    out["verdict"] = "supports" if p.get("pass") else "contradicts" if p.get("contra") else "inconclusive"
    return out


def as1_spot_parts(H: pl.DataFrame, seed: int) -> dict:
    """Parent form (microrep.as1rep._parts at h = 30): Part A / B, seed + 30 + part index (RB-1 reproduction only)."""
    from ai_trader.research.microrep import common as MC

    G = MC.symday(H, 30)
    out = {}
    for i, p in enumerate(("A", "B")):
        g = G.filter(pl.col("part") == p)
        out[p] = MC.seg_test(g["s"].to_numpy(), g["n"].to_numpy(), C.AS1_H0, C.AS1_MAT, seed=seed + 30 + i)
    return out


# ============================================================================================ AUD-PEGT-L
def day_symbols_asof(part, as_of: datetime) -> list[str]:
    q = (f"SELECT DISTINCT symbol FROM read_parquet('{part._glob('flow_3s')}', union_by_name = true) "
         f"WHERE known_ts <= ? ORDER BY symbol")
    return [r[0] for r in part.con.execute(q, [as_of]).fetchall()]


def c3_build_day(lake, day: datetime, syms: list[str], out_dir: Path, as_of: datetime) -> dict:
    """costaud.build.build_day restricted to `syms`, with the read time and the output directory as parameters."""
    import pyarrow.parquet as pq

    from ai_trader.research.costaud import build as CB
    from ai_trader.research.untested2.flow3s import DayPart

    out = Path(out_dir) / f"{day.date().isoformat()}.parquet"
    if out.is_file():
        return {"day": day.date().isoformat(), "skipped": True}
    part = DayPart(lake, day, "linear")
    if not part.exists():
        return {"day": day.date().isoformat(), "symbols": 0, "rows": 0}
    have = set(day_symbols_asof(part, as_of))
    use = [s for s in syms if s in have]
    tmp = C.guard(out.with_suffix(".parquet.part"))
    w, rows, kmax = None, 0, None
    for i in range(0, len(use), CB.BATCH):
        df = part.read_asof("flow_3s", as_of, symbols=use[i:i + CB.BATCH], start=day, end=day + timedelta(days=1),
                            filters={"venue": "bybit", "category": "linear"}, columns=CB.COLS)
        if df.height == 0:
            continue
        k = df["known_ts"].max()
        kmax = k if kmax is None or k > kmax else kmax
        c = CB.compact(df)
        rows += c.height
        t = c.to_arrow()
        if w is None:
            w = pq.ParquetWriter(str(tmp), t.schema, compression="zstd")
        w.write_table(t, row_group_size=28_800)
        del df, c, t
    if w is not None:
        w.close()
    if kmax is not None and kmax > as_of:
        raise RuntimeError("look-ahead: known_ts > as_of")
    if rows:
        tmp.replace(out)
    return {"day": day.date().isoformat(), "symbols": len(use), "rows": rows, "kmax": str(kmax) if kmax is not None else None}


def instruments_hist(as_of: datetime) -> pl.DataFrame:
    """Linear instrument snapshots known at as_of (symbol, symbol_type, tick_size, k_ms), for costaud.measure.sym_meta."""
    from ai_trader.storage.lake import Lake

    lk = Lake()
    d = lk.read_asof("instruments", as_of, columns=["symbol", "category", "symbol_type", "tick_size", "known_ts"])
    return (d.filter(pl.col("category") == "linear").with_columns(pl.col("known_ts").dt.epoch("ms").alias("k_ms"))
            .unique(["symbol", "k_ms"], keep="last").sort("k_ms"))


def pegt_anchors(lo: datetime, hi: datetime, posts: list[dict]) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """name -> (close_ms, anchor_ms): every 4h close in [lo, hi) at offset 0 ('close'), + 13 min ('m13', registered), + 9 /
    + 39 min (arms) and the recorded posting times ('post', arm); a window end (+ 15 min + 3 candles) must fall before hi."""
    c0, c1 = C.ms(lo), C.ms(hi)
    closes = np.arange(c0, c1, 4 * C.H1, dtype=np.int64)
    out = {"close": (closes, closes.copy())}
    for k, m in (("m13", C.PEGT_LAG_MIN), ("m9", 9), ("m39", 39)):
        t = closes + m * C.MIN
        ok = t + 15 * C.MIN + 9_000 < c1
        out[k] = (closes[ok], t[ok])
    if posts:
        out["post"] = (np.array([p["close_ms"] for p in posts], np.int64), np.array([p["post_ms"] for p in posts], np.int64))
    return out


def pegt_posts(lo: datetime, hi: datetime) -> list[dict]:
    """costsess.pegt.posting_times' rule on [lo, hi): AI sessions (book_run 'ai', not a pipeline test or dry run) at a 4h slot
    with decided_at, the window end before hi; one per slot (the earliest as_of)."""
    from ai_trader.research.costsess import pegt as CP

    keep = {}
    for r in CP.sessions_raw():
        if not r.get("has_session") or r.get("book_run") != "ai" or r.get("pipeline_test") or r.get("dry_run"):
            continue
        sl, dec, a = r.get("slot"), r.get("decided_at"), r.get("as_of")
        if sl is None or dec is None or a is None or sl.hour % 4 or sl.minute or sl < lo:
            continue
        if C.ms(dec) + 15 * C.MIN + 9_000 >= C.ms(hi):
            continue
        k = C.ms(sl)
        if k not in keep or C.ms(a) < keep[k]["asof_ms"]:
            keep[k] = {"id": r["id"], "close_ms": k, "asof_ms": C.ms(a), "post_ms": C.ms(dec)}
    return [keep[k] for k in sorted(keep)]


def pegt_symbol(sym: str, c3_dir: Path, lo: datetime, hi: datetime, anc: dict, inst: pl.DataFrame) -> pl.DataFrame:
    """COSTAUD's peg_rows at every anchor for one coin (costsess.pegt.sim_symbol on arrays loaded from c3_dir)."""
    from ai_trader.research.costaud import measure as M
    from ai_trader.research.costsess import pegt as CP

    files = sorted(Path(c3_dir).glob("20??-??-??.parquet"))
    d = M.load_sym(sym, start=lo, end=hi + timedelta(hours=1), files=files)
    if d.height == 0:
        return pl.DataFrame()
    a = M.arrays(d)
    del d
    _, tick = M.sym_meta(inst, sym, a["ms"])
    return CP.sim_symbol(sym, anc, tuple(anc), loaded=(a, tick))


def pegt_one_part(J: pl.DataFrame, seed: int = C.SEED + 41) -> dict:
    from ai_trader.research.costsess import common as CS

    out = {"pairs": J.height, "coins": J["symbol"].n_unique() if J.height else 0, "closes": J["close_ms"].n_unique() if J.height else 0}
    for k, (comp, bar) in enumerate((("fill", C.PEGT_FILL_BAR), ("cost", C.PEGT_COST_BAR))):
        out[comp] = CS.mean_vs_bar(J[f"y_{comp}"].to_numpy(), J["symbol"].to_numpy(), J["day"].to_numpy(), bar, seed=seed + k) if J.height else {"n": 0}
    dec = {c: out[c].get("p_gt") for c in ("fill", "cost")}
    adj = CS.holm({c: (v if v is not None else 1.0) for c, v in dec.items()})
    sup = any(v is not None and v < 0.05 for v in adj.values())
    con = all(out[c].get("p_lt") is not None and out[c]["p_lt"] < 0.05 for c in ("fill", "cost"))
    out.update(holm=adj, verdict="supports" if sup else "contradicts" if con else "inconclusive")
    return out


# ============================================================================================ MEC-TFOPEN-SLIP-L
def tfopen_label(tf: pl.DataFrame) -> pl.DataFrame:
    """Session (janrep.common.session_of: 2026 tables + the 2027 January-February NYSE closures) and New York minute of the
    trigger; stock / ETF only."""
    from ai_trader.research.janrep import common as JC
    from ai_trader.research.tfrep import common as TC

    t = tf["t_trig"].to_numpy().astype(np.int64)
    d = tf.with_columns(pl.Series("session", JC.session_of(t).astype(str)), pl.Series("et_min", TC.et_minutes(t)))
    return d.filter(pl.col("stype").is_in(["stock", "ETF"]))


def tfopen_stat(d: pl.DataFrame, seed: int = C.SEED + 51) -> dict:
    from ai_trader.research.tfrep import slip as S

    cash = d.filter(pl.col("session") == "us_cash")
    em = cash["et_min"].to_numpy()
    inside = (em >= C.TF_OPEN[0]) & (em < C.TF_OPEN[1])
    r = S.ratio_cell(cash["S"].to_numpy(), inside, cash["dayi"].to_numpy(), seed, ratio_min=C.TF_RATIO_MIN, contra=C.TF_CONTRA, min_in=100, min_days=10)
    r["verdict"] = "supports" if r.get("pass") else "contradicts" if r.get("fail") else "inconclusive"
    return r


def tfopen_events(ev_dir: Path, lo_ms: int, hi_ms: int) -> pl.DataFrame:
    """STOPTAPE's raw_events + TradFi exclusions on an MSTAPE-format directory whose files also carry `cls` and `stype` (the
    2027 extraction joins COSTAUD's decision class): found, S finite, cls tradfi, trigger in [lo, hi)."""
    from ai_trader.research.stoptape import common as SC
    from ai_trader.research.stoptape import data as SD

    parts = []
    for f in sorted(Path(ev_dir).glob("*.parquet")):
        if f.stem in SC.REFUSED:
            continue
        cols = pl.read_parquet_schema(f)
        if "stype" not in cols or "cls" not in cols:
            raise SystemExit(f"MEC-TFOPEN-SLIP-L: {f.name} has no cls / stype column (the extraction must join COSTAUD's class)")
        parts.append(pl.read_parquet(f, columns=[*SD.EV_COLS, "cls", "stype"]))
    if not parts:
        return pl.DataFrame()
    E = pl.concat(parts, how="diagonal_relaxed")
    S = SC.tape_slip(E["px_q"].to_numpy(), E["worst_3000"].to_numpy(), E["beyond_300"].to_numpy(), E["level"].to_numpy(), E["side"].to_numpy())
    tt = np.where(E["t_trig_us"].fill_null(-1).to_numpy() >= 0, E["t_trig_us"].fill_null(-1).to_numpy() // 1000, E["ms_j"].to_numpy())
    E = E.with_columns(pl.Series("S", S), pl.Series("t_trig", tt), (pl.col("ms_j") // C.DAY).alias("dayi"))
    return E.filter((pl.col("cls") == "tradfi") & pl.col("found").fill_null(False) & pl.col("S").is_finite()
                    & (pl.col("t_trig") >= lo_ms) & (pl.col("t_trig") < hi_ms))


# ============================================================================================ SURF-POOL-L
def surf_frames(as_of: datetime) -> tuple[dict[str, pl.DataFrame], dict]:
    """SURF's 1d forecasts per asset at as_of (surf.data.origins, surf.density.rnd_batch, surf.run.forecasts)."""
    from ai_trader.research.surf import data as SDt
    from ai_trader.research.surf import density as DN
    from ai_trader.research.surf import run as SR
    from ai_trader.storage.lake import Lake

    lake = Lake()
    frames, params = {}, {}
    for x in SDt.ASSETS:
        df = SDt.origins(lake, x, as_of)
        d = SR.cols(df)
        F, diag = DN.rnd_batch(d["iv_atm_7"], d["iv_rr25_7"], d["iv_bf25_7"])
        f, p = SR.forecasts(df, 1, F, diag)
        frames[x] = f.select("o", "seg", "ok", "y", "ls_HAR-t", "ls_RND*", "ls_MIX")
        params[x] = p
        del df, d, F, diag, f
    return frames, params


def pool_diff(frames: dict[str, pl.DataFrame], lo_ms: int, hi_ms: int) -> pl.DataFrame:
    """Per origin date: mean over the assets with an ok forecast of ls_MIX - ls_HAR-t (surf.run.date_avg's rule), origins in [lo, hi)."""
    parts = []
    for _x, f in sorted(frames.items()):
        q = f.filter(pl.col("ok") & (pl.col("o") >= lo_ms) & (pl.col("o") < hi_ms))
        parts.append(pl.DataFrame({"o": q["o"], "v": q["ls_MIX"].to_numpy() - q["ls_HAR-t"].to_numpy()}))
    if not parts:
        return pl.DataFrame(schema={"o": pl.Int64, "v": pl.Float64})
    return pl.concat(parts).group_by("o").agg(pl.col("v").mean(), pl.len().alias("assets")).sort("o")


def surf_stat(d: np.ndarray) -> dict:
    from ai_trader.research.surf import scoring as SC

    r = SC.dm_one_sided(np.asarray(d, float), 1)
    p_gt, p_lt = r.get("p_gt"), r.get("p_lt")
    r["verdict"] = ("supports" if p_gt is not None and np.isfinite(p_gt) and p_gt < 0.05 else
                    "contradicts" if p_lt is not None and np.isfinite(p_lt) and p_lt < 0.05 else "inconclusive")
    return r


def surf_params_diff(params: dict, frozen: dict) -> float | None:
    """Largest absolute difference over the numeric leaves of the refit and the frozen 1d parameters (None if the shapes differ)."""
    def leaves(o, pre=""):
        if isinstance(o, dict):
            for k, v in o.items():
                yield from leaves(v, f"{pre}/{k}")
        elif isinstance(o, (int, float)) and not isinstance(o, bool):
            yield pre, float(o)

    a, b = dict(leaves(json.loads(json.dumps(C.jsonable(params))))), dict(leaves(frozen))
    if set(a) != set(b):
        return None
    return max((abs(a[k] - b[k]) for k in a if np.isfinite(a[k]) and np.isfinite(b[k])), default=0.0)


# ============================================================================================ pins
def constants() -> dict:
    """The decision constants of lateread2.common (read dates, windows, bars, lists), hashed with the sources."""
    k = ("READ", "PRIOR", "FAMILY", "JAN", "XV_EXTRACT", "XV_DAYS", "BASIS_BASE", "BASIS_TARGET", "AS1_DAYS", "PEGT_BUILD", "PEGT_LAG_MIN", "TF_WIN",
         "SURF_WIN", "SURF_AS_OF", "RV4_H0", "RV4_MAT", "AS1_H0", "AS1_MAT", "PEGT_FILL_BAR", "PEGT_COST_BAR", "TF_OPEN", "TF_RATIO_MIN", "TF_CONTRA",
         "TICK_BOUND", "SEED", "N_BOOT")
    out = {x: getattr(C, x) for x in k}
    out["MSTAPE_2027"] = C.MSTAPE_2027.relative_to(C.ROOT).as_posix()
    return json.loads(json.dumps(out, default=str, sort_keys=True))


def pins() -> dict:
    """sha256 of every source a later read depends on (checked at the read; a change refuses unless --allow-changed)."""
    from ai_trader.research.costaud import build as CB
    from ai_trader.research.costaud import common as CAc
    from ai_trader.research.costaud import measure as M
    from ai_trader.research.costsess import common as CS
    from ai_trader.research.costsess import pegt as CP
    from ai_trader.research.janrep import common as JC
    from ai_trader.research.janrep import frozen as JF
    from ai_trader.research.microrep import common as MC
    from ai_trader.research.microrep import flow as MF
    from ai_trader.research.microrep import premise as MP
    from ai_trader.research.stoptape import common as STc
    from ai_trader.research.surf import data as SDt
    from ai_trader.research.surf import density as DN
    from ai_trader.research.surf import models as SM
    from ai_trader.research.surf import run as SR
    from ai_trader.research.surf import scoring as SS
    from ai_trader.research.tfrep import common as TC
    from ai_trader.research.tfrep import slip as TS
    from ai_trader.research.v1ccost import common as V
    from ai_trader.research.xvbasis import common as X
    from ai_trader.research.xvbasis import ctr as XC

    fns = {"janrep.xv_extract_window": JF.xv_extract_window, "janrep.window_events": JF.window_events, "janrep.coin_series_window": JF.coin_series_window,
           "janrep.session_of": JC.session_of, "microrep.xv_events": MC.xv_events, "microrep.trailing_med_mad": MC.trailing_med_mad,
           "microrep._xv_frame": MP._xv_frame, "microrep.seg_test": MC.seg_test, "microrep.cr1_ratio": MC.cr1_ratio,
           "microrep.cluster_boot_means": MC.cluster_boot_means, "microrep.holm": MC.holm, "microrep.symday": MC.symday,
           "microrep.AS1Stream": MC.AS1Stream, "microrep.as1_inputs": MC.as1_inputs, "microrep.day_grid": MC.day_grid,
           "microrep.flow.run_as1": MF.run_as1, "microrep.flow.read_day": MF.read_day, "microrep.flow.day_symbols": MF.day_symbols,
           "microrep.xs_files": MP.xs_files, "microrep.basis_values": MP.basis_values,
           "xvbasis.legs": X.legs, "xvbasis.consensus_legs": X.consensus_legs, "xvbasis.bybit_share": X.bybit_share,
           "xvbasis.ctr.eligible": XC.eligible, "xvbasis.ctr.ctr_rule": XC.ctr_rule, "v1ccost.trait_test": V.trait_test,
           "costaud.build.compact": CB.compact, "costaud.measure.load_sym": M.load_sym, "costaud.measure.arrays": M.arrays,
           "costaud.measure.sym_meta": M.sym_meta, "costaud.measure.peg_rows": M.peg_rows, "costaud.measure.fill_state": M.fill_state,
           "costaud.common.touch_arrays": CAc.touch_arrays, "costaud.common.taker_slip": CAc.taker_slip, "costaud.common.walk_bp": CAc.walk_bp,
           "costsess.pegt.sim_symbol": CP.sim_symbol, "costsess.pegt.dec_index": CP.dec_index, "costsess.pegt.valid": CP.valid,
           "costsess.pegt.pair_table": CP.pair_table, "costsess.pegt.sessions_raw": CP.sessions_raw, "costsess.mean_vs_bar": CS.mean_vs_bar,
           "costsess.part_of": CS.part_of, "costsess.holm": CS.holm, "tfrep.slip.ratio_cell": TS.ratio_cell, "tfrep.et_minutes": TC.et_minutes,
           "stoptape.tape_slip": STc.tape_slip, "stoptape.woodruff": STc.woodruff,
           "surf.data.origins": SDt.origins, "surf.data.hourly": SDt.hourly, "surf.data.svi_inputs": SDt.svi_inputs, "surf.data.segment": SDt.segment,
           "surf.density.rnd_batch": DN.rnd_batch, "surf.run.forecasts": SR.forecasts, "surf.run.date_avg": SR.date_avg,
           "surf.models.HarT": SM.HarT, "surf.models.Rnd": SM.Rnd, "surf.scoring.dm_one_sided": SS.dm_one_sided, "surf.scoring.nw_lag": SS.nw_lag,
           "surf.scoring.floor_log": SS.floor_log}
    out = {k: C.src_sha(f) for k, f in fns.items()}
    for name in ("leg_table", "rv4_cell", "rv4_stat", "rv4_extract_events", "basisctr_trait", "as1_spot_hours", "as1_spot_stat", "day_symbols_asof",
                 "c3_build_day", "instruments_hist", "pegt_anchors", "pegt_posts", "pegt_symbol", "pegt_one_part", "tfopen_label", "tfopen_stat",
                 "tfopen_events", "surf_frames", "pool_diff", "surf_stat", "surf_params_diff"):
        out[f"lateread2.{name}"] = C.src_sha(globals()[name])
    import hashlib

    out["lateread2.constants"] = hashlib.sha256(json.dumps(constants(), sort_keys=True).encode()).hexdigest()
    return out
