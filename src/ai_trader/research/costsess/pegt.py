"""AUD-PEGT (COSTSESS secondary): do peg costs measured at the 4h close hold at the real posting times?

Pegs are simulated with COSTAUD's own `costaud.measure.peg_rows` (execv1c REPEG at the touch, fill on a print strictly through
the limit, 300-candle window, coverage >= 80 %, an unfilled peg chased by a taker at the window end plus the 3.5 bp fee gap;
USD 100 notional, as COSTAUD's peg4h table) on COSTAUD's 3 s cache for the 23 Universe L coins, at several anchors per 4h
close:

    close   the 4h close (offset 0): equals COSTAUD's frozen peg4h rows (checked row for row in the premise)
    post    the recorded AI session's posting time (submitted.json decided_at) at that session's 4h slot (registered)
    asof    the session's as_of (arm)
    m9, m39 synthetic close + 9 / + 39 min at every 4h close (registered arms)
    m60     close + 60 min, the paper book's fill at the next 1h open (descriptive arm)

A pair is (coin, 4h close) with both anchors valid (decision candle usable, window coverage >= 80 %, both sides costed).
y_fill = fill(close) - fill(anchor) (side mean; > 0 = fewer fills when posting late); y_cost = cost(anchor) - cost(close)
(side mean, bp; > 0 = dearer when posting late). Costs are against each anchor's own decision mid (COSTAUD's definition).

    G=".venv/Scripts/python.exe scripts/ops/governor.py run --mb 800 --slots light --threads 1 --name costsess --"
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.costsess.pegt sim|stats
"""

from __future__ import annotations

import gc
import json
import sys
from datetime import UTC, datetime

import numpy as np
import polars as pl

from ai_trader.research.costaud import common as CA
from ai_trader.research.costsess import common as C

ANCHORS_SYNTH = {"m9": 9, "m39": 39, "m60": C.PAPER_MIN}
REG = "post"


# ============================================================================ posting times from the session journal
def _dt(x):
    if not x:
        return None
    return datetime.fromisoformat(str(x).replace("Z", "+00:00")).astimezone(UTC)


def sessions_raw() -> list[dict]:
    """Every data/sessions/S2026* directory: slot, as_of, decided_at, book_run, pipeline_test, harness (timestamps only)."""
    out = []
    for d in sorted(C.SESS_DIR.glob("S2026*")):
        r = {"id": d.name, "has_session": (d / "session.json").is_file(), "has_submitted": (d / "submitted.json").is_file()}
        if r["has_session"]:
            s = json.loads((d / "session.json").read_text(encoding="utf-8"))
            r.update({"slot": _dt(s.get("slot")), "as_of": _dt(s.get("as_of")), "book_run": s.get("book_run"),
                      "pipeline_test": bool(s.get("pipeline_test")), "dry_run": s.get("dry_run"), "harness": s.get("harness")})
        if r["has_submitted"]:
            u = json.loads((d / "submitted.json").read_text(encoding="utf-8"))
            r["decided_at"] = _dt(u.get("decided_at"))
        out.append(r)
    return out


def posting_times(raw: list[dict] | None = None) -> list[dict]:
    """Recorded AI sessions usable as posting anchors: session.json present, book_run 'ai', not a pipeline test or dry run,
    slot a 4h close inside COSTAUD's window with decided_at present and window end (+15 min + 3 candles) before END; one per
    slot (the earliest as_of)."""
    raw = sessions_raw() if raw is None else raw
    end = CA.END
    keep = {}
    for r in raw:
        if not r.get("has_session") or r.get("book_run") != "ai" or r.get("pipeline_test") or r.get("dry_run"):
            continue
        sl, dec, a = r.get("slot"), r.get("decided_at"), r.get("as_of")
        if sl is None or dec is None or a is None or sl.hour % 4 or sl.minute or sl < CA.DAY0:
            continue
        if C.ms(dec) + 15 * C.MS_MIN + 3 * C.S3 >= C.ms(end):
            continue
        k = C.ms(sl)
        if k not in keep or C.ms(a) < keep[k]["asof_ms"]:
            keep[k] = {"id": r["id"], "close_ms": k, "asof_ms": C.ms(a), "post_ms": C.ms(dec), "harness": r.get("harness")}
    return [keep[k] for k in sorted(keep)]


def anchors(posts: list[dict]) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """name -> (close_ms, anchor_ms) arrays."""
    c0, c1 = C.ms(CA.DAY0), C.ms(CA.END)
    closes = np.arange(c0, c1, 4 * C.MS_H, dtype=np.int64)
    out = {"close": (closes, closes.copy())}
    for k, m in ANCHORS_SYNTH.items():
        t = closes + m * C.MS_MIN
        ok = t + 15 * C.MS_MIN + 3 * C.S3 < c1
        out[k] = (closes[ok], t[ok])
    pc = np.array([p["close_ms"] for p in posts], np.int64)
    out["post"] = (pc, np.array([p["post_ms"] for p in posts], np.int64))
    out["asof"] = (pc, np.array([p["asof_ms"] for p in posts], np.int64))
    return out


def dec_index(ms0: int, t_anchor: np.ndarray) -> np.ndarray:
    """Index of the last 3 s candle that closes at or before each anchor time (candle i spans [ms0 + 3 s i, ms0 + 3 s (i + 1)))."""
    return (np.asarray(t_anchor, np.int64) - C.S3 - ms0) // C.S3


def valid(a: dict, dec: np.ndarray, tick: np.ndarray) -> np.ndarray:
    """peg_rows' own keep rule plus a usable decision candle (counts only; no fill or cost)."""
    n = len(a["mid"])
    W = CA.PEG_WINDOW_C
    ok = (dec >= 0) & (dec + W + 3 < n)
    out = np.zeros(len(dec), bool)
    d = dec[ok]
    I = d[:, None] + 1 + np.arange(W)[None, :]
    cov = a["present"][I].mean(axis=1)
    tk = tick[d]
    out[np.flatnonzero(ok)] = a["usable"][d] & (cov >= 0.8) & np.isfinite(tk) & (tk > 0)
    return out


def load_symbol(sym: str):
    from ai_trader.research.costaud import measure as M

    d = M.load_sym(sym)
    if d.height == 0:
        return None, None
    a = M.arrays(d)
    del d
    gc.collect()
    inst = M.instruments()
    _, tick = M.sym_meta(inst, sym, a["ms"])
    return a, tick


def sim_symbol(sym: str, anc: dict, names: tuple[str, ...], counts_only: bool = False, loaded=None) -> pl.DataFrame:
    """Peg rows for one coin at the named anchors (COSTAUD's peg_rows on its c3 cache); counts_only = validity only.
    `loaded` = (arrays, tick) from load_symbol, to reuse one load."""
    from ai_trader.research.costaud import measure as M

    a, tick = loaded if loaded is not None else load_symbol(sym)
    if a is None:
        return pl.DataFrame()
    ms0 = int(a["ms"][0])
    fee_gap = CA.TAKER_BPS["crypto"] - CA.MAKER_BPS["crypto"]
    out = []
    for nm in names:
        close_ms, t_anc = anc[nm]
        dec = dec_index(ms0, t_anc)
        v = valid(a, dec, tick)
        if counts_only:
            out.append(pl.DataFrame({"symbol": sym, "anchor": nm, "close_ms": close_ms, "valid": v}))
            continue
        dv, cv = dec[v], close_ms[v]
        if len(dv) == 0:
            continue
        P = M.peg_rows(a, dv, tick[dv], np.full(len(dv), C.PEG_Q), False, fee_gap)
        cmap = dict(zip(dv.tolist(), cv.tolist(), strict=True))
        P = P.with_columns(pl.lit(sym).alias("symbol"), pl.lit(nm).alias("anchor"),
                           pl.Series("close_ms", [cmap[int(i)] for i in P["i"].to_list()], dtype=pl.Int64),
                           pl.Series("t", a["ms"][P["i"].to_numpy()] + C.S3))
        out.append(P)
    if loaded is None:
        del a
        gc.collect()
    return pl.concat(out, how="diagonal_relaxed") if out else pl.DataFrame()


def close_rows_check(sym: str, P: pl.DataFrame) -> dict:
    """The offset-0 rows against COSTAUD's frozen peg4h file: same (i, side) keys, every column equal (NaN = NaN)."""
    f = CA.MEAS / "full" / "peg4h" / f"{sym}.parquet"
    if not f.is_file():
        return {"symbol": sym, "ok": False, "why": "no frozen file"}
    F = pl.read_parquet(f).sort("i", "side")
    G = P.filter(pl.col("anchor") == "close").select(F.columns).sort("i", "side")
    if F.height != G.height or not (F["i"] == G["i"]).all() or not (F["side"] == G["side"]).all():
        return {"symbol": sym, "ok": False, "rows_frozen": F.height, "rows_rebuilt": G.height}
    diffs = {}
    for c in ("filled", "w", "cov", "slip_fill", "chase", "cost", "mark5", "t"):
        x, y = F[c].to_numpy().astype(float), G[c].to_numpy().astype(float)
        both_nan = np.isnan(x) & np.isnan(y)
        d = np.where(both_nan, 0.0, np.abs(x - y))
        diffs[c] = float(np.nanmax(d)) if len(d) else 0.0
        if np.isnan(d).any():
            diffs[c] = float("inf")
    return {"symbol": sym, "ok": bool(all(v == 0.0 for v in diffs.values())), "rows": F.height, "max_abs_diff": diffs}


# ============================================================================ pairs and the statistic
def pair_table(P: pl.DataFrame, anchor: str) -> pl.DataFrame:
    """(symbol, close_ms) pairs with both sides costed at the close and at the anchor: fill and cost side means and y."""
    g = (P.filter(pl.col("anchor").is_in(["close", anchor]) & pl.col("cost").is_not_nan())
         .group_by("symbol", "close_ms", "anchor").agg(pl.len().alias("sides"), pl.col("filled").cast(pl.Float64).mean().alias("fill"),
                                                        pl.col("cost").mean().alias("cost"),
                                                        pl.col("w").filter(pl.col("filled")).mean().alias("w_fill"))
         .filter(pl.col("sides") == 2))
    a = g.filter(pl.col("anchor") == "close").drop("anchor", "sides")
    b = g.filter(pl.col("anchor") == anchor).drop("anchor", "sides")
    j = a.join(b, on=["symbol", "close_ms"], suffix="_x")
    return j.with_columns((pl.col("fill") - pl.col("fill_x")).alias("y_fill"), (pl.col("cost_x") - pl.col("cost")).alias("y_cost"),
                          pl.Series("part", C.part_of(j["close_ms"].to_numpy())), (pl.col("close_ms") // C.MS_D).alias("day"))


def comparison(J: pl.DataFrame, seed: int) -> dict:
    """Per part and component: mean_vs_bar (pigeonhole symbol x day bootstrap; CGM analytic companion); decisive p per
    component = max over parts of p_gt (both parts must pass); contradiction p = max over parts of p_lt."""
    out = {"parts": {}}
    for k, p in enumerate(("A", "B")):
        g = J.filter(pl.col("part") == p)
        e = {"pairs": g.height, "coins": g["symbol"].n_unique(), "closes": g["close_ms"].n_unique(),
             "levels": {"fill_close": float(g["fill"].mean()) if g.height else None, "fill_x": float(g["fill_x"].mean()) if g.height else None,
                        "cost_close": float(g["cost"].mean()) if g.height else None, "cost_x": float(g["cost_x"].mean()) if g.height else None}}
        for comp, bar in (("fill", C.FILL_BAR), ("cost", C.COST_BAR)):
            e[comp] = C.mean_vs_bar(g[f"y_{comp}"].to_numpy(), g["symbol"].to_numpy(), g["day"].to_numpy(), bar, seed=seed + 10 * k + (comp == "cost"))
        out["parts"][p] = e
    for comp in ("fill", "cost"):
        pa, pb = out["parts"]["A"][comp], out["parts"]["B"][comp]
        ok = pa.get("p_gt") is not None and pb.get("p_gt") is not None
        out[f"{comp}_p_dec"] = max(pa["p_gt"], pb["p_gt"]) if ok else None
        out[f"{comp}_p_contra"] = max(pa["p_lt"], pb["p_lt"]) if ok else None
        oka = ok and pa.get("p_gt_analytic") is not None and pb.get("p_gt_analytic") is not None
        out[f"{comp}_p_dec_analytic"] = max(pa["p_gt_analytic"], pb["p_gt_analytic"]) if oka else None
        out[f"{comp}_p_contra_analytic"] = max(pa["p_lt_analytic"], pb["p_lt_analytic"]) if oka else None
    return out


def rule(cmp: dict) -> dict:
    """Holm over the two components' decisive p: supports iff a component's Holm-adjusted p < 0.05 (both parts exceed its bar);
    contradicts iff both components are below their bars in both parts (p_contra < 0.05 each); else inconclusive."""
    dec = {"fill": cmp["fill_p_dec"], "cost": cmp["cost_p_dec"]}
    adj = C.holm(dec)
    deca = {"fill": cmp["fill_p_dec_analytic"], "cost": cmp["cost_p_dec_analytic"]}
    adja = C.holm(deca)
    sup = any(v is not None and v < 0.05 for v in adj.values())
    con = all(cmp[f"{c}_p_contra"] is not None and cmp[f"{c}_p_contra"] < 0.05 for c in ("fill", "cost"))
    v = "supports" if sup else "contradicts" if con else "inconclusive"
    seg = {}
    for p in ("A", "B"):
        e = cmp["parts"][p]
        seg[p] = ("supports" if any(e[c].get("pass") for c in ("fill", "cost")) else
                  "contradicts" if all(e[c].get("contra") for c in ("fill", "cost")) else "inconclusive")
    ps = [x for x in adj.values() if x is not None]
    psa = [x for x in adja.values() if x is not None]
    return {"decisive": dec, "holm": adj, "decisive_analytic": deca, "holm_analytic": adja, "verdict": v, "part_verdicts": seg,
            "p_decisive": min(ps) if ps else None, "p_decisive_analytic": min(psa) if psa else None,
            "p_contra": max(cmp["fill_p_contra"] or 1.0, cmp["cost_p_contra"] or 1.0),
            "p_contra_analytic": max(cmp["fill_p_contra_analytic"] or 1.0, cmp["cost_p_contra_analytic"] or 1.0)}


# ============================================================================ runs
def sim(only: list[str] | None = None) -> dict:
    pr = C.gate()
    posts = pr["pegt_posts"]
    anc = anchors(posts)
    names = ("close", "post", "asof", "m9", "m39", "m60")
    syms = only or C.universe_l()          # --only: orchestration (one governor run per coin group), added after the premise
    out = C.OUT / "pegt_rows"
    log = []
    for s in syms:
        f = out / f"{s}.parquet"
        if f.is_file():
            continue
        P = sim_symbol(s, anc, names)
        chk = close_rows_check(s, P)
        if not chk["ok"]:
            raise SystemExit(f"AUD-PEGT: offset-0 rows of {s} differ from COSTAUD's peg4h ({chk}); stop (RB-1)")
        P.write_parquet(C.guard(f))
        log.append({"symbol": s, "rows": P.height, "close_check": chk["ok"]})
        C.log(s, P.height)
        del P
        gc.collect()
    return {"done": log}


def stats() -> dict:
    C.gate()
    fs = sorted((C.OUT / "pegt_rows").glob("*.parquet"))
    if len(fs) != len(C.universe_l()):
        raise SystemExit(f"AUD-PEGT: {len(fs)} of {len(C.universe_l())} coins simulated")
    P = pl.concat([pl.read_parquet(f) for f in fs], how="diagonal_relaxed")
    res = {}
    for k, nm in enumerate(("post", "asof", "m9", "m39", "m60")):
        J = pair_table(P, nm)
        cmp = comparison(J, C.SEED + 1000 + 100 * k)
        cmp["rule"] = rule(cmp)
        cmp["per_coin"] = (J.group_by("symbol").agg(pl.len().alias("pairs"), pl.col("y_fill").mean().alias("y_fill"),
                                                   pl.col("y_cost").mean().alias("y_cost"), pl.col("fill").mean().alias("fill_close"),
                                                   pl.col("fill_x").mean().alias("fill_x")).sort("y_cost", descending=True).to_dicts())
        cmp["w_fill_minutes"] = {"close": float(J["w_fill"].mean()) * 0.05 if J.height else None,
                                 "anchor": float(J["w_fill_x"].mean()) * 0.05 if J.height else None}
        cmp["lag_minutes"] = None
        res[nm] = cmp
    pr = C.load("premise.json")
    res["post_lag_minutes"] = pr.get("pegt_post_lag_summary")
    res["verdict"] = res[REG]["rule"]
    C.save("aud_pegt.json", res)
    return res


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "sim":
        only = sys.argv[sys.argv.index("--only") + 1].split(",") if "--only" in sys.argv else None
        print(json.dumps(sim(only)))
    elif cmd == "stats":
        r = stats()
        print(json.dumps(C.jsonable(r["verdict"]), indent=1))
        for nm in ("post", "asof", "m9", "m39", "m60"):
            print(nm, {p: (r[nm]["parts"][p]["pairs"], r[nm]["parts"][p]["fill"].get("mean"), r[nm]["parts"][p]["cost"].get("mean")) for p in ("A", "B")},
                  r[nm]["rule"]["verdict"])
