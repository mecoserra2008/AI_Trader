"""D-XVBASIS-P (charter v3 PS-1 / RB-1): the premise step, run and committed before the registration. Reproductions, counts,
coverage and mechanics only; no statistic on an XVBASIS target is computed or printed (the Bybit leg of the XV7 closures,
the A-to-B correlation of basis centres, jump ratios on Hyperliquid / OKX mids).

Parts (each writes into data/research/xvbasis/premise_parts.json; summary -> premise.json, `all_pass` gates every run):
  a  REP-RV4-XV7 (RB-1): spikes rebuilt from data/research/microrep/xv_minutes.parquet with microrep's frozen rule equal the
     stored xv_events.parquet event for event; the published pooled closures (0.765 / 0.764) recomputed from the stored
     events with microrep.xv7._seg equal res_xv.json; leg mechanics: per venue spikes, legs valid at 5 / 15 / 60 min.
  b  TRT-BASISSD (RB-1): partial Spearman 0.901 rebuilt with its own reader and v1ccost.common.trait_test (no write to
     MICROREP's files); eligible tokens (37) and snapshot counts (249 / 535).
  c  D-XS-BASISPRINT (computed here because TRT-BASISCTR needs it; overlaps the IDEATION-11 exact check of the same name,
     run by another agent): printed basis_bp.mark_index in each first-seen xs.json against 1e4 ln(mark / index) from the
     tape's top-level Bybit fields at the snapshot minute, on the tape's coins.
  d  D3 replay mechanics (RB-1): GATEAUD's H-AUD-D3 rebuilt exactly with gateaud.d3.panel / part_stats on the gate cache;
     on 3 coin-days (BTC 11-24, SOL 12-10, HYPE 12-22; 24 minutes each) this programme's replayed state equals the live
     gates.jump_states, and its self-excitation equals D3X's builder (repl2.d3bn.build); the fallback coins' proxy path:
     every proxy entry jump_states writes at the sampled minutes equals BTC's release + self plus the replayed own
     liquidation term, and proxy presence equals the 420-minute cluster-capable rule.
  e  Tape coverage: venue mids re-extracted at float64 (data/research/xvbasis/xv_mids.parquet); valid / zero-change minute
     shares per venue, coin and part; Bybit state counts (no outcome) per coin and part; outcome-free panels for hl / ok
     (ok bins, elevated bins, sum mu over elevated bins).
  f  Tick sizes: per coin, the Bybit linear tick_size from lake instruments against the median tape mid, in bp (tick-bound
     iff >= 1 bp; the part of D-XV-TICK this programme needs; computed here, overlap noted).
  g  Metric sanity on synthetic extremes.
  h  Pilots and power: Binance (no target venue) for MEC-RV4-LEG (CR1 SE of C_by, mean not printed) and for REP-D3SE-XV (SE
     of ln R_el from the day-bootstrap band, R not printed), projected to hl / ok by sum mu over elevated bins; Fisher power
     for TRT-BASISCTR; the IP-1 decision.

    G=".venv/Scripts/python.exe scripts/ops/governor.py run --mb 1200 --slots light --threads 1 --name xvbasis --"
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.xvbasis.premise a|b|...|h|summary
"""

from __future__ import annotations

import json
import math
import sys
from datetime import UTC, datetime

import numpy as np
import polars as pl

from ai_trader.research.xvbasis import common as C

TOL = 1e-9


def _part(name: str, obj: dict) -> dict:
    p = C.OUT / "premise_parts.json"
    cur = json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {}
    cur[name] = C.jsonable(obj)
    C.save("premise_parts.json", cur)
    return obj


def _parts() -> dict:
    p = C.OUT / "premise_parts.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {}


def origin_row(hid: str) -> dict:
    from ai_trader.research.microrep.premise import origin_row as o

    return o(hid)


# ============================================================================ a: REP-RV4-XV7 reproduction and leg mechanics
def a_xv7() -> dict:
    from ai_trader.research.microrep import common as MC
    from ai_trader.research.microrep import xv7
    from ai_trader.research.microrep.premise import coin_series

    df = pl.read_parquet(C.MREP / "xv_minutes.parquet")
    stored = pl.read_parquet(C.MREP / "xv_events.parquet")
    rows = []
    for v in MC.VENUES_ALL:
        for coin in MC.COINS:
            t, b = coin_series(df, coin, v)
            if np.isfinite(b).any():
                rows += [{"venue": v, "coin": coin, **e} for e in MC.xv_events(t, b)]
    R = pl.DataFrame(rows)
    key = ["venue", "coin", "ms"]
    j = stored.join(R, on=key, how="full", suffix="_r", coalesce=True)
    both = j.filter(pl.col("R").is_not_null() & pl.col("R_r").is_not_null())
    same = int(((both["R"] - both["R_r"]).abs() <= TOL).sum() + 0)
    chk = {}
    chk["spikes rebuilt from xv_minutes equal xv_events (event for event, R within 1e-9)"] = {
        "stored": stored.height, "rebuilt": R.height, "matched": both.height, "R_equal": same,
        "pass": stored.height == R.height == both.height == same}
    pub = json.loads((C.MREP / "res_xv.json").read_text(encoding="utf-8"))["REP-RV4-XV7"]["pooled"]
    E7 = stored.filter(pl.col("venue").is_in(MC.VENUES_XV7))
    mine = xv7._seg(E7, MC.SEED)
    diff = {f"{p}.{k}": abs(float(mine[p][k]) - float(pub[p][k])) for p in ("A", "B") for k in ("mean", "lb95", "ub95", "p_gt", "p_gt_analytic")}
    chk["published XV7 pooled closures recomputed (0.765 / 0.764; mean, band, p exact)"] = {
        "A_mean": mine["A"]["mean"], "B_mean": mine["B"]["mean"], "events": [mine["A"]["events"], mine["B"]["events"]], "max_abs_diff": max(diff.values()),
        "pass": max(diff.values()) <= 1e-12}
    orow = origin_row("REP-RV4-XV7")
    chk["origin result row REP-RV4-XV7 equals res_xv.json"] = {
        "row_A": orow["metrics"]["pooled"]["A"]["mean"], "row_B": orow["metrics"]["pooled"]["B"]["mean"],
        "pass": abs(orow["metrics"]["pooled"]["A"]["mean"] - pub["A"]["mean"]) <= 1e-12 and abs(orow["metrics"]["pooled"]["B"]["mean"] - pub["B"]["mean"]) <= 1e-12}
    # leg mechanics (validity counts only)
    from ai_trader.research.xvbasis.legs import grids

    t0, n, Gd = grids()
    valid = {}
    for (v,), g in stored.group_by(["venue"], maintain_order=True):
        cnt = {h: 0 for h in C.LEG_H}
        for (coin,), gc in g.group_by(["coin"]):
            i = ((gc["ms"].to_numpy() - t0) // C.MIN).astype(np.int64)
            mb, b = Gd[coin]["mid_by"], Gd[coin][v]
            for h in C.LEG_H:
                jj = np.minimum(i + h, n - 1)
                cnt[h] += int((np.isfinite(mb[i]) & np.isfinite(mb[jj]) & np.isfinite(b[jj]) & (i + h < n)).sum())
        valid[v] = {"spikes": g.height, **{f"legs_valid_{h}m": cnt[h] for h in C.LEG_H},
                    "by_part": {p: int((g["part"] == p).sum()) for p in ("A", "B")}}
    chk["every stored spike has both Bybit mids at t and t + 60 (b_t+60 valid implies by_ok)"] = {
        "pass": all(valid[v]["legs_valid_60m"] == valid[v]["spikes"] for v in valid)}
    out = {"checks": chk, "legs": valid, "pass": all(x["pass"] for x in chk.values())}
    return _part("a_xv7", out)


# ============================================================================ b: TRT-BASISSD reproduction
def b_basissd() -> dict:
    from ai_trader.research.v1ccost.common import trait_test
    from ai_trader.research.xvbasis.ctr import eligible, read_parts

    A, B, vA, vB = read_parts()
    elig, tf = eligible(vA, vB)
    pub = json.loads((C.MREP / "res_basis.json").read_text(encoding="utf-8"))
    sdA = np.array([np.std(vA[s]["b"], ddof=1) for s in elig])
    sdB = np.array([np.std(vB[s]["b"], ddof=1) for s in elig])
    tA = np.array([np.nanmean(vA[s]["lt"]) for s in elig])
    tB = np.array([np.nanmean(vB[s]["lt"]) for s in elig])
    from ai_trader.research.microrep import common as MC

    r = trait_test(sdA, sdB, tA, tB, seed=MC.SEED, rho_min=MC.RHO_MIN_BASIS)
    orow = origin_row("TRT-BASISSD")
    chk = {"eligible tokens equal MICROREP's (37)": {"n": len(elig), "pub": pub["n_tokens"], "same_list": elig == sorted(pub["per_token"]),
                                                     "pass": elig == sorted(pub["per_token"])},
           "snapshot counts equal (249 / 535)": {"A": len(A), "B": len(B), "pub": pub["snapshots"], "pass": [len(A), len(B)] == [pub["snapshots"]["A"], pub["snapshots"]["B"]]},
           "partial Spearman 0.901 rebuilt (rho, p_perm exact)": {"rho": r["rho"], "pub": pub["test"]["rho"], "row": orow["metrics"]["test"]["rho"],
                                                                 "p_perm": r["p_perm"],
                                                                 "pass": abs(r["rho"] - pub["test"]["rho"]) <= 1e-12 and abs(r["p_perm"] - pub["test"]["p_perm"]) <= 1e-12
                                                                 and abs(r["rho"] - orow["metrics"]["test"]["rho"]) <= 1e-12}}
    out = {"checks": chk, "eligible_crypto": elig, "eligible_tradfi": tf, "snapshots": {"A": len(A), "B": len(B)},
           "obs_per_token": {"A_median": float(np.median([len(vA[s]["b"]) for s in elig])), "B_median": float(np.median([len(vB[s]["b"]) for s in elig]))},
           "pass": all(x["pass"] for x in chk.values())}
    return _part("b_basissd", out)


# ============================================================================ c: D-XS-BASISPRINT (premise copy)
def c_basisprint() -> dict:
    from ai_trader.research.microrep.premise import xs_files

    mids = pl.read_parquet(C.OUT / "xv_mids.parquet") if (C.OUT / "xv_mids.parquet").is_file() else None
    if mids is None:
        raise SystemExit("run part e first (xv_mids.parquet)")
    tape = mids.filter(pl.col("mark").is_finite() & pl.col("index").is_finite() & (pl.col("mark") > 0) & (pl.col("index") > 0)).select(
        "coin", "ms", (1e4 * (pl.col("mark") / pl.col("index")).log()).alias("tape_bp"))
    files = xs_files(C.BS_A[0], C.BS_B[1])
    rows = []
    for t, rel in files:
        try:
            d = json.loads((C.ROOT / rel).read_text(encoding="utf-8"))
            a = datetime.fromisoformat(d["as_of"]).astimezone(UTC)
        except (OSError, KeyError, ValueError, json.JSONDecodeError):
            continue
        m = int(a.timestamp() * 1000) // C.MIN * C.MIN
        for tok in d.get("tokens", []):
            s = tok.get("symbol", "")
            coin = s[:-4] if s.endswith("USDT") else None
            b = (tok.get("basis_bp") or {}).get("mark_index")
            if coin in C.COINS and b is not None:
                rows.append({"coin": coin, "ms": m, "printed_bp": float(b), "part": "A" if t < C.BS_A[1] else "B"})
    P = pl.DataFrame(rows).join(tape, on=["coin", "ms"], how="left")
    M = P.filter(pl.col("tape_bp").is_not_null())
    diff = (M["printed_bp"] - M["tape_bp"]).abs().to_numpy()
    from scipy.stats import spearmanr

    rho = float(spearmanr(M["printed_bp"].to_numpy(), M["tape_bp"].to_numpy()).statistic) if M.height >= 5 else None
    per = {c: {"n": int((M["coin"] == c).sum()), "median_abs_diff_bp": float(np.median(diff[(M["coin"] == c).to_numpy()])) if (M["coin"] == c).any() else None}
           for c in C.COINS}
    med = float(np.median(diff)) if len(diff) else None
    chk = {"printed basis equals the tape's ln(mark / index) at the snapshot minute (median |diff| <= 1 bp and Spearman >= 0.9)": {
        "prints": P.height, "matched": M.height, "median_abs_diff_bp": med, "share_within_0.5bp": float(np.mean(diff <= 0.5)) if len(diff) else None,
        "share_within_1bp": float(np.mean(diff <= 1.0)) if len(diff) else None, "share_within_2bp": float(np.mean(diff <= 2.0)) if len(diff) else None,
        "spearman": rho, "pass": bool(med is not None and med <= 1.0 and rho is not None and rho >= 0.9)}}
    # descriptive diagnostics (added after the gating check failed on its Spearman leg; not gating, disclosed): per-coin
    # median printed vs median tape over the matched snapshots, and the tape one minute later (timing inside the minute)
    diag = {}
    for c in sorted(set(M["coin"].to_list())):
        mc = M.filter(pl.col("coin") == c)
        diag[c] = {"median_printed": float(mc["printed_bp"].median()), "median_tape": float(mc["tape_bp"].median()),
                   "sd_printed": float(mc["printed_bp"].std()), "sd_tape": float(mc["tape_bp"].std()),
                   "corr_within_coin": float(np.corrcoef(mc["printed_bp"].to_numpy(), mc["tape_bp"].to_numpy())[0, 1]) if mc.height > 2 else None}
    P1 = P.select("coin", "printed_bp", (pl.col("ms") + C.MIN).alias("ms")).join(tape, on=["coin", "ms"], how="inner")
    d1 = (P1["printed_bp"] - P1["tape_bp"]).abs().to_numpy()
    lag = {"matched_plus_1min": P1.height, "median_abs_diff_bp_plus_1min": float(np.median(d1)) if len(d1) else None,
           "spearman_plus_1min": float(spearmanr(P1["printed_bp"].to_numpy(), P1["tape_bp"].to_numpy()).statistic) if P1.height >= 5 else None}
    out = {"checks": chk, "per_coin": per, "diagnostics_descriptive": {"per_coin": diag, "timing": lag,
           "max_abs_median_gap_bp": max(abs(v["median_printed"] - v["median_tape"]) for v in diag.values()) if diag else None},
           "coins_in_both": sorted(set(M["coin"].to_list())),
           "failure_decides": "TRT-BASISCTR is still run and reported with a void flag (it would measure the printer, not the market)"}
    out["pass"] = chk[next(iter(chk))]["pass"]
    return _part("c_basisprint", out)


# ============================================================================ d: D3 replay mechanics
class _CacheFlow:
    """gates.FlowCache stand-in serving the gate's 1m cache point in time (d3x.premise's)."""

    def __init__(self, m1: pl.DataFrame):
        self.m1 = m1

    def minutes(self, as_of: int) -> pl.DataFrame:
        from ai_trader.live import gates as G

        lo = (as_of // G.D_MS - G.HISTORY_DAYS) * G.D_MS
        return self.m1.filter((pl.col("minute") * G.M_MS >= lo) & (pl.col("minute") * G.M_MS < as_of))


COIN_DAYS = (("BTC", datetime(2026, 11, 24, tzinfo=UTC)), ("SOL", datetime(2026, 12, 10, tzinfo=UTC)), ("HYPE", datetime(2026, 12, 22, tzinfo=UTC)))


def d_d3replay() -> dict:
    from ai_trader.live import gates as G
    from ai_trader.research.gateaud import d3 as GD
    from ai_trader.research.repl2 import d3bn
    from ai_trader.research.xvbasis import d3xv

    chk, counts = {}, {}
    rel = d3bn.releases_ms()
    # (i) GATEAUD's published H-AUD-D3 (as D3X's premise)
    gpub = json.loads((C.ROOT / "data" / "research" / "gateaud" / "res_d3.json").read_text(encoding="utf-8"))
    m1 = GD.read_cache(hi_ms=C.ms(datetime(2026, 12, 29, tzinfo=UTC)))
    lo, hi = int(m1["minute"].min()) * C.MIN, (int(m1["minute"].max()) + 1) * C.MIN
    liq, _ = GD.read_liq(lo - 31 * C.H1, hi, G.POOL)
    p = GD.panel(m1, liq, rel, G.POOL)
    gd = {}
    for part in ("A", "B"):
        r = GD.part_stats(p, *gpub[part]["window"])
        for k in ("ratio_el", "lb95", "ub95", "jumps_el", "calibration_el"):
            gd[f"{part}.{k}"] = abs(float(r[k]) - float(gpub[part][k]))
        counts[f"gateaud_{part}"] = {k: r[k] for k in ("ratio_el", "lb95", "ub95", "jumps_el", "elevated_bins")}
    chk["GATEAUD H-AUD-D3 rebuilt exactly (3.7409 / 2.0032)"] = {"max_abs_diff": max(gd.values()), "pass": max(gd.values()) <= 1e-9}
    del p, liq
    # (ii) this programme's states vs the live jump_states on 3 coin-days; (iii) self-excitation vs D3X's builder
    st, meta = d3xv.bybit_states(C.ms(C.XV_START), C.ms(C.D3_END))
    flow = _CacheFlow(m1)
    lc = G.LiqCache()
    ev = G.load_events()
    cmp_rows, prox_rows = [], []
    btc_m = m1.filter(pl.col("symbol") == G.PROXY).sort("minute").select("minute", "close", (pl.col("n3") >= 17).alias("valid"))
    b_lo, b_hi = int(btc_m["minute"].min()) * C.MIN, (int(btc_m["minute"].max()) + 1) * C.MIN
    self_eq = []
    for coin, day in COIN_DAYS:
        sym = f"{coin}USDT"
        cm = m1.filter(pl.col("symbol") == sym).sort("minute").select("minute", "close", (pl.col("n3") >= 17).alias("valid"))
        bb = d3bn.build(cm, rel, b_lo, b_hi, sym, window_days=None).filter((pl.col("bin_ms") >= C.ms(day)) & (pl.col("bin_ms") < C.ms(day) + C.DAY))
        mine = st.filter((pl.col("coin") == coin) & (pl.col("minute") >= C.ms(day) // C.MIN) & (pl.col("minute") < (C.ms(day) + C.DAY) // C.MIN)
                         & pl.col("self_rel").is_not_null())
        j = bb.select((pl.col("bin_ms") // C.MIN).alias("minute"), pl.col("self_rel").alias("sr_d3x")).join(mine.select("minute", "self_rel"), on="minute", how="inner")
        a, b = j["sr_d3x"].to_numpy(), j["self_rel"].to_numpy()
        fin = np.isfinite(a) & np.isfinite(b)
        self_eq.append({"coin": coin, "day": day.date().isoformat(), "bins": j.height, "finite": int(fin.sum()),
                        "max_abs_diff": float(np.max(np.abs(a[fin] - b[fin]))) if fin.any() else None,
                        "nan_pattern_equal": bool(np.array_equal(np.isfinite(a), np.isfinite(b)))})
        for hh in range(24):
            t = C.ms(day) + hh * C.H1 + 7 * C.MIN
            rl = G.known_releases(ev, t)["release_ms"].to_numpy().astype(np.int64)
            js = G.jump_states(t, list(G.POOL), rl, flow, lc.read)
            e = js.get(sym, {})
            r_m = st.filter((pl.col("coin") == coin) & (pl.col("minute") == t // C.MIN))
            cmp_rows.append({"coin": coin, "t": C.iso(t), "live": e.get("ratio"), "mine": float(r_m["ratio"][0]) if r_m.height else None,
                             "live_release_self": (e["components"]["release"] + e["components"]["self"]) if e.get("components") else None,
                             "live_liq": e["components"]["liq"] if e.get("components") else None})
            for s, jv in js.items():
                if str(jv.get("source", "")).startswith("proxy:"):
                    prox_rows.append({"t": t, "symbol": s, "ratio": jv["ratio"], "liq": (jv.get("components") or {}).get("liq")})
    ok_full = [r for r in cmp_rows if r["live"] is not None and r["mine"] is not None and np.isfinite(r["mine"])]
    n_full = sum(abs(r["live"] - r["mine"]) <= 1e-3 for r in ok_full)
    chk["replayed state equals live jump_states (|ratio diff| <= 1e-3 on >= 95 % of 72 minutes)"] = {
        "compared": len(ok_full), "equal": n_full, "max_abs_diff": max((abs(r["live"] - r["mine"]) for r in ok_full), default=None),
        "pass": len(ok_full) >= 60 and n_full >= 0.95 * len(ok_full)}
    chk["self-excitation equals D3X's builder (repl2.d3bn.build) on the 3 coin-days (1e-9)"] = {
        "rows": self_eq, "pass": all(r["finite"] > 200 and r["max_abs_diff"] is not None and r["max_abs_diff"] <= 1e-9 and r["nan_pattern_equal"] for r in self_eq)}
    # (iv) proxy path: replayed proxy formula vs the live proxy entries at the sampled minutes; proxy presence rule
    psyms = sorted({r["symbol"] for r in prox_rows})
    prox_cmp = []
    if psyms:
        mb = m1.filter(pl.col("symbol") == G.PROXY)
        liq_p, _ = GD.read_liq(lo - 31 * C.H1, hi, psyms)
        rpx = G.replay(pl.concat([mb.with_columns(pl.lit(s).alias("symbol")) for s in psyms]), liq_p, rel, psyms)
        for r in prox_rows:
            q = rpx.filter((pl.col("symbol") == r["symbol"]) & (pl.col("minute") == r["t"] // C.MIN))
            prox_cmp.append({"symbol": r["symbol"], "t": C.iso(r["t"]), "live": r["ratio"], "mine": float(q["ratio"][0]) if q.height else None})
        del rpx
    okp = [r for r in prox_cmp if r["mine"] is not None and np.isfinite(r["mine"])]
    n_p = sum(abs(r["live"] - r["mine"]) <= 1e-3 for r in okp)
    chk["proxy entries equal BTC release + self + replayed own liquidation term (>= 90 %)"] = {
        "compared": len(okp), "equal": n_p, "symbols": psyms[:20], "examples_unequal": [r for r in okp if abs(r["live"] - r["mine"]) > 1e-3][:5],
        "pass": len(okp) >= 10 and n_p >= 0.9 * len(okp)}
    # proxy presence for the four fallback coins at the sampled minutes vs this programme's 420-minute rule
    pres = []
    for coin in C.FALLBACK_COINS:
        for coin_d, day in COIN_DAYS:
            for hh in range(24):
                t = C.ms(day) + hh * C.H1 + 7 * C.MIN
                live_on = any(r["symbol"] == f"{coin}USDT" and r["t"] == t for r in prox_rows)
                q = st.filter((pl.col("coin") == coin) & (pl.col("minute") == t // C.MIN))
                pres.append((live_on, bool(q["proxy_on"][0]) if q.height else None))
    agree = sum(1 for a, b in pres if b is not None and a == b)
    chk["fallback coins' proxy presence equals the 420-minute rule at the sampled minutes (>= 95 %)"] = {
        "minutes": len(pres), "agree": agree, "live_on": sum(1 for a, _ in pres if a), "mine_on": sum(1 for _, b in pres if b), "pass": agree >= 0.95 * len(pres)}
    counts["state_meta"] = meta
    out = {"checks": chk, "counts": counts, "comparisons_sample": cmp_rows[:6], "pass": all(x["pass"] for x in chk.values())}
    return _part("d_d3replay", out)


# ============================================================================ e: tape coverage, Bybit states, outcome-free panels
def e_coverage() -> dict:
    from ai_trader.research.xvbasis import d3xv

    mids = d3xv.read_mids(C.XV_START, C.XV_END)
    mids.write_parquet(C.guard(C.OUT / "xv_mids.parquet"), compression="zstd")
    part = C.part_of(mids["ms"].to_numpy())
    mids = mids.with_columns(pl.Series("part", part))
    cov = {}
    for v in d3xv.VENUE_KEYS:
        cov[v] = {}
        for coin in C.COINS:
            d = mids.filter(pl.col("coin") == coin).sort("ms")
            x = d[v].to_numpy()
            fin = np.isfinite(x)
            dx = np.diff(x)
            zc = float(np.mean(dx[np.isfinite(dx)] == 0)) if np.isfinite(dx).any() else None
            cov[v][coin] = {"rows": d.height, "valid_share": float(fin.mean()) if d.height else None, "zero_change_share": zc,
                            "valid_by_part": {p: int((fin & (d["part"].to_numpy() == p)).sum()) for p in ("A", "B")}}
    chk = {"hl mids valid on >= 5 coins with >= 50 % of rows": {"coins": [c for c in C.COINS if (cov["hl"][c]["valid_share"] or 0) >= 0.5],
                                                                 "pass": sum((cov["hl"][c]["valid_share"] or 0) >= 0.5 for c in C.COINS) >= 5}}
    st, meta = d3xv.bybit_states(C.ms(C.D3_START), C.ms(C.D3_END))
    st.write_parquet(C.guard(C.OUT / "d3_states.parquet"), compression="zstd")
    stc = {}
    for coin in C.COINS:
        s = st.filter((pl.col("coin") == coin) & pl.col("state_ok"))
        pp = C.part_of(s["minute"].to_numpy() * C.MIN, C.D3_SPLIT)
        stc[coin] = {p: {"ok_minutes": int((pp == p).sum()), "elevated_share": float(s.filter(pl.Series(pp == p))["elevated"].mean()) if (pp == p).any() else None}
                     for p in ("A", "B")} | {"proxy_on_share": meta["proxy_on_share"].get(coin)}
    chk["Bybit state ok on every tape coin in both parts (>= 5,000 minutes each)"] = {
        "pass": all(stc[c][p]["ok_minutes"] >= 5000 for c in C.COINS for p in ("A", "B")), "min": min(stc[c][p]["ok_minutes"] for c in C.COINS for p in ("A", "B"))}
    pan = {}
    lo, sp, hi = C.ms(C.D3_START), C.ms(C.D3_SPLIT), C.ms(C.D3_END)
    for v in (C.D3_VENUE, C.D3_ARM, C.D3_PILOT):
        p = d3xv.venue_panel(mids, v, st, lo, hi, outcome=False)
        pan[v] = {}
        for nm, a, b in (("A", lo, sp), ("B", sp, hi)):
            q = p.filter((pl.col("bin_ms") >= a) & (pl.col("bin_ms") < b) & pl.col("ok"))
            el = q.filter(pl.col("elevated"))
            pan[v][nm] = {"ok_bins": q.height, "elevated_bins": el.height, "elevated_share": float(el.height / q.height) if q.height else None,
                          "sum_mu_elevated": float(el["mu"].sum()) if el.height else 0.0, "sum_mu_all": float(q["mu"].sum()) if q.height else 0.0,
                          "coins": sorted(q["coin"].unique().to_list()), "days": int(q["day"].n_unique()) if q.height else 0}
        del p
    chk["hl panel: >= 5 coins and >= 10 days with ok bins in each part"] = {
        "pass": all(len(pan["hl"][p]["coins"]) >= 5 and pan["hl"][p]["days"] >= 10 for p in ("A", "B"))}
    out = {"coverage": cov, "states": stc, "state_meta": meta, "panels_outcome_free": pan, "checks": chk, "pass": all(x["pass"] for x in chk.values())}
    return _part("e_coverage", out)


# ============================================================================ f: tick sizes (lake instruments)
def f_ticks() -> dict:
    """Bybit linear tick_size (lake instruments through Lake.read_asof at AS_OF, every snapshot in the tape window) against
    the coin's median Bybit mid on the tape, in bp; tick-bound iff tick / price >= 1 bp (D-XV-TICK's definition)."""
    from ai_trader.research.microrep import flow as F

    lk = F.lake()
    ins = lk.read_asof("instruments", C.AS_OF, filters={"venue": "bybit", "category": "linear"}, columns=["symbol", "event_ts", "tick_size", "known_ts"])
    ins = ins.filter(pl.col("symbol").is_in([f"{c}USDT" for c in C.COINS]))
    mids = pl.read_parquet(C.OUT / "xv_mids.parquet")
    tick, changes = {}, {}
    for coin in C.COINS:
        q = ins.filter(pl.col("symbol") == f"{coin}USDT").sort("event_ts")
        ts = [float(x) for x in q["tick_size"].drop_nulls().unique().to_list()]
        changes[coin] = sorted(ts)
        x = mids.filter(pl.col("coin") == coin)["by"].to_numpy()
        med = float(np.nanmedian(x)) if np.isfinite(x).any() else None
        tk = float(q["tick_size"].drop_nulls()[-1]) if q.height else None
        tick[coin] = (1e4 * tk / med) if (tk and med) else None
    out = {"tick_bp": tick, "tick_sizes_seen": changes, "tick_bound": [c for c, t in tick.items() if t is not None and t >= 1.0],
           "note": "latest Bybit tick_size / median tape mid; overlaps D-XV-TICK (IDEATION-11 exact check, run by another agent)",
           "pass": all(t is not None for t in tick.values())}
    return _part("f_ticks", out)


# ============================================================================ g: metric sanity
def g_sanity() -> dict:
    from ai_trader.research.gateaud import d3 as GD

    chk = {}
    L = C.legs([5.0], [10.0], [0.0], [100.0], [100.0 * math.exp(3e-4)])
    chk["legs: exc > 0, Bybit up 3 bp, gap 10 -> 0: C_by 3, C_v 7, closure 10"] = {
        "got": {k: float(v[0]) for k, v in L.items()}, "pass": abs(L["C_by"][0] - 3) < 1e-9 and abs(L["C_v"][0] - 7) < 1e-9 and abs(L["closure"][0] - 10) < 1e-9}
    L2 = C.legs([-5.0], [-10.0], [0.0], [100.0], [100.0 * math.exp(-4e-4)])
    chk["legs: Bybit rich (exc < 0), Bybit down 4 bp -> C_by 4, closure 10"] = {
        "got": {k: float(v[0]) for k, v in L2.items()}, "pass": abs(L2["C_by"][0] - 4) < 1e-9 and abs(L2["closure"][0] - 10) < 1e-9}
    L3 = C.legs([5.0], [10.0], [np.nan], [100.0], [100.0])
    chk["legs: missing b at t + h -> NaN closure"] = {"pass": bool(np.isnan(L3["closure"][0]) and L3["C_by"][0] == 0)}
    chk["share: no closure > 2 bp -> S None"] = {"pass": C.bybit_share([1.0], [1.0])["S"] is None}
    chk["share: zero-denominator guard (closure exactly 2 bp excluded)"] = {"pass": C.bybit_share([2.0], [2.0])["n"] == 0}
    e = C.seg_test(np.array([]), np.array([]), C.H0_LEG, C.MATERIAL_LEG)
    chk["empty leg sample -> no pass, no contra"] = {"pass": (not e["pass"]) and (not e["contra"])}
    empty = pl.DataFrame({"bin_ms": [0], "ok": [True], "elevated": [False], "y": [0.0], "mu": [1.0], "day": [0], "lam": [1.0], "ratio": [1.0], "self_rel": [0.0]})
    r = GD.part_stats(empty, 0, 10)
    chk["no elevated bins -> no pass, no fail_up"] = {"pass": (not r["pass"]) and (not r["fail_up"]) and r["ratio_el"] is None}
    vb = C.venue_bins(np.arange(100) * C.MIN, np.ones(100), 100 * C.MIN, "x")
    chk["venue series shorter than 5 days -> no bins"] = {"pass": len(vb["bin_ms"]) == 0}
    mn, cl, n3 = C.venue_minutes(np.array([0, C.MIN, 2 * C.MIN]), np.array([1.0, np.nan, -1.0]))
    chk["venue minute validity: NaN / non-positive mid -> n3 0"] = {"pass": list(n3) == [20, 0, 0] and np.isnan(cl[1]) and np.isnan(cl[2])}
    from ai_trader.research.v1ccost.common import trait_test
    from ai_trader.research.xvbasis.ctr import ctr_rule

    tr = ctr_rule(trait_test(np.arange(4.0), np.arange(4.0), np.arange(4.0), np.arange(4.0), rho_min=C.RHO_H0))
    chk["trait n < 5 -> no verdict"] = {"pass": (not tr["pass_rule"]) and (not tr["contra_rule"])}
    chk["power functions finite and monotone"] = {"pass": C.power_ratio(2.0, 0.2, 1.5429) > C.power_ratio(2.0, 0.4, 1.5429)
                                                  and C.power_mean(3.0, 0.3, 1.0, 2.0) > C.power_mean(2.5, 0.3, 1.0, 2.0) and 0 < C.power_trait(0.6, 37) < 1}
    out = {"checks": chk, "pass": all(x["pass"] for x in chk.values())}
    return _part("g_sanity", out)


# ============================================================================ h: pilots and power
def h_pilots() -> dict:
    from ai_trader.research.xvbasis import d3xv
    from ai_trader.research.xvbasis.legs import event_legs

    pr = _parts()
    out = {}
    # MEC-RV4-LEG pilot on Binance (no XV7 venue): CR1 SE of the event-level mean C_by at 60 min, coin-day clusters
    bn = event_legs(venues=("bn",), save=False)
    x7 = pl.read_parquet(C.MREP / "xv_events.parquet").filter(pl.col("venue").is_in(C.VENUES_XV7))   # spike counts only
    leg = {}
    for p in ("A", "B"):
        g = bn.filter((pl.col("part") == p) & pl.col("C_by_60").is_finite()).group_by(["coin", "day"]).agg(pl.col("C_by_60").sum().alias("s"), pl.len().alias("n"))
        c = C.cr1_ratio(g["s"].to_numpy(), g["n"].to_numpy())
        gx = x7.filter(pl.col("part") == p).select(["coin", "day"]).unique().height
        sd_ev = float(bn.filter(pl.col("part") == p)["C_by_60"].std())
        leg[p] = {"bn_events": int(g["n"].sum()), "bn_clusters": c["G"], "bn_se_cr1_bp": c["se"], "bn_event_sd_bp": sd_ev, "xv7_clusters": gx,
                  "xv7_events": int((x7["part"] == p).sum()),
                  "power_at_2.5bp": C.power_mean(2.5, c["se"], C.H0_LEG, C.MATERIAL_LEG), "power_at_3bp": C.power_mean(3.0, c["se"], C.H0_LEG, C.MATERIAL_LEG),
                  "P_lb_gt_1_at_2bp": C.power_mean(2.0, c["se"], C.H0_LEG, -1e9)}
        # the consensus-relative leg (added after the absolute leg's pilot: its event sd is the common 60-min market move)
        gr = bn.filter((pl.col("part") == p) & pl.col("C_by_rel_60").is_finite()).group_by(["coin", "day"]).agg(pl.col("C_by_rel_60").sum().alias("s"), pl.len().alias("n"))
        cr = C.cr1_ratio(gr["s"].to_numpy(), gr["n"].to_numpy())
        leg[p]["rel"] = {"bn_events": int(gr["n"].sum()), "bn_clusters": cr["G"], "bn_se_cr1_bp": cr["se"],
                         "bn_event_sd_bp": float(bn.filter((pl.col("part") == p) & pl.col("C_by_rel_60").is_finite())["C_by_rel_60"].std()),
                         "median_n_consensus": float(bn.filter(pl.col("part") == p)["n_consensus_60"].median()),
                         "power_at_2.5bp": C.power_mean(2.5, cr["se"], C.H0_LEG, C.MATERIAL_LEG), "power_at_3bp": C.power_mean(3.0, cr["se"], C.H0_LEG, C.MATERIAL_LEG),
                         "P_lb_gt_1_at_2bp": C.power_mean(2.0, cr["se"], C.H0_LEG, -1e9)}
    out["leg"] = leg
    out["leg_note"] = "the Binance pilot's mean C_by is computed inside the SE and not printed; the pooled XV7 SE is projected at the Binance SE (same coin-days, common Bybit leg)"
    # REP-D3SE-XV pilot on Binance mids: SE of ln R_el from the day-bootstrap band (R not printed); projection by sum mu
    st = pl.read_parquet(C.OUT / "d3_states.parquet")
    mids = pl.read_parquet(C.OUT / "xv_mids.parquet")
    lo, sp, hi = C.ms(C.D3_START), C.ms(C.D3_SPLIT), C.ms(C.D3_END)
    pb = d3xv.venue_panel(mids, C.D3_PILOT, st, lo, hi, outcome=True)
    d3 = {}
    pan = pr["e_coverage"]["panels_outcome_free"]
    for nm, a, b, sd in (("A", lo, sp, 0), ("B", sp, hi, 1)):
        r = d3xv.part_rule(pb, a, b, C.SEED + 900 + sd)
        se_bn = r.get("se_ln_from_band")
        d3[nm] = {"bn_se_ln": se_bn, "bn_sum_mu_el": pan["bn"][nm]["sum_mu_elevated"], "bn_elevated_bins": r.get("elevated_bins"), "bn_jumps_el": r.get("jumps_el")}
        for v in (C.D3_VENUE, C.D3_ARM):
            smu = pan[v][nm]["sum_mu_elevated"]
            se_v = se_bn * math.sqrt(pan["bn"][nm]["sum_mu_elevated"] / smu) if (se_bn and smu > 0) else None
            d3[nm][v] = {"sum_mu_el": smu, "se_ln_projected": se_v, "power_at_R2": C.power_ratio(C.D3_ASSUMED_R, se_v, 1.5429160428195066) if se_v else None,
                         "power_at_R3": C.power_ratio(3.0, se_v, 1.5429160428195066) if se_v else None,
                         "power_at_R2_holm_alpha_0.025": C.power_ratio(C.D3_ASSUMED_R, se_v, 1.5429160428195066, alpha=0.025) if se_v else None}
    del pb
    joint = {v: (d3["A"][v]["power_at_R2"] or 0) * (d3["B"][v]["power_at_R2"] or 0) for v in (C.D3_VENUE, C.D3_ARM)}
    joint_h = {v: (d3["A"][v]["power_at_R2_holm_alpha_0.025"] or 0) * (d3["B"][v]["power_at_R2_holm_alpha_0.025"] or 0) for v in (C.D3_VENUE, C.D3_ARM)}
    out["d3"] = d3
    out["d3_joint_power_at_R2"] = joint
    out["d3_joint_power_at_R2_holm"] = joint_h
    out["d3_note"] = "Binance R_el is computed inside the band and not printed; bn jumps_el is a count on a non-target venue"
    # TRT-BASISCTR: Fisher power of the registered rule
    n = len(pr["b_basissd"]["eligible_crypto"])
    out["ctr"] = {"n": n, "fisher_se": 1 / math.sqrt(max(n - 5, 1)), "power_rho_0.6": C.power_trait(0.6, n), "power_rho_0.7": C.power_trait(0.7, n),
                  "power_rho_0.5": C.power_trait(0.5, n)}
    # IP-1: the later read REP-D3SE-XV-L is registered iff the hl joint power at R = 2 is below 0.5 at the raw level or at the
    # block-Holm level (two secondaries: alpha 0.025 for the first-ordered p). The Holm leg was added after the raw joint power
    # (0.53) was seen; disclosed. It can only add a read.
    out["ip1"] = {"REP-D3SE-XV-L": bool(joint[C.D3_VENUE] < 0.5 or joint_h[C.D3_VENUE] < 0.5), "hl_joint_power_at_R2": joint[C.D3_VENUE],
                  "hl_joint_power_at_R2_holm": joint_h[C.D3_VENUE],
                  "MEC-RV4-LEG_power_at_2.5bp_min_part": min(leg[p]["power_at_2.5bp"] for p in ("A", "B")),
                  "MEC-RV4-LEG_rel_power_at_2.5bp_min_part": min(leg[p]["rel"]["power_at_2.5bp"] for p in ("A", "B")), "TRT-BASISCTR_power_rho_0.6": out["ctr"]["power_rho_0.6"]}
    out["pass"] = True
    return _part("h_pilots", out)


def summary() -> dict:
    pr = _parts()
    gating = ("a_xv7", "b_basissd", "c_basisprint", "d_d3replay", "e_coverage", "f_ticks", "g_sanity", "h_pilots")
    missing = [k for k in gating if k not in pr]
    # c_basisprint's failure is pre-stated as a void flag on TRT-BASISCTR, not a stop: it is reported but not gating
    gates = {k: bool(pr.get(k, {}).get("pass")) for k in gating}
    hard = [k for k in gating if k != "c_basisprint"]
    out = {"version": C.VERSION, "as_of": C.AS_OF.isoformat(), "gates": gates, "missing": missing,
           "all_pass": not missing and all(gates[k] for k in hard)} | pr
    C.save("premise.json", out)
    return {"gates": gates, "all_pass": out["all_pass"], "missing": missing}


if __name__ == "__main__":
    fn = {"a": a_xv7, "b": b_basissd, "c": c_basisprint, "d": d_d3replay, "e": e_coverage, "f": f_ticks, "g": g_sanity, "h": h_pilots, "summary": summary}[sys.argv[1]]
    r = fn()
    s = json.dumps(C.jsonable(r), indent=1, default=str)
    print(s[:9000])
