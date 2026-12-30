"""XVLEG premise D-XVLEG-P (charter v3 PS-1 / RB-1): reproductions, counts, coverage, mechanics and pilots only. No statistic on
an XVLEG target is computed or printed here: no perp leg of an H-RV4 spike at its own anchors, no consensus-relative markout
or deferral saving of a decision inside a spike window, and no A-to-B correlation of TradFi basis centres.

Parts (each writes into data/research/xvleg/premise_parts.json; `all_pass` in premise.json gates every test run):
  a  H-RV4 frozen: untested2.flow3s.rv4 re-run on UNTESTED-2's 3 s cache with its writes redirected here; events equal to
     rv4_events.parquet row for row; per-part numbers equal to origin's H-RV4 row; source sha256 equal to MICROREP's record.
  b  Three H-RV4 pair-days re-derived from the lake's flow_3s (Lake.read_asof, one UTC day at a time) with the H-RV4 event
     loop port (microrep.common.rv4_events, 3 s constants): every event of the pair-day equal.
  c  MEC-RV4-LEG's Bybit-spot venue row rebuilt from XVBASIS's leg_events with its own code (xvbasis.legs._seg, same seed);
     REP-RV4-XV7's spike file re-read; the spike windows; D-XV-COINC (premise copy; overlap with IDEATION-12's exact-check
     agent noted): COSTAUD taker decisions, WS16 entries (Nov-Dec, at the 4h close and at +13 min) and AI session posting
     times inside adverse windows, by part, side and venue class.
  e  Event prices for REP-RV4-LEG-3S extracted from the lake one day at a time (event_prices.parquet, sha256 pinned): the
     parent's closure identity at 60 min (sign(exc) x 1e4 (b_t - b_t+60) = R x |exc|) on every event, coverage per anchor and
     pair, tick sizes, the Binance proxy rule at placebo anchors (pre-stated: Pearson >= 0.95 and median |diff| <= 5 bp of the
     60-minute moves in each part), placebo pilots (anchors 120 min earlier; SEs only) and power.
  f  TradFi mark / index 1h: symbols, hours per part and session, the join on 3 symbol-days (mark 1h vs mark 4h closes; index
     and mark on the same hourly grid; known_ts after the bar close), power.
  g  Metric sanity on synthetic extremes.
  h  Entry pilots: placebo anchors 120 min before each adverse decision (markout and deferral saving SEs only), power, IP-1.

    G=".venv/Scripts/python.exe scripts/ops/governor.py run --mb 1200 --slots light --threads 1 --name xvleg --"
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.xvleg.premise a|b|c|e|f|g|h|summary
"""

from __future__ import annotations

import hashlib
import inspect
import json
import math
import subprocess
import sys
from datetime import UTC, datetime, timedelta

import numpy as np
import polars as pl

from ai_trader.research.xvleg import common as C

TOL = 1e-9
PROXY_R_MIN, PROXY_MEDDIFF_MAX = 0.95, 5.0
GATES = {"a_rv4": "pass", "b_lake3": "pass", "c_xv": "pass", "e_prices": "pass", "f_tf": "pass", "g_sanity": "pass"}


def _close(a, b, tol: float = TOL) -> bool:
    if a is None or b is None:
        return a is None and b is None
    a, b = float(a), float(b)
    if not (np.isfinite(a) and np.isfinite(b)):
        return (np.isnan(a) and np.isnan(b)) or a == b
    return abs(a - b) <= tol * max(1.0, abs(b))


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
    txt = subprocess.run(["git", "show", "origin/main:research/hypotheses_results.jsonl"], cwd=C.ROOT, capture_output=True, check=True).stdout
    rows = [json.loads(x) for x in txt.decode("utf-8").splitlines() if x.strip() and f'"id": "{hid}"' in x]
    return rows[0] if rows else {}


def src_sha(fn) -> str:
    return hashlib.sha256(inspect.getsource(fn).encode("utf-8")).hexdigest()


# ============================================================================ a: H-RV4 frozen
def a_rv4() -> dict:
    from ai_trader.research.untested2 import flow3s as U

    captured: dict = {}
    U.save_json = lambda name, obj: captured.setdefault(name, obj)
    U.guard = lambda p: C.guard(C.OUT / f"u2_redirect_{p.name}")
    sha = src_sha(U.rv4)
    mrep = json.loads((C.MREP / "premise_parts.json").read_text(encoding="utf-8"))["b_frozen_rv4"]["rv4_source_sha256"]
    r = U.rv4()
    row = origin_row("H-RV4")["metrics"]
    new = pl.read_parquet(C.OUT / "u2_redirect_rv4_events.parquet")
    old = pl.read_parquet(C.U2 / "rv4_events.parquet")
    eq = new.height == old.height and new.equals(old)
    checks = {"rv4 source sha256 = MICROREP's record": {"got": sha, "microrep": mrep, "pass": sha == mrep},
              "events equal to rv4_events.parquet (row for row, exact)": {"rebuilt": new.height, "stored": old.height, "pass": bool(eq)}}
    for part in ("A", "B"):
        g, q = r[part], row[part]
        checks[f"H-RV4 {part}"] = {"got": {k: g[k] for k in ("n_pairs", "median_over_pairs", "t", "n_events")},
                                  "origin_row": {k: q[k] for k in ("n_pairs", "median_over_pairs", "t", "n_events")},
                                  "pass": bool(g["n_pairs"] == q["n_pairs"] and g["n_events"] == q["n_events"]
                                               and _close(g["median_over_pairs"], q["median_over_pairs"]) and _close(g["t"], q["t"]))}
    cnt = old.group_by(["pair", "part"]).len().sort(["pair", "part"])
    out = {"checks": checks, "verdict_rebuilt": r["verdict"], "events_per_pair_part": cnt.to_dicts(),
           "events": {p: int((old["part"] == p).sum()) for p in ("A", "B")}}
    out["pass"] = all(v["pass"] for v in checks.values())
    return _part("a_rv4", out)


# ============================================================================ b: three pair-days from the lake
B_PICK = (("LINKUSDT", "A"), ("BNBUSDT", "B"), ("XAUTUSDT", "B"))


def _lake_3s(lake, sym: str, cat: str, d0: datetime, ndays: int) -> np.ndarray:
    from ai_trader.research.untested2.flow3s import DayPart

    out = np.full(28_800 * ndays, np.nan)
    for k in range(ndays):
        day = d0 + timedelta(days=k)
        part = DayPart(lake, day, cat)
        if not part.exists():
            continue
        df = part.read_asof("flow_3s", C.AS_OF, symbols=[sym], start=day, end=day + timedelta(days=1), filters={"venue": "bybit", "category": cat},
                            columns=["symbol", "event_ts", "mid", "book_cov", "known_ts"])
        if df.height == 0:
            continue
        df = df.with_columns(pl.col("event_ts").dt.epoch("ms").alias("ms")).sort("ms").unique("ms", keep="last", maintain_order=True)
        idx = ((df["ms"].to_numpy() - C.ms(day)) // C.S3).astype(np.int64)
        m = df["mid"].cast(pl.Float64).fill_null(np.nan).to_numpy()
        c = df["book_cov"].cast(pl.Float64).fill_null(0.0).to_numpy()
        u = np.where(np.isfinite(m) & (m > 0) & (c >= 0.5), m, np.nan)
        ok = (idx >= 0) & (idx < 28_800)
        out[k * 28_800 + idx[ok]] = u[ok]
    return out


def b_lake3() -> dict:
    from ai_trader.research.microrep.common import rv4_events
    from ai_trader.research.trendcost.data import lake

    E = pl.read_parquet(C.U2 / "rv4_events.parquet").with_columns((pl.col("ms") // C.DAY).alias("day"))
    lk = lake()
    checks = {}
    for pair, part in B_PICK:
        q = E.filter((pl.col("pair") == pair) & (pl.col("part") == part)).group_by("day").len().sort(["len", "day"], descending=[True, False])
        dd = int(q["day"][0])
        day = datetime.fromtimestamp(dd * 86400, UTC)
        d0 = day - timedelta(days=1)
        p = _lake_3s(lk, C.PERP_OF[pair], "linear", d0, 3)
        s = _lake_3s(lk, pair, "spot", d0, 3)
        t = C.ms(d0) + C.S3 * np.arange(len(p), dtype=np.int64)
        with np.errstate(invalid="ignore", divide="ignore"):
            bs = np.log(p) - np.log(s)
        ev = [e for e in rv4_events(t, bs, 28_800, 14_400, 1_200, 1_200) if C.ms(day) <= e["ms"] < C.ms(day) + C.DAY]
        st = E.filter((pl.col("pair") == pair) & (pl.col("day") == dd)).sort("ms")
        ok = len(ev) == st.height and all(
            a["ms"] == b["ms"] and _close(a["z"], b["z"]) and _close(a["R"], b["R"]) and _close(a["exc_bp"], b["exc_bp"])
            for a, b in zip(ev, st.iter_rows(named=True), strict=False))
        checks[f"{pair} {day.date()} (part {part})"] = {"lake_events": len(ev), "stored_events": st.height, "pass": bool(ok)}
    out = {"checks": checks, "pass": all(v["pass"] for v in checks.values())}
    return _part("b_lake3", out)


# ============================================================================ c: MEC-RV4-LEG's Bybit-spot row, spikes, windows, D-XV-COINC
def c_xv() -> dict:
    from ai_trader.research.xvbasis import common as XC
    from ai_trader.research.xvbasis import legs as XL
    from ai_trader.research.xvleg import entry as EN

    L = pl.read_parquet(C.XVB / "leg_events.parquet")
    X = L.filter(pl.col("venue").is_in(XC.VENUES_XV7))
    k = list(XC.VENUES_XV7).index("bs")
    r = XL._seg(X.filter(pl.col("venue") == "bs"), XL.PRIMARY_COL, XC.SEED + 10 * (k + 1))
    pub = json.loads((C.XVB / "res_leg.json").read_text(encoding="utf-8"))["venues"]["bs"]
    checks = {}
    for p in ("A", "B"):
        checks[f"MEC-RV4-LEG Bybit-spot row {p}"] = {"got": {kk: r[p][kk] for kk in ("mean", "lb95", "ub95", "p_gt", "p_gt_analytic", "events")},
                                                    "published": {kk: pub[p][kk] for kk in ("mean", "lb95", "ub95", "p_gt", "p_gt_analytic", "events")},
                                                    "pass": all(_close(r[p][kk], pub[p][kk]) for kk in ("mean", "lb95", "ub95", "p_gt", "p_gt_analytic", "events"))}
    Ev = pl.read_parquet(C.MREP / "xv_events.parquet")
    checks["REP-RV4-XV7 spike file"] = {"events": Ev.height, "published": 18_438, "pass": Ev.height == 18_438}
    t0, n, G = EN.grids()
    Wdf, W = EN.windows(t0, n, G)
    D = EN.classify(EN.decisions(t0, n), W)
    nx = int(Ev.filter(pl.col("venue").is_in(list(C.VENUES_XV7))).height)
    checks["every XV7 spike has a window"] = {"windows": Wdf.height, "xv7_spikes": nx, "pass": Wdf.height == nx}
    # window anatomy (counts; the window end uses the spiking venue's own gap, i.e. REP-RV4-XV7's published closure path)
    win = {p: {"n": int((Wdf["part"] == p).sum()), "median_len_min": float(Wdf.filter(pl.col("part") == p)["len"].median()),
               "share_capped_60": float(Wdf.filter(pl.col("part") == p)["capped"].mean())} for p in ("A", "B")}
    by_v = Wdf.group_by(["venue", "part"]).agg(pl.len().alias("n"), pl.col("len").median().alias("median_len")).sort(["venue", "part"]).to_dicts()
    # D-XV-COINC: COSTAUD taker decisions
    coinc = {}
    for p in ("A", "B"):
        s = D.filter(pl.col("part") == p)
        coinc[p] = {"decisions": s.height, "coins": sorted(s["coin"].unique().to_list()), "coin_days": int(s.select("coin", "day").unique().height),
                    "adverse": int((s["cls"] == "adverse").sum()), "aligned_only": int((s["cls"] == "aligned").sum()), "outside": int((s["cls"] == "outside").sum()),
                    "adverse_share": float((s["cls"] == "adverse").mean()),
                    "adverse_by_side": {("buy" if sd > 0 else "sell"): int(s.filter((pl.col("side") == sd) & (pl.col("cls") == "adverse")).height) for sd in (1, -1)},
                    "adverse_ref_pass": int(s.filter((pl.col("cls") == "adverse") & pl.col("adv_pass")).height),
                    "adverse_ref_fail_only": int(s.filter((pl.col("cls") == "adverse") & ~pl.col("adv_pass")).height),
                    "adverse_coin_days": int(s.filter(pl.col("cls") == "adverse").select("coin", "day").unique().height)}
    # WS16 entries (PKTAUD er_trades) on the tape coins inside the tape window: at the 4h close and at the +13 min hand-over
    T = pl.read_parquet(C.PKT / "er_trades.parquet")
    T = T.filter(pl.col("symbol").is_in([f"{c}USDT" for c in C.COINS]) & (pl.col("entry_ms") >= C.ms(C.XV_START)) & (pl.col("entry_ms") < C.ms(C.XV_END) - C.H1))
    ws = {}
    for lag in (0, 13):
        cnt = {"entries": T.height, "adverse": 0, "aligned_only": 0, "outside": 0}
        for sym, side, e in zip(T["symbol"].to_list(), T["side"].to_list(), T["entry_ms"].to_list(), strict=True):
            coin = sym.replace("USDT", "")
            bm = (e + lag * C.MIN - C.MIN - t0) // C.MIN
            if bm < 0 or bm >= n:
                continue
            w = W[coin]
            a, o = ("buy", "sell") if side > 0 else ("sell", "buy")
            cnt["adverse" if w[f"end_{a}"][bm] > 0 else "aligned_only" if w[f"end_{o}"][bm] > 0 else "outside"] += 1
        ws[f"lag_{lag}_min"] = cnt
    # AI session posting times (decided_at; timestamps only) x tape coins, both sides
    from ai_trader.research.costsess.pegt import sessions_raw

    posts = sorted({C.ms(r["decided_at"]) for r in sessions_raw() if r.get("decided_at") and r.get("book_run") == "ai" and not r.get("pipeline_test") and not r.get("dry_run")})
    posts = [x for x in posts if C.ms(C.XV_START) <= x < C.ms(C.XV_END)]
    ai = {"posting_times": len(posts), "coin_side_pairs": 0, "adverse": 0, "by_coin": {}}
    for x in posts:
        bm = (x - C.MIN - t0) // C.MIN
        if bm < 0 or bm >= n:
            continue
        for coin in C.COINS:
            for a in ("buy", "sell"):
                ai["coin_side_pairs"] += 1
                if W[coin][f"end_{a}"][bm] > 0:
                    ai["adverse"] += 1
                    ai["by_coin"][coin] = ai["by_coin"].get(coin, 0) + 1
    ai["adverse_share"] = ai["adverse"] / ai["coin_side_pairs"] if ai["coin_side_pairs"] else None
    out = {"checks": checks, "windows": win, "windows_by_venue": by_v, "d_xv_coinc": {"costaud_taker": coinc, "ws16_entries": ws, "ai_posting_times": ai},
           "taker_coins": sorted(D["coin"].unique().to_list()), "tape_minutes": int(n)}
    out["pass"] = all(v["pass"] for v in checks.values())
    return _part("c_xv", out)


# ============================================================================ e: event prices, coverage, ticks, proxy, pilots
def e_prices() -> dict:
    from ai_trader.research.xvleg import legs3s as L3

    P = L3.extract_prices()
    sha = C.sha256_file(C.OUT / "event_prices.parquet")
    exc = P["exc_bp"].to_numpy()
    with np.errstate(invalid="ignore", divide="ignore"):
        b0 = np.log(P["p_i"].to_numpy()) - np.log(P["s_i"].to_numpy())
        b1 = np.log(P["p_i_60"].to_numpy()) - np.log(P["s_i_60"].to_numpy())
    clo = np.sign(exc) * 1e4 * (b0 - b1)
    par = P["R"].to_numpy() * np.abs(exc)
    f = np.isfinite(clo)
    dmax = float(np.max(np.abs(clo[f] - par[f]))) if f.any() else None
    checks = {"parent closure identity at 60 min on every event (lake prices)": {"events": int(P.height), "finite": int(f.sum()), "max_abs_diff_bp": dmax,
                                                                                  "pass": bool(f.all() and dmax is not None and dmax <= 1e-6)}}
    cov = {}
    for c in L3.IDX_COLS:
        cov[c] = {"perp": float(np.isfinite(P[f"p_{c}"].to_numpy()).mean()), "spot": float(np.isfinite(P[f"s_{c}"].to_numpy()).mean())}
    for c in [x for x in P.columns if x.startswith("bn_")]:
        cov[c] = float(np.isfinite(P[c].to_numpy()).mean())
    prim_ok = (pl.col("p_j0").is_finite() & pl.col("p_j_60").is_finite() & pl.col("s_j0").is_finite() & pl.col("s_j_60").is_finite()
               & pl.col("bn_t0").is_finite() & pl.col("bn_t60").is_finite() & pl.col("pair").is_in(list(C.BINANCE_OF)))
    usable = {p: {"events": int(P.filter(pl.col("part") == p).height), "primary_usable": int(P.filter((pl.col("part") == p) & prim_ok).height),
                  "primary_pairs": int(P.filter((pl.col("part") == p) & prim_ok)["pair"].n_unique()),
                  "primary_pair_days": int(P.filter((pl.col("part") == p) & prim_ok).select("pair", "day").unique().height),
                  "off_tape_usable": int(P.filter((pl.col("part") == p) & prim_ok & pl.col("pair").is_in(list(C.OFF_TAPE))).height)} for p in ("A", "B")}
    per_pair = P.with_columns(prim_ok.alias("ok")).group_by(["pair", "part"]).agg(pl.len().alias("n"), pl.col("ok").sum().alias("usable")).sort(["pair", "part"]).to_dicts()
    checks["primary usable events >= 500 per part"] = {"A": usable["A"]["primary_usable"], "B": usable["B"]["primary_usable"],
                                                      "pass": min(usable["A"]["primary_usable"], usable["B"]["primary_usable"]) >= 500}
    # tick sizes (lake instruments at AS_OF) over the median event perp mid
    from ai_trader.research.trendcost.data import lake

    ins = lake().read_asof("instruments", C.AS_OF, filters={"venue": "bybit", "category": "linear"}, columns=["symbol", "tick_size", "event_ts", "known_ts"])
    ins = ins.sort("event_ts").group_by("symbol").agg(pl.col("tick_size").last(), pl.col("tick_size").n_unique().alias("n_ticks"))
    tk = dict(zip(ins["symbol"].to_list(), ins["tick_size"].to_list(), strict=True))
    nt = dict(zip(ins["symbol"].to_list(), ins["n_ticks"].to_list(), strict=True))
    tick_bp = {}
    for p in C.SPOT:
        mid = P.filter(pl.col("pair") == p)["p_i"].median()
        tick_bp[p] = float(1e4 * tk[C.PERP_OF[p]] / mid) if mid else None
    tick_bound = sorted(p for p, v in tick_bp.items() if v is not None and v >= 1.0)
    # parent closure (published R x |exc|; seen and disclosed)
    parent = {p: {"mean_abs_exc_bp": float(np.abs(P.filter(pl.col("part") == p)["exc_bp"].to_numpy()).mean()),
                  "median_abs_exc_bp": float(np.median(np.abs(P.filter(pl.col("part") == p)["exc_bp"].to_numpy()))),
                  "mean_closure_R_exc_bp": float((P.filter(pl.col("part") == p)["R"] * P.filter(pl.col("part") == p)["exc_bp"].abs()).mean())} for p in ("A", "B")}
    # Binance proxy rule at placebo anchors: 60-minute moves, Binance close vs Bybit perp 3 s mid on the same minute-aligned interval
    Lp = L3.legs_frame(P, placebo=True)
    Lpb = Lp.filter(pl.col("pair").is_in(list(C.BINANCE_OF)))
    prox = {}
    for p in ("A", "B"):
        q = Lpb.filter((pl.col("part") == p) & pl.col("bn_move_60").is_finite() & pl.col("by_move_tau_60").is_finite())
        a, b = q["bn_move_60"].to_numpy(), q["by_move_tau_60"].to_numpy()
        prox[p] = {"n": len(a), "pearson": float(np.corrcoef(a, b)[0, 1]) if len(a) > 2 else None, "median_abs_diff_bp": float(np.median(np.abs(a - b))) if len(a) else None,
                   "mean_diff_bp": float(np.mean(b - a)) if len(a) else None}
        prox[p]["pass"] = bool(prox[p]["pearson"] is not None and prox[p]["pearson"] >= PROXY_R_MIN and prox[p]["median_abs_diff_bp"] <= PROXY_MEDDIFF_MAX)
    pp = {}
    for pr_ in sorted(C.BINANCE_OF):
        q = Lpb.filter((pl.col("pair") == pr_) & pl.col("bn_move_60").is_finite() & pl.col("by_move_tau_60").is_finite())
        a, b = q["bn_move_60"].to_numpy(), q["by_move_tau_60"].to_numpy()
        pp[pr_] = {"n": len(a), "pearson": float(np.corrcoef(a, b)[0, 1]) if len(a) > 2 else None, "median_abs_diff_bp": float(np.median(np.abs(a - b))) if len(a) else None}
    checks["Binance proxy rule (placebo anchors; Pearson >= 0.95, median |diff| <= 5 bp, each part)"] = {"A": prox["A"], "B": prox["B"], "pass": prox["A"]["pass"] and prox["B"]["pass"]}
    # pilots: placebo legs with the event's sign (SEs and sd only; no mean printed)
    pil = {}
    for col in ("C_perp_rel_60", "C_perp_60", "C_perp_rel_5", "C_perp_rel_15"):
        pil[col] = {}
        src = Lpb if "rel" in col else Lp
        for p in ("A", "B"):
            q = src.filter((pl.col("part") == p) & pl.col(col).is_finite())
            s, nn = C.cluster_sums(q[col].to_numpy(), q["pd"].to_numpy())
            cr = C.cr1_ratio(s, nn)
            pil[col][p] = {"n": q.height, "clusters": cr["G"], "event_sd_bp": float(q[col].std()) if q.height > 1 else None, "se_cr1_bp": cr["se"]}
    pw = {}
    for true in (1.0, 1.5, 2.0):
        a = C.power_mean(true, pil["C_perp_rel_60"]["A"]["se_cr1_bp"], C.H0_LEG, C.MAT_LEG)
        b = C.power_mean(true, pil["C_perp_rel_60"]["B"]["se_cr1_bp"], C.H0_LEG, C.MAT_LEG)
        aa = C.power_mean(true, pil["C_perp_60"]["A"]["se_cr1_bp"], C.H0_LEG, C.MAT_LEG)
        bb = C.power_mean(true, pil["C_perp_60"]["B"]["se_cr1_bp"], C.H0_LEG, C.MAT_LEG)
        pw[str(true)] = {"relative": {"A": a, "B": b, "joint": a * b}, "absolute_from_t": {"A": aa, "B": bb, "joint": aa * bb}}
    out = {"checks": checks, "event_prices_sha256": sha, "coverage": cov, "usable": usable, "per_pair_usable": per_pair, "tick_bp": tick_bp,
           "tick_changes_in_window": {p: int(nt[C.PERP_OF[p]]) for p in C.SPOT}, "tick_bound_pairs": tick_bound, "parent_closure": parent,
           "proxy_per_pair": pp, "pilots": pil, "power_mean_rule": pw}
    out["pass"] = all(v["pass"] for v in checks.values())
    return _part("e_prices", out)


# ============================================================================ f: TradFi mark / index
F_DAYS = (("AAPLUSDT", datetime(2026, 11, 20, tzinfo=UTC)), ("XAUUSDT", datetime(2026, 12, 10, tzinfo=UTC)), ("QQQUSDT", datetime(2026, 12, 22, tzinfo=UTC)))


def f_tf() -> dict:
    from ai_trader.research.trendcost.data import lake
    from ai_trader.research.xvleg import basisctr as BC

    syms = BC.symbols()
    lk = lake()
    idx = lk.read_asof("bars", C.AS_OF, symbols=syms, start=C.TF_A[0], end=C.TF_B[1], filters={"venue": "bybit", "price_type": "index", "freq": "1h"},
                       columns=["symbol", "event_ts"])
    with_index = sorted(idx["symbol"].unique().to_list())
    J = BC.part_frame(BC.hourly(with_index))
    hrs = J.group_by(["symbol", "part"]).len().sort(["symbol", "part"])
    elig = sorted(set(hrs.filter((pl.col("part") == "A") & (pl.col("len") >= C.TF_MIN_H))["symbol"].to_list())
                  & set(hrs.filter((pl.col("part") == "B") & (pl.col("len") >= C.TF_MIN_H))["symbol"].to_list()))
    sess = J.group_by(["part", "session"]).len().sort(["part", "session"]).to_dicts()
    checks = {}
    for sym, day in F_DAYS:
        m1 = lk.read_asof("bars", C.AS_OF, symbols=[sym], start=day, end=day + timedelta(days=1), filters={"venue": "bybit", "price_type": "mark", "freq": "1h"},
                          columns=["symbol", "event_ts", "close_ts", "close", "known_ts"]).sort("event_ts")
        m4 = lk.read_asof("bars", C.AS_OF, symbols=[sym], start=day, end=day + timedelta(days=1), filters={"venue": "bybit", "price_type": "mark", "freq": "4h"},
                          columns=["symbol", "event_ts", "close_ts", "close"]).sort("event_ts")
        ix = lk.read_asof("bars", C.AS_OF, symbols=[sym], start=day, end=day + timedelta(days=1), filters={"venue": "bybit", "price_type": "index", "freq": "1h"},
                          columns=["symbol", "event_ts", "close_ts", "close", "known_ts"]).sort("event_ts")
        last = m1.join(m4.select("close_ts", pl.col("close").alias("c4")), on="close_ts", how="inner")
        ok4 = last.height == m4.height and m4.height > 0 and bool(((last["close"] - last["c4"]).abs() <= 1e-9 * last["c4"].abs()).all())
        grid = m1.height == 24 and ix.height == 24 and m1["event_ts"].to_list() == ix["event_ts"].to_list()
        pit = bool((m1["known_ts"] >= m1["close_ts"]).all() and (ix["known_ts"] >= ix["close_ts"]).all())
        checks[f"{sym} {day.date()}"] = {"mark_1h": m1.height, "index_1h": ix.height, "mark_4h": m4.height, "mark_1h_eq_4h_close": ok4, "same_hourly_grid": grid,
                                        "known_after_close": pit, "pass": bool(ok4 and grid and pit)}
    checks["eligible symbols (>= 100 hours per part)"] = {"n": len(elig), "symbols": elig, "pass": len(elig) >= 10}
    pw = {str(r): C.power_trait(r, len(elig)) for r in (0.5, 0.6, 0.7, 0.8)}
    out = {"checks": checks, "symbols_tradfi": len(syms), "symbols_with_index": with_index, "eligible": elig, "hours": hrs.to_dicts(), "sessions": sess,
           "power_rule": pw, "seen_before": "TRT-BASISCTR's TradFi descriptive Spearman 0.61 on xs.json medians (20 tokens), published"}
    out["pass"] = all(v["pass"] for v in checks.values())
    return _part("f_tf", out)


# ============================================================================ g: metric sanity
def g_sanity() -> dict:
    chk = {}
    L = C.ps_legs([2.0, -2.0], [100.0, 100.0], [99.99, 100.01], [100.0, 100.0], [100.0, 100.0])
    chk["perp-rich spike, perp falls 1 bp -> C_perp > 0; perp-cheap, perp rises -> C_perp > 0"] = {"C_perp": L["C_perp"].tolist(), "pass": bool((L["C_perp"] > 0).all())}
    R = C.ps_rel_legs([3.0], [100.0], [101.0], [100.0], [100.5], [50.0], [50.5])
    chk["relative legs add to the closure; reference cancels"] = {"sum": float(R["C_perp_rel"][0] + R["C_spot_rel"][0]), "closure": float(R["closure"][0]),
                                                                 "pass": bool(abs(R["C_perp_rel"][0] + R["C_spot_rel"][0] - R["closure"][0]) < 1e-12)}
    R2 = C.ps_rel_legs([3.0], [100.0], [101.0], [100.0], [101.0], [50.0], [50.5])
    chk["common move of all three -> zero legs"] = {"C_perp_rel": float(R2["C_perp_rel"][0]), "pass": bool(abs(R2["C_perp_rel"][0]) < 1e-9 and abs(R2["C_spot_rel"][0]) < 1e-9)}
    N = C.ps_legs([1.0], [np.nan], [1.0], [1.0], [1.0])
    chk["missing price -> NaN leg"] = {"pass": bool(np.isnan(N["C_perp"][0]) and np.isnan(N["closure"][0]))}
    chk["share None without qualifying closure; closure exactly 2 bp excluded"] = {"pass": C.perp_share([1.0], [2.0])["S"] is None and C.perp_share([1.0], [2.5])["S"] == 0.4}
    t = np.array([0, 57_000, 59_000, 60_000], np.int64)
    chk["tau0 = first minute boundary >= candle close"] = {"got": C.tau0(t).tolist(), "pass": C.tau0(t).tolist() == [60_000, 60_000, 120_000, 120_000]}
    b = np.full(100, np.nan)
    b[10] = 20.0
    b[11:15] = 18.0
    b[15] = 1.0
    chk["window closes when the gap falls under half the threshold"] = {"end": C.window_end(10, 20.0, 1.0, b), "pass": C.window_end(10, 20.0, 1.0, b) == 15}
    chk["window capped at 60 (NaN keeps it open)"] = {"end": C.window_end(10, 20.0, 1.0, np.r_[b[:11], np.full(89, np.nan)]), "pass": C.window_end(10, 20.0, 1.0, np.r_[b[:11], np.full(89, np.nan)]) == 70}
    chk["adverse side"] = {"pass": C.adverse(1, -6.0) and C.adverse(-1, 6.0) and not C.adverse(1, 6.0)}
    d, n = C.cons_diff(np.array([[1.0, 2.0, np.nan, 5.0]]), np.array([[0.0, 1.0, 3.0, np.nan]]))
    chk["consensus needs >= 3 venues valid at both times"] = {"n": int(n[0]), "pass": bool(np.isnan(d[0]) and n[0] == 2)}
    d, n = C.cons_diff(np.array([[1.0, 2.0, 3.0]]), np.array([[0.0, 1.0, 2.0]]))
    chk["consensus difference m0 - m1"] = {"d": float(d[0]), "pass": bool(d[0] == 1.0)}
    chk["power monotone"] = {"pass": C.power_mean(2.0, 0.3, 0.5, 1.0) > C.power_mean(1.2, 0.3, 0.5, 1.0) and C.power_trait(0.8, 14) > C.power_trait(0.5, 14)}
    r = C.seg_rule([], [], 0.5, 1.0, 1)
    chk["empty sample neither passes nor contradicts"] = {"pass": (not r["pass"]) and (not r["contra"])}
    out = {"checks": chk, "pass": all(v["pass"] for v in chk.values())}
    return _part("g_sanity", out)


# ============================================================================ h: entry pilots, power, IP-1
def h_pilots() -> dict:
    from ai_trader.research.xvleg import entry as EN

    t0, n, G = EN.grids()
    _, W = EN.windows(t0, n, G)
    D = EN.classify(EN.decisions(t0, n), W)
    Adv = D.filter(pl.col("cls") == "adverse")
    L = np.minimum(Adv["end_adv"].to_numpy(), Adv["bm"].to_numpy() + C.DEFER_MAX) - Adv["bm"].to_numpy()
    Mp = EN.markouts(Adv, G, shift=-C.PLACEBO_MIN, defer_len=L)
    Mp = Mp.with_columns((pl.col("coin") + "_" + pl.col("day").cast(pl.Utf8)).alias("cd"))
    pil = {}
    for col in ("y_60", "saving", "y_raw_60"):
        pil[col] = {}
        for p in ("A", "B"):
            q = Mp.filter((pl.col("part") == p) & pl.col(col).is_finite())
            s, nn = C.cluster_sums(q[col].to_numpy(), q["cd"].to_numpy())
            cr = C.cr1_ratio(s, nn)
            pil[col][p] = {"n": q.height, "clusters": cr["G"], "event_sd_bp": float(q[col].std()) if q.height > 1 else None, "se_cr1_bp": cr["se"]}
    pw = {"MEC-XV-ENTRY": {}, "MON-XV-NOCHASE": {}}
    for true in (1.5, 2.0, 2.5):
        a = C.power_mean(true, pil["y_60"]["A"]["se_cr1_bp"], C.H0_ENTRY, C.MAT_ENTRY)
        b = C.power_mean(true, pil["y_60"]["B"]["se_cr1_bp"], C.H0_ENTRY, C.MAT_ENTRY)
        ah = C.power_mean(true, pil["y_60"]["A"]["se_cr1_bp"], C.H0_ENTRY, C.MAT_ENTRY, alpha=0.05 / 3)
        bh = C.power_mean(true, pil["y_60"]["B"]["se_cr1_bp"], C.H0_ENTRY, C.MAT_ENTRY, alpha=0.05 / 3)
        pw["MEC-XV-ENTRY"][str(true)] = {"A": a, "B": b, "joint": a * b, "joint_holm_level": ah * bh}
    for true in (1.0, 1.5, 2.0):
        a = C.power_mean(true, pil["saving"]["A"]["se_cr1_bp"], C.H0_NOCHASE, C.MAT_NOCHASE)
        b = C.power_mean(true, pil["saving"]["B"]["se_cr1_bp"], C.H0_NOCHASE, C.MAT_NOCHASE)
        pw["MON-XV-NOCHASE"][str(true)] = {"A": a, "B": b, "joint": a * b}
    f = _parts().get("f_tf", {})
    n_tf = len(f.get("eligible", []))
    tf_p = C.power_trait(0.6, n_tf) if n_tf else float("nan")
    tf_ph = None
    if n_tf:
        from scipy.stats import norm

        se = 1.0 / math.sqrt(max(n_tf - 3, 1))
        cut = max(math.atanh(C.RHO_MAT), math.atanh(C.RHO_H0) + norm.isf(0.05 / 3) * se)
        tf_ph = float(norm.sf((cut - math.atanh(0.6)) / se))
    e = pw["MEC-XV-ENTRY"][str(C.ENTRY_ASSUMED)]
    ip1 = {"rule": "a later read is registered with the block iff the id's joint power at the stated effect is below 0.5 at the raw level or at the block-Holm level (alpha 0.05 / 3); candidates MEC-XV-ENTRY (at 2.0 bp) and TRT-BASISCTR-TF (at rho 0.6), as the ideation's IP-1 row",
           "MEC-XV-ENTRY": {"joint_raw": e["joint"], "joint_holm": e["joint_holm_level"], "register_later_read": bool(e["joint"] < 0.5 or e["joint_holm_level"] < 0.5)},
           "TRT-BASISCTR-TF": {"n": n_tf, "power_raw_rho06": tf_p, "power_holm_rho06": tf_ph, "register_later_read": bool(tf_p < 0.5 or (tf_ph is not None and tf_ph < 0.5))}}
    defer = {p: {"adverse": int((Adv["part"] == p).sum()), "defer_len_median": float(np.median(L[Adv["part"].to_numpy() == p])) if (Adv["part"] == p).any() else None,
                 "share_capped_15": float(np.mean(L[Adv["part"].to_numpy() == p] >= C.DEFER_MAX)) if (Adv["part"] == p).any() else None} for p in ("A", "B")}
    out = {"pilots": pil, "power": pw, "ip1": ip1, "deferral_lengths": defer, "pass": True}
    return _part("h_pilots", out)


# ============================================================================ summary
def summary() -> dict:
    P = _parts()
    gates = {k: bool(P.get(k, {}).get(v)) for k, v in GATES.items()}
    missing = [k for k in GATES if k not in P]
    out = {"version": C.VERSION, "as_of": C.iso(C.ms(C.AS_OF)), "made": datetime.now(UTC).isoformat(timespec="seconds"), "gates": gates, "missing": missing,
           "all_pass": bool(all(gates.values()) and not missing and "h_pilots" in P)} | P
    C.save("premise.json", out)
    return out


if __name__ == "__main__":
    step = sys.argv[1]
    fn = {"a": a_rv4, "b": b_lake3, "c": c_xv, "e": e_prices, "f": f_tf, "g": g_sanity, "h": h_pilots, "summary": summary}[step]
    r = fn()
    print(json.dumps(C.jsonable({k: v for k, v in r.items() if k in ("checks", "pass", "gates", "all_pass", "missing", "ip1", "power", "usable", "power_mean_rule",
                                                                    "d_xv_coinc", "windows", "parent_closure", "tick_bound_pairs", "eligible", "power_rule", "deferral_lengths")}), indent=1)[:12000])
