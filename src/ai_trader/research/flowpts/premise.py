"""D-FLOWPTS-P (FLOWPTS premise; descriptive): RB-1 of the card's four flow points on the stored challenge rows, the F_liq floor arm,
flow coverage per symbol, the frozen placebo bank (2026-11 .. 12 flow series) and the forward power of MEC-FLOWPTS-R72-F. Committed
with the frozen forward read (flowpts.later) before the registration and before any 2027 state of the window.

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.flowpts.premise b bank a assemble

b     RB-1 on data/desk/challenge/forward.jsonl (1,456 rows): per card run (as_of), the frozen Data.flow_1m(symbols, as_of - 72 h,
      as_of) and Data.liquidations (as the card called them, known_ts <= as_of), then flow_features / liq_features / build_card's
      coverage rule / score_points per row; compared with the stored F_imb / F_cvd / F_large / F_liq (the ideation's counts 310 / 261 /
      188 / 326). Registered check (stated before the run): per point agreement >= 0.95 of rows and recomputed totals within 5 % of the
      stored totals (D-CH-FLIQ found late flushes move about 5 % of F_liq sums). The F_liq floor arm (own >= USD 5,000) on the rows.
bank  the placebo bank: every universe-L symbol on the lake's Bybit bars, every 4h close in [2026-11-10, 2027-01-01), both sides:
      the four points, F (any point on, as coded), F_floor and the 24 h coverage, from the frozen loaders called once per symbol as of
      2027-01-01 00:00 UTC (common.series_points). Written to data/research/flowpts/bank.json and hashed (frozen for the read).
a     the analogue: EDGE20's frozen 2027 stream pipeline (edge20.later._stream_trades; its lake read as of 2027-09-07 returns the lake
      as it is today) cut at 2027-01-02 00:00 UTC; states (oiexh.common.state_idx, >= 24 h open, before the own exit) at 4h closes in
      [2026-11-10, 2026-12-30) with the real F from the bank (k = 0) and R72 (oiexh.common.r72). Counts only (no R72 contrast of the
      real labels): states, trades, scored share, on-share per point and side. Nulls on the analogue (7-day blocks): placebo worlds
      (bank labels shifted by k whole days, 7 <= k <= L - 7) and circular re-pairing (B 7 / 14 days); their line sizes and the null sd
      of D; the forward power projected to the 2027 window (178 days, 30-day blocks) by sd x sqrt(n_analogue / n_2027), against the
      read's floor line -t_5(0.95) and the analogue's widest line.
assemble  checks, the registered choices, sha256 -> premise.json.
"""

from __future__ import annotations

import json
import math
import sys
from collections import defaultdict
from datetime import UTC, datetime, timedelta

import numpy as np

from . import common as C

RB1_STORED = {"F_imb": 310, "F_cvd": 261, "F_large": 188, "F_liq": 326}
AS_OF_BANK = datetime(2027, 1, 1, tzinfo=UTC)
CUT_MS = C.ms(2027, 1, 2)
AN_TO = C.ms(2026, 12, 30)
WIN_2027_DAYS = 178


def _dt(x) -> datetime:
    return x if isinstance(x, datetime) else datetime.fromisoformat(str(x))


# ============================================================================ b: stored rows
def part_b() -> dict:
    rows = [json.loads(ln) for ln in C.CARD_ROWS.read_text(encoding="utf-8").splitlines() if ln.strip()]
    data = C.desk_data()
    C.lake_limits(data)
    by_run = defaultdict(list)
    for i, r in enumerate(rows):
        by_run[r["as_of"]].append(i)
    rec = [None] * len(rows)
    for n, (a, ix) in enumerate(sorted(by_run.items())):
        as_of = _dt(a)
        syms = sorted({rows[i]["symbol"] for i in ix})
        fl = data.flow_1m(syms, as_of - timedelta(hours=C.WIN_H), as_of, cache=None)
        lq = data.liquidations(syms, as_of - timedelta(hours=C.WIN_H), as_of, cache=None)
        for i in ix:
            r = rows[i]
            sd = 1 if r["side"] == "long" else -1
            rec[i] = C.points_at(fl.get(r["symbol"]), lq.get(r["symbol"]), as_of, sd)
        if n % 20 == 0:
            C.log(f"[b] run {n + 1} / {len(by_run)} {a} {len(ix)} rows; errors {data.errors[-2:]}")
    agree, stored_tot, mine_tot, scored_mismatch = {}, {}, {}, {}
    for k in C.FLOW_KEYS:
        st = np.asarray([int((r["points"] or {}).get(k, 0) or 0) for r in rows])
        mi = np.asarray([int(x["pts"].get(k, 0)) for x in rec])
        agree[k] = float(np.mean(st == mi))
        stored_tot[k], mine_tot[k] = int(st.sum()), int(mi.sum())
        scored_mismatch[k] = int(sum(((k in (r["points"] or {})) != (k in x["pts"])) for r, x in zip(rows, rec, strict=True)))
    st_any = np.asarray([any(int((r["points"] or {}).get(k, 0) or 0) == 1 for k in C.FLOW_KEYS) for r in rows])
    mi_any = np.asarray([C.any_on(x["pts"]) for x in rec])
    own = np.asarray([float(x["own"] or 0.0) for x in rec])
    fliq = np.asarray([x["pts"].get("F_liq", 0) == 1 for x in rec])
    cov = np.asarray([x["cov24"] if x["cov24"] is not None else np.nan for x in rec], float)
    mism = []
    for i, (r, x) in enumerate(zip(rows, rec, strict=True)):
        if any(int((r["points"] or {}).get(k, 0) or 0) != int(x["pts"].get(k, 0)) for k in C.FLOW_KEYS) and len(mism) < 15:
            mism.append({"as_of": r["as_of"], "symbol": r["symbol"], "side": r["side"], "stored": {k: (r["points"] or {}).get(k) for k in C.FLOW_KEYS},
                         "rebuilt": x["pts"], "cov24": x["cov24"], "own": x["own"], "other": x["other"]})
    out = {"n_rows": len(rows), "n_runs": len(by_run), "agree": agree, "stored_totals": stored_tot, "rebuilt_totals": mine_tot,
           "scored_presence_mismatch": scored_mismatch, "F_any": {"stored": int(st_any.sum()), "rebuilt": int(mi_any.sum()), "agree": float(np.mean(st_any == mi_any))},
           "floor_arm": {"F_liq_on": int(fliq.sum()), "F_liq_on_own_lt_5000": int((fliq & (own < C.LIQ_FLOOR_USD)).sum()),
                         "F_liq_on_own_lt_1000": int((fliq & (own < 1000)).sum()),
                         "F_any_rebuilt_with_floor": int(sum(C.any_on({**x["pts"], "F_liq": int(x["pts"].get("F_liq", 0) == 1 and float(x["own"] or 0) >= C.LIQ_FLOOR_USD)}) for x in rec))},
           "cov24_q05_q50_min": [float(np.nanpercentile(cov, 5)), float(np.nanmedian(cov)), float(np.nanmin(cov))], "rows_not_scored": int(sum(not x["scored"] for x in rec)),
           "mismatch_examples": mism, "data_errors": data.errors[:10]}
    C.log("[b]", {k: v for k, v in out.items() if k != "mismatch_examples"})
    C.save("premise_b.json", out)
    return out


# ============================================================================ bank
def part_bank() -> dict:
    from ai_trader.agent import trend_sleeves as TS

    data = C.desk_data()
    C.lake_limits(data)
    grid = C.bank_grid()
    bank, cov = {}, {}
    for s in TS.UNIVERSE_L:
        sp = C.series_points(data, s, grid, as_of=AS_OF_BANK)
        sc = float(np.mean(sp[1]["F"] != C.NA))
        cov[s] = {"scored_share": sc, "cov24_median": float(np.nanmedian(sp[1]["cov24"])) if np.isfinite(sp[1]["cov24"]).any() else None,
                  "on_share_long": float(np.mean(sp[1]["F"][sp[1]["F"] != C.NA] == C.ON)) if sc > 0 else None,
                  "on_share_short": float(np.mean(sp[-1]["F"][sp[-1]["F"] != C.NA] == C.ON)) if sc > 0 else None}
        if sc == 0:
            C.log(f"[bank] {s}: no flow")
            continue
        bank[s] = {str(sd): {k: np.asarray(v).tolist() for k, v in sp[sd].items() if k != "cov24"} for sd in (1, -1)}
        C.log(f"[bank] {s}: {cov[s]}")
    C.save("bank.json", {"grid_from": C.BANK_FROM, "grid_to": C.BANK_TO, "n_closes": int(len(grid)), "as_of": AS_OF_BANK.isoformat(), "bank": bank})
    C.save("premise_bank.json", {"coverage": cov, "symbols_in_bank": sorted(bank), "n_closes": int(len(grid))})
    return cov


# ============================================================================ a: analogue counts, nulls, power
def part_a() -> dict:
    from ai_trader.research.edge20 import later as EL

    bank = C.load("bank.json")["bank"]
    st, closed, opened = EL._stream_trades()
    trades = [t for t in closed + opened if t["entry_ms"] < CUT_MS]
    syms = st["symbols"]
    cols = defaultdict(list)
    for n, tr in enumerate(trades):
        s = tr["symbol"]
        d = st["data"][s]
        ix = C.state_idx(tr, d, CUT_MS)
        if len(ix) == 0:
            continue
        t = np.asarray(d["close_ms"], np.int64)[ix]
        m = (t >= C.BANK_FROM) & (t < AN_TO)
        if not m.any():
            continue
        ix, t = ix[m], t[m]
        cols["trade"].append(np.full(len(ix), n))
        cols["sym"].append(np.full(len(ix), syms.index(s)))
        cols["side"].append(np.full(len(ix), int(tr["side"])))
        cols["t"].append(t)
        cols["y"].append(C.r72(tr, d, ix))
    P = {k: np.concatenate(v) for k, v in cols.items()}
    lab = C.placebo_labels(bank, syms, P["sym"], P["side"], P["t"], 0)
    lab_floor = C.placebo_labels(bank, syms, P["sym"], P["side"], P["t"], 0, key="F_floor")
    fin = np.isfinite(P["y"])
    sc = lab != C.NA
    pts = {}
    for k in C.FLOW_KEYS:
        lk = C.placebo_labels(bank, syms, P["sym"], P["side"], P["t"], 0, key=k)
        pts[k] = {"on": int((lk == 1).sum()), "scored": int((lk >= 0).sum())}
    cnt = {"states": int(len(P["t"])), "trades": int(len(np.unique(P["trade"]))), "symbols": sorted({syms[i] for i in np.unique(P["sym"])}),
           "R72_finite": int(fin.sum()), "scored": int(sc.sum()), "scored_share": float(sc.mean()),
           "on": int(((lab == C.ON) & fin).sum()), "off": int(((lab == C.OFF) & fin).sum()),
           "on_floor": int(((lab_floor == C.ON) & fin).sum()), "off_floor": int(((lab_floor == C.OFF) & fin).sum()),
           "on_share_longs_shorts": [float(np.mean(lab[sc & (P["side"] > 0)] == C.ON)) if (sc & (P["side"] > 0)).any() else None,
                                     float(np.mean(lab[sc & (P["side"] < 0)] == C.ON)) if (sc & (P["side"] < 0)).any() else None],
           "states_longs_shorts": [int((P["side"] > 0).sum()), int((P["side"] < 0).sum())], "points": pts,
           "days": float((P["t"].max() - P["t"].min()) / C.DAY) if len(P["t"]) else 0.0}
    C.log("[a] analogue counts", cnt)
    # ---- nulls on the analogue (7-day blocks)
    blk = C.E20.block_ids(P["t"], C.BANK_FROM, 7)
    _, inv = np.unique(blk, return_inverse=True)
    G = int(inv.max() + 1)
    nd = int((C.BANK_TO - C.BANK_FROM) // C.DAY)
    Dk, tk = [], []
    for k in range(7, nd - 6):
        lp = C.placebo_labels(bank, syms, P["sym"], P["side"], P["t"], k)
        D_, t_ = C.contrast_t(*C.contrast_blocks(inv, lp, P["y"], G, C.ON, C.OFF))
        Dk.append(float(D_[0]))
        tk.append(float(t_[0]))
    Dk, tk = np.asarray(Dk), np.asarray(tk)
    rep = {f"repair_{B}": C.repair_t(P["t"], lab, P["y"], inv, G, B) for B in (7, 14)}
    fams = {"placebo_raw": np.r_[tk, -tk], "placebo_raw_onesided": tk, **{k: np.r_[v, -v] for k, v in rep.items()}}
    thr_an = C.lines(fams, G)
    sd_D = float(np.nanstd(Dk, ddof=1))
    n_an = cnt["on"] + cnt["off"]
    n_27 = n_an * WIN_2027_DAYS / max(cnt["days"], 1.0)
    se27 = sd_D * math.sqrt(n_an / max(n_27, 1.0))
    from scipy import stats

    lo_floor = -C.t_floor(6)
    power = {}
    for eff in (0.10, 0.20, 0.30):
        power[f"pass_at_-{eff}_floor_line"] = float(stats.norm.cdf(lo_floor + eff / se27))
        power[f"pass_at_-{eff}_analogue_widest"] = float(stats.norm.cdf(min(lo_floor, thr_an["lo"]) + eff / se27))
    out = {"counts": cnt, "blocks_7d": G, "bank_days": nd, "placebo_k": [7, nd - 7], "null_placebo_D_sd": sd_D,
           "null_placebo_D_q05_q95": [float(np.percentile(Dk, 5)), float(np.percentile(Dk, 95))], "lines_analogue": thr_an,
           "repair_shifts": {k: int(len(v)) for k, v in rep.items()}, "bare_t_rates_on_placebo": {"pass": float(np.mean(tk < -1.645)), "contra": float(np.mean(tk > 1.645)), "n": int(len(tk))},
           "projection": {"n_analogue": n_an, "n_2027_expected": n_27, "se_2027": se27, "floor_line_G6": lo_floor}, "power": power,
           "stream_symbols": syms, "n_trades_stream": len(trades)}
    C.log("[a] nulls / power", {k: v for k, v in out.items() if k not in ("counts", "stream_symbols")})
    C.save("premise_a.json", out)
    return out


# ============================================================================ assemble
def assemble() -> dict:
    pb, pa, pk = C.load("premise_b.json"), C.load("premise_a.json"), C.load("premise_bank.json")
    import importlib

    later = importlib.import_module("ai_trader.research.flowpts.later")
    try:
        later.read_mec(now=datetime(2027, 1, 2, tzinfo=UTC))
        refuses = False
    except SystemExit:
        refuses = True
    checks = {
        "stored_rows_1456": pb["n_rows"] == 1456,
        "rb1_stored_totals_as_ideation": pb["stored_totals"] == RB1_STORED,
        "rb1_point_agreement_ge_0.95": all(v >= 0.95 for v in pb["agree"].values()),
        "rb1_rebuilt_totals_within_5pct": all(abs(pb["rebuilt_totals"][k] - RB1_STORED[k]) <= 0.05 * RB1_STORED[k] for k in C.FLOW_KEYS),
        "bank_ge_18_symbols_scored_ge_0.5": sum(1 for v in pk["coverage"].values() if (v["scored_share"] or 0) >= 0.5) >= 18,
        "analogue_scored_share_ge_0.5": pa["counts"]["scored_share"] >= 0.5,
        "analogue_on_and_off_ge_100": min(pa["counts"]["on"], pa["counts"]["off"]) >= 100,
        "later_read_refuses_before_2027_09_14": refuses,
    }
    frozen = ["data/research/flowpts/bank.json"]
    rel = ["src/ai_trader/desk/challenge.py", "src/ai_trader/research/oiexh/common.py", "src/ai_trader/research/edge20/later.py",
           "data/desk/challenge/forward.jsonl"]
    out = {"id": "D-FLOWPTS-P", "checks": checks, "all_pass": all(checks.values()), "n_checks": len(checks), "n_pass": sum(checks.values()),
           "registered": {"reading": "D = mean R72(F on) - mean R72(F off) over scored 2027 window states with finite R72; t = D / CR1 se over 30-day "
                                     "state-time blocks from 2027-01-04; supports iff D < 0 and t < lo; contradicts iff D > 0 and t > hi; lo / hi = "
                                     "common.lines over the read-time families (bank placebo worlds, every whole-day shift, signed and one-sided; "
                                     "circular re-pairing B 30 / min(90, span / 4)), floored at -+t_{G-1}(0.95)",
                          "power": pa["power"]},
           "sha256_frozen": {r: C.sha_file(C.ROOT / r) for r in frozen}, "sha256": {r: C.sha_file(C.ROOT / r) for r in rel},
           "challenge_version": __import__("ai_trader.desk.challenge", fromlist=["VERSION"]).VERSION}
    C.save("premise.json", out)
    C.log("[assemble]", out["n_pass"], "/", out["n_checks"], {k: v for k, v in checks.items() if not v})
    return out


if __name__ == "__main__":
    for part in sys.argv[1:] or ["b", "bank", "a", "assemble"]:
        {"b": part_b, "bank": part_bank, "a": part_a, "assemble": assemble}[part]()
