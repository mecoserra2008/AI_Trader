"""RISKDEC exact checks: D-PRIORNET-MARGIN, D-XMARGIN-STRESS, D-MMLEV-SET (outputs data/research/riskdec/).

    G=".venv/Scripts/python.exe scripts/ops/governor.py run --mb 800 --slots light --threads 1 --name killscale --"
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.killscale.riskdec [margin stress lev]

Read only: data/research/v1ccost/er_fund.parquet, data/research/liqall outputs, config/risk.yaml and config/mm*.yaml (as LIQALL
read them), the LQ2 mmr vintages (riskin.liq.mmr_table), the instrument catalog, and the lake's Bybit 1h bars (Lake.bars at
2026-12-30). NO balance, equity, wallet, available or margin amount is read or written: D-XMARGIN-STRESS uses price moves and
config numbers only; D-MMLEV-SET reports leverage, distances and margin RATIOS only.

D-PRIORNET-MARGIN (on the 4,941 WS16 entries; gate = entry blocked iff gate input < LIVE_MIN_NET_ER 0.10):
  RB-1   D-ER-GATE-NET's arms (a engine, b measured, c measured + flat IS funding, c' HO funding) at PRIOR 0.10 / 0.092 / 0.081
         rebuilt exactly (blocked counts, blocked / passed mean R, sleeve Sharpes).
  (iii)  status quo: costs kept out of net_er_r (gate input = PRIOR_NET_R 0.10): nothing blocked.
  (ii)   explicit margin: PRIOR_NET_R = 0.15 / 0.20 (0.10 + 0.05 / 0.10) with the per-trade netting of arms b, c and c'.
  (i)    sleeve level: gate input = the one-sided lower 80 % bound (mean - 0.8416 x CR1 se over entry-day clusters) of the
         sleeve's expanding mean of x = R_fund + adj_b (net of funding and of the measured-cost change) over its trades CLOSED
         before the entry; fewer than 100 closed trades -> the configured 0.10 (passes). Arm (i-side): the same per side.
  Reported per rule: blocked share overall and by era (entry year groups), side and tier; blocked / passed mean R and R_fund;
  sleeve Sharpe (daily R on exit days, liqall.liq._rstream / sharpe) of all vs passed trades, IS and HO.
D-XMARGIN-STRESS: per spec, every UTC hour 2021-01-01 .. 2026-12-22 with open WS16 trades: the basket = up to 3 open trades in
  the direction with more open trades (ties long), earliest entered first (arm: up to 2, the live max_same_direction). Basket
  move over the next 1 / 4 / 24 h = the equal-gross mean of each position's maximum adverse excursion from the hour's close
  (lake Bybit 1h high / low). Per day the worst hour. Share of basket days beyond the config's 10 % (max_stop_distance_pct),
  quantiles, worst days, by era. Arm 'stop-aware': each position's loss is capped at its stop (filled at the stop, or at the
  bar's open when the bar opens beyond it) and the window ends at its exit. Flags only.
D-MMLEV-SET: per MM config (config/mm*.yaml, read only) and symbol, liqall.liq.mm_config_table's geometry (RB-1: 116 / 144 pairs
  liquidate first, as D-MM-LIQ): L* = the largest leverage with 1 / L* - mmr >= d_exit (the worst side's USD exit distance at
  the cap plus a lot): continuous 1 / (d_exit + mmr) and its integer floor, capped at the config leverage and the symbol's max.
  The margin it costs = L / L* (multiple of the current per-position margin; ratio only). When no L* >= 1 clears (or d_exit >=
  1 - mmr), the cap that clears at the config leverage is reported as a fraction of the current cap.
"""

from __future__ import annotations

import math
import sys
from datetime import UTC, datetime

import numpy as np
import polars as pl

from . import common as C

Z80 = 0.8416212335729143
MIN_CLOSED = 100
ERAS_GATE = {"2020": ("2020-01-01", "2021-01-01"), "2021-22": ("2021-01-01", "2023-01-01"), "2023-24": ("2023-01-01", "2025-01-01"),
             "2025-26H1": ("2025-01-01", "2026-07-01"), "HO": ("2026-07-01", "2027-01-01")}
WINDOWS_H = (1, 4, 24)
STRESS_START, STRESS_END = "2021-01-01", "2026-12-23"
LAKE_AS_OF = datetime(2026, 12, 30, tzinfo=UTC)


# ================================================================================================ D-PRIORNET-MARGIN
def gate_inputs(t: pl.DataFrame) -> dict:
    """D-ER-GATE-NET's per-trade adjustments (liqall.booknet.d_er_gate_net, recomputed here; nothing written to liqall)."""
    from ai_trader.research.pktaud import common as PC

    e, s = t["entry"].to_numpy(), t["stop"].to_numpy()
    tier = t["tier"].to_list()
    ov = t["override"].to_numpy()
    spec = np.array(t["spec"].to_list())
    seg = np.array(t["seg"].to_list())
    why = np.array(t["why"].to_list())
    side = t["side"].to_numpy()
    q = {sp: float((why[(spec == sp) & (seg == "IS")] == "stop").mean()) for sp in ("A", "B")}
    qv = np.array([q[x] for x in spec])
    eng_in, eng_out = (PC.ENGINE["maker"] + PC.ENGINE["peg_slip"]) / 1e4, (PC.ENGINE["taker"] + PC.ENGINE["slip"]) / 1e4
    r_eng = -(eng_in + eng_out) * e / (np.abs(e - s) + e * (eng_in + eng_out))
    sl = np.where(np.isfinite(ov), ov, np.array([PC.TAKER_SLIP[k] for k in tier]))
    m_in = (PC.ENGINE["maker"] + np.array([PC.PEG_SLIP[k] for k in tier])) / 1e4
    x_exp = qv * np.array([PC.STOP_MEAN[k] for k in tier]) + (1 - qv) * sl
    m_out_exp = (PC.ENGINE["taker"] + x_exp) / 1e4
    m_out_plan = (PC.ENGINE["taker"] + sl) / 1e4
    r_mea = -(m_in + m_out_exp) * e / (np.abs(e - s) + e * (m_in + m_out_plan))
    adj_b = r_mea - r_eng
    f_is = np.where(side > 0, 0.118, -0.011)
    f_ho = np.where(side > 0, 0.038, -0.002)
    return {"q": q, "adj_b": adj_b, "arms": {"a_engine": np.zeros(len(e)), "b_measured": adj_b, "c_measured_funding_IS": adj_b - f_is, "c_arm_funding_HO": adj_b - f_ho},
            "spec": spec, "seg": seg, "side": side, "tier": np.array(tier)}


def era_of(t_ms: np.ndarray) -> np.ndarray:
    out = np.full(len(t_ms), "?", dtype=object)
    for k, (a, b) in ERAS_GATE.items():
        out[(t_ms >= C.ms(a)) & (t_ms < C.ms(b))] = k
    return out


def cell(t: pl.DataFrame, blk: np.ndarray, labels: dict) -> dict:
    from ai_trader.research.liqall.liq import _rstream, sharpe

    R, Rf = t["R"].to_numpy(), t["R_fund"].to_numpy()
    spec = labels["sleeve"]
    out = {"blocked": int(blk.sum()), "share": float(blk.mean()),
           "mean_R_blocked": float(R[blk].mean()) if blk.any() else None, "mean_R_passed": float(R[~blk].mean()) if (~blk).any() else None,
           "mean_R_fund_blocked": float(Rf[blk].mean()) if blk.any() else None, "mean_R_fund_passed": float(Rf[~blk].mean()) if (~blk).any() else None}
    for k, v in labels.items():
        out[f"by_{k}"] = {str(u): {"n": int((v == u).sum()), "blocked": int((blk & (v == u)).sum()),
                                   "share": float((blk & (v == u)).sum() / max((v == u).sum(), 1))} for u in sorted(set(v.tolist()))}
    sh = {}
    for sp in ("A", "B"):
        msk = spec == sp
        sub = t.filter(pl.Series(msk))
        for sg in ("IS", "HO"):
            a = _rstream(sub, sg)
            b = _rstream(sub, sg, ~blk[msk])
            sh[f"{sp}|{sg}"] = {"sharpe_all": sharpe(a), "sharpe_passed": sharpe(b) if (~blk[msk]).any() else None}
    out["sleeve_sharpe"] = sh
    return out


def sleeve_lb80(t: pl.DataFrame, x: np.ndarray, by_side: bool = False) -> np.ndarray:
    """Per entry: the lower 80 % bound of the expanding mean of x over the same sleeve's (and side's) trades closed before it."""
    spec = np.array(t["spec"].to_list())
    side = t["side"].to_numpy()
    ent, ext = t["entry_ms"].to_numpy(), t["exit_ms"].to_numpy()
    day = ent // C.DAY_MS
    out = np.full(len(x), np.nan)
    for i in range(len(x)):
        m = (spec == spec[i]) & (ext < ent[i])
        if by_side:
            m &= side == side[i]
        n = int(m.sum())
        if n < MIN_CLOSED:
            continue
        xs = x[m]
        xb = float(xs.mean())
        g = np.bincount(C.cluster_ids(day[m]), weights=xs - xb)
        G = len(g)
        se = math.sqrt(float(np.sum(g * g)) * G / max(G - 1, 1)) / n
        out[i] = xb - Z80 * se
    return out


def rb_gate() -> dict:
    """RB-1: D-ER-GATE-NET's 12 arm cells (blocked counts, blocked / passed mean R, sleeve Sharpes) rebuilt exactly."""
    from ai_trader.research.pktaud import common as PC

    t = C.er_fund()
    gi = gate_inputs(t)
    ref = C.load_json(C.R / "liqall" / "D-ER-GATE-NET.json")
    lab_rb = {"sleeve": gi["spec"], "side": np.where(gi["side"] > 0, "long", "short"), "tier": gi["tier"], "seg": gi["seg"]}
    out, ok = {}, True
    for an, adj in gi["arms"].items():
        for P in (0.10, 0.092, 0.081):
            c = cell(t, (P + adj) < PC.LIVE_MIN_NET_ER, lab_rb)
            r = ref["cells"][f"{an}|P{P}"]
            same = (c["blocked"] == r["blocked"] and c["mean_R_blocked"] == r["mean_R_blocked"] and c["mean_R_passed"] == r["mean_R_passed"]
                    and all(c["sleeve_sharpe"][k] == r["sleeve_sharpe"][k] for k in r["sleeve_sharpe"]))
            out[f"{an}|P{P}"] = {"blocked": c["blocked"], "ref_blocked": r["blocked"], "exact": bool(same)}
            ok &= bool(same)
    return {"cells": out, "ok": bool(ok), "q_stop_share_IS": gi["q"], "ref_q": ref["q_stop_share_IS"]}


def d_priornet_margin() -> dict:
    from ai_trader.research.pktaud import common as PC

    t = C.er_fund()
    gi = gate_inputs(t)
    labels = {"sleeve": gi["spec"], "side": np.where(gi["side"] > 0, "long", "short"), "tier": gi["tier"], "seg": gi["seg"],
              "era": era_of(t["entry_ms"].to_numpy())}
    rb = rb_gate()
    res = {"id": "D-PRIORNET-MARGIN", "rb1": rb, "rules": {}}
    if not rb["ok"]:
        C.save("D-PRIORNET-MARGIN.json", res, C.OUT_RD)
        raise SystemExit("RB-1 failed: D-ER-GATE-NET's arms not reproduced")
    lim = PC.LIVE_MIN_NET_ER
    res["rules"]["iii_status_quo"] = cell(t, (0.10 + gi["arms"]["a_engine"]) < lim, labels)
    for P in (0.15, 0.20):
        for an in ("b_measured", "c_measured_funding_IS", "c_arm_funding_HO"):
            res["rules"][f"ii_P{P:.2f}|{an}"] = cell(t, (P + gi["arms"][an]) < lim, labels)
    x = t["R_fund"].to_numpy() + gi["adj_b"]
    for nm, by_side in (("i_sleeve_lb80", False), ("i_side_lb80", True)):
        lb = sleeve_lb80(t, x, by_side)
        g = np.where(np.isfinite(lb), lb, 0.10)
        c = cell(t, g < lim, labels)
        c["gate_input_quantiles"] = C.q(lb[np.isfinite(lb)], (0.05, 0.25, 0.5, 0.75, 0.95))
        c["n_default_0.10"] = int((~np.isfinite(lb)).sum())
        c["share_below_0.10_when_defined"] = float(np.mean(lb[np.isfinite(lb)] < lim))
        res["rules"][nm] = c
    res["result"] = "descriptive"
    C.save("D-PRIORNET-MARGIN.json", res, C.OUT_RD)
    return res


# ================================================================================================ D-XMARGIN-STRESS
def hourly_bars(symbols: list[str]) -> dict:
    from ai_trader.storage.lake import Lake

    lk = Lake()
    out = {}
    t0 = datetime.fromisoformat("2020-04-01").replace(tzinfo=UTC)
    for s in symbols:
        b = lk.bars(s, "1h", LAKE_AS_OF, start=t0).sort("event_ts")
        ts = b["event_ts"].dt.epoch("ms").to_numpy().astype(np.int64)
        out[s] = {"ts": ts, "o": b["open"].to_numpy().astype(float), "h": b["high"].to_numpy().astype(float), "l": b["low"].to_numpy().astype(float),
                  "c": b["close"].to_numpy().astype(float)}
        del b
    return out


def baskets(t: pl.DataFrame, hours: np.ndarray, k: int) -> list[list[int]]:
    """Per hour (bar open time h; positions open over the bar: entry <= h and exit > h + 1 h): up to k trades of the majority
    direction (ties long), earliest entered first. Returns trade indices per hour."""
    ent, ext = t["entry_ms"].to_numpy(), t["exit_ms"].to_numpy()
    side = t["side"].to_numpy()
    order = np.argsort(ent, kind="stable")
    out = []
    for h in hours:
        op = order[(ent[order] <= h) & (ext[order] > h + C.H1_MS)]
        if len(op) == 0:
            out.append([])
            continue
        nl = int((side[op] > 0).sum())
        d = 1 if nl >= len(op) - nl else -1
        out.append([int(i) for i in op[side[op] == d][:k]])
    return out


def pos_moves(bar: dict, h_ms: int, side: int, W: int, stop: float | None, exit_ms: int | None) -> tuple[float, float] | None:
    """(raw MAE, stop- and exit-aware loss) over the W bars after the bar opening at h_ms, from that bar's close."""
    ts = bar["ts"]
    j = int(np.searchsorted(ts, h_ms))
    if j >= len(ts) or ts[j] != h_ms or j + W >= len(ts):
        return None
    c0 = bar["c"][j]
    sl = slice(j + 1, j + 1 + W)
    lo, hi, op = bar["l"][sl], bar["h"][sl], bar["o"][sl]
    tsw = ts[sl]
    raw = (c0 - lo.min()) / c0 if side > 0 else (hi.max() - c0) / c0
    keep = np.ones(W, bool) if exit_ms is None else (tsw < exit_ms)
    if not keep.any():
        return float(raw), 0.0
    lo, hi, op = lo[keep], hi[keep], op[keep]
    if side > 0:
        hit = np.flatnonzero(lo <= stop)
        loss = (c0 - min(op[hit[0]], stop)) / c0 if len(hit) else (c0 - lo.min()) / c0
    else:
        hit = np.flatnonzero(hi >= stop)
        loss = (max(op[hit[0]], stop) - c0) / c0 if len(hit) else (hi.max() - c0) / c0
    return float(raw), float(loss)


def d_xmargin_stress() -> dict:
    import yaml

    t_all = C.er_fund()

    ls = yaml.safe_load((C.ROOT / "config" / "risk.yaml").read_text(encoding="utf-8"))["live_small"]
    thr = float(ls["max_stop_distance_pct"]) / 100.0
    bars = hourly_bars(sorted(set(t_all["symbol"].to_list())))
    hours = np.arange(C.ms(STRESS_START), C.ms(STRESS_END), C.H1_MS, dtype=np.int64)
    res = {"id": "D-XMARGIN-STRESS", "config": {"max_stop_distance_pct": ls["max_stop_distance_pct"], "max_open_positions": ls["max_open_positions"],
                                                "max_same_direction": ls["max_same_direction"]}, "threshold": thr, "specs": {}}
    for sp in ("A", "B"):
        t = t_all.filter(pl.col("spec") == sp)
        sym = t["symbol"].to_list()
        side = t["side"].to_numpy()
        stop = t["stop"].to_numpy()
        ext = t["exit_ms"].to_numpy()
        out_sp = {}
        for k in (3, 2):
            bk = baskets(t, hours, k)
            day_rows = {}
            missing = 0
            for hi_, h in enumerate(hours):
                if not bk[hi_]:
                    continue
                dkey = int(h // C.DAY_MS)
                vals = {}
                for W in WINDOWS_H:
                    mv = [pos_moves(bars[sym[i]], int(h), int(side[i]), W, float(stop[i]), int(ext[i])) for i in bk[hi_]]
                    if any(m is None for m in mv):
                        missing += 1
                        mv = [m for m in mv if m is not None]
                    if not mv:
                        continue
                    raw = float(np.mean([m[0] for m in mv]))
                    stp = float(np.mean([m[1] for m in mv]))
                    single = float(max(m[0] for m in mv))
                    vals[W] = (raw, stp, single, len(mv))
                cur = day_rows.setdefault(dkey, {W: [0.0, 0.0, 0.0, 0] for W in WINDOWS_H})
                for W, v in vals.items():
                    cw = cur[W]
                    cur[W] = [max(cw[0], v[0]), max(cw[1], v[1]), max(cw[2], v[2]), max(cw[3], v[3])]
            days = np.array(sorted(day_rows))
            by_w = {}
            for W in WINDOWS_H:
                raw = np.array([day_rows[d][W][0] for d in days])
                stp = np.array([day_rows[d][W][1] for d in days])
                sgl = np.array([day_rows[d][W][2] for d in days])
                npos = np.array([day_rows[d][W][3] for d in days])
                dms = days * C.DAY_MS
                eras = era_of(dms)
                row = {"days": int(len(days)), "share_raw_gt_thr": float(np.mean(raw > thr)), "share_stopaware_gt_thr": float(np.mean(stp > thr)),
                       "share_single_gt_thr": float(np.mean(sgl > thr)), "n_raw_gt_thr": int((raw > thr).sum()), "n_stopaware_gt_thr": int((stp > thr).sum()),
                       "share_raw_gt_half_thr": float(np.mean(raw > thr / 2)),
                       "raw_q": C.q(raw, (0.5, 0.9, 0.99, 0.999)), "stopaware_q": C.q(stp, (0.5, 0.9, 0.99, 0.999)),
                       "raw_max": float(raw.max()), "stopaware_max": float(stp.max()), "single_max": float(sgl.max()),
                       "worst_days_raw": [{"day": C.iso(int(dms[i]))[:10], "raw": float(raw[i]), "stopaware": float(stp[i]), "positions": int(npos[i])}
                                          for i in np.argsort(-raw)[:8]],
                       "share_days_with_3_positions": float(np.mean(npos >= 3))}
                row["by_era"] = {e: {"days": int((eras == e).sum()), "share_raw_gt_thr": float(np.mean(raw[eras == e] > thr)) if (eras == e).any() else None,
                                     "share_stopaware_gt_thr": float(np.mean(stp[eras == e] > thr)) if (eras == e).any() else None,
                                     "raw_p99": float(np.quantile(raw[eras == e], 0.99)) if (eras == e).sum() > 10 else None,
                                     "raw_max": float(raw[eras == e].max()) if (eras == e).any() else None} for e in ERAS_GATE if e != "2020"}
                by_w[f"{W}h"] = row
            out_sp[f"basket_{k}"] = {"windows": by_w, "hours_with_missing_bars": missing}
            C.log(f"[stress] spec {sp} basket {k}: " + ", ".join(f"{w}: raw>{thr:.0%} {v['share_raw_gt_thr']:.4f} stop-aware {v['share_stopaware_gt_thr']:.4f} max {v['raw_max']:.3f}"
                                                                for w, v in by_w.items()))
        res["specs"][sp] = out_sp
    w24 = res["specs"]["A"]["basket_3"]["windows"]["24h"]
    res["flags"] = {f"spec_{sp}_basket_{k}_{w}": {"raw_ever_beyond_thr": res["specs"][sp][f"basket_{k}"]["windows"][w]["n_raw_gt_thr"] > 0,
                                                    "stopaware_ever_beyond_thr": res["specs"][sp][f"basket_{k}"]["windows"][w]["n_stopaware_gt_thr"] > 0}
                    for sp in ("A", "B") for k in (3, 2) for w in ("1h", "4h", "24h")}
    res["headline_spec_A_basket3_24h"] = {k: w24[k] for k in ("share_raw_gt_thr", "share_stopaware_gt_thr", "raw_max", "stopaware_max")}
    res["result"] = "descriptive"
    C.save("D-XMARGIN-STRESS.json", res, C.OUT_RD)
    return res


# ================================================================================================ D-MMLEV-SET
def rb_mmliq() -> dict:
    """RB-1: liqall.liq.mm_config_table reproduces D-MM-LIQ's liquidation-first counts (116 / 144 pairs of the 10x / 20x configs)."""
    from ai_trader.research.liqall import common as LC
    from ai_trader.research.liqall import liq as LQ

    tab = LQ.mm_config_table(LC.mmr_rows(), LQ._catalog())
    ref = C.load_json(C.R / "liqall" / "D-MM-LIQ.json")["configs"]
    rb = {k: {"n_liq_first": v["n_liq_first"], "ref": ref[k]["n_liq_first"], "n_ok": v["n_ok"], "ref_n_ok": ref[k]["n_ok"]} for k, v in tab.items() if k in ref}
    hi_cfg = [k for k, v in tab.items() if v["leverage"] >= 10]
    tot = (sum(tab[k]["n_liq_first"] for k in hi_cfg), sum(tab[k]["n_ok"] for k in hi_cfg))
    ok = all(v["n_liq_first"] == v["ref"] and v["n_ok"] == v["ref_n_ok"] for v in rb.values()) and tot == (116, 144) and set(ref) <= set(tab)
    return {"per_config": rb, "pairs_liq_first_10x_20x": list(tot), "ok": bool(ok), "table": tab}


def d_mmlev_set() -> dict:
    rbm = rb_mmliq()
    tab = rbm.pop("table")
    res = {"id": "D-MMLEV-SET", "rb1": rbm, "configs": {}}
    if not rbm["ok"]:
        C.save("D-MMLEV-SET.json", res, C.OUT_RD)
        raise SystemExit("RB-1 failed: D-MM-LIQ's 116 / 144 not reproduced")
    for name, v in tab.items():
        L_cfg = float(v["leverage"])
        rows = []
        for r in v["rows"]:
            if not r.get("ok"):
                rows.append({"symbol": r["symbol"], "ok": False})
                continue
            d, mmr, L = r["d_exit_worst"], r["mmr"], r["L"]
            if d is None:
                rows.append({"symbol": r["symbol"], "ok": False, "why": "no side allowed"})
                continue
            lstar_c = 1.0 / (d + mmr)
            lstar_i = math.floor(lstar_c + 1e-12)
            lstar = min(lstar_i, L)
            row = {"symbol": r["symbol"], "ok": True, "L_now": L, "mmr": mmr, "d_exit": d, "d_liq_now": r["d_liq"], "liq_first_now": r["liq_first"],
                   "L_star_continuous": lstar_c, "L_star_int": lstar_i, "L_star": lstar if lstar >= 1 else None,
                   "margin_multiple": (L / lstar) if lstar >= 1 else None, "clears_at_1x": bool(1.0 - mmr >= d)}
            if lstar < 1:
                sides = [s for s in r["sides"].values() if s]
                cap = max(s["cap_plus_lot"] for s in sides) - r["lot_usd"]
                lim = d * max(s["cap_plus_lot"] for s in sides)
                cap_star = lim / (1.0 / L - mmr) - r["lot_usd"]
                row["cap_fraction_to_clear_at_L_now"] = (cap_star / cap) if cap > 0 else None
            rows.append(row)
        ok = [x for x in rows if x.get("ok")]
        ls = [x["L_star"] for x in ok if x["L_star"] is not None]
        res["configs"][name] = {"leverage": L_cfg, "n_symbols": len(rows), "n_liq_first_now": sum(x["liq_first_now"] for x in ok),
                                "single_leverage_clearing_all": (min(ls) if len(ls) == len(ok) else None),
                                "L_star_q": C.q(ls, (0.0, 0.5, 1.0)) if ls else None,
                                "n_no_leverage_clears": sum(1 for x in ok if x["L_star"] is None),
                                "margin_multiple_median": float(np.median([x["margin_multiple"] for x in ok if x["margin_multiple"]])) if ls else None,
                                "margin_multiple_at_single_L": (L_cfg / min(ls)) if len(ls) == len(ok) and ls else None,
                                "rows": rows}
    res["result"] = "descriptive"
    C.save("D-MMLEV-SET.json", res, C.OUT_RD)
    return res



# ================================================================================================ post hoc (not registered)
def posthoc_entry_loss() -> dict:
    """POST HOC arm of D-XMARGIN-STRESS (added after its run; no verdict rests on it): the basket's stop-aware loss measured from
    each position's ENTRY price (the live sizing basis) rather than from the hour's close, over the next 1 / 4 / 24 h, for all
    trades and for the live-eligible ones only (stop distance <= max_stop_distance_pct). A loss beyond the stop needs a gap."""
    import yaml

    t_all = C.er_fund()
    ls = yaml.safe_load((C.ROOT / "config" / "risk.yaml").read_text(encoding="utf-8"))["live_small"]
    thr = float(ls["max_stop_distance_pct"]) / 100.0
    bars = hourly_bars(sorted(set(t_all["symbol"].to_list())))
    hours = np.arange(C.ms(STRESS_START), C.ms(STRESS_END), C.H1_MS, dtype=np.int64)
    res = {"id": "D-XMARGIN-STRESS posthoc_entry_loss", "post_hoc": True, "threshold": thr, "specs": {}}
    for sp in ("A", "B"):
        for subset in ("all", "live_eligible"):
            t = t_all.filter(pl.col("spec") == sp)
            if subset == "live_eligible":
                t = t.filter(((pl.col("entry") - pl.col("stop")).abs() / pl.col("entry")) <= thr)
            sym, side, stop, ext, ent_px = t["symbol"].to_list(), t["side"].to_numpy(), t["stop"].to_numpy(), t["exit_ms"].to_numpy(), t["entry"].to_numpy()
            bk = baskets(t, hours, 3)
            worst = {W: {} for W in WINDOWS_H}
            for hi_, h in enumerate(hours):
                if not bk[hi_]:
                    continue
                dkey = int(h // C.DAY_MS)
                for W in WINDOWS_H:
                    ls_ = []
                    for i in bk[hi_]:
                        b = bars[sym[i]]
                        j = int(np.searchsorted(b["ts"], int(h)))
                        if j >= len(b["ts"]) or b["ts"][j] != h or j + W >= len(b["ts"]):
                            continue
                        sl = slice(j + 1, j + 1 + W)
                        keep = b["ts"][sl] < ext[i]
                        if not keep.any():
                            ls_.append(0.0)
                            continue
                        lo, hi, op = b["l"][sl][keep], b["h"][sl][keep], b["o"][sl][keep]
                        e0 = ent_px[i]
                        if side[i] > 0:
                            hit = np.flatnonzero(lo <= stop[i])
                            worst_px = min(op[hit[0]], stop[i]) if len(hit) else lo.min()
                            ls_.append(max(0.0, (e0 - worst_px) / e0))
                        else:
                            hit = np.flatnonzero(hi >= stop[i])
                            worst_px = max(op[hit[0]], stop[i]) if len(hit) else hi.max()
                            ls_.append(max(0.0, (worst_px - e0) / e0))
                    if ls_:
                        worst[W][dkey] = max(worst[W].get(dkey, 0.0), float(np.mean(ls_)))
            out = {}
            for W in WINDOWS_H:
                v = np.array(list(worst[W].values()))
                out[f"{W}h"] = {"days": len(v), "share_gt_thr": float(np.mean(v > thr)) if len(v) else None, "n_gt_thr": int((v > thr).sum()),
                                "q": C.q(v, (0.5, 0.9, 0.99)) if len(v) else None, "max": float(v.max()) if len(v) else None}
            res["specs"][f"{sp}|{subset}"] = out
            C.log(f"[posthoc] {sp} {subset}: " + ", ".join(f"{w}: >{thr:.0%} {o['share_gt_thr']:.4f} max {o['max']:.3f}" for w, o in out.items()))
    C.save("D-XMARGIN-STRESS_posthoc_entry_loss.json", res, C.OUT_RD)
    return res


if __name__ == "__main__":
    for a in sys.argv[1:] or ("margin", "stress", "lev"):
        r = {"margin": d_priornet_margin, "stress": d_xmargin_stress, "lev": d_mmlev_set, "posthoc": posthoc_entry_loss}[a]()
        C.log(a, r.get("result"))
