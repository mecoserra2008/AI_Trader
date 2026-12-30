"""BOOKNET D-V1CP-RISKLIM (block LIQALL-BOOKNET, registered 6cbc6c6): the live and paper risk limits applied to the trend
sleeves.

    G=".venv/Scripts/python.exe scripts/ops/governor.py run --mb 1000 --slots light --threads 1 --name liqall --"
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.liqall.risklim

A Python port of the at-risk checks that bear on trend entries (crates/at-risk/src/live.rs decide_live, intent.rs decide),
first checked against the journaled reason codes (RB), then a sequential replay of three WS16 streams through each limit
set. Paper sizing is normalised to equity 1 (no amount); live sizing uses the configured USD limits (config numbers, not
account amounts). No balance, equity, available or margin amount is read into an output.
"""

from __future__ import annotations

import math
import re
import sys
from collections import Counter, defaultdict

import numpy as np
import polars as pl

from . import common as C

V1CP_COINS = ("BTCUSDT", "ETHUSDT", "SOLUSDT", "ZECUSDT", "XRPUSDT", "HYPEUSDT")
FEES = {"maker": 2.0, "taker": 5.5, "slip": 2.0, "peg": 1.3}


def _num(txt: str | None, pat: str) -> float | None:
    if not txt:
        return None
    m = re.search(pat, txt)
    return float(m.group(1)) if m else None


def _round_up(x: float, step: float) -> float:
    return math.ceil(x / step - 1e-9) * step


def _round_down(x: float, step: float) -> float:
    return math.floor(x / step + 1e-9) * step


def catalog() -> dict:
    from .liq import _catalog

    return _catalog()


# ================================================================================================ the port
def live_size(e: float, s: float, tier: str, cfg: dict, rule: dict | None) -> dict:
    """decide_live's size block: qty, min-lot fallback, the max-loss and min-lot checks (reasons), notional, worst case."""
    tiers = {t["name"]: t for t in cfg["tiers"]}
    tcfg = tiers[tier]
    cap = float(tcfg["notional_cap_usd"])
    ebps = FEES["maker"] + float(cfg["entry"]["slip_bps"])
    unit = abs(e - s) + e * ebps / 1e4 + s * (FEES["taker"] + FEES["slip"]) / 1e4
    worst_unit = abs(e - s) + e * ebps / 1e4 + s * (FEES["taker"] + float(tcfg["stop_slip_bps"])) / 1e4
    step = (rule or {}).get("qtyStep") or 0.0
    mnot = (rule or {}).get("minNotional") or 0.0
    reasons, resized = [], False
    q_risk = float(cfg["risk_to_stop_usd"]) / unit
    qty = min(q_risk, cap / e)
    resized = cap / e < q_risk
    if step > 0:
        qty = _round_down(qty, step)
    min_lot_used = False
    if not (qty >= step and qty > 0 and qty * e >= mnot):
        min_lot = _round_up(max(step, mnot / e), step) if step > 0 else mnot / e
        ml = min_lot * worst_unit
        if ml > float(cfg["max_loss_per_trade_usd"]) or min_lot * e > cap:
            return {"reasons": ["min_lot_over_max_loss"], "qty": 0.0, "notional": 0.0, "worst": 0.0, "risk_usd": 0.0, "resized": False, "min_lot_used": False}
        qty, min_lot_used = min_lot, True
    worst = qty * worst_unit
    if worst > float(cfg["max_loss_per_trade_usd"]) + 1e-9:
        reasons.append("max_loss_per_trade")
    return {"reasons": reasons, "qty": qty, "notional": qty * e, "worst": worst, "risk_usd": qty * unit, "resized": bool(resized), "min_lot_used": min_lot_used}


def rb_live(rows: list[dict], cfg: dict, cat: dict) -> dict:
    """Ported reason codes vs the journaled ones on the live mainnet decisions (inputs from the journaled decision)."""
    agree = defaultdict(lambda: [0, 0])          # code -> [agree, evaluated]
    mism = []
    learning = 0
    for x in rows:
        d = x["d"]
        jr = set(d.get("rejections") or [])
        det = d.get("details") or {}
        it = d.get("_intent") or {}
        port = {}
        if d.get("stop_pct") is not None:
            port["stop_too_far"] = d["stop_pct"] > float(cfg["max_stop_distance_pct"])
        if d.get("stop_sigma") is not None:
            cap = _num(det.get("stop_beyond_max_sigma"), r"max ([0-9.]+)") or 4.0
            port["stop_beyond_max_sigma"] = d["stop_sigma"] > cap
            port["stop_inside_min_sigma"] = d["stop_sigma"] < 0.5
        if d.get("net_er_r") is not None and ("min_lot_over_max_loss" not in jr):
            thr = _num(det.get("net_er_below_min"), r"min (-?[0-9.]+)")
            thr = float(cfg["min_net_expected_r"]) if thr is None else thr
            port["net_er_below_min"] = d["net_er_r"] < thr
        if d.get("open_after"):
            port["max_open_positions"] = d["open_after"] - 1 >= int(cfg["max_open_positions"])
            port["max_same_direction"] = d["same_direction_after"] - 1 >= int(cfg["max_same_direction"])
        if d.get("max_loss_usd") is not None and d.get("qty"):
            port["max_loss_per_trade"] = d["max_loss_usd"] > float(cfg["max_loss_per_trade_usd"]) + 1e-9
        if d.get("gross_after_usd") is not None and d.get("qty"):
            port["max_gross_notional"] = d["gross_after_usd"] > float(cfg["max_gross_notional_usd"]) + 1e-9
        if d.get("day_pnl_usd") is not None:
            port["daily_loss_stop"] = d["day_pnl_usd"] <= -float(cfg["daily_loss_stop_usd"])
        et = (d.get("_row") or {}).get("entries_today")
        if et is not None:
            port["max_entries_per_day"] = et >= int(cfg["max_entries_per_day"])
        if d.get("entry") and d.get("stop") and d.get("tier"):
            sz = live_size(float(d["entry"]), float(d["stop"]), d["tier"], cfg, cat.get(d.get("symbol")))
            port["min_lot_over_max_loss"] = "min_lot_over_max_loss" in sz["reasons"]
        for code, v in port.items():
            ok = v == (code in jr)
            agree[code][1] += 1
            agree[code][0] += int(ok)
            if not ok:
                if code == "net_er_below_min" and v and d["net_er_r"] >= float(cfg.get("learning_min_net_expected_r", -0.15)):
                    learning += 1
                    agree[code][0] += 1          # the manual-approval learning gate (-0.15) was in force: not a port error
                    continue
                mism.append({"intent_id": d.get("intent_id"), "code": code, "port": v, "journaled": code in jr})
    return {"agreement": {k: {"agree": a, "n": n, "rate": a / n if n else None, "journaled_occurrences": sum(1 for x in rows if k in (x["d"].get("rejections") or []))}
                          for k, (a, n) in sorted(agree.items())},
            "learning_gate_accepts": learning, "mismatches": mism[:20],
            "not_reproducible": ["duplicate_symbol (open symbols not journaled)", "daily_loss_budget (open worst cases not journaled)",
                                 "correlated_hedge (open P&L not journaled)", "insufficient_margin (needs the available amount: never read)"]}


def rb_replay(rows: list[dict], rk: dict) -> dict:
    agree = defaultdict(lambda: [0, 0])
    mism = []
    for x in rows:
        d = x["d"]
        if d.get("side") not in ("long", "short"):
            continue
        jr = set(d.get("rejections") or [])
        det = d.get("details") or {}
        pf = d.get("portfolio") or {}
        port = {}
        if d.get("stop_pct") is not None:
            port["stop_too_far"] = d["stop_pct"] > float(rk["max_stop_distance_pct"])
        if d.get("stop_sigma") is not None:
            cap = _num(det.get("stop_beyond_max_sigma"), r"max ([0-9.]+)") or 4.0
            port["stop_beyond_max_sigma"] = d["stop_sigma"] > cap
        if d.get("net_er_r") is not None:
            thr = _num(det.get("net_er_below_min"), r"min (-?[0-9.]+)")
            port["net_er_below_min"] = d["net_er_r"] < (0.1 if thr is None else thr)
        if pf:
            # the journaled portfolio is the state AFTER the decision: an accepted open already counts itself
            own = 1 if (d.get("decision") == "accept" and d.get("action") == "open") else 0
            port["max_open_positions"] = int(pf.get("open_positions") or 0) - own >= int(rk["max_open_positions"])
            capc = _num(det.get("max_positions_per_cluster"), r"max ([0-9]+)") or 1.0    # the cap was 1 until 2026-12-27
            port["max_positions_per_cluster"] = int((pf.get("family_counts") or {}).get(d.get("cluster"), 0)) - own >= capc
        for code, v in port.items():
            ok = v == (code in jr)
            agree[code][1] += 1
            agree[code][0] += int(ok)
            if not ok:
                mism.append({"intent_id": d.get("intent_id"), "code": code, "port": v, "journaled": code in jr, "run": d.get("run")})
    return {"agreement": {k: {"agree": a, "n": n, "rate": a / n if n else None, "journaled_occurrences": sum(1 for x in rows if k in (x["d"].get("rejections") or []))}
                          for k, (a, n) in sorted(agree.items())},
            "mismatches": mism[:20], "n_mismatch": len(mism),
            "not_reproducible": ["duplicate_symbol (open symbols not journaled)", "below_min_qty / below_min_notional (need the replay equity)",
                                 "daily_loss_limit, max_gross_exposure, max_new_trades_per_day (account state not journaled; 0 occurrences)"]}


# ================================================================================================ the replay
def daily_marks(symbols) -> dict:
    """symbol -> {UTC day: last 1d close} (Lake.read_asof; the mark of a position at a candidate's time is the previous
    day's close, an approximation used only for the correlated-hedge 'losing' test)."""
    from ai_trader.research.pktaud import common as PC
    from ai_trader.storage.lake import Lake

    b = Lake().read_asof("bars", PC.AS_OF, filters={"venue": "bybit", "price_type": "last", "freq": "1d"}).select("symbol", "event_ts", "close")
    b = b.filter(pl.col("symbol").is_in(list(symbols))).with_columns((pl.col("event_ts").dt.epoch("ms") // C.DAY).alias("d0"))
    out = defaultdict(dict)
    for s, d0, c in b.select("symbol", "d0", "close").iter_rows():
        out[s][int(d0)] = float(c)
    return out


def simulate(t: pl.DataFrame, mode: str, cfg_live: dict, rk: dict, cat: dict, marks: dict) -> dict:
    """Sequential book over one stream. Returns per-trade outcome: accepted / blocked (first failing check, all failing)."""
    rows = sorted(t.iter_rows(named=True), key=lambda r: (r["entry_ms"], r["rank"] if r["rank"] is not None else 999, r["symbol"]))
    events = []
    for k, r in enumerate(rows):
        events.append((r["entry_ms"], 1, k))
        events.append((r["exit_ms"], 0, k))
    events.sort()
    open_ = {}
    realised = defaultdict(float)
    entries = defaultdict(int)
    out = [None] * len(rows)
    paper_budget = float(rk["risk_per_trade_pct"]) / 100 / (float(rk["max_positions_per_cluster"]) if rk.get("cluster_risk_split") else 1.0)
    for ts, kind, k in events:
        r = rows[k]
        day = ts // C.DAY
        if kind == 0:
            if k in open_:
                p = open_.pop(k)
                realised[day] += p["pnl"]
            continue
        e, s, side, sym = float(r["entry"]), float(r["stop"]), int(r["side"]), r["symbol"]
        d_stop = abs(e - s) / e
        reasons = []
        if mode == "live":
            if any(p["symbol"] == sym for p in open_.values()):
                reasons.append("duplicate_symbol")
            if entries[day] >= int(cfg_live["max_entries_per_day"]):
                reasons.append("max_entries_per_day")
            if realised[day] <= -float(cfg_live["daily_loss_stop_usd"]):
                reasons.append("daily_loss_stop")
            if len(open_) >= int(cfg_live["max_open_positions"]):
                reasons.append("max_open_positions")
            if sum(1 for p in open_.values() if p["side"] == side) >= int(cfg_live["max_same_direction"]):
                reasons.append("max_same_direction")
            for p in open_.values():
                if p["side"] != side:
                    m = marks.get(p["symbol"], {}).get(int(day) - 1)
                    if m is not None and (m - p["entry"]) * p["side"] < 0:
                        reasons.append("correlated_hedge")
                        break
            if d_stop * 100 > float(cfg_live["max_stop_distance_pct"]):
                reasons.append("stop_too_far")
            # sigma cap: trend stops sit at min(4.0, 0.99 x cap) sigma by construction (never binds); net E[R] 0.10 >= 0.10
            sz = live_size(e, s, r["tier"], cfg_live, cat.get(sym))
            reasons += sz["reasons"]
            if "min_lot_over_max_loss" not in sz["reasons"]:
                open_worst = sum(p["worst"] for p in open_.values())
                if realised[day] - open_worst - sz["worst"] < -float(cfg_live["daily_loss_stop_usd"]):
                    reasons.append("daily_loss_budget")
                if sum(p["notional"] for p in open_.values()) + sz["notional"] > float(cfg_live["max_gross_notional_usd"]) + 1e-9:
                    reasons.append("max_gross_notional")
            if not reasons:
                den = abs(e - s) + e * 10.8e-4
                scale = sz["qty"] * den / float(cfg_live["risk_to_stop_usd"])
                open_[k] = {"symbol": sym, "side": side, "entry": e, "worst": sz["worst"], "notional": sz["notional"], "pnl": float(r["R"]) * sz["qty"] * den}
                entries[day] += 1
                out[k] = {"accepted": True, "scale": scale, "resized": sz["resized"], "min_lot": sz["min_lot_used"]}
            else:
                out[k] = {"accepted": False, "first": reasons[0], "all": reasons}
        else:
            if realised[day] <= -float(rk["daily_loss_limit_pct"]) / 100:
                reasons.append("daily_loss_limit")
            if entries[day] >= int(rk["max_new_trades_per_day"]):
                reasons.append("max_new_trades_per_day")
            if len(open_) >= int(rk["max_open_positions"]):
                reasons.append("max_open_positions")
            if any(p["symbol"] == sym for p in open_.values()):
                reasons.append("duplicate_symbol")
            if len(open_) >= int(rk["max_positions_per_cluster"]):      # one family 'trend' for every trend entry
                reasons.append("max_positions_per_cluster")
            if d_stop * 100 > float(rk["max_stop_distance_pct"]):
                reasons.append("stop_too_far")
            den = abs(e - s) + e * 10.8e-4
            notional = paper_budget * e / den
            if sum(p["notional"] for p in open_.values()) + notional > float(rk["max_gross_exposure_x"]):
                reasons.append("max_gross_exposure")
            if not reasons:
                open_[k] = {"symbol": sym, "side": side, "entry": e, "worst": paper_budget, "notional": notional, "pnl": float(r["R"]) * paper_budget}
                entries[day] += 1
                out[k] = {"accepted": True, "scale": 1.0, "resized": False, "min_lot": False}
            else:
                out[k] = {"accepted": False, "first": reasons[0], "all": reasons}
    return {"rows": rows, "out": out}


def _summ(sim: dict) -> dict:
    from .liq import sharpe

    rows, out = sim["rows"], sim["out"]
    n = len(rows)
    acc = [o["accepted"] for o in out]
    R = np.array([r["R"] for r in rows])
    Rf = np.array([r["R_fund"] for r in rows])
    first = Counter(o["first"] for o in out if not o["accepted"])
    allr = Counter(c for o in out if not o["accepted"] for c in set(o["all"]))
    res = {"n": n, "accepted": int(sum(acc)), "blocked": int(n - sum(acc)), "blocked_share": (n - sum(acc)) / n if n else None,
           "blocked_first": dict(first.most_common()), "blocked_any": dict(allr.most_common()),
           "mean_R_blocked_by_first": {k: float(np.mean([r["R"] for r, o in zip(rows, out, strict=True) if not o["accepted"] and o["first"] == k])) for k in first},
           "mean_R_all": float(R.mean()), "mean_R_accepted": float(R[np.array(acc)].mean()) if any(acc) else None,
           "mean_R_fund_accepted": float(Rf[np.array(acc)].mean()) if any(acc) else None,
           "mean_R_blocked": float(R[~np.array(acc)].mean()) if not all(acc) else None,
           "min_lot_rejects_by_symbol": dict(Counter(r["symbol"] for r, o in zip(rows, out, strict=True) if not o["accepted"] and "min_lot_over_max_loss" in o["all"]).most_common()),
           "stop_too_far_by_symbol": dict(Counter(r["symbol"] for r, o in zip(rows, out, strict=True) if not o["accepted"] and "stop_too_far" in o["all"]).most_common(8)),
           "resized": sum(1 for o in out if o["accepted"] and o["resized"]), "min_lot_used": sum(1 for o in out if o["accepted"] and o["min_lot"]),
           "realised_risk_share_mean_accepted": float(np.mean([o["scale"] for o in out if o["accepted"]])) if any(acc) else None}
    sh = {}
    for seg in ("IS", "HO"):
        lo, hi = None, None
        ex = np.array([r["exit_ms"] for r in rows]) // C.DAY
        segm = np.array([r["seg"] == seg for r in rows])
        if not segm.any():
            continue
        lo, hi = int(ex.min()), int(ex.max())
        if seg == "IS":
            hi = min(hi, C.CUT_MS // C.DAY - 1)
        else:
            lo = max(lo, C.CUT_MS // C.DAY)
        a = np.zeros(hi - lo + 1)
        b = np.zeros(hi - lo + 1)
        for r, o, dd in zip(rows, out, ex, strict=True):
            if lo <= dd <= hi:
                a[dd - lo] += r["R"]
                if o["accepted"]:
                    b[dd - lo] += r["R"] * o["scale"]
        sh[seg] = {"n": int(segm.sum()), "blocked": int(sum(1 for o, m in zip(out, segm, strict=True) if m and not o["accepted"])),
                   "sharpe_all": sharpe(a), "sharpe_limited": sharpe(b), "sharpe_change": sharpe(b) - sharpe(a)}
    res["segments"] = sh
    return res


def book_effect(sim: dict) -> dict:
    """The v1c' replica with the six-coin spec A trades the live limits blocked removed (exit-day drag, first order)."""
    from .booknet import SEGS, books3, seg_metrics, trade_drag

    BK = books3()
    bk = BK["v1cp"]
    rows, out = sim["rows"], sim["out"]
    t = pl.DataFrame([{"symbol": r["symbol"], "exit_ms": r["exit_ms"], "entry_ms": r["entry_ms"]} for r in rows])
    dR = np.array([0.0 if o["accepted"] else -r["R"] for r, o in zip(rows, out, strict=True)]) + \
        np.array([r["R"] * (o["scale"] - 1.0) if o["accepted"] else 0.0 for r, o in zip(rows, out, strict=True)])
    d = trade_drag(bk, t, dR, "exit")
    book = bk["book"]
    net = book + d.reindex(book.index).fillna(0.0)
    return {sg: {"official": seg_metrics(book, *lohi), "limited": seg_metrics(net, *lohi)} for sg, lohi in SEGS.items()} | {"missing_slots": bk.get("missing_slots")}


def d_v1cp_risklim() -> dict:
    from .liq import journal_decisions

    rk = C.risk_cfg()
    cfg_live = rk["live_small"]
    cat = catalog()
    J = journal_decisions()
    rbl = rb_live([x for x in J if x["source"] == "live"], cfg_live, cat)
    rbr = rb_replay([x for x in J if x["source"] == "replay"], rk)
    rb_ok = all((v["rate"] or 0) >= 0.99 for v in list(rbl["agreement"].values()) + list(rbr["agreement"].values()) if v["journaled_occurrences"] >= 1)
    t = pl.read_parquet(C.R / "v1ccost" / "er_fund.parquet")
    streams = {"A_L": t.filter(pl.col("spec") == "A"), "B_L": t.filter(pl.col("spec") == "B"),
               "A_v1cp": t.filter((pl.col("spec") == "A") & pl.col("symbol").is_in(list(V1CP_COINS)))}
    marks = daily_marks(set(t["symbol"].unique().to_list()))
    res = {"id": "D-V1CP-RISKLIM", "rb_live": rbl, "rb_replay": rbr, "rb_ok": bool(rb_ok), "streams": {},
           "v1cp_coins_present": sorted(set(streams["A_v1cp"]["symbol"].unique().to_list())), "sigma_cap_note":
           "trend stops are placed at min(4.0, 0.99 x applied cap) sigma (trend_sleeves.stop_k), so the sigma cap never binds a trend entry (0 by construction)"}
    sims = {}
    for nm, s in streams.items():
        for mode in ("live", "paper"):
            sim = simulate(s, mode, cfg_live, rk, cat, marks)
            sims[(nm, mode)] = sim
            res["streams"][f"{nm}|{mode}"] = _summ(sim)
    try:
        res["v1cp_book_live_limits"] = book_effect(sims[("A_v1cp", "live")])
        res["v1cp_book_paper_limits"] = book_effect(sims[("A_v1cp", "paper")])
    except Exception as e:                       # reported, never silently dropped
        res["v1cp_book_error"] = f"{type(e).__name__}: {str(e)[:200]}"
    p = res["streams"]["A_L|live"]
    worst = max(max(v["blocked_first"].values(), default=0) / v["n"] for k, v in res["streams"].items() if k.endswith("|live"))
    res.update(result="descriptive" if rb_ok else "gap", rate=p["blocked_share"],
               rate_text=f"{p['blocked']} / {p['n']} spec A (universe L) entries blocked by the live limits (first reasons {p['blocked_first']}); paper {res['streams']['A_L|paper']['blocked']} / {res['streams']['A_L|paper']['n']}",
               max_single_limit_share_live=worst, fix_class="user-decision" if worst > 0.05 else None)
    C.save("D-V1CP-RISKLIM.json", res)
    return res


def main(argv: list[str]) -> None:
    r = d_v1cp_risklim()
    C.log("D-V1CP-RISKLIM", r.get("result"), r.get("rate_text"))


if __name__ == "__main__":
    main(sys.argv[1:])
