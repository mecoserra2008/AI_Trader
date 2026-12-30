"""D-LIQ-STOP (RISKIN, registered with block KILLMON): can a live stop sit beyond the position's liquidation price?

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.riskin.liq      # -> data/research/riskin/D-LIQ-STOP.json

Read-only on data/live/state.json, data/live/done/*.json, data/journal/live/*/snapshot.jsonl, config/risk.yaml and the LQ2
builder's per-symbol lowest-tier maintenance margin rates on disk (data/research/lqfollow/inputs/lq2_site_mmr.json; TSLAUSDT
from the D-LQPX-MMR proxy 0.5 / max leverage). Never calls the exchange, never touches a live file or process.

Per filled live trade: leverage L = min(live_small.leverage, the symbol's lowest-tier max leverage); isolated-margin
liquidation (Bybit USDT perpetual, no extra margin) long E (1 - 1/L + mmr), short E (1 + 1/L - mmr); bankruptcy E (1 -+ 1/L);
arm: mmr + the taker fee (5.5 bp) as the closing-fee allowance. Distances in % of entry; gap = liquidation distance - stop
distance (> 0: the stop triggers first, both on the mark price); slip flag: gap < the tier's stop_slip_bps.
Cross margin (account-level, UTA): from the first live snapshot after the fill, the adverse move x* that takes account
equity down to the USDT maintenance margin with every bot position moving against itself together (arm: foreign positions
too), reported only as a bucket of x* / stop distance. No balance, equity, available or margin AMOUNT is written anywhere.
"""

from __future__ import annotations

import glob
import json
import math
from datetime import UTC, datetime
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "data" / "research" / "riskin"
MMR_FILE = ROOT / "data" / "research" / "lqfollow" / "inputs" / "lq2_site_mmr.json"
LQPX_FILE = ROOT / "data" / "research" / "tfrisk" / "D-LQPX-MMR.json"
TAKER = 5.5e-4
BUCKETS = ((1.0, "<1x stop"), (2.0, "1-2x stop"), (5.0, "2-5x stop"), (20.0, "5-20x stop"), (math.inf, ">=20x stop"))


def guard(p: Path) -> Path:
    p = Path(p).resolve()
    if OUT.resolve() not in p.parents:
        raise PermissionError(f"RISKIN refuses to write {p}")
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def liq_prices(side: str, entry: float, lev: float, mmr: float) -> dict:
    s = 1.0 if side == "long" else -1.0
    liq = entry * (1 - s / lev + s * mmr)
    bank = entry * (1 - s / lev)
    return {"liq": liq, "bankrupt": bank, "liq_dist_pct": abs(liq - entry) / entry * 100, "bankrupt_dist_pct": abs(bank - entry) / entry * 100}


def mmr_table() -> dict:
    """symbol -> list of (as_of_ms, mmr, max_lev, source) from every LQ2 site vintage; TSLAUSDT from the D-LQPX-MMR proxy."""
    d = json.loads(MMR_FILE.read_text(encoding="utf-8"))
    out: dict[str, list] = {}
    for site, v in d.items():
        for s, r in v["symbols"].items():
            out.setdefault(s, []).append((int(v["as_of"]), float(r["mmr"]), float(r["max_lev"]), f"lq2 {site}"))
    px = json.loads(LQPX_FILE.read_text(encoding="utf-8"))
    for c in px.get("cells_table", []):
        if c["symbol"] not in out and c.get("max_leverage"):
            out.setdefault(c["symbol"], []).append((0, 0.5 / float(c["max_leverage"]), float(c["max_leverage"]), "D-LQPX-MMR proxy 0.5 / max leverage"))
    return {k: sorted(set(v)) for k, v in out.items()}


def pick_mmr(rows: list, t_ms: int) -> tuple:
    before = [r for r in rows if r[0] <= t_ms]
    return before[-1] if before else rows[0]


def bucket(ratio: float) -> str:
    for hi, lab in BUCKETS:
        if ratio < hi:
            return lab
    return BUCKETS[-1][1]


def snapshots() -> list[dict]:
    rows = []
    for f in sorted(glob.glob(str(ROOT / "data" / "journal" / "live" / "*" / "snapshot.jsonl"))):
        for line in Path(f).read_text(encoding="utf-8").splitlines():
            if line.strip():
                rows.append(json.loads(line))
    rows.sort(key=lambda r: r["ts"])
    return rows


def cross_bucket(tr: dict, snaps: list[dict], stop_pct: float) -> dict:
    """x* / stop distance bucket at the first snapshot after the fill that lists the trade as open (amounts never kept)."""
    t0 = tr.get("first_fill_ms") or tr.get("entry_done_ms") or tr.get("submitted_ms")
    for s in snaps:
        ts = int(datetime.fromisoformat(s["ts"].replace("Z", "+00:00")).timestamp() * 1000)
        if ts < (t0 or 0):
            continue
        bots = [b for b in s.get("bot_trades") or [] if b.get("status") == "open" and (b.get("filled_qty") or 0) > 0]
        if not any(b.get("id") == tr["id"] for b in bots):
            continue
        try:
            eq = float(s["equity"])
            mm = float((s.get("usdt") or {}).get("totalPositionMM") or 0.0)
        except (TypeError, ValueError):
            return {"bucket": None, "reason": "snapshot without equity / MM"}
        g_bot = sum(abs(float(b["filled_qty"])) * float(b["avg_entry"]) for b in bots)
        g_for = sum(abs(float(p.get("size") or 0)) * float(p.get("mark") or p.get("avg_price") or 0) for p in s.get("foreign_positions") or [])
        if g_bot <= 0:
            return {"bucket": None, "reason": "no bot notional"}
        x_bot = (eq - mm) / g_bot * 100
        x_all = (eq - mm) / (g_bot + g_for) * 100 if g_bot + g_for > 0 else x_bot
        return {"snapshot_lag_min": round((ts - (t0 or ts)) / 60000, 1), "bucket_bot_positions": bucket(x_bot / stop_pct),
                "bucket_with_foreign": bucket(x_all / stop_pct), "stop_inside_cross_liq_bot": bool(x_bot > stop_pct),
                "stop_inside_cross_liq_all": bool(x_all > stop_pct), "n_bot_open": len(bots), "n_foreign": len(s.get("foreign_positions") or [])}
    return {"bucket": None, "reason": "no snapshot lists the trade as open"}


def run() -> dict:
    risk = yaml.safe_load((ROOT / "config" / "risk.yaml").read_text(encoding="utf-8"))
    ls = risk["live_small"]
    L0 = float(ls["leverage"])
    st = json.loads((ROOT / "data" / "live" / "state.json").read_text(encoding="utf-8"))
    mt = mmr_table()
    snaps = snapshots()
    tiers = {t["name"]: float(t["stop_slip_bps"]) for t in ls["tiers"]}
    rows = []
    for tr in st["trades"]:
        if not (tr.get("filled_qty") or 0) > 0:
            continue
        done = ROOT / "data" / "live" / "done" / f"{tr['id']}.json"
        dec = json.loads(done.read_text(encoding="utf-8")).get("decision", {}) if done.is_file() else {}
        E, side = float(tr["avg_entry"]), tr["side"]
        t_ms = int(tr.get("first_fill_ms") or tr.get("submitted_ms"))
        as_of, mmr, maxlev, src = pick_mmr(mt[tr["symbol"]], t_ms)
        lev = min(L0, maxlev)
        out = {"id": tr["id"], "symbol": tr["symbol"], "side": side, "status": tr["status"], "tier": tr.get("tier"), "entry": E,
               "filled_utc": datetime.fromtimestamp(t_ms / 1000, UTC).isoformat(timespec="minutes"),
               "leverage": lev, "mmr": mmr, "mmr_max_lev": maxlev, "mmr_source": src, "mmr_as_of": datetime.fromtimestamp(as_of / 1000, UTC).date().isoformat() if as_of else None,
               "stop_slip_bps": tiers.get(tr.get("tier"), float(tr.get("stop_slip_bps") or 0))}
        for lab, stop in (("initial", dec.get("stop", tr["stop"])), ("last", tr["stop"])):
            stop = float(stop)
            sd = abs(stop - E) / E * 100
            for arm, m in (("base", mmr), ("fee", mmr + TAKER)):
                lq = liq_prices(side, E, lev, m)
                gap = lq["liq_dist_pct"] - sd
                out[f"{lab}_{arm}"] = {"stop": stop, "stop_dist_pct": sd, "liq": lq["liq"], "liq_dist_pct": lq["liq_dist_pct"], "bankrupt_dist_pct": lq["bankrupt_dist_pct"],
                                       "gap_pct": gap, "gap_bps": gap * 100, "stop_beyond_liq": bool(gap <= 0),
                                       "gap_below_stop_slip": bool(gap * 100 < out["stop_slip_bps"])}
        out["cross"] = cross_bucket(tr, snaps, out["initial_base"]["stop_dist_pct"])
        rows.append(out)
    # risk.yaml worst cases: the stop distance that still sits inside the isolated liquidation, per lowest-tier mmr
    latest = {s: v[-1] for s, v in mt.items()}
    lim = []
    for s, (_a, m, ml, _src) in sorted(latest.items()):
        lev = min(L0, ml)
        lim.append({"symbol": s, "leverage": lev, "mmr": m, "max_inside_stop_pct": (1 / lev - m) * 100})
    caps = {"live_max_stop_distance_pct": float(ls["max_stop_distance_pct"]), "paper_max_stop_distance_pct": float(risk["max_stop_distance_pct"]),
            "leverage": L0, "margin_buffer": float(ls["margin_buffer"])}
    worst = {"n_symbols": len(lim), "share_cap_beyond_isolated_liq": sum(1 for r in lim if r["max_inside_stop_pct"] < caps["live_max_stop_distance_pct"]) / len(lim),
             "min_max_inside_stop_pct": min(r["max_inside_stop_pct"] for r in lim), "median_max_inside_stop_pct": sorted(r["max_inside_stop_pct"] for r in lim)[len(lim) // 2],
             "share_below_5pct": sum(1 for r in lim if r["max_inside_stop_pct"] < 5.0) / len(lim),
             "lowest": sorted(lim, key=lambda r: r["max_inside_stop_pct"])[:8]}
    code = {
        "liquidation_check_in_at_risk": False, "liquidation_check_in_atx_live": False,
        "evidence": ["grep liq / liquidat / bustPrice over crates/at-risk, crates/atx/src/live.rs, crates/at-bybit: no comparison of a stop with a liquidation or bankruptcy price",
                     "at-risk live.rs decide_live: the only margin check is available >= notional / leverage x margin_buffer (InsufficientMargin)",
                     "at-risk live.rs LiveSmallCfg::validate: leverage in [1, 10] (compiled ceiling 10); max_stop_distance_pct 10 (StopTooFar)",
                     "atx live.rs: leverage = min(live_small.leverage, instrument max) set per symbol before every entry (set-leverage, read back, fail closed)",
                     "at-bybit trading.rs: accountType UNIFIED; no set-margin-mode / switch-isolated call anywhere; positions() drops liqPrice",
                     "margin mode is never set or read by the code and is not in any live journal: the UTA default (cross margin) is inferred, not verified"],
        "margin_mode": "not set or read by code; UTA account (accountType UNIFIED) -> Bybit's default cross margin (inferred, unverified)",
        "leverage_rule": "per symbol min(10, instrument max leverage), set before each entry"}
    res = {"id": "D-LIQ-STOP", "computed_at": datetime.now(UTC).isoformat(timespec="seconds"), "caps": caps, "code": code, "trades": rows, "worst_case": worst}
    p = guard(OUT / "D-LIQ-STOP.json")
    p.write_text(json.dumps(res, indent=1, default=float), encoding="utf-8", newline="\n")
    return res


if __name__ == "__main__":
    r = run()
    for t in r["trades"]:
        a, f = t["initial_base"], t["initial_fee"]
        print(f"{t['id']} {t['symbol']:9s} {t['side']:5s} {t['status']:6s} L{t['leverage']:.0f} mmr {t['mmr']:.4f} stop {a['stop_dist_pct']:.2f}% liq {a['liq_dist_pct']:.2f}% "
              f"gap {a['gap_pct']:+.2f}% (fee arm {f['gap_pct']:+.2f}%) beyond {a['stop_beyond_liq']} slipflag {a['gap_below_stop_slip']} cross {t['cross'].get('bucket_bot_positions')}")
    print(json.dumps({k: v for k, v in r["worst_case"].items() if k != "lowest"}))
