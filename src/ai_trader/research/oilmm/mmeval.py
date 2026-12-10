"""OILMM Part B: replay the net-short-only CLUSDT quoter (config/mm_oil_short.yaml) with `atx mm-replay` and score it
(H-OILMM-5, H-OILMM-6), plus the scenario table.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.oilmm.mmeval run      # replays (heavy: via governor)
    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.oilmm.mmeval score    # -> data/research/oilmm/partB.json

Pre-declared variants (VARIANTS, fixed before the first replay): P is the registered config; the others are sensitivities
reported next to it, never used for the verdict. Queue models: pro-rata (primary), FIFO-pessimistic, LIFO-optimistic.
Each day replays from flat (00:00-24:00 UTC), warm-up = the previous day's 1m bars; 150 ms latency; TradFi fees.
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[4]
DIR = ROOT / "data" / "research" / "oilmm"
RAW = DIR / "raw"
REP = DIR / "replay"
BIN = DIR / "bin" / "atx-oilmm.exe"
SYM = "CLUSDT"
DAYS = [f"2026-12-0{i}" for i in range(1, 10)]
WARM_DAY = "2026-11-30"
LATENCY_MS = 150
CFG = "src/ai_trader/research/oilmm/mm_oil_short_v0.yaml"  # the frozen replayed config; the live candidate is config/mm_oil_short.yaml
QUEUES = ["prorata", "pessimistic", "optimistic"]
SYM_BIAS = {SYM: {"sigma": 0.0, "max_short_usd": 50, "max_long_usd": 50, "note": "symmetric two-sided benchmark"}}
FLAT_BIAS = {SYM: {"sigma": -0.15, "off_below": 77.0, "max_short_usd": 50, "max_long_usd": 0, "short_only": True, "stop_above": 84.5, "note": "no core short"}}
VARIANTS = [
    {"name": "P", "overrides": {}},
    {"name": "P_nopause", "overrides": {"pause_windows_utc": []}},
    {"name": "P_touch", "overrides": {"ask_offset_sigma": 0.30, "bid_offset_sigma": 0.60, "micro_floor_bps": 2.0}},
    {"name": "P_wide", "overrides": {"ask_offset_sigma": 1.00, "bid_offset_sigma": 1.80}},
    {"name": "P_flat", "overrides": {"bias": FLAT_BIAS}},
    {"name": "SYM", "overrides": {"bias": SYM_BIAS, "max_long_usd": 50.0}},
]


REF_PX = 82.0  # the live config's stop (84.50) and bias-off (77.0) levels were set at CLUSDT ~82


def variants_json(open_px: float | None = None) -> dict:
    """Replay adaptation: the live config's absolute levels are re-anchored to each day's open at the same distances
    (stop_above = open x 84.50 / 82, off_below = open x 77 / 82); otherwise a day that opens above 84.50 would stop at
    its first tick. Everything else is the committed config."""
    import yaml

    base_bias = yaml.safe_load((ROOT / CFG).read_text(encoding="utf-8"))["bias"]
    out = []
    for v in VARIANTS:
        ov = json.loads(json.dumps(v["overrides"]))
        if open_px:
            bias = ov.get("bias", json.loads(json.dumps(base_bias)))
            for b in bias.values():
                if b.get("stop_above"):
                    b["stop_above"] = round(open_px * b["stop_above"] / REF_PX, 2)
                if b.get("off_below"):
                    b["off_below"] = round(open_px * b["off_below"] / REF_PX, 2)
            ov["bias"] = bias
        out.append({"name": v["name"], "config": CFG, "overrides": ov, "sigma_mode": "config", "flow_rotation": False, "queues": QUEUES})
    return {"variants": out}


def day_open(day: str) -> float:
    m = pd.read_parquet(DIR / "hist" / f"{SYM}_1m_last.parquet")
    t0 = int(pd.Timestamp(day, tz="UTC").timestamp() * 1000)
    return float(m.loc[m.ts >= t0, "open"].iloc[0])


def _governed(args: list[str], name: str) -> str:
    cmd = [sys.executable, str(ROOT / "scripts" / "ops" / "governor.py"), "run", "--mb", "700", "--threads", "1", "--name", name, "--", str(BIN), *args]
    r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if r.returncode != 0:
        raise RuntimeError(f"{' '.join(args[:4])}: {r.stdout[-800:]} {r.stderr[-800:]}")
    return r.stdout.strip().splitlines()[-1] if r.stdout.strip() else ""


def run() -> None:
    from ai_trader.research.oilmm.data import TR_URL, _get

    REP.mkdir(parents=True, exist_ok=True)
    (REP / "variants_template.json").write_text(json.dumps(variants_json(), indent=1), encoding="utf-8")
    warm_tr = _get(TR_URL.format(s=SYM, d=WARM_DAY), RAW / f"{SYM}{WARM_DAY}.csv.gz")
    assert warm_tr > 0
    wdir = REP / WARM_DAY
    if not (wdir / "bars_1m.csv").exists():
        print(_governed(["mm-replay", "--symbol", SYM, "--trades", str(RAW / f"{SYM}{WARM_DAY}.csv.gz"), "--out", str(wdir), "--bars-only"], "OILMM-warm"), flush=True)
    prev = wdir / "bars_1m.csv"
    for d in DAYS:
        out = REP / d
        out.mkdir(parents=True, exist_ok=True)
        vj = out / "variants.json"
        vj.write_text(json.dumps(variants_json(day_open(d)), indent=1), encoding="utf-8")
        if not (out / "stats.json").exists():
            msg = _governed(["mm-replay", "--symbol", SYM, "--date", d, "--ob200", str(RAW / f"{d}_{SYM}_ob200.data.zip"), "--trades", str(RAW / f"{SYM}{d}.csv.gz"),
                             "--variants", str(vj), "--out", str(out), "--latency-ms", str(LATENCY_MS), "--warmup-bars", str(prev)], f"OILMM-{d}")
            print(d, msg, flush=True)
        prev = out / "bars_1m.csv"


# ---------------------------------------------------------------- scoring

def load_fills() -> pd.DataFrame:
    rows = []
    for d in DAYS:
        for name in ("fills.jsonl.gz", "fills.jsonl"):
            p = REP / d / name
            if p.exists():
                op = gzip.open if name.endswith(".gz") else open
                with op(p, "rt", encoding="utf-8") as f:
                    rows += [json.loads(x) | {"day": d} for x in f if x.strip()]
                break
    f = pd.DataFrame(rows)
    if f.empty:
        return f
    s = np.where(f["side"] == "Buy", 1.0, -1.0)
    f["s"] = s
    f["notional"] = f["price"] * f["qty"]
    f["fee_bp"] = 1e4 * f["fee"] / f["notional"]
    f["edge_bp"] = 1e4 * s * (f["mid"] - f["price"]) / f["price"]           # spread captured vs the mid at the fill
    for h in ("1s", "10s", "60s"):
        f[f"adv_{h}_bp"] = 1e4 * s * (f[f"mid_{h}"] - f["mid"]) / f["price"]   # mid move after the fill, signed for us
        f[f"mk_{h}_bp"] = f["edge_bp"] + f[f"adv_{h}_bp"] - f["fee_bp"]        # markout-adjusted edge net of fees
    f["hour"] = (f["ts"] // 3_600_000).astype("int64")
    return f


def hour_block_boot(x: np.ndarray, blocks: np.ndarray, n: int = 2000, seed: int = 7) -> dict:
    rng = np.random.default_rng(seed)
    ub = np.unique(blocks)
    groups = [x[blocks == b] for b in ub]
    if len(groups) < 2:
        return {"mean": float(np.mean(x)) if len(x) else float("nan"), "p_le0": float("nan"), "n": int(len(x)), "blocks": int(len(groups))}
    means = np.empty(n)
    for i in range(n):
        pick = rng.integers(0, len(groups), len(groups))
        v = np.concatenate([groups[j] for j in pick])
        means[i] = v.mean() if len(v) else 0.0
    m = float(np.mean(x))
    return {"mean": m, "p_le0": float((means <= 0).mean()), "ci": [float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))], "n": int(len(x)), "blocks": int(len(groups))}


def inventory_path(f: pd.DataFrame, bars: pd.DataFrame, day: str) -> dict:
    """Time-average signed inventory (qty and USD) from the first fill to the end of the day, from pos_after steps."""
    d0 = int(pd.Timestamp(day, tz="UTC").timestamp() * 1000)
    d1 = d0 + 86_400_000
    g = f.sort_values("ts")
    if g.empty:
        return {"avg_qty": 0.0, "avg_usd": 0.0, "t_first": None}
    t = np.r_[g["ts"].to_numpy(), d1]
    q = g["pos_after"].to_numpy()
    dt = np.diff(t)
    avg_q = float(np.sum(q * dt) / (d1 - t[0]))
    b = bars[(bars.ts >= d0) & (bars.ts < d1)]
    mid_avg = float(b["close"].mean()) if len(b) else float(g["mid"].mean())
    return {"avg_qty": avg_q, "avg_usd": avg_q * mid_avg, "t_first": int(t[0]), "max_short_usd": float(-np.min(np.r_[q, 0]) * mid_avg), "max_pos_qty": float(np.max(np.r_[q, 0]))}


def _bars(day: str) -> pd.DataFrame:
    b = pd.read_csv(REP / day / "bars_1m.csv")
    cols = {c.lower(): c for c in b.columns}
    ts = cols.get("ts") or cols.get("ts_ms") or cols.get("minute_ms") or b.columns[0]
    close = cols.get("close") or b.columns[4]
    return pd.DataFrame({"ts": b[ts].astype("int64"), "close": b[close].astype(float)})


def score() -> dict:
    f = load_fills()
    stats = {d: json.loads((REP / d / "stats.json").read_text(encoding="utf-8")) for d in DAYS if (REP / d / "stats.json").exists()}
    out: dict = {"days": list(stats), "fees": next(iter(stats.values()))["fees"] if stats else None, "variants": {}}
    for v in VARIANTS:
        for q in QUEUES:
            key = f"{v['name']}|{q}"
            g = f[(f["variant"] == v["name"]) & (f["queue"] == q)] if not f.empty else f
            daily = []
            for d, st in stats.items():
                qq = next((x for x in st["quoters"] if x["name"] == v["name"] and x["queue"] == q), None)
                if qq is None:
                    continue
                gd = g[g["day"] == d] if len(g) else g
                bars = _bars(d)
                inv = inventory_path(gd, bars, d) if len(gd) else {"avg_qty": 0.0, "avg_usd": 0.0, "t_first": None}
                # passive benchmark: hold the time-average inventory from the first fill to the day's end
                if inv["t_first"] is not None:
                    i0 = np.searchsorted(bars.ts.to_numpy(), inv["t_first"], side="right") - 1
                    m0 = float(bars.close.iloc[max(i0, 0)])
                    m1 = float(qq["end_mid"])
                    bench = inv["avg_qty"] * (m1 - m0)
                else:
                    bench = 0.0
                daily.append({"day": d, "net": qq["pnl"]["net"], "spread": qq["pnl"]["spread"], "inventory": qq["pnl"]["inventory"], "fees": qq["pnl"]["fees"],
                              "adverse_60s": qq["pnl"]["adverse_60s"], "fills": qq["fills"], "maker_fills": qq["maker_fills"], "volume_usd": qq["volume_usd"],
                              "max_inventory_usd": qq["max_inventory_usd"], "end_position": qq["end_position"], "stopped": qq["stopped"],
                              "avg_inv_usd": inv["avg_usd"], "max_pos_qty": inv.get("max_pos_qty", 0.0), "bench": bench, "mm_minus_bench": qq["pnl"]["net"] - bench,
                              "placed": qq["funnel"].get("placed"), "live_share_ask": qq["funnel"].get("live_share_ask"), "live_share_bid": qq["funnel"].get("live_share_bid")})
            dd = pd.DataFrame(daily)
            res: dict = {"daily": daily}
            if len(dd):
                res["total"] = {k: float(dd[k].sum()) for k in ("net", "spread", "inventory", "fees", "adverse_60s", "fills", "volume_usd", "bench", "mm_minus_bench")}
                res["mean_avg_inv_usd"] = float(dd["avg_inv_usd"].mean())
                res["days_mm_beats_bench"] = int((dd["mm_minus_bench"] > 0).sum())
                res["never_long"] = bool((dd["max_pos_qty"] <= 1e-9).all())
            if len(g):
                res["fills"] = {"n": int(len(g)), "per_day": float(len(g) / max(1, len(stats))), "sell": int((g.s < 0).sum()), "buy": int((g.s > 0).sum()),
                                "kinds": g["kind"].value_counts().to_dict(), "edge_bp": float(g["edge_bp"].mean()),
                                "adv_bp": {h: float(g[f"adv_{h}_bp"].mean()) for h in ("1s", "10s", "60s")},
                                "mk_bp": {h: float(g[f"mk_{h}_bp"].mean()) for h in ("1s", "10s", "60s")},
                                "mk60_by_side": {"sell": float(g.loc[g.s < 0, "mk_60s_bp"].mean()) if (g.s < 0).any() else None, "buy": float(g.loc[g.s > 0, "mk_60s_bp"].mean()) if (g.s > 0).any() else None},
                                "max_pos_after": float(g["pos_after"].max())}
                res["h5_boot"] = hour_block_boot(g["mk_60s_bp"].to_numpy(), g["hour"].to_numpy())
            out["variants"][key] = res
    p = out["variants"].get("P|prorata", {})
    n = p.get("fills", {}).get("n", 0)
    b = p.get("h5_boot", {})
    if n < 50:
        v5 = "inconclusive"
    elif b.get("mean", 0) > 0 and b.get("p_le0", 1) < 0.05:
        v5 = "supports"
    elif b.get("mean", 0) <= 0:
        v5 = "contradicts"
    else:
        v5 = "inconclusive"
    tot = p.get("total", {})
    nd = len(p.get("daily", []))
    pos_days = sum(1 for x in p.get("daily", []) if x["mm_minus_bench"] > 0)
    if tot.get("mm_minus_bench", 0) > 0 and pos_days > nd / 2:
        v6 = "supports"
    elif tot.get("mm_minus_bench", 0) <= 0:
        v6 = "contradicts"
    else:
        v6 = "inconclusive"
    out["verdicts"] = {"H-OILMM-5": v5, "H-OILMM-6": v6}
    out["scenarios"] = scenarios(out)
    (DIR / "partB.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    return out


def scenarios(out: dict, horizon_days: int = 30, entry: float = 82.0) -> dict:
    """P&L of the registered config over `horizon_days` under price paths, from the replay's per-day numbers:
    MM component = mean daily (net - passive benchmark) [drift-neutral part]; directional component = the average short
    (the -$30 target / replay average, whichever is larger in size) x the move, cut by the hard stop and the loss limit;
    funding at the last 30 days' average rate on the average short (shorts pay when funding < 0)."""
    p = out["variants"].get("P|prorata", {})
    dd = pd.DataFrame(p.get("daily", []))
    mm_day = float(dd["mm_minus_bench"].mean()) if len(dd) else 0.0
    avg_short = max(30.0, -float(dd["avg_inv_usd"].mean())) if len(dd) else 30.0
    try:
        fa = json.loads((DIR / "partA.json").read_text(encoding="utf-8"))["stale"]["funding"]
        fund_day_bp = float(fa["per_day_30d_bp"])
        fund_now_bp = float(fa["last_rate"]) * 3 * 1e4
    except Exception:  # noqa: BLE001
        fund_day_bp, fund_now_bp = -4.0, -8.0
    stop = 84.50
    cap = 50.0
    rows = []
    for name, move, path in (("oil -6 % (to ~77)", -0.06, "trend"), ("flat", 0.0, "flat"), ("oil +6 %", 0.06, "trend"), ("+10 % spike", 0.10, "spike")):
        end = entry * (1 + move)
        if end >= stop:
            # the hard stop fires at 84.50: loss on the short at the stop (+ slippage of one 1.2 bp tick and the taker fee 2.75 bp)
            hit = (stop / entry - 1) + 4e-4
            directional = -cap * hit if path == "spike" else -avg_short * hit
            # a linear trend reaches the stop after (stop distance / move) of the horizon; a spike within a day
            days_live = 1 if path == "spike" else max(1, round(horizon_days * (stop / entry - 1) / move))
            stopped = True
        else:
            directional = -avg_short * move
            days_live = horizon_days
            stopped = False
        mm = mm_day * days_live
        fund = avg_short * fund_day_bp / 1e4 * days_live  # negative rate: shorts pay -> negative P&L
        rows.append({"scenario": name, "end_price": round(end, 2), "stopped": stopped, "days_live": days_live, "directional_usd": round(directional, 2),
                     "mm_usd": round(mm, 2), "funding_usd": round(fund, 2), "total_usd": round(directional + mm + fund, 2),
                     "funding_at_current_rate_usd": round(avg_short * fund_now_bp / 1e4 * days_live, 2)})
    be_drift = None
    if avg_short > 0:
        # drift per 30 days at which total = 0 with no stop: -avg_short * d + mm + fund = 0
        be_drift = (mm_day * horizon_days + avg_short * fund_day_bp / 1e4 * horizon_days) / avg_short
    return {"horizon_days": horizon_days, "entry": entry, "avg_short_usd": avg_short, "mm_per_day_usd": mm_day, "funding_per_day_bp_30d": fund_day_bp,
            "funding_per_day_bp_now": fund_now_bp, "breakeven_drift_30d": be_drift, "rows": rows}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["run", "score", "variants"])
    a = ap.parse_args(argv)
    if a.what == "run":
        run()
    elif a.what == "variants":
        print(json.dumps(variants_json(), indent=1))
    else:
        r = score()
        print(json.dumps({"verdicts": r["verdicts"], "scenarios": r["scenarios"]}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
