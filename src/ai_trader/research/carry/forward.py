"""CARRY-F forward PAPER runner: what the gated spot-hedged carry (the frozen H-CARRY-1 cell) would hold and earn at every
funding settlement from FORWARD_FROM, net of the modelled costs, using only Bybit PUBLIC market data known at the time.
No orders, no keys, no private endpoints, no account data. Idempotent; safe to call every hour.

    uv run python -m ai_trader.research.carry.forward run [--as-of ISO]   # fetch public data, simulate, write status
    uv run python -m ai_trader.research.carry.forward status              # print status.json

Each run:
  1. fetches (incrementally, <= 5 req/s) the public 1h spot and linear klines, funding history and 4h open interest of the
     frozen universe into data/research/carry/forward/raw/, up to the last CLOSED hour <= as_of;
  2. snapshots the live tickers (bid / ask of both legs, the predicted funding rate, the funding interval) into
     quotes.jsonl: the measured half-spreads are compared with the cost model's tiers (a cost check, not an input);
  3. re-runs the deterministic simulator (research.carry.sim) from FORWARD_FROM with the frozen configuration
     data/models/carry/carry_f_v1.json (cell, forecast coefficients fitted on llm_in_sample only, costs, slots, leverage);
     closed bars and settled funding are immutable, so a re-run reproduces every earlier row. Settlement rows first seen
     more than 2 h after the settlement (laptop lid) carry late = True;
  4. writes settlements.parquet (one row per settlement x name: rate, annualised rate, signal, gate, held, funding
     earned), events.jsonl (enter / exit / funding / rebalance / liquidation), daily.parquet (net return on capital and its
     components) and status.json + status_history.jsonl whose `tests` list has the bias ledger's forward-test format.
"""

from __future__ import annotations

import argparse
import json
import math
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl

from ai_trader.research.carry import data as D
from ai_trader.research.carry import models as M
from ai_trader.research.carry import sim as SIM

SCHEMA = "carry.forward.v1"
FORWARD_FROM = datetime(2026, 12, 9, tzinfo=UTC)
NEED_DAYS = 180
WARM_FUND_D, WARM_BARS_D, WARM_OI_D = 200, 40, 3
LATE = timedelta(hours=2)
CRIT_1 = "daily mean net return on capital of the gated hedged carry > 0 (one-sided NW lag 5, 180 forward days)"
CRIT_2 = "mean loss differential (squared error of the frozen forecast - persistence) per settlement time < 0 (NW lag 5, 180 forward days)"


def out_dir() -> Path:
    p = D.OUT / "forward"
    p.mkdir(parents=True, exist_ok=True)
    return p


def raw(kind: str, sym: str) -> Path:
    p = out_dir() / "raw" / kind / f"{sym}.parquet"
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def load_model(path: Path | None = None) -> dict:
    from ai_trader.research.carry.study import MODEL_DIR

    return json.loads((path or MODEL_DIR / "carry_f_v1.json").read_text(encoding="utf-8"))


# ====================================================================== public data (incremental cache)


def _merge(p: Path, new: pl.DataFrame, key: str = "ts") -> pl.DataFrame:
    old = pl.read_parquet(p) if p.is_file() else None
    d = pl.concat([old, new], how="vertical_relaxed") if old is not None and old.height else new
    d = d.unique(key, keep="last").sort(key)
    d.write_parquet(p, compression="zstd")
    return d


def fetch(syms: list[str], end_ms: int, need_oi: bool, log=print) -> dict:
    """Bring every cache up to end_ms (exclusive for bars: only bars that closed by end_ms)."""
    from concurrent.futures import ThreadPoolExecutor

    f0 = int((FORWARD_FROM - timedelta(days=WARM_FUND_D)).timestamp() * 1000)
    b0 = int((FORWARD_FROM - timedelta(days=WARM_BARS_D)).timestamp() * 1000)
    o0 = int((FORWARD_FROM - timedelta(days=WARM_OI_D)).timestamp() * 1000)

    def tail(p: Path, start: int, step: int) -> int:
        if p.is_file():
            d = pl.read_parquet(p, columns=["ts"])
            if d.height:
                return int(d["ts"].max()) + step
        return start

    def one(s: str) -> str:
        last_closed_open = end_ms - D.H_MS  # open time of the last bar that closed by end_ms
        for kind, cat in (("spot_1h", "spot"), ("perp_1h", "linear")):
            p = raw(kind, s)
            st = tail(p, b0, D.H_MS)
            if st <= last_closed_open:
                _merge(p, D.klines(cat, s, st, last_closed_open + D.H_MS))
        p = raw("funding", s)
        st = tail(p, f0, 1)
        if st <= end_ms:
            _merge(p, D.funding_history(s, st, end_ms))
        if need_oi:
            p = raw("oi", s)
            st = tail(p, o0, 1)
            if st <= end_ms:
                _merge(p, D.open_interest(s, st, end_ms))
        return s

    with ThreadPoolExecutor(max_workers=4) as ex:
        list(ex.map(one, syms))
    return {"fetched_to": end_ms}


def snapshot_quotes(syms: list[str], as_of: datetime) -> list[dict]:
    """Live public tickers at run time: half-spreads of both legs, predicted funding, interval."""
    sp, li = D.tickers("spot"), D.tickers("linear")
    rows = []
    for s in syms:
        a, b = sp.get(s), li.get(s)
        if not a or not b:
            continue
        try:
            hs = 1e4 * (float(a["ask1Price"]) - float(a["bid1Price"])) / (float(a["ask1Price"]) + float(a["bid1Price"]))
            hp = 1e4 * (float(b["ask1Price"]) - float(b["bid1Price"])) / (float(b["ask1Price"]) + float(b["bid1Price"]))
            rows.append({"as_of": as_of.isoformat(), "sym": s, "spot_half_spread_bp": hs, "perp_half_spread_bp": hp,
                         "spot_turnover24h": float(a.get("turnover24h") or 0), "perp_turnover24h": float(b.get("turnover24h") or 0),
                         "predicted_funding": float(b.get("fundingRate") or 0), "next_funding_ms": int(b.get("nextFundingTime") or 0),
                         "interval_h": int(b.get("fundingIntervalHour") or 0), "basis_now": math.log(float(b["markPrice"]) / float(a["lastPrice"]))})
        except (KeyError, ValueError, ZeroDivisionError):
            continue
    with (out_dir() / "quotes.jsonl").open("a", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    return rows


def panel(syms: list[str], end_ms: int) -> D.Panel:
    def rd(kind: str, s: str, cols: list[str]) -> pl.DataFrame | None:
        p = raw(kind, s)
        return pl.read_parquet(p).select(cols) if p.is_file() else None

    perp = {s: rd("perp_1h", s, ["ts", "high", "close", "turnover"]) for s in syms}
    perp = {s: d.filter(pl.col("ts") + D.H_MS <= end_ms) for s, d in perp.items() if d is not None}
    spot = {s: d.filter(pl.col("ts") + D.H_MS <= end_ms) for s in syms if (d := rd("spot_1h", s, ["ts", "high", "close", "turnover"])) is not None}
    fund = {s: d.filter(pl.col("ts") <= end_ms) for s in syms if (d := rd("funding", s, ["ts", "rate"])) is not None}
    oi = {s: d.filter(pl.col("ts") <= end_ms) for s in syms if (d := rd("oi", s, ["ts", "oi"])) is not None}
    t0 = int((FORWARD_FROM - timedelta(days=WARM_BARS_D)).timestamp() * 1000) // D.DAY_MS * D.DAY_MS
    return D.assemble(perp, spot, fund, oi, end_ms, t0=t0)


# ====================================================================== the paper book


def gate_from_model(model: dict, P: D.Panel, ser: dict, L: SIM.Liquidity, cfg: SIM.Config) -> tuple[M.Gate, dict]:
    kind, a, b = model["h1_def"]
    if kind == "tercile":
        return M.tercile_gate(ser, float(a), b), {}
    fc, _ = M.fit_forecasts(ser, a, frozen=model["coefs"][a])
    crt = SIM.round_trip(P, L, ser, cfg)
    return M.predicted_gate(ser, fc, crt, b), fc


def settlement_rows(ser: dict, gate: M.Gate, trace: list[dict], t_from: int, t_to: int) -> pl.DataFrame:
    fund = {(e["ms"], e["sym"]): e for e in trace if e["ev"] == "funding"}
    rows = []
    for s, S in ser.items():
        for i, t in enumerate(S.ts):
            if t < t_from or t > t_to:
                continue
            e = fund.get((int(t), s))
            rows.append({"ts": int(t), "sym": s, "rate": float(S.rate[i]), "interval_h": float(S.ivl[i]), "a": float(S.a[i]),
                         "score": float(gate.score[s][i]), "entry": bool(gate.entry[s][i]), "exit": bool(gate.exit[s][i]),
                         "held": e is not None, "q": e["q"] if e else 0.0, "funding": e["amount"] if e else 0.0})
    return pl.DataFrame(rows) if rows else pl.DataFrame(schema={"ts": pl.Int64, "sym": pl.Utf8})


def h2_rows(model: dict, ser: dict, t_from: int) -> pl.DataFrame:
    """Frozen H-CARRY-2 forecast vs persistence on settlements >= t_from whose next settlement is known."""
    mdl = model["h2_model"]
    fc, _ = M.fit_forecasts(ser, mdl, frozen=model["coefs"][mdl])
    rows = []
    for s, S in ser.items():
        f = fc[s]
        for i in range(len(S.ts) - 1):
            if S.ts[i] < t_from or not np.isfinite(f[i]):
                continue
            y = S.a[i + 1]
            rows.append({"t": int(S.ts[i]), "sym": s, "a": float(S.a[i]), "f": float(f[i]), "y": float(y),
                         "d": float((y - f[i]) ** 2 - (y - S.a[i]) ** 2)})
    return pl.DataFrame(rows) if rows else pl.DataFrame(schema={"t": pl.Int64, "d": pl.Float64})


def _nw(x: np.ndarray, lag: int = 5) -> dict:
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 3:
        return {"mean": float(x.mean()) if n else None, "t": None, "se": None}
    u = x - x.mean()
    v = u @ u / n
    for k in range(1, min(lag, n - 1) + 1):
        v += 2 * (1 - k / (lag + 1)) * (u[k:] @ u[:-k]) / n
    se = math.sqrt(v / n) if v > 0 else float("nan")
    return {"mean": float(x.mean()), "t": float(x.mean() / se) if se and se > 0 else None, "se": se}


def first_seen(keys: list[int], run_ms: int) -> dict[int, int]:
    p = out_dir() / "first_seen.json"
    d = {int(k): int(v) for k, v in json.loads(p.read_text(encoding="utf-8")).items()} if p.is_file() else {}
    for k in keys:
        d.setdefault(int(k), run_ms)
    p.write_text(json.dumps({str(k): v for k, v in sorted(d.items())}), encoding="utf-8")
    return d


def run(as_of: datetime | None = None, *, fetch_data: bool = True, quotes: bool = True, model: dict | None = None) -> dict:
    as_of = (as_of or datetime.now(UTC)).astimezone(UTC)
    model = model or load_model()
    syms = [s for s in model["universe"] if s not in D.FORBIDDEN]
    end_ms = int(as_of.timestamp() * 1000) // D.H_MS * D.H_MS
    from_ms = int(FORWARD_FROM.timestamp() * 1000)
    need_oi = "HARX" in (model.get("h2_model") or "") or "HARX" in str(model["h1_def"][1])
    if fetch_data:
        fetch(syms, end_ms, need_oi)
    live = abs((datetime.now(UTC) - as_of).total_seconds()) < 600
    q = snapshot_quotes(syms, as_of) if (quotes and live) else []
    P = panel(syms, end_ms)
    ser = M.series(P)
    L = SIM.liquidity(P)
    c = model["config"]
    cfg = SIM.Config(slots=int(c["slots"]), lev=float(c["lev"]), perp_maker=bool(c["perp_maker"]), ref_capital=float(c["ref_capital"]))
    gate, _ = gate_from_model(model, P, ser, L, cfg)
    trace: list[dict] = []
    res = SIM.simulate(P, ser, gate, cfg, L, t_from=from_ms, t_to=end_ms, trace=trace) if end_ms > from_ms else None
    st_rows = settlement_rows(ser, gate, trace, from_ms, end_ms)
    if st_rows.height:
        fs = first_seen(st_rows["ts"].unique().to_list(), int(as_of.timestamp() * 1000))
        st_rows = st_rows.with_columns(pl.col("ts").map_elements(lambda t: fs.get(int(t), 0) - int(t) > LATE.total_seconds() * 1000,
                                                                 return_dtype=pl.Boolean).alias("late"))
        st_rows.write_parquet(out_dir() / "settlements.parquet")
    (out_dir() / "events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in trace), encoding="utf-8")
    days = pl.DataFrame()
    if res is not None and len(res.days):
        full = res.days >= from_ms // D.DAY_MS
        days = pl.DataFrame({"day": res.days[full], "net": res.net[full], "funding": res.funding[full], "price": res.price[full],
                             "costs": res.costs[full], "rebal": res.rebal[full], "liq": res.liq[full], "n_held": res.n_held[full]})
        days.write_parquet(out_dir() / "daily.parquet")
    h2 = h2_rows(model, ser, from_ms) if model.get("h2_model") in (model.get("coefs") or {}) else pl.DataFrame()
    st = write_status(as_of, days, h2, st_rows, q, model, res)
    return st


def write_status(as_of: datetime, days: pl.DataFrame, h2: pl.DataFrame, st_rows: pl.DataFrame, q: list[dict], model: dict,
                 res: SIM.Result | None) -> dict:
    from scipy import stats as SS

    tests = []
    x = days["net"].to_numpy() if days.height else np.zeros(0)
    s1 = _nw(x)
    t1 = s1["t"]
    late = float(st_rows["late"].mean()) if st_rows.height and "late" in st_rows.columns else None
    tests.append({"hypothesis": "H-CARRY-1", "registered": "2026-12-08", "forward_from": FORWARD_FROM.isoformat(), "need": NEED_DAYS,
                  "unit": "forward days", "criterion": CRIT_1, "n": int(len(x)), "est": s1["mean"], "t": t1, "se": s1["se"],
                  "p_one_sided": float(SS.norm.sf(t1)) if t1 is not None else None, "interim_sign": (("+" if t1 > 0 else "-") if t1 is not None else None),
                  "ann_ret": float(np.mean(x) * 365) if len(x) else None,
                  "funding_ann": float(days["funding"].mean() * 365) if days.height else None,
                  "costs_ann": float(-(days["costs"] + days["rebal"] + days["liq"]).mean() * 365) if days.height else None,
                  "basis_ann": float(days["price"].mean() * 365) if days.height else None,
                  "mean_names": float(days["n_held"].mean()) if days.height else None,
                  "held_now": sorted((res.info.get("open_at_end") or {}).keys()) if res is not None else [],
                  "late_share": late, "verdict": "pending", "status": "collecting" if len(x) < NEED_DAYS else "ready",
                  "as_of": as_of.isoformat(), "source": "src/ai_trader/research/carry/forward.py", "model": "data/models/carry/carry_f_v1.json",
                  "cell": model.get("h1_cell")})
    if h2.height:
        g = h2.group_by("t").agg(pl.col("d").mean()).sort("t")
        dd = g["d"].to_numpy()
        n_days = int(h2.select((pl.col("t") // D.DAY_MS).n_unique()).item())
        s2 = _nw(dd)
        t2 = s2["t"]
        tests.append({"hypothesis": "H-CARRY-2", "registered": "2026-12-08", "forward_from": FORWARD_FROM.isoformat(), "need": NEED_DAYS,
                      "unit": "forward days", "criterion": CRIT_2, "n": n_days, "n_times": int(len(dd)), "est": s2["mean"], "t": t2, "se": s2["se"],
                      "p_one_sided": float(SS.norm.cdf(t2)) if t2 is not None else None,
                      "interim_sign": (("+" if t2 > 0 else "-") if t2 is not None else None), "verdict": "pending",
                      "status": "collecting" if n_days < NEED_DAYS else "ready", "as_of": as_of.isoformat(),
                      "source": "src/ai_trader/research/carry/forward.py", "model": model.get("h2_model")})
    cost_check = None
    if q:
        hs = np.array([r["spot_half_spread_bp"] for r in q])
        hp = np.array([r["perp_half_spread_bp"] for r in q])
        cost_check = {"n": len(q), "spot_half_spread_bp_median": float(np.median(hs)), "perp_half_spread_bp_median": float(np.median(hp)),
                      "spot_half_spread_bp_max": float(hs.max()), "perp_half_spread_bp_max": float(hp.max())}
    st = {"as_of": as_of.isoformat(), "version": SCHEMA, "source": "carry.forward", "tests": tests, "cost_check": cost_check,
          "paper_only": True}
    p = out_dir() / "status.json"
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(st, indent=1), encoding="utf-8", newline="\n")
    tmp.replace(p)
    with (out_dir() / "status_history.jsonl").open("a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(st) + "\n")
    return st


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="carry.forward")
    ap.add_argument("cmd", choices=["run", "status"])
    ap.add_argument("--as-of", default=None)
    a = ap.parse_args(argv)
    if a.cmd == "run":
        as_of = datetime.fromisoformat(a.as_of).astimezone(UTC) if a.as_of else None
        st = run(as_of)
        print(json.dumps({k: st[k] for k in ("as_of", "tests", "cost_check")}, indent=1))
    else:
        p = out_dir() / "status.json"
        print(p.read_text(encoding="utf-8") if p.is_file() else "{}")


if __name__ == "__main__":
    main()
