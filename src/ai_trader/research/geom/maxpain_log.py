"""GEOM H-GEOM-7 forward logger (max-pain pin; registered FORWARD ONLY). Idempotent, local files only: it reads the desk
snapshot archive (research/desk/<date>/<HHMM>/news.json, options block) and the lake (bars 1h, flow_1m linear closes) and
rebuilds data/research/geom/maxpain/rows.parquet + status.json from scratch on every run. No venue call, no order.

    uv run python -m ai_trader.research.geom.maxpain_log run [--as-of ISO]
    uv run python -m ai_trader.research.geom.maxpain_log status

Per (currency, expiry E at 08:00 UTC): MP and S_m from the last archived snapshot with as_of in [E - 25 h, E - 23 h];
S_E = mean of Bybit <cur>USDT linear 1m closes over [E - 30 min, E); sigma_24h = sd of the 720 trailing 1h log returns known
at the measurement x sqrt 24. d(L) = (|ln(S_E / L)| - |ln(S_m / L)|) / sigma_24h.
P1 (price-shifted): L = MP +- 2 strike increments; the increment is not archived, so it is inferred as the largest standard
increment ({250, 500, 1000, 2500, 5000} BTC, {10, 25, 50, 100} ETH) dividing every archived top strike - MP difference
(rows with no consistent increment are flagged p1_ok = False). P2 (time-shifted): level = S(E - 36 h) x MP / S_m, window
[E - 36 h, E - 12 h), end = mean 1m close over [E - 12.5 h, E - 12 h). Expiries before 2026-12-25 are pre-registration rows.
The read itself (H-GEOM-7) is a separate one-off at 26 weeks; this logger never computes the test statistic.
"""

from __future__ import annotations

import argparse
import json
import math
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl

FORWARD_FROM = datetime(2026, 12, 25, tzinfo=UTC)
READ_AT = datetime(2027, 6, 24, tzinfo=UTC)
NEED = 60
INC = {"BTC": (5000, 2500, 1000, 500, 250), "ETH": (100, 50, 25, 10)}
SCHEMA = "geom.maxpain.v1"


def _root() -> Path:
    from ai_trader.core.config import load

    return load().root


def out_dir() -> Path:
    p = _root() / "data" / "research" / "geom" / "maxpain"
    p.mkdir(parents=True, exist_ok=True)
    return p


def kind_of(e: datetime) -> str:
    if e.weekday() != 4:
        return "daily"
    last_friday = (e + timedelta(days=7)).month != e.month
    if last_friday and e.month in (3, 6, 9, 12):
        return "quarterly"
    return "monthly" if last_friday else "weekly"


def infer_increment(cur: str, mp: float, strikes: list[float]) -> float | None:
    diffs = [abs(s - mp) for s in strikes if s is not None and abs(s - mp) > 0]
    if not diffs:
        return None
    for inc in INC[cur]:
        if all(abs(d / inc - round(d / inc)) < 1e-9 for d in diffs):
            return float(inc)
    return None


def _rel(f: Path) -> str:
    try:
        return str(f.relative_to(_root())).replace("\\", "/")
    except ValueError:
        return str(f)


def scan_archive(desk: Path | None = None) -> dict[tuple[str, datetime], dict]:
    """Measurement snapshot per (currency, expiry): the last as_of in [E - 25 h, E - 23 h]."""
    desk = desk or _root() / "research" / "desk"
    best: dict[tuple[str, datetime], dict] = {}
    for f in sorted(desk.glob("20??-??-??/[0-9][0-9][0-9][0-9]/news.json")):
        try:
            d = json.loads(f.read_text(encoding="utf-8"))
            as_of = datetime.fromisoformat(d["as_of"])
        except Exception:  # noqa: BLE001
            continue
        for cur, blk in (d.get("options") or {}).items():
            if not isinstance(blk, dict) or blk.get("status") != "ok":
                continue
            for e in blk.get("expiries", []):
                E = datetime.fromisoformat(e["expiry"])
                lag = (E - as_of).total_seconds() / 3600
                if not (23.0 <= lag <= 25.0) or e.get("max_pain") is None:
                    continue
                key = (cur, E)
                if key in best and best[key]["as_of"] >= as_of:
                    continue
                strikes = [x["strike"] for x in e.get("top_call_strikes", [])] + [x["strike"] for x in e.get("top_put_strikes", [])]
                best[key] = {"as_of": as_of, "snapshot": _rel(f), "S_m": blk.get("underlying"),
                             "max_pain": float(e["max_pain"]), "oi_coins": e.get("oi_coins"), "put_call_oi": e.get("put_call_oi"),
                             "strikes": strikes}
    return best


class Prices:
    def __init__(self, as_of: datetime):
        from ai_trader.storage.lake import Lake

        self.lake, self.as_of = Lake(), as_of

    def m1_mean(self, sym: str, a: datetime, b: datetime) -> tuple[float | None, int]:
        d = self.lake.read_asof("flow_1m", self.as_of, symbols=[sym], start=a, end=b, filters={"venue": "bybit", "category": "linear"},
                                columns=["event_ts", "close"])
        c = d["close"].drop_nulls().to_numpy() if d.height else np.array([])
        return (float(c.mean()) if len(c) else None), int(len(c))

    def m1_at(self, sym: str, t: datetime) -> float | None:
        v, n = self.m1_mean(sym, t - timedelta(minutes=1), t + timedelta(minutes=1))
        return v

    def sigma24(self, sym: str, t: datetime) -> float | None:
        b = self.lake.read_asof("bars", t, symbols=[sym], start=t - timedelta(days=31), filters={"venue": "bybit", "price_type": "last", "freq": "1h"},
                                columns=["event_ts", "close_ts", "close"])
        b = b.filter(pl.col("close_ts") <= t).sort("close_ts")
        if b.height < 200:
            return None
        r = np.diff(np.log(b["close"].to_numpy().astype(float)))[-720:]
        return float(np.std(r, ddof=1) * math.sqrt(24))


def dist(s_end, s_start, lvl, sig):
    if None in (s_end, s_start, lvl, sig) or sig <= 0 or lvl <= 0:
        return None
    return (abs(math.log(s_end / lvl)) - abs(math.log(s_start / lvl))) / sig


def build(as_of: datetime) -> pl.DataFrame:
    snaps = scan_archive()
    px = Prices(as_of)
    rows = []
    for (cur, E), s in sorted(snaps.items(), key=lambda kv: (kv[0][1], kv[0][0])):
        sym = f"{cur}USDT"
        row = {"schema": SCHEMA, "currency": cur, "expiry": E, "kind": kind_of(E), "pre_registration": E < FORWARD_FROM,
               "snapshot": s["snapshot"], "measured_at": s["as_of"], "S_m": s["S_m"], "max_pain": s["max_pain"],
               "oi_coins": s["oi_coins"], "put_call_oi": s["put_call_oi"], "resolved": False}
        inc = infer_increment(cur, s["max_pain"], s["strikes"])
        row["strike_inc"], row["p1_ok"] = inc, inc is not None
        if E + timedelta(minutes=5) <= as_of:
            sig = px.sigma24(sym, s["as_of"])
            s_e, n_e = px.m1_mean(sym, E - timedelta(minutes=30), E)
            row.update({"sigma24": sig, "S_E": s_e, "n_1m_end": n_e})
            row["S_m_bybit"] = px.m1_at(sym, s["as_of"])
            row["d_mp"] = dist(s_e, s["S_m"], s["max_pain"], sig)
            row["d_mp_bybit_start"] = dist(s_e, row["S_m_bybit"], s["max_pain"], sig)
            if inc:
                d1 = [dist(s_e, s["S_m"], s["max_pain"] + k * 2 * inc, sig) for k in (1, -1)]
                row["d_p1"] = float(np.mean(d1)) if None not in d1 else None
            p2s = px.m1_at(sym, E - timedelta(hours=36))
            p2e, n2 = px.m1_mean(sym, E - timedelta(hours=12, minutes=30), E - timedelta(hours=12))
            if p2s and s["S_m"]:
                row["d_p2"] = dist(p2e, p2s, p2s * s["max_pain"] / s["S_m"], sig)
            row["resolved"] = bool(n_e >= 15 and sig is not None and row["d_mp"] is not None)
        rows.append(row)
    return pl.DataFrame(rows, infer_schema_length=None) if rows else pl.DataFrame()


def run(as_of: datetime | None = None) -> dict:
    as_of = as_of or datetime.now(UTC)
    df = build(as_of)
    od = out_dir()
    if df.height:
        df.write_parquet(od / "rows.parquet")
    fwd = df.filter(~pl.col("pre_registration")) if df.height else df
    n_valid = int(fwd.filter((pl.col("currency") == "BTC") & pl.col("resolved")).height) if fwd.height else 0
    st = {"schema": SCHEMA, "hypothesis": "H-GEOM-7", "as_of": as_of.isoformat(), "rows": int(df.height),
          "pre_registration_rows": int(df.height - fwd.height) if df.height else 0,
          "forward_btc_valid": n_valid, "need": NEED, "read_at": READ_AT.isoformat(),
          "status": "collecting" if n_valid < NEED or as_of < READ_AT else "ready to read once",
          "note": "the logger never computes the H-GEOM-7 statistic; the read is a one-off at READ_AT (or when need is reached)"}
    (od / "status.json").write_text(json.dumps(st, indent=1), encoding="utf-8")
    return st


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "status"])
    ap.add_argument("--as-of", default=None)
    a = ap.parse_args()
    if a.cmd == "run":
        t = datetime.fromisoformat(a.as_of) if a.as_of else None
        print(json.dumps(run(t), indent=1))
    else:
        p = out_dir() / "status.json"
        print(p.read_text(encoding="utf-8") if p.exists() else "{}")


if __name__ == "__main__":
    main()

