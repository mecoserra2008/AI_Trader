"""D-DESKAUD2-0: reproductions of every live comparator (re-run of the premise items) and point-in-time spot checks
(>= 10 values per source; lake sources against Lake.read_asof at the time the study treats the value as known, and
absent just before its known_ts; non-lake sources checked against the lake where they overlap, else by their own known
times). The test runs refuse to start unless out/d0.json exists with pass_core true (RB-1).

    .venv/Scripts/python.exe -W ignore -m ai_trader.research.deskaud2.d0
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta

import numpy as np
import polars as pl

from . import common as C
from . import premise as P

N_SPOT = 12


def _lake():
    from ai_trader.storage.lake import Lake

    return Lake()


def spot_bars(rng, symbols: list[str], name: str) -> dict:
    """Bybit 1h last bars: the value the panel uses equals read_asof at known_ts; absent at known_ts - 1 ms."""
    lk = _lake()
    res = []
    for s in rng.choice(symbols, N_SPOT, replace=True):
        b = lk.read_asof("bars", C.AS_OF, symbols=[s], start=datetime(2021, 1, 1, tzinfo=C.UTC),
                         filters={"venue": "bybit", "price_type": "last", "freq": "1h"}, columns=["event_ts", "close", "known_ts"])
        if b.height == 0:
            continue
        r = b.row(int(rng.integers(b.height)), named=True)
        k = r["known_ts"]
        at = lk.read_asof("bars", k, symbols=[s], start=r["event_ts"], end=r["event_ts"] + timedelta(seconds=1),
                          filters={"venue": "bybit", "price_type": "last", "freq": "1h"}, columns=["close"])
        before = lk.read_asof("bars", k - timedelta(milliseconds=1), symbols=[s], start=r["event_ts"], end=r["event_ts"] + timedelta(seconds=1),
                              filters={"venue": "bybit", "price_type": "last", "freq": "1h"}, columns=["close"])
        res.append({"symbol": str(s), "event_ts": str(r["event_ts"]), "known_ts": str(k), "close": r["close"],
                    "equal_at_known": at.height == 1 and at["close"][0] == r["close"], "absent_before": before.height == 0,
                    "known_after_close": k >= r["event_ts"] + timedelta(hours=1)})
    ok = [x for x in res if x["equal_at_known"] and x["absent_before"] and x["known_after_close"]]
    return {"source": name, "n": len(res), "pass": len(ok), "ok": len(ok) == len(res) >= 10, "rows": res}


def spot_flow1m(rng) -> dict:
    from . import tier as T

    lk = _lake()
    syms = T.crypto_symbols()
    res = []
    for _ in range(60):
        if len(res) >= N_SPOT:
            break
        s = str(rng.choice(syms))
        day = datetime(2026, 11, 7, tzinfo=C.UTC) + timedelta(days=int(rng.integers(52)))
        d = lk.read_asof("flow_1m", C.AS_OF, symbols=[s], start=day, end=day + timedelta(days=1), filters={"venue": "bybit", "category": "linear"},
                         columns=["event_ts", "spread_bps", "known_ts"]).drop_nulls("spread_bps")
        if d.height == 0:
            continue
        r = d.row(int(rng.integers(d.height)), named=True)
        k = r["known_ts"]
        at = lk.read_asof("flow_1m", k, symbols=[s], start=r["event_ts"], end=r["event_ts"] + timedelta(seconds=1),
                          filters={"venue": "bybit", "category": "linear"}, columns=["spread_bps"])
        before = lk.read_asof("flow_1m", k - timedelta(milliseconds=1), symbols=[s], start=r["event_ts"], end=r["event_ts"] + timedelta(seconds=1),
                              filters={"venue": "bybit", "category": "linear"}, columns=["spread_bps"])
        res.append({"symbol": s, "event_ts": str(r["event_ts"]), "known_ts": str(k), "lag_s": (k - r["event_ts"]).total_seconds(),
                    "equal_at_known": at.height == 1 and at["spread_bps"][0] == r["spread_bps"], "absent_before": before.height == 0})
    ok = [x for x in res if x["equal_at_known"] and x["absent_before"]]
    lags = [x["lag_s"] for x in res]
    return {"source": "flow_1m", "n": len(res), "pass": len(ok), "ok": len(ok) == len(res) >= 10, "lag_s_min_max": [min(lags), max(lags)] if lags else None,
            "rows": res, "note": "the tier rows use minutes opening <= t - 1 min; a minute is known at its known_ts (lag_s after its open)"}


def spot_funding(rng) -> dict:
    lk = _lake()
    res = []
    syms = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "HYPEUSDT", "SUIUSDT", "NVDAUSDT", "MUUSDT", "XAUUSDT", "DOGEUSDT"]
    for _ in range(N_SPOT):
        s = str(rng.choice(syms))
        d = lk.read_asof("funding", C.AS_OF + timedelta(hours=9), symbols=[s], start=datetime(2026, 9, 1, tzinfo=C.UTC), filters={"venue": "bybit"},
                         columns=["event_ts", "rate", "known_ts"])
        if d.height == 0:
            continue
        r = d.row(int(rng.integers(d.height)), named=True)
        k = r["known_ts"]
        at = lk.read_asof("funding", k, symbols=[s], start=r["event_ts"], end=r["event_ts"] + timedelta(seconds=1), filters={"venue": "bybit"}, columns=["rate"])
        before = lk.read_asof("funding", k - timedelta(milliseconds=1), symbols=[s], start=r["event_ts"], end=r["event_ts"] + timedelta(seconds=1),
                              filters={"venue": "bybit"}, columns=["rate"])
        res.append({"symbol": s, "event_ts": str(r["event_ts"]), "known_ts": str(k), "equal_at_known": at.height == 1 and at["rate"][0] == r["rate"],
                    "absent_before": before.height == 0, "known_not_before_event": k >= r["event_ts"]})
    ok = [x for x in res if x["equal_at_known"] and x["absent_before"] and x["known_not_before_event"]]
    return {"source": "lake funding (AUD-DECAY reproduction, H-AUD-DECAY-L)", "n": len(res), "pass": len(ok), "ok": len(ok) == len(res) >= 10, "rows": res}


def spot_k5(rng) -> dict:
    """Non-lake: k5-derived 1h closes against lake 1h closes on random overlap hours (the premise compared every overlap hour)."""
    from .sect import k5_hourly, labelled, lake_hourly

    syms = sorted(labelled())
    lk = lake_hourly(syms)
    res = []
    both = [s for s in syms if lk.filter(pl.col("symbol") == s).height]
    for s in rng.choice(both, 4 * N_SPOT, replace=True):
        if len(res) >= N_SPOT:
            break
        j = lk.filter(pl.col("symbol") == s).join(k5_hourly(str(s)), on="ts", suffix="_k5")
        if j.height == 0:
            continue
        r = j.row(int(rng.integers(j.height)), named=True)
        res.append({"symbol": str(s), "ts": C.iso(r["ts"]), "lake": r["close"], "k5": r["close_k5"], "equal": r["close"] == r["close_k5"]})
    ok = [x for x in res if x["equal"]]
    return {"source": "dcx k5 (5m klines -> 1h)", "n": len(res), "pass": len(ok), "ok": len(ok) == len(res) >= 10, "rows": res,
            "k5_end": "2026-12-18; no k5 bar after the AS_OF is used"}


def spot_binance(rng) -> dict:
    """Non-lake: Binance funding read-outs use only prints with calc_ts <= t + 60 s; realised windows only prints after t."""
    from . import decay as D

    res = []
    syms = D.symbols()
    for s in rng.choice(syms, N_SPOT, replace=False):
        ts, kt, r = D.series(str(s))
        idx = np.flatnonzero((ts % C.DAY == 0) & (ts - ts[0] >= D.WIN90))
        if not len(idx):
            continue
        i = int(rng.choice(idx))
        t = int(ts[i])
        lo = np.searchsorted(ts, t - D.WIN90, "right")
        win_known = int(kt[lo:i + 1].max())
        k24 = np.searchsorted(ts, t + C.DAY, "right")
        res.append({"symbol": str(s), "t": C.iso(t), "window_max_calc_ts_minus_t_s": (win_known - t) / 1000,
                    "window_ok": win_known <= t + D.KNOWN_LAG, "realised_after_t": bool((ts[i + 1:k24] > t).all())})
    ok = [x for x in res if x["window_ok"] and x["realised_after_t"]]
    return {"source": "binance funding (relx)", "n": len(res), "pass": len(ok), "ok": len(ok) == len(res) >= 10, "rows": res}


def spot_lines(rng) -> dict:
    """live_nn printed lines: data_max_ts and the field's state_known_ts are <= the line's as_of."""
    from . import fld as F

    lines = F.printed_lines()
    res = []
    for x in rng.choice(np.array(lines, dtype=object), N_SPOT, replace=False):
        a = datetime.fromisoformat(x["as_of"])
        dm = datetime.fromisoformat(x["data_max_ts"]) if x.get("data_max_ts") else None
        sk = datetime.fromisoformat(x["field"]["state_known_ts"].replace(" ", "T")) if x["field"].get("state_known_ts") else None
        res.append({"id": x["id"], "as_of": x["as_of"], "data_max_le_as_of": dm is None or dm <= a, "state_known_le_as_of": sk is not None and sk <= a,
                    "fit_after_as_of": x["field"].get("fit_after_as_of")})
    ok = [x for x in res if x["data_max_le_as_of"] and x["state_known_le_as_of"]]
    return {"source": "data/journal/live_nn field lines", "n": len(res), "pass": len(ok), "ok": len(ok) == len(res) >= 10, "rows": res}


def main() -> None:
    rng = np.random.default_rng(C.SEED)
    out = {"run_at": datetime.now(C.UTC).isoformat()}
    ps = C.load("premise_sect.json")
    pf = C.load("premise_fld.json")
    pt = C.load("premise_tier.json")
    pdc = C.load("premise_decay.json")
    j = P.journal_sectors()
    cc = P.corr_cache_repro()
    out["repro"] = {
        "journal_sector_labels": {"n": j["decisions"], "match_effective": j["match_effective"], "ok": j["match_effective"] == j["decisions"] > 0},
        "corr_cache": {"n": cc["reproduced"], "max_abs_diff": cc["max_abs_diff"], "ok": cc["reproduced"] >= 3 and (cc["max_abs_diff"] or 1) < 1e-9},
        "k5_vs_lake_every_overlap_hour": {"share_equal": ps["k5_vs_lake"]["share_equal"], "ok": ps["k5_vs_lake"]["share_equal"] == 1.0},
        "field_lines_replay": _field_replay(),
        "tier_rust_cases": {"ok": pt["rust_cases_tiers_from_rank_and_turnover"]["match"] == pt["rust_cases_tiers_from_rank_and_turnover"]["n"]},
        "decay_xs_repro": {"n": pdc["xs_repro"]["tokens"], "equal": pdc["xs_repro"]["equal"], "ok": pdc["xs_repro"]["equal"] == pdc["xs_repro"]["tokens"] >= 3},
    }
    out["pit"] = {"bars_1h_labelled": spot_bars(rng, sorted(set(C.effective_sectors()) & set(_lake_syms())), "lake bars 1h (AUD-SECT panel)"),
                  "bars_1h_btc_truth": spot_bars(rng, [C.BTC], "lake BTC bars 1h (AUD-FLD truth)"),
                  "flow_1m": spot_flow1m(rng), "funding": spot_funding(rng), "k5": spot_k5(rng), "binance": spot_binance(rng),
                  "live_nn_lines": spot_lines(rng)}
    out["pass_repro"] = all(v["ok"] for v in out["repro"].values())
    out["pass_pit"] = all(v["ok"] for v in out["pit"].values())
    out["pass_core"] = out["pass_repro"] and out["pass_pit"]
    C.save("d0.json", out)
    print(json.dumps(C.jsonable({k: v for k, v in out.items() if k != "pit"}), indent=1))
    print({k: (v["n"], v["pass"], v["ok"]) for k, v in out["pit"].items()})


def _field_replay() -> dict:
    from . import fld as F

    lines = F.printed_lines()
    fr = F.frame(datetime.fromisoformat(lines[-1]["as_of"]) + timedelta(minutes=1))
    r = F.replay_lines(lines, fr)
    return {"n": r["lines"], "equal": r["equal_to_1e-6"], "max_abs_diff": r["max_abs_diff"], "catch_up_lines": r["catch_up_lines_data_cutoff_30min_before_as_of"],
            "unequal": r["unequal_examples"], "ok": r["equal_to_1e-6"] == r["lines"]}


def _lake_syms() -> list[str]:
    from .sect import lake_hourly

    return lake_hourly(sorted(C.effective_sectors()))["symbol"].unique().to_list()


def require() -> dict:
    """RB-1 gate for the test runs."""
    p = C.OUT / "d0.json"
    if not p.is_file():
        raise SystemExit("RB-1: run deskaud2.d0 first")
    d = json.loads(p.read_text(encoding="utf-8"))
    if not d.get("pass_core"):
        raise SystemExit("RB-1: D-DESKAUD2-0 did not pass; no target statistic is computed")
    return d


if __name__ == "__main__":
    main()
