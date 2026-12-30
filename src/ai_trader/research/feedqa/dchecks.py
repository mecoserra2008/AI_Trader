"""FEEDQA exact checks (descriptive; registered at 2acde3c): D-OPTHIST-QA, D-ALTSERIES-PIT, D-COTX-QA, D-COT-ASOF,
D-LATER-FEEDS. Bookkeeping code following the registered methods; nothing here changes a feed, a reader or a file outside
data/research/feedqa/.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.feedqa.dchecks [opthist|altseries|cotx|cot|later_feeds ...]

The option history is opened READ-ONLY ('rb' and polars / pyarrow readers); stat (size, mtime_ns) of every file is taken
before and after and compared.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import sys
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import numpy as np

from . import common as C

RUN_AT = datetime.now(UTC)


def _ms(t: datetime) -> int:
    return int(t.timestamp() * 1000)


# ======================================================================================== D-OPTHIST-QA
def _stat_all() -> dict[str, tuple[int, int]]:
    out = {}
    for d in C.OPT_DIRS:
        base = C.ROOT / "data" / "research" / d
        for p in base.rglob("*"):
            if p.is_file():
                st = p.stat()
                out[str(p.relative_to(C.ROOT / "data" / "research")).replace("\\", "/")] = (st.st_size, st.st_mtime_ns)
    return out


def _sha_ro(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:                                   # read-only
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


_INST = re.compile(r"^(BTC|ETH)-(\d{1,2})([A-Z]{3})(\d{2})-(\d+(?:d\d+)?)-([CP])$")
_MON = {m: i + 1 for i, m in enumerate(("JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"))}


def parse_instrument(s: str) -> tuple[date, float, str] | None:
    """'BTC-27DEC24-100000-C' -> (2024-12-27, 100000.0, 'C'); None if the name does not parse (unit-tested)."""
    m = _INST.match(s)
    if not m:
        return None
    d = date(2000 + int(m.group(4)), _MON[m.group(3)], int(m.group(2)))
    return d, float(m.group(5).replace("d", ".")), m.group(6)


def _perp_close() -> dict[str, dict[int, float]]:
    import polars as pl

    from ai_trader.storage.lake import Lake

    out = {}
    for coin in ("BTC", "ETH"):
        b = Lake().read_asof("bars", C.DATA_ASOF, symbols=[f"{coin}-PERPETUAL"], filters={"venue": "deribit", "freq": "1h", "price_type": "last"},
                             columns=["event_ts", "close"])
        out[coin] = dict(zip(b["event_ts"].cast(pl.Datetime("ms", "UTC")).cast(pl.Int64).to_list(), b["close"].to_list(), strict=True))
    return out


def _month_qa(p: Path, coin: str, man: dict, perp: dict[int, float]) -> dict:
    import polars as pl

    d = pl.read_parquet(p)                                     # read-only
    ym = p.stem.split("_")[1]
    y, m = int(ym[:4]), int(ym[5:])
    start = datetime(y, m, 1, tzinfo=UTC)
    end = datetime(y + (m == 12), m % 12 + 1, 1, tzinfo=UTC)
    hours_in_month = int((end - start).total_seconds() // 3600)
    hr = d["hour"].cast(pl.Datetime("ms", "UTC")).cast(pl.Int64).to_numpy()
    lts = d["last_ts"].to_numpy()
    inst = d["instrument"].to_list()
    parsed = [parse_instrument(s) for s in inst]
    bad_parse = sum(x is None for x in parsed)
    exp = d["expiry"].to_list()
    strike = d["strike"].to_numpy()
    cp = d["cp"].to_list()
    mismatch = sum(1 for x, e, k, c in zip(parsed, exp, strike, cp, strict=True) if x is not None and (x[0] != e or abs(x[1] - k) > 1e-9 or x[2] != c))
    exp_ms = np.array([_ms(datetime(e.year, e.month, e.day, 8, tzinfo=UTC)) for e in exp])
    after_exp = int(np.sum(hr >= exp_ms))
    pr = {c: d[c].to_numpy() for c in ("last_price", "vwap", "first_price", "min_price", "max_price", "last_mark", "last_index", "last_iv")}
    eps = 1e-12
    incons = int(np.sum((pr["min_price"] > np.minimum.reduce([pr["first_price"], pr["last_price"], pr["vwap"]]) + eps)
                        | (pr["max_price"] < np.maximum.reduce([pr["first_price"], pr["last_price"], pr["vwap"]]) - eps)))
    nonpos = {c: int(np.sum(~(pr[c] > 0))) for c in ("last_price", "last_mark", "last_index")}
    iv = pr["last_iv"]
    iv_out = int(np.sum(~((iv > 0) & (iv <= 500))))
    # hourly index: median last_index per hour
    g = (d.with_columns(pl.col("hour").cast(pl.Datetime("ms", "UTC")).cast(pl.Int64).alias("h")).filter(pl.col("last_index") > 0)
         .group_by("h").agg(pl.col("last_index").median().alias("med")).sort("h"))
    uh, med = g["h"].to_numpy(), g["med"].to_numpy()
    steps = int(np.sum(np.abs(np.diff(np.log(med))) > 0.05)) if len(med) > 1 else None
    pc = perp
    dif = [abs(math.log(v / pc[h])) for h, v in zip(uh.tolist(), med.tolist(), strict=True) if h in pc and v > 0 and pc[h] > 0]
    uh = np.unique(hr)
    grid = {g: float(np.mean(np.mod(strike, g) == 0)) for g in (1000, 500, 250, 100, 50, 25)}
    dup = d.height - d.select("instrument", "hour").unique().height
    mm = man.get(ym, {})
    return {"file": p.name, "rows": d.height, "manifest_rows": mm.get("rows"), "trades": int(d["n"].sum()), "manifest_trades": mm.get("trades"),
            "manifest_complete": mm.get("complete"), "hours_with_rows": len(uh), "hours_in_month": hours_in_month,
            "missing_hours": hours_in_month - len(uh), "duplicate_instrument_hour": dup,
            "last_ts_outside_hour": int(np.sum((lts < hr) | (lts >= hr + 3_600_000))), "bad_instrument_name": bad_parse,
            "name_vs_columns_mismatch": mismatch, "trade_at_or_after_expiry_0800": after_exp, "cp_not_CP": sum(c not in ("C", "P") for c in cp),
            "price_order_inconsistent": incons, "nonpositive": nonpos, "iv_outside_0_500": iv_out, "iv_max": float(np.nanmax(iv)) if len(iv) else None,
            "strike_grid_share": grid, "index_steps_gt_5pct": steps, "index_vs_perp_hours": len(dif),
            "index_vs_perp_median_abs_ln": float(np.median(dif)) if dif else None, "index_vs_perp_share_gt_1pct": float(np.mean(np.array(dif) > 0.01)) if dif else None}


def opthist() -> dict:
    man = [json.loads(x) for x in C.OPT_MANIFEST.read_text(encoding="utf-8").splitlines() if x.strip()]
    msha = C.sha_file(C.OPT_MANIFEST)
    before = _stat_all()
    C.log("opthist: hashing", len(man), "files")
    bad, missing = [], []
    for r in man:
        p = C.ROOT / "data" / "research" / r["path"]
        if not p.is_file():
            missing.append(r["path"])
            continue
        st = p.stat()
        if st.st_size != r["bytes"] or _sha_ro(p) != r["sha256"]:
            bad.append({"path": r["path"], "bytes": st.st_size, "manifest_bytes": r["bytes"]})
    listed = {r["path"] for r in man}
    extra = sorted(k for k in before if k not in listed)
    C.log("opthist: per-month QA")
    perp = _perp_close()
    months = {}
    for folder, coin in (("options", "BTC"), ("options_eth", "ETH")):
        base = C.ROOT / "data" / "research" / folder
        mj = json.loads((base / "manifest.json").read_text(encoding="utf-8")).get("months", {})
        for p in sorted(base.glob(f"{coin.lower()}_*.parquet")):
            months[f"{folder}/{p.name}"] = _month_qa(p, coin, mj, perp[coin])
    after = _stat_all()
    changed = sorted(k for k in before if after.get(k) != before[k])
    hours_year = {}
    for k, v in months.items():
        y = k.split("_")[-1][:4]
        key = f"{'BTC' if k.startswith('options/') else 'ETH'}_{y}"
        hours_year[key] = hours_year.get(key, 0) + v["hours_with_rows"]
    tot = {f: sum(v[f] if isinstance(v[f], int) else 0 for v in months.values()) for f in
           ("duplicate_instrument_hour", "last_ts_outside_hour", "bad_instrument_name", "name_vs_columns_mismatch", "trade_at_or_after_expiry_0800",
            "cp_not_CP", "price_order_inconsistent", "iv_outside_0_500")}
    tot["rows_ne_manifest"] = sum(1 for v in months.values() if v["manifest_rows"] is not None and v["rows"] != v["manifest_rows"])
    tot["trades_ne_manifest"] = sum(1 for v in months.values() if v["manifest_trades"] is not None and v["trades"] != v["manifest_trades"])
    tot["months_without_manifest_row"] = sum(1 for v in months.values() if v["manifest_rows"] is None)
    tot["nonpositive_any"] = sum(sum(v["nonpositive"].values()) for v in months.values())
    res = {"manifest_sha256": msha, "manifest_sha_ok": msha == C.OPT_MANIFEST_SHA, "manifest_files": len(man), "hash_mismatch": bad,
           "missing": missing, "extra_on_disk": extra, "match": not bad and not missing, "stat_unchanged": not changed and before.keys() == after.keys(),
           "stat_changed": changed, "months": months, "hours_per_year": hours_year, "totals": tot}
    C.save("d_opthist.json", res)
    return res


# ======================================================================================== D-ALTSERIES-PIT
SOURCES = ("alternative_me", "defillama", "deribit", "deribit_svi", "fred")


def _con():
    import duckdb

    con = duckdb.connect()
    con.execute("SET threads=1")
    con.execute("SET TimeZone='UTC'")
    con.execute("SET memory_limit='350MB'")
    con.execute("SET preserve_insertion_order=false")
    return con


def _src(s: str) -> str:
    return f"read_parquet('{(C.ROOT / 'data' / 'lake' / 'alt_series' / f'source={s}').as_posix()}/**/*.parquet', hive_partitioning=true, union_by_name=true)"


def _alt_stats(con) -> dict:
    run = RUN_AT.isoformat()
    out = {}
    for s in SOURCES:
        q = lambda x: con.execute(x).fetchall()  # noqa: E731
        src = _src(s)
        per = q(f"""SELECT series_id, count(*) n, count(DISTINCT entity) ent, min(event_ts)::VARCHAR, max(event_ts)::VARCHAR, max(known_ts)::VARCHAR,
                    min(epoch_ms(known_ts) - epoch_ms(event_ts)), max(epoch_ms(known_ts) - epoch_ms(event_ts)),
                    sum(CASE WHEN known_ts < event_ts THEN 1 ELSE 0 END),
                    sum(CASE WHEN event_ts > TIMESTAMPTZ '{run}' THEN 1 ELSE 0 END),
                    sum(CASE WHEN event_ts > TIMESTAMPTZ '{run}' AND known_ts <= TIMESTAMPTZ '{run}' THEN 1 ELSE 0 END),
                    count(DISTINCT vintage), any_value(pit_quality)
                    FROM {src} GROUP BY 1 ORDER BY 1""")
        keys = q(f"SELECT count(*) FROM (SELECT 1 FROM {src} GROUP BY series_id, entity, event_ts)")[0][0]
        kk = q(f"SELECT count(*) FROM (SELECT 1 FROM {src} GROUP BY series_id, entity, event_ts, known_ts)")[0][0]
        kr = q(f"SELECT count(*) FROM (SELECT 1 FROM {src} GROUP BY series_id, entity, event_ts, known_ts, value, vintage, pit_quality)")[0][0]
        n = sum(r[1] for r in per)
        lag = q(f"""SELECT series_id, epoch_ms(known_ts) - epoch_ms(event_ts) lag, count(*) FROM {src} GROUP BY 1, 2
                    QUALIFY row_number() OVER (PARTITION BY series_id ORDER BY count(*) DESC) <= 3 ORDER BY 1, 3 DESC""") if s != "fred" else []
        out[s] = {"rows": n, "keys": keys, "duplicate_key_rows": n - keys, "exact_duplicate_rows": n - kr, "key_known_ties_other_content": kr - kk,
                  "series": [dict(zip(("series_id", "rows", "entities", "first_event", "last_event", "last_known", "min_lag_ms", "max_lag_ms",
                                       "known_before_event", "event_after_run", "event_after_run_known_at_run", "vintages", "pit_quality"), r, strict=True)) for r in per],
                  "top_lags_ms": [list(r) for r in lag]}
    return out


def _reference(df, as_of_ms: int):
    """Brute-force PIT pick: rows known <= as_of; per key the latest known_ts, ties by vintage then value (DESC, NULLS LAST)."""
    import polars as pl

    d = df.filter(pl.col("k") <= as_of_ms).sort(["k", "vintage", "value"], descending=True, nulls_last=True)
    return d.unique(subset=["entity", "e"], keep="first", maintain_order=True)


def _replay_read_asof(con, rng) -> dict:
    import polars as pl

    from ai_trader.storage.lake import Lake

    lake = Lake()
    lake.con.execute("SET memory_limit = '250MB'")      # this process's connection only (no storage code changed)
    lake.con.execute("SET threads = 1")
    out, viol = {}, []
    plan = []
    floor = _ms(datetime(1990, 1, 1, tzinfo=UTC))
    for s in SOURCES:
        sids = [r[0] for r in con.execute(f"SELECT DISTINCT series_id FROM {_src(s)} ORDER BY 1").fetchall()]
        for sid in sids:
            plan.append((s, sid, (4 if sid in ("ANFCI", "NFCI") else 8) if s == "fred" else 30))
    for s, sid, n in plan:
        raw = pl.from_arrow(con.execute(f"""SELECT entity, epoch_ms(event_ts) e, epoch_ms(known_ts) k, value, vintage FROM {_src(s)}
                                             WHERE series_id = ?""", [sid]).to_arrow_table())
        k0, k1 = max(int(raw["k"].min()), floor), min(int(raw["k"].max()), _ms(C.DATA_ASOF))
        k0 = min(k0, k1)
        grid = sorted({int(x) for x in rng.uniform(k0, k1, n - 2)} | {k1, _ms(C.DATA_ASOF)})
        stats = {"as_of": len(grid), "rows_returned": 0, "known_after": 0, "event_after": 0, "dup_keys": 0, "ref_key_mismatch": 0, "ref_value_mismatch": 0}
        for a in grid:
            at = datetime(1970, 1, 1, tzinfo=UTC) + timedelta(milliseconds=a)
            got = lake.read_asof("alt_series", at, filters={"source": s, "series_id": sid}, columns=["entity", "event_ts", "value", "vintage", "known_ts"])
            g = got.with_columns(pl.col("event_ts").cast(pl.Datetime("ms", "UTC")).cast(pl.Int64).alias("e"),
                                 pl.col("known_ts").cast(pl.Datetime("ms", "UTC")).cast(pl.Int64).alias("k"))
            stats["rows_returned"] += g.height
            ka, ea = int((g["k"] > a).sum()), int((g["e"] > a).sum())
            dk = g.height - g.select("entity", "e").unique().height
            ref = _reference(raw, a)
            j = ref.join(g.select("entity", "e", pl.col("value").alias("v_got"), pl.col("k").alias("k_got")), on=["entity", "e"], how="full", coalesce=True)
            km = int(j["k"].is_null().sum() + j["k_got"].is_null().sum())
            both = j.filter(pl.col("k").is_not_null() & pl.col("k_got").is_not_null())
            vm = int((~((both["value"] == both["v_got"]) | (both["value"].is_null() & both["v_got"].is_null()) | (both["value"].is_nan() & both["v_got"].is_nan()))).sum()) if both.height else 0
            stats["known_after"] += ka
            stats["event_after"] += ea
            stats["dup_keys"] += dk
            stats["ref_key_mismatch"] += km
            stats["ref_value_mismatch"] += vm
            if (ka or ea or dk) and len(viol) < 20:
                viol.append({"source": s, "series": sid, "as_of": at.isoformat(), "known_after": ka, "event_after": ea, "dup_keys": dk})
        out[f"{s}/{sid}"] = stats
        C.log("replay", s, sid, stats["as_of"], stats["known_after"], stats["event_after"], stats["dup_keys"], stats["ref_key_mismatch"], stats["ref_value_mismatch"])
        del raw
    tot = {k: sum(v[k] for v in out.values()) for k in ("as_of", "rows_returned", "known_after", "event_after", "dup_keys", "ref_key_mismatch", "ref_value_mismatch")}
    return {"per_series": out, "totals": tot, "violations": viol}


def _replay_readers(rng) -> dict:
    from ai_trader.desk import news as N
    from ai_trader.live import players as P
    from ai_trader.storage.lake import Lake

    lake = Lake()
    t0, t1 = datetime(2021, 4, 1, tzinfo=UTC).timestamp(), C.DATA_ASOF.timestamp()
    dv = {"n": 0, "ok": 0, "ts_after_as_of": 0, "examples": []}
    fg = {"n": 0, "ok": 0, "day_after_as_of_date": 0, "stamp_after_as_of": 0, "examples": []}
    for i in range(200):
        a = datetime.fromtimestamp(float(rng.uniform(t0, t1)), UTC).replace(microsecond=0)
        r = P.dvol(("BTCUSDT", "ETHUSDT")[i % 2], a, lake)
        dv["n"] += 1
        if r.get("status") == "ok":
            dv["ok"] += 1
            if datetime.fromisoformat(r["ts"]) > a:
                dv["ts_after_as_of"] += 1
                dv["examples"].append(a.isoformat())
        b = datetime.fromtimestamp(float(rng.uniform(datetime(2018, 3, 1, tzinfo=UTC).timestamp(), t1)), UTC).replace(microsecond=0)
        f = N.fear_greed(lake, b)
        fg["n"] += 1
        if f.get("status") == "ok":
            fg["ok"] += 1
            if date.fromisoformat(f["day"]) > b.date():
                fg["day_after_as_of_date"] += 1
            if datetime.fromisoformat(f["day"]).replace(tzinfo=UTC) + timedelta(hours=1) > b:
                fg["stamp_after_as_of"] += 1
                fg["examples"].append(b.isoformat())
    return {"players.dvol": dv, "news.fear_greed": fg}


_PART = re.compile(r"^part-(\d{13})-[0-9a-f]{8}\.parquet$")


def _late_arrivals(con) -> dict:
    import polars as pl

    live0 = _ms(datetime(2026, 11, 15, tzinfo=UTC))
    out = {}
    fng_first = {}
    for s in ("alternative_me", "defillama", "deribit", "deribit_svi"):
        base = C.ROOT / "data" / "lake" / "alt_series" / f"source={s}"
        files = sorted(base.rglob("*.parquet"))
        reg = [(p, int(_PART.match(p.name).group(1))) for p in files if _PART.match(p.name)]
        first: dict[tuple, tuple[int, int]] = {}
        for p, w in reg:
            d = pl.read_parquet(p, columns=["series_id", "entity", "event_ts", "known_ts"])
            d = d.with_columns(pl.col("event_ts").cast(pl.Datetime("ms", "UTC")).cast(pl.Int64).alias("e"),
                               pl.col("known_ts").cast(pl.Datetime("ms", "UTC")).cast(pl.Int64).alias("k")).filter(pl.col("e") >= live0)
            for sid, ent, e, k in zip(d["series_id"].to_list(), d["entity"].to_list(), d["e"].to_list(), d["k"].to_list(), strict=True):
                key = (sid, ent, e)
                if key not in first or w < first[key][0]:
                    first[key] = (w, k)
        live_rows = con.execute(f"""SELECT series_id, count(*) FROM (SELECT DISTINCT series_id, entity, event_ts FROM {_src(s)}
                                    WHERE event_ts >= TIMESTAMPTZ '2026-11-15 00:00:00+00') GROUP BY 1""").fetchall()
        per = {}
        for sid, nlive in live_rows:
            lags = np.array([(w - k) / 60000 for (si, _, _), (w, k) in first.items() if si == sid])
            per[sid] = {"live_keys": nlive, "with_regular_file_write": len(lags),
                        "write_minus_known_min": {q: float(np.quantile(lags, q)) for q in (0.5, 0.9, 0.99)} if len(lags) else None,
                        "max_min": float(lags.max()) if len(lags) else None, "share_gt_5min": float(np.mean(lags > 5)) if len(lags) else None,
                        "share_gt_60min": float(np.mean(lags > 60)) if len(lags) else None, "n_gt_60min": int(np.sum(lags > 60)) if len(lags) else 0,
                        "written_before_known": int(np.sum(lags < 0)) if len(lags) else 0}
        out[s] = {"files": len(files), "regular_files": len(reg), "series": per}
        if s == "alternative_me":
            fng_first = {datetime.fromtimestamp(e / 1000, UTC).date().isoformat(): round((w - e) / 3_600_000, 3) for (_, _, e), (w, _) in sorted(first.items())}
    return {"per_source": out, "fng_first_write_hours_after_stamp": fng_first}


def _fred(con) -> dict:
    run = RUN_AT.isoformat()
    rows = con.execute(f"""WITH f AS (SELECT series_id, event_ts, min(known_ts) k1 FROM {_src('fred')} GROUP BY 1, 2)
                           SELECT series_id, count(*) events, sum(CASE WHEN k1 > event_ts + INTERVAL 400 DAY THEN 1 ELSE 0 END) backfilled,
                                  min(k1)::VARCHAR first_known, sum(CASE WHEN event_ts > TIMESTAMPTZ '{run}' THEN 1 ELSE 0 END) proj_events
                           FROM f GROUP BY 1 ORDER BY 1""").fetchall()
    v = dict(con.execute(f"SELECT series_id, count(DISTINCT vintage) FROM {_src('fred')} GROUP BY 1").fetchall())
    per = [{"series_id": r[0], "events": r[1], "backfilled_events": r[2], "first_known": r[3], "projection_events": r[4], "vintages": v.get(r[0])} for r in rows]
    latest_only = [p["series_id"] for p in per if p["vintages"] == 1]
    first_vintage_only = [p["series_id"] for p in per if p["vintages"] and p["vintages"] >= 0.95 * p["events"] and p["backfilled_events"] == 0]
    return {"per_series": per, "single_vintage_series": latest_only, "one_vintage_per_event_series": first_vintage_only,
            "backfilled_total": sum(p["backfilled_events"] for p in per)}


READERS_FRED = {   # static audit (src/ only); 'filters_known' is read from the code text, the note is the auditor's reading
    "src/ai_trader/research/intake2/alloc.py": "known_ts <= as_of, latest known per observation (asof_series)",
    "src/ai_trader/research/macrosp_data.py": "macro_models' Vintages construction (known_ts rows plus pseudo first-vintage copies at a release-lag rule)",
    "src/ai_trader/research/macro_models.py": "Vintages: known_ts per row; pseudo-real-time copies of the FIRST AVAILABLE vintage at period end + LAG_DAYS when earlier than that vintage (flagged pseudo)",
    "src/ai_trader/research/xmacro/data.py": "nfci_rows: vintage rows by known_ts (checked against Lake.read_asof under D-XMAC-0)",
    "src/ai_trader/research/data_quality.py": "QA counts only",
    "src/ai_trader/research/tr_study.py": "counts with known_ts <= AS_OF (deribit / alternative_me only)",
    "src/ai_trader/research/nne/alt.py": "non-FRED series only; values ordered by known_ts",
    "src/ai_trader/research/wms_analysis.py": "deribit DVOL only; ordered by known_ts",
}


def altseries() -> dict:
    con = _con()
    C.log("altseries: stats")
    st = _alt_stats(con)
    C.log("altseries: read_asof replay")
    rp = _replay_read_asof(con, np.random.default_rng(C.SEED + 300))
    C.log("altseries: live readers")
    rd = _replay_readers(np.random.default_rng(C.SEED + 301))
    C.log("altseries: late arrivals")
    la = _late_arrivals(con)
    fr = _fred(con)
    readers = {p: {"note": n, "mentions_known_ts": "known_ts" in (C.ROOT / p).read_text(encoding="utf-8")} for p, n in READERS_FRED.items()}
    bug = bool(rp["totals"]["known_after"] or rp["totals"]["event_after"] or rp["totals"]["dup_keys"]
               or rd["players.dvol"]["ts_after_as_of"] or rd["news.fear_greed"]["stamp_after_as_of"])
    res = {"run_at": RUN_AT, "stats": st, "read_asof_replay": rp, "readers_replay": rd, "late_arrivals": la, "fred": fr, "direct_readers": readers,
           "bug": bug}
    C.save("d_altseries.json", res)
    return res


# ======================================================================================== D-COTX-QA
def _cotx_one(p: Path) -> dict:
    import polars as pl

    d = pl.read_parquet(p).sort("date")
    dt = [x.date() if isinstance(x, datetime) else x for x in d["date"].to_list()]
    o, h, l_, c = (d[k].cast(pl.Float64).to_numpy() for k in ("open", "high", "low", "close"))
    v = d["volume"].to_numpy() if "volume" in d.columns else np.zeros(len(c))
    n = len(c)
    nan = int(np.sum(~np.isfinite(o) | ~np.isfinite(h) | ~np.isfinite(l_) | ~np.isfinite(c)))
    nonpos = int(np.sum((o <= 0) | (h <= 0) | (l_ <= 0) | (c <= 0)))
    with np.errstate(invalid="ignore"):
        incons = int(np.sum((h < np.maximum(o, c) - 1e-9) | (l_ > np.minimum(o, c) + 1e-9) | (l_ > h + 1e-9)))
        flat = int(np.sum((o == h) & (h == l_) & (l_ == c)))
    runs, cur, longest = 0, 1, 1
    for i in range(1, n):
        if c[i] == c[i - 1]:
            cur += 1
        else:
            if cur >= 3:
                runs += 1
            cur = 1
        longest = max(longest, cur)
    if cur >= 3:
        runs += 1
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.r_[np.nan, np.diff(np.log(c))]
    jumps, biggest = [], 0.0
    for i in range(61, n):
        sd = np.nanstd(r[i - 60:i])
        if np.isfinite(r[i]) and sd > 0 and abs(r[i]) > 4 * sd:
            jumps.append(i)
            biggest = max(biggest, abs(r[i]))
    dec = []
    for i in range(1, n - 1):
        if c[i - 1] > 0 and c[i] > 0 and c[i + 1] > 0 and abs(math.log(c[i] / c[i - 1])) > math.log(5) and abs(math.log(c[i + 1] / c[i - 1])) < 0.1:
            dec.append(dt[i].isoformat())
    oprev, gaps = {}, {}
    for i in range(1, n):
        k = f"{dt[i].year}H{1 + (dt[i].month > 6)}"
        a = oprev.setdefault(k, [0, 0])
        a[1] += 1
        a[0] += bool(np.isfinite(o[i]) and abs(o[i] - c[i - 1]) <= 1e-9 * max(abs(c[i - 1]), 1))
        if o[i] > 0 and c[i - 1] > 0 and c[i] > 0:
            gaps.setdefault(k, []).append((abs(math.log(o[i] / c[i - 1])), abs(math.log(c[i] / o[i]))))
    zero_vol = {}
    for x, vv in zip(dt, v, strict=True):
        if vv == 0:
            zero_vol[x.year] = zero_vol.get(x.year, 0) + 1
    dates = d["date"].to_list()
    return {"rows": n, "first": dt[0], "last": dt[-1], "duplicate_dates": n - len(set(dates)), "weekend_dates": sum(x.weekday() >= 5 for x in dt),
            "nan_rows": nan, "nonpositive_rows": nonpos, "ohlc_inconsistent": incons, "open_eq_high_eq_low_eq_close": flat,
            "stale_close_runs_ge3": runs, "longest_equal_close_run": longest, "jumps_gt_4sd": len(jumps), "largest_jump_abs_ln": biggest,
            "jump_dates_last5": [dt[i].isoformat() for i in jumps[-5:]], "decimal_error_dates": dec,
            "open_eq_prev_close_share": {k: round(a[0] / a[1], 4) for k, a in sorted(oprev.items()) if k >= "2023"}, "zero_volume_by_year": zero_vol,
            "gap_share_of_day_move": {k: round(float(np.median([g[0] for g in v]) / max(np.median([g[1] for g in v]), 1e-12)), 3)
                                      for k, v in sorted(gaps.items()) if k >= "2023"}}


def cotx() -> dict:
    per = {p.stem: _cotx_one(p) for p in sorted(C.COTX.glob("*.parquet"))}
    fut = [k for k in per if k.endswith("_F")]
    brk = {}
    for k in fut:
        s = per[k]["open_eq_prev_close_share"]
        g = per[k]["gap_share_of_day_move"]
        brk[k] = {h: (s.get(h), g.get(h)) for h in ("2024H1", "2024H2", "2025H1", "2025H2", "2026H1", "2026H2")}
    res = {"markets": per, "futures_open_eq_prev_close": brk,
           "summary": {"markets": len(per), "with_ohlc_inconsistent": {k: v["ohlc_inconsistent"] for k, v in per.items() if v["ohlc_inconsistent"]},
                       "with_decimal_errors": {k: v["decimal_error_dates"] for k, v in per.items() if v["decimal_error_dates"]},
                       "with_duplicate_dates": sum(v["duplicate_dates"] > 0 for v in per.values()),
                       "with_weekend_dates": {k: v["weekend_dates"] for k, v in per.items() if v["weekend_dates"]},
                       "with_nonpositive": {k: v["nonpositive_rows"] for k, v in per.items() if v["nonpositive_rows"]},
                       "longest_stale_run": max((v["longest_equal_close_run"], k) for k, v in per.items()),
                       "last_dates": sorted({str(v["last"]) for v in per.values()})}}
    C.save("d_cotx.json", res)
    return res


# ======================================================================================== D-COT-ASOF
COT_SCAN_DIRS = ("src", "scripts")


def cot() -> dict:
    import polars as pl

    from ai_trader.research import cotx_data as X

    sets = {}
    allrep = set()
    for p in sorted((C.ROOT / "data" / "raw" / "cftc").glob("*.parquet")):
        d = pl.read_parquet(p, columns=["report_date_as_yyyy_mm_dd", "cftc_contract_market_code"])
        reps = sorted({date.fromisoformat(str(x)[:10]) for x in d["report_date_as_yyyy_mm_dd"].to_list()})
        allrep |= set(reps)
        wd = {}
        for r in reps:
            wd[r.strftime("%a")] = wd.get(r.strftime("%a"), 0) + 1
        sets[p.stem] = {"rows": d.height, "reports": len(reps), "first": reps[0], "last": reps[-1], "weekdays": wd}
    lag, shifted, early3, shut, twice = {}, 0, [], 0, 0
    for r in sorted(allrep):
        rel, sh = X.release_date(r)
        k = (rel - r).days
        lag[k] = lag.get(k, 0) + 1
        shifted += sh
        in_shut = any(a <= r <= b for a, b in X.SHUTDOWNS)
        shut += in_shut
        twice += r >= date(2026, 12, 14)
        if r + timedelta(days=3) < rel or in_shut:
            early3.append({"report": r.isoformat(), "release_rule": rel.isoformat(), "shutdown": in_shut})
    # v11u.common.cot_oi_table's yearly pick: last report with report + 3 <= Dec 31 (Y - 1) vs last with release_date <= Dec 31
    picks = {}
    srt = sorted(allrep)
    for y in range(2001, 2028):
        cut = date(y - 1, 12, 31)
        a = [r for r in srt if r + timedelta(days=3) <= cut]
        b = [r for r in srt if X.release_date(r)[0] <= cut and not any(s0 <= r <= s1 for s0, s1 in X.SHUTDOWNS)]
        if a and b and a[-1] != b[-1]:
            picks[y] = {"report_plus_3": a[-1].isoformat(), "release_rule": b[-1].isoformat()}
    snaps = {}
    for p in sorted((C.ROOT / "data" / "cftc").glob("*.parquet")):
        d = pl.read_parquet(p)
        rep = {str(x) for x in d["report"].to_list()}
        kn = {str(x) for x in d["known"].to_list()}
        snaps[p.name] = {"report": sorted(rep), "known": sorted(kn),
                         "release_rule": sorted({X.release_date(date.fromisoformat(r[:10]))[0].isoformat() for r in rep})}
    readers = {}
    pat = re.compile(r"report_date_as_yyyy_mm_dd|data/raw/cftc|\"cftc\"|/ \"cftc\"")
    rel_pat = re.compile(r"release_date|timedelta\(days=3\)|Timedelta\(days=3\)|\bknown\b|\brelease\b|rel_|known_ts")
    for d0 in COT_SCAN_DIRS:
        for p in (C.ROOT / d0).rglob("*.py"):
            if "feedqa" in p.parts:
                continue
            t = p.read_text(encoding="utf-8", errors="replace")
            if pat.search(t):
                readers[str(p.relative_to(C.ROOT)).replace("\\", "/")] = {"applies_release_rule": bool(rel_pat.search(t)),
                                                                          "uses_cotx_release_date": "release_date" in t,
                                                                          "report_plus_3_days": bool(re.search(r"days=3", t))}
    res = {"sets": sets, "distinct_reports": len(allrep), "release_minus_report_days": dict(sorted(lag.items())), "holiday_shifted": shifted,
           "shutdown_reports": shut, "twice_weekly_reports": twice, "report_plus_3_before_release_or_shutdown": len(early3),
           "examples": early3[-12:], "v11u_cot_oi_table_pick_changes": picks, "snapshots": snaps, "readers": readers,
           "flagged_readers": [k for k, v in readers.items() if not v["applies_release_rule"]]}
    C.save("d_cot.json", res)
    return res


# ======================================================================================== D-LATER-FEEDS
NEEDS = [  # first match on the ledger note + read rule (unit-tested); inheritance for 'as X' / 'blocked with X'
    ("LLM API key (user)", re.compile(r"waiting_for_key")),
    ("restart the read-only cTrader FIX QUOTE recorder (user)", re.compile(r"cTrader FIX")),
    ("Binance 1m kline refresh (download; user)", re.compile(r"Binance 1m kline")),
    ("Binance funding refresh (download; user)", re.compile(r"Binance funding")),
    ("Binance 1h bn1h refresh (download; user)", re.compile(r"bn1h_refresh|Binance USD-M 1h")),
    ("Bybit 1h BY1H panel refresh (download; user)", re.compile(r"BY1H refresh")),
    ("recorders ended: not scoreable without fetches or decisions (user)", re.compile(r"data-blocked")),
    ("GX recorder stopped (restart; desk / user)", re.compile(r"atx-gx|recorder stopped")),
    ("the desk's pinned SENT extraction (desk)", re.compile(r"SENT tuple extraction|pinned extraction")),
    ("LQ3 map refresh (desk)", re.compile(r"LQ3 map")),
    ("daily extraction loop to add before 2027-01-14 (desk)", re.compile(r"extraction loop|same extraction as")),
    ("forward_tests runner (loop added 12-27; check it writes)", re.compile(r"forward_tests runner")),
    ("design-blocked (one eligible coin; a new id would be needed)", re.compile(r"eligibility|re-specification")),
    ("no runner ever existed (retire or build)", re.compile(r"no scheduled runner|no runner found")),
    ("event-count read without a runner", re.compile(r"one forward observation|>= 12 events|>= 12 CPI")),
]
_INHERIT = re.compile(r"^as ([A-Z][\w.-]+)|blocked with ([A-Z][\w.-]+)|same extraction as ([A-Z][\w.-]+)")


def needs_of(r: dict, by_id: dict) -> str:
    """What a blocked / feed-less read needs, from its ledger note and read rule (unit-tested)."""
    if r.get("status") in ("read", "conditional_resolved", "conditional_void"):
        return "resolved (read or void)"
    text = " ".join(str(r.get(k) or "") for k in ("note", "read_rule"))
    for name, rx in NEEDS:
        if rx.search(text):
            return name
    m = _INHERIT.search(str(r.get("note") or r.get("read_rule") or ""))
    if m:
        parent = next(g for g in m.groups() if g)
        if parent in by_id and parent != r.get("id"):
            return needs_of(by_id[parent], by_id)
    return "other"


def _latest_mtime(p: Path) -> str | None:
    if not p.exists():
        return None
    if p.is_file():
        return datetime.fromtimestamp(p.stat().st_mtime, UTC).isoformat(timespec="minutes")
    best = 0.0
    for q in p.rglob("*"):
        if q.is_file():
            best = max(best, q.stat().st_mtime)
    return datetime.fromtimestamp(best, UTC).isoformat(timespec="minutes") if best else None


PRODUCERS = {"data/raw/ext": "ext 1h / daily (yfinance; a refresh is a download)",
             "data/research/eq/klines/1h": "eq/klines 1h TradFi perps (Bybit REST; a download)",
             "data/research/casclong/bn1h": "Binance 1h perps (a download)",
             "data/research/cotx/raw": "cotx daily (yfinance; a download)",
             "data/raw/cftc": "CFTC COT (public API; a download)",
             "data/sessions": "desk / agent sessions (desk loop)",
             "data/research/news/events/events.parquet": "release calendar"}


def later_feeds() -> dict:
    from ai_trader.research import ledger as L

    root = C.ledger_root()
    reads = L.load_reads(root=root)
    rd = reads.get("reads", [])
    nf = reads.get("not_forward", [])
    census = {"reads": len(rd), "not_forward": len(nf), "by_feed": {}, "by_status": {}, "by_read_year": {}, "feed_x_year": {}}
    for r in rd:
        f, s = r.get("feed"), r.get("status")
        y = str(r.get("read_date"))[:4] if r.get("read_date") else "none"
        census["by_feed"][f] = census["by_feed"].get(f, 0) + 1
        census["by_status"][s] = census["by_status"].get(s, 0) + 1
        census["by_read_year"][y] = census["by_read_year"].get(y, 0) + 1
        census["feed_x_year"][f"{f}|{y}"] = census["feed_x_year"].get(f"{f}|{y}", 0) + 1
    out = []
    by_id = {r["id"]: r for r in rd}
    for r in rd:
        if r.get("status") != "blocked" and r.get("feed") != "none":
            continue
        out.append({"id": r["id"], "program": r.get("program"), "status": r.get("status"), "feed": r.get("feed"), "read_date": r.get("read_date"),
                    "read_rule": r.get("read_rule"), "note": r.get("note"), "needs": needs_of(r, by_id)})
    prod = {k: {"what": v, "last_write": _latest_mtime(C.ROOT / k)} for k, v in PRODUCERS.items()}
    res = {"census": census, "blocked": [x for x in out if x["status"] == "blocked"], "feed_none": [x for x in out if x["feed"] == "none"],
           "producers": prod, "needs_count": {}}
    for x in out:
        res["needs_count"][x["needs"]] = res["needs_count"].get(x["needs"], 0) + 1
    C.save("d_later_feeds.json", res)
    return res


def main(argv: list[str]) -> None:
    todo = argv or ["later_feeds", "cot", "cotx", "altseries", "opthist"]
    for t in todo:
        C.log("D-check", t)
        globals()[t]()
    C.log("done")


if __name__ == "__main__":
    main(sys.argv[1:])
