"""DESKNUM panels (frozen at the premise commit).

- snapshot rows: one row per (desk slot, token) from research/desk/<date>/<slot>/xs.json, read one slot at a time; slots
  are identified by their own as_of; the band printed is token.v3.rel_4h_aci80_bp (xs v3's 4h ACI 80 % band of the
  relative log return, bp), the line it came from is xs.json v3 {id, line_as_of, age_min, stale}.
- line rows: the xs v3 journal line each slot printed (matched on id and as_of): present tokens (the band's basket),
  close_ref, the 4h aci / raw q10 / q90 bands.
- closes: the lake's Bybit 1h LAST bars keyed by close time (event_ts + 1 h), rows known by CLOSE_AS_OF.
- realised relative 4h return of token s over [W0, W0 + 4 h] = 1e4 (ln C_s(W0 + 4h) / C_s(W0) - mean over the basket's
  tokens with both closes), defined when >= 5 basket tokens have both closes (xs_v3.relative_realised's min_n).
- funding: the slot's printed predicted rate (ticker fundingRate), the last settled rate and its time, the interval and
  next_funding_ts; the realised next settlement is allperp/funding's rate stamped next_funding_ts.
"""

from __future__ import annotations

import glob
import json
import math
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import polars as pl

from . import common as C

CLOSE_AS_OF = C.ms(2026, 12, 30, 12)


# ======================================================================================================= snapshots
def slot_files() -> list[Path]:
    return [Path(p) for p in sorted(glob.glob(str(C.DESK / "2026-*" / "*" / "xs.json")))]


def _f(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def slot_rows(p: Path) -> tuple[dict, list[dict]]:
    d = json.loads(p.read_text(encoding="utf-8"))
    a = C.ms_of(d.get("as_of"))
    v3 = d.get("v3") or {}
    meta = {"slot": f"{p.parent.parent.name}/{p.parent.name}", "as_of": a, "bar_close": C.ms_of(d.get("bar_close")),
            "v3_id": v3.get("id"), "v3_line_as_of": C.ms_of(v3.get("line_as_of")), "v3_age_min": _f(v3.get("age_min")),
            "v3_stale": bool(v3.get("stale")) if v3 else None, "n_tokens": len(d.get("tokens") or [])}
    rows = []
    for t in d.get("tokens") or []:
        tv = t.get("v3") or {}
        band = tv.get("rel_4h_aci80_bp") or []
        fu = t.get("funding") or {}
        rows.append({"slot": meta["slot"], "as_of": a, "sym": t.get("symbol"), "asset_class": t.get("asset_class"), "basket": t.get("basket"),
                     "has_v3": bool(tv), "tok_stale": bool(tv.get("stale")) if tv else None,
                     "lo": _f(band[0]) if len(band) == 2 else None, "hi": _f(band[1]) if len(band) == 2 else None,
                     "q50": _f(tv.get("rel_4h_q50_bp")),
                     "f_status": fu.get("status"), "f_pred": _f(fu.get("predicted")), "f_last": _f(fu.get("last")),
                     "f_last_ts": C.ms_of(fu.get("last_ts")), "f_ivh": _f(fu.get("interval_h")), "f_ann_pred": _f(fu.get("ann_pct_predicted")),
                     "f_next_ts": C.ms_of(t.get("next_funding_ts"))})
    return meta, rows


SLOT_SCHEMA = {"slot": pl.Utf8, "as_of": pl.Int64, "bar_close": pl.Int64, "v3_id": pl.Utf8, "v3_line_as_of": pl.Int64, "v3_age_min": pl.Float64,
               "v3_stale": pl.Boolean, "n_tokens": pl.Int64}
ROW_SCHEMA = {"slot": pl.Utf8, "as_of": pl.Int64, "sym": pl.Utf8, "asset_class": pl.Utf8, "basket": pl.Utf8, "has_v3": pl.Boolean,
              "tok_stale": pl.Boolean, "lo": pl.Float64, "hi": pl.Float64, "q50": pl.Float64, "f_status": pl.Utf8, "f_pred": pl.Float64,
              "f_last": pl.Float64, "f_last_ts": pl.Int64, "f_ivh": pl.Float64, "f_ann_pred": pl.Float64, "f_next_ts": pl.Int64}


def extract() -> dict:
    """Read every slot's xs.json once (one at a time) into data/research/desknum/{slots,snap_rows}.parquet."""
    metas, rows, bad = [], [], []
    for p in slot_files():
        try:
            m, r = slot_rows(p)
        except (OSError, json.JSONDecodeError, ValueError) as e:
            bad.append([str(p.relative_to(C.ROOT)).replace("\\", "/"), type(e).__name__])
            continue
        metas.append(m)
        rows += r
    S = pl.DataFrame(metas, schema=SLOT_SCHEMA)
    R = pl.DataFrame(rows, schema=ROW_SCHEMA)
    S.write_parquet(C.guard(C.OUT / "slots.parquet"))
    R.write_parquet(C.guard(C.OUT / "snap_rows.parquet"))
    return {"slots": S.height, "rows": R.height, "unreadable": bad}


def v3_lines(ids_asof: set[tuple[str, int]]) -> pl.DataFrame:
    """The journal lines the slots printed (id, as_of), one row per (line, token)."""
    by_date: dict[str, set] = {}
    for i, a in ids_asof:
        S = datetime.strptime(i[4:], "%Y%m%dT%H").replace(tzinfo=UTC)
        by_date.setdefault(S.date().isoformat(), set()).add((i, a))
    out = []
    for day, want in sorted(by_date.items()):
        p = C.V3_JOURNAL / f"{day}.jsonl"
        if not p.is_file():
            continue
        with p.open(encoding="utf-8") as f:
            for ln in f:
                if not ln.startswith('{"id": "xs3-'):
                    continue
                r = json.loads(ln)
                key = (r["id"], C.ms_of(r["as_of"]))
                if key not in want:
                    continue
                S = C.ms_of(r["forecast_hour"])
                for t in r.get("tokens", []):
                    rel = (t.get("rel") or {}).get("4h") or {}
                    aci, qb = rel.get("aci_bp") or [None, None], rel.get("q_bp") or [None, None, None]
                    out.append({"v3_id": r["id"], "v3_line_as_of": key[1], "S": S, "sym": t["symbol"], "present": bool(t.get("present")),
                                "close_ref": _f(t.get("close_ref")), "j_lo": _f(aci[0]), "j_hi": _f(aci[1]), "raw_lo": _f(qb[0]), "raw_hi": _f(qb[2]),
                                "scale_bp": _f(rel.get("scale_bp"))})
    schema = {"v3_id": pl.Utf8, "v3_line_as_of": pl.Int64, "S": pl.Int64, "sym": pl.Utf8, "present": pl.Boolean, "close_ref": pl.Float64,
              "j_lo": pl.Float64, "j_hi": pl.Float64, "raw_lo": pl.Float64, "raw_hi": pl.Float64,
              "scale_bp": pl.Float64}
    return pl.DataFrame(out, schema=schema)


# ========================================================================================================== closes
def lake_close_matrix(symbols: list[str], lo_ms: int, hi_ms: int, as_of_ms: int = CLOSE_AS_OF) -> tuple[np.ndarray, list[str], int]:
    """(Cm, symbols, T0): Cm[k, j] = 1h LAST close of symbols[j] at close time T0 + k h (NaN if missing)."""
    from ai_trader.storage.lake import Lake

    lk = Lake()
    lk.con.execute("SET memory_limit = '400MB'")
    lk.con.execute("SET threads = 1")
    T0 = lo_ms
    K = (hi_ms - lo_ms) // C.H1 + 1
    Cm = np.full((K, len(symbols)), np.nan)
    for j, s in enumerate(symbols):
        b = lk.read_asof("bars", datetime.fromtimestamp(as_of_ms / 1000, UTC), symbols=[s],
                         start=datetime.fromtimestamp((lo_ms - C.H1) / 1000, UTC),
                         filters={"venue": "bybit", "price_type": "last", "freq": "1h"}, columns=["symbol", "event_ts", "close"])
        if b.height == 0:
            continue
        ct = b["event_ts"].dt.epoch("ms").to_numpy().astype(np.int64) + C.H1
        cl = b["close"].to_numpy().astype(float)
        k = (ct - T0) // C.H1
        ok = (ct >= lo_ms) & (ct <= hi_ms) & ((ct - T0) % C.H1 == 0) & (cl > 0)
        Cm[k[ok], j] = cl[ok]
    return Cm, list(symbols), T0


def rel4(Cm: np.ndarray, T0: int, start_ms: np.ndarray, sym_idx: np.ndarray, member: np.ndarray, h: int = 4) -> np.ndarray:
    """Relative h-hour log return (bp) of row i: token sym_idx[i] over [start, start + h] minus the mean over member[i]'s
    tokens with both closes; NaN with fewer than MIN_BASKET such tokens or a missing own close."""
    start_ms = np.asarray(start_ms, np.int64)
    k0 = (start_ms - T0) // C.H1
    k1 = k0 + h
    K = Cm.shape[0]
    ok_k = (k0 >= 0) & (k1 < K) & ((start_ms - T0) % C.H1 == 0)
    out = np.full(len(start_ms), np.nan)
    if not ok_k.any():
        return out
    i = np.where(ok_k)[0]
    with np.errstate(invalid="ignore", divide="ignore"):
        L = np.log(Cm[k1[i]] / Cm[k0[i]])                     # rows x symbols
    fin = np.isfinite(L) & member[i]
    cnt = fin.sum(1)
    mean = np.where(fin, L, 0.0).sum(1) / np.maximum(cnt, 1)
    own = L[np.arange(len(i)), sym_idx[i]]
    good = (cnt >= C.MIN_BASKET) & np.isfinite(own) & fin[np.arange(len(i)), sym_idx[i]]
    out[i[good]] = 1e4 * (own[good] - mean[good])
    return out


def floor_hour(t_ms) -> np.ndarray:
    t = np.asarray(t_ms, np.int64)
    return t - t % C.H1


# ========================================================================================================= funding
def funding_series(symbols: list[str]) -> dict[str, dict[int, float]]:
    out = {}
    for s in symbols:
        p = C.FUND / f"{s}.parquet"
        if not p.is_file():
            continue
        f = pl.read_parquet(p, columns=["ts", "rate"])
        out[s] = dict(zip(f["ts"].to_list(), [float(x) for x in f["rate"].to_list()], strict=True))
    return out


def funding_join(R: pl.DataFrame, fs: dict[str, dict[int, float]]) -> pl.DataFrame:
    """Add next (allperp rate at next_funding_ts, settlements <= FUND_END only), file_last (allperp rate at the printed
    last_ts), prev_ts (allperp's latest settlement before next_funding_ts) and last_adjacent (printed last_ts == next_ts -
    interval and == prev_ts)."""
    nxt, flast, prev = [], [], []
    keys = {s: np.array(sorted(d), np.int64) for s, d in fs.items()}
    for s, nt, lt in R.select("sym", "f_next_ts", "f_last_ts").iter_rows():
        d = fs.get(s)
        if d is None:
            nxt.append(None)
            flast.append(None)
            prev.append(None)
            continue
        nxt.append(d.get(nt) if nt is not None and nt <= C.FUND_END else None)
        flast.append(d.get(lt) if lt is not None else None)
        if nt is None:
            prev.append(None)
        else:
            j = int(np.searchsorted(keys[s], nt, "left")) - 1
            prev.append(int(keys[s][j]) if j >= 0 else None)
    R = R.with_columns(pl.Series("f_next", nxt, dtype=pl.Float64), pl.Series("f_file_last", flast, dtype=pl.Float64),
                       pl.Series("f_prev_ts", prev, dtype=pl.Int64))
    return R.with_columns(((pl.col("f_last_ts") == pl.col("f_next_ts") - (pl.col("f_ivh") * C.H1).cast(pl.Int64))
                           & (pl.col("f_last_ts") == pl.col("f_prev_ts"))).fill_null(False).alias("last_adjacent"))
