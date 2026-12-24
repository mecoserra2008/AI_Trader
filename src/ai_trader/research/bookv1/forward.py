"""Book v1 forward marker (H-BOOKV1-F): composes the paper book's daily return from the already-produced BOOKX sleeve marks.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/ops/governor.py run --mb 800 --slots light --threads 1 --name bookv1_fwd -- \
        .venv/Scripts/python.exe -W ignore -m ai_trader.research.bookv1.forward cycle
    .venv/Scripts/python.exe -m ai_trader.research.bookv1.forward status

Research / paper only. No orders, no keys, no account or private endpoints, no network at all: it reads the BOOKX forward
marks (data/research/bookx/forward/marks.jsonl, written by `bookx.forward cycle`, which re-runs the parent producers on
public data), the BOOKX producer work cache (spec A exits), the shadow risk-input log (data/research/risk_shadow) and the
local lake (4h closes of the six coins, read-only). No trading action exists anywhere in this module; kill rules are
reported, never acted on. No persistent process: `cycle` is idempotent and meant to run once a day after bookx_fwd
(23:35 UTC), e.g. at 23:50 UTC.

A cycle:
  1. point-in-time sleeve returns = bookx.forward.pit_returns (cum-delta of first-seen marks; revisions booked when first
     known); history before 2026-12-23 = the stored BOOKX streams; every stream vol-scaled as BOOKX; the book composed with
     spec.compose on the forward clusters (TRB|hrp|4h has no forward producer: CRYPTO = the 6 WS16 coins, TRB flagged);
  2. a book day d >= 2026-12-24 is finalised (written ONCE to forward/book_marks.jsonl, first seen) when every forward
     stream has a BOOKX mark dated >= d, or 3 days after d with the missing streams at 0 and flagged; days finalise in order;
  3. overlays as information: g_i = scale_mult(class) x crowding_mult(LS_mkt) on longs, from the latest risk_shadow run with
     as_of < d 00:00 UTC and age <= 12 h; side = sign(v_i) x sign(daily log return of the coin, lake 4h closes); both the
     raw and the overlaid book are logged; the raw book is the scored one. Two books are logged side by side: v1 (as
     registered, H-BOOKV1-F) and v1b (addendum b, H-BOOKV1-Fb: carry sized by notional), the operative paper book;
  4. spec A exits (WS16 forward work cache, spec_a, n_exit / r_exit per day) dated >= 2026-12-24 are appended first seen
     to forward/exits.jsonl;
  5. kill rules (report only): K1 first-100-trade mean < -0.3 R per sleeve, K2 book max DD > 2 x backtest p95 (frozen in
     data/research/bookv1/frozen_spec.json), K3 producer failing / stale 3 days running; written to forward/status.json
     and forward/LATEST.md, one line per cycle in forward/cycles.jsonl.
"""

from __future__ import annotations

import json
import math
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from ai_trader.research.bookv1 import spec as SP
from ai_trader.research.bookx import streams as ST

OUT = ST.R / "bookv1"
FWD = OUT / "forward"
FROZEN = OUT / "frozen_spec.json"
BOOK_MARKS = FWD / "book_marks.jsonl"
EXITS = FWD / "exits.jsonl"
CYCLES = FWD / "cycles.jsonl"
STATUS = FWD / "status.json"
LATEST_MD = FWD / "LATEST.md"
SHADOW = ST.R / "risk_shadow"
FORWARD_START = pd.Timestamp("2026-12-24")
READ_DAY = pd.Timestamp("2027-06-23")
BACKTEST_END = pd.Timestamp("2026-12-22")
SHADOW_MAX_AGE_H = 12.0
STALE_DAYS = 4                          # a stream whose last mark is older than this (calendar days) counts as stale
T1 = ("BTCUSDT", "ETHUSDT")
BOOKS = {"v1": (), "v1b": SP.NOTIONAL_B}          # book -> notional clusters
P95_KEY = {"v1": "dd_p95_182d_IS_v1P", "v1b": "dd_p95_182d_IS_v1bP"}
EPOCH = pd.Timestamp("1970-01-01")


def _bx():
    from ai_trader.research.bookx import forward as BX

    return BX


def frozen() -> dict:
    if not FROZEN.exists():
        raise RuntimeError("frozen_spec.json missing: run `python -m ai_trader.research.bookv1.backtest` first")
    return json.loads(FROZEN.read_text(encoding="utf-8"))


def forward_clusters() -> dict[str, dict[str, float]]:
    return SP.clusters("v1P")


def _jsonl(p: Path) -> list[dict]:
    if not p.exists():
        return []
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]


def _append(p: Path, rows: list[dict]) -> None:
    if not rows:
        return
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, default=float) + "\n")


def _f(x):
    return None if x is None or (isinstance(x, float) and not math.isfinite(x)) else float(x)


# ====================================================================== inputs
def last_marked(m: pd.DataFrame, sids: list[str]) -> dict[str, pd.Timestamp | None]:
    lm = m.groupby("sid")["day"].max().to_dict() if len(m) else {}
    return {s: (pd.Timestamp(lm[s]) if s in lm else None) for s in sids}


def history(pit: pd.DataFrame, sids: list[str], end: pd.Timestamp) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Stored BOOKX streams (<= 2026-12-22) followed by the point-in-time forward returns, on a calendar grid to `end`."""
    W, meta = ST.load()
    H = W[sids].loc[:BACKTEST_END]
    if len(pit):
        H = pd.concat([H, pit.reindex(columns=sids).fillna(0.0)])
    H = H[~H.index.duplicated(keep="first")]
    grid = pd.date_range(H.index.min(), max(end, H.index.max()), freq="D")
    H = H.reindex(grid)
    H.loc[H.index > BACKTEST_END] = H.loc[H.index > BACKTEST_END].fillna(0.0)
    return H, meta.loc[sids]


def shadow_overlay(d: pd.Timestamp, rows: list[dict] | None = None) -> dict | None:
    """Latest risk_shadow run with as_of < d 00:00 UTC and age <= 12 h: LS_mkt, long crowding multiplier, scale by class."""
    from ai_trader.risk import shadow_inputs as SI

    t0 = d.tz_localize("UTC") if d.tzinfo is None else d
    if rows is None:
        rows = []
        for k in (1, 0):
            rows += _jsonl(SHADOW / f"{(d - pd.Timedelta(days=k)).date()}.jsonl")
    cand = []
    for r in rows:
        try:
            a = pd.Timestamp(r["as_of"])
            a = a.tz_localize("UTC") if a.tzinfo is None else a.tz_convert("UTC")
        except Exception:  # noqa: BLE001, S112  (unparseable as_of: skip the row)
            continue
        if a < t0 and (t0 - a) <= pd.Timedelta(hours=SHADOW_MAX_AGE_H) and isinstance(r.get("shadow"), dict):
            cand.append((a, r))
    if not cand:
        return None
    a_max = max(a for a, _ in cand)
    run = [r["shadow"] for a, r in cand if a == a_max]
    ls = [x.get("ls_mkt") for x in run if x.get("ls_mkt") is not None]
    ls_mkt = float(np.median(ls)) if ls else None
    sc = {"T1": [], "T23": []}
    allsc = []
    for x in run:
        s = x.get("scale_mult")
        if s is None:
            continue
        allsc.append(float(s))
        cls = (x.get("f4") or {}).get("class")
        if cls in sc:
            sc[cls].append(float(s))
    med = float(np.median(allsc)) if allsc else 1.0
    scale = {c: (float(np.median(v)) if v else med) for c, v in sc.items()}
    return {"run_as_of": a_max.isoformat(), "age_h": round((t0 - a_max).total_seconds() / 3600, 2), "ls_mkt": ls_mkt,
            "crowd_long": float(SI.crowding_mult(ls_mkt, 1)), "scale": scale, "n_rows": len(run)}


def coin_dlogp(days: list[pd.Timestamp], now: datetime) -> dict[str, dict[str, float]]:
    """Daily close-to-close log return per coin from the lake 4h bars (close at d 00:00 -> close at d+1 00:00)."""
    out: dict[str, dict[str, float]] = {c: {} for c in SP.COINS}
    if not days:
        return out
    try:
        from ai_trader.storage.lake import Lake

        lk = Lake()
        start = (min(days) - pd.Timedelta(days=2)).to_pydatetime().replace(tzinfo=UTC)
        for c in SP.COINS:
            b = lk.bars(c, "4h", now, start=start)
            if b.height == 0:
                continue
            ct = pd.DatetimeIndex(b["close_ts"].to_pandas())
            if ct.tz is not None:
                ct = ct.tz_convert("UTC").tz_localize(None)
            px = pd.Series(b["close"].to_numpy(), index=ct)
            px = px[~px.index.duplicated(keep="last")]
            for d in days:
                a, z = px.get(d), px.get(d + pd.Timedelta(days=1))
                if a is not None and z is not None and a > 0 and z > 0:
                    out[c][str(d.date())] = float(math.log(z / a))
    except Exception as e:  # noqa: BLE001
        print(json.dumps({"lake_read": f"failed: {type(e).__name__}"}), flush=True)
    return out


def overlay_g(days: list[pd.Timestamp], V: pd.DataFrame, cl: dict, now: datetime) -> tuple[pd.DataFrame, dict]:
    """Multipliers g (date x crypto sid) in [0, 1] and the per-day overlay record."""
    crypto = list(cl[SP.CRYPTO])
    G = pd.DataFrame(1.0, index=pd.DatetimeIndex(days), columns=crypto)
    rec = {}
    dl = coin_dlogp(days, now)
    for d in days:
        sh = shadow_overlay(d)
        sides = {}
        if sh is None:
            rec[str(d.date())] = {"overlay": None, "flag": "no shadow run within 12 h before the day", "sides": {}}
            continue
        for s in crypto:
            coin = s.split("|")[-1]
            v = float(V.at[d, s]) if (d in V.index and np.isfinite(V.at[d, s])) else 0.0
            side = SP.infer_side(v, dl.get(coin, {}).get(str(d.date()), float("nan")))
            sides[coin] = side
            sc = sh["scale"]["T1" if coin in T1 else "T23"]
            G.at[d, s] = min(1.0, sc * (sh["crowd_long"] if side == 1 else 1.0))
        rec[str(d.date())] = {"overlay": sh, "sides": sides}
    return G, rec


def spec_a_exits(max_day: dict[str, pd.Timestamp | None]) -> list[dict]:
    """Per (coin, day) spec A exits from the BOOKX forward WS16 work cache, days in [FORWARD_START, last mark of the coin]."""
    BX = _bx()
    out = []
    for c in SP.COINS:
        p = BX.WORK / "specs_cache" / "specs" / f"{c}.parquet"
        lim = max_day.get(f"WS16|spec_a|{c}")
        if not p.exists() or lim is None:
            continue
        d = pd.read_parquet(p, columns=["day", "n_exit", "r_exit", "spec"])
        d = d[(d.spec == "spec_a") & (d.n_exit > 0)]
        for _, r in d.iterrows():
            day = EPOCH + pd.Timedelta(days=int(r.day))
            if FORWARD_START <= day <= lim:
                out.append({"sym": c, "day": str(day.date()), "n_exit": float(r.n_exit), "r_exit": float(r.r_exit)})
    return out


# ====================================================================== kill rules (report only)
def kill_rules(marks: list[dict], exits: list[dict], fz: dict, producers: dict) -> dict:
    out = {}
    ex = pd.DataFrame(exits)
    if len(ex):
        g = ex.groupby("day")[["n_exit", "r_exit"]].sum()
        n, mean = SP.first_n_mean(g["n_exit"], g["r_exit"], fz["kill"]["K1_first_n"])
    else:
        n, mean = 0, None
    out["K1_CRYPTO_specA"] = {"trades": n, "mean_R": _f(mean), "fires": bool(n >= fz["kill"]["K1_first_n"] and mean is not None and mean < fz["kill"]["K1_mean_R"])}
    for k, sid in (("FUT", SP.FUT), ("CARRY", SP.CARRY)):
        z = [m["v"].get(sid, 0.0) / SP.TGT for m in marks if m["v"].get(sid, 0.0) != 0.0]
        zz = z[: fz["kill"]["K1_first_n"]]
        mu = float(np.mean(zz)) if zz else None
        out[f"K1_{k}"] = {"unit": "vol-scaled daily return / TGT on active days", "days": len(zz), "mean_R": mu,
                          "fires": bool(len(zz) >= fz["kill"]["K1_first_n"] and mu is not None and mu < fz["kill"]["K1_mean_R"])}
    out["K1_TRB"] = {"status": "not measurable: no forward producer (BOOKX producible.json)", "fires": False}
    for bkname, key in P95_KEY.items():
        r = pd.Series([m["books"][bkname]["raw"] for m in marks], dtype=float)
        dd = SP.max_dd(r) if len(r) else 0.0
        thr = fz["kill"]["K2_dd_mult"] * fz[key]
        out[f"K2_book_dd_{bkname}"] = {"max_dd": dd, "threshold": -thr, "p95_backtest": fz[key], "fires": bool(-dd > thr)}
    out["K3_producers"] = producers
    out["any_fires"] = bool(any(v.get("fires") for v in out.values() if isinstance(v, dict) and "fires" in v)
                            or any(p.get("flag") for s, p in producers.items() if s != SP.TRB))   # TRB is flagged permanently
    return out


def producer_flags(lm: dict[str, pd.Timestamp | None], today: pd.Timestamp) -> dict:
    """K3: a family failing in the last 3 BOOKX cycles (one per day), no BOOKX cycle for 3 days, or stale marks."""
    BX = _bx()
    pr = json.loads(BX.PROD.read_text(encoding="utf-8"))
    cyc = _jsonl(BX.CYCLES)
    by_day: dict[str, dict] = {}
    for c in cyc:
        by_day[c["ts"][:10]] = c                                         # the last cycle of each day
    days = sorted(by_day)[-3:]
    last_ts = pd.Timestamp(cyc[-1]["ts"]).tz_convert(None) if cyc else None
    out = {}
    for sid, t in lm.items():
        fam = pr["streams"].get(sid, {}).get("family", "?")
        fails = sum(1 for d in days if fam in by_day[d].get("failed", []) or not any(r["family"] == fam for r in by_day[d].get("runs", [])))
        stale = t is None or (today - t).days > STALE_DAYS
        no_cycle = last_ts is None or (today - last_ts.normalize()).days >= 3
        out[sid] = {"family": fam, "last_mark": str(t.date()) if t is not None else None, "fails_last3": fails,
                    "flag": bool((len(days) == 3 and fails == 3) or no_cycle or (stale and today > FORWARD_START + pd.Timedelta(days=STALE_DAYS)))}
    out[SP.TRB] = {"family": "TRB", "last_mark": None, "flag": True, "reason": "no forward producer (adapter) in BOOKX v1"}
    return out


# ====================================================================== cycle / status
def cycle(now: datetime | None = None) -> dict:
    BX = _bx()
    fz = frozen()
    now = now or datetime.now(UTC)
    today = pd.Timestamp(now.date())
    cl = forward_clusters()
    sids = SP.all_streams(cl)
    m = BX.read_marks()
    pit = BX.pit_returns(m)
    lm = last_marked(m, sids)
    marks = _jsonl(BOOK_MARKS)
    done = {x["day"] for x in marks}
    cand = [d for d in pd.date_range(FORWARD_START, today - pd.Timedelta(days=1), freq="D") if str(d.date()) not in done]
    fin: list[tuple[pd.Timestamp, list[str]]] = []
    for d in cand:
        ok, missing = SP.finalisable(d, lm, today)
        if not ok:
            break
        fin.append((d, missing))
    new_rows = []
    if fin:
        from ai_trader.research.bookx import book as B

        H, meta = history(pit, sids, fin[-1][0])
        V = B.vol_scale(H, B.kind_of(meta))
        days = [d for d, _ in fin]
        G, orec = overlay_g(days, V, cl, now)
        bks = {b: SP.compose(V, cl, crypto_cap=fz["crypto_cap"], g=G, notional=nt, raw=H) for b, nt in BOOKS.items()}
        ts = now.isoformat(timespec="seconds")
        for d, missing in fin:
            k = str(d.date())
            books = {}
            for b, bk in bks.items():
                row = bk.loc[d]
                books[b] = {"raw": float(row["book"]), "ov": float(row["book_ov"]), "M": float(row["M"]),
                            "contrib": {c: float(row[f"contrib_{c}"]) for c in cl}, "contrib_ov": {c: float(row[f"contrib_{c}_ov"]) for c in cl},
                            "e": {c: float(row[f"e_{c}"]) for c in cl}, "L": {c: float(row[f"L_{c}"]) for c in cl}}
            new_rows.append({
                "day": k, "books": books,
                "v": {s: float(np.nan_to_num(V.at[d, s])) for s in sids}, "r": {s: float(np.nan_to_num(H.at[d, s])) for s in sids},
                "g": {s: float(G.at[d, s]) for s in G.columns}, "overlay": orec.get(k), "missing": missing,
                "flags": ["TRB|hrp|4h: no forward producer (crypto cluster = 6 coins)"] + [f"{s}: no mark >= day (finalised after 3 days at 0)" for s in missing],
                "first_seen": ts})
        _append(BOOK_MARKS, new_rows)
    ex_old = _jsonl(EXITS)
    seen = {(x["sym"], x["day"]) for x in ex_old}
    ex_new = [dict(x, first_seen=now.isoformat(timespec="seconds")) for x in spec_a_exits(lm) if (x["sym"], x["day"]) not in seen]
    _append(EXITS, ex_new)
    allm = marks + new_rows
    kr = kill_rules(allm, ex_old + ex_new, fz, producer_flags(lm, today))
    st = summary(allm, fz) | {"kill_rules": kr, "last_marked": {s: (str(t.date()) if t is not None else None) for s, t in lm.items()}}
    FWD.mkdir(parents=True, exist_ok=True)
    STATUS.write_text(json.dumps(st, indent=1, default=float), encoding="utf-8")
    LATEST_MD.write_text(markdown(st), encoding="utf-8")
    out = {"ts": now.isoformat(timespec="seconds"), "finalised": [r["day"] for r in new_rows], "pending_from": next((str(d.date()) for d in cand[len(fin):]), None),
           "exits_added": len(ex_new), "kill_any": kr["any_fires"]}
    _append(CYCLES, [out])
    print(json.dumps(out))
    return out


def summary(marks: list[dict], fz: dict) -> dict:
    from ai_trader.research.bookx import book as B

    out = {"hypothesis": "H-BOOKV1-F", "forward_start": str(FORWARD_START.date()), "read_due": str(READ_DAY.date()), "days": len(marks)}
    if not marks:
        return out
    out["first_day"], out["last_day"] = marks[0]["day"], marks[-1]["day"]
    for b in BOOKS:
        for k, col in (("raw", "raw"), ("overlaid", "ov")):
            x = np.array([mm["books"][b][col] for mm in marks], float)
            out[f"{b}_{k}"] = {"cum_ret": float(np.prod(1 + x) - 1), "sharpe": _f(B.sharpe(x)) if len(x) > 5 else None,
                               "nw_t": _f(B.nw_t(x)) if len(x) >= 20 else None, "max_dd": SP.max_dd(x)}
    cl = forward_clusters()
    n = len(marks)
    cov = {s: 1 - sum(1 for mm in marks if s in mm["missing"]) / n for s in SP.all_streams(cl)}
    budget = {s: w / len(cl) for k, ws in cl.items() for s, w in ws.items()}
    out["coverage"] = {"per_stream": cov, "budget_share_with_80pct_days": float(sum(budget[s] for s, c in cov.items() if c >= 0.8))}
    out["days_with_missing_stream"] = int(sum(1 for mm in marks if mm["missing"]))
    out["mean_g_crypto"] = _f(np.mean([np.mean(list(mm["g"].values())) for mm in marks if mm["g"]])) if marks else None
    out["dd_threshold"] = {b: -fz["kill"]["K2_dd_mult"] * fz[k] for b, k in P95_KEY.items()}
    return out


def markdown(st: dict) -> str:
    L = [f"# Book v1 forward (H-BOOKV1-F), paper only — {datetime.now(UTC).isoformat(timespec='minutes')}", "",
         f"Book days marked: {st.get('days', 0)} (from {st.get('forward_start')}; read due {st.get('read_due')}).", ""]
    for k in ("v1b_raw", "v1b_overlaid", "v1_raw", "v1_overlaid"):
        if k in st:
            v = st[k]
            L.append(f"- {k}: cum {v['cum_ret'] * 100:+.2f} %, Sharpe {v['sharpe'] if v['sharpe'] is None else round(v['sharpe'], 2)}, "
                     f"NW t {v['nw_t'] if v['nw_t'] is None else round(v['nw_t'], 2)}, max DD {v['max_dd'] * 100:.2f} %")
    kr = st.get("kill_rules", {})
    L += ["", "Kill rules (report only; no trading action exists):"]
    for k, v in kr.items():
        if isinstance(v, dict) and "fires" in v:
            L.append(f"- {k}: {'FIRES' if v['fires'] else 'ok'} {json.dumps({a: b for a, b in v.items() if a != 'fires'}, default=float)[:200]}")
    for s, p in kr.get("K3_producers", {}).items():
        if p.get("flag"):
            L.append(f"- K3 flag: {s} ({p.get('family')}): {p.get('reason', 'producer failing or marks stale')}; last mark {p.get('last_mark')}")
    return "\n".join(L) + "\n"


def status() -> dict:
    fz = frozen()
    marks = _jsonl(BOOK_MARKS)
    st = summary(marks, fz)
    if STATUS.exists():
        st["kill_rules"] = json.loads(STATUS.read_text(encoding="utf-8")).get("kill_rules")
    st["trendsr_crosscheck"] = trendsr_crosscheck(marks)
    print(json.dumps(st, indent=1, default=float))
    return st


def trendsr_crosscheck(marks: list[dict]) -> dict | None:
    """FUT sleeve raw return (BOOKX TRENDSR-FUT producer) vs the H-TRENDSR-F1 first-seen V11 marks (information)."""
    from ai_trader.research.trendsr import data as TD

    p = TD.OUT / "forward" / "marks_firstseen.jsonl"
    t = {x["date"]: x["net"] for x in _jsonl(p)}
    common = [(mm["r"].get(SP.FUT, 0.0), t[mm["day"]]) for mm in marks if mm["day"] in t]
    if len(common) < 2:
        return {"common_days": len(common)}
    a = np.array(common)
    return {"common_days": len(a), "mean_abs_diff": float(np.abs(a[:, 0] - a[:, 1]).mean()),
            "corr": _f(np.corrcoef(a.T)[0, 1]) if a[:, 0].std() > 0 and a[:, 1].std() > 0 else None}


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "status"
    {"cycle": cycle, "status": status}[cmd]()
