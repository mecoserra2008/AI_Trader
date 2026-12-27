"""Book v1c' forward marker (H-BOOKV1-FcP = "H-BOOKV1-Fc'", block V1CPRIME, registered d1243f1). Paper only.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/ops/governor.py run --mb 700 --slots light --threads 1 --name bookv1cp_fwd -- \
        .venv/Scripts/python.exe -W ignore -m ai_trader.research.bookv1.forward_prime cycle
    .venv/Scripts/python.exe -m ai_trader.research.bookv1.forward_prime status
    ... forward_prime cycle --out <dir>      # dry run into another directory (nothing frozen or marked in the real one)

v1c' = the frozen v1c construction (spec.compose, imported) with the crypto coins chosen point in time by LIQ6-H
(2027-H1: BTC ETH SOL ZEC XRP HYPE). The carry cluster is held at 0 (K = 3, e_k = M/3), which is v1c exactly. This module is
NEW and separate: it never writes into data/research/bookv1 and does not import-time modify spec / forward / v1c, so
H-BOOKV1-F / -Fb / -Fc and their files stay byte-identical (tests/test_v1c_prime.py checks their frozen code hashes).

No orders, keys or network. Inputs (read only): the BOOKX forward marks (BTC / ETH / SOL WS16 spec A and TRENDSR V11 FUT,
the very inputs of Fc), the BOOKX stored streams (history <= 2026-12-22), the WS16 spec A re-walk that bookx_fwd already
runs daily for the universe-L perps (XRP, HYPE), and for coins outside universe L (ZEC) the same compare_build re-walk on
the local lake into this module's own work dir. ZEC has no lake data today, so its slot is EMPTY (0) and flagged; it
enters from its first complete producible day if the lake ever carries it (no back-dated P&L).

A cycle (idempotent, once a day after the bookv1 / v1c cycles of the bookv1_fwd loop):
  1. freeze data/research/bookv1_prime/frozen_spec_v1cprime.json once (before the first v1c' book day is finalised);
  2. ledger coins: set entry days (state in forward/entries.json, written once per coin), freeze the pre-entry history
     snapshot (forward/hist/<coin>.parquet), append first-seen marks to forward/coin_marks.jsonl (BOOKX semantics);
  3. finalise book days d >= 2026-12-28 in order (every active produced stream has a mark >= d, or 3 days after d with the
     missing ones at 0 and flagged; empty slots never delay) and append them ONCE to forward/book_marks.jsonl;
  4. K2 (report only) / W1 / coverage into forward/status.json; one line per cycle in forward/cycles.jsonl. Stdout carries
     no statistic (days, flags only).
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from ai_trader.research.bookv1 import spec as SP
from ai_trader.research.bookx import streams as ST

HYP = "H-BOOKV1-FcP"
REGISTERED_COMMIT = "d1243f1"
FORWARD_START = pd.Timestamp("2026-12-28")       # first book day after the registration (2026-12-27 ~16 UTC)
READ_DAY = pd.Timestamp("2027-06-26")            # the H-BOOKV1-Fc read day (181 book days)
BACKTEST_END = pd.Timestamp("2026-12-22")        # = bookv1.forward.BACKTEST_END (stored BOOKX streams end here)
BOOKX_FWD_START = pd.Timestamp("2026-12-23")     # = bookx.forward.FORWARD_START
SET_2027H1 = ("BTCUSDT", "ETHUSDT", "SOLUSDT", "ZECUSDT", "XRPUSDT", "HYPEUSDT")   # LIQ6-H, data through 2026-12-17
NEXT_REBALANCE = pd.Timestamp("2027-07-01")      # after the read; data source declared in the diary before 2027-06-30
N_SLOTS = 6
P95 = 0.0905693566154262                         # V1CH book.json dd_p95_182d_IS["LIQ6-H|V11"]
K2_MULT, W1_MULT = 2.0, 1.0
WAIT_DAYS = 3
CARRY0 = "CARRY0"                                # zero carry stream (keeps K = 3, e_k = M / 3: v1c)
CODE = ("src/ai_trader/research/bookv1/forward_prime.py", "src/ai_trader/research/bookv1/spec.py",
        "src/ai_trader/research/bookx/forward.py", "src/ai_trader/research/bookx/book.py", "src/ai_trader/research/bookx/streams.py",
        "src/ai_trader/research/compare_build.py")

OUT = ST.R / "bookv1_prime"


def paths(out: Path | None = None) -> dict[str, Path]:
    o = Path(out) if out is not None else OUT
    f = o / "forward"
    return {"out": o, "fwd": f, "frozen": o / "frozen_spec_v1cprime.json", "work": o / "work", "coin_marks": f / "coin_marks.jsonl",
            "entries": f / "entries.json", "hist": f / "hist", "book": f / "book_marks.jsonl", "cycles": f / "cycles.jsonl",
            "status": f / "status.json"}


def sid(coin: str) -> str:
    return f"WS16|spec_a|{coin}"


def _jsonl(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()] if p.exists() else []


def _append(p: Path, rows: list[dict]) -> None:
    if not rows:
        return
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, default=float) + "\n")


def _f(x):
    return None if x is None or (isinstance(x, float) and not math.isfinite(x)) else float(x)


# ====================================================================== construction (pure)
def clusters_prime(coins=SET_2027H1) -> dict[str, dict[str, float]]:
    """CRYPTO = (1/6) per slot (an empty slot stays at weight 1/6 and contributes 0), FUT = V11, CARRY held at 0."""
    return {SP.CRYPTO: {sid(c): 1.0 / N_SLOTS for c in coins}, "FUT": {SP.FUT: 1.0}, "CARRY": {CARRY0: 1.0}}


def compose_prime(V: pd.DataFrame, coins=SET_2027H1, active: pd.DataFrame | None = None) -> pd.DataFrame:
    """spec.compose with the v1c' clusters; column v1cp = book - contrib_CARRY (= book, carry is 0)."""
    cl = clusters_prime(coins)
    X = V.copy()
    X[CARRY0] = 0.0
    raw = pd.DataFrame(0.0, index=X.index, columns=[CARRY0])
    act = None
    if active is not None:
        act = active.astype(bool).reindex(index=X.index, columns=SP.all_streams(cl), fill_value=True)
    bk = SP.compose(X, cl, crypto_cap=SP.CRYPTO_CAP, active=act, notional=("CARRY",), raw=raw)
    bk["v1cp"] = bk["book"] - bk["contrib_CARRY"]
    return bk


def active_mask(index: pd.DatetimeIndex, coins, entries: dict[str, str], bookx_coins) -> pd.DataFrame:
    """Slot active on day d: BOOKX-sourced coins always; a ledger coin iff it has an entry day E and (d >= E or
    E == FORWARD_START, in which case its pre-start history counts like Fc's coins). FUT always."""
    A = pd.DataFrame(False, index=index, columns=[sid(c) for c in coins] + [SP.FUT])
    A[SP.FUT] = True
    for c in coins:
        s = sid(c)
        if c in bookx_coins:
            A[s] = True
        elif s in entries:
            e = pd.Timestamp(entries[s])
            A[s] = True if e == FORWARD_START else (index >= e)
    return A


# ====================================================================== ledger coins (first-seen marks)
def complete_day(series: pd.Series | None, now: datetime) -> pd.Timestamp | None:
    if series is None or len(series) == 0:
        return None
    return min(pd.Timestamp(now.date()) - pd.Timedelta(days=1), series.index.max())


def update_entries(entries: dict, state: dict, series: dict[str, pd.Series | None], now: datetime) -> list[str]:
    """Entry rule (registered): a ledger coin whose producer has a series at the first cycle that can mark FORWARD_START
    enters at FORWARD_START (missed days lump, as BOOKX); one appearing later enters at its first complete day."""
    new = []
    today = pd.Timestamp(now.date())
    if today - pd.Timedelta(days=1) < FORWARD_START:
        return new
    first = not state.get("first_markable_cycle_done", False)
    for s, ser in series.items():
        if s in entries or ser is None or len(ser) == 0:
            continue
        if first:
            entries[s] = str(FORWARD_START.date())
        else:
            cd = complete_day(ser, now)
            if cd is None or cd < FORWARD_START:
                continue
            entries[s] = str(cd.date())
        new.append(s)
    state["first_markable_cycle_done"] = True
    return new


def record_coin_marks(marks: list[dict], series: dict[str, pd.Series | None], entries: dict[str, str], now: datetime) -> list[dict]:
    """One row per ledger coin per NEW complete day: cum = sum of the latest recomputed daily R over [entry, day]."""
    last: dict[str, str] = {}
    seen: dict[str, set] = {}
    for m in marks:
        last[m["sid"]] = max(last.get(m["sid"], m["day"]), m["day"])
        seen.setdefault(m["sid"], set()).update(m["first"])
    rows = []
    ts = now.isoformat(timespec="seconds")
    for s, ser in series.items():
        if s not in entries or ser is None or len(ser) == 0:
            continue
        e = pd.Timestamp(entries[s])
        cd = complete_day(ser, now)
        if cd is None or cd < e or (s in last and pd.Timestamp(last[s]) >= cd):
            continue
        fw = ser[(ser.index >= e) & (ser.index <= cd)]
        new_days = [d for d in pd.date_range(e, cd, freq="D") if str(d.date()) not in seen.get(s, set())]
        rows.append({"sid": s, "day": str(cd.date()), "entry": entries[s], "cum": float(fw.sum()),
                     "first": {str(d.date()): float(ser.get(d, 0.0)) for d in new_days}, "lumped_days": len(new_days), "first_seen": ts})
    return rows


def pit_coin(marks: list[dict]) -> pd.DataFrame:
    """Point-in-time daily returns of the ledger coins from their entry day: cum(day) - cum(previous recorded day)."""
    out = {}
    by: dict[str, list[dict]] = {}
    for m in marks:
        by.setdefault(m["sid"], []).append(m)
    for s, ms in by.items():
        ms = sorted(ms, key=lambda r: r["day"])
        c = pd.Series([r["cum"] for r in ms], index=pd.to_datetime([r["day"] for r in ms]))
        d = c.diff().fillna(c.iloc[0])
        d = d.reindex(pd.date_range(pd.Timestamp(ms[0]["entry"]), c.index.max(), freq="D")).fillna(0.0)
        out[s] = d
    return pd.DataFrame(out).sort_index() if out else pd.DataFrame()


def last_marked_ledger(marks: list[dict]) -> dict[str, pd.Timestamp]:
    out: dict[str, pd.Timestamp] = {}
    for m in marks:
        t = pd.Timestamp(m["day"])
        out[m["sid"]] = max(out.get(m["sid"], t), t)
    return out


# ====================================================================== inputs (patched in tests)
def bookx_inputs() -> tuple[pd.DataFrame, list[str]]:
    """BOOKX first-seen marks and the frozen producible stream list."""
    from ai_trader.research.bookx import forward as BX

    pr = json.loads(BX.PROD.read_text(encoding="utf-8"))
    return BX.read_marks(), list(pr["producible"])


def bookx_pit(m: pd.DataFrame) -> pd.DataFrame:
    from ai_trader.research.bookx import forward as BX

    return BX.pit_returns(m)


def stored_streams() -> tuple[pd.DataFrame, pd.DataFrame]:
    return ST.load()


def _spec_series(p: Path) -> pd.Series | None:
    """Daily spec A net R of one coin from a compare_build specs parquet (as bookx.forward.a_ws16)."""
    if not p.exists():
        return None
    d = pd.read_parquet(p)
    d = d[d.spec == "spec_a"]
    if d.empty:
        return None
    s = d.groupby("day")["r"].sum()
    idx = pd.RangeIndex(int(d["first_day"].min()), int(s.index.max()) + 1)
    s = s.reindex(idx).fillna(0.0)
    s.index = pd.DatetimeIndex([ST._i2d(i) for i in s.index])
    return s.astype(float)


def ledger_series(coin: str, now: datetime, work: Path) -> tuple[pd.Series | None, str]:
    """Universe-L coins: the bookx_fwd WS16 re-walk cache (read only). Others: compare_build.spec_symbol on the local lake
    into this module's own work dir (skips when the lake has too few bars)."""
    from ai_trader.agent import trend_sleeves as T

    if coin in T.UNIVERSE_L:
        from ai_trader.research.bookx import forward as BX

        return _spec_series(BX.WORK / "specs_cache" / "specs" / f"{coin}.parquet"), "bookx_ws16_cache"
    from ai_trader.research import compare_build as C

    wd = work / "specs_cache"
    wd.mkdir(parents=True, exist_ok=True)
    as_of = datetime(now.year, now.month, now.day, tzinfo=UTC)
    C.CACHE, C.AS_OF, C.BAR_AS_OF, C.END = wd, as_of, as_of + timedelta(hours=1), (as_of - timedelta(days=1)).date()
    try:
        r = C.spec_symbol(coin)
    except Exception as e:  # noqa: BLE001  (no lake data / frame failure = unproduced, flagged)
        return None, f"own_rewalk_failed:{type(e).__name__}"
    if r.get("skip"):
        return None, "own_rewalk_skip_no_lake_data"
    return _spec_series(wd / "specs" / f"{coin}.parquet"), "own_rewalk"


# ====================================================================== history / book
def history(stored: pd.DataFrame, bx_pit: pd.DataFrame, own_pit: pd.DataFrame, hist: dict[str, pd.Series], cols: list[str],
            ledger: set[str], end: pd.Timestamp) -> pd.DataFrame:
    """Calendar grid to `end`: the stored BOOKX streams (<= BACKTEST_END); for a ledger sid its frozen pre-entry snapshot on
    the days the stored stream does not cover (after BACKTEST_END, or everywhere if it has no stored stream) and its own
    point-in-time marks from its entry day; for the other sids the BOOKX point-in-time marks (exactly Fc's inputs). NaN after
    BACKTEST_END -> 0 (as bookv1.forward.history)."""
    S = stored.reindex(columns=cols).loc[:BACKTEST_END]
    start = S.index.min() if len(S) else BACKTEST_END
    grid = pd.date_range(start, max(end, BACKTEST_END), freq="D")
    H = S.reindex(grid)
    for c in cols:
        has_stored = c in stored.columns and stored[c].loc[:BACKTEST_END].notna().any()
        if c in ledger:
            if c in hist and len(hist[c]):
                h = hist[c].reindex(grid).dropna()
                h = h[h.index > BACKTEST_END] if has_stored else h
                H.loc[h.index, c] = h.to_numpy()
            src = own_pit
        else:
            src = bx_pit
        if len(src) and c in src.columns:
            p = src[c].reindex(grid).dropna()
            p = p[p.index > BACKTEST_END]
            H.loc[p.index, c] = p.to_numpy()
    H.loc[H.index > BACKTEST_END] = H.loc[H.index > BACKTEST_END].fillna(0.0)
    return H


def vol_scaled(H: pd.DataFrame, meta: pd.DataFrame) -> pd.DataFrame:
    from ai_trader.research.bookx import book as B

    kinds = pd.Series("daily", index=H.columns)
    known = [c for c in H.columns if c in meta.index]
    kinds.loc[known] = B.kind_of(meta.loc[known]).to_numpy()
    return B.vol_scale(H, kinds)


# ====================================================================== frozen spec
def _sha(path: str) -> str | None:
    import hashlib

    p = ST.ROOT / path
    if not p.exists():
        return None
    return hashlib.sha256(p.read_bytes()).hexdigest()


def freeze(P: dict[str, Path], bookx_coins: list[str], ledger_coins: list[str], now: datetime) -> dict:
    if P["frozen"].exists():
        return json.loads(P["frozen"].read_text(encoding="utf-8"))
    head = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=ST.ROOT, check=False).stdout.strip()
    fz = {"version": "bookv1.v1cprime", "hypothesis": HYP, "alias": "H-BOOKV1-Fc'", "registered_commit": REGISTERED_COMMIT,
          "git_head_at_freeze": head, "ts": now.isoformat(timespec="seconds"), "forward_start": str(FORWARD_START.date()),
          "read_day": str(READ_DAY.date()), "set_2027H1": list(SET_2027H1), "set_rule": "LIQ6-H (D-V1CH-1), data through 2026-12-17",
          "next_rebalance": str(NEXT_REBALANCE.date()), "bookx_coins": bookx_coins, "ledger_coins": ledger_coins,
          "definition": "v1c' = spec.compose(CRYPTO = 1/6 per LIQ6-H slot of WS16 spec A, FUT = V11, CARRY = 0; notional CARRY) book",
          "dd_p95_182d_IS_LIQ6H_V11": P95, "K2_dd_mult": K2_MULT, "W1_dd_mult": W1_MULT, "dd_threshold": K2_MULT * P95,
          "coverage_budget": "coin slot 1/12 each, FUT 1/2", "code_sha256": {c: _sha(c) for c in CODE}}
    P["frozen"].parent.mkdir(parents=True, exist_ok=True)
    P["frozen"].write_text(json.dumps(fz, indent=1, default=float), encoding="utf-8")
    return fz


# ====================================================================== cycle / status
def cycle(now: datetime | None = None, out: Path | None = None) -> dict:
    P = paths(out)
    now = now or datetime.now(UTC)
    today = pd.Timestamp(now.date())
    m_bx, producible = bookx_inputs()
    bookx_coins = [c for c in SET_2027H1 if sid(c) in producible]
    ledger_coins = [c for c in SET_2027H1 if c not in bookx_coins]
    if SP.FUT not in producible:
        raise RuntimeError("FUT stream not producible in BOOKX: the v1c' construction cannot run")
    fz = freeze(P, bookx_coins, ledger_coins, now)
    bookx_coins, ledger_coins = list(fz["bookx_coins"]), list(fz["ledger_coins"])

    # ledger coins: producers, entries, snapshots, marks
    series, src = {}, {}
    for c in ledger_coins:
        series[sid(c)], src[c] = ledger_series(c, now, P["work"])
    entries = json.loads(P["entries"].read_text(encoding="utf-8")) if P["entries"].exists() else {}
    state = entries.pop("_state", {})
    new_entries = update_entries(entries, state, series, now)
    for s in new_entries:
        P["hist"].mkdir(parents=True, exist_ok=True)
        snap = series[s][series[s].index < pd.Timestamp(entries[s])]
        snap.rename("r").to_frame().to_parquet(P["hist"] / f"{s.split('|')[-1]}.parquet")
    P["fwd"].mkdir(parents=True, exist_ok=True)
    P["entries"].write_text(json.dumps(entries | {"_state": state}, indent=1), encoding="utf-8")
    cm_old = _jsonl(P["coin_marks"])
    cm_new = record_coin_marks(cm_old, series, entries, now)
    _append(P["coin_marks"], cm_new)
    cm = cm_old + cm_new

    # finalisation
    lm_bx = m_bx.groupby("sid")["day"].max().to_dict() if len(m_bx) else {}
    lm_led = last_marked_ledger(cm)
    rows = _jsonl(P["book"])
    done = {r["day"] for r in rows}
    cand = [d for d in pd.date_range(FORWARD_START, today - pd.Timedelta(days=1), freq="D") if str(d.date()) not in done]
    fin = []
    for d in cand:
        lm = {sid(c): (pd.Timestamp(lm_bx[sid(c)]) if sid(c) in lm_bx else None) for c in bookx_coins}
        lm[SP.FUT] = pd.Timestamp(lm_bx[SP.FUT]) if SP.FUT in lm_bx else None
        for c in ledger_coins:
            s = sid(c)
            if s in entries and pd.Timestamp(entries[s]) <= d:
                lm[s] = lm_led.get(s)
        ok, missing = SP.finalisable(d, lm, today, WAIT_DAYS)
        if not ok:
            break
        empty = [c for c in ledger_coins if not (sid(c) in entries and pd.Timestamp(entries[sid(c)]) <= d)]
        fin.append((d, missing, empty))

    new_rows = []
    if fin:
        W, meta = stored_streams()
        cols = [sid(c) for c in SET_2027H1] + [SP.FUT]
        hist = {}
        for c in ledger_coins:
            hp = P["hist"] / f"{c}.parquet"
            if hp.exists():
                h = pd.read_parquet(hp)["r"]
                h.index = pd.DatetimeIndex(h.index)
                hist[sid(c)] = h
        H = history(W, bookx_pit(m_bx), pit_coin(cm), hist, cols, {sid(c) for c in ledger_coins}, fin[-1][0])
        V = vol_scaled(H, meta)
        A = active_mask(V.index, SET_2027H1, entries, bookx_coins)
        bk = compose_prime(V, SET_2027H1, active=A)
        cl = clusters_prime()
        ts = now.isoformat(timespec="seconds")
        for d, missing, empty in fin:
            row = bk.loc[d]
            new_rows.append({
                "day": str(d.date()), "v1cp_raw": float(row["v1cp"]), "M": float(row["M"]),
                "contrib": {k: float(row[f"contrib_{k}"]) for k in cl if k != "CARRY"},
                "e": {k: float(row[f"e_{k}"]) for k in cl if k != "CARRY"}, "L": {k: float(row[f"L_{k}"]) for k in cl if k != "CARRY"},
                "v": {s: float(np.nan_to_num(V.at[d, s])) * float(A.at[d, s]) for s in cols},
                "r": {s: float(np.nan_to_num(H.at[d, s])) * float(A.at[d, s]) for s in cols},
                "active": [c for c in SET_2027H1 if bool(A.at[d, sid(c)])], "empty_slots": empty, "missing": missing,
                "flags": [f"{c}: empty slot (no producible stream; {src.get(c, '?')})" for c in empty]
                + [f"{s}: no mark >= day (finalised after {WAIT_DAYS} days at 0)" for s in missing],
                "first_seen": ts})
        _append(P["book"], new_rows)
    allr = rows + new_rows
    st = summary(allr, fz) | {"entries": entries, "producer_source": src,
                               "last_marked": {**{s: str(pd.Timestamp(t).date()) for s, t in lm_bx.items() if s in [sid(c) for c in bookx_coins] + [SP.FUT]},
                                               **{s: str(t.date()) for s, t in lm_led.items()}}}
    P["status"].write_text(json.dumps(st, indent=1, default=float), encoding="utf-8")
    res = {"ts": now.isoformat(timespec="seconds"), "hypothesis": HYP, "finalised": [r["day"] for r in new_rows],
           "pending_from": next((str(d.date()) for d in cand[len(fin):]), None), "coin_marks_added": len(cm_new),
           "new_entries": new_entries, "no_entry_yet": [c for c in ledger_coins if sid(c) not in entries],
           "entries_open": bool(state.get("first_markable_cycle_done")), "producer_source": src, "days": len(allr)}
    _append(P["cycles"], [res])
    print(json.dumps(res))
    return res


def summary(rows: list[dict], fz: dict) -> dict:
    from ai_trader.research.bookx import book as B

    thr = fz["K2_dd_mult"] * fz["dd_p95_182d_IS_LIQ6H_V11"]
    w1 = fz["W1_dd_mult"] * fz["dd_p95_182d_IS_LIQ6H_V11"]
    out = {"hypothesis": HYP, "forward_start": fz["forward_start"], "read_due": fz["read_day"], "days": len(rows), "dd_threshold": -thr}
    if not rows:
        return out
    x = np.array([r["v1cp_raw"] for r in rows], float)
    dd = SP.max_dd(x)
    out["first_day"], out["last_day"] = rows[0]["day"], rows[-1]["day"]
    out["v1cp_raw"] = {"cum_ret": float(np.prod(1 + x) - 1), "sharpe": _f(B.sharpe(x)) if len(x) > 5 else None,
                       "nw_t": _f(B.nw_t(x)) if len(x) >= 20 else None, "max_dd": dd}
    out["K2_fires"] = bool(-dd > thr)
    out["W1_warning"] = bool(-dd > w1)
    n = len(rows)
    coins = fz["set_2027H1"]
    cov = {sid(c): 1 - sum(1 for r in rows if (sid(c) in r["missing"] or c in r["empty_slots"])) / n for c in coins}
    cov[SP.FUT] = 1 - sum(1 for r in rows if SP.FUT in r["missing"]) / n
    budget = {sid(c): 1 / 12 for c in coins} | {SP.FUT: 0.5}
    out["coverage"] = {"per_stream": cov, "budget_share_with_80pct_days": float(sum(budget[s] for s, c in cov.items() if c >= 0.8))}
    out["empty_slot_days"] = {c: sum(1 for r in rows if c in r["empty_slots"]) for c in coins}
    return out


def status(out: Path | None = None) -> dict:
    P = paths(out)
    fz = json.loads(P["frozen"].read_text(encoding="utf-8"))
    st = summary(_jsonl(P["book"]), fz)
    print(json.dumps(st, indent=1, default=float))
    return st


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="forward_prime")
    ap.add_argument("cmd", nargs="?", default="status", choices=("cycle", "status"))
    ap.add_argument("--out", default=None, help="output directory (default data/research/bookv1_prime); use a scratch dir for dry runs")
    a = ap.parse_args(argv)
    out = Path(a.out) if a.out else None
    if a.cmd == "cycle":
        cycle(out=out)
    else:
        status(out)


if __name__ == "__main__":
    main()
