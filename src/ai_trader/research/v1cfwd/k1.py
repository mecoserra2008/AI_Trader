"""D-V1C-1: the book v1 spec A K1 monitor on closed trades only.

The frozen monitor (bookv1/forward.py spec_a_exits + kill_rules) reads n_exit / r_exit of the BOOKX WS16 re-walk cache.
compare_build.spec_symbol (compare_build.py:116-119) counts EVERY trade of the walk there, including the position still
open at the data end, which trend_spec.walk closes at the last bar with why = 'end' (trend_spec.py:457). Each daily
re-walk moves that 'exit' to the newest day, so bookv1 appends a new (coin, day) 'exit' every cycle while the position is
open. K1 is registered on trades ('a sleeve's mean over its first 100 trades'), so the open position must not count.

This module re-walks spec A per coin with the same frozen calls (nothing written to any BOOKX / compare cache) and keeps the
closed trades. It does not touch the frozen files: changing forward.py or compare_build.py would change hashes pinned in
data/research/bookv1/frozen_spec*.json (docs/BOOK_V1.md section 8).

    .venv/Scripts/python.exe -m ai_trader.research.v1cfwd.k1     # writes data/research/v1cfwd/k1_closed.json
"""

from __future__ import annotations

import json
import sys
from datetime import UTC, datetime

import pandas as pd

from ai_trader.research.bookv1 import spec as SP
from ai_trader.research.v1cfwd import common as CM

K1_FIRST_N, K1_MEAN_R = 100, -0.30            # = data/research/bookv1/frozen_spec.json kill.K1_first_n / K1_mean_R


def walk_trades(sym: str, as_of: datetime) -> pd.DataFrame:
    """spec A trades of one coin, exactly as compare_build.spec_symbol walks them at `as_of` (= its C.AS_OF), with why."""
    import polars as pl

    from ai_trader.research import compare_build as C
    from ai_trader.research import port_study as P
    from ai_trader.research import stress as S
    from ai_trader.research import trend_spec as TS

    C._cap_duckdb()
    ctx = S.load_ctx(sym, as_of, need_rb=False)
    cols = ["sym", "entry_ts", "exit_ts", "side", "why", "r_net", "exit_day"]
    if ctx is None:
        return pd.DataFrame(columns=cols)
    zs = TS.zoo_signals(ctx.f4)
    sig = TS.ensembles(zs, ctx.f4, None)["zoo_ew"]
    bars = TS.make_bars(ctx.f4, ctx.f1, ctx.path, None)
    tr = S._norm(S.annotate(TS.walk(sig, bars, TS.Spec("zoo_ew")), ctx, "spec_a", "base"))
    if tr.height == 0:
        return pd.DataFrame(columns=cols)
    rn = S.r_net(tr)
    xd = P._day(S._ms(tr["exit_ts"]))
    df = tr.select("entry_ts", "exit_ts", "side", "why").with_columns(pl.Series("r_net", rn)).to_pandas()
    df["exit_day"] = [CM.EPOCH + pd.Timedelta(days=int(i)) for i in xd]
    df.insert(0, "sym", sym)
    return df[cols]


def classify_exits(exits: list[dict], trades: pd.DataFrame, tol: float = 1e-6) -> list[dict]:
    """Each exits.jsonl row -> CLOSED iff a closed trade (why != 'end') of that coin exits on that day with the same summed R
    (within tol, R as logged may be revised by later data), else PHANTOM. A closed exit with a different R is CLOSED_REVISED."""
    out = []
    closed = trades[trades["why"] != "end"]
    for x in exits:
        day = pd.Timestamp(x["day"])
        m = closed[(closed["sym"] == x["sym"]) & (closed["exit_day"] == day)]
        if m.empty:
            status = "phantom"
        elif abs(float(m["r_net"].sum()) - float(x["r_exit"])) <= tol and len(m) == int(round(float(x["n_exit"]))):
            status = "closed"
        else:
            status = "closed_revised"
        out.append({**{k: x[k] for k in ("sym", "day", "n_exit", "r_exit")}, "status": status,
                    "closed_n": int(len(m)), "closed_r": float(m["r_net"].sum()) if len(m) else None})
    return out


def k1_closed(trades: pd.DataFrame, start: pd.Timestamp = CM.FB_START, n: int = K1_FIRST_N, thr: float = K1_MEAN_R) -> dict:
    """K1 for the pooled spec A coins on closed trades with exit day >= start (spec.first_n_mean, as kill_rules does)."""
    c = trades[(trades["why"] != "end") & (trades["exit_day"] >= start)]
    if c.empty:
        return {"trades": 0, "mean_R": None, "fires": False, "list": []}
    g = c.groupby("exit_day").agg(n_exit=("r_net", "size"), r_exit=("r_net", "sum"))
    k, mean = SP.first_n_mean(g["n_exit"].astype(float), g["r_exit"], n)
    return {"trades": k, "mean_R": mean, "fires": bool(k >= n and mean is not None and mean < thr),
            "list": [{"sym": r.sym, "exit_day": str(r.exit_day.date()), "why": r.why, "r_net": float(r.r_net)} for r in c.itertuples()]}


def logged_k1() -> dict:
    st = json.loads((CM.BOOKV1_FWD / "status.json").read_text(encoding="utf-8"))
    return st.get("kill_rules", {}).get("K1_CRYPTO_specA", {})


def run(as_of: datetime | None = None, coins=SP.COINS, write: bool = True) -> dict:
    now = datetime.now(UTC)
    as_of = as_of or now.replace(hour=0, minute=0, second=0, microsecond=0)
    trades = pd.concat([walk_trades(c, as_of) for c in coins], ignore_index=True)
    exits = CM.jsonl(CM.BOOKV1_FWD / "exits.jsonl")
    cls = classify_exits(exits, trades)
    opened = trades[trades["why"] == "end"]
    res = {"ts": now.isoformat(timespec="seconds"), "as_of": as_of.isoformat(), "coins": list(coins),
           "exits_rows": len(cls), "closed": sum(1 for r in cls if r["status"] == "closed"),
           "closed_revised": sum(1 for r in cls if r["status"] == "closed_revised"),
           "phantom": sum(1 for r in cls if r["status"] == "phantom"), "rows": cls,
           "open_positions": [{"sym": r.sym, "entry": str(r.entry_ts), "side": int(r.side), "r_if_closed_now": float(r.r_net)} for r in opened.itertuples()],
           "k1_logged": logged_k1(), "k1_closed_only": k1_closed(trades),
           "note": "K1 on closed spec A trades (why != 'end') with exit day >= 2026-12-24; report only, no trading action exists"}
    res["phantom_share"] = res["phantom"] / res["exits_rows"] if res["exits_rows"] else None
    if write:
        CM.OUT.mkdir(parents=True, exist_ok=True)
        (CM.OUT / "k1_closed.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    return res


if __name__ == "__main__":
    r = run()
    print(json.dumps({k: r[k] for k in ("exits_rows", "closed", "closed_revised", "phantom")} | {"k1_closed_only": {k: v for k, v in r["k1_closed_only"].items() if k != "list"}}, default=float))
    sys.exit(0)
