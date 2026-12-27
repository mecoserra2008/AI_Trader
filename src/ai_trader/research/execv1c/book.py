"""EXECV1C Stage 2: Book v1c under each execution policy (H-EXECV1C-B, D-EXECV1C-K).

The six WS16|spec_a|coin columns of the BOOKX stream matrix W are replaced by the policy's daily MTM R streams (study.py),
then the FROZEN Book v1 code builds the book exactly as bookv1.v1c.books does (vol_scale -> spec.compose of v1b ->
v1c = book - contrib_CARRY). bookv1 / bookx are imported, never edited. Writes data/research/execv1c/book.json.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/ops/governor.py run --mb 900 --slots light --threads 1 --name execv1c_book -- \
        .venv/Scripts/python.exe -W ignore -m ai_trader.research.execv1c.book
"""

from __future__ import annotations

import json
from datetime import UTC, datetime

import numpy as np
import pandas as pd

from ai_trader.research.execv1c import common as C

SEG_B = {"IS": ("2023-01-01", "2026-06-30"), "HO": ("2026-07-01", C.END_DAY)}
SEG_K = {"IS22": ("2022-01-01", "2026-06-30"), "HO": ("2026-07-01", C.END_DAY)}
WF_YEARS = (2023, 2024, 2025, 2026)


def sid(sym: str) -> str:
    return f"WS16|spec_a|{sym}"


def coin_streams(col: str = "r") -> dict[str, dict[str, pd.Series]]:
    """policy -> coin -> daily R series over [first entry day, last day] (0 inside, as bookx.streams.specs builds it)."""
    out: dict[str, dict[str, pd.Series]] = {}
    for sym in C.COINS:
        d = pd.read_parquet(C.OUT / "coin" / sym / "daily.parquet")
        for pol, g in d.groupby("policy"):
            s = g.set_index("day")[col].astype(float)
            first = int(g["first_day"].iloc[0])
            idx = pd.RangeIndex(first, int(s.index.max()) + 1)
            s = s.reindex(idx).fillna(0.0)
            s.index = pd.to_datetime(np.asarray(s.index, dtype=np.int64), unit="D")
            out.setdefault(str(pol), {})[sym] = s
    return out


def load_trades() -> pd.DataFrame:
    t = pd.concat([pd.read_parquet(C.OUT / "coin" / s / "trades.parquet") for s in C.COINS], ignore_index=True)
    t["exit_day"] = pd.to_datetime(t["exit_ms"], unit="ms").dt.normalize()
    t["entry_day"] = pd.to_datetime(t["entry_ms"], unit="ms").dt.normalize()
    return t


def wf_choice(trades: pd.DataFrame, years=WF_YEARS, candidates=C.CANDIDATES, start: str = "2022-01-01", col: str = "r") -> dict[int, str]:
    """At 1 January Y: the candidate with the highest mean net R per closed trade over exits in [start, Y-01-01) (ties: the
    first in `candidates`, TAKER first)."""
    out = {}
    for y in years:
        cut = pd.Timestamp(f"{y}-01-01")
        m = (trades["exit_day"] >= pd.Timestamp(start)) & (trades["exit_day"] < cut)
        means = trades[m].groupby("policy")[col].mean()
        best, bv = candidates[0], -np.inf
        for c in candidates:
            v = means.get(c, np.nan)
            if np.isfinite(v) and v > bv + 1e-15:
                best, bv = c, float(v)
        out[y] = best
    return out


def wf_streams(S: dict[str, dict[str, pd.Series]], choice: dict[int, str], before: str = "TAKER") -> dict[str, pd.Series]:
    out = {}
    for sym in C.COINS:
        parts = []
        b = S[before][sym]
        parts.append(b[b.index < pd.Timestamp(f"{min(choice)}-01-01")])
        for y, pol in sorted(choice.items()):
            s = S[pol][sym]
            parts.append(s[(s.index >= pd.Timestamp(f"{y}-01-01")) & (s.index <= pd.Timestamp(f"{y}-12-31"))])
        out[sym] = pd.concat(parts).sort_index()
    return out


class Builder:
    """Holds W / meta once; builds v1c with replaced WS16 coin streams through the frozen bookv1 code."""

    def __init__(self) -> None:
        from ai_trader.research.bookv1 import backtest as BT
        from ai_trader.research.bookv1 import spec as SP
        from ai_trader.research.bookx import book as B

        self.BT, self.SP, self.B = BT, SP, B
        self.W, self.V, self.meta = BT.load_v()
        self.cl = SP.clusters(SP.base_variant("v1b"))
        self.notional = SP.notional_of("v1b")

    def v1c(self, streams: dict[str, pd.Series] | None = None) -> pd.Series:
        W = self.W.copy()
        if streams is not None:
            for sym, s in streams.items():
                W[sid(sym)] = s.reindex(W.index)
        V = self.B.vol_scale(W, self.B.kind_of(self.meta))
        bk = self.SP.compose(V, self.cl, crypto_cap=self.SP.CRYPTO_CAP, notional=self.notional, raw=W)
        return bk["book"] - bk["contrib_CARRY"]


def trade_stats(t: pd.DataFrame, col: str = "r") -> dict:
    out = {}
    closed = t[t["why"] != "end"]
    for pol, g in closed.groupby("policy"):
        e = {}
        for seg, m in (("IS22", (g["entry_day"] >= "2022-01-01") & (g["entry_ms"] < C.CUT_MS)), ("HO", g["entry_ms"] >= C.CUT_MS)):
            x = g[m]
            e[seg] = {"n": int(len(x)), "mean_R": float(x[col].mean()) if len(x) else None,
                      "entry_kinds": {str(k): int(v) for k, v in x["kind"].value_counts().items()},
                      "exit_kinds": {str(k): int(v) for k, v in x["xkind"].value_counts().items()}}
        out[str(pol)] = e
    return out


def run() -> dict:
    from ai_trader.research import ledger as L
    from ai_trader.research.metals import book as MB
    from ai_trader.research.volmon import sizing as Z

    bd = Builder()
    S = coin_streams("r")
    Sm = coin_streams("r_ms")
    res: dict = {"ts": datetime.now(UTC).isoformat(timespec="seconds"), "segments_B": SEG_B, "segments_K": SEG_K}
    # ---- reproduction (META2 rule 5): OFFICIAL streams vs W, OFFICIAL book vs book_daily_v1c.parquet and the published Sharpe
    rep = {}
    for sym in C.COINS:
        w = bd.W[sid(sym)]
        s = S["OFFICIAL"][sym].reindex(w.index)
        rep[sym] = float((w.fillna(0) - s.fillna(0)).abs().max())
    base = bd.v1c(None)
    off = bd.v1c(S["OFFICIAL"])
    pub = pd.read_parquet(bd.BT.OUT / "book_daily_v1c.parquet")["v1c"]
    common = pub.index.intersection(off.index)
    pubstats = json.loads((bd.BT.OUT / "v1c_backtest.json").read_text(encoding="utf-8"))["variants"]["v1c"]
    rep_is = bd.BT.stats(off.loc[bd.BT.IS0:bd.BT.CUT - pd.Timedelta(days=1)])["sharpe"]
    rep_ho = bd.BT.stats(off.loc[bd.BT.CUT:bd.BT.END])["sharpe"]
    res["repro"] = {"stream_max_abs_diff": rep, "book_vs_W_rebuild_max_abs_diff": float((off - base).abs().max()),
                    "book_vs_published_parquet_max_abs_diff": float((off.loc[common] - pub.loc[common]).abs().max()),
                    "sharpe_IS": [rep_is, pubstats["IS"]["sharpe"]], "sharpe_HO": [rep_ho, pubstats["HO"]["sharpe"]]}
    print(json.dumps(res["repro"], default=float), flush=True)
    # ---- books per policy (official costs) + measured-spread sensitivity
    books = {p: bd.v1c(S[p]) for p in C.POLICIES}
    books_ms = {f"{p}_ms": bd.v1c(Sm[p]) for p in ("OFFICIAL", "TAKER", "CHASE_15")}
    books_x = {p: bd.v1c(S[p]) for p in C.EXPLORATORY}
    tr = load_trades()
    choice = wf_choice(tr)
    books["WF"] = bd.v1c(wf_streams(S, choice))
    res["wf_choice"] = {str(k): v for k, v in choice.items()}
    res["wf_choice_means"] = {str(y): {p: float(tr[(tr["exit_day"] >= "2022-01-01") & (tr["exit_day"] < f"{y}-01-01") & (tr["policy"] == p)]["r"].mean())
                                       for p in C.CANDIDATES} for y in WF_YEARS}
    res["trades"] = trade_stats(tr)
    res["trades_ms"] = {p: v for p, v in trade_stats(tr, "r_ms").items() if p in ("OFFICIAL", "TAKER", "CHASE_15")}
    allb = {**books, **books_ms, **books_x}
    segs_b = {k: (pd.Timestamp(a), pd.Timestamp(b)) for k, (a, b) in SEG_B.items()}
    segs_k = {k: (pd.Timestamp(a), pd.Timestamp(b)) for k, (a, b) in SEG_K.items()}
    # primary H-EXECV1C-B
    cmpB = MB.compare(allb, [("WF", "TAKER"), ("WF", "OFFICIAL")], segs_b)
    d_is, d_ho = cmpB["IS"]["WF|TAKER"]["diff"], cmpB["HO"]["WF|TAKER"]["diff"]
    res["B"] = {"compare": cmpB, "verdict": Z.verdict_3a(d_is, d_ho),
                "mde_sharpe": {seg: {"a15": (1.036 + 0.842) * cmpB[seg]["WF|TAKER"]["diff"]["se"], "a05": (1.645 + 0.842) * cmpB[seg]["WF|TAKER"]["diff"]["se"]}
                               for seg in segs_b}}
    # D-EXECV1C-K: every fixed policy vs TAKER and vs OFFICIAL
    pairs = [(p, "TAKER") for p in C.POLICIES if p != "TAKER"] + [(p, "OFFICIAL") for p in C.CANDIDATES] + \
            [("CHASE_15_ms", "TAKER_ms"), ("CHASE_15_ms", "OFFICIAL_ms"), ("TAKER_ms", "OFFICIAL_ms")]
    res["K"] = MB.compare(allb, pairs, segs_k)
    res["K_B_segments"] = MB.compare(allb, [(p, "TAKER") for p in C.CANDIDATES if p != "TAKER"] + [("CHASE_15", "OFFICIAL")], segs_b)
    # POST HOC exploratory (not registered, no verdict): maker entries + taker exits (the paper design)
    res["exploratory_post_hoc"] = {"note": "not registered; added after Stage 1 showed maker exits losing IS; no verdict",
                                   "K": MB.compare(allb, [(p, "TAKER") for p in C.EXPLORATORY] + [(p, "OFFICIAL") for p in C.EXPLORATORY], segs_k),
                                   "B_segments": MB.compare(allb, [(p, "TAKER") for p in C.EXPLORATORY], segs_b)}
    # DSR of the WF book (information): N = ledger TREND + 7
    n_tr = L.n_trials("TREND") + len(C.CANDIDATES)
    x = books["WF"].loc[segs_b["IS"][0]:segs_b["IS"][1]].fillna(0).to_numpy()
    srs = [Z.sharpe(books[p].loc[segs_b["IS"][0]:segs_b["IS"][1]].fillna(0).to_numpy()) for p in C.CANDIDATES]
    res["dsr_WF_IS"] = {"n_trials": n_tr, **MB.dsr(x, srs, n_tr, 365.0)}
    C.OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(allb).loc["2021-01-01":C.END_DAY].to_parquet(C.OUT / "books.parquet")
    (C.OUT / "book.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    return res


if __name__ == "__main__":
    r = run()
    print(json.dumps({"repro": r["repro"], "wf": r["wf_choice"], "B": r["B"]["verdict"]}, default=float))
