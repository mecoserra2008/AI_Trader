"""INTAKE3 Book v1c section-3a tests (H-IN3-14a..e) and the deflated Sharpe (D-IN3-3).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/ops/governor.py run --mb 1000 --slots light --threads 1 --name in3_book -- \
        .venv/Scripts/python.exe -W ignore -m ai_trader.research.intake3.book
      -> data/research/intake3/book.json

Each tradeable stream is a fourth cluster through the frozen bookv1.spec.compose (metals.book.compose_book, imported); the
base v1c is reconciled to data/research/bookv1/book_daily_v1c.parquet first.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime

import numpy as np
import pandas as pd

from ai_trader.research.intake3 import common as C
from ai_trader.research.metals import book as MB
from ai_trader.research.metals import common as MC

STREAMS = {  # id -> (file, column, kind)
    "H-IN3-14a": ("opt_streams.parquet", "M-GEXP", "crypto"),
    "H-IN3-14b": ("opt_streams.parquet", "M-GEXV", "crypto"),
    "H-IN3-14c": ("opt_streams.parquet", "M-NBP", "crypto"),
    "H-IN3-14d": ("fskew_streams.parquet", "FSKEW", "futures"),
    "H-IN3-14e": ("vcf_streams.parquet", "M-VCF", "futures"),
}
# EXPLORATORY, NOT REGISTERED (added after FSKEW-FIN reached the section-3a tier; post hoc, disclosed; counted in K_IN3)
STREAMS_X = {"X-FSKEW-FIN": ("fskew_streams.parquet", "FSKEW-FIN", "futures")}
B_IS0, B_IS1, B_HO0, B_END = pd.Timestamp("2021-01-01"), pd.Timestamp("2026-06-30"), pd.Timestamp("2026-07-01"), pd.Timestamp("2026-12-22")


def load_stream(fname: str, col: str) -> pd.Series:
    s = pd.read_parquet(C.OUT / fname)[col]
    s.index = pd.to_datetime(s.index)
    return s.sort_index()


def run() -> dict:
    from ai_trader.research.bookv1 import spec as SP
    from ai_trader.research.volmon import sizing as Z

    W, V, meta, B, _ = MB.load_streams()
    idx = V.index
    ref = pd.read_parquet(C.ROOT / "data" / "research" / "bookv1" / "book_daily_v1c.parquet")
    base_cl = SP.clusters("v1")
    base = MB.compose_book(V, W, base_cl)["v1c"]
    rc = float((base.reindex(ref.index) - ref["v1c"]).abs().max())
    if not rc < 1e-10:
        raise SystemExit(f"v1c reconciliation failed: {rc}")
    res = {"ts": datetime.now(UTC).isoformat(timespec="seconds"), "reconcile_base": rc, "streams": {}}
    books = {"BASE": base}
    for hid, (fname, col, kind) in (STREAMS | STREAMS_X).items():
        s = load_stream(fname, col)
        min_rows = 180 if kind == "crypto" else MC.GATE_MIN_ROWS
        g = MC.gate(s, range(2021, 2027), min_rows=min_rows)
        mask = MC.gate_mask(idx, g)
        raw = MC.to_calendar(s, end=idx.max()).reindex(idx)
        v = B.vol_scale(raw.to_frame("x"), pd.Series("daily", index=["x"]))["x"]
        for tag, m in (("WF", mask), ("ST", pd.Series(1.0, index=idx))):
            V2, W2 = V.copy(), W.copy()
            V2["IN3"], W2["IN3"] = v * m, raw * m
            bk = MB.compose_book(V2, W2, {**base_cl, "IN3": {"IN3": 1.0}})
            books[f"{hid}|{tag}"] = bk["v1c"]
        res["streams"][hid] = {"col": col, "gate": {str(k): bool(x) for k, x in g.items()}, "first": str(s[s != 0].index.min().date()) if (s != 0).any() else None}
    segs = {"llm_in_sample": (B_IS0, B_IS1), "clean_holdout": (B_HO0, B_END)}
    pairs = [(f"{h}|{t}", "BASE") for h in (STREAMS | STREAMS_X) for t in ("WF", "ST")]
    cmp_ = MB.compare(books, pairs, segs)
    for sv in cmp_.values():          # a gate that never opens leaves the book unchanged up to float noise: Delta := 0
        for d in sv.values():
            if abs(d["diff"]["diff"]) < 1e-9:
                d["diff"].update(diff=0.0, p_le0=1.0, p_ge0=1.0, noise_zeroed=True)
    res["compare"] = {s: {p: {"alt_sharpe": d["alt"]["sharpe"], "base_sharpe": d["base"]["sharpe"], "diff": d["diff"]["diff"],
                              "p_le0": d["diff"]["p_le0"], "p_ge0": d["diff"]["p_ge0"], "ci90": d["diff"]["ci90"], "corr": d["corr"],
                              "es5_diff": d["es5_diff"]["diff"]} for p, d in v.items()} for s, v in cmp_.items()}
    res["verdicts"] = {}
    for h in STREAMS:
        a, b = cmp_["llm_in_sample"][f"{h}|WF|BASE"]["diff"], cmp_["clean_holdout"][f"{h}|WF|BASE"]["diff"]
        res["verdicts"][h] = Z.verdict_3a(a, b) | {"p_IS": a["p_le0"], "diff_IS": a["diff"], "diff_HO": b["diff"]}
    res["exploratory"] = {}
    for h in STREAMS_X:
        a, b = cmp_["llm_in_sample"][f"{h}|WF|BASE"]["diff"], cmp_["clean_holdout"][f"{h}|WF|BASE"]["diff"]
        res["exploratory"][h] = Z.verdict_3a(a, b) | {"p_IS": a["p_le0"], "diff_IS": a["diff"], "diff_HO": b["diff"], "registered": False}
    C.out("book.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    return res


if __name__ == "__main__":
    r = run()
    print(json.dumps(r["verdicts"], indent=1, default=float))
