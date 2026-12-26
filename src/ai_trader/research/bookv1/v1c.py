"""Book v1c = Book v1b without the carry cell (H-BOOKV1-Fc, research/hypotheses_pending/BOOKV1_c.yaml; user decision
2026-12-26 after CARRYX). The carry budget (1/3 of capital, notional-sized in v1b) goes to cash; nothing else changes:

    v1c_t = v1b_t - contrib_CARRY_t           (the same M, L_k, e_k, crypto cap; the overlay version likewise)

v1 / v1b and their files (spec.py, backtest.py, forward.py, frozen_spec.json, book_marks.jsonl) are not touched. The
forward v1c is DERIVED from the first-seen v1b marks (book_marks.jsonl), so it inherits their point-in-time rules.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/ops/governor.py run --mb 800 --slots light --threads 1 --name bookv1c -- \
        .venv/Scripts/python.exe -W ignore -m ai_trader.research.bookv1.v1c backtest   # -> v1c_backtest.json + frozen_spec_v1c.json
    ... -m ai_trader.research.bookv1.v1c cycle      # idempotent; after the bookv1 forward cycle (bookv1_fwd loop)
    ... -m ai_trader.research.bookv1.v1c status
"""

from __future__ import annotations

import json
import subprocess
import sys
from datetime import UTC, datetime

import numpy as np
import pandas as pd

from ai_trader.research.bookv1 import spec as SP

FORWARD_START = pd.Timestamp("2026-12-27")      # first book day after the registration
READ_DAY = pd.Timestamp("2027-06-26")           # 182 book days
VARIANTS = {"v1c": "v1b", "v1cP": "v1bP"}       # v1c variant -> the v1b variant it is derived from
CODE = ("src/ai_trader/research/bookv1/v1c.py", "src/ai_trader/research/bookv1/spec.py", "src/ai_trader/research/bookv1/backtest.py",
        "src/ai_trader/research/bookv1/forward.py")


def _paths():
    from ai_trader.research.bookv1 import forward as F

    return F.OUT, F.FWD, F.BOOK_MARKS


def books(variant_b: str) -> pd.DataFrame:
    from ai_trader.research.bookv1 import backtest as BT

    W, V, meta = BT.load_v()
    cl = SP.clusters(SP.base_variant(variant_b))
    bk = SP.compose(V, cl, crypto_cap=SP.CRYPTO_CAP, notional=SP.notional_of(variant_b), raw=W)
    bk["v1c"] = bk["book"] - bk["contrib_CARRY"]
    return bk


def backtest() -> dict:
    from ai_trader.research.bookv1 import backtest as BT

    OUT, _, _ = _paths()
    res = {"ts": datetime.now(UTC).isoformat(timespec="seconds"), "label": "IN-SAMPLE (components chosen with hindsight; HO used in the selection)",
           "segments": {"IS": [str(BT.IS0.date()), str((BT.CUT - pd.Timedelta(days=1)).date())], "HO": [str(BT.CUT.date()), str(BT.END.date())]},
           "variants": {}}
    daily = {}
    for vc, vb in VARIANTS.items():
        bk = books(vb)
        for name, col in ((vc, "v1c"), (vb, "book")):
            r = bk[col]
            is_, ho = r.loc[BT.IS0:BT.CUT - pd.Timedelta(days=1)], r.loc[BT.CUT:BT.END]
            res["variants"][name] = {"IS": BT.stats(is_), "HO": BT.stats(ho), "per_year": BT.per_year(r.loc[BT.IS0:BT.END]),
                                     "dd_p95_182d_IS": SP.dd_p95(is_), "worst_days_IS": {str(d.date()): float(v) for d, v in is_.nsmallest(5).items()}}
            daily[name] = r
    (OUT / "v1c_backtest.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    pd.DataFrame(daily).loc[BT.IS0:BT.END].to_parquet(OUT / "book_daily_v1c.parquet")
    freeze(res)
    return res


def freeze(res: dict) -> dict:
    from ai_trader.research.bookv1 import backtest as BT

    OUT, _, _ = _paths()
    p = OUT / "frozen_spec_v1c.json"
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))       # frozen once, before the first forward book day
    head = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=BT.ST.ROOT, check=False).stdout.strip()
    fz = {"version": "bookv1.v1c", "hypothesis": "H-BOOKV1-Fc", "git_head_at_freeze": head, "ts": datetime.now(UTC).isoformat(timespec="seconds"),
          "forward_start": str(FORWARD_START.date()), "read_day": str(READ_DAY.date()), "definition": "v1c = v1b book - contrib_CARRY (raw and overlaid)",
          "dd_p95_182d_IS_v1cP": res["variants"]["v1cP"]["dd_p95_182d_IS"], "dd_p95_182d_IS_v1c": res["variants"]["v1c"]["dd_p95_182d_IS"],
          "K2_dd_mult": 2.0, "code_sha256": {c: BT.sha(c) for c in CODE}}
    p.write_text(json.dumps(fz, indent=1, default=float), encoding="utf-8")
    return fz


def _jsonl(p) -> list[dict]:
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()] if p.exists() else []


def cycle(now: datetime | None = None) -> dict:
    """Derive v1c rows from the first-seen v1b book marks (days >= FORWARD_START), append-only."""
    OUT, FWD, BOOK_MARKS = _paths()
    now = now or datetime.now(UTC)
    fz = json.loads((OUT / "frozen_spec_v1c.json").read_text(encoding="utf-8"))
    out_p = FWD / "book_marks_v1c.jsonl"
    have = {r["day"] for r in _jsonl(out_p)}
    new = []
    for m in _jsonl(BOOK_MARKS):
        if pd.Timestamp(m["day"]) < FORWARD_START or m["day"] in have:
            continue
        b = m["books"]["v1b"]
        new.append({"day": m["day"], "v1c_raw": b["raw"] - b["contrib"]["CARRY"], "v1c_ov": b["ov"] - b["contrib_ov"]["CARRY"],
                    "v1b_raw": b["raw"], "carry_contrib": b["contrib"]["CARRY"], "contrib": {k: v for k, v in b["contrib"].items() if k != "CARRY"},
                    "missing": m.get("missing", []), "v1b_first_seen": m.get("first_seen"), "first_seen": now.isoformat(timespec="seconds")})
    if new:
        FWD.mkdir(parents=True, exist_ok=True)
        with out_p.open("a", encoding="utf-8", newline="\n") as f:
            for r in new:
                f.write(json.dumps(r, default=float) + "\n")
    st = summary(_jsonl(out_p), fz)
    (FWD / "status_v1c.json").write_text(json.dumps(st, indent=1, default=float), encoding="utf-8")
    print(json.dumps({"ts": now.isoformat(timespec="seconds"), "added": [r["day"] for r in new], "days": st["days"]}))
    return st


def summary(rows: list[dict], fz: dict) -> dict:
    from ai_trader.research.bookx import book as B

    out = {"hypothesis": "H-BOOKV1-Fc", "forward_start": fz["forward_start"], "read_due": fz["read_day"], "days": len(rows),
           "dd_threshold": -fz["K2_dd_mult"] * fz["dd_p95_182d_IS_v1cP"]}
    for k in ("v1c_raw", "v1c_ov"):
        x = np.array([r[k] for r in rows], float)
        if len(x):
            dd = SP.max_dd(x)
            out[k] = {"cum_ret": float(np.prod(1 + x) - 1), "sharpe": B.sharpe(x) if len(x) > 5 else None,
                      "nw_t": B.nw_t(x) if len(x) >= 20 else None, "max_dd": dd}
    if rows:
        out["K2_fires"] = bool(-out["v1c_raw"]["max_dd"] > fz["K2_dd_mult"] * fz["dd_p95_182d_IS_v1cP"])
    return out


def status() -> dict:
    OUT, FWD, _ = _paths()
    fz = json.loads((OUT / "frozen_spec_v1c.json").read_text(encoding="utf-8"))
    st = summary(_jsonl(FWD / "book_marks_v1c.jsonl"), fz)
    print(json.dumps(st, indent=1, default=float))
    return st


if __name__ == "__main__":
    {"backtest": backtest, "cycle": cycle, "status": status}[sys.argv[1] if len(sys.argv) > 1 else "status"]()
