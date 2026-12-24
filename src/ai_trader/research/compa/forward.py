"""COMPA-F forward paper marker: TME-F, the Treasury month-end stream (block COMPA_F, research/hypotheses_pending/
COMPA_F.yaml). PAPER ONLY: public data (yfinance daily ZF=F, ZN=F, ZB=F), no keys, no orders, no venue writes.

Idempotent and first-seen: each cycle downloads ~2 years of daily futures bars, rebuilds the frozen TME primary (H-COMPA-16:
equal-risk ZF / ZN / ZB, long over the last 3 grid days of each month, roll-cleaned by trendsr.data.roll_frame 'cal', vol
scaled, TRENDSR costs) and appends ONLY dates not yet in the ledger. A date is marked once its calendar month is complete
in the data (the month-end window is only known then); recorded rows are never rewritten.

    python -m ai_trader.research.compa.forward cycle     # one marking cycle (safe to repeat; run at least monthly)
    python -m ai_trader.research.compa.forward status
    python -m ai_trader.research.compa.forward read      # on / after 2027-07-01 only
    python -m ai_trader.research.compa.forward freeze    # frozen_spec.json (code hashes, marginal scale)
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[4]
FWD = ROOT / "data" / "research" / "compa" / "forward"
MARKS = FWD / "marks.jsonl"
CYCLES = FWD / "cycles.jsonl"
FROZEN = FWD / "frozen_spec.json"
START = pd.Timestamp("2026-12-25")
READ_DUE = pd.Timestamp("2027-07-01")
STREAM, HYP = "TME-F", "H-COMPA-F1"
TICKERS = {"ZF": "ZF=F", "ZN": "ZN=F", "ZB": "ZB=F"}
CODE_FILES = ("src/ai_trader/research/compa/forward.py", "src/ai_trader/research/compa/core.py",
              "src/ai_trader/research/compa/strategies.py", "src/ai_trader/research/trendsr/data.py")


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


def code_sha() -> dict:
    return {f: hashlib.sha256((ROOT / f).read_bytes().replace(bytes([13, 10]), bytes([10]))).hexdigest() for f in CODE_FILES}


def _yf(sym: str) -> pd.DataFrame:
    import time

    import yfinance as yf
    for attempt in range(3):
        try:
            d = yf.download(sym, period="2y", interval="1d", auto_adjust=False, progress=False, threads=False)
            break
        except Exception:                                    # noqa: BLE001 - network retry
            time.sleep(3 * (attempt + 1))
    else:
        raise RuntimeError(f"download failed: {sym}")
    if isinstance(d.columns, pd.MultiIndex):
        d.columns = [c[0] for c in d.columns]
    d.columns = [str(c).lower().replace(" ", "_") for c in d.columns]
    d.index = pd.to_datetime(d.index).tz_localize(None).normalize()
    d = d[~d.index.duplicated(keep="last")].sort_index().dropna(subset=["close"])
    return d[(d.index.day_of_week < 5) & (d["close"] > 0)]


def stream_tme() -> pd.Series:
    """The frozen H-COMPA-16 primary on fresh public bars (trendsr.data.load_px swapped for the download)."""
    from ai_trader.research.compa import core as C
    from ai_trader.research.compa import strategies as S
    from ai_trader.research.trendsr import data as D

    px = {tk: _yf(tk) for tk in TICKERS.values()}
    orig = D.load_px
    D.load_px = lambda tk: px.get(tk, orig(tk))
    try:
        P = C.panel.__wrapped__(tuple(TICKERS))
    finally:
        D.load_px = orig
    s = S.tme_streams(P)["primary"]
    # a day is final only when its month is complete in the data (a later month exists)
    last_complete = (P.dates[-1].to_period("M") - 1).end_time.normalize()
    return s[s.index <= last_complete]


def _marked() -> set:
    return {r["date"] for r in _jsonl(MARKS)}


def cycle(now: datetime | None = None) -> dict:
    now = now or datetime.now(UTC)
    today = pd.Timestamp(now.date())
    sha = code_sha()
    fz = json.loads(FROZEN.read_text()) if FROZEN.exists() else None
    info = {"ts": now.isoformat(timespec="seconds"), "code_drift": [f for f in CODE_FILES if fz and fz["code_sha256"].get(f) != sha[f]]}
    marked = _marked()
    rows = []
    try:
        s = stream_tme().dropna()
        new = [(d, v) for d, v in s.items() if START <= d < today and str(d.date()) not in marked]
        rows = [{"stream": STREAM, "date": str(d.date()), "value": float(v), "first_seen": now.isoformat(timespec="seconds"),
                 "hyp": HYP} for d, v in new]
        info[STREAM] = {"added": len(rows), "last_final_day": str(s.index[-1].date()) if len(s) else None}
    except Exception as e:                                   # noqa: BLE001
        info[STREAM] = {"error": repr(e)[:300]}
    _append(MARKS, rows)
    _append(CYCLES, [info])
    st = status()
    FWD.mkdir(parents=True, exist_ok=True)
    (FWD / "status.json").write_text(json.dumps(st, indent=1, default=float))
    return info


def _stats(v: np.ndarray) -> dict:
    from ai_trader.research.bookx.book import nw_t, p_one, sharpe
    v = v[np.isfinite(v)]
    if len(v) < 2:
        return {"n": int(len(v))}
    t = nw_t(v, 5) if len(v) >= 20 else float("nan")
    return {"n": int(len(v)), "mean": float(v.mean()), "sharpe": sharpe(v, 252), "nw_t": t, "p_one": p_one(t, len(v)),
            "active_days": int((v != 0).sum())}


def status() -> dict:
    m = pd.DataFrame(_jsonl(MARKS))
    return {"forward_start": str(START.date()), "read_due": str(READ_DUE.date()), "stream": STREAM, "hyp": HYP,
            "days": int(len(m)), "last": (m["date"].max() if len(m) else None),
            **(_stats(m["value"].to_numpy(float)) if len(m) else {})}


def read() -> dict:
    """Read: section-3a rule and the marginal contribution to the forward Book v1b marks (frozen scale, floored-free)."""
    from ai_trader.research.bookx.book import _sb_index, sharpe
    fz = json.loads(FROZEN.read_text())
    m = pd.DataFrame(_jsonl(MARKS))
    v = pd.Series(m["value"].astype(float).to_numpy(), index=pd.to_datetime(m["date"])) if len(m) else pd.Series(dtype=float)
    st = _stats(v.to_numpy())
    out = {"as_of": datetime.now(UTC).isoformat(timespec="seconds"), "due": str(READ_DUE.date()), "stats": st,
           "tier3a_forward": bool(st.get("mean", -1) > 0 and st.get("p_one", 1) < 0.15),
           "protocol_supports": bool(st.get("mean", -1) > 0 and st.get("p_one", 1) < 0.05)}
    bm = pd.DataFrame(_jsonl(ROOT / "data" / "research" / "bookv1" / "forward" / "book_marks.jsonl"))
    if len(bm) and "books" in bm.columns and len(v):
        book = pd.Series([float(b["v1b"]["raw"]) for b in bm["books"]], index=pd.to_datetime(bm["day"]))
        c = v.groupby(v.index.normalize()).sum()
        c = c.reindex(pd.date_range(c.index.min(), c.index.max())).fillna(0.0) * fz["marginal_scale"]
        df = pd.concat({"book": book, "c": c}, axis=1).dropna()
        if len(df) >= 60:
            b1 = df["book"] + df["c"] / math.sqrt(3)
            rng = np.random.default_rng(20261224)
            x2 = np.c_[b1.to_numpy(), df["book"].to_numpy()]
            d = np.array([sharpe(x2[ix, 0]) - sharpe(x2[ix, 1]) for ix in (_sb_index(len(x2), 20.0, rng) for _ in range(2000))])
            out["marginal"] = {"days": int(len(df)), "dSharpe": sharpe(x2[:, 0]) - sharpe(x2[:, 1]),
                               "p_gain_le0": float((d <= 0).mean()), "corr_book": float(df["c"].corr(df["book"]))}
    (FWD / "read.json").write_text(json.dumps(out, indent=1, default=float))
    return out


def freeze() -> dict:
    """Frozen spec: parameters, code hashes, the ex-ante marginal scale = 10 % / the TME IS annual vol on calendar days."""
    from ai_trader.research.compa import core as C
    from ai_trader.research.intake1 import common as K
    s = pd.read_parquet(C.OUT / "res" / "streams_tme.parquet")["TME"]
    s = C.trim(s)
    vol = float(K.to_calendar(s[s.index < C.CUT]).std() * math.sqrt(365))
    fz = {"block": "COMPA_F", "stream": STREAM, "hyp": HYP, "start": str(START.date()), "read_due": str(READ_DUE.date()),
          "rule": "H-COMPA-16 primary: equal-risk ZF / ZN / ZB long over the last 3 grid days of each month (strategies.tme_streams)",
          "data": "yfinance daily ZF=F, ZN=F, ZB=F (period 2y), roll-cleaned by trendsr.data.roll_frame 'cal'",
          "is_ann_vol_calendar": vol, "marginal_scale": 0.10 / vol, "code_sha256": code_sha(),
          "frozen_at": datetime.now(UTC).isoformat(timespec="seconds")}
    FWD.mkdir(parents=True, exist_ok=True)
    FROZEN.write_text(json.dumps(fz, indent=1))
    return fz


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "status"
    r = {"cycle": cycle, "status": status, "read": read, "freeze": freeze}[cmd]()
    print(json.dumps(r, indent=1, default=float)[:3000])
