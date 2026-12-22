"""Audit of the H-RVX-F forward log for fetch holes (2026-12-22). Read-only on the logged rows: never rewrites or deletes.

    .venv/Scripts/python.exe -m ai_trader.research.rvx_forward_audit run     -> data/research/rvx/forward/audit_2026-12-22.json
                                                                               + appends data/research/rvx/forward/flags.jsonl

For every logged forecast (origin, symbol), the inputs are rebuilt from complete public klines refetched now (Bybit 5m,
Binance 1m, through the fixed retCode-checked fetchers) with exactly the cycle's construction (rvx_forward.hourly_rv,
rvx_forward.features, the frozen M0 / M2 coefficients). The logged m_M0 / m_M2 are compared with the rebuilt values;
every logged realised RV is compared with the rebuilt 4h sum. A pair is flagged when a logged value that entered the
read (finite) differs from the complete-data value (contaminated: an incomplete window), and, for the record, when a
logged value is missing (NaN / None) although complete data give a finite value (an incomplete window that the read
already drops). rvx_forward.read excludes every flagged (origin, symbol) pair.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

from ai_trader.research import rvx_core as K
from ai_trader.research import rvx_forward as F

TOL = 1e-9


def _close(a, b) -> bool:
    fa = a is not None and isinstance(a, (int, float)) and math.isfinite(a)
    fb = b is not None and math.isfinite(b)
    if fa != fb:
        return False
    return (not fa) or abs(a - b) <= TOL * max(1.0, abs(b))


def audit(root: Path = F.FWD, http: F.Http | None = None, fetch: dict | None = None) -> dict:
    """fetch (tests): {('by'|'bn', symbol): {open ms: close}} instead of REST."""
    m0, m2, syms, _ = F.load_models()
    http = http or F.Http()
    fc = F.read_jsonl(root / "forecasts.jsonl")
    rl = F.read_jsonl(root / "realised.jsonl")
    already = {(r["origin"], r["sym"]) for r in F.read_jsonl(root / "flags.jsonl")}
    if not fc:
        return {"status": "no forecasts"}
    bn_of = {s["bybit"]: s["binance"] for s in syms}
    o_min, o_max = min(r["origin"] for r in fc), max(r["origin"] for r in fc)
    b2 = np.array(m2["b"])
    cmp_fc, cmp_rl, flags = [], [], []
    for by in sorted({r["sym"] for r in fc}):
        bn = bn_of.get(by)
        s_by = o_min - F.HIST_H * K.HOUR - F.M5
        s_bn = o_min - F.BN_H * K.HOUR - F.M1
        if fetch is not None:
            c5, c1 = fetch[("by", by)], fetch[("bn", bn)]
        else:
            c5 = F.bybit_5m(http, by, s_by, max([o_max] + [r["origin"] + F.H * K.HOUR for r in rl if r["sym"] == by]))
            c1 = F.binance_1m(http, bn, s_bn, o_max)
        f0 = m0["fits"].get(by)
        for r in (x for x in fc if x["sym"] == by):
            o = r["origin"]
            h0 = o - F.HIST_H * K.HOUR
            rv_by = F.hourly_rv({t: v for t, v in c5.items() if h0 - F.M5 <= t < o}, F.M5, h0, F.HIST_H, 12)
            hb = o - F.BN_H * K.HOUR
            rv_bn = np.r_[np.full(F.HIST_H - F.BN_H, np.nan),
                          F.hourly_rv({t: v for t, v in c1.items() if hb - F.M1 <= t < o}, F.M1, hb, F.BN_H, 57)]
            X = F.features(o, rv_by, rv_bn)
            mm0 = float(X["M0"] @ np.array(f0["b"])) if f0 is not None and np.isfinite(X["M0"]).all() else float("nan")
            mm2 = float(X["M2"] @ b2) if np.isfinite(X["M2"]).all() else float("nan")
            ok0, ok2 = _close(r["m_M0"], mm0), _close(r["m_M2"], mm2)
            nan_hours_by = int((~np.isfinite(rv_by[-168:])).sum())
            rec = {"origin": o, "sym": by, "m_M0_logged": r["m_M0"], "m_M0_complete": mm0, "m_M2_logged": r["m_M2"],
                   "m_M2_complete": mm2, "ok_M0": ok0, "ok_M2": ok2, "nan_hours_by_168_complete": nan_hours_by}
            cmp_fc.append(rec)
            if not (ok0 and ok2):
                bad = [nm for nm, ok, lg in (("M0", ok0, r["m_M0"]), ("M2", ok2, r["m_M2"])) if not ok]
                contaminated = any(isinstance(lg, (int, float)) and math.isfinite(lg)
                                   for nm, ok, lg in (("M0", ok0, r["m_M0"]), ("M2", ok2, r["m_M2"])) if not ok)
                flags.append({"origin": o, "sym": by, "kind": "forecast", "models": bad,
                              "reason": "finite forecast from an incomplete window (contaminated)" if contaminated
                              else "forecast missing (NaN) from an incomplete window; complete data give a finite value"})
        for r in (x for x in rl if x["sym"] == by):
            o = r["origin"]
            h0 = o
            v = F.hourly_rv({t: c for t, c in c5.items() if h0 - F.M5 <= t < o + F.H * K.HOUR}, F.M5, h0, F.H, 12)
            comp = float(v.sum()) if np.isfinite(v).all() else float("nan")
            ok = _close(r["rv"], comp)
            cmp_rl.append({"origin": o, "sym": by, "rv_logged": r["rv"], "rv_complete": comp, "ok": ok})
            if not ok:
                lg = r["rv"]
                flags.append({"origin": o, "sym": by, "kind": "realised",
                              "reason": "finite realised RV from an incomplete window (contaminated)"
                              if isinstance(lg, (int, float)) and math.isfinite(lg)
                              else "realised RV missing from an incomplete window; complete data give a finite value"})
    new = []
    seen = set(already)
    for f in flags:
        k = (f["origin"], f["sym"])
        if k not in seen:
            seen.add(k)
            new.append({**f, "audit": "2026-12-22"})
    F.append_jsonl(root / "flags.jsonl", new)
    out = {"forecasts_checked": len(cmp_fc), "realised_checked": len(cmp_rl),
           "forecast_mismatch": [c for c in cmp_fc if not (c["ok_M0"] and c["ok_M2"])],
           "realised_mismatch": [c for c in cmp_rl if not c["ok"]], "flags_written": len(new),
           "contaminated_finite": [f for f in flags if "contaminated" in f["reason"]],
           "origin_range": [o_min, o_max], "complete_nan_hours_any": sum(1 for c in cmp_fc if c["nan_hours_by_168_complete"] > 0)}
    (root / "audit_2026-12-22.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    return out


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "run":
        r = audit()
        print(json.dumps({k: (v if not isinstance(v, list) else len(v)) for k, v in r.items()}, default=float))
