"""H-DCAL-3: the in-force stop sigma (robust_bc; the loghar_cr_range switch failed its gate on 2026-12-11) is biased
conditionally on the v0 vol state: forward from 2027-01-01, mean ln(RV / sigma^2) is higher in low-vol states than in
high-vol states (the H-RL2 signs: low-vol states under-forecast, high-vol states over-forecast) (block DESKCAL).

Feed (writer): scripts/sigma_shadow.py --loop -> ai_trader.risk.sigma_shadow.run_once / symbol_line (desk loop
`sigma_shadow`, hourly at hh:02:30): data/journal/sigma_shadow/<date>.jsonl, one line per symbol per run with
spec_in_force, version (risk.sigma.v1) and h[1h|4h].{bar_start, late, robust_bc, ...}. Realised variance: the bar's 5m RV
from the sigma store (ai_trader.risk.sigma_store; risk.sigma_shadow.realised, the H-SIGMA-1 target).
Vol state: research.regimes.label(market_frame(symbol, '1h', as_of), 1.0).vol_state of the last 1h bar closed at the
origin (event_ts = bar_start - 1 h), point in time; v0 settings frozen (FROZEN_SETTINGS, read refuses if changed).

Forecast rows: first non-late line per symbol x horizon x bar_start (risk.sigma_shadow.forecast_table's rule, copied),
lines with version risk.sigma.v1 only; sigma = robust_bc. Sample: bar_start in [2027-01-01, 2027-03-02) UTC (60 days),
1h and 4h bars, RV > 0, sigma > 0, a vol state at the origin. y = ln(RV / sigma^2).
Test per horizon: pooled OLS of y on [1, low, high] (normal = base) with Driscoll-Kraay covariance (scores summed per
bar_start, Bartlett lag 24 for 1h and 6 for 4h); contrast b_low - b_high, Student t(T - 1), one-sided H1 > 0; Holm over
the two horizons. Read once on or after 2027-03-03 (read() refuses before).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.deskcal.dcal3 status
    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.deskcal.dcal3 read      # refuses until due
"""

from __future__ import annotations

import json
import sys
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import numpy as np
from scipy import stats

from ai_trader.research.deskcal import common as C

HID = "H-DCAL-3"
HORIZONS = ("1h", "4h")
DK_LAG = {"1h": 24, "4h": 6}
END = datetime(2027, 3, 2, 0, 0, tzinfo=UTC)     # bar_start < END
SPEC = "robust_bc"
VERSION = "risk.sigma.v1"
FROZEN_SETTINGS = {
    "regimes": {"confirm_bars": 3, "v0": {"direction_threshold": 0.5, "direction_horizons_hours": [24, 72, 240],
                                          "vol_window_hours": 4320, "vol_low_quantile": 0.33, "vol_high_quantile": 0.67}},
}
# sha256[:16] of the imported functions the read depends on (common.src_hash), pinned at registration
PINS: dict[str, str] = {"sigma_shadow.realised": "1fb25bef7156587c", "sigma.grid": "221f741144677c74",
                        "sigma_store.load": "94c7c564db05abaf", "regimes.label": "be02979407ea2c55"}


def pins_now() -> dict[str, str]:
    from ai_trader.research import regimes
    from ai_trader.risk import sigma, sigma_shadow, sigma_store

    return {"sigma_shadow.realised": C.src_hash(sigma_shadow.realised), "sigma.grid": C.src_hash(sigma.grid),
            "sigma_store.load": C.src_hash(sigma_store.load), "regimes.label": C.src_hash(regimes.label)}


def check_settings() -> None:
    from ai_trader.core.config import load

    s = load().settings
    got = {"regimes": {"confirm_bars": s["regimes"]["confirm_bars"], "v0": dict(s["regimes"]["v0"])}}
    if got != FROZEN_SETTINGS:
        C.refuse(HID, f"v0 regime settings changed since registration: {got} != {FROZEN_SETTINGS}")


def journal_dir(root: Path | None = None) -> Path:
    return (root or C.ROOT) / "data" / "journal" / "sigma_shadow"


def read_lines(jdir: Path) -> list[dict]:
    rows = []
    for p in sorted(jdir.glob("20*.jsonl")):
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    return rows


def forecast_rows(lines: list[dict], start: datetime = C.DCAL_FROM, end: datetime = END) -> list[dict]:
    """First non-late line per symbol x horizon x bar_start (by run_ts), version risk.sigma.v1, bar_start in [start, end)."""
    best: dict[tuple, dict] = {}
    for ln in lines:
        if ln.get("replay") or ln.get("version") != VERSION:
            continue
        for g, row in (ln.get("h") or {}).items():
            if g not in HORIZONS or row.get("late") or not row.get("bar_start"):
                continue
            bs = C.utc(row["bar_start"])
            if not (start <= bs < end):
                continue
            k = (ln["symbol"], g, bs)
            run = str(ln.get("run_ts") or ln.get("as_of"))
            if k not in best or run < best[k]["run_ts"]:
                best[k] = {"symbol": ln["symbol"], "h": g, "bar_start": bs, "run_ts": run, "sigma": row.get(SPEC),
                           "spec_in_force": ln.get("spec_in_force")}
    return sorted(best.values(), key=lambda r: (r["h"], r["bar_start"], r["symbol"]))


def status(jdir: Path | None = None) -> dict:
    """Counts only: forward forecast rows per horizon with a finite robust_bc sigma (no RV, state or bias is computed)."""
    rows = forecast_rows(read_lines(jdir or journal_dir()))
    cnt = {h: sum(1 for r in rows if r["h"] == h and r["sigma"] is not None) for h in HORIZONS}
    return {"id": HID, "forecast_rows": cnt, "symbols": len({r["symbol"] for r in rows}), "read_date": str(C.READ_DATE[HID])}


def states_for(symbol: str, as_of: datetime) -> dict[datetime, str]:
    """origin (bar_start) -> v0 vol state of the 1h bar closed at the origin."""
    from ai_trader.research.frame import market_frame
    from ai_trader.research.regimes import label

    f = label(market_frame(symbol, "1h", as_of), 1.0)
    out = {}
    for ts, v in zip(f["event_ts"].to_list(), f["vol_state"].to_list(), strict=True):
        if v is not None:
            out[C.utc(ts) + timedelta(hours=1)] = v
    return out


def realised_for(symbol: str, as_of: datetime) -> dict[str, dict[datetime, float]]:
    from ai_trader.risk.sigma_shadow import realised

    rl = realised(symbol, as_of)
    return {g: {C.utc(t): float(v) for t, v in zip(rl[g]["event_ts"].to_list(), rl[g]["rv"].to_list(), strict=True) if v is not None}
            for g in HORIZONS}


def build(rows: list[dict], states: dict[str, dict], rv: dict[str, dict]) -> list[dict]:
    out = []
    for r in rows:
        s = states.get(r["symbol"], {}).get(r["bar_start"])
        v = rv.get(r["symbol"], {}).get(r["h"], {}).get(r["bar_start"])
        sg = r["sigma"]
        if s is None or v is None or sg is None or not (v > 0 and sg > 0):
            continue
        out.append({**r, "state": s, "y": float(np.log(v / sg ** 2))})
    return out


def contrast(xs: list[dict], g: str) -> dict:
    sub = [x for x in xs if x["h"] == g]
    if not sub:
        return {"n": 0, "contrast": float("nan"), "t": float("nan"), "p_gt": float("nan"), "p_lt": float("nan")}
    y = np.array([x["y"] for x in sub])
    X = np.column_stack([np.ones(len(sub)), [x["state"] == "low" for x in sub], [x["state"] == "high" for x in sub]]).astype(float)
    t_idx = np.array([x["bar_start"].timestamp() for x in sub])
    fit = C.dk_ols(y, X, t_idx, DK_LAG[g])
    b, V = fit["beta"], fit["cov"]
    c = float(b[1] - b[2])
    se = float(np.sqrt(max(V[1, 1] + V[2, 2] - 2 * V[1, 2], 1e-300)))
    t = c / se
    df = max(fit["T"] - 1, 1)
    means = {s: float(np.mean([x["y"] for x in sub if x["state"] == s])) for s in ("low", "normal", "high") if any(x["state"] == s for x in sub)}
    counts = {s: sum(x["state"] == s for x in sub) for s in ("low", "normal", "high")}
    try:
        Rm = np.array([[0, 1, 0], [0, 0, 1]], float)
        rb = Rm @ b
        wald = float(rb @ np.linalg.pinv(Rm @ V @ Rm.T) @ rb)
        wald_p = float(stats.chi2.sf(wald, 2))
    except np.linalg.LinAlgError:
        wald, wald_p = float("nan"), float("nan")
    return {"n": fit["n"], "T": fit["T"], "beta": b.tolist(), "contrast": c, "se": se, "t": t, "df": df,
            "p_gt": float(stats.t.sf(t, df)), "p_lt": float(stats.t.cdf(t, df)), "state_means_information": means,
            "state_counts": counts, "joint_wald_information": {"stat": wald, "p": wald_p}}


def decide(xs: list[dict]) -> dict:
    per = {g: contrast(xs, g) for g in HORIZONS}
    hr, hw = C.holm({g: per[g]["p_gt"] for g in HORIZONS}), C.holm({g: per[g]["p_lt"] for g in HORIZONS})
    sup = [g for g in HORIZONS if per[g]["contrast"] > 0 and hr.get(g, 1.0) < C.ALPHA]
    con = [g for g in HORIZONS if per[g]["contrast"] < 0 and hw.get(g, 1.0) < C.ALPHA]
    verdict = "supports" if sup and not con else "contradicts" if con and not sup else "inconclusive"
    return {"verdict": verdict, "per_horizon": per, "holm_right": hr, "holm_wrong": hw, "supports_at": sup, "contradicts_at": con}


def read(today: date | None = None, jdir: Path | None = None, as_of: datetime | None = None, record: bool = False) -> dict:
    today = C.today_utc(today)
    C.date_gate(HID, today)
    check_settings()
    C.check_pins(HID, pins_now(), PINS)
    as_of = as_of or datetime.now(UTC)
    rows = forecast_rows(read_lines(jdir or journal_dir()))
    syms = sorted({r["symbol"] for r in rows})
    states = {s: states_for(s, as_of) for s in syms}
    rv = {s: realised_for(s, as_of) for s in syms}
    xs = build(rows, states, rv)
    out = {"id": HID, "as_of": as_of, "symbols": len(syms), **decide(xs),
           "spec_in_force_counts": {k: sum(1 for r in rows if r["spec_in_force"] == k) for k in sorted({str(r["spec_in_force"]) for r in rows})},
           "info": C.ledger_n("DESKCAL")}
    C.write_json("dcal3_read.json", out)
    if record:
        from ai_trader.research.hypotheses import record as rec

        ph = out["per_horizon"]
        rec(HID, "clean_holdout", out["verdict"],
            {"contrast_1h": ph["1h"]["contrast"], "t_1h": ph["1h"]["t"], "n_1h": ph["1h"]["n"], "contrast_4h": ph["4h"]["contrast"],
             "t_4h": ph["4h"]["t"], "n_4h": ph["4h"]["n"], "holm_right": out["holm_right"], "holm_wrong": out["holm_wrong"], "tier3a": False},
            note=f"{HID}: robust_bc stop sigma, ln(RV / sigma^2) low-vol minus high-vol state (Driscoll-Kraay, H1 > 0)",
            data="data/research/deskcal/dcal3_read.json")
    return out


def main(argv: list[str]) -> int:
    cmd = argv[1] if len(argv) > 1 else "status"
    if cmd == "status":
        print(json.dumps(status(), indent=1, default=str))
    elif cmd == "read":
        print(json.dumps(C.jsonable(read(record="--record" in argv)), indent=1, default=str))
    else:
        print(__doc__)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
