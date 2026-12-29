"""D-TCAL-2 steps (2)-(3): the cause of the v1 overstatement (descriptive) and the refit on the hourly median spread.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.tcal2.fit
      -> data/research/tcal2/describe.json (step 2), data/research/tcal2/fit_info.json,
         data/models/tcal_v2/cost_model_v2.json (v2 primary in optw2.cost_model.json's shape, v2r, v2t, old v1 beside them)

Panel v2 = the TCAL quote panel rows after optw2.cost's registered quote filter, inner-joined on (day, symbol, hour) with the
same instrument-hour's Tardis aggregates (read one day at a time, read only); n_two_min >= 30 and 0 < rel_med <= 1.
Target y2 = ln(rel_med / 2): the hourly median over 60 minute-end snapshots of half-spread / mid (v1's target is the
hour-start book). Design = optw2.cost.design. Only coefficients leave the Tardis panel.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from datetime import date

import numpy as np
import polars as pl

from ai_trader.research.optw2 import cost as CO
from ai_trader.research.tcal2 import common as C

PANEL = CO.PANEL
COLS = CO.COLS
MIN_DAYS = CO.MIN_DAYS
TARDIS13 = [date(2024, 12, 1)] + [date(2025, m, 1) for m in range(1, 10)] + [date(2025, 11, 1), date(2026, 1, 1), date(2026, 10, 1)]


def months(last: str = "2027-12") -> list[str]:
    out, y, m = [], 2020, 1
    while f"{y:04d}-{m:02d}" <= last:
        out.append(f"{y:04d}-{m:02d}")
        m += 1
        if m == 13:
            y, m = y + 1, 1
    return out


def quote_filter(p: pl.DataFrame) -> pl.DataFrame:
    """optw2.cost.panel's registered quote filter (copied verbatim; test_tcal2 checks the row count against CO.panel)."""
    return p.filter((pl.col("bid_start") > 0) & (pl.col("ask_start") > pl.col("bid_start")) & (pl.col("bid_amt_start") > 0)
                    & (pl.col("ask_amt_start") > 0) & (pl.col("mid") > 0)
                    & ((pl.col("ask_start") - pl.col("bid_start")) / ((pl.col("ask_start") + pl.col("bid_start")) / 2) <= 1.0)
                    & (pl.col("iv") >= 0.10) & (pl.col("iv") <= 3.0) & (pl.col("dte") >= 0.25) & pl.col("F").is_finite()
                    & pl.col("half_q").is_finite() & (pl.col("half_q") > 0))


def base_panel(coin: str) -> pl.DataFrame:
    p = pl.read_parquet(PANEL, columns=["coin", "day", "symbol", "hour", "strike", "S", "F", "dte", "iv", "hod", "mid", "half_q", "absdelta",
                                        "bid_start", "ask_start", "bid_amt_start", "ask_amt_start"]).filter(pl.col("coin") == coin)
    return quote_filter(p).with_columns((pl.col("strike") / pl.col("F")).log().alias("mny"), (pl.col("half_q") / pl.col("mid")).log().alias("y"))


def tardis_aggs(days: list[date]) -> pl.DataFrame:
    out = []
    for d in days:
        f = C.TQ / f"{d:%Y-%m-%d}.parquet"
        if not f.exists():
            continue
        q = pl.read_parquet(f, columns=["symbol", "hour", "rel_med", "spr_med", "n_two_min"]).filter(pl.col("hour") % 4 == 0)
        out.append(q.with_columns(pl.lit(d).alias("day")))
    return pl.concat(out)


def panel_v2(coin: str) -> pl.DataFrame:
    p = base_panel(coin)
    q = tardis_aggs(sorted(p["day"].unique().to_list()))
    j = p.join(q, on=["day", "symbol", "hour"], how="inner")
    j = j.filter((pl.col("n_two_min") >= C.MIN_TWO) & (pl.col("rel_med") > 0) & (pl.col("rel_med") <= 2 * C.MAX_REL_HALF))
    return j.with_columns((pl.col("rel_med") / 2).log().alias("y2"))


def X_of(d: pl.DataFrame) -> np.ndarray:
    return CO.design(d["mny"].to_numpy(), d["dte"].to_numpy(), d["iv"].to_numpy(), d["hod"].to_numpy())


def qfit(d: pl.DataFrame, ycol: str) -> list[float]:
    import statsmodels.api as sm

    r = sm.QuantReg(d[ycol].to_numpy(), X_of(d)).fit(q=0.5, max_iter=1000, p_tol=1e-5)
    return [float(v) for v in r.params]


def rolling(p: pl.DataFrame, ycol: str, trailing: int | None) -> dict:
    """OPTW2's monthly rule: month m uses panel days < the 1st of m (expanding, or the latest `trailing` days)."""
    days = sorted(p["day"].unique().to_list())
    first12 = days[:MIN_DAYS]
    fits: dict = {}
    res = {}
    for mo in months():
        m0 = date(int(mo[:4]), int(mo[5:7]), 1)
        use = [d for d in days if d < m0]
        if len(use) >= MIN_DAYS:
            win = use[-trailing:] if trailing else use
        else:
            win = first12
        key = (win[0], win[-1])
        if key not in fits:
            sub = p.filter(pl.col("day").is_between(win[0], win[-1]))
            fits[key] = {"beta": qfit(sub, ycol), "fit_from": str(win[0]), "fit_through": str(win[-1]), "n_days": len(win), "n_rows": sub.height}
        res[mo] = fits[key]
    return res


def tcal_form(p: pl.DataFrame) -> dict:
    X = C.tcal_design(p["strike"].to_numpy(), p["S"].to_numpy(), p["dte"].to_numpy(), p["iv"].to_numpy())
    y = p["y2"].to_numpy()
    ok = np.isfinite(y) & np.isfinite(X).all(1)
    b = np.linalg.lstsq(X[ok], y[ok], rcond=None)[0]
    return {"beta": b.tolist(), "cols": ["const", "min(|ln K/S|, 0.5)", "ln clip(dte, 0.25, 120)", "ln clip(iv, 0.1, 3)"], "n": int(ok.sum()),
            "fit": "OLS, all panel days, dte >= 0.25"}


# ---------------------------------------------------------------- model shares (relative half-spread) for a panel frame
def share_optw2(d: pl.DataFrame, beta) -> np.ndarray:
    return np.maximum(np.exp(X_of(d) @ np.asarray(beta)), C.tick_floor_rel(d["mid"].to_numpy() / d["S"].to_numpy()))


def share_tcal(d: pl.DataFrame, beta) -> np.ndarray:
    X = C.tcal_design(d["strike"].to_numpy(), d["S"].to_numpy(), d["dte"].to_numpy(), d["iv"].to_numpy())
    return np.maximum(np.exp(X @ np.asarray(beta)), C.tick_floor_rel(d["mid"].to_numpy() / d["S"].to_numpy()))


def describe(coin: str, p: pl.DataFrame, tcal_beta, v1_models: dict) -> dict:
    """Step (2): start-of-hour widening vs model misfit, by year, cell and all."""
    mo = [f"{d.year:04d}-{d.month:02d}" for d in p["day"].to_list()]
    sh_v1 = np.full(p.height, np.nan)
    for m in set(mo):
        if m in v1_models:
            idx = np.array([x == m for x in mo])
            sh_v1[idx] = share_optw2(p.filter(pl.Series(idx)), v1_models[m]["beta"])
    sh_t = share_tcal(p, tcal_beta)
    rel_start = (p["half_q"] / p["mid"]).to_numpy()
    rel_med = (p["rel_med"] / 2).to_numpy()
    cell = C.in_cell(p["dte"].to_numpy(), p["absdelta"].to_numpy())
    yr = np.array([d.year for d in p["day"].to_list()])
    t13 = np.array([d in set(TARDIS13) for d in p["day"].to_list()])
    a = np.log(rel_start / rel_med)
    b_t, b_v1 = np.log(rel_med / sh_t), np.log(rel_med / sh_v1)
    s_t, s_v1 = np.log(rel_start / sh_t), np.log(rel_start / sh_v1)

    def block(m):
        return {"n": int(m.sum()), "ln_start_over_median": C.med(a[m]), "ln_median_over_tcal_v1": C.med(b_t[m]),
                "ln_start_over_tcal_v1": C.med(s_t[m]), "ln_median_over_optw2_v1": C.med(b_v1[m]), "ln_start_over_optw2_v1": C.med(s_v1[m]),
                "ratio_median_over_tcal_v1": float(np.exp(C.med(b_t[m]))) if m.any() else None}

    out = {"all": block(np.ones(p.height, bool)), "cell": block(cell), "tardis13_cell": block(cell & t13), "tardis13_all": block(t13),
           "by_year_cell": {}, "by_year_all": {}}
    for y in sorted(set(yr.tolist())):
        out["by_year_cell"][str(y)] = block(cell & (yr == y))
        out["by_year_all"][str(y)] = block(yr == y)
    return out


def _sha(path) -> str:
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def build() -> dict:
    tcal_v1 = json.loads((CO.ROOT / "data" / "research" / "tcal" / "half_model.json").read_text())
    v1_all = json.loads((CO.OUT / "cost_model.json").read_text(encoding="utf-8"))["models"]
    models, alt, tform, desc, info = {}, {}, {}, {}, {}
    for coin in C.COINS:
        base = base_panel(coin)
        # reproduction of v1 through this pipeline: the hour-start target on the full filtered panel, v1's last fit
        v1_last = v1_all[coin]["2026-12"]
        b_rep = qfit(base.filter(pl.col("day") <= date.fromisoformat(v1_last["fit_through"])), "y")
        rep_diff = float(np.max(np.abs(np.array(b_rep) - np.array(v1_last["beta"]))))
        p = panel_v2(coin)
        days = sorted(p["day"].unique().to_list())
        info[coin] = {"base_rows": base.height, "v2_rows": p.height, "days": len(days), "first_day": str(days[0]), "last_day": str(days[-1]),
                      "v1_refit_max_abs_diff": rep_diff, "v1_refit_ok": rep_diff < 1e-4}
        models[coin] = rolling(p, "y2", None)
        alt[coin] = rolling(p, "y2", MIN_DAYS)
        tform[coin] = tcal_form(p.filter(pl.col("dte") >= 0.25))
        desc[coin] = describe(coin, p, tcal_v1[coin]["beta"], v1_all[coin])
        print(coin, info[coin], [round(b, 3) for b in models[coin]["2026-12"]["beta"]], flush=True)
    try:
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=C.ROOT, capture_output=True, text=True).stdout.strip()
    except OSError:
        head = None
    last = max(info[c]["last_day"] for c in C.COINS)
    doc = {
        "tool_version": C.TOOL_VERSION, "registration": "research/hypotheses_pending/TCAL2.yaml (D-TCAL-2)",
        "cols": COLS, "target": "ln(rel_med / 2): hourly median over 60 minute-end snapshots of (ask - bid) / 2 / mid (Tardis quotes)",
        "use": "share = exp(design(ln K/F, dte, iv, nearest panel hour) @ beta); half = max(share * mid, 0.5 tick * S) as optw2.cost.half_vec",
        "models": models,
        "alternate_v2r_trailing12": alt,
        "tcal_form_v2t": tform,
        "old": {"optw2_v1": {"path": "data/research/optw2/cost_model.json", "sha256": _sha(CO.OUT / "cost_model.json"),
                             "target": "ln(hour-start half / mid)", "2026-12": {c: v1_all[c]["2026-12"] for c in C.COINS}},
                "tcal_v1": {"path": "data/research/tcal/half_model.json", "sha256": _sha(CO.ROOT / "data" / "research" / "tcal" / "half_model.json"),
                            "beta": {c: tcal_v1[c]["beta"] for c in C.COINS}, "fit": "OLS, IS panel days (< 2026-07-01)"}},
        "provenance": {"data_window": {"panel_days_first": min(info[c]["first_day"] for c in C.COINS), "panel_days_last": last,
                                       "fit_data_before": "2026-12-29", "tardis_quote_days": len(list(C.TQ.glob("*.parquet")))},
                       "panel_sha256": _sha(PANEL), "code_sha256": {"tcal2/fit.py": _sha(__file__), "optw2/cost.py": _sha(CO.__file__)},
                       "git_head": head, "built_utc": __import__("datetime").datetime.now(__import__("datetime").UTC).isoformat(timespec="seconds"),
                       "filters": f"optw2 quote filter; n_two_min >= {C.MIN_TWO}; 0 < rel_med <= {2 * C.MAX_REL_HALF}", "info": info},
    }
    C.MODEL_DIR.mkdir(parents=True, exist_ok=True)
    C.OUT.mkdir(parents=True, exist_ok=True)
    C.MODEL_PATH.write_text(json.dumps(doc, indent=1), encoding="utf-8")
    (C.OUT / "describe.json").write_text(json.dumps(desc, indent=1), encoding="utf-8")
    (C.OUT / "fit_info.json").write_text(json.dumps({"info": info, "model_sha256": _sha(C.MODEL_PATH)}, indent=1), encoding="utf-8")
    return {"info": info, "model_sha256": _sha(C.MODEL_PATH)}


def describe_hours() -> dict:
    """Step (2) by UTC hour: median ln(hour-start rel half / hourly-median rel half), cell and all (the 08:00 expiry hour)."""
    out = {}
    for coin in C.COINS:
        p = panel_v2(coin)
        a = np.log((p["half_q"] / p["mid"]).to_numpy() / (p["rel_med"] / 2).to_numpy())
        cell = C.in_cell(p["dte"].to_numpy(), p["absdelta"].to_numpy())
        hod = p["hod"].to_numpy()
        out[coin] = {f"{h:02d}": {"n_all": int((hod == h).sum()), "all": C.med(a[hod == h]), "n_cell": int(((hod == h) & cell).sum()),
                                  "cell": C.med(a[(hod == h) & cell]), "mean_all": float(np.mean(a[hod == h]))} for h in C.PANEL_HOURS}
    (C.OUT / "describe_hours.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    return out


if __name__ == "__main__":
    import sys

    if sys.argv[1:] == ["hours"]:
        print(json.dumps(describe_hours(), indent=1))
    else:
        r = build()
        print(json.dumps(r, default=str))
