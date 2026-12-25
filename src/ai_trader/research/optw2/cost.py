"""OPTW2 block K: rolling median-regression quoted half-spread model (H-OPTW2-K1).

ln(quoted half / mid) = beta' [1, min(|ln K/F|, 0.5), ln clip(dte, 0.25, 120), ln clip(iv, 0.1, 3), 1{hour=00}, 1{04}, 1{12},
1{16}, 1{20}] (base hour 08), median (q = 0.5) regression on the TCAL quote panel per coin after the registered quote filter.
Rolling: month m uses the fit on panel days < the 1st of m (expanding); months before the 12th panel day use the first-12-day
fit (disclosed look-ahead in a cost parameter).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.optw2.cost
      -> data/research/optw2/cost_model.json (betas per coin per month; only coefficients leave the Tardis panel)
         data/research/optw2/cost_eval.json  (rolling out-of-sample median log errors, descriptive)
"""

from __future__ import annotations

import json
import math
from datetime import date

import numpy as np
import polars as pl

from ai_trader.research.optw2.surface import OUT, ROOT

PANEL = ROOT / "data" / "research" / "tcal" / "panel.parquet"
HOURS = (0, 4, 12, 16, 20)
COLS = ["const", "mny", "ln_dte", "ln_iv"] + [f"h{h:02d}" for h in HOURS]
MIN_DAYS = 12
_CACHE: dict = {}


def design(mny: np.ndarray, dte: np.ndarray, iv: np.ndarray, hod: np.ndarray) -> np.ndarray:
    return np.column_stack([np.ones(len(mny)), np.minimum(np.abs(mny), 0.5), np.log(np.clip(dte, 0.25, 120)),
                            np.log(np.clip(iv, 0.1, 3.0))] + [(hod == h).astype(float) for h in HOURS])


def panel(coin: str) -> pl.DataFrame:
    p = pl.read_parquet(PANEL, columns=["coin", "day", "strike", "F", "dte", "iv", "hod", "mid", "half_q", "bid_start", "ask_start",
                                        "bid_amt_start", "ask_amt_start"]).filter(pl.col("coin") == coin)
    p = p.filter((pl.col("bid_start") > 0) & (pl.col("ask_start") > pl.col("bid_start")) & (pl.col("bid_amt_start") > 0)
                 & (pl.col("ask_amt_start") > 0) & (pl.col("mid") > 0) & ((pl.col("ask_start") - pl.col("bid_start")) / ((pl.col("ask_start") + pl.col("bid_start")) / 2) <= 1.0)
                 & (pl.col("iv") >= 0.10) & (pl.col("iv") <= 3.0) & (pl.col("dte") >= 0.25) & pl.col("F").is_finite() & pl.col("half_q").is_finite()
                 & (pl.col("half_q") > 0))
    return p.with_columns((pl.col("strike") / pl.col("F")).log().alias("mny"), (pl.col("half_q") / pl.col("mid")).log().alias("y"))


def qfit(d: pl.DataFrame) -> list[float]:
    import statsmodels.api as sm

    X = design(d["mny"].to_numpy(), d["dte"].to_numpy(), d["iv"].to_numpy(), d["hod"].to_numpy())
    r = sm.QuantReg(d["y"].to_numpy(), X).fit(q=0.5, max_iter=1000, p_tol=1e-5)
    return [float(v) for v in r.params]


def months() -> list[str]:
    out, y, m = [], 2020, 1
    while (y, m) <= (2026, 12):
        out.append(f"{y:04d}-{m:02d}")
        m += 1
        if m == 13:
            y, m = y + 1, 1
    return out


def build() -> None:
    res, ev = {}, {}
    for coin in ("BTC", "ETH"):
        p = panel(coin)
        days = sorted(p["day"].unique().to_list())
        first12 = days[MIN_DAYS - 1]
        fits: dict = {}
        res[coin] = {}
        ev[coin] = []
        for mo in months():
            m0 = date(int(mo[:4]), int(mo[5:7]), 1)
            use = [d for d in days if d < m0]
            key = max(use) if len(use) >= MIN_DAYS else first12
            if key not in fits:
                fits[key] = qfit(p.filter(pl.col("day") <= key))
                later = p.filter(pl.col("day") > key)
                if later.height:
                    X = design(later["mny"].to_numpy(), later["dte"].to_numpy(), later["iv"].to_numpy(), later["hod"].to_numpy())
                    err = later["y"].to_numpy() - X @ np.array(fits[key])
                    nd = later.with_columns(pl.Series("e", err)).filter(pl.col("day") == later["day"].min())
                    ev[coin].append({"fit_through": str(key), "n_days": len([d for d in days if d <= key]),
                                     "next_day": str(later["day"].min()), "median_err_next_day": float(np.median(nd["e"].to_numpy())),
                                     "median_err_all_later": float(np.median(err))})
                print(coin, mo, key, [round(b, 3) for b in fits[key]], flush=True)
            res[coin][mo] = {"beta": fits[key], "fit_through": str(key)}
    (OUT / "cost_model.json").write_text(json.dumps({"cols": COLS, "models": res}, indent=1), encoding="utf-8")
    (OUT / "cost_eval.json").write_text(json.dumps(ev, indent=1), encoding="utf-8")


def model() -> dict:
    if "m" not in _CACHE:
        _CACHE["m"] = json.loads((OUT / "cost_model.json").read_text(encoding="utf-8"))["models"]
    return _CACHE["m"]


def half(coin: str, d: date, mid: float, S: float, K: float, F: float, dte: float, iv: float, hour: int, mult: float = 1.0) -> float:
    """Quoted half-spread (USD) from the rolling model for a trade on day d at UTC hour `hour` (nearest panel hour)."""
    b = model()[coin][f"{d.year:04d}-{d.month:02d}"]["beta"]
    hp = min((0, 4, 8, 12, 16, 20), key=lambda h: min(abs(h - hour), 24 - abs(h - hour)))
    x = design(np.array([math.log(K / F)]), np.array([dte]), np.array([iv]), np.array([hp]))[0]
    share = math.exp(float(x @ np.array(b)))
    tick = 0.0005 if mid / S >= 0.005 else 0.0001
    return max(mult * share * mid, 0.5 * tick * S)


def half_vec(coin: str, d: date, mid: np.ndarray, S: float, K: np.ndarray, F: np.ndarray, dte: np.ndarray, iv: np.ndarray,
             hour: int, mult: float = 1.0) -> np.ndarray:
    b = np.array(model()[coin][f"{d.year:04d}-{d.month:02d}"]["beta"])
    hp = min((0, 4, 8, 12, 16, 20), key=lambda h: min(abs(h - hour), 24 - abs(h - hour)))
    X = design(np.log(K / F), dte, iv, np.full(len(K), hp))
    share = np.exp(X @ b)
    tick = np.where(mid / S >= 0.005, 0.0005, 0.0001)
    return np.maximum(mult * share * mid, 0.5 * tick * S)


if __name__ == "__main__":
    build()
