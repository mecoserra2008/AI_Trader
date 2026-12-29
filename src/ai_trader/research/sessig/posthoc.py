"""SESSIG post hoc descriptive (written after the results; no verdict, not registered): k = 3 / 4 h hit rate of stock / ETF
origins by origin class and by New York hour of the origin, both segments. Output data/research/sessig/posthoc_hit_by_hour.json.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.sessig.posthoc
"""
import json
from datetime import UTC, datetime

import numpy as np
import polars as pl

from ai_trader.research.janrep.common import NY
from ai_trader.research.sessig import common as C
from ai_trader.research.sessig import run as R


def main() -> dict:
    o = R.origins()
    out = {}
    for seg in ("IS", "HO"):
        g = o.filter((pl.col("seg") == seg) & (pl.col("arm") == "stock_etf") & pl.col("ok_4"))
        out[f"{seg}_by_class"] = {k: {"rate": float(x["y_house_4_3"].mean()), "rate_sess": float(x["y_sess_4_3"].mean()), "n": x.height} for (k,), x in g.group_by(["ses"])}
        hr = np.array([datetime.fromtimestamp(int(t)/1000, UTC).astimezone(NY).hour for t in g["ts"].to_numpy()])
        wd = np.array([datetime.fromtimestamp(int(t)/1000, UTC).astimezone(NY).isoweekday() for t in g["ts"].to_numpy()])
        g = g.with_columns(pl.Series("hr", hr), pl.Series("wd", wd))
        w = g.filter(pl.col("wd") <= 5)
        out[f"{seg}_weekday_by_ny_hour"] = {int(k): {"rate": round(float(x["y_house_4_3"].mean()), 4), "n": x.height} for (k,), x in sorted(w.group_by(["hr"]), key=lambda z: z[0][0])}
    C.save("posthoc_hit_by_hour.json", out)
    print(json.dumps(out["HO_by_class"], indent=0)); print(json.dumps(out["HO_weekday_by_ny_hour"])); print(json.dumps(out["IS_by_class"]))
    return out


if __name__ == "__main__":
    main()
