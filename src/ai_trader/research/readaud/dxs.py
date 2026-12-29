"""D-XS-1: the funding percentile window the desk labels "90 d" and the 7-day run-rate across interval switches.

desk/snapshot.py feeds desk.xs.funding_stats either 91 days of lake funding (lake perps with a fresh print) or the REST
history `by.funding_history(s, 200)` (everything else): 200 settlements are 8.3 days at 1 h, 33 days at 4 h, 67 days at 8 h.
For every recorded token row: n, window_days, interval, source (n == 200 -> REST limit); then the printed percentile against
the same percentile on a full 90-day window from the merged altwk / lake series at the same as_of, and the flag it changes.
7-day mix: rows whose last-7-day prints span an interval change, where ann_pct_7d annualises the mean at the current interval.
"""

from __future__ import annotations

import sys
from collections import Counter

import numpy as np
import polars as pl

from ai_trader.research.readaud import common as C
from ai_trader.research.readaud import fread as F

HI, LO = 0.95, 0.05            # desk FLAG_RULES funding_pct_hi / lo


def study() -> dict:
    series: dict[str, tuple] = {}
    lk = F._lake_series()

    def ser(sym):
        if sym not in series:
            if (C.ALTF / f"{sym}.parquet").is_file() or sym in lk:
                ts, r = F.merged_series(sym)
                end = int(ts[-1]) if sym in lk and not (C.ALTF / f"{sym}.parquet").is_file() else min(int(ts[-1]), C.ALTWK_END_MS)
                if sym in lk and (C.ALTF / f"{sym}.parquet").is_file():
                    # lake perps: use the lake series after the altwk end too
                    lts, lr = lk[sym]
                    m = lts > ts[-1]
                    ts, r = np.r_[ts, lts[m]], np.r_[r, lr[m]]
                    end = int(ts[-1])
                series[sym] = (ts, r, end)
            else:
                series[sym] = None
        return series[sym]

    rows = []
    for s, d in C.iter_xs():
        a = C.datetime.fromisoformat(d["as_of"])
        t = C.ms(a)
        for tok in d["tokens"]:
            fu = tok["funding"]
            if fu.get("status") != "ok":
                continue
            iv = fu.get("interval_h")
            row = {"snap": str(s.relative_to(C.DESK)), "t": t, "symbol": tok["symbol"], "asset_class": tok["asset_class"], "n": fu.get("n"),
                   "window_days": fu.get("window_days"), "interval_h": iv, "pct": fu.get("pct"), "ann7": fu.get("ann_pct_7d"),
                   "src": "rest" if fu.get("n") == 200 else "lake", "pct_full": None, "full_n": None, "mix7": None, "ann7_true": None}
            sr = ser(tok["symbol"])
            if sr is not None and iv:
                ts, r, end = sr
                if t <= end and len(ts):
                    i = np.searchsorted(ts, t, "right") - 1
                    if i >= 0 and abs(r[i] - (fu.get("last") or np.nan)) < 1e-12 and ts[i] - ts[0] >= F.WIN90:
                        lo = np.searchsorted(ts, t - F.WIN90, "right")
                        w = r[lo:i + 1]
                        row["pct_full"] = round(float((np.sum(w < r[i]) + 0.5 * np.sum(w == r[i])) / len(w)), 3)
                        row["full_n"] = len(w)
                        j7 = np.searchsorted(ts, t - F.WIN7, "right")
                        sp = np.diff(ts[max(j7 - 1, 0):i + 1])
                        row["mix7"] = bool(len(np.unique(sp)) > 1)
                        row["ann7_true"] = float(np.sum(r[j7:i + 1]) * 365 / 7 * 100)
            rows.append(row)
    df = pl.DataFrame(rows, infer_schema_length=None)
    df.write_parquet(C.OUT / "dxs_rows.parquet")
    exp_n = (90 * 24 / pl.col("interval_h"))
    res = {"rows": df.height, "snapshots": df["snap"].n_unique(),
           "by_src_interval": df.group_by(["src", "interval_h"]).agg(pl.len().alias("rows"), pl.col("window_days").median().alias("window_days_median"),
                                                                    pl.col("symbol").n_unique().alias("symbols")).sort(["src", "interval_h"]).to_dicts(),
           "window_lt_80d": int((df["window_days"] < 80).sum()),
           "n_below_90d_count": int(df.filter(pl.col("n") < exp_n - 2).height),
           "window_lt_80d_by_interval": df.filter(pl.col("window_days") < 80).group_by("interval_h").len().sort("interval_h").to_dicts(),
           "share_rows_window_lt_80d": float((df["window_days"] < 80).mean()),
           "share_symbols_rest": df.filter(pl.col("src") == "rest")["symbol"].n_unique() / max(df["symbol"].n_unique(), 1)}
    # flag impact where the full window can be rebuilt
    f = df.filter(pl.col("pct_full").is_not_null())
    flag_p = (f["pct"] >= HI) | (f["pct"] <= LO)
    flag_f = (f["pct_full"] >= HI) | (f["pct_full"] <= LO)
    short = f.filter(pl.col("window_days") < 80)
    sp = (short["pct"] >= HI) | (short["pct"] <= LO)
    sf = (short["pct_full"] >= HI) | (short["pct_full"] <= LO)
    res["full_window_rebuilt"] = {
        "rows": f.height, "rows_short_window": short.height,
        "flag_disagree_all": int((flag_p != flag_f).sum()), "flag_disagree_short": int((sp != sf).sum()),
        "short_flag_printed": int(sp.sum()), "short_flag_full": int(sf.sum()),
        "short_printed_not_full": int((sp & ~sf).sum()), "short_full_not_printed": int((sf & ~sp).sum()),
        "abs_pct_diff_short_median": float((short["pct"] - short["pct_full"]).abs().median()) if short.height else None,
        "abs_pct_diff_short_p90": float((short["pct"] - short["pct_full"]).abs().quantile(0.9)) if short.height else None,
        "abs_pct_diff_lake_rows_max": float((f.filter(pl.col("window_days") >= 80)["pct"] - f.filter(pl.col("window_days") >= 80)["pct_full"]).abs().max() or 0),
        "short_rows_by_interval": short.group_by("interval_h").len().sort("interval_h").to_dicts()}
    m = df.filter(pl.col("mix7").is_not_null())
    mx = m.filter(pl.col("mix7"))
    res["seven_day_mix"] = {"rows_checked": m.height, "rows_mixed": mx.height, "symbols_mixed": mx["symbol"].n_unique(),
                            "ann7_printed_over_true_median": float((mx["ann7"] / mx["ann7_true"]).median()) if mx.height else None,
                            "ann7_abs_diff_pp_median": float((mx["ann7"] - mx["ann7_true"]).abs().median()) if mx.height else None,
                            "ann7_abs_diff_pp_max": float((mx["ann7"] - mx["ann7_true"]).abs().max()) if mx.height else None,
                            "unmixed_abs_diff_pp_p99": float((m.filter(~pl.col("mix7"))["ann7"] - m.filter(~pl.col("mix7"))["ann7_true"]).abs().quantile(0.99))}
    res["examples_short"] = Counter(f"{r['symbol']}:{r['interval_h']}h:n{r['n']}:{r['window_days']}d" for r in df.filter(pl.col("window_days") < 80).head(2000).to_dicts()).most_common(8)
    C.save("dxs.json", res)
    return res


if __name__ == "__main__":
    print(study())
    _ = sys
