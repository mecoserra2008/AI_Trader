"""IP-1 later reads registered with block SIGAUD (frozen code).

AUD-XSV3-Q90-L: AUD-XSV3-Q90's statistic on the journal lines whose forecast hour is in 2027-01-01 .. 2027-02-28 (one part), read on or after 2027-03-02 with lake 1h LAST bars
known by then.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.sigaud.later run

Rule: supports iff lb95 > 0.10, e >= 0.13 and p < 0.05 (stats.share_rule: stationary day bootstrap, mean block 3 days,
B 2,000); contradicts iff ub95 < 0.13; else inconclusive. Same line selection (first line per forecast hour, data_max_ts
<= S + 5 min), the same 4h exceedance y = 1{100 |ln(C(S + 4 h) / close_ref)| > vol_4h_q90 (v3)}; the 1h, har and
printed arms are reported.

AUD-SIG-YOUNG-L (blocked until the BY1H panel is refreshed, a download and the user's decision): AUD-SIG-YOUNG's frozen
statistic (run.young_eval on data.young_panel) on daily origins 2027-01-01 .. 2027-06-30 (windows ending by
2027-07-01), with the panel rebuilt through 2027-07-01 by the same casclong builder; read once the refresh exists.
Rule: supports iff p(mean d > 0) < 0.05 and mean d > 0; contradicts iff p(mean d < 0) < 0.05.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.sigaud.later young"""

from __future__ import annotations

import sys
from datetime import UTC, datetime

import polars as pl

from . import common as C
from . import data as DA
from . import stats as ST

LO, HI = C.ms(2027, 1, 1), C.ms(2027, 3, 1)
READ_FROM = C.ms(2027, 3, 2)


def run(now_ms: int | None = None) -> dict:
    now_ms = now_ms or int(datetime.now(UTC).timestamp() * 1000)
    if now_ms < READ_FROM:
        raise SystemExit("AUD-XSV3-Q90-L reads on or after 2027-03-02")
    C.XS_END = HI
    lines, info = DA.journal_lines()
    lines = [ln for ln in lines if LO <= DA._ms_of(ln["forecast_hour"]) < HI]
    T = DA.token_lines(lines)
    T = T.filter(pl.col("dmax_ms").is_null() | (pl.col("dmax_ms") <= 5 * C.MIN))
    cl = DA.lake_closes(DA.xs_tokens(lines), LO - C.H1, HI, as_of_ms=HI + C.H1)
    T = DA.realised(T, cl).with_columns((pl.col("S") // C.DAY).alias("day"))
    out = {"lines": len(lines)}
    for name, r, q in (("primary_4h", "r4", "v3_4h_q90"), ("v3_1h", "r1", "v3_1h_q90"), ("har_4h", "r4", "har_4h_q90")):
        g = T.filter(pl.col(r).is_not_nan() & pl.col(q).is_not_null())
        out[name] = ST.share_rule((g[r] > g[q]).cast(pl.Float64).to_numpy(), g["day"].to_numpy())
    p = out["primary_4h"]
    out["verdict"] = "supports" if p["pass"] else ("contradicts" if p["fail"] else "inconclusive")
    C.save("later_xsv3_q90_l.json", out)
    return out


Y_LO, Y_HI = C.ms(2027, 1, 1), C.ms(2027, 7, 1)


def young_l() -> dict:
    """Rebuilds the daily panel into data/research/sigaud/later_young/ (never over the registered run's files)."""
    from . import data as DA
    from . import run as RN

    last = int(pl.read_parquet(C.BY1H / "BTCUSDT.parquet", columns=["ts"])["ts"].max())
    if last + C.H1 < Y_HI:
        raise SystemExit("AUD-SIG-YOUNG-L needs the BY1H panel refreshed through 2027-07-01 (blocked: a download, the user's decision)")
    C.BY1H_END = Y_HI
    C.OUT = C.OUT / "later_young"
    DA.build_daily()
    r = RN.young_eval(DA.young_panel(DA.daily()), Y_LO, Y_HI)
    r["verdict"] = "supports" if r["pass"] else ("contradicts" if r["fail"] else "inconclusive")
    C.save("later_sig_young_l.json", r)
    return r


if __name__ == "__main__":
    if sys.argv[1:] == ["run"]:
        print(run()["verdict"])
    elif sys.argv[1:] == ["young"]:
        print(young_l()["verdict"])
