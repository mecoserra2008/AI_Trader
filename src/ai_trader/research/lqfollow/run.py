"""LQFOLLOW run (after registration): AUD-LQMAP-MMR's paired statistic and its descriptive arms.

RB-1: refuses unless every premise output exists with all checks passed and AUD-LQMAP-MMR is on origin's registry. The
matched events are rebuilt and must equal the premise's matched files (the match is outcome-free and frozen).

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.lqfollow.run
"""

from __future__ import annotations

import polars as pl

from . import common as C
from . import hours as Hr

IDS = ("AUD-LQMAP-MMR",)


def _registered() -> None:
    import yaml

    reg = yaml.safe_load(C.origin_text("research/hypotheses.yaml", "origin/main"))["hypotheses"]
    miss = [h for h in (*IDS, "D-LQFOLLOW-0") if h not in reg]
    if miss:
        raise SystemExit(f"LQFOLLOW RB-1: not registered on origin: {miss}")


def arm_stats(md: pl.DataFrame, v: str) -> dict:
    out = {}
    for p in ("A", "B"):
        a = md.filter((pl.col("version") == v) & (pl.col("part") == p))
        b = md.filter((pl.col("version") == "flat") & (pl.col("part") == p))
        out[p] = C.paired_diff(a["d"].to_numpy(), a["day"].to_numpy(), b["d"].to_numpy(), b["day"].to_numpy(), seed=C.SEED + (0 if p == "A" else 10))
        out[p]["d_v"] = C.mean_day_boot(a["d"].to_numpy(), a["day"].to_numpy())
        out[p]["d_flat"] = C.mean_day_boot(b["d"].to_numpy(), b["day"].to_numpy())
        out[p]["usd_ratio_event_over_placebo"] = {ver: float(g["usd_e"].sum() / max(g["usd_p"].sum(), 1e-9)) for ver, g in (("v", a), ("flat", b))}
    return out


def cut_stats(md: pl.DataFrame, v: str, col: str) -> dict:
    """Pooled-parts paired statistic per value of `col` (descriptive)."""
    out = {}
    for val in sorted(md[col].unique().to_list()):
        g = md.filter(pl.col(col) == val)
        a, b = g.filter(pl.col("version") == v), g.filter(pl.col("version") == "flat")
        r = C.paired_diff(a["d"].to_numpy(), a["day"].to_numpy(), b["d"].to_numpy(), b["day"].to_numpy())
        out[str(val)] = {k: r.get(k) for k in ("n1", "n0", "days", "mean_d1", "mean_d0", "delta", "lb95", "ub95", "p")}
    return out


def main() -> dict:
    pre = C.gate()
    _registered()
    df, _ = Hr.build()
    y = Hr.y_table()
    res = {"premise_checks": {k: v["checks"] for k, v in pre.items()}, "arms": {}, "cuts": {}}
    for arm, v in Hr.ARMS.items():
        m = Hr.match(Hr.sample(df, arm))
        frozen = pl.read_parquet(C.OUT / f"matched_{arm}.parquet")
        if not m.equals(frozen):
            raise SystemExit(f"LQFOLLOW: the rebuilt match for {arm} differs from the premise's matched file")
        md = Hr.attach_d(m, y)
        md.write_parquet(C.out(f"matched_{arm}_d.parquet"))
        res["arms"][arm] = arm_stats(md, v)
        res["cuts"][arm] = {"lev_group": cut_stats(md, v, "lev_group"), "side": cut_stats(md, v, "side")}
        C.log(arm, {p: (res["arms"][arm][p].get("delta"), res["arms"][arm][p].get("lb95"), res["arms"][arm][p].get("ub95")) for p in "AB"})
    # context: the printed (flat) map's d on every replayed hour, changed or not, per part
    allm = Hr.attach_d(Hr.match(df.filter(pl.col("version") == "flat")), y)
    res["flat_all_hours"] = {p: C.mean_day_boot(allm.filter(pl.col("part") == p)["d"].to_numpy(), allm.filter(pl.col("part") == p)["day"].to_numpy())
                             for p in ("A", "B")}
    C.save("res_primary.json", res)
    return res


if __name__ == "__main__":
    import json

    print(json.dumps(C.jsonable(main()), indent=1)[:6000])
