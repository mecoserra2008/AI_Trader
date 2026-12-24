"""GEOM H-GEOM-6 (post-hoc, holdout read once): zones containing an untouched leg origin hold more than the geometric null.

Primary: stored MODX stage-4 zone events (8 lake majors), g_leg = 1, k = m = 1, e = HOLD - p0, p0 = (w + 1) / (w + 2),
day-clustered mean, one-sided p(e > 0) in the holdout. Secondaries: leg - non-leg, leg - placebo vol barriers, the 3 x 3
k / m grid, by side; G-SRZ (23 perps, leg bit in the zone's group mask, p_null). The IS row is recorded 'inconclusive' by rule.

    .venv/Scripts/python.exe scripts/ops/governor.py run --mb 900 --slots light --name geom -- \
        .venv/Scripts/python.exe -m ai_trader.research.geom.legorigin
"""

from __future__ import annotations

import gc

import numpy as np
import pyarrow.parquet as pq

from ai_trader.research.geom import common as G

IS_START_MS = 1640995200000  # 2022-01-01, MODX stage-4 IS rows start here
DAY_MS = 86_400_000
HOLD, BREAK = 1, 0
KM = [(k, m) for k in (0.5, 1.0, 2.0) for m in (0.5, 1.0, 2.0)]
LEG_BIT = 1 << 3  # srz.zones.GROUPS index of "leg"


def _root():
    from ai_trader.core.config import load

    return load().root / "data" / "research"


def _modx(seg: str, kind: str, cols: list[str]) -> dict:
    t = pq.read_table(_root() / "modx" / "s4" / "cache" / f"{seg}_{kind}.parquet", columns=cols, use_threads=False)
    A = {c: t.column(c).to_numpy(zero_copy_only=False) for c in cols}
    del t
    keep = A["origin_ms"] >= IS_START_MS if seg == "is" else np.ones(len(A["origin_ms"]), bool)
    return {c: v[keep] for c, v in A.items()}


def _e(code, w, k=1.0, m=1.0):
    y = np.where(code == HOLD, 1.0, np.where(code == BREAK, 0.0, np.nan))
    p0 = (w.astype(float) + m) / (w.astype(float) + k + m)
    return y - p0, y, p0


def modx_segment(seg: str) -> dict:
    cols = ["origin_ms", "side", "w_sig", "g_leg"] + [f"code_{k}_{m}" for k, m in KM]
    Z = _modx(seg, "zone", cols)
    day = Z["origin_ms"] // DAY_MS
    leg = Z["g_leg"] == 1
    e, y, p0 = _e(Z["code_1.0_1.0"], Z["w_sig"])
    ok = np.isfinite(e)
    R = {"n_zone_resolved": int(ok.sum()), "n_leg_resolved": int((ok & leg).sum())}
    R["leg"] = G.clustered_mean(e[leg], day[leg])
    R["leg"]["hold"] = float(np.nanmean(y[leg]))
    R["leg"]["p0"] = float(np.nanmean(p0[leg & ok]))
    R["leg"]["mde"] = G.mde(R["leg"]["se"])
    R["nonleg"] = G.clustered_mean(e[~leg], day[~leg])
    # leg - non-leg: day-level difference via a regression-free contrast: e - mean(non-leg) clustered by day
    d = np.where(leg, e - R["nonleg"]["mean"], np.nan)
    R["leg_minus_nonleg"] = G.clustered_mean(d, day)
    for sd in (1, -1):
        msk = leg & (Z["side"] == sd)
        R[f"leg_side_{sd}"] = G.clustered_mean(e[msk], day[msk])
    R["grid"] = {}
    for k, m in KM:
        ek, _, _ = _e(Z[f"code_{k}_{m}"], Z["w_sig"], k, m)
        R["grid"][f"{k}_{m}"] = G.clustered_mean(ek[leg], day[leg])
    del Z
    gc.collect()
    P = _modx(seg, "placebo", ["origin_ms", "w_sig", "code_1.0_1.0"])
    ep, _, _ = _e(P["code_1.0_1.0"], P["w_sig"])
    R["placebo"] = G.clustered_mean(ep, P["origin_ms"] // DAY_MS)
    R["leg_minus_placebo"] = G.clustered_mean(np.where(leg, e - R["placebo"]["mean"], np.nan), day)
    return R


def srz_segment(seg: str) -> dict:
    import glob

    es, cls = [], []
    for f in sorted(glob.glob(str(_root() / "srz" / f"events_{seg}" / "*.parquet"))):
        t = pq.read_table(f, columns=["ts", "kind", "code", "p_null", "groups"], use_threads=False)
        kind = t.column("kind").to_numpy(zero_copy_only=False)
        g = t.column("groups").to_numpy(zero_copy_only=False).astype(np.int64)
        code = t.column("code").to_numpy(zero_copy_only=False)
        pn = t.column("p_null").to_numpy(zero_copy_only=False).astype(float)
        ts = t.column("ts").to_numpy(zero_copy_only=False)
        msk = (kind == "zone") & ((g & LEG_BIT) > 0)
        y = np.where(code == HOLD, 1.0, np.where(code == BREAK, 0.0, np.nan))
        es.append((y - pn)[msk])
        cls.append((ts // (DAY_MS * 1000))[msk])
    e = np.concatenate(es)
    c = np.concatenate(cls)
    R = G.clustered_mean(e, c)
    R["mde"] = G.mde(R["se"])
    return R


def main() -> dict:
    out = {"modx": {}, "srz": {}}
    for seg in ("is", "ho"):
        out["modx"][seg] = modx_segment(seg)
        gc.collect()
        out["srz"][seg] = srz_segment(seg)
        gc.collect()
    ho = out["modx"]["ho"]["leg"]
    out["verdict"] = {
        "llm_in_sample": "inconclusive",
        "clean_holdout": ("supports" if (ho["p_gt"] is not None and ho["p_gt"] < 0.05) else
                          "contradicts" if (ho["p_lt"] is not None and ho["p_lt"] < 0.05) else "inconclusive"),
    }
    G.dump("legorigin.json", out)
    return out


if __name__ == "__main__":
    import json

    r = main()
    print(json.dumps({"verdict": r["verdict"], "modx_leg": {s: r["modx"][s]["leg"] for s in ("is", "ho")},
                      "srz_leg": r["srz"]}, indent=1, default=G._j))
