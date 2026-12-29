"""H-FPT-8: after v0 cell R9 the up-first share among exits of the symmetric pairs exceeds 1/2 (UNTESTED-2 batch 1).

Registered operationalisation: research/hypotheses_pending/UNTESTED2.yaml (821f7e9). Frequency test, no fitting.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.untested2.fpt8 stageA
    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.untested2.fpt8 stageB   # only after a stage-A pass
"""

from __future__ import annotations

import json
import sys
from datetime import UTC, datetime

import numpy as np
import polars as pl
from scipy import stats

from ai_trader.research.fpt import targets as TG
from ai_trader.research.fpt.labels import load_hourly
from ai_trader.research.untested2.common import OUT, guard, nw_t, save_json

PAIRS = [(k, h) for h in (4, 24) for k in (1.0, 1.5, 2.0)]
R9 = 9
DAY_US = 86_400_000_000
FDR = "data/research/fpt/sealed/fdr_stream.jsonl"


def cols() -> list[str]:
    return ["ts", "sym", "s", "lf1", "lf4", "lf24", "cell", "upbars"] + [f"U{i}" for i in range(1, 25)] + [f"D{i}" for i in range(1, 25)]


def outcomes(df: pl.DataFrame) -> dict:
    """Per R9 row and (k, h): outcome code (fpt.targets.pair_outcome) and the OHLC-convention code for ambiguous rows."""
    sig = TG.sig_cols(df)
    U, D = TG.paths(df, dtype=np.float64)
    up_b = df["upbars"].to_numpy()
    out = {}
    for k, h in PAIRS:
        o, fu, fd = TG.pair_outcome(U, D, sig[h], k, h)
        ohlc = np.where(o == 3, TG.ohlc_order(up_b, np.maximum(fu, 1)), o)
        out[(k, h)] = (o, ohlc)
    return out


def daily_stat(ts: np.ndarray, out: dict, ohlc: bool = False) -> dict:
    day = ts // DAY_US
    n_up = np.zeros(len(ts))
    n_dn = np.zeros(len(ts))
    per = {}
    for kh, (o, oc) in out.items():
        c = oc if ohlc else o
        n_up += c == 1
        n_dn += c == 2
        u, d = int((c == 1).sum()), int((c == 2).sum())
        per[f"k{kh[0]:g}_h{kh[1]}"] = {"up": u, "down": d, "share_up": u / (u + d) if u + d else float("nan")}
    g = pl.DataFrame({"day": day, "u": n_up, "d": n_dn}).group_by("day").agg(pl.col("u").sum(), pl.col("d").sum()).sort("day")
    g = g.filter((pl.col("u") + pl.col("d")) > 0)
    x = ((g["u"] - g["d"]) / (g["u"] + g["d"])).to_numpy()
    r = nw_t(x, 5)
    U, Dn = int(n_up.sum()), int(n_dn.sum())
    r.update(n_days=int(g.height), n_rows=int(len(ts)), exits=U + Dn, up=U, down=Dn, share_up=U / (U + Dn) if U + Dn else float("nan"),
             binom_p_gt=float(stats.binomtest(U, U + Dn, 0.5, alternative="greater").pvalue) if U + Dn else float("nan"), per_pair=per)
    return r


def run_segment(folder: str) -> dict:
    df = load_hourly(cols(), folder=folder).filter(pl.col("cell") == R9).sort(["ts", "sym"])
    out = outcomes(df)
    ts = df["ts"].to_numpy().astype(np.int64)
    res = {"main": daily_stat(ts, out), "ohlc_sensitivity": daily_stat(ts, out, ohlc=True),
           "first": str(datetime.fromtimestamp(ts.min() / 1e6, UTC)), "last": str(datetime.fromtimestamp(ts.max() / 1e6, UTC)),
           "n_symbols": int(df["sym"].n_unique()),
           "codes": {f"k{k:g}_h{h}": {str(c): int((o == c).sum()) for c in (-1, 0, 1, 2, 3)} for (k, h), (o, _) in out.items()}}
    return res


def lord_alpha(ps_new: list[float]) -> dict:
    """Replay the FPT LORD++ stream (test events in file order) in memory and append ps_new (D3); nothing is written."""
    from ai_trader.research.nne.validity import lord_pp

    rows = [json.loads(x) for x in open(FDR, encoding="utf-8") if x.strip()]
    prior = [float(r["p"]) for r in rows if r["ev"] == "test"]
    alphas, rej = lord_pp(prior + list(ps_new), 0.05)
    return {"n_prior_tests": len(prior), "alpha_t": [float(a) for a in alphas[len(prior):]], "reject": [bool(x) for x in rej[len(prior):]],
            "replay_matches_file": bool(np.allclose(alphas[:len(prior)], [float(r["alpha_t"]) for r in rows if r["ev"] == "test"], rtol=1e-9))}


def log_holdout(purpose: str) -> None:
    p = guard(OUT / "holdout_access.jsonl")
    with p.open("a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps({"ts": datetime.now(UTC).isoformat(), "purpose": purpose}) + "\n")


def main() -> None:
    cmd = sys.argv[1] if len(sys.argv) > 1 else "stageA"
    if cmd == "stageA":
        r = run_segment("labels_h")
        m = r["main"]
        p_gt, p_lt = m["p_gt"], m["p_lt"]
        fam_gt, fam_lt = min(1.0, 2 * p_gt), min(1.0, 2 * p_lt)
        if m["mean"] > 0 and fam_gt < 0.05:
            v = "supports"
        elif m["mean"] < 0 and fam_lt < 0.05:
            v = "contradicts"
        else:
            v = "inconclusive"
        r.update(verdict=v, family_holm_p=fam_gt, family_holm_p_contra=fam_lt, stage_a_pass=v == "supports")
        save_json("fpt8_stageA.json", r)
        print(json.dumps({k: r[k] for k in ("verdict", "family_holm_p", "stage_a_pass")}, default=str), json.dumps(m, default=str))
    elif cmd == "stageB":
        a = json.loads((OUT / "fpt8_stageA.json").read_text(encoding="utf-8"))
        if not a["stage_a_pass"]:
            raise SystemExit("stage A did not pass: the holdout is not read (registered)")
        log_holdout("H-FPT-8 stage B (registered read, once)")
        r = run_segment("labels_ho")
        save_json("fpt8_stageB.json", r)
        print(json.dumps(r["main"], default=str))
    elif cmd == "lord":
        print(lord_alpha([float(x) for x in sys.argv[2:]]))


if __name__ == "__main__":
    main()
