"""D-META2-8: survival base rates by target, persistence, source and STAGE on S_old, S_new and S_all."""

from __future__ import annotations

import pandas as pd

from ai_trader.research.meta2.common import meta, wilson

FEATS = ["target", "target_detail", "persistence", "source", "stage", "stage2", "mechanism", "horizon", "complexity_tier"]
CELL_MIN = 20


def tables(S: pd.DataFrame, y: str = "y_strict") -> dict:
    M = meta()
    d = S.copy()
    d["persist_x_stage"] = d["persistence"] + " | " + d["stage"]
    d["target_x_stage"] = d["target"] + " | " + d["stage"]
    d["target_x_stage2"] = d["target"] + " | " + d["stage2"]
    return {f: M.rate_table(d, f, y) for f in FEATS + ["persist_x_stage", "target_x_stage", "target_x_stage2"]}


def replication(S: pd.DataFrame, col: str) -> list[dict]:
    """META section 6: passes in-sample, replicates in the holdout given an in-sample pass, sign flip given a pass."""
    d = S[S["is"].notna() & S["ho"].notna()]
    rows = []
    for lev, g in d.groupby(col):
        k_is = int((g["is"] == "supports").sum())
        gi = g[g["is"] == "supports"]
        rows.append({"level": str(lev), "n": int(len(g)), "is_pass": wilson(k_is, len(g)), "n_is_pass": k_is,
                     "rep_given_is": wilson(int((gi["ho"] == "supports").sum()), k_is) if k_is else None,
                     "flip_given_is": wilson(int((gi["ho"] == "contradicts").sum()), k_is) if k_is else None,
                     "ho_inconclusive": float((g["ho"] == "inconclusive").mean())})
    return sorted(rows, key=lambda r: -r["n"])


def cell_table(S_all: pd.DataFrame, y: str = "y_strict") -> dict[str, dict]:
    """The prior table: S_all Wilson rate per target x STAGE cell; cells with < CELL_MIN ids pooled to their target."""
    out: dict[str, dict] = {}
    for t, gt in S_all.groupby("target"):
        kt, nt = int(gt[y].sum()), len(gt)
        for st, g in gt.groupby("stage"):
            k, n = int(g[y].sum()), len(g)
            pooled = n < CELL_MIN
            r = wilson(kt, nt) if pooled else wilson(k, n)
            out[f"{t} | {st}"] = {"n": n, "k": k, "rate": r[0], "lo": r[1], "hi": r[2], "pooled_to_target": pooled,
                                  "target_n": nt, "target_k": kt}
    return out
