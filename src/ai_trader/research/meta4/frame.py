"""The META4 unit table: one row per sample id with its codes (premise-safe), and the outcome join (run step only)."""

from __future__ import annotations

import csv
import io

import pandas as pd

from . import codes as K
from .common import (REV, REV_META3, REV_V3, decisive_dummy, git_show, keys_at, layout_of, not_run, registry_at,
                     rows_at, sample, segments)


def ideation_table(rev: str = REV) -> dict[str, dict]:
    """cid -> the ideation CSV row (plus 'round'); later rounds win on a repeated cid."""
    out: dict[str, dict] = {}
    for stem, rnd in K.IDEATION.items():
        txt = git_show(f"research/ideation/{stem}_candidates_top20.csv", rev)
        for row in csv.DictReader(io.StringIO(txt)):
            out[row["cid"]] = row | {"round": rnd}
    return out


def match_cid(hid: str, cand: dict[str, dict]) -> str | None:
    for c in (hid, hid[2:] if hid.startswith("H-") else None):
        if c and c in cand:
            return c
    return None


def persistence_codes(ids: list[str], reg: dict, order: list[str]) -> pd.DataFrame:
    """META's frozen codebook (scripts/meta_study.py via meta2.common.code_ids, unchanged): persistence, claim_type."""
    from ai_trader.research.meta2 import common as M2

    df = M2.code_ids(ids, reg, order)
    return df[["id", "claim_type", "target", "persistence"]]


def units(rev: str = REV) -> pd.DataFrame:
    """Codes only: no verdict is read here (the premise step may call this)."""
    rows = rows_at(rev)
    reg, order, blk = registry_at(rev)
    before, before_v3 = keys_at(REV_META3), keys_at(REV_V3)
    ids = sample(rows, order, before)
    cand = ideation_table(rev)
    kinds: dict[str, str] = {}
    out = []
    for h in ids:
        e = reg[h]
        seg = segments(rows, h)
        c = match_cid(h, cand)
        crow = cand.get(c) if c else None
        kind, rule = K.code_kind(h, e, (crow or {}).get("kind"), kinds)
        kinds[h] = kind
        prior = e.get("prior")
        prog = blk.get(h)
        pc = K.PREMISE_CHANGED.get(prog, (None, "uncoded"))
        out.append({
            "id": h, "programme": prog, "descriptive": h.startswith("D-"), "v3": h not in before_v3,
            "prior": float(prior) if isinstance(prior, (int, float)) else None, "family": e.get("family"),
            "tier3a_eligible": e.get("tier3a_eligible"), "kind": kind, "kind_rule": rule,
            "cap": K.cap_of(kind, prior if isinstance(prior, (int, float)) else None),
            "cid": c, "round": (crow or {}).get("round"), "ideation_kind": (crow or {}).get("kind"),
            "ideation_primary": str((crow or {}).get("primary", "")).lower() in ("yes", "true"),
            "judged_power": K.judged_power_min((crow or {}).get("judged_power")),
            "ideation_prior": float(crow["prior"]) if crow and crow.get("prior") not in (None, "") else None,
            "premise_changed": pc[0], "premise_changed_note": pc[1],
            "premise_power": K.PREMISE_POWER.get(h, (None, ""))[0], "layout": layout_of(seg),
            "excluded": not_run(seg),
        })
    df = pd.DataFrame(out)
    hyp = df[~df["descriptive"]]
    pers = persistence_codes(list(hyp["id"]), reg, order)
    return df.merge(pers, on="id", how="left")


def outcomes(df: pd.DataFrame, rev: str = REV) -> pd.DataFrame:
    """Join the outcomes (run step only): strict survival, the deciding verdict and decisiveness, IS / HO verdicts."""
    from .common import deciding_verdict, strict_of

    rows = rows_at(rev)
    rec = []
    for h in df["id"]:
        seg = segments(rows, h)
        dv = deciding_verdict(seg)
        rec.append({"id": h, "strict": strict_of(seg), "deciding": dv, "decisive": decisive_dummy(dv),
                    "is_v": (seg.get("llm_in_sample") or {}).get("verdict"),
                    "ho_v": (seg.get("clean_holdout") or {}).get("verdict")})
    return df.merge(pd.DataFrame(rec), on="id", how="left")
