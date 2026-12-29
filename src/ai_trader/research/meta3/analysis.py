"""META3 tables: survival and calibration by claim type and kind, IS-only passes, the frozen META rule on the same
sample, exhausted-direction counts and the forward registrations. Everything is descriptive."""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

from . import codes as K
from .common import META2_RATIO, META2_ROWS, p_at_most, registry_keys, sample_ids, segments, wilson

# META2 reliability table (D-META2-7): hit rate by prior bin on S_new. Used only to turn forward priors into an
# expected count, the way the ideation files did.
META2_RELIABILITY = [(0.05, 0.021), (0.10, 0.018), (0.20, 0.107), (0.30, 0.091), (9.0, 0.111)]
# META2 direction counts (section 4) that some proposed exhausted directions extend: (n, strict survivors, survivors
# after META2's audit, clusters). E3 = option monetisation, E6 = vol-forecast risk uses, E11 = cross-section.
META2_DIRS = {"E3": (85, 6, 3, 11), "E6": (21, 0, 0, 9), "E11": (33, 5, 5, 7)}


def reliability_rate(p: float) -> float:
    for hi, rate in META2_RELIABILITY:
        if p < hi:
            return rate
    return META2_RELIABILITY[-1][1]


def _overall(row: dict | None) -> str | None:
    if not row:
        return None
    m = row.get("metrics") or {}
    for k in ("verdict_overall", "overall"):
        if isinstance(m.get(k), str):
            return m[k]
    return None


def classify(rows: list[dict], reg: dict) -> pd.DataFrame:
    """One row per hypothesis id of the sample (ids first resolved on 2026-12-29 before the PROC stamp)."""
    out = []
    for h in sample_ids(rows):
        if not h.startswith("H-"):
            continue  # D- ids are descriptive / rule ids, never claims
        seg = segments(rows, h)
        is_v = seg.get("llm_in_sample", {}).get("verdict")
        ho_v = seg.get("clean_holdout", {}).get("verdict")
        if "pooled" in seg and not (is_v or ho_v):
            layout = "pooled"
        elif is_v and ho_v:
            layout = "two"
        elif ho_v and not is_v:
            layout = "split" if h in K.CLEAN_SPLIT else ("fwd" if h in K.CLEAN_FWD else "ho_only")
        elif is_v:
            layout = "is_only"
        else:
            layout = "none"
        overall = _overall(seg.get("clean_holdout")) or _overall(seg.get("llm_in_sample"))
        excluded = K.EXCLUDED.get(h)
        prog, typ, kind, note = K.CODES.get(h, ("?", "?", "?", ""))
        reg_prior = reg.get(h, {}).get("prior")
        if h in K.OP_PRIORS:
            prior, src = K.OP_PRIORS[h]
        else:
            prior, src = reg_prior, "registry"
        strict = None
        override = False
        if not excluded:
            if layout == "two":
                strict = is_v == "supports" and ho_v == "supports"
                if strict and overall is not None and overall != "supports":
                    strict, override = False, True
            elif layout in ("split", "fwd", "ho_only"):
                strict = ho_v == "supports"
        out.append({
            "id": h, "programme": prog, "type": typ if not excluded else "excluded", "kind": kind, "note": note,
            "family": reg.get(h, {}).get("family"), "prior": prior, "prior_src": src, "registry_prior": reg_prior,
            "layout": layout, "is": is_v, "ho": ho_v, "overall_metric": overall, "excluded": excluded,
            "strict": strict, "segment_label_override": override,
            "strict_audited": (bool(strict) and h not in K.AUDIT) if strict is not None else None,
            "audit": K.AUDIT.get(h), "is_pass": is_v == "supports",
            "is_only_pass": layout == "two" and is_v == "supports" and ho_v != "supports",
        })
    df = pd.DataFrame(out)
    missing = sorted(set(df.loc[df["type"] == "?", "id"]))
    if missing:
        raise ValueError(f"uncoded ids in the sample: {missing}")
    df["cluster"] = [re.split(r"[-_]", str(f))[0].upper() for f in df["family"]]
    return df


def _calib(d: pd.DataFrame, label: str) -> dict:
    d = d[d["strict"].notna()]
    n = len(d)
    k = int(d["strict"].sum())
    ka = int(d["strict_audited"].sum())
    ps = [float(p) for p in d["prior"]]
    sp = float(np.sum(ps)) if ps else 0.0
    rate, lo, hi = wilson(k, n)
    rate_a, lo_a, hi_a = wilson(ka, n)
    return {
        "group": label, "n": n, "strict": k, "strict_audited": ka, "sum_prior": sp,
        "mean_prior": sp / n if n else float("nan"),
        "rate": rate, "rate_lo": lo, "rate_hi": hi, "rate_audited": rate_a, "rate_audited_lo": lo_a,
        "rate_audited_hi": hi_a,
        "ratio": sp / k if k else float("inf"), "ratio_audited": sp / ka if ka else float("inf"),
        "p_at_most_k": p_at_most(k, ps) if ps else float("nan"),
        "p_at_most_k_audited": p_at_most(ka, ps) if ps else float("nan"),
        "ids_strict": sorted(d.loc[d["strict"] == True, "id"]),  # noqa: E712
    }


def survival_by_type(df: pd.DataFrame) -> list[dict]:
    d = df[df["type"] != "excluded"]
    two = d[d["layout"] == "two"]
    clean = d[d["layout"].isin(["split", "fwd", "ho_only"])]
    rows = [_calib(d, "all tested")]
    for t in ("measure", "monetise", "book"):
        rows.append(_calib(d[d["type"] == t], f"{t} (all layouts)"))
    rows.append(_calib(two, "two segments (IS + HO)"))
    for t in ("measure", "monetise", "book"):
        rows.append(_calib(two[two["type"] == t], f"{t}, two segments"))
    rows.append(_calib(clean, "clean-holdout only (all)"))
    rows.append(_calib(d[d["layout"] == "split"], "clean-holdout only, flow internal split"))
    rows.append(_calib(d[d["layout"] == "fwd"], "clean-holdout only, forward from 11-08"))
    return rows


def by_kind(df: pd.DataFrame) -> list[dict]:
    d = df[(df["type"] != "excluded") & df["strict"].notna()]
    out = []
    for kind, g in d.groupby("kind"):
        two = g[g["layout"] == "two"]
        c = _calib(g, kind)
        c.update({"n_two": len(two), "is_pass": int(two["is_pass"].sum()), "is_only_pass": int(two["is_only_pass"].sum()),
                  "ho_supports": int((g["ho"] == "supports").sum()), "clusters": int(g["cluster"].nunique()),
                  "programmes": sorted(g["programme"].unique())})
        out.append(c)
    return sorted(out, key=lambda r: -r["n"])


def by_programme(df: pd.DataFrame) -> list[dict]:
    d = df[(df["type"] != "excluded") & df["strict"].notna()]
    return [_calib(g, p) for p, g in d.groupby("programme")]


def replication(df: pd.DataFrame) -> dict:
    two = df[(df["type"] != "excluded") & (df["layout"] == "two")]
    isp = two[two["is_pass"]]
    k = int((isp["ho"] == "supports").sum())
    flips = int((isp["ho"] == "contradicts").sum())
    return {"n_two": len(two), "is_pass": len(isp), "is_pass_rate": wilson(len(isp), len(two)),
            "ho_supports_given_is": k, "replication_rate": wilson(k, len(isp)), "ho_contradicts_given_is": flips,
            "is_only_pass_ids": sorted(isp.loc[isp["ho"] != "supports", "id"]),
            "ho_only_pass_ids": sorted(two.loc[(~two["is_pass"]) & (two["ho"] == "supports"), "id"])}


def reliability(df: pd.DataFrame) -> list[dict]:
    d = df[(df["type"] != "excluded") & df["strict"].notna()].copy()
    bins = [0, 0.05, 0.10, 0.20, 1.01]
    labels = ["< 0.05", "0.05-0.10", "0.10-0.20", ">= 0.20"]
    d["bin"] = pd.cut(d["prior"].astype(float), bins=bins, labels=labels, right=False)
    out = []
    for b, g in d.groupby("bin", observed=False):
        out.append({"bin": str(b), "n": len(g), "mean_prior": float(g["prior"].mean()) if len(g) else None,
                    "strict": int(g["strict"].sum()), "strict_audited": int(g["strict_audited"].sum())})
    return out


def frozen_meta(rows_all: list[dict], ids: list[str], reg: dict, order: list[str]) -> dict:
    """META's frozen codebook and outcome rule (via META2's helpers, imported unchanged) on a set of ids."""
    from ai_trader.research.meta2 import common as M2

    ids = [h for h in ids if h in reg]
    sub = [r for r in rows_all if r["id"] in set(ids)]
    df = M2.code_ids(ids, reg, order).merge(M2.resolve(sub), on="id", how="left")
    df["prior"] = [reg[h].get("prior") for h in df["id"]]
    s = M2.S(df)
    k = int(s["y_strict"].sum())
    n = len(s)
    mp = float(s["prior"].astype(float).mean()) if n else float("nan")
    rate = wilson(k, n)
    return {"n_ids": len(ids), "n_S": n, "strict": k, "rate": rate, "mean_registry_prior": mp,
            "ratio": mp / rate[0] if k else float("inf"),
            "survivors": sorted(s.loc[s["y_strict"] == 1, "id"]),
            "all_y1": sorted(df.loc[df["y_strict"] == 1, "id"]),
            "by_stage": {st: {"n": int(len(g)), "k": int(g["y_strict"].sum())} for st, g in s.groupby("stage")},
            "by_target": {t: {"n": int(len(g)), "k": int(g["y_strict"].sum())} for t, g in s.groupby("target")}}


def inter_meta_ids(rows_all: list[dict]) -> list[str]:
    """Ids first resolved after META2's sample and before 2026-12-29 (late 12-27 programmes and 12-28)."""
    seen = {r["id"] for r in rows_all[:META2_ROWS]}
    first: dict[str, str] = {}
    for r in rows_all[META2_ROWS:]:
        if r["id"] not in seen:
            first.setdefault(r["id"], r["ts"])
    return [h for h, t in first.items() if t < "2026-12-29T00:00:00+00:00"]


def direction_rule(n: int, k: int, clusters: int, new_survivors: int) -> str:
    """META2 D-META2-9 rule: EXHAUSTED n >= 15 in >= 3 clusters, Wilson upper <= 10 %, no new survivor;
    LOW-YIELD upper <= 15 % or n >= 8 with no survivor; OPEN otherwise."""
    hi = wilson(k, n)[2] if n else 1.0
    if n >= 15 and clusters >= 3 and hi <= 0.10 and new_survivors == 0:
        return "EXHAUSTED"
    if hi <= 0.15 or (n >= 8 and k == 0):
        return "LOW-YIELD"
    return "OPEN"


def directions(df: pd.DataFrame) -> list[dict]:
    d = df[(df["type"] != "excluded") & df["strict"].notna()]
    sets = {
        "incremental-conditioner forecasts (X beyond Y's own history / incumbent)":
            d[(d["kind"] == "incremental") & (d["type"] == "measure")],
        "crypto cross-sectional characteristics, weekly": d[d["kind"] == "xs_char"],
        "crypto XS characteristics + composite book": d[d["kind"].isin(["xs_char"]) | (d["id"] == "H-XSP-7")],
        "spread-forecast / spread-proxy cost models": d[d["id"].isin(["H-LIQ-1", "H-LIQ-1a", "H-LIQ-3", "H-LIQ-3a"])],
        "bar-close crowding": d[d["id"].isin(["H-LIQ-4", "H-LIQ-4f"])],
        "near-martingale event / direction claims": d[d["kind"] == "event"],
        "book overlays on v1c (risk uses of forecasts)": d[(d["type"] == "book") & (d["kind"] == "overlay")],
        "option monetisation (today)": d[d["id"] == "H-OPTMS-2"],
    }
    out = []
    for name, g in sets.items():
        n, k, ka = len(g), int(g["strict"].sum()), int(g["strict_audited"].sum())
        cl = int(g["cluster"].nunique())
        out.append({"direction": name, "n": n, "clusters": cl, "strict": k, "strict_audited": ka,
                    "wilson_hi": wilson(k, n)[2] if n else None, "wilson_hi_audited": wilson(ka, n)[2] if n else None,
                    "rule": direction_rule(n, k, cl, k), "rule_audited": direction_rule(n, ka, cl, ka),
                    "ids": sorted(g["id"])})
    # extensions of META2 directions with today's ids added (audited counts)
    ext = {
        "E3 option monetisation + OPTMS-2": ("E3", d[d["id"] == "H-OPTMS-2"]),
        "E6 vol-forecast risk uses + today's book overlays (CORR-6, COTR-5, COTR-5s)":
            ("E6", d[(d["type"] == "book") & (d["kind"] == "overlay")]),
        "E11 cross-section + today's XS ids": ("E11", d[d["kind"].isin(["xs_char"]) | (d["id"] == "H-XSP-7")]),
    }
    for name, (key, g) in ext.items():
        n0, k0, ka0, c0 = META2_DIRS[key]
        kt, kat = int(g["strict"].sum()), int(g["strict_audited"].sum())
        n, k, ka = n0 + len(g), k0 + kt, ka0 + kat
        cl = c0 + int(g["cluster"].nunique())
        out.append({"direction": name, "n": n, "clusters": cl, "strict": k, "strict_audited": ka,
                    "wilson_hi": wilson(k, n)[2], "wilson_hi_audited": wilson(ka, n)[2],
                    "rule": direction_rule(n, k, cl, kt), "rule_audited": direction_rule(n, ka, cl, kat),
                    "ids": sorted(g["id"])})
    return out


def forward(reg: dict, keys_before: set[str], rows_all: list[dict]) -> dict:
    have_rows = {r["id"] for r in rows_all}
    new = [h for h in reg if h not in keys_before]
    fwd = [h for h in new if h in K.FORWARD]
    unknown = [h for h in new if h not in have_rows and h not in K.FORWARD and h not in K.PENDING]
    ps = [float(reg[h].get("prior") or 0.0) for h in fwd]
    by_prog: dict[str, dict] = {}
    for h, p in zip(fwd, ps):
        b = by_prog.setdefault(K.FORWARD[h], {"n": 0, "sum_prior": 0.0, "expected_meta2": 0.0, "ids": []})
        b["n"] += 1
        b["sum_prior"] += p
        b["expected_meta2"] += reliability_rate(p)
        b["ids"].append(h)
    return {"n": len(fwd), "sum_prior": float(np.sum(ps)), "expected_meta2": float(sum(reliability_rate(p) for p in ps)),
            "by_programme": by_prog, "registered_today_without_rows_uncoded": unknown,
            "pending_historical": sorted(K.PENDING & set(new)), "n_registered_today": len(new)}


def keys_before(text_before: str) -> set[str]:
    return set(registry_keys(text_before))


__all__ = ["classify", "survival_by_type", "by_kind", "by_programme", "replication", "reliability", "frozen_meta",
           "inter_meta_ids", "directions", "forward", "keys_before", "direction_rule", "reliability_rate",
           "META2_RATIO"]
