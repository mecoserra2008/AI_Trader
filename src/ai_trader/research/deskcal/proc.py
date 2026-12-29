"""H-PROC-1..4: process claims about the research programme itself (block DESKCAL; ledger family PROCESS, outside every
market family's N).

SAMPLE RULE (all four, frozen): an id belongs to the PROC population only if its FIRST row in
research/hypotheses_results.jsonl has ts >= 2026-12-29 12:00 UTC (T0_PROC, after the registration commit), i.e. every
verdict in the sample is written after registration. ts is the row's own `ts` field (ISO 8601, UTC, written by
research.hypotheses.record at append time); rows whose ts does not parse are ignored. Ids with any earlier row are out.

  H-PROC-1  post hoc forward reads succeed less often than pre-registered ones. Labels frozen at registration
            (frozen_proc1.json: research/ledger/forward_reads.yaml snapshot): post hoc = 'yes' or 'selection', pre-registered
            = 'no'; reads with a null p_success_null (calibration / descriptive kinds) are out. Resolved = the id has a
            clean_holdout row (or a combined llm_in_sample+clean_holdout row); success = its latest such row's verdict starts
            with 'supports'. Resolution time = ts of its first such row. Sample: the first 40 resolved post hoc reads and every
            resolved pre-registered read with resolution time <= the 40th's. Fisher exact one-sided (post hoc rate lower).
  H-PROC-2  priors are still optimistic after META2: among effect ids registered after META2's prior rule (key line at
            byte offset >= OFFSET_META2 of research/hypotheses.yaml, the file's length at cf785f2, 2026-12-27 18:43 UTC),
            strict survivors S < 0.5 x the sum of their registered priors. Effect id = META's frozen codebook
            (scripts/meta_study.py code_one + MANUAL via research.meta2.common.code_ids): claim_type 'effect' and target not
            'descriptive', with a numeric prior. y_strict and resolution = META's resolve_outcomes (research.meta2.common
            .resolve) on the id's rows; resolution time = ts of the first row at which y_strict is defined. Sample: the
            first 300 resolved in resolution order. Test: exact Poisson-binomial lower tail P(S <= s | p_i / 2).
  H-PROC-3  winner's curse: for ids whose latest llm_in_sample verdict supports and that have a clean_holdout row, the mean
            HO / IS effect ratio is < 0.5. Effect = the first key of EFFECT_KEYS present as a finite number in the top-level
            metrics of both the latest IS row and the latest HO row (IS value non-zero); otherwise t / sqrt(n) with the first
            of T_KEYS and of N_KEYS present in both. ratio = sign(IS) x HO / |IS|, winsorised to [-3, 3]. Ids with neither
            are out. Sample: the first 20 in order of their first HO row. Rule-clustered (id) null-centred bootstrap.
  H-PROC-4  registered power predicts verdicts: among ids whose registry `mde` text states an IS and an HO MDE
            (parse_mde, frozen) and whose latest IS row carries a t (T_KEYS), low power := (MDE_HO / MDE_IS) x 2.49 / |t_IS|
            >= 2, i.e. the stated HO MDE is at least twice the realised IS effect. The inconclusive share of HO verdicts
            among low-power ids is > 0.8. Sample: the first 40 low-power ids in order of their first HO row. Exact binomial,
            one-sided.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.deskcal.proc status
    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.deskcal.proc read H-PROC-2     # refuses until due
"""

from __future__ import annotations

import json
import math
import re
import sys
from datetime import date
from pathlib import Path

import numpy as np
from scipy import stats

from ai_trader.research.deskcal import common as C

IDS = ("H-PROC-1", "H-PROC-2", "H-PROC-3", "H-PROC-4")
RESULTS = Path("research/hypotheses_results.jsonl")
REGISTRY = Path("research/hypotheses.yaml")
OFFSET_META2 = 2678915
PREFIX_SHA_META2 = "ee3333a30c5d85bebfa9aee8dab420f07cc7c601c884fec699a1ff11a1358578"
FROZEN1 = json.loads((C.PKG / "frozen_proc1.json").read_text(encoding="utf-8"))
HO_SEGS = ("clean_holdout", "llm_in_sample+clean_holdout")
IS_SEGS = ("llm_in_sample", "llm_in_sample+clean_holdout")
EFFECT_KEYS = ("effect", "estimate", "est", "delta", "diff", "D", "mean_d", "mean", "b", "slope", "sharpe", "gain")
T_KEYS = ("t", "nw_t", "t_nw", "t_stat", "tstat", "hln_t", "dm_t", "dk_t", "t_diff", "z")
N_KEYS = ("n", "n_obs", "N", "n_days", "n_events", "n_origins", "n_trades", "days")
B_BOOT = 10_000
SEED = 20261229
# pinned files the PROC-2 coder depends on (sha256 of the file bytes at registration)
PINS = {"scripts/meta_study.py": "4c2734b112be9448955c13831c89377b44392facb3446636ee93ae4ed903169c",
        "src/ai_trader/research/meta2/common.py": "f4dbd28a087e7c769889befcb2caabc74acde2d5cb9f8ad011689b49914f4507"}

_NUM = r"(\d+(?:\.\d+)?|\.\d+)"
_GAP = r"[^\d\n]{0,15}?"


# ------------------------------------------------------------------ rows
def load_rows(root: Path | None = None) -> list[dict]:
    p = (root or C.ROOT) / RESULTS
    rows = []
    for x in p.read_text(encoding="utf-8").splitlines():
        if not x.strip():
            continue
        try:
            r = json.loads(x)
            r["_ts"] = C.utc(r["ts"])
        except (ValueError, KeyError, TypeError):
            continue
        rows.append(r)
    return rows


def by_id(rows: list[dict]) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    for r in rows:
        out.setdefault(r["id"], []).append(r)
    for v in out.values():
        v.sort(key=lambda r: r["_ts"])
    return out


def population(rows: list[dict]) -> dict[str, list[dict]]:
    """Ids whose first results row has ts >= T0_PROC, with their rows (time order)."""
    return {k: v for k, v in by_id(rows).items() if v[0]["_ts"] >= C.T0_PROC}


def _verdict(v) -> str | None:
    s = str(v).strip().lower()
    for w in ("supports", "contradicts", "inconclusive"):
        if s.startswith(w):
            return w
    return None


def latest(rs: list[dict], segs: tuple[str, ...]) -> dict | None:
    xs = [r for r in rs if r.get("segment") in segs]
    return xs[-1] if xs else None


def first(rs: list[dict], segs: tuple[str, ...]) -> dict | None:
    xs = [r for r in rs if r.get("segment") in segs]
    return xs[0] if xs else None


def _fnum(m: dict, keys: tuple[str, ...]):
    if not isinstance(m, dict):
        return None, None
    for k in keys:
        v = m.get(k)
        if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v):
            return k, float(v)
    return None, None


# ------------------------------------------------------------------ PROC-1
def proc1_records(pop: dict[str, list[dict]]) -> list[dict]:
    out = []
    for hid, lab in FROZEN1["labels"].items():
        if lab.get("p_success_null") is None or hid not in pop:
            continue
        f = first(pop[hid], HO_SEGS)
        if f is None:
            continue
        last = latest(pop[hid], HO_SEGS)
        out.append({"id": hid, "post_hoc": lab["post_hoc"] in ("yes", "selection"), "p0": float(lab["p_success_null"]),
                    "t": f["_ts"], "success": _verdict(last["verdict"]) == "supports"})
    return sorted(out, key=lambda x: (x["t"], x["id"]))


def proc1_sample(recs: list[dict], n_ph: int) -> list[dict]:
    ph = [r for r in recs if r["post_hoc"]]
    if len(ph) < n_ph:
        return []
    cut = ph[n_ph - 1]["t"]
    return ph[:n_ph] + [r for r in recs if not r["post_hoc"] and r["t"] <= cut]


def proc1_decide(xs: list[dict]) -> dict:
    ph = [r for r in xs if r["post_hoc"]]
    pre = [r for r in xs if not r["post_hoc"]]
    a, b = sum(r["success"] for r in ph), sum(not r["success"] for r in ph)
    c, d = sum(r["success"] for r in pre), sum(not r["success"] for r in pre)
    p_less = float(stats.fisher_exact([[a, b], [c, d]], alternative="less")[1]) if (a + b) and (c + d) else float("nan")
    p_greater = float(stats.fisher_exact([[a, b], [c, d]], alternative="greater")[1]) if (a + b) and (c + d) else float("nan")
    r_ph = a / (a + b) if (a + b) else float("nan")
    r_pre = c / (c + d) if (c + d) else float("nan")
    est = r_ph - r_pre
    p0 = float(np.mean([r["p0"] for r in ph])) if ph else float("nan")
    binom = stats.binomtest(a, a + b, p0, alternative="greater").pvalue if ph else float("nan")
    return {"verdict": C.seg_verdict(est, p_less, p_greater, -1), "post_hoc": {"n": a + b, "success": a, "rate": r_ph},
            "pre_registered": {"n": c + d, "success": c, "rate": r_pre}, "diff": est, "fisher_p_less": p_less,
            "fisher_p_greater": p_greater, "information": {"mean_p_success_null_post_hoc": p0, "binom_p_post_hoc_gt_null": float(binom)}}


# ------------------------------------------------------------------ PROC-2
def registry_offsets(root: Path | None = None) -> dict[str, int]:
    """id -> byte offset of its key line in research/hypotheses.yaml (the file is append-only)."""
    raw = ((root or C.ROOT) / REGISTRY).read_bytes()
    out: dict[str, int] = {}
    for m in re.finditer(rb"^  ([A-Za-z][A-Za-z0-9_.+-]*):[ \t]*\r?$", raw, flags=re.MULTILINE):
        out.setdefault(m.group(1).decode("utf-8"), m.start())
    return out


def check_prefix(root: Path | None = None) -> None:
    got = C.file_sha((root or C.ROOT) / REGISTRY, OFFSET_META2)
    if got != PREFIX_SHA_META2:
        C.refuse("H-PROC-2", f"research/hypotheses.yaml is no longer an append-only extension of its cf785f2 version ({got})")


def proc2_records(pop: dict[str, list[dict]], offsets: dict[str, int], codes: dict[str, dict], resolver) -> list[dict]:
    """Resolved effect ids registered after META2: id, prior, y_strict (all rows), resolution time."""
    out = []
    for hid, rs in pop.items():
        if not hid.startswith("H-") or offsets.get(hid, -1) < OFFSET_META2 or hid not in codes:
            continue
        cd = codes[hid]
        prior = cd.get("prior")
        if cd.get("claim_type") != "effect" or cd.get("target") == "descriptive" or prior is None or not np.isfinite(prior):
            continue
        t_res = None
        for k in range(1, len(rs) + 1):
            y = resolver(rs[:k])
            if y is not None:
                t_res = rs[k - 1]["_ts"]
                break
        if t_res is None:
            continue
        y = resolver(rs)
        if y is None:
            continue
        out.append({"id": hid, "prior": float(prior), "y": int(y), "t": t_res})
    return sorted(out, key=lambda x: (x["t"], x["id"]))


def meta_resolver(rs: list[dict]):
    """META's y_strict for one id's rows (None while undefined)."""
    from ai_trader.research.meta2.common import resolve

    df = resolve([{k: v for k, v in r.items() if k != "_ts"} for r in rs])
    if df.empty:
        return None
    y = df.iloc[0]["y_strict"]
    return None if y is None or (isinstance(y, float) and not np.isfinite(y)) else int(y)


def meta_codes(ids: list[str]) -> dict[str, dict]:
    from ai_trader.research.meta2.common import code_ids, meta

    reg, _block, order = meta().load_registry()
    ids = [h for h in ids if h in reg]
    if not ids:
        return {}
    df = code_ids(ids, reg, order)
    return {r["id"]: {"claim_type": r["claim_type"], "target": r["target"], "prior": None if r.get("prior") is None else float(r["prior"])}
            for r in df.to_dict("records")}


def proc2_decide(xs: list[dict]) -> dict:
    p = np.array([x["prior"] for x in xs])
    s = int(sum(x["y"] for x in xs))
    pmf = C.poisson_binomial_pmf(np.clip(p / 2, 0, 1))
    p_lower = float(pmf[: s + 1].sum())
    p_upper = float(pmf[s:].sum())
    est = s - 0.5 * float(p.sum())
    info = {}
    if len({x["y"] for x in xs}) > 1:
        from sklearn.metrics import roc_auc_score

        info["auc_prior"] = float(roc_auc_score([x["y"] for x in xs], p))
    return {"verdict": C.seg_verdict(est, p_lower, p_upper, -1), "n": len(xs), "S": s, "sum_prior": float(p.sum()),
            "half_sum_prior": 0.5 * float(p.sum()), "ratio_S_to_sum_prior": s / float(p.sum()) if p.sum() > 0 else float("nan"),
            "p_lower": p_lower, "p_upper": p_upper, "information": info}


# ------------------------------------------------------------------ PROC-3
def effect_ratio(is_row: dict, ho_row: dict) -> tuple[float | None, str | None]:
    mi, mh = is_row.get("metrics") or {}, ho_row.get("metrics") or {}
    for k in EFFECT_KEYS:
        _, a = _fnum(mi, (k,))
        _, b = _fnum(mh, (k,))
        if a is not None and b is not None and a != 0:
            return float(np.clip(math.copysign(1, a) * b / abs(a), -3, 3)), k
    for tk in T_KEYS:
        _, ta = _fnum(mi, (tk,))
        _, tb = _fnum(mh, (tk,))
        if ta is None or tb is None:
            continue
        for nk in N_KEYS:
            _, na = _fnum(mi, (nk,))
            _, nb = _fnum(mh, (nk,))
            if na and nb and na > 0 and nb > 0 and ta != 0:
                a, b = ta / math.sqrt(na), tb / math.sqrt(nb)
                return float(np.clip(math.copysign(1, a) * b / abs(a), -3, 3)), f"{tk}/sqrt({nk})"
    return None, None


def proc3_records(pop: dict[str, list[dict]]) -> list[dict]:
    out = []
    for hid, rs in pop.items():
        li, lh, fh = latest(rs, IS_SEGS), latest(rs, HO_SEGS), first(rs, HO_SEGS)
        if li is None or lh is None or _verdict(li["verdict"]) != "supports":
            continue
        ratio, key = effect_ratio(li, lh)
        if ratio is None:
            continue
        out.append({"id": hid, "ratio": ratio, "key": key, "t": fh["_ts"]})
    return sorted(out, key=lambda x: (x["t"], x["id"]))


def boot_mean_test(x, null: float, seed: int = SEED, B: int = B_BOOT) -> dict:
    x = np.asarray(x, float)
    m = float(x.mean())
    rng = np.random.default_rng(seed)
    draws = np.array([x[rng.integers(0, len(x), len(x))].mean() for _ in range(B)])
    cen = draws - m + null
    return {"mean": m, "p_lt": float((1 + np.sum(cen <= m)) / (B + 1)), "p_gt": float((1 + np.sum(cen >= m)) / (B + 1)),
            "ci90": [float(np.percentile(draws, 5)), float(np.percentile(draws, 95))]}


def proc3_decide(xs: list[dict]) -> dict:
    r = [x["ratio"] for x in xs]
    bt = boot_mean_test(r, 0.5)
    sign = stats.binomtest(sum(v < 0.5 for v in r), len(r), 0.5, alternative="greater").pvalue
    return {"verdict": C.seg_verdict(bt["mean"] - 0.5, bt["p_lt"], bt["p_gt"], -1), "n": len(r), **bt,
            "information": {"sign_test_p_below_half": float(sign), "keys": {k: sum(x["key"] == k for x in xs) for k in sorted({x["key"] for x in xs})}}}


# ------------------------------------------------------------------ PROC-4
def parse_mde(text) -> tuple[float | None, float | None]:
    """(MDE_IS, MDE_HO) from a registry `mde` text. For each tag (IS, HO), at its FIRST occurrence as a word: (1) if the tag is
    followed by optional spaces, ':' or '=' and then a number within 15 non-digit characters, that number; else (2) the
    nearest number before the tag with only non-digit, non-';' characters (at most 15) between them; else (3) the nearest
    number after the tag within 15 non-digit characters. Non-positive or missing values -> None."""
    if not isinstance(text, str):
        return None, None
    out = []
    for tag in ("IS", "HO"):
        m = re.search(r"\b" + tag + r"\b", text)
        v = None
        if m:
            after, before = text[m.end():], text[: m.start()]
            a = re.match(r"\s*[:=]" + _GAP + _NUM, after)
            b = re.search(_NUM + r"[^\d\n;]{0,15}$", before)
            c = re.match(_GAP + _NUM, after)
            g = a or b or c
            v = float(g.group(1)) if g else None
        out.append(v if v is not None and v > 0 else None)
    return out[0], out[1]


def proc4_records(pop: dict[str, list[dict]], registry: dict) -> list[dict]:
    out = []
    for hid, rs in pop.items():
        e = registry.get(hid) or {}
        mi, mh = parse_mde(e.get("mde"))
        li, lh, fh = latest(rs, IS_SEGS), latest(rs, HO_SEGS), first(rs, HO_SEGS)
        if mi is None or mh is None or li is None or lh is None:
            continue
        _, t = _fnum(li.get("metrics") or {}, T_KEYS)
        v = _verdict(lh["verdict"])
        if t is None or t == 0 or v is None:
            continue
        ratio = (mh / mi) * 2.49 / abs(t)
        out.append({"id": hid, "ratio": ratio, "low_power": ratio >= 2, "inconclusive": v == "inconclusive", "t": fh["_ts"]})
    return sorted(out, key=lambda x: (x["t"], x["id"]))


def proc4_decide(xs: list[dict], all_parsed: list[dict]) -> dict:
    k, n = sum(x["inconclusive"] for x in xs), len(xs)
    pg = stats.binomtest(k, n, 0.8, alternative="greater").pvalue
    pl_ = stats.binomtest(k, n, 0.8, alternative="less").pvalue
    info = {}
    if len(all_parsed) >= 10 and len({x["inconclusive"] for x in all_parsed}) > 1:
        import statsmodels.api as sm

        X = sm.add_constant(np.log([x["ratio"] for x in all_parsed]))
        try:
            fit = sm.Logit(np.array([int(x["inconclusive"]) for x in all_parsed]), X).fit(disp=0)
            info["logit_slope_ln_ratio"] = float(fit.params[1])
            info["logit_slope_p_gt"] = float(stats.norm.sf(fit.params[1] / fit.bse[1]))
        except Exception as e:  # noqa: BLE001
            info["logit_error"] = repr(e)
    return {"verdict": C.seg_verdict(k / n - 0.8 if n else float("nan"), float(pg), float(pl_), +1), "n": n, "inconclusive": k,
            "share": k / n if n else float("nan"), "p_gt": float(pg), "p_lt": float(pl_), "information": info}


# ------------------------------------------------------------------ status / read
def _registry() -> dict:
    from ai_trader.research.hypotheses import registry

    return registry()


def status(root: Path | None = None) -> dict:
    """Counts only: population size and per-id sample counts (no verdict, rate or effect is computed)."""
    rows = load_rows(root)
    pop = population(rows)
    p1 = proc1_records(pop)
    offs = registry_offsets(root)
    p2_cand = [h for h in pop if h.startswith("H-") and offs.get(h, -1) >= OFFSET_META2]
    p3 = [h for h, rs in pop.items() if latest(rs, IS_SEGS) and latest(rs, HO_SEGS)]
    reg = _registry()
    p4 = [h for h in pop if None not in parse_mde((reg.get(h) or {}).get("mde")) and latest(pop[h], HO_SEGS)]
    return {"population": len(pop), "t0": C.T0_PROC.isoformat(),
            "H-PROC-1": {"post_hoc_resolved": sum(r["post_hoc"] for r in p1), "pre_registered_resolved": sum(not r["post_hoc"] for r in p1)},
            "H-PROC-2": {"post_meta2_ids_with_rows": len(p2_cand), "note": "upper bound; effect coding and resolution at the read"},
            "H-PROC-3": {"ids_with_is_and_ho_rows": len(p3), "note": "upper bound; IS-supports filter at the read"},
            "H-PROC-4": {"ids_with_parsed_mde_and_ho_row": len(p4), "note": "upper bound; low-power filter at the read"},
            "need": {h: C.N[h] for h in IDS}}


def pins_now(root: Path | None = None) -> dict[str, str]:
    return {k: C.file_sha((root or C.ROOT) / k) for k in PINS}


def read(hid: str, today: date | None = None, root: Path | None = None, record: bool = False) -> dict:
    if hid not in IDS:
        raise KeyError(hid)
    today = C.today_utc(today)
    rows = load_rows(root)
    pop = population(rows)
    if hid == "H-PROC-1":
        recs = proc1_records(pop)
        have = {"post_hoc_resolved": sum(r["post_hoc"] for r in recs), "pre_registered_resolved": sum(not r["post_hoc"] for r in recs)}
        n = C.count_gate(hid, have, today)
        xs = proc1_sample(recs, n["post_hoc_resolved"])
        out = proc1_decide(xs)
    elif hid == "H-PROC-2":
        ub = sum(1 for h in pop if h.startswith("H-"))
        if ub < C.N[hid]["resolved"] and today < C.BACKSTOP[hid]:
            C.refuse(hid, f"{ub} ids with rows since T0 < {C.N[hid]['resolved']} (backstop {C.BACKSTOP[hid]})")
        check_prefix(root)
        C.check_pins(hid, pins_now(root), PINS)
        offs = registry_offsets(root)
        cand = [h for h in pop if h.startswith("H-") and offs.get(h, -1) >= OFFSET_META2]
        if len(cand) < C.N[hid]["resolved"] and today < C.BACKSTOP[hid]:
            C.refuse(hid, f"{len(cand)} candidate ids with rows < {C.N[hid]['resolved']} (backstop {C.BACKSTOP[hid]})")
        recs = proc2_records(pop, offs, meta_codes(cand), meta_resolver)
        n = C.count_gate(hid, {"resolved": len(recs)}, today)
        out = proc2_decide(recs[: n["resolved"]])
    elif hid == "H-PROC-3":
        recs = proc3_records(pop)
        n = C.count_gate(hid, {"ids": len(recs)}, today)
        out = proc3_decide(recs[: n["ids"]])
    else:
        recs = proc4_records(pop, _registry())
        low = [r for r in recs if r["low_power"]]
        n = C.count_gate(hid, {"low_power_ids": len(low)}, today)
        xs = low[: n["low_power_ids"]]
        cut = xs[-1]["t"]
        out = proc4_decide(xs, [r for r in recs if r["t"] <= cut])
    res = {"id": hid, "n": n, "backstop_read": n != C.N[hid], **out, "t0": C.T0_PROC, "info": C.ledger_n("PROC")}
    C.write_json(f"{hid.lower().replace('-', '_')}_read.json", res)
    if record:
        from ai_trader.research.hypotheses import record as rec

        m = {k: v for k, v in out.items() if k not in ("verdict", "information") and not isinstance(v, (list, dict))}
        rec(hid, "clean_holdout", out["verdict"], {**m, "backstop_read": res["backstop_read"], "tier3a": False},
            note=f"{hid}: process claim (PROCESS family; not a market trial); sample = ids whose first results row is at or after {C.T0_PROC.isoformat()}",
            data=f"data/research/deskcal/{hid.lower().replace('-', '_')}_read.json")
    return res


def main(argv: list[str]) -> int:
    cmd = argv[1] if len(argv) > 1 else "status"
    if cmd == "status":
        print(json.dumps(status(), indent=1, default=str))
    elif cmd == "read" and len(argv) > 2:
        print(json.dumps(C.jsonable(read(argv[2], record="--record" in argv)), indent=1, default=str))
    else:
        print(__doc__)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
