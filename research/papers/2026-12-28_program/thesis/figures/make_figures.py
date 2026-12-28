"""Figures 1-10 for the dissertation-format paper on the AI_Trader research programme (2026-11-07 .. 2026-12-28).

Read-only: every input is a file already in the repository (facts tables, result rows, research outputs under
data/research/, the registry's git history). Nothing in data/ or research/ is written. Outputs:

    thesis/figures/figNN_*.pdf                   vector figures (no titles, no source text: captions live in LaTeX)
    thesis/figures/figures_data/figNN_*.csv      exactly what each figure plots
    thesis/figures/figures_data/figNN_*.json     sidecars: sample sizes, exclusions, reconciliations

Run (the forward-odds grid of Figure 9 re-runs the frozen V1CH simulator, ~1 GB peak):

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/ops/governor.py run --mb 1500 --slots light --threads 1 \
        --name figs -- .venv/Scripts/python.exe research/papers/2026-12-28_program/thesis/figures/make_figures.py [fig01 ...]
"""

from __future__ import annotations

import json
import math
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]                                   # repo root
PAPER = HERE.parents[1]                                  # research/papers/2026-12-28_program
TAB = PAPER / "facts" / "tables"
OUTD = HERE / "figures_data"
RESULTS = ROOT / "research" / "hypotheses_results.jsonl"
REGISTRY = "research/hypotheses.yaml"
sys.path.insert(0, str(ROOT / "src"))

CUT = pd.Timestamp("2026-07-01")                         # research.knowledge_cutoff (IS < CUT <= HO)

# ------------------------------------------------------------------------------------------------ style
CM = 1 / 2.54
WIDTH = 15 * CM
INK = "#1a1a1a"          # near-black
BLUE = "#2b5f8e"         # mid-dark (prints as dark grey)
ORANGE = "#c7802a"       # mid-light (prints as mid grey)
GREY = "#8a8a8a"
LGREY = "#d0d0d0"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 9,
    "axes.labelsize": 9,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.5,
    "axes.linewidth": 0.6,
    "axes.grid": True,
    "grid.linewidth": 0.35,
    "grid.color": "#bdbdbd",
    "grid.alpha": 0.6,
    "axes.axisbelow": True,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "lines.linewidth": 1.1,
    "legend.frameon": False,
    "pdf.fonttype": 42,
    "savefig.dpi": 300,
    "figure.constrained_layout.use": True,
    "figure.constrained_layout.w_pad": 0.02,
    "figure.constrained_layout.h_pad": 0.02,
})


def save(fig, name: str) -> None:
    fig.savefig(HERE / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02,
                metadata={"Creator": "make_figures.py", "Producer": "matplotlib", "Author": None, "Title": None})
    plt.close(fig)


def write_json(name: str, obj: dict) -> None:
    (OUTD / f"{name}.json").write_text(json.dumps(obj, indent=1, default=float, ensure_ascii=False), encoding="utf-8")


def thousands(x: float) -> str:
    return f"{int(round(x)):,}"


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float, float]:
    """Same formula as scripts/meta_study.py:wilson (rate, lo, hi)."""
    if n == 0:
        return (math.nan, math.nan, math.nan)
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (p, max(0.0, c - h), min(1.0, c + h))


_ROWS: list[dict] | None = None


def rows() -> list[dict]:
    global _ROWS
    if _ROWS is None:
        _ROWS = [json.loads(x) for x in RESULTS.read_text(encoding="utf-8").splitlines() if x.strip()]
    return _ROWS


def latest_row(hid: str, segment: str) -> tuple[int, dict] | tuple[None, None]:
    """Latest result row (1-based line number, row) for (id, segment): the META resolution rule."""
    best = (None, None)
    for i, r in enumerate(rows(), 1):
        if r.get("id") == hid and r.get("segment") == segment:
            best = (i, r)
    return best


def dig(obj, path: str):
    cur = obj
    for k in path.split("."):
        if not isinstance(cur, dict) or k not in cur:
            return None
        cur = cur[k]
    return cur


# ================================================================================================ Figure 1
def fig01() -> None:
    oc = json.loads((TAB / "overview_counts.json").read_text(encoding="utf-8"))
    vs = pd.read_csv(TAB / "verdicts_by_segment.csv")
    ih = pd.read_csv(TAB / "is_ho_combinations.csv")
    meta = json.loads((ROOT / "data/research/meta/results.json").read_text(encoding="utf-8"))
    meta2 = json.loads((ROOT / "data/research/meta2/results.json").read_text(encoding="utf-8"))
    is_sup = int(vs.loc[(vs.segment == "IS") & vs.verdict.isin(["supports", "supports_3a"]), "latest_per_id_segment"].sum())
    both = int(ih.loc[(ih.is_verdict_latest == "supports") & (ih.ho_verdict_latest == "supports"), "n_ids"].sum())
    both3a = int(ih.loc[(ih.is_verdict_latest == "supports_3a") & (ih.ho_verdict_latest == "supports_3a"), "n_ids"].sum())
    m_n = int(meta["n_S"])
    m_k = int(round(meta["S_rate"][0] * m_n))
    m2_n = int(meta2["n_S_new"])
    m2_k = int(round(meta2["S_new_rate"][0] * m2_n)) if isinstance(meta2["S_new_rate"], list) else int(round(meta2["S_new_rate"] * m2_n))
    stages = [
        ("Registered ids", oc["registry_ids"], None, "full"),
        ("Tested (at least one result row)", oc["tested_ids"], None, "full"),
        ("IS supports (latest row, incl. §3a tier)", is_sup, None, "full"),
        ("IS supports and HO supports", both, None, "full"),
        ("Strict survivors, META sample", m_k, m_n, "sub"),
        ("Strict survivors, META2 new ids", m2_k, m2_n, "sub"),
        ("Surviving book (Book v1c)", 1, None, "full"),
    ]
    df = pd.DataFrame(stages, columns=["stage", "count", "denominator", "kind"])
    df.to_csv(OUTD / "fig01_funnel.csv", index=False)
    write_json("fig01_funnel", {"is_supports_latest_incl_3a": is_sup, "is_and_ho_supports_excl_3a_pairs": both,
                                "is_and_ho_supports_3a_tier_pairs_not_counted": both3a,
                                "meta": {"n_S": m_n, "survivors": m_k, "rate": meta["S_rate"]},
                                "meta2_new": {"n_S_new": m2_n, "survivors": m2_k, "rate": meta2["S_new_rate"]},
                                "sources": ["research/papers/2026-12-28_program/facts/tables/overview_counts.json",
                                            "research/papers/2026-12-28_program/facts/tables/verdicts_by_segment.csv",
                                            "research/papers/2026-12-28_program/facts/tables/is_ho_combinations.csv",
                                            "data/research/meta/results.json", "data/research/meta2/results.json"]})

    fig, ax = plt.subplots(figsize=(WIDTH, 6.2 * CM))
    y = np.arange(len(df))[::-1]
    for yi, (_, r) in zip(y, df.iterrows()):
        sub = r["kind"] == "sub"
        ax.barh(yi, r["count"], height=0.62, color="white" if sub else GREY, edgecolor=INK, linewidth=0.6,
                hatch="////" if sub else None)
        lab = thousands(r["count"])
        if sub:
            lab = f"{thousands(r['count'])} of {thousands(r['denominator'])} ({100 * r['count'] / r['denominator']:.1f} %)"
        ax.text(r["count"] * 1.12, yi, lab, va="center", ha="left", fontsize=8.5)
    ax.set_xscale("log")
    ax.set_xlim(0.8, 2.4e4)
    ax.set_yticks(y)
    ax.set_yticklabels(df["stage"])
    ax.set_xlabel("Number of hypothesis ids (log scale)")
    ax.grid(axis="y", visible=False)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: thousands(v)))
    ax.legend(handles=[Patch(facecolor=GREY, edgecolor=INK, label="Count over the whole registry"),
                       Patch(facecolor="white", edgecolor=INK, hatch="////", label="Survivors within a coded sample (of n)")],
              loc="lower right")
    save(fig, "fig01_funnel")


# ================================================================================================ Figure 2
def registry_first_add() -> pd.Series:
    """First commit (committer date, UTC) in which each top-level registry id line appears."""
    out = subprocess.run(["git", "log", "-p", "--reverse", "--format=COMMIT %h %cI", "--", REGISTRY],
                         cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace", check=True).stdout
    first: dict[str, pd.Timestamp] = {}
    cur = None
    pat = re.compile(r"^\+  ((?:H|D)-[A-Za-z0-9_.\-]+):\s*$")
    for line in out.splitlines():
        if line.startswith("COMMIT "):
            cur = pd.Timestamp(line.split()[2]).tz_convert("UTC")
            continue
        m = pat.match(line.rstrip("\r"))
        if m and m.group(1) not in first:
            first[m.group(1)] = cur
    return pd.Series(first)


def fig02() -> None:
    cur_ids = set(re.findall(r"^  ((?:H|D)-[A-Za-z0-9_.\-]+):\s*$", (ROOT / REGISTRY).read_text(encoding="utf-8"), re.M))
    fa = registry_first_add()
    fa = fa[fa.index.isin(cur_ids)]
    missing = sorted(cur_ids - set(fa.index))
    R = pd.DataFrame([{"ts": r["ts"], "id": r["id"], "verdict": r["verdict"]} for r in rows()])
    R["ts"] = pd.to_datetime(R["ts"], utc=True, format="ISO8601")
    vmap = {"supports": "supports", "supports (3a tier)": "supports", "contradicts": "contradicts", "inconclusive": "inconclusive"}
    R["v"] = R["verdict"].map(vmap).fillna("other label")
    first_res = R.groupby("id")["ts"].min()
    both = first_res.index.intersection(fa.index)
    res_before_reg = int((first_res[both] < fa[both]).sum())
    days = pd.date_range("2026-11-07", "2026-12-28", freq="D", tz="UTC")
    ends = days + pd.Timedelta(days=1)
    tab = pd.DataFrame(index=days.date)
    tab.index.name = "date"
    tab["registered_ids_cum"] = [int((fa < e).sum()) for e in ends]
    tab["result_rows_cum"] = [int((R["ts"] < e).sum()) for e in ends]
    for v in ("supports", "contradicts", "inconclusive", "other label"):
        tab[f"rows_{v.replace(' ', '_')}_cum"] = [int(((R["ts"] < e) & (R["v"] == v)).sum()) for e in ends]
    tab.to_csv(OUTD / "fig02_timeline.csv")
    write_json("fig02_timeline", {
        "registered_ids_now": len(cur_ids), "ids_dated_by_git": int(len(fa)), "ids_without_add_line": missing,
        "ids_in_initial_import_a69a940_2026-11-08": int((fa == fa.min()).sum()),
        "ids_whose_first_result_row_precedes_their_first_registry_commit": res_before_reg,
        "note": "registration dated by the first commit adding the id line to research/hypotheses.yaml (committer date, UTC); "
                "the first registrations predate git (initial import 2026-11-08) and the first result rows are dated 2026-11-07, "
                "so early ids carry the import date; before ~2026-12-20 a pending block often entered git in the same commit "
                "as its results (facts section 4.2 item 1)",
        "result_rows": int(len(R)), "verdict_mapping": "supports + 'supports (3a tier)' -> supports; non-standard labels -> other label",
        "rows_by_verdict": R["v"].value_counts().to_dict(),
        "markers": {"2026-11-27": "D7a: HO verdict requires a one-sided test (sign-only before)",
                    "2026-12-22": "section 3a book-candidate tier (p < 0.15) adopted"}})

    fig, ax = plt.subplots(figsize=(WIDTH, 7.2 * CM))
    x = pd.to_datetime(tab.index)
    me = 7
    ax.plot(x, tab["registered_ids_cum"], color=INK, lw=1.6, ls="-", label="Registered ids")
    ax.plot(x, tab["result_rows_cum"], color=BLUE, lw=1.4, ls="-", marker="o", ms=2.6, markevery=me, label="Result rows, all")
    ax.plot(x, tab["rows_inconclusive_cum"], color=GREY, lw=1.1, ls="--", label="Result rows: inconclusive")
    ax.plot(x, tab["rows_contradicts_cum"], color=ORANGE, lw=1.1, ls="-.", marker="v", ms=2.8, markevery=me,
            label="Result rows: contradicts")
    ax.plot(x, tab["rows_supports_cum"], color=INK, lw=1.0, ls=":", marker="s", ms=2.6, markevery=me,
            label="Result rows: supports")
    for d, lab, ha, yt in (("2026-11-27", "HO one-sided test\nrequired (D7a)", "left", 2700), ("2026-12-22", "§3a tier\nadopted", "right", 3800)):
        ax.axvline(pd.Timestamp(d), color=INK, lw=0.7, ls=(0, (4, 2)))
        dx = pd.Timedelta(hours=10) if ha == "left" else -pd.Timedelta(hours=10)
        ax.text(pd.Timestamp(d) + dx, yt, lab, ha=ha, va="top", fontsize=8)
    ax.set_xlim(x[0], x[-1] + pd.Timedelta(days=0.5))
    ax.set_ylim(0, 4000)
    ax.set_ylabel("Cumulative count")
    ax.set_xlabel("Date (2026, UTC)")
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: thousands(v)))
    ax.xaxis.set_major_locator(matplotlib.dates.WeekdayLocator(byweekday=0))
    ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%d %b"))
    ax.legend(loc="upper left", ncol=1)
    save(fig, "fig02_timeline")


# ================================================================================================ Figure 3
FEATS = [("target", [("direction", "Direction"), ("vol_risk", "Volatility / risk"), ("relative_value", "Relative value"),
                     ("cost_exec", "Cost / execution")]),
         ("persistence", [("persistent", "Persistent"), ("mixed", "Mixed"), ("near_martingale", "Near-martingale")]),
         ("source", [("internal", "Internal"), ("academic", "Academic"), ("external_strategy", "External strategy"),
                     ("practitioner_social", "Practitioner / social")]),
         ("stage", [("measure", "Measure"), ("monetise_standalone", "Monetise, stand-alone"),
                    ("monetise_overlay", "Monetise, overlay on a book")])]
FEAT_LABEL = {"target": "Target", "persistence": "Target persistence", "source": "Idea source", "stage": "Stage"}


def meta_S(df: pd.DataFrame) -> pd.DataFrame:
    """META sample S: effect claims (not descriptive targets) with a strict outcome (scripts/meta_study.py)."""
    return df[(df["claim_type"] == "effect") & (df["target"] != "descriptive") & df["y_strict"].notna()]


def fig03() -> None:
    old = meta_S(pd.read_csv(ROOT / "data/research/meta2/codes_old.csv"))
    new = meta_S(pd.read_csv(ROOT / "research/reports/meta2_2026-12-27_codes_new.csv"))
    allx = pd.concat([old, new])
    tbl = pd.read_csv(TAB / "meta_base_rates.csv")
    recs = []
    for feat, levels in FEATS:
        for lev, lab in levels:
            rec = {"feature": feat, "level": lev, "label": lab}
            for nm, d in (("META", old), ("new", new), ("all", allx)):
                g = d[d[feat] == lev]
                k, n = int(g["y_strict"].sum()), int(len(g))
                r, lo, hi = wilson(k, n)
                rec.update({f"k_{nm}": k, f"n_{nm}": n, f"rate_{nm}": r, f"lo_{nm}": lo, f"hi_{nm}": hi})
            recs.append(rec)
    out = pd.DataFrame(recs)
    # check against the transcribed table (rates in %, one decimal)
    lab2tbl = {"direction": "direction", "vol_risk": "vol / risk", "relative_value": "relative value", "cost_exec": "cost / execution",
               "persistent": "persistent", "mixed": "mixed", "near_martingale": "near-martingale", "internal": "internal",
               "academic": "academic", "external_strategy": "external strategy", "practitioner_social": "practitioner / social",
               "measure": "measure", "monetise_standalone": "monetise, standalone", "monetise_overlay": "monetise, overlay on a book"}
    checks = []
    for _, r in out.iterrows():
        t = tbl[(tbl.feature == r.feature) & (tbl.level == lab2tbl[r.level])]
        if t.empty:
            continue
        t = t.iloc[0]
        for nm, col in (("META", "rate_old"), ("new", "rate_new"), ("all", "rate_all")):
            v = str(t[col])
            if v.endswith("%"):
                checks.append({"level": r.level, "sample": nm, "table_pct": float(v[:-1]), "recomputed_pct": round(100 * r[f"rate_{nm}"], 1),
                               "match": abs(float(v[:-1]) - round(100 * r[f"rate_{nm}"], 1)) < 0.051})
    out.to_csv(OUTD / "fig03_survival.csv", index=False)
    write_json("fig03_survival", {
        "samples": {"META (S_old)": int(len(old)), "new (S_new)": int(len(new)), "all (S_all)": int(len(allx))},
        "survivors": {"META": int(old["y_strict"].sum()), "new": int(new["y_strict"].sum())},
        "interval": "Wilson 95 % (binomial; ignores family clustering)",
        "checks_vs_meta_base_rates_csv": {"n_checked": len(checks), "n_match": int(sum(c["match"] for c in checks)),
                                          "mismatches": [c for c in checks if not c["match"]]},
        "sources": ["data/research/meta2/codes_old.csv", "research/reports/meta2_2026-12-27_codes_new.csv",
                    "research/papers/2026-12-28_program/facts/tables/meta_base_rates.csv"]})

    # layout: one header row per feature, then its levels
    ylab, ypos, yhead = [], [], []
    yy = 0
    rowmap = {}
    for feat, levels in FEATS:
        yhead.append((yy, FEAT_LABEL[feat]))
        yy += 1
        for lev, lab in levels:
            rowmap[(feat, lev)] = yy
            ylab.append(lab)
            ypos.append(yy)
            yy += 1
    fig, ax = plt.subplots(figsize=(WIDTH, 8.6 * CM))
    styles = (("META", -0.22, dict(marker="o", color=INK, mfc=INK, ms=4.2), "META sample (n = 988)"),
              ("new", 0.0, dict(marker="s", color=ORANGE, mfc="white", ms=4.0), "META2 new ids (n = 180)"),
              ("all", 0.22, dict(marker="^", color=BLUE, mfc=BLUE, ms=4.2), "All (n = 1,168)"))
    for _, r in out.iterrows():
        y0 = rowmap[(r.feature, r.level)]
        for nm, off, st, _lab in styles:
            if r[f"n_{nm}"] == 0:
                continue
            x, lo, hi = 100 * r[f"rate_{nm}"], 100 * r[f"lo_{nm}"], 100 * r[f"hi_{nm}"]
            ax.errorbar(x, y0 + off, xerr=[[x - lo], [hi - x]], fmt="none", ecolor=st["color"], elinewidth=0.8, capsize=1.6)
            ax.plot(x, y0 + off, ls="none", mec=st["color"], mew=0.8, **st)
    ax.axvline(100 * old["y_strict"].mean(), color=INK, lw=0.7, ls=":")
    ax.set_yticks(ypos)
    ax.set_yticklabels(ylab)
    for yh, txt in yhead:
        ax.text(-0.01, yh, txt, transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=9, style="italic")
    ax.set_ylim(yy - 0.4, -0.6)
    ax.set_xlim(0, 60)
    ax.set_xlabel("Strict survival rate (%), Wilson 95 % interval")
    ax.grid(axis="y", visible=False)
    ax.legend(handles=[Line2D([], [], ls="none", mec=st["color"], mew=0.8, label=lab, **st) for _, _, st, lab in styles] +
              [Line2D([], [], color=INK, lw=0.7, ls=":", label="Overall rate, META sample (10.5 %)")],
              loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2, columnspacing=1.5)
    save(fig, "fig03_survival")


# ================================================================================================ Figure 4
def reliability(df: pd.DataFrame, bins: list[float], clip: tuple[float, float]) -> pd.DataFrame:
    d = df[df["y_strict"].notna() & df["prior"].notna()]
    p = d["prior"].astype(float).clip(*clip).to_numpy()
    y = d["y_strict"].to_numpy(int)
    out = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        mk = (p >= lo) & (p < hi)
        if mk.sum():
            k, n = int(y[mk].sum()), int(mk.sum())
            r, a, b = wilson(k, n)
            out.append({"bin": f"[{lo:.2f},{min(hi, 1):.2f})", "n": n, "k": k, "mean_prior": float(p[mk].mean()),
                        "hit_rate": r, "lo95": a, "hi95": b})
    return pd.DataFrame(out)


def fig04() -> None:
    meta_codes = meta_S(pd.read_csv(ROOT / "research/reports/meta_2026-12-26_codes.csv"))
    new_codes = meta_S(pd.read_csv(ROOT / "research/reports/meta2_2026-12-27_codes_new.csv"))
    m = reliability(meta_codes, [0, 0.2, 0.3, 0.4, 0.5, 0.6, 1.0001], (0.01, 0.99))
    n2 = reliability(new_codes, [0.0, 0.05, 0.10, 0.20, 0.30, 1.0001], (0.005, 0.995))
    mr = json.loads((ROOT / "data/research/meta/results.json").read_text(encoding="utf-8"))["prior_S"]
    m2r = json.loads((ROOT / "data/research/meta2/results.json").read_text(encoding="utf-8"))["D7"]
    chk_m = max(max(abs(a["mean_prior"] - b), abs(a["hit_rate"] - c)) for a, b, c in
                zip(m.to_dict("records"), [x["mean_prior"] for x in mr["reliability"]], [x["rate"] for x in mr["reliability"]]))
    chk_2 = max(max(abs(a["mean_prior"] - b), abs(a["hit_rate"] - c)) for a, b, c in
                zip(n2.to_dict("records"), [x["mean_prior"] for x in m2r["reliability"]], [x["rate"][0] for x in m2r["reliability"]]))
    pd.concat([m.assign(sample="META"), n2.assign(sample="META2 new ids")]).to_csv(OUTD / "fig04_calibration.csv", index=False)
    write_json("fig04_calibration", {
        "META": {"n": int(len(meta_codes)), "mean_prior": mr["mean_prior"], "hit_rate": mr["rate"], "auc": [mr["auc"], mr["auc_lo"], mr["auc_hi"]],
                 "max_abs_diff_vs_results_json": chk_m, "bins": "[0,.2,.3,.4,.5,.6,1]", "prior_clip": [0.01, 0.99]},
        "META2_new": {"n": int(len(new_codes)), "mean_prior": m2r["mean_prior"], "hit_rate": m2r["rate"], "auc": [m2r["auc"], m2r["auc_lo"], m2r["auc_hi"]],
                      "classification": m2r["classification"], "max_abs_diff_vs_results_json": chk_2,
                      "bins": "[0,.05,.10,.20,.30,1]", "prior_clip": [0.005, 0.995]},
        "outcome": "Y_strict (IS supports and HO supports, or the section 3a tier with HO not contradicting)",
        "sources": ["research/reports/meta_2026-12-26_codes.csv", "research/reports/meta2_2026-12-27_codes_new.csv",
                    "data/research/meta/results.json (prior_S)", "data/research/meta2/results.json (D7)"]})

    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 7.2 * CM))
    for ax, d, st, lab, info, lim in ((axes[0], m, dict(marker="o", color=INK, mfc=INK), "META sample", mr, 0.75),
                                      (axes[1], n2, dict(marker="s", color=ORANGE, mfc="white"), "META2 new ids", m2r, 0.5)):
        ax.plot([0, 0.8], [0, 0.8], color=GREY, lw=0.8, ls="--")
        ax.errorbar(d["mean_prior"], d["hit_rate"], yerr=[d["hit_rate"] - d["lo95"], d["hi95"] - d["hit_rate"]], fmt="none",
                    ecolor=st["color"], elinewidth=0.8, capsize=1.8)
        ax.plot(d["mean_prior"], d["hit_rate"], ls="-", lw=0.7, ms=4.2, mec=st["color"], mew=0.8, **st)
        for _, r in d.iterrows():
            ax.annotate(f"{r['n']}", (r["mean_prior"], r["hi95"]), xytext=(0, 2), textcoords="offset points", fontsize=7.5,
                        ha="center", va="bottom")
        ax.plot(info["mean_prior"], info["rate"], marker="D", ms=4.5, color=INK, mfc=LGREY, ls="none", mew=0.8)
        ax.set_xlim(0, lim)
        ax.set_ylim(0, lim)
        ax.set_aspect("equal")
        ax.set_xlabel("Mean registered prior in bin")
        ax.text(0.03, 0.97, f"({'a' if ax is axes[0] else 'b'}) {lab}, n = {thousands(info['n'])}", transform=ax.transAxes,
                ha="left", va="top", fontsize=8.5)
    axes[0].set_ylabel("Strict survival rate in bin")
    axes[0].legend(handles=[Line2D([], [], color=GREY, lw=0.8, ls="--", label="Perfect calibration (45°)"),
                            Line2D([], [], marker="D", ms=4.5, color=INK, mfc=LGREY, ls="none", label="Sample mean prior vs rate")],
                   loc="upper left", bbox_to_anchor=(0.0, 0.9))
    save(fig, "fig04_calibration")


# ================================================================================================ Figure 5
GROUPS = {"trend_xs": "Trend, books, cross-section", "options_vol_carry": "Options, volatility, carry",
          "intake_tail_mm_rv": "Intake, tails, MM, RV, other"}
TRX = re.compile(r"(?:(?<=[\s(;,/])|^)(?:HAC |NW |DK lag\d+ |HO |IS |DM |week-clustered |clustered |paired |diff )?([tz])\s*[=:]?\s*"
                 r"([+\-]?\d+(?:\.\d+)?)(?![\d.]*\s*(?:bp|%))")
ROW_KEYS = ("t", "nw_t", "hac_t", "z", "stats.nw_t", "stats.t", "daily.t", "test.t")


def parse_stat(*txts) -> tuple[float | None, str | None]:
    for t in txts:
        if not isinstance(t, str):
            continue
        m = TRX.search(t.replace("−", "-"))
        if m:
            return float(m.group(2)), f"{m.group(1)} (table text)"
    return None, None


def row_stat(cited: str, segment: str) -> tuple[float | None, str | None]:
    if not isinstance(cited, str):
        return None, None
    nums = []
    for a, b in re.findall(r"L(\d+)(?:\s*-\s*L?(\d+))?", cited):
        nums += list(range(int(a), int(b) + 1)) if b else [int(a)]
    R = rows()
    for n in nums:
        if 1 <= n <= len(R) and R[n - 1].get("segment") == segment:
            m = R[n - 1].get("metrics") or {}
            for k in ROW_KEYS:
                v = dig(m, k)
                if isinstance(v, (int, float)) and not isinstance(v, bool) and np.isfinite(v):
                    return float(v), f"{k} (row L{n})"
    return None, None


def fig05() -> None:
    df = pd.concat([pd.read_csv(TAB / f"primary_hypotheses_{g}.csv").assign(group=g) for g in GROUPS], ignore_index=True)
    recs = []
    for _, r in df.iterrows():
        ti, si = parse_stat(r.get("is_stat"), r.get("is_estimate"))
        if ti is None:
            ti, si = row_stat(r.get("rows"), "llm_in_sample")
        th, sh = parse_stat(r.get("ho_stat"), r.get("ho_estimate"))
        if th is None:
            th, sh = row_stat(r.get("rows"), "clean_holdout")
        recs.append({"programme": r["programme"], "id": r["id"], "group": r["group"], "is_verdict": r["is_verdict"],
                     "ho_verdict": r["ho_verdict"], "t_is": ti, "t_is_source": si, "t_ho": th, "t_ho_source": sh})
    allr = pd.DataFrame(recs)
    pl = allr.dropna(subset=["t_is", "t_ho"]).copy()
    pl.to_csv(OUTD / "fig05_is_ho.csv", index=False)
    q = {"IS>0, HO>0": int(((pl.t_is > 0) & (pl.t_ho > 0)).sum()), "IS<0, HO>0": int(((pl.t_is < 0) & (pl.t_ho > 0)).sum()),
         "IS<0, HO<0": int(((pl.t_is < 0) & (pl.t_ho < 0)).sum()), "IS>0, HO<0": int(((pl.t_is > 0) & (pl.t_ho < 0)).sum()),
         "on an axis (t = 0)": int(((pl.t_is == 0) | (pl.t_ho == 0)).sum())}
    big_is = pl[pl.t_is.abs() > 1.645]
    write_json("fig05_is_ho", {
        "primary_table_rows": int(len(allr)), "plotted": int(len(pl)), "dropped_no_comparable_statistic": int(len(allr) - len(pl)),
        "dropped_missing_IS": int(allr.t_is.isna().sum()), "dropped_missing_HO": int(allr.t_ho.isna().sum()),
        "plotted_by_group": pl.group.map(GROUPS).value_counts().to_dict(), "quadrants": q,
        "sign_agreement_share": (q["IS>0, HO>0"] + q["IS<0, HO<0"]) / max(len(pl), 1),
        "spearman_rho_t_is_t_ho": float(pl[["t_is", "t_ho"]].corr(method="spearman").iloc[0, 1]),
        "share_HO_same_sign_given_abs_t_IS_gt_1.645": float((np.sign(big_is.t_is) == np.sign(big_is.t_ho)).mean()) if len(big_is) else None,
        "n_abs_t_IS_gt_1.645": int(len(big_is)),
        "median_abs_t": {"IS": float(pl.t_is.abs().median()), "HO": float(pl.t_ho.abs().median())},
        "statistic": "first t (or z) statistic reported for the id in the facts table text (is_stat, then is_estimate; ho_stat, then "
                     "ho_estimate); if none, the first of " + ", ".join(ROW_KEYS) + " in the cited result row of that segment. "
                     "Signs as reported (a negative t can be the hypothesised direction).",
        "sources": [f"research/papers/2026-12-28_program/facts/tables/primary_hypotheses_{g}.csv" for g in GROUPS] +
                   ["research/hypotheses_results.jsonl (cited rows)"]})

    fig, ax = plt.subplots(figsize=(WIDTH, 9.0 * CM))
    st = {"trend_xs": dict(marker="o", color=INK, mfc=INK), "options_vol_carry": dict(marker="s", color=ORANGE, mfc="white"),
          "intake_tail_mm_rv": dict(marker="^", color=BLUE, mfc=BLUE)}
    lim = 500
    ax.axhline(0, color=INK, lw=0.6)
    ax.axvline(0, color=INK, lw=0.6)
    for v in (-1.645, 1.645):
        ax.axhline(v, color=GREY, lw=0.5, ls=":")
        ax.axvline(v, color=GREY, lw=0.5, ls=":")
    ax.plot([-lim, lim], [-lim, lim], color=GREY, lw=0.8, ls="--")
    for g, s in st.items():
        d = pl[pl.group == g]
        ax.plot(d.t_is, d.t_ho, ls="none", ms=3.6, mew=0.7, mec=s["color"], alpha=0.9,
                label=f"{GROUPS[g]} (n = {len(d)})", **s)
    ax.set_xscale("symlog", linthresh=2, linscale=1.0)
    ax.set_yscale("symlog", linthresh=2, linscale=1.0)
    ticks = [-100, -10, -2, 0, 2, 10, 100]
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels([f"{t:g}".replace("-", "−") for t in ticks])
    ax.set_yticklabels([f"{t:g}".replace("-", "−") for t in ticks])
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_xlabel("In-sample statistic $t_{\\mathrm{IS}}$ (symmetric log scale)")
    ax.set_ylabel("Holdout statistic $t_{\\mathrm{HO}}$ (symmetric log scale)")
    for (xq, yq, key, ha, va) in ((0.75, 0.98, "IS>0, HO>0", "center", "top"), (0.25, 0.98, "IS<0, HO>0", "center", "top"),
                                  (0.25, 0.02, "IS<0, HO<0", "center", "bottom"), (0.75, 0.02, "IS>0, HO<0", "center", "bottom")):
        ax.text(xq, yq, f"n = {q[key]}", transform=ax.transAxes, ha=ha, va=va, fontsize=8.5,
                bbox=dict(facecolor="white", edgecolor="none", pad=1.0))
    h, _ = ax.get_legend_handles_labels()
    h += [Line2D([], [], color=GREY, lw=0.8, ls="--", label=r"$t_{\mathrm{HO}} = t_{\mathrm{IS}}$"),
          Line2D([], [], color=GREY, lw=0.5, ls=":", label="$|t| = 1.645$")]
    ax.legend(handles=h, loc="center left", bbox_to_anchor=(1.03, 0.5), handletextpad=0.3)
    ax.set_aspect("equal")
    save(fig, "fig05_is_ho")


# ================================================================================================ Figure 6
def nw_t(x: np.ndarray, lag: int = 10) -> float:
    """Same estimator as ai_trader.research.bookx.book.nw_t (Bartlett weights, lag 10)."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = len(x)
    e = x - x.mean()
    v = e @ e / n
    for k in range(1, min(lag, n - 1) + 1):
        v += 2 * (1 - k / (lag + 1)) * (e[k:] @ e[:-k]) / n
    return float(x.mean() / math.sqrt(v / n))


def sharpe(x: np.ndarray) -> float:
    x = np.asarray(x, float)
    return float(x.mean() / x.std(ddof=1) * math.sqrt(365))


def fig06() -> None:
    bk = pd.read_parquet(ROOT / "data/research/bookv1/book_daily_v1c.parquet")
    vb = pd.read_parquet(ROOT / "data/research/bookv1/book_daily_v1b.parquet").loc[bk.index]
    r = bk["v1c"].astype(float)
    cc, cf = vb["contrib_CRYPTO"].astype(float), vb["contrib_FUT"].astype(float)
    recon_sum = float((r - (cc + cf)).abs().max())
    recon_v1b = float((r - (vb["book"] - vb["contrib_CARRY"])).abs().max())
    IS, HO = r.loc[:CUT - pd.Timedelta(days=1)], r.loc[CUT:]
    stats = {"IS": {"start": str(IS.index[0].date()), "end": str(IS.index[-1].date()), "days": int(len(IS)),
                    "sharpe": sharpe(IS), "nw_t_lag10": nw_t(IS.to_numpy()), "target": 1.3958},
             "HO": {"start": str(HO.index[0].date()), "end": str(HO.index[-1].date()), "days": int(len(HO)),
                    "sharpe": sharpe(HO), "nw_t_lag10": nw_t(HO.to_numpy()), "target": 1.4274}}
    bt = json.loads((ROOT / "data/research/bookv1/v1c_backtest.json").read_text(encoding="utf-8"))["variants"]["v1c"]
    for s in ("IS", "HO"):
        stats[s]["v1c_backtest_json_sharpe"] = bt[s]["sharpe"]
        stats[s]["v1c_backtest_json_nw_t"] = bt[s]["nw_t"]
        stats[s]["abs_diff_vs_json"] = abs(stats[s]["sharpe"] - bt[s]["sharpe"])
        stats[s]["matches_target_4dp"] = round(stats[s]["sharpe"], 4) == stats[s]["target"]
    lr = np.log1p(r)
    fac = np.where(r.abs() > 1e-12, lr / r.where(r.abs() > 1e-12, 1.0), 1.0)   # exact log-linking: sum_k c_k * ln(1+r)/r = ln(1+r)
    lc, lf = cc * fac, cf * fac
    eq = (1 + r).cumprod()
    dd = eq / eq.cummax() - 1
    out = pd.DataFrame({"ret_simple": r, "cum_log_return": lr.cumsum(), "cum_log_contrib_CRYPTO": lc.cumsum(),
                        "cum_log_contrib_FUT": lf.cumsum(), "drawdown": dd, "segment": np.where(r.index < CUT, "IS", "HO")})
    out.index.name = "date"
    out.to_csv(OUTD / "fig06_v1c_equity.csv", float_format="%.8g")
    write_json("fig06_v1c_equity", {
        "reconciliation": stats,
        "max_abs_v1c_minus_(contrib_CRYPTO+contrib_FUT)": recon_sum, "max_abs_v1c_minus_(v1b_book-contrib_CARRY)": recon_v1b,
        "max_drawdown": {"IS": float((lambda e: (e / e.cummax() - 1).min())((1 + IS).cumprod())),
                         "HO": float((lambda e: (e / e.cummax() - 1).min())((1 + HO).cumprod()))},
        "final_cum_log_return": float(lr.sum()), "final_log_contrib": {"CRYPTO": float(lc.sum()), "FUT": float(lf.sum())},
        "definitions": "Sharpe = mean/sd(ddof 1) of daily calendar simple returns x sqrt(365); NW t lag 10 (Bartlett). "
                       "Cumulative log return = sum ln(1+r_t). Cluster log contributions c_k,t x ln(1+r_t)/r_t add up exactly to ln(1+r_t). "
                       "Drawdown from the compounded equity (1+r).cumprod().",
        "sources": ["data/research/bookv1/book_daily_v1c.parquet (column v1c)",
                    "data/research/bookv1/book_daily_v1b.parquet (contrib_CRYPTO, contrib_FUT, contrib_CARRY)",
                    "data/research/bookv1/v1c_backtest.json"]})

    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(WIDTH, 9.0 * CM), sharex=True, gridspec_kw={"height_ratios": [2.6, 1]})
    for a in (ax, ax2):
        a.axvspan(CUT, r.index[-1] + pd.Timedelta(days=3), color=LGREY, alpha=0.55, lw=0)
        a.axvline(CUT, color=INK, lw=0.7, ls=(0, (4, 2)))
    ax.plot(out.index, 100 * out["cum_log_return"], color=INK, lw=1.3, label="Book v1c")
    ax.plot(out.index, 100 * out["cum_log_contrib_CRYPTO"], color=BLUE, lw=1.0, ls="--", label="CRYPTO cluster contribution")
    ax.plot(out.index, 100 * out["cum_log_contrib_FUT"], color=ORANGE, lw=1.0, ls="-.", label="FUT cluster contribution")
    ax.axhline(0, color=INK, lw=0.5)
    ax.set_ylabel("Cumulative log return (%)")
    ax.legend(loc="upper left")
    ax.text(CUT + pd.Timedelta(days=8), 0.12, "HO", transform=ax.get_xaxis_transform(), fontsize=8.5, ha="left", va="bottom")
    ax.text(CUT - pd.Timedelta(days=8), 0.12, "IS", transform=ax.get_xaxis_transform(), fontsize=8.5, ha="right", va="bottom",
            bbox=dict(facecolor="white", edgecolor="none", pad=0.8))
    ax2.fill_between(out.index, 100 * out["drawdown"], 0, color=GREY, lw=0, alpha=0.8, step="mid")
    ax2.plot(out.index, 100 * out["drawdown"], color=INK, lw=0.5)
    ax2.set_ylabel("Drawdown (%)")
    ax2.set_ylim(min(-10, 100 * dd.min() * 1.1), 0.5)
    ax2.set_xlim(r.index[0], r.index[-1] + pd.Timedelta(days=3))
    ax2.set_xlabel("Date")
    save(fig, "fig06_v1c_equity")


# ================================================================================================ Figure 7
def fig07() -> None:
    bj = json.loads((TAB / "book_v1c.json").read_text(encoding="utf-8"))["debiasing"]
    vb = json.loads((ROOT / "data/research/v11u/book.json").read_text(encoding="utf-8"))
    p = vb["debias"]["PIT-LIQ50"]
    s0 = vb["S_off_v1c_IS2021"]
    s1 = vb["S_off_v1cP_IS2022"]
    d_c, d_f6, inter = p["delta_crypto"], p["delta_fut_six"], p["interaction"]
    d_m = p["delta_market"]
    s_d2 = p["S_d2"]
    boot2 = np.load(ROOT / "data/research/v11u/S_d2_boot_primary.npy")
    boot2 = boot2[np.isfinite(boot2)]
    boot1 = np.load(ROOT / "data/research/v1ch/S_d_boot_primary.npy")
    boot1 = boot1[np.isfinite(boot1)]
    q2 = np.percentile(boot2, [10, 90])
    q1 = np.percentile(boot1, [10, 90])
    steps = [("Official v1c\n2021–2026H1\n(with TRB)", s0, "level"),
             ("v1cP from\n2022 (no TRB)", s1 - s0, "delta"),
             ("Coin\nselection\n(V1CH)", -d_c, "delta"),
             ("Futures\nuniverse\n(V11U)", -d_f6, "delta"),
             ("Interaction", -inter, "delta"),
             ("De-biased\n$S_{d2}$ (V11U)", s_d2, "level")]
    levels, bottoms, tops = [], [], []
    cur = 0.0
    for lab, v, kind in steps:
        if kind == "level":
            bottoms.append(0.0)
            tops.append(v)
            cur = v
        else:
            bottoms.append(cur + v if v < 0 else cur)
            tops.append(cur if v < 0 else cur + v)
            cur = cur + v
        levels.append(cur)
    closure = levels[-2] - s_d2
    tab = pd.DataFrame({"step": [s[0].replace("\n", " ") for s in steps], "value": [s[1] for s in steps], "kind": [s[2] for s in steps],
                        "running_level": levels, "bar_bottom": bottoms, "bar_top": tops})
    tab.to_csv(OUTD / "fig07_debias.csv", index=False)
    write_json("fig07_debias", {
        "S_off_v1c_IS2021": s0, "S_off_v1cP_IS2022": s1, "delta_crypto": d_c, "delta_market": d_m, "delta_fut_six_coin_basis": d_f6,
        "interaction": inter, "delta_market_equals_fut_six_plus_interaction": abs(d_m - (d_f6 + inter)) < 1e-9,
        "S_d2": s_d2, "waterfall_closure_error": closure,
        "S_d2_interval80_from_npy": q2.tolist(), "S_d2_interval80_json": bj["V11U"]["S_d2_80pct"],
        "S_d2_boot_n": int(len(boot2)), "V1CH_S_d_interval80_from_npy": q1.tolist(), "V1CH_S_d": bj["V1CH"]["S_d"],
        "BOOKX_honest_floor": 0.40,
        "note": "Delta_market (0.113) already contains the interaction: 0.113 = 0.099 (futures correction on the six-coin basis) + 0.014. "
                "Subtracting 0.28 + 0.113 + 0.014 from 1.38 would double-count the interaction (0.97, not 0.98).",
        "sources": ["data/research/v11u/book.json (S_off_*, debias.PIT-LIQ50)", "data/research/v11u/S_d2_boot_primary.npy",
                    "data/research/v1ch/S_d_boot_primary.npy", "research/papers/2026-12-28_program/facts/tables/book_v1c.json"]})

    fig, ax = plt.subplots(figsize=(WIDTH, 8.0 * CM))
    xs = np.arange(len(steps))
    for i, ((lab, v, kind), b, t) in enumerate(zip(steps, bottoms, tops)):
        if kind == "level":
            ax.bar(i, t - b, bottom=b, width=0.58, color=GREY, edgecolor=INK, lw=0.6)
            ax.text(i, t + 0.03, f"{t:.2f}", ha="center", va="bottom", fontsize=8.5) if i == 0 else None
        else:
            ax.bar(i, t - b, bottom=b, width=0.58, color="white", edgecolor=INK, lw=0.6, hatch="////" if v < 0 else None)
            ax.text(i, t + 0.03, f"{v:+.3f}".replace("-", "−"), ha="center", va="bottom", fontsize=8.5)
        if i < len(steps) - 1:
            ax.plot([i + 0.29, i + 1 - 0.29], [levels[i], levels[i]], color=INK, lw=0.5, ls=":")
    # V1CH interval at the after-coins level, V11U interval + violin at the end
    xe = 2.42
    ax.errorbar(xe, levels[2], yerr=[[levels[2] - q1[0]], [q1[1] - levels[2]]], fmt="none", ecolor=BLUE, elinewidth=1.0, capsize=3)
    ax.plot(xe, levels[2], marker="o", ms=3.5, color=BLUE)
    ax.text(xe + 0.07, 0.66, f"V1CH $S_d$ = {levels[2]:.2f}\n80 %: {q1[0]:.2f}–{q1[1]:.2f}", fontsize=7.8, va="center", ha="left", color=INK)
    last = len(steps) - 1
    vp = ax.violinplot(boot2, positions=[last + 0.62], widths=0.42, showextrema=False)
    for b in vp["bodies"]:
        b.set_facecolor(LGREY)
        b.set_edgecolor(INK)
        b.set_linewidth(0.5)
        b.set_alpha(1)
    ax.errorbar(last, s_d2, yerr=[[s_d2 - q2[0]], [q2[1] - s_d2]], fmt="none", ecolor=INK, elinewidth=1.0, capsize=3)
    ax.text(last, q2[1] + 0.04, f"{s_d2:.2f}\n80 %: {q2[0]:.2f}–{q2[1]:.2f}", ha="center", va="bottom", fontsize=8)
    ax.axhline(0.40, color=ORANGE, lw=1.0, ls="--")
    ax.text(0.42, 0.37, "BOOKX honest walk-forward book, 0.40", fontsize=8, va="top", ha="left")
    ax.set_xticks(xs)
    ax.set_xticklabels([s[0] for s in steps], fontsize=8)
    ax.set_xlim(-0.55, last + 0.95)
    ax.set_ylim(0, 2.0)
    ax.set_ylabel("Annualised Sharpe ratio (IS)")
    ax.grid(axis="x", visible=False)
    save(fig, "fig07_debias")


# ================================================================================================ Figure 8
def pct_below(arr: np.ndarray, v: float) -> float:
    return float(100 * np.mean(arr < v))


def fig08() -> None:
    v1 = np.load(ROOT / "data/research/v1ch/rand.npz")["Y__WF13"]
    bv1 = json.loads((ROOT / "data/research/v1ch/book.json").read_text(encoding="utf-8"))["debias"]
    six = bv1["A_six"]["WF13"]
    liq = bv1["by_rule"]["LIQ6-H|WF13"]["A_rule"]
    bu = np.load(ROOT / "data/research/v11u/book_rand.npz")["BOOT"]
    vu = json.loads((ROOT / "data/research/v11u/book.json").read_text(encoding="utf-8"))
    off_fut = vu["analog_sharpes"]["LIQ6-H|OFFICIAL"]["IS"]
    sleeve = np.load(ROOT / "data/research/v11u/rand.npz")["BOOT"]
    a, b = v1[:, 0], bu[:, 0]
    info = {"panel_a": {"draws": int(len(a)), "family": "V1CH random point-in-time six-coin sets, yearly redraw, FUT = WF-13 (rand.npz Y__WF13, IS column)",
                        "mean": float(a.mean()), "sd": float(a.std(ddof=1)), "p05_p50_p95": np.percentile(a, [5, 50, 95]).tolist(),
                        "official_six_A_six": six, "official_six_pct_below": pct_below(a, six), "official_six_pct_le": float(100 * np.mean(a <= six)),
                        "LIQ6H_rule": liq, "LIQ6H_pct_below": pct_below(a, liq), "report_percentiles": "six 87th, LIQ6-H 20th (v1ch report section 3)"},
            "panel_b": {"draws": int(len(b)), "family": "V11U bootstrap futures universes of official size, book level with LIQ6-H coins (book_rand.npz BOOT, IS column)",
                        "mean": float(b.mean()), "sd": float(b.std(ddof=1)), "official_V11_book": off_fut,
                        "official_pct_below": pct_below(b, off_fut), "report": "70th percentile (v11u report section 4, pct_official_fut 0.704)",
                        "sleeve_level_for_reference": {"mean": float(sleeve[:, 0].mean()), "official_sleeve_IS": 0.566,
                                                       "official_pct_below": pct_below(sleeve[:, 0], 0.566),
                                                       "report": "74th percentile (sleeve level; the 74th quoted in facts section 7)"}},
            "window": "IS 2022-01-01 .. 2026-06-30, analog book through the frozen bookv1.spec.compose",
            "sources": ["data/research/v1ch/rand.npz", "data/research/v1ch/book.json", "data/research/v11u/book_rand.npz",
                        "data/research/v11u/book.json", "data/research/v11u/rand.npz"]}
    write_json("fig08_random_universe", info)
    n = max(len(a), len(b))
    pd.DataFrame({"draw": np.arange(n), "v1ch_six_coin_sets_IS": np.pad(a, (0, n - len(a)), constant_values=np.nan),
                  "v1ch_six_coin_sets_HO": np.pad(v1[:, 1], (0, n - len(a)), constant_values=np.nan),
                  "v11u_boot_universe_book_IS": np.pad(b, (0, n - len(b)), constant_values=np.nan),
                  "v11u_boot_universe_book_HO": np.pad(bu[:, 1], (0, n - len(b)), constant_values=np.nan)}).to_csv(
        OUTD / "fig08_random_universe.csv", index=False, float_format="%.6g")
    pd.DataFrame([{"panel": "a", "marker": "official six coins (analog)", "value": six, "pct_below": pct_below(a, six)},
                  {"panel": "a", "marker": "LIQ6-H rule", "value": liq, "pct_below": pct_below(a, liq)},
                  {"panel": "b", "marker": "official 46-market list (book, LIQ6-H coins)", "value": off_fut, "pct_below": pct_below(b, off_fut)}]).to_csv(
        OUTD / "fig08_random_universe_markers.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 6.5 * CM), sharey=False)
    bins_a = np.linspace(0.2, 1.4, 31)
    bins_b = np.linspace(-0.1, 1.2, 33)
    ca, _, _ = axes[0].hist(a, bins=bins_a, color=LGREY, edgecolor=INK, lw=0.4)
    cb, _, _ = axes[1].hist(b, bins=bins_b, color=LGREY, edgecolor=INK, lw=0.4)
    axes[0].set_ylim(0, ca.max() * 1.32)
    axes[1].set_ylim(0, cb.max() * 1.32)
    for ax, v, lab, ls, col, ha in ((axes[0], six, "Official six coins", "-", INK, "left"), (axes[0], liq, "LIQ6-H rule", "--", BLUE, "right"),
                                    (axes[1], off_fut, "Official list", "-", INK, "left")):
        arr = a if ax is axes[0] else b
        ax.axvline(v, color=col, lw=1.2, ls=ls)
        ax.text(v + (0.015 if ha == "left" else -0.015), 0.975, f"{lab}\n{v:.2f} (P{pct_below(arr, v):.0f})", transform=ax.get_xaxis_transform(),
                ha=ha, va="top", fontsize=7.8)
    axes[0].set_xlabel("(a) Random PIT six-coin sets:\nanalog book Sharpe ratio, IS")
    axes[1].set_xlabel("(b) Bootstrap futures universes:\nanalog book Sharpe ratio, IS")
    axes[0].set_ylabel("Number of draws (of 500)")
    for ax in axes:
        ax.grid(axis="x", visible=False)

    save(fig, "fig08_random_universe")


# ================================================================================================ Figure 9
def fig09() -> None:
    from ai_trader.research.v1ch import common as V
    from ai_trader.research.v1ch import odds as O

    od = json.loads((ROOT / "data/research/v1ch/odds.json").read_text(encoding="utf-8"))
    odu = json.loads((ROOT / "data/research/v11u/odds.json").read_text(encoding="utf-8"))
    bk = pd.read_parquet(ROOT / "data/research/bookv1/book_daily_v1c.parquet")
    o = bk["v1cP"].loc[V.OFF0:CUT - pd.Timedelta(days=1)].fillna(0.0).to_numpy(float)   # = VC.books('v1bP')['v1c'] (base of odds.py)
    sd_d = float(o.std(ddof=1))
    z = (o - o.mean()) / sd_d
    idx = O.path_idx(len(z), V.H_DAYS, O.N_PATHS)
    grid = np.round(np.arange(0.0, 3.001, 0.05), 2)
    recs = []
    for S in grid:
        r = O.rules(O.simulate(z, sd_d, idx, float(S)), V.THR_C)
        recs.append({"true_sharpe": float(S), "P_success": r["P_success"], "P_inconclusive": r["P_inconclusive"],
                     "P_contradicts": r["P_contradicts"], "P_K2": r["P_K2"]})
    g = pd.DataFrame(recs)
    pc = {float(k): v for k, v in od["power_curve_Fc"].items()}
    common = [s for s in g.true_sharpe if round(s, 1) == s and s in pc]
    max_diff = max(abs(float(g.loc[g.true_sharpe == s, "P_success"].iloc[0]) - pc[s]) for s in common)
    scen = []
    for nm, v in odu["scenarios"].items():
        if "S" in v and "Fc" in v:
            scen.append({"scenario": nm, "true_sharpe": v["S"], **{k: v["Fc"][k] for k in ("P_success", "P_inconclusive", "P_contradicts")}})
    scen.append({"scenario": "BOOKX honest walk-forward 0.40 (V1CH odds)", "true_sharpe": 0.40,
                 **{k: od["Fc"]["BOOKX honest walk-forward 0.40"][k] for k in ("P_success", "P_inconclusive", "P_contradicts")}})
    sc = pd.DataFrame(scen)
    g.to_csv(OUTD / "fig09_forward_odds_grid.csv", index=False)
    sc.to_csv(OUTD / "fig09_forward_odds_scenarios.csv", index=False)
    write_json("fig09_forward_odds", {
        "rule": "H-BOOKV1-Fc: success iff Sharpe > 0 and NW t (lag 10) >= 1.04 and |max DD| <= 15.17 %; contradicts iff (Sharpe < 0 and t <= -1.04) "
                "or (DD breach and Sharpe < 0); else inconclusive; 182 book days",
        "simulator": "ai_trader.research.v1ch.odds (path_idx, simulate, rules) unchanged: 20,000 paths x 182 days, stationary bootstrap mean block 20, "
                     "seed 20261227, standardised v1cP IS 2021-01-01..2026-06-30 rescaled to its daily sd; common random numbers across S",
        "sd_daily_recomputed": sd_d, "sd_daily_odds_json": od["sd_daily"],
        "grid_check_vs_odds_json_power_curve_Fc": {"points_compared": len(common), "max_abs_diff_P_success": max_diff},
        "threshold_Fc": V.THR_C, "S_for_P50_json": od["S_for_P50"], "S_for_P80_json": od["S_for_P80"],
        "predictive_V11U": {k: odu["scenarios"]["PREDICTIVE (S ~ S_d2 bootstrap)"]["Fc"][k] for k in ("P_success", "P_inconclusive", "P_contradicts")},
        "predictive_V1CH": {k: od["Fc"]["PREDICTIVE (S ~ S_d bootstrap)"][k] for k in ("P_success", "P_inconclusive", "P_contradicts")},
        "sources": ["data/research/v1ch/odds.json", "data/research/v11u/odds.json", "data/research/bookv1/book_daily_v1c.parquet (v1cP)",
                    "src/ai_trader/research/v1ch/odds.py"]})

    fig, ax = plt.subplots(figsize=(WIDTH, 7.0 * CM))
    ax.plot(g.true_sharpe, g.P_success, color=INK, lw=1.4, ls="-", label="P(success)")
    ax.plot(g.true_sharpe, g.P_inconclusive, color=GREY, lw=1.2, ls="--", label="P(inconclusive)")
    ax.plot(g.true_sharpe, g.P_contradicts, color=ORANGE, lw=1.2, ls="-.", label="P(contradicts)")
    for col, mk, c in (("P_success", "o", INK), ("P_inconclusive", "s", GREY), ("P_contradicts", "v", ORANGE)):
        ax.plot(sc.true_sharpe, sc[col], ls="none", marker=mk, ms=3.2, mfc="white", mec=c, mew=0.8)
    marks = ((0.0, "Zero edge"), (0.40, "BOOKX honest 0.40"), (0.98, "V11U $S_{d2}$ = 0.98"), (1.10, "V1CH $S_d$ = 1.10"),
             (1.38, "Official 1.38"))
    for xv, lab in marks:
        ax.axvline(xv, color=INK, lw=0.6, ls=":")
        ax.text(xv - 0.012, 0.98, lab, transform=ax.get_xaxis_transform(), ha="right", va="top", fontsize=7.6, rotation=90)
    ax.set_xlim(-0.12, 3.0)
    ax.set_ylim(0, 1)
    ax.set_xlabel("True annualised Sharpe ratio of Book v1c over the read window")
    ax.set_ylabel("Probability of the registered verdict")
    ax.legend(handles=[Line2D([], [], color=INK, lw=1.4, label="P(success)"), Line2D([], [], color=GREY, lw=1.2, ls="--", label="P(inconclusive)"),
                       Line2D([], [], color=ORANGE, lw=1.2, ls="-.", label="P(contradicts)"),
                       Line2D([], [], ls="none", marker="o", mfc="white", mec=INK, ms=3.2, label="Registered scenarios")],
              loc="center right", bbox_to_anchor=(1.0, 0.5))
    save(fig, "fig09_forward_odds")


# ================================================================================================ Figure 10
# (label, id, path to delta, path to ci90 or None, kind). Values are read from the LATEST row per (id, segment).
CANDS = [
    ("METALS: metals as 4th cluster", "H-METALS-1", "sharpe_diff.diff", "sharpe_diff.ci90", "walk-forward gated cluster"),
    ("METALS: futures sleeve 50/50 V11/metals", "H-METALS-3", "sharpe_diff.diff", "sharpe_diff.ci90", "walk-forward gated reweight"),
    ("VOLMON: forecast-adjusted crypto normaliser", "H-VOLMON-5", "v1c.diff.diff", "v1c.diff.ci90", "paired book variant"),
    ("VOLMON: constant-risk resizing of coin streams", "H-VOLMON-6", "v1c.diff.diff", "v1c.diff.ci90", "paired book variant"),
    ("VOLMON: HAR-sized V11 stream", "H-VOLMON-9", "v1c.diff.diff", "v1c.diff.ci90", "paired book variant"),
    ("FUNDR: crypto normaliser halved when crowded", "H-FUNDR-7", "v1c.diff.diff", "v1c.diff.ci90", "paired book variant"),
    ("FUNDR: funding delay filter (G1)", "H-FUNDR-9", "v1c.diff.diff", "v1c.diff.ci90", "paired book variant"),
    ("CASCADE: entry delay in flagged states", "H-CASCADE-1", "v1c.diff.diff", "v1c.diff.ci90", "paired book variant"),
    ("CASCADE: tight stops in flagged states", "H-CASCADE-2b", "v1c.diff.diff", "v1c.diff.ci90", "paired book variant"),
    ("CASCADE: half size on new flagged entries", "H-CASCADE-3", "v1c.diff.diff", "v1c.diff.ci90", "paired book variant"),
    ("SQZH: C1 call-spread programme", "H-SQZH-1", "dSR.diff", "dSR.ci90", "walk-forward gated overlay"),
    ("SQZH: C2 conditional call spread", "H-SQZH-2", "dSR.diff", "dSR.ci90", "walk-forward gated overlay"),
    ("SQZH: C3 conditional long straddle", "H-SQZH-3", "dSR.diff", "dSR.ci90", "walk-forward gated overlay"),
    ("SQZH: C4 net-short cap", "H-SQZH-4", "dSR.diff", "dSR.ci90", "walk-forward gated overlay"),
    ("SQZH: C5 squeeze sleeve as 4th cluster", "H-SQZH-5", "dSR.diff", "dSR.ci90", "walk-forward gated cluster"),
    ("SQZH: C6 bad-week cut", "H-SQZH-6", "dSR.diff", "dSR.ci90", "walk-forward gated overlay"),
    ("EXEC-V1C: walk-forward maker execution", "H-EXECV1C-B", "diff", "ci90", "paired book variant"),
    ("OPTW3: trend legs as option spreads", "H-OPTW3-8", "diff.diff", "diff.ci90", "paired book variant"),
    ("OPTW3: weekly BTC put spread (P1)", "H-OPTW3-9", "sharpe.diff", "sharpe.ci90", "static overlay"),
    ("OPTW3: put backspread (P2)", "H-OPTW3-9c", "sharpe.diff", "sharpe.ci90", "static overlay"),
    ("OPTW3: put spread when net long (P3)", "H-OPTW3-9d", "sharpe.diff", "sharpe.ci90", "static overlay"),
    ("OPTW3: BTC covered call", "H-OPTW3-10bk", "wf_delta", None, "walk-forward gated stream"),
    ("STRANGE1: post-settlement re-entry (M2)", "H-STRANGE1-M2", "v1c_wf.delta", None, "walk-forward gated stream"),
    ("STRANGE1: max-pain positioning (M5)", "H-STRANGE1-M5", "v1c_wf.delta", None, "walk-forward gated stream"),
    ("CARRYX: BTC/ETH cash-and-carry", "H-CARRYX-16", "wf_paired_gain.gain", None, "walk-forward gated stream"),
    ("CARRYX: wide hedged alt carry", "H-CARRYX-20", "wf_paired_gain.gain", None, "walk-forward gated stream"),
    ("TRENDX: broad PIT crypto block (analog)", "H-TRENDX-6", "v1c.diff.diff", "v1c.diff.ci90", "paired book variant (daily analog base)"),
]
GATE_SHUT = [("H-OPTW3-4bk", "wf_delta"), ("H-OPTW3-7bk", "wf_delta"), ("H-O6F-BK", "wf.delta"), ("H-SVIX-5", "wf_delta.delta"),
             ("H-STRANGE1-M1", "v1c_wf.delta"), ("H-STRANGE1-M3", "v1c_wf.delta"), ("H-STRANGE1-M4", "v1c_wf.delta"),
             ("H-STRANGE1-M6", "v1c_wf.delta")]
TABLE_ONLY = [  # no Sharpe delta in the result rows; values from tables/backtests_intake_tail_mm_rv.csv (book_delta_sharpe)
    ("INTAKE3: FSKEW-FIN (exploratory)", "H-IN3-08", -0.06, -0.31, "walk-forward gated stream", "FSKEW-FIN"),
    ("CASC-LONG: taker long after cascades", "H-CASCLONG-M1", -0.004, 0.000, "walk-forward gated stream", "CASCLONG S1 M1"),
]


def fig10() -> None:
    recs, shut = [], []
    for lab, hid, path, cip, kind in CANDS:
        rec = {"label": lab, "id": hid, "kind": kind, "base": "Book v1c"}
        for seg, s in (("llm_in_sample", "IS"), ("clean_holdout", "HO")):
            ln, r = latest_row(hid, seg)
            m = (r or {}).get("metrics") or {}
            v = dig(m, path)
            ci = dig(m, cip) if cip else None
            rec[f"d_{s}"] = float(v) if isinstance(v, (int, float)) else np.nan
            rec[f"lo90_{s}"] = float(ci[0]) if isinstance(ci, list) and len(ci) == 2 else np.nan
            rec[f"hi90_{s}"] = float(ci[1]) if isinstance(ci, list) and len(ci) == 2 else np.nan
            rec[f"row_{s}"] = f"L{ln}" if ln else ""
            rec[f"p_le0_{s}"] = dig(m, path.rsplit(".", 1)[0] + ".p_le0") if "." in path else m.get("p_le0")
        recs.append(rec)
    bt = pd.read_csv(TAB / "backtests_intake_tail_mm_rv.csv")
    for lab, hid, di, dh, kind, key in TABLE_ONLY:
        txt = bt.loc[bt.strategy.str.contains(key, regex=False), "book_delta_sharpe"]
        recs.append({"label": lab, "id": hid, "kind": kind, "base": "Book v1c", "d_IS": di, "d_HO": dh, "lo90_IS": np.nan, "hi90_IS": np.nan,
                     "lo90_HO": np.nan, "hi90_HO": np.nan, "row_IS": "table", "row_HO": "table",
                     "p_le0_IS": None, "p_le0_HO": None, "table_text": txt.iloc[0] if len(txt) else ""})
    for hid, path in GATE_SHUT:
        vals = {}
        for seg, s in (("llm_in_sample", "IS"), ("clean_holdout", "HO")):
            ln, r = latest_row(hid, seg)
            vals[s] = dig((r or {}).get("metrics") or {}, path)
            vals[f"row_{s}"] = f"L{ln}" if ln else ""
        shut.append({"id": hid, **vals})
    d = pd.DataFrame(recs).sort_values("d_IS", ascending=True).reset_index(drop=True)
    d.to_csv(OUTD / "fig10_marginal.csv", index=False)
    no_ci = d[d["lo90_IS"].isna()]["id"].tolist()
    no_ci_ho = d[d["lo90_HO"].isna()]["id"].tolist()
    excluded_v1b = ["OPTW2 G1a (+0.05 / +0.03 WF vs v1b)", "OPTW2 B6 (superseded by SVIX)", "INTAKE1 MEF, VIX2, X3, X4, X6, HOD",
                    "INTAKE2 pre-holiday, GTT, VAA-G4", "COMPA TME, DYNT, FVAL", "COMPB CBP, LIST, XVF, KIMP", "CARRYX-9a/9b, CARRYX-12 (vs v1b)"]
    write_json("fig10_marginal", {
        "plotted": int(len(d)), "gate_never_opened_wf_delta_zero": shut,
        "all_gate_shut_are_zero": all((x["IS"] in (0, 0.0)) and (x["HO"] in (0, 0.0, None)) for x in shut),
        "candidates_without_90pct_interval_IS": no_ci, "candidates_without_90pct_interval_HO": no_ci_ho,
        "excluded_measured_against_Book_v1b_or_other_base": excluded_v1b,
        "excluded_other": ["TRENDX-11 (SIG3 vs FC3 block, not vs v1c)", "TRENDX-8 and METALS-4 (futures sleeve only)",
                           "OPTW3-9b (Calmar, not Sharpe)", "EXEC-V1C CHASE_15 (R per entry)", "BOOKX leave-one-out deltas (different book)"],
        "definitions": "Delta = Sharpe(v1c with the candidate) - Sharpe(v1c), annualised, IS 2021-01..2026-06 (OPTW3-8 from 2021-07), HO 2026-07..data edge; "
                       "walk-forward gated candidates enter only when their expanding-window test passes (0 if the gate never opened); "
                       "90 % intervals from the programme's paired stationary bootstrap where the row stores ci90. CARRYX values are walk-forward "
                       "gains vs v1c with the carry third in cash (zero return); against v1c with T-bills on that third they are "
                       "+0.077 / -0.035 (CARRYX-16) and -0.106 / -0.081 (CARRYX-20) (static, rows L3261/L3266, L3271/L3276).",
        "sources": ["research/hypotheses_results.jsonl (latest row per id and segment)",
                    "research/papers/2026-12-28_program/facts/tables/backtests_*.csv (book_delta_sharpe)"]})

    dd_ = d.sort_values("d_IS", ascending=False).reset_index(drop=True)
    yv = np.arange(len(dd_))[::-1]
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 9.0 * CM), sharey=True)
    xl = {"IS": (-1.05, 0.35), "HO": (-1.35, 1.5)}
    for ax, s, st in ((axes[0], "IS", dict(marker="o", color=INK, mfc=INK)), (axes[1], "HO", dict(marker="s", color=ORANGE, mfc="white"))):
        a0, a1 = xl[s]
        for yi, (_, r) in zip(yv, dd_.iterrows()):
            x = r[f"d_{s}"]
            if not np.isfinite(x):
                continue
            lo, hi = r[f"lo90_{s}"], r[f"hi90_{s}"]
            if np.isfinite(lo):
                ax.plot([max(lo, a0), min(hi, a1)], [yi, yi], color=st["color"], lw=0.8)
                if lo < a0:
                    ax.plot(a0 + 0.02, yi, marker="<", ms=3, color=st["color"])
                if hi > a1:
                    ax.plot(a1 - 0.02, yi, marker=">", ms=3, color=st["color"])
            ax.plot(x, yi, ls="none", ms=3.3, mec=st["color"], mew=0.8, **st)
        ax.axvline(0, color=INK, lw=0.6)
        ax.set_xlim(a0, a1)
        ax.grid(axis="y", visible=False)
        ax.set_xlabel(rf"$\Delta$ Sharpe inside Book v1c, {s}")
    axes[0].set_yticks(yv)
    axes[0].set_yticklabels(dd_["label"], fontsize=7.4)
    axes[0].set_ylim(-0.7, len(dd_) - 0.3)
    axes[0].tick_params(axis="y", length=0)
    axes[0].legend(handles=[Line2D([], [], marker="o", color=INK, mfc=INK, ms=3.3, lw=0.8, label="IS, 90 % interval"),
                            Line2D([], [], marker="s", color=ORANGE, mfc="white", ms=3.3, lw=0.8, label="HO, 90 % interval")],
                   loc="upper left", fontsize=7.8)
    save(fig, "fig10_marginal")


# ================================================================================================ main
FIGS = {"fig01": fig01, "fig02": fig02, "fig03": fig03, "fig04": fig04, "fig05": fig05, "fig06": fig06, "fig07": fig07,
        "fig08": fig08, "fig09": fig09, "fig10": fig10}

if __name__ == "__main__":
    OUTD.mkdir(parents=True, exist_ok=True)
    todo = sys.argv[1:] or list(FIGS)
    for k in todo:
        FIGS[k]()
        print(f"{k} done", flush=True)
