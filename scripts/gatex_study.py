"""GATEX: do the decision-session gates help? (research/hypotheses.yaml block GATEX, registered in commit 1e9274b before
any statistic; draft research/hypotheses_pending/GATEX.yaml.)

  forward  H-GATEX-1..6   every non-test candidate in data/sessions resolved by agent.scorecard.run (stop / signal exit
                          on 1h bars, costs in R; open episodes marked to market at the run time), arms parsed from the
                          candidate's `blocked` string, deduplicated per arm to one open episode per symbol + side,
                          week fixed effects, day-clustered bootstrap, within-week placebo, BH within the family
  history  H-GATEX-7/8    agent.trend_sleeves.walk replay of spec A + spec B on agent.session.DEFAULT from 2022-01-01
                          (walk started flat 2021-12-01), PX9 / PX2 labels at the entry 4h close, split at 2026-07-01

Never writes the lake. Output: data/research/gatex/{forward.parquet, history.parquet, results.json};
`--record` appends one row per hypothesis x segment to research/hypotheses_results.jsonl.

    .venv/Scripts/python.exe scripts/ops/governor.py run --mb 1500 --slots light --threads 1 --name GATEX -- \
        .venv/Scripts/python.exe scripts/gatex_study.py [--record]
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import polars as pl

from ai_trader.core.config import load
from ai_trader.core.time import now, utc

SEED = 20261226
N_BOOT, N_PLACEBO = 2000, 1000
CUTOFF = datetime(2026, 7, 1, tzinfo=UTC)
PAUSE = datetime(2026, 12, 11, tzinfo=UTC)
HIST_START, WALK_FROM = datetime(2022, 1, 1, tzinfo=UTC), datetime(2021, 12, 1, tzinfo=UTC)
MIN_N = 10
SLEEVE_ORDER = {"trend_zoo_ew": 0, "trend_tsmom30": 1}
GATES = {"PX9": "H-GATEX-2", "FAM": "H-GATEX-3", "NER": "H-GATEX-4", "HELD": "H-GATEX-5", "PX2": "H-GATEX-6"}
OUT = load().root / "data" / "research" / "gatex"


def tags(blocked: str | None) -> set[str]:
    b = blocked or ""
    t = set()
    if "TradFi weekend" in b or "R-PX-9" in b:
        t.add("PX9")
    if "R-PX-2" in b:
        t.add("PX2")
    if "engine cap" in b:
        t.add("FAM")
    if "net E[R]" in b:
        t.add("NER")
    if "already in the paper book" in b:
        t.add("HELD")
    return t


# ====================================================================== estimator

def fe_effect(r: np.ndarray, g: np.ndarray, s: np.ndarray) -> tuple[float, int, int, int]:
    """Stratum-FE difference mean(g=1) - mean(g=0): sum_w h_w d_w / sum_w h_w over strata holding both arms.
    Returns (effect, n_gated, n_clean, strata) counted in the strata used."""
    if len(r) == 0:
        return float("nan"), 0, 0, 0
    u, inv = np.unique(s, return_inverse=True)
    k = len(u)
    n1 = np.bincount(inv, weights=g, minlength=k)
    n0 = np.bincount(inv, weights=1 - g, minlength=k)
    s1 = np.bincount(inv, weights=r * g, minlength=k)
    s0 = np.bincount(inv, weights=r * (1 - g), minlength=k)
    ok = (n1 > 0) & (n0 > 0)
    if not ok.any():
        return float("nan"), 0, 0, 0
    h = n1[ok] * n0[ok] / (n1[ok] + n0[ok])
    d = s1[ok] / n1[ok] - s0[ok] / n0[ok]
    return float((h * d).sum() / h.sum()), int(n1[ok].sum()), int(n0[ok].sum()), int(ok.sum())


def analyse(ep: pl.DataFrame, *, stratum: str = "week", seed: int = SEED) -> dict:
    """ep: R, g (1 gated / 0 clean), week, day, session. FE effect, raw difference, bootstrap, placebo."""
    if ep.height == 0:
        return {"n_gated": 0, "n_clean": 0, "effect": None}
    r, g = ep["R"].to_numpy().astype(float), ep["g"].to_numpy().astype(float)
    s = ep[stratum].to_numpy()
    eff, ng, nc, ns = fe_effect(r, g, s)
    out = {"effect": eff, "n_gated_fe": ng, "n_clean_fe": nc, "strata_fe": ns, "n_gated": int(g.sum()), "n_clean": int((1 - g).sum()),
           "mean_gated": float(r[g == 1].mean()) if g.sum() else None, "mean_clean": float(r[g == 0].mean()) if (1 - g).sum() else None,
           "sum_gated": float(r[g == 1].sum()), "sum_clean": float(r[g == 0].sum()),
           "win_gated": float((r[g == 1] > 0).mean()) if g.sum() else None, "win_clean": float((r[g == 0] > 0).mean()) if (1 - g).sum() else None,
           "stratum": stratum}
    out["raw_diff"] = (out["mean_gated"] - out["mean_clean"]) if out["mean_gated"] is not None and out["mean_clean"] is not None else None
    if not np.isfinite(eff):
        return out
    rng = np.random.default_rng(seed)
    days = ep["day"].to_numpy()
    ud, dinv = np.unique(days, return_inverse=True)
    idx = [np.flatnonzero(dinv == k) for k in range(len(ud))]
    bs = []
    for _ in range(N_BOOT):
        pick = np.concatenate([idx[k] for k in rng.integers(0, len(ud), len(ud))])
        e = fe_effect(r[pick], g[pick], s[pick])[0]
        if np.isfinite(e):
            bs.append(e)
    bs = np.array(bs)
    out.update({"boot_n": len(bs), "ci95": [float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))], "p_one": float((bs >= 0).mean()),
                "p_opp": float((bs <= 0).mean()), "days": len(ud)})
    # placebo: permute arm labels within stratum
    us, sinv = np.unique(s, return_inverse=True)
    groups = [np.flatnonzero(sinv == k) for k in range(len(us))]
    pl_eff = []
    for _ in range(N_PLACEBO):
        gp = g.copy()
        for ix in groups:
            if len(ix) > 1:
                gp[ix] = g[rng.permutation(ix)]
        e = fe_effect(r, gp, s)[0]
        if np.isfinite(e):
            pl_eff.append(e)
    pl_eff = np.array(pl_eff)
    out.update({"placebo_mean": float(pl_eff.mean()), "placebo_sd": float(pl_eff.std()), "p_placebo": float((pl_eff <= eff).mean()),
                "p_placebo_opp": float((pl_eff >= eff).mean())})
    return out


def bh(p: list[float]) -> list[float]:
    """Benjamini-Hochberg adjusted p-values (NaN kept)."""
    a = np.array([x if x is not None and np.isfinite(x) else np.nan for x in p], float)
    ok = np.flatnonzero(np.isfinite(a))
    adj = np.full(len(a), np.nan)
    if len(ok):
        m = len(ok)
        o = ok[np.argsort(a[ok])]
        q = a[o] * m / np.arange(1, m + 1)
        q = np.minimum.accumulate(q[::-1])[::-1]
        adj[o] = np.minimum(q, 1.0)
    return [float(x) if np.isfinite(x) else None for x in adj]


def dedup(rows: pl.DataFrame, t_col: str, close_col: str) -> pl.DataFrame:
    """One open episode per symbol + side (across sleeves): keep a row only if no kept row of the same symbol and side is
    still open at its time (close is null, or close > t)."""
    rows = rows.sort([t_col, "sleeve_order"])
    last: dict[tuple, object] = {}
    keep = []
    for r in rows.iter_rows(named=True):
        k = (r["symbol"], r["side"])
        prev = last.get(k, "none")
        if prev == "none" or (prev is not None and prev <= r[t_col]):
            keep.append(True)
            last[k] = r[close_col]
        else:
            keep.append(False)
    return rows.filter(pl.Series("keep", keep, dtype=pl.Boolean))


def isoweek(d) -> str:
    y, w, _ = d.isocalendar()
    return f"{y}-W{w:02d}"


# ====================================================================== forward

def forward(t_run: datetime) -> pl.DataFrame:
    from ai_trader.agent import scorecard as sc

    root = load().root / "data" / "sessions"
    df = sc.run(root=root, t=t_run)
    meta = []
    for sdir in sorted(p for p in root.glob("S*") if p.is_dir()):
        f = sdir / "candidates.json"
        if not f.exists():
            continue
        t0 = sc.session_time(sdir, sc._session_meta(sdir))
        ids = set()
        for c in json.loads(f.read_text(encoding="utf-8")):
            assert c["id"] not in ids, f"duplicate candidate id {c['id']} in {sdir.name}"
            ids.add(c["id"])
            m = re.search(r" in (R\d+)[;\s]", c.get("rationale") or "")
            meta.append({"session": sdir.name, "id": c["id"], "blocked_str": c.get("blocked") or "", "cell": m.group(1) if m else "n/a", "t0": t0})
    m = pl.DataFrame(meta)
    d = df.join(m, on=["session", "id"], how="left").filter(~pl.col("test"))
    d = d.with_columns(pl.col("closed").map_elements(lambda x: utc(x) if x else None, return_dtype=pl.Datetime("us", "UTC")).alias("closed_ts"),
                       pl.col("sleeve").replace_strict(SLEEVE_ORDER, default=2).alias("sleeve_order"),
                       pl.col("t0").map_elements(lambda x: isoweek(x.date()), return_dtype=pl.Utf8).alias("week"))
    d = d.with_columns(pl.col("blocked_str").map_elements(lambda b: ",".join(sorted(tags(b))), return_dtype=pl.Utf8).alias("tags"))
    return d


def episodes(d: pl.DataFrame, gate: str | None, t_col: str = "t0", close_col: str = "closed_ts") -> pl.DataFrame:
    """Gated arm (gate None = any block) and the CLEAN arm, each deduplicated separately."""
    clean = d.filter(pl.col("blocked_str") == "") if "blocked_str" in d.columns else d.filter(pl.col("tags") == "")
    if gate is None:
        gated = d.filter(pl.col("blocked_str") != "")
    else:
        gated = d.filter(pl.col("tags").str.contains(gate))
    a = dedup(gated, t_col, close_col).with_columns(pl.lit(1).alias("g"))
    b = dedup(clean, t_col, close_col).with_columns(pl.lit(0).alias("g"))
    return pl.concat([a, b], how="diagonal_relaxed")


def deferral_pairs(d: pl.DataFrame, ep: pl.DataFrame, seed: int = SEED) -> dict:
    """Each PX9 episode vs the first CLEAN candidate of the same symbol and side after it (descriptive)."""
    clean = d.filter(pl.col("blocked_str") == "").sort("t0")
    pairs = []
    for r in ep.filter(pl.col("g") == 1).iter_rows(named=True):
        nx = clean.filter((pl.col("symbol") == r["symbol"]) & (pl.col("side") == r["side"]) & (pl.col("t0") > r["t0"])
                          & ((pl.col("t0") - r["t0"]).dt.total_hours() <= 96)).head(1)
        if nx.height:
            pairs.append({"day": r["day"], "d": r["R"] - nx["R"][0], "gap_h": (nx["t0"][0] - r["t0"]).total_seconds() / 3600})
    if not pairs:
        return {"n": 0}
    p = pl.DataFrame(pairs)
    x, days = p["d"].to_numpy(), p["day"].to_numpy()
    ud = np.unique(days)
    rng = np.random.default_rng(seed)
    bs = [np.concatenate([x[days == u] for u in rng.choice(ud, len(ud))]).mean() for _ in range(N_BOOT)]
    return {"n": p.height, "mean_px9_minus_deferred": float(x.mean()), "ci95": [float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))],
            "median_gap_h": float(p["gap_h"].median())}


def run_forward(t_run: datetime) -> tuple[dict, pl.DataFrame]:
    d = forward(t_run)
    res: dict = {"n_candidates": d.height, "first_session": str(d["t0"].min()), "last_session": str(d["t0"].max()),
                 "tags": {k: int(d.filter(pl.col("tags").str.contains(k)).height) for k in GATES}, "clean": int(d.filter(pl.col("blocked_str") == "").height)}
    for name, gate in [("H-GATEX-1", None)] + [(h, g) for g, h in GATES.items()]:
        ep = episodes(d, gate)
        r = {"primary": analyse(ep, stratum="week")}
        if ep.height:
            r["session_fe"] = analyse(ep, stratum="session")
            r["resolved_only"] = analyse(ep.filter(pl.col("status") != "open"), stratum="week")
            r["by_period"] = {lab: analyse(ep.filter(f), stratum="week") for lab, f in
                              (("pre_2026-12-11", pl.col("t0") < PAUSE), ("post_2026-12-11", pl.col("t0") >= PAUSE))}
            r["by_cell"] = {c: {"n_gated": int(g.filter(pl.col("g") == 1).height), "n_clean": int(g.filter(pl.col("g") == 0).height),
                                "mean_gated": g.filter(pl.col("g") == 1)["R"].mean(), "mean_clean": g.filter(pl.col("g") == 0)["R"].mean()}
                            for (c,), g in ep.group_by("cell", maintain_order=True)}
            r["by_side"] = {s: {"n_gated": int(g.filter(pl.col("g") == 1).height), "n_clean": int(g.filter(pl.col("g") == 0).height),
                                "mean_gated": g.filter(pl.col("g") == 1)["R"].mean(), "mean_clean": g.filter(pl.col("g") == 0)["R"].mean()}
                            for (s,), g in ep.group_by("side", maintain_order=True)}
            r["open_share_gated"] = float((ep.filter(pl.col("g") == 1)["status"] == "open").mean()) if ep.filter(pl.col("g") == 1).height else None
        if gate == "PX9":
            r["deferral_pairs"] = deferral_pairs(d, ep)
        # UNREGISTERED descriptive robustness (no verdict): candidate level, no deduplication, week FE
        cl = d.filter((pl.col("blocked_str") != "") if gate is None else pl.col("tags").str.contains(gate)).with_columns(pl.lit(1).alias("g"))
        r["candidate_level_unregistered"] = analyse(pl.concat([cl, d.filter(pl.col("blocked_str") == "").with_columns(pl.lit(0).alias("g"))],
                                                              how="diagonal_relaxed"), stratum="week")
        res[name] = r
        print(name, gate, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r["primary"].items() if k in
                           ("effect", "n_gated_fe", "n_clean_fe", "strata_fe", "raw_diff", "p_one", "p_opp", "p_placebo", "ci95")}, flush=True)
    return res, d


# ====================================================================== history

def run_history(t_run: datetime) -> tuple[dict, pl.DataFrame]:
    from ai_trader.agent import trend_sleeves as ts
    from ai_trader.agent.session import DEFAULT
    from ai_trader.research.calendar import add_calendar
    from ai_trader.research.frame import market_frame
    from ai_trader.research.regimes import label
    from ai_trader.strategies.trend import ema, rstd, safe_div

    lake = ts._lake()
    costs = ts._costs()
    walk_ms, hist_ms = int(WALK_FROM.timestamp() * 1000), int(HIST_START.timestamp() * 1000)
    rows, f1s = [], {}
    for sym in DEFAULT:
        sg = ts.symbol_signals(sym, t_run)
        path = ts._path_from_bars(lake.bars(sym, "1h", t_run, start=WALK_FROM))
        f1 = label(market_frame(sym, "1h", t_run, funding=False, oi=False, lake=lake), 1.0)
        c1 = f1["close"].to_numpy().astype(float)
        raw = np.log(c1) - np.log(ema(c1, 48))
        sd = rstd(raw, 240, 120)
        dev = safe_div(raw, np.where(sd > 0, sd, np.nan))
        f1 = f1.with_columns(pl.Series("dev", dev), pl.col("close_ts").dt.epoch("ms").alias("cms")).select("cms", "dev", "cell")
        k0 = int(np.searchsorted(sg.close_ms, walk_ms, side="left"))
        for name, spec in ts.SLEEVES.items():
            w = ts.walk(sg.close_ms[k0:], sg.close[k0:], sg.s[spec.signal][k0:], sg.sigma4[k0:], path, start_ms=None)
            for tr in w["trades"]:
                if tr["entry_ms"] < hist_ms:
                    continue
                rows.append({"symbol": sym, "sleeve": name, "side": "long" if tr["side"] > 0 else "short", "dir": tr["side"], "entry_ms": tr["entry_ms"],
                             "exit_ms": tr["exit_ms"], "why": tr["why"], "R": ts.net_r(tr["side"], tr["entry"], tr["stop"], tr["exit"], "peg", costs)})
        f1s[sym] = f1
        print(f"history {sym}: {sum(1 for r in rows if r['symbol'] == sym)} trades", flush=True)
    h = pl.DataFrame(rows)
    f1all = pl.concat([v.with_columns(pl.lit(k).alias("symbol")) for k, v in f1s.items()])
    h = h.join(f1all, left_on=["symbol", "entry_ms"], right_on=["symbol", "cms"], how="left")
    h = h.with_columns(pl.from_epoch("entry_ms", time_unit="ms").dt.replace_time_zone("UTC").alias("t0"),
                       pl.from_epoch("exit_ms", time_unit="ms").dt.replace_time_zone("UTC").alias("closed_ts"),
                       pl.col("sleeve").replace_strict(SLEEVE_ORDER, default=2).alias("sleeve_order"))
    cal = add_calendar(h.select(pl.col("t0").alias("event_ts")))["tradfi_weekend"].to_numpy().astype(bool)
    px2 = (np.abs(h["dev"].fill_null(np.nan).to_numpy()) >= 2.0) & (np.sign(h["dev"].fill_null(0.0).to_numpy()) == -h["dir"].to_numpy())
    h = h.with_columns(pl.Series("PX9", cal), pl.Series("PX2", px2),
                       pl.col("t0").dt.date().cast(pl.Utf8).alias("day"),
                       pl.col("t0").map_elements(lambda x: isoweek(x.date()), return_dtype=pl.Utf8).alias("week"),
                       pl.col("t0").cast(pl.Utf8).alias("session"),
                       pl.col("cell").fill_null("n/a"),
                       pl.when(pl.col("t0") < CUTOFF).then(pl.lit("llm_in_sample")).otherwise(pl.lit("clean_holdout")).alias("segment"))
    h = h.with_columns(pl.concat_str([pl.when(pl.col("PX9")).then(pl.lit("PX9,")).otherwise(pl.lit("")),
                                      pl.when(pl.col("PX2")).then(pl.lit("PX2")).otherwise(pl.lit(""))]).alias("tags"))
    res: dict = {"n_trades": h.height, "dev_missing": int(h["dev"].is_null().sum()), "first": str(h["t0"].min()), "last": str(h["t0"].max())}
    for hid, gate in (("H-GATEX-7", "PX9"), ("H-GATEX-8", "PX2")):
        r = {}
        for seg in ("llm_in_sample", "clean_holdout"):
            x = h.filter(pl.col("segment") == seg)
            gated = dedup(x.filter(pl.col(gate)), "t0", "closed_ts").with_columns(pl.lit(1).alias("g"))
            clean = dedup(x.filter(~pl.col(gate)), "t0", "closed_ts").with_columns(pl.lit(0).alias("g"))
            ep = pl.concat([gated, clean], how="diagonal_relaxed")
            r[seg] = {"primary": analyse(ep, stratum="week"),
                      "per_sleeve": {s: analyse(ep.filter(pl.col("sleeve") == s), stratum="week") for s in ts.SLEEVES},
                      "by_side": {s: analyse(ep.filter(pl.col("side") == s), stratum="week") for s in ("long", "short")},
                      "by_cell": {c: {"n_gated": int(g.filter(pl.col("g") == 1).height), "n_clean": int(g.filter(pl.col("g") == 0).height),
                                      "mean_gated": g.filter(pl.col("g") == 1)["R"].mean(), "mean_clean": g.filter(pl.col("g") == 0)["R"].mean()}
                                  for (c,), g in ep.sort("cell").group_by("cell", maintain_order=True)}}
            print(hid, seg, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r[seg]["primary"].items() if k in
                             ("effect", "n_gated_fe", "n_clean_fe", "raw_diff", "p_one", "p_opp", "p_placebo", "ci95")}, flush=True)
        res[hid] = r
    return res, h


# ====================================================================== verdicts

def verdicts(fw: dict, hi: dict) -> dict:
    ids = ["H-GATEX-1", *GATES.values(), "H-GATEX-7", "H-GATEX-8"]

    def prim(hid):
        return fw[hid]["primary"] if hid in fw else hi[hid]["llm_in_sample"]["primary"]

    p1 = [prim(h).get("p_one") if prim(h).get("effect") is not None and (prim(h).get("n_gated_fe", 0) >= MIN_N and prim(h).get("n_clean_fe", 0) >= MIN_N) else None
          for h in ids]
    p2 = [prim(h).get("p_opp") if p1[i] is not None else None for i, h in enumerate(ids)]
    a1, a2 = bh(p1), bh(p2)
    out = {}
    for i, h in enumerate(ids):
        pr = prim(h)
        enough = p1[i] is not None
        v = "inconclusive"
        if enough and pr["effect"] < 0 and a1[i] < 0.05:
            v = "supports"
        elif enough and pr["effect"] > 0 and a2[i] < 0.05:
            v = "contradicts"
        row = {"enough": enough, "p_one": p1[i], "p_opp": p2[i], "p_one_bh": a1[i], "p_opp_bh": a2[i], "first_part": v}
        if h in hi:
            ho = hi[h]["clean_holdout"]["primary"]
            ho_ok = ho.get("effect") is not None and ho.get("n_gated_fe", 0) >= MIN_N and ho.get("n_clean_fe", 0) >= MIN_N
            row["is_verdict"] = v
            row["final"] = "supports" if (v == "supports" and ho_ok and ho["effect"] < 0 and ho["p_one"] < 0.05) else ("contradicts" if v == "contradicts" else "inconclusive")
            row["tier_3a_is"] = bool(enough and pr["effect"] < 0 and p1[i] < 0.15)
            row["tier_3a_is_opp"] = bool(enough and pr["effect"] > 0 and p2[i] < 0.15)
        else:
            row["final"] = v
            row["tier_3a"] = bool(enough and pr["effect"] < 0 and p1[i] < 0.15)
            row["tier_3a_opp"] = bool(enough and pr["effect"] > 0 and p2[i] < 0.15)
        out[h] = row
    return out


def _clean(x):
    if isinstance(x, dict):
        return {str(k): _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    if isinstance(x, float) and not math.isfinite(x):
        return None
    if isinstance(x, (np.floating,)):
        return _clean(float(x))
    if isinstance(x, (np.integer,)):
        return int(x)
    return x


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--record", action="store_true")
    ap.add_argument("--skip-history", action="store_true")
    a = ap.parse_args()
    t_run = now().replace(microsecond=0)
    OUT.mkdir(parents=True, exist_ok=True)
    fw, d = run_forward(t_run)
    d.write_parquet(OUT / "forward.parquet")
    hi, h = ({}, None) if a.skip_history else run_history(t_run)
    if h is not None:
        h.write_parquet(OUT / "history.parquet")
    v = verdicts(fw, hi) if hi else {}
    doc = _clean({"run_ts": t_run.isoformat(), "registration": "1e9274b", "forward": fw, "history": hi, "verdicts": v})
    (OUT / "results.json").write_text(json.dumps(doc, indent=1, default=str), encoding="utf-8")
    print(json.dumps(doc["verdicts"], indent=1))
    if a.record and v:
        from ai_trader.research.hypotheses import record

        data = "data/research/gatex/{forward,history}.parquet, results.json; research/reports/gatex_2026-12-26.md; scripts/gatex_study.py"
        note = "block GATEX (registered 1e9274b before any statistic); forward data seen in aggregate by the 2026-12-26 desk read (disclosed in the block)"
        for hid in ["H-GATEX-1", *GATES.values()]:
            m = {"primary": doc["forward"][hid]["primary"], "session_fe": doc["forward"][hid].get("session_fe"),
                 "resolved_only": doc["forward"][hid].get("resolved_only"), "by_period": doc["forward"][hid].get("by_period"),
                 "verdict_detail": doc["verdicts"][hid], "deferral_pairs": doc["forward"][hid].get("deferral_pairs")}
            record(hid, "clean_holdout", v[hid]["final"], m, note=note + ("" if v[hid]["enough"] else "; insufficient data (< 10 per arm in weeks holding both)"), data=data)
        for hid in ("H-GATEX-7", "H-GATEX-8"):
            for seg in ("llm_in_sample", "clean_holdout"):
                m = {"primary": doc["history"][hid][seg]["primary"], "per_sleeve": doc["history"][hid][seg]["per_sleeve"],
                     "by_side": doc["history"][hid][seg]["by_side"], "verdict_detail": doc["verdicts"][hid]}
                verdict = v[hid]["is_verdict"] if seg == "llm_in_sample" else v[hid]["final"]
                record(hid, seg, verdict, m, note=note + ("; IS row: IS-only evaluation (BH within family)" if seg == "llm_in_sample"
                                                           else "; HO row: the registered overall verdict (IS and HO)"), data=data)
        print("recorded", file=sys.stderr)


if __name__ == "__main__":
    main()
