"""CASCADE crypto: entry-only monetisations of the cascade / crowding flags on the spec A L20 trend book (registered block
CASCADE): DELAY, TIGHT (tighter stop at the same notional), HALF (m = 0.5), F3 delay, the neighbourhood, placebos and the
purged walk-forward selection.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/ops/governor.py run --mb 600 --slots light --threads 1 --name casc_c -- \
        .venv/Scripts/python.exe -W ignore -m ai_trader.research.cascade.crypto            # -> data/research/cascade/{crypto.json,daily.npz,trades_*.parquet}
    ... -m ai_trader.research.cascade.crypto analyse                                        # statistics from the stored daily.npz

Daily R books summed over coins, funding included (fundr.book.trade_book; FUNDR / VOLMON conventions).
"""

from __future__ import annotations

import json
from datetime import UTC, datetime

import numpy as np
import polars as pl

from ai_trader.research.cascade import book as K
from ai_trader.research.cascade import data as D
from ai_trader.research.fundr import book as FB
from ai_trader.research.fundr import crypto as FC
from ai_trader.research.volmon import sizing as Z

OUT = D.OUT
DAY = FB.DAY
D_LO, D_IS0, D_CUT, D_END = FC.D_LO, FC.D_IS0, FC.D_CUT, FC.D_END
SEED, REPS, BLOCK, N_PLACEBO = 20261227, 4000, 20.0, 200
N_TRIALS_MAIN, N_TRIALS_CONS = 107, 138
F1_GRID = [(h, q, k) for h in (12, 24, 48) for q in (0.05, 0.10, 0.20) for k in (1.5, 2.0, 3.0)]
F2_GRID = [(m, p) for m in (2.0, 4.0) for p in (0.8, 0.9)]
TRADES_KEEP = ("A0", "FLAG", "TIGHT", "HALF", "F3")


def f1_name(h: int, q: float, k: float) -> str:
    return f"N-F1-{h}-q{int(round(q * 100)):02d}-k{k:g}"


def f2_name(m: float, p: float) -> str:
    return f"N-F2-m{m:g}-p{int(round(p * 100))}"


def specs() -> dict[str, tuple[str, str, float]]:
    """name -> (mode, mask key, k_tight). mode: A0 | delay | tight | half."""
    v = {"A0": ("A0", "", 0.0), "FLAG": ("delay", "FLAG", 0.0), "TIGHT": ("tight", "FLAG", 2.5), "TIGHT-2.0": ("tight", "FLAG", 2.0),
         "TIGHT-3.0": ("tight", "FLAG", 3.0), "HALF": ("half", "FLAG", 0.0), "F3": ("delay", "F3", 0.0)}
    for h, q, k in F1_GRID:
        v[f1_name(h, q, k)] = ("delay", f1_name(h, q, k), 0.0)
    for m, p in F2_GRID:
        v[f2_name(m, p)] = ("delay", f2_name(m, p), 0.0)
    return v


def masks(ft: dict, key: str) -> tuple[np.ndarray, np.ndarray]:
    if key == "FLAG":
        return K.flag_masks(ft)
    if key == "F1":
        return K.f1_masks(ft)
    if key == "F2":
        return K.f2_masks(ft)
    if key == "F3":
        return K.f3_masks(ft)
    if key.startswith("N-F1-"):
        _, _, h, q, k = key.split("-")
        return K.f1_masks(ft, int(h), int(q[1:]) / 100, float(k[1:]))
    if key.startswith("N-F2-"):
        _, _, m, p = key.split("-")
        return K.f2_masks(ft, float(m[1:]), int(p[1:]) / 100)
    raise KeyError(key)


def coin_inputs(sym: str) -> dict | None:
    d = FC.coin_inputs(sym)
    if d is None:
        return None
    ft = pl.read_parquet(D.FEAT / f"{sym}.parquet").filter(pl.col("close_ms").is_in(pl.Series(d["cms"])))
    if ft.height != len(d["cms"]) or not (ft["close_ms"].to_numpy() == d["cms"]).all():
        raise SystemExit(f"{sym}: cascade feature grid != frame grid")
    d["fc"] = {c: ft[c].to_numpy() for c in ft.columns}
    return d


def book_of(d: dict, w: dict, m_entry: np.ndarray | None = None) -> tuple[dict, list[dict]]:
    c_in, c_out, c_rs = FC.costs()
    tr, op = K.for_book(w)
    dd, rows = FB.trade_book(tr, op, d["cms"], d["cl"], c_in, c_out, c_rs, d["f_ev"], d["f_rate"], m_entry=m_entry)
    items = w["trades"] + ([w["open"]] if w["open"] else [])
    for r, t in zip(rows, items, strict=True):
        r["tight"] = bool(t.get("tight", False))
        r["why"] = t.get("why", "open")
    return FC.daily_arrays(dd), rows


def run_variant(d: dict, mode: str, mk: tuple[np.ndarray, np.ndarray] | None, k_tight: float, base_w: dict | None) -> tuple[dict, list[dict], int]:
    if mode in ("A0", "delay"):
        bl, bs = mk if mode == "delay" else (None, None)
        w = K.walk_cascade(d["cms"], d["cl"], d["s"], d["sig"], d["path"], bl, bs)
        arr, rows = book_of(d, w)
        return arr, rows, len(w["skipped"])
    if mode == "tight":
        w = K.walk_cascade(d["cms"], d["cl"], d["s"], d["sig"], d["path"], tight_long=mk[0], tight_short=mk[1], k_tight=k_tight)
        arr, rows = book_of(d, w)
        return arr, rows, int(sum(r["tight"] for r in rows))
    assert mode == "half" and base_w is not None and mk is not None
    items = base_w["trades"] + ([base_w["open"]] if base_w["open"] else [])
    flag = np.array([(mk[0][t["i_entry"]] if t["side"] > 0 else mk[1][t["i_entry"]]) for t in items], bool) if items else np.zeros(0, bool)
    arr, rows = book_of(d, base_w, m_entry=np.where(flag, 0.5, 1.0))
    return arr, rows, int(flag.sum())


def run() -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    sp = specs()
    nd = D_END - D_LO
    S = len(D.L20)
    per = {k: np.zeros((S, nd)) for k in sp}
    fund = {k: np.zeros((S, nd)) for k in sp}
    plac = np.zeros((N_PLACEBO, nd))
    plac_shift = np.zeros(nd)
    rng = np.random.default_rng(SEED)
    trades_out: dict[str, list] = {k: [] for k in TRADES_KEEP}
    info: dict = {}
    g1 = FC.vname(*FC.PRIMARY)
    for si, sym in enumerate(D.L20):
        d = coin_inputs(sym)
        if d is None:
            continue
        fc = d["fc"]
        base_w = K.walk_cascade(d["cms"], d["cl"], d["s"], d["sig"], d["path"])
        info[sym] = {"n": {}}
        mcache = {}
        for name, (mode, key, kt) in sp.items():
            mk = None
            if key:
                mk = mcache.get(key) or masks(fc, key)
                mcache[key] = mk
            arr, rows, nn = run_variant(d, mode, mk, kt, base_w)
            per[name][si], fund[name][si] = arr["pnl"], arr["fund"]
            info[sym]["n"][name] = nn
            if name in trades_out:
                for r in rows:
                    r["sym"] = sym
                trades_out[name].extend(rows)
        # flags on the A0 trades (winners check, overlap with FUNDR G1)
        fm = {k: masks(fc, k) for k in ("FLAG", "F1", "F2", "F3")}
        fm["G1"] = FC.masks_for(d, g1)
        for r in [x for x in trades_out["A0"] if x["sym"] == sym]:
            i, sd = r["i_entry"], r["side"]
            for k, (a, b) in fm.items():
                r[f"flag_{k}"] = bool(a[i] if sd > 0 else b[i])
        # placebos of the primary flag (delay walk)
        mk = mcache["FLAG"]
        arr, _, _ = run_variant(d, "delay", K.shift_masks(d["cms"], mk, 90), 0.0, None)
        plac_shift += arr["pnl"]
        for j in range(N_PLACEBO):
            sh = K.shuffle_masks(d["cms"], mk, d["s"], d["vol30"], rng)
            arr, _, _ = run_variant(d, "delay", sh, 0.0, None)
            plac[j] += arr["pnl"]
        print(sym, "done", {k: info[sym]["n"][k] for k in ("FLAG", "TIGHT", "HALF", "F3")}, flush=True)
        del d
    np.savez_compressed(OUT / "daily.npz", days=np.arange(D_LO, D_END), syms=np.array(D.L20), placebo=plac, placebo_shift=plac_shift,
                        **{f"pnl__{k}": v for k, v in per.items()}, **{f"fund__{k}": v for k, v in fund.items()})
    for k, rows in trades_out.items():
        if rows:
            pl.DataFrame(rows, infer_schema_length=None).write_parquet(OUT / f"trades_{k}.parquet")
    (OUT / "run_info.json").write_text(json.dumps(info, indent=1, default=float), encoding="utf-8")
    return analyse()


# ------------------------------------------------------------------------------------------------------------- statistics
def neg_es(x: np.ndarray) -> float:
    return -Z.es(x)


def compare(a: np.ndarray, b: np.ndarray, idx: np.ndarray) -> dict:
    o = Z.paired(a, b, Z.sharpe, idx)
    o["es5"] = Z.paired(a, b, neg_es, idx)            # diff = ES5(base) - ES5(alt): > 0 is an improvement
    o["nw_t_diff"] = Z.nw_t(a / a.std(ddof=1) - b / b.std(ddof=1))
    o["maxdd_diff"] = Z.max_dd_sum(a) - Z.max_dd_sum(b)
    o["cvar1_diff"] = Z.es(a, 0.01) - Z.es(b, 0.01)
    return o


def co_primary(I: dict, Hh: dict, alpha_each: float = 0.075, alpha_bad: float = 0.15) -> dict:
    """Registered co-primary rule (H-CASCADE-1 / 2 / 2b / 3): Sharpe or ES5 passes (IS p < alpha_each, HO diff > 0) and
    the other is not significantly worse in IS; contradicts if either is < 0 in IS with p(>= 0) < alpha_bad and < 0 in HO."""
    s_is, s_ho, e_is, e_ho = I, Hh, I["es5"], Hh["es5"]
    s_pass = s_is["diff"] > 0 and s_is["p_le0"] < alpha_each and s_ho["diff"] > 0
    e_pass = e_is["diff"] > 0 and e_is["p_le0"] < alpha_each and e_ho["diff"] > 0
    s_bad = s_is["diff"] < 0 and s_is["p_ge0"] < alpha_bad
    e_bad = e_is["diff"] < 0 and e_is["p_ge0"] < alpha_bad
    sup = (s_pass and not e_bad) or (e_pass and not s_bad)
    con = (s_bad and s_ho["diff"] < 0) or (e_bad and e_ho["diff"] < 0)
    v = "supports" if sup else ("contradicts" if con else "inconclusive")

    def seg(x: dict) -> str:
        sp = x["diff"] > 0 and x["p_le0"] < alpha_each
        ep = x["es5"]["diff"] > 0 and x["es5"]["p_le0"] < alpha_each
        sb = x["diff"] < 0 and x["p_ge0"] < alpha_bad
        eb = x["es5"]["diff"] < 0 and x["es5"]["p_ge0"] < alpha_bad
        return "supports" if ((sp and not eb) or (ep and not sb)) else ("contradicts" if (sb or eb) else "inconclusive")

    return {"verdict": v, "llm_in_sample": seg(I), "clean_holdout": seg(Hh), "sharpe_pass": s_pass, "es5_pass": e_pass,
            "sharpe_bad_is": s_bad, "es5_bad_is": e_bad}


def wf_select(tot: dict[str, np.ndarray], days: np.ndarray) -> dict:
    cands = ["A0", "FLAG"] + [f1_name(*c) for c in F1_GRID] + [f2_name(*c) for c in F2_GRID]
    bounds = [int(datetime(y, 1, 1, tzinfo=UTC).timestamp() * 1000) // DAY for y in (2023, 2024, 2025, 2026)] + [D_CUT, D_END]
    wf = np.zeros(len(days))
    picks = []
    for a, b in zip(bounds[:-1], bounds[1:], strict=True):
        tr = (days >= D_IS0) & (days < a - 30)
        sc = {c: Z.sharpe(tot[c][tr]) - Z.sharpe(tot["A0"][tr]) for c in cands}
        best = max(sc, key=lambda c: sc[c])
        picks.append({"from": str(datetime.fromtimestamp(a * 86400, UTC).date()), "pick": best, "train_diff": sc[best]})
        mm = (days >= a) & (days < b)
        wf[mm] = tot[best][mm]
    return {"stream": wf, "picks": picks}


def analyse() -> dict:
    from ai_trader.research.econ_gate import deflated_sharpe

    z = np.load(OUT / "daily.npz", allow_pickle=False)
    days = z["days"]
    names = [k.split("__", 1)[1] for k in z.files if k.startswith("pnl__")]
    tot = {n: z[f"pnl__{n}"].sum(0) for n in names}
    wf = wf_select(tot, days)
    tot["WF"] = wf["stream"]
    sg = FC.segs(days)
    res: dict = {"ts": datetime.now(UTC).isoformat(timespec="seconds"), "n_trials": [N_TRIALS_MAIN, N_TRIALS_CONS], "wf_picks": wf["picks"], "segments": {}}
    for seg, m in sg.items():
        if seg == "llm_in_sample":
            mw = m & (days >= FC.D_WF0)
        idx = Z.sb_indices(int(m.sum()), REPS, BLOCK, SEED)
        o: dict = {"books": {n: FC.book_stats(tot[n][m]) for n in tot}, "vs": {}}
        for n in tot:
            if n == "A0":
                continue
            if n == "WF" and seg == "llm_in_sample":
                o["vs"][n] = compare(tot[n][mw], tot["A0"][mw], Z.sb_indices(int(mw.sum()), REPS, BLOCK, SEED))
            else:
                o["vs"][n] = compare(tot[n][m], tot["A0"][m], idx)
        a0 = Z.sharpe(tot["A0"][m])
        pdist = np.array([Z.sharpe(p[m]) - a0 for p in z["placebo"]])
        real = o["vs"]["FLAG"]["diff"]
        o["placebo_shuffle"] = {"real": real, "mean": float(pdist.mean()), "q85": float(np.quantile(pdist, 0.85)), "q95": float(np.quantile(pdist, 0.95)),
                                "p": float(np.mean(pdist >= real)), "n": int(len(pdist))}
        o["placebo_shift90"] = Z.sharpe(z["placebo_shift"][m]) - a0
        o["per_coin"] = {n: FC.per_coin(z, n, "A0", m) for n in ("FLAG", "TIGHT", "HALF", "F3")}
        o["funding_R"] = {n: float(z[f"fund__{n}"].sum(0)[m].sum()) for n in ("A0", "FLAG", "TIGHT", "HALF", "F3")}
        res["segments"][seg] = o
    m = sg["llm_in_sample"]
    trials = [n for n in names if n != "A0"]
    srs = np.array([tot[n][m].mean() / tot[n][m].std(ddof=1) for n in trials])
    res["dsr_FLAG_is"] = {str(N): deflated_sharpe(tot["FLAG"][m], N, float(srs.var(ddof=1)), periods=365) for N in (N_TRIALS_MAIN, N_TRIALS_CONS)}
    res["dsr_A0_is"] = {str(N): deflated_sharpe(tot["A0"][m], N, float(srs.var(ddof=1)), periods=365) for N in (N_TRIALS_MAIN, N_TRIALS_CONS)}
    res["per_year_sharpe"] = {n: {str(y): Z.sharpe(tot[n][(days >= FC._d(y)) & (days < min(FC._d(y + 1), D_END))]) for y in range(2022, 2027)}
                              for n in ("A0", "FLAG", "TIGHT", "HALF", "F3")}
    res["neigh_share_pos_is"] = float(np.mean([res["segments"]["llm_in_sample"]["vs"][n]["diff"] > 0 for n in names if n.startswith("N-")]))
    res["neigh_share_pos_ho"] = float(np.mean([res["segments"]["clean_holdout"]["vs"][n]["diff"] > 0 for n in names if n.startswith("N-")]))
    res["trades"] = trade_diagnostics()
    res["verdicts"] = verdicts(res)
    (OUT / "crypto.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    return res


def _rows(name: str) -> pl.DataFrame:
    return pl.read_parquet(OUT / f"trades_{name}.parquet").filter(pl.col("closed"))


def trade_diagnostics() -> dict:
    out = {}
    cut, lo, hi = D_CUT * DAY, D_IS0 * DAY, D_END * DAY
    a0 = _rows("A0")
    var = {k: _rows(k) for k in ("FLAG", "TIGHT", "HALF", "F3")}
    for seg, (a, b) in (("llm_in_sample", (lo, cut)), ("clean_holdout", (cut, hi))):
        x = a0.filter((pl.col("entry_ms") >= a) & (pl.col("entry_ms") < b))
        r = x["r"].to_numpy()
        o: dict = {"A0_n": int(x.height), "A0_mean_R": float(r.mean()) if len(r) else None}
        for k in ("FLAG", "F1", "F2", "F3"):
            f = x[f"flag_{k}"].to_numpy()
            o[f"winners_{k}"] = K.winners_check(r, f)
            for side, nm in ((1, "long"), (-1, "short")):
                sm = x["side"].to_numpy() == side
                o[f"{k}_{nm}"] = {"n": int(sm.sum()), "n_flag": int((f & sm).sum()), "mean_R_flag": float(r[f & sm].mean()) if (f & sm).any() else None,
                                  "mean_R_unflag": float(r[~f & sm].mean()) if (~f & sm).any() else None}
        f, g = x["flag_FLAG"].to_numpy(), x["flag_G1"].to_numpy()
        o["overlap_FLAG_G1"] = {"n_flag": int(f.sum()), "also_G1": int((f & g).sum()), "share": float((f & g).sum() / f.sum()) if f.any() else None}
        base = x.select("sym", "side", "entry_ms", "r").to_dicts()
        for k, vdf in var.items():
            v = vdf.filter((pl.col("entry_ms") >= a) & (pl.col("entry_ms") < b))
            o[f"TQR_{k}"] = K.tqr_removed(base, v.select("sym", "side", "entry_ms", "r").to_dicts())
            o[f"{k}_n"], o[f"{k}_mean_R"] = int(v.height), float(v["r"].mean()) if v.height else None
        t = var["TIGHT"].filter((pl.col("entry_ms") >= a) & (pl.col("entry_ms") < b))
        tt = t.filter(pl.col("tight"))
        o["TIGHT_detail"] = {"n_tight": int(tt.height), "stopped": int((tt["why"] == "stop").sum()) if tt.height else 0,
                             "mean_R_tight": float(tt["r"].mean()) if tt.height else None,
                             "A0_flagged_le_m0p9R": int((x.filter(pl.col("flag_FLAG"))["r"].to_numpy() < -0.9).sum())}
        out[seg] = o
    return out


def verdicts(res: dict) -> dict:
    I, Hh = res["segments"]["llm_in_sample"], res["segments"]["clean_holdout"]
    out = {}
    v1 = Z.verdict_3a(I["vs"]["FLAG"], Hh["vs"]["FLAG"])
    gate = I["placebo_shuffle"]["p"] < 0.15 and I["vs"]["FLAG"]["diff"] > I["placebo_shift90"]
    if v1["verdict"] == "supports" and not gate:
        v1 = dict(v1, verdict="inconclusive", note="section-3a test passed but the placebo gate failed")
    if v1["llm_in_sample"] == "supports" and not gate:
        v1["llm_in_sample"] = "inconclusive"
    out["H-CASCADE-1s"] = dict(v1, placebo_gate=gate)
    # (b) TIGHT: Sharpe 3a, or ES5 3a with the Sharpe not significantly negative
    vs = Z.verdict_3a(I["vs"]["TIGHT"], Hh["vs"]["TIGHT"])
    ve = Z.verdict_3a(I["vs"]["TIGHT"]["es5"], Hh["vs"]["TIGHT"]["es5"])
    s_bad = I["vs"]["TIGHT"]["diff"] < 0 and I["vs"]["TIGHT"]["p_ge0"] < 0.15
    v = "supports" if (vs["verdict"] == "supports" or (ve["verdict"] == "supports" and not s_bad)) else (
        "contradicts" if vs["verdict"] == "contradicts" else "inconclusive")
    out["H-CASCADE-2"] = {"verdict": v, "llm_in_sample": vs["llm_in_sample"], "clean_holdout": vs["clean_holdout"], "sharpe": vs, "es5": ve}
    for hid, n in (("H-CASCADE-3s", "HALF"), ("H-CASCADE-4", "F3"), ("H-CASCADE-5", "WF")):
        out[hid] = Z.verdict_3a(I["vs"][n], Hh["vs"][n])
    tw = res["trades"]
    w = {}
    for seg in ("llm_in_sample", "clean_holdout"):
        c = tw[seg]["winners_FLAG"]
        if "top_share_in_flagged" not in c:
            w[seg] = "inconclusive"
        elif c["top_share_in_flagged"] < 0.2 and c["p_depleted"] < 0.15:
            w[seg] = "supports"
        elif c["top_share_in_flagged"] > 0.2 and c["p_enriched"] < 0.15:
            w[seg] = "contradicts"
        else:
            w[seg] = "inconclusive"
    ov = "supports" if (w["llm_in_sample"] == "supports" and tw["clean_holdout"]["winners_FLAG"].get("top_share_in_flagged", 1) <= 0.2) else (
        "contradicts" if w["llm_in_sample"] == "contradicts" else "inconclusive")
    cuts = {k: tw["llm_in_sample"][f"TQR_{k}"].get("TQR_removed") for k in ("FLAG", "TIGHT", "HALF", "F3")}
    out["H-CASCADE-W"] = {"verdict": ov, **w, "TQR_removed_is": cuts, "cuts_winners": {k: (v is not None and v > 0.10) for k, v in cuts.items()}}
    return out


if __name__ == "__main__":
    import sys

    r = analyse() if (len(sys.argv) > 1 and sys.argv[1] == "analyse") else run()
    I, Hh = r["segments"]["llm_in_sample"], r["segments"]["clean_holdout"]
    keyv = ["FLAG", "TIGHT", "TIGHT-2.0", "TIGHT-3.0", "HALF", "F3", "WF"]
    print(json.dumps({"verdicts": r["verdicts"], "A0": (I["books"]["A0"]["sharpe"], Hh["books"]["A0"]["sharpe"]),
                      "IS_vs": {n: (round(I["vs"][n]["diff"], 3), round(I["vs"][n]["p_le0"], 3), round(I["vs"][n]["es5"]["diff"], 3), round(I["vs"][n]["es5"]["p_le0"], 3)) for n in keyv},
                      "HO_vs": {n: (round(Hh["vs"][n]["diff"], 3), round(Hh["vs"][n]["es5"]["diff"], 3)) for n in keyv},
                      "placebo": I["placebo_shuffle"], "shift": I["placebo_shift90"], "dsr": r["dsr_FLAG_is"], "wf": r["wf_picks"],
                      "neigh_pos": (r["neigh_share_pos_is"], r["neigh_share_pos_ho"])}, indent=1, default=float))
