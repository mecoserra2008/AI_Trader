"""FUNDR crypto: entry filters / overlays on the spec A (and tsmom_30d) trend book, universe L20 (registered FUNDR block).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/ops/governor.py run --mb 700 --slots light --threads 1 --name fundr_c -- \
        .venv/Scripts/python.exe -W ignore -m ai_trader.research.fundr.crypto           # -> data/research/fundr/crypto.json, daily.npz
    ... -m ai_trader.research.fundr.crypto analyse                                       # statistics from the stored daily.npz

Daily R books summed over the coins, funding included (side-signed settlements over the hold, stress convention).
"""

from __future__ import annotations

import json
from datetime import UTC, datetime

import numpy as np
import polars as pl

from ai_trader.research.fundr import book as B
from ai_trader.research.fundr import data as D
from ai_trader.research.volmon import sizing as Z

OUT = D.OUT
DAY = B.DAY
WALK_START = datetime(2021, 1, 1, tzinfo=UTC)
D_LO = int(WALK_START.timestamp() * 1000) // DAY
D_IS0 = int(datetime(2022, 1, 1, tzinfo=UTC).timestamp() * 1000) // DAY
D_WF0 = int(datetime(2023, 1, 1, tzinfo=UTC).timestamp() * 1000) // DAY
D_CUT = int(datetime(2026, 7, 1, tzinfo=UTC).timestamp() * 1000) // DAY
D_END = int(datetime(2026, 12, 21, tzinfo=UTC).timestamp() * 1000) // DAY      # exclusive: book days through 2026-12-20
SEED, REPS, BLOCK, N_PLACEBO = 20261227, 4000, 20.0, 200
PRIMARY = ("f24", 90, 0.10)
NEIGH = [(sg, w, q) for sg in D.SIGNALS for w in D.WINDOWS for q in (0.05, 0.10, 0.20)]
N_TRIALS_MAIN, N_TRIALS_CONS = 45, 76


def costs() -> tuple[float, float, float]:
    from ai_trader.agent import trend_sleeves as T

    c = T._costs()
    return (c["maker"] + c["peg_slip"]) / 1e4, (c["taker"] + c["slip"]) / 1e4, (c["taker"] + c["slip"]) / 1e4


def vname(sg: str, w: int, q: float) -> str:
    return f"G-{sg}-{w}-q{int(round(q * 100)):02d}"


def coin_inputs(sym: str) -> dict | None:
    s_ms = int(WALK_START.timestamp() * 1000)
    fr = pl.read_parquet(D.MODX / f"{sym}_frame.parquet")
    ft = pl.read_parquet(D.FEAT / f"{sym}.parquet")
    if fr.height != ft.height or not (fr["close_ms"] == ft["close_ms"]).all():
        raise SystemExit(f"{sym}: feature grid != frame grid")
    keep = (fr["close_ms"] >= s_ms).to_numpy()
    fr, ft = fr.filter(pl.Series(keep)), ft.filter(pl.Series(keep))
    if fr.height < 200:
        return None
    p = pl.read_parquet(D.MODX / f"{sym}_path.parquet")
    fu = pl.read_parquet(D.FEAT / f"{sym}_funding.parquet")
    tf = pl.read_parquet(D.FRAMES / f"{sym}.parquet").filter(pl.col("close_ms") >= s_ms)
    tsm = tf.join(fr.select("close_ms"), on="close_ms", how="right")
    cms = fr["close_ms"].to_numpy().astype(np.int64)
    cl = fr["close"].to_numpy().astype(float)
    lr = np.r_[np.nan, np.diff(np.log(cl))]
    vol30 = pl.Series(lr).rolling_std(180, min_samples=90).to_numpy()
    d = {"sym": sym, "cms": cms, "cl": cl, "s": fr["s"].to_numpy().astype(float), "sig": fr["sigma4"].to_numpy().astype(float),
         "path": {k: p[k].to_numpy() for k in p.columns}, "ft": {c: ft[c].to_numpy() for c in ft.columns},
         "f_ev": fu["ev"].to_numpy().astype(np.int64), "f_rate": fu["rate"].to_numpy().astype(float), "vol30": vol30,
         "s_tsm": tsm["s_tsm"].to_numpy().astype(float), "sig_tsm": tsm["sigma4"].to_numpy().astype(float),
         "s_zoo_chk": tsm["s_zoo"].to_numpy().astype(float)}
    ok = np.isfinite(d["s_zoo_chk"]) & np.isfinite(d["s"])
    d["recon_zoo_maxabs"] = float(np.max(np.abs(d["s_zoo_chk"][ok] - d["s"][ok]))) if ok.any() else None
    return d


def daily_arrays(dd: dict[str, dict[int, float]]) -> dict[str, np.ndarray]:
    days = np.arange(D_LO, D_END)
    return {k: np.array([v.get(int(x), 0.0) for x in days]) for k, v in dd.items()}


def run_variant(d: dict, mode: str, masks: tuple[np.ndarray, np.ndarray] | None, base: dict | None, sleeve: str = "zoo") -> tuple[dict, list[dict], int]:
    """mode: A0 | delay | drop | cut | overlay. Returns daily arrays, trade rows, number of skipped entry attempts."""
    c_in, c_out, c_rs = costs()
    s, sig = (d["s"], d["sig"]) if sleeve == "zoo" else (d["s_tsm"], d["sig_tsm"])
    if mode in ("A0", "delay"):
        bl, bs = masks if (mode == "delay" and masks is not None) else (None, None)
        w = B.walk_gated(d["cms"], d["cl"], s, sig, d["path"], bl, bs)
        dd, rows = B.trade_book(w["trades"], w["open"], d["cms"], d["cl"], c_in, c_out, c_rs, d["f_ev"], d["f_rate"])
        return daily_arrays(dd), rows, len(w["skipped"])
    assert base is not None and masks is not None
    tr, op = base["trades"], base["open"]
    items = tr + ([op] if op else [])
    ie = np.array([t["i_entry"] for t in items], dtype=np.int64)
    flag = np.array([(masks[0][i] if t["side"] > 0 else masks[1][i]) for t, i in zip(items, ie, strict=True)], dtype=bool) if len(items) else np.zeros(0, bool)
    if mode == "drop":
        dd, rows = B.trade_book(tr, op, d["cms"], d["cl"], c_in, c_out, c_rs, d["f_ev"], d["f_rate"], m_entry=np.where(flag, 0.0, 1.0))
    elif mode == "cut":
        dd, rows = B.trade_book(tr, op, d["cms"], d["cl"], c_in, c_out, c_rs, d["f_ev"], d["f_rate"], m_entry=np.where(flag, 0.5, 1.0))
    else:
        dd, rows = B.trade_book(tr, op, d["cms"], d["cl"], c_in, c_out, c_rs, d["f_ev"], d["f_rate"], cut_mask=masks)
    for r, f in zip(rows, flag, strict=True):
        r["flag"] = bool(f)
    return daily_arrays(dd), rows, int(flag.sum())


def masks_for(d: dict, key: str, override: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    ft = d["ft"]
    if key.startswith("G-"):
        _, sg, w, qq = key.split("-")
        pct = override if override is not None else ft[f"pct_{sg}_{w}"]
        return B.crowd_masks(pct, int(qq[1:]) / 100)
    if key == "GUARD":
        neg = np.asarray(ft["neg"], bool)
        return np.zeros(len(neg), bool), neg
    if key == "LS":
        return B.ls_masks(ft["ls_z"], 1.5)
    if key == "OI":
        bl, bs = B.crowd_masks(ft[f"pct_{PRIMARY[0]}_{PRIMARY[1]}"], PRIMARY[2])
        up = np.nan_to_num(ft["dloi24"], nan=-1.0) > 0
        return bl & up, bs & up
    raise KeyError(key)


def specs() -> dict[str, tuple[str, str, str]]:
    """name -> (sleeve, mode, mask key)."""
    p = vname(*PRIMARY)
    v = {"A0": ("zoo", "A0", ""), "G1": ("zoo", "delay", p), "G1-drop": ("zoo", "drop", p), "G1-cut": ("zoo", "cut", p),
         "GUARD": ("zoo", "delay", "GUARD"), "GUARD-drop": ("zoo", "drop", "GUARD"), "LS": ("zoo", "delay", "LS"),
         "OI": ("zoo", "delay", "OI"), "O5": ("zoo", "overlay", p), "T-A0": ("tsm", "A0", ""), "T-G1": ("tsm", "delay", p)}
    for sg, w, q in NEIGH:
        n = vname(sg, w, q)
        if n != p:
            v[n] = ("zoo", "delay", n)
    return v


def run() -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    sp = specs()
    nd = D_END - D_LO
    S = len(D.L20)
    per = {k: np.zeros((S, nd)) for k in sp}
    fund = {k: np.zeros((S, nd)) for k in sp}
    plac_shift = np.zeros((S, nd))
    plac = np.zeros((N_PLACEBO, nd))
    rng = np.random.default_rng(SEED)
    trades_out: dict[str, list] = {"A0": [], "G1": [], "G1-drop": [], "O5": [], "GUARD": [], "T-A0": [], "T-G1": []}
    info = {}
    p = vname(*PRIMARY)
    for si, sym in enumerate(D.L20):
        d = coin_inputs(sym)
        if d is None:
            continue
        bases = {}
        info[sym] = {"recon_zoo_maxabs": d["recon_zoo_maxabs"], "skipped": {}}
        for name in ("A0", "T-A0"):
            sl = sp[name][0]
            s, sig = (d["s"], d["sig"]) if sl == "zoo" else (d["s_tsm"], d["sig_tsm"])
            bases[sl] = B.walk_gated(d["cms"], d["cl"], s, sig, d["path"])
        for name, (sl, mode, key) in sp.items():
            mk = masks_for(d, key) if key else None
            arr, rows, nskip = run_variant(d, mode, mk, bases[sl], sl)
            per[name][si], fund[name][si] = arr["pnl"], arr["fund"]
            info[sym]["skipped"][name] = nskip
            if name in trades_out:
                for r in rows:
                    r["sym"] = sym
                    if mode in ("A0", "delay"):
                        r["flag"] = bool(mk[0][r["i_entry"]] if r["side"] > 0 else mk[1][r["i_entry"]]) if mk else None
                trades_out[name].extend(rows)
        # A0 trades flagged by the primary gate (for the winners check)
        mk = masks_for(d, p)
        for r in [x for x in trades_out["A0"] if x["sym"] == sym]:
            r["flag_G1"] = bool(mk[0][r["i_entry"]] if r["side"] > 0 else mk[1][r["i_entry"]])
            r["flag_GUARD"] = bool(r["side"] < 0 and d["ft"]["neg"][r["i_entry"]])
        for r in [x for x in trades_out["T-A0"] if x["sym"] == sym]:
            r["flag_G1"] = bool(mk[0][r["i_entry"]] if r["side"] > 0 else mk[1][r["i_entry"]])
        # placebos of the primary (delay walk)
        pct = d["ft"][f"pct_{PRIMARY[0]}_{PRIMARY[1]}"]
        arr, _, _ = run_variant(d, "delay", masks_for(d, p, B.shift_days(d["cms"], pct, 90)), None)
        plac_shift[si] = arr["pnl"]
        for k in range(N_PLACEBO):
            sh = B.regime_shuffle(d["cms"], pct, d["s"], d["vol30"], rng)
            arr, _, _ = run_variant(d, "delay", masks_for(d, p, sh), None)
            plac[k] += arr["pnl"]
        print(sym, "done", {k: info[sym]["skipped"][k] for k in ("G1", "GUARD", "LS", "O5")}, flush=True)
        del d
    np.savez_compressed(OUT / "daily.npz", days=np.arange(D_LO, D_END), syms=np.array(D.L20), placebo=plac, placebo_shift=plac_shift,
                        **{f"pnl__{k}": v for k, v in per.items()}, **{f"fund__{k}": v for k, v in fund.items()})
    for k, rows in trades_out.items():
        if rows:
            pl.DataFrame(rows, infer_schema_length=None).write_parquet(OUT / f"trades_{k}.parquet")
    (OUT / "run_info.json").write_text(json.dumps(info, indent=1, default=float), encoding="utf-8")
    return analyse()


# ------------------------------------------------------------------------------------------------------------- statistics
def segs(days: np.ndarray) -> dict[str, np.ndarray]:
    return {"llm_in_sample": (days >= D_IS0) & (days < D_CUT), "clean_holdout": (days >= D_CUT) & (days < D_END)}


def tuw(x: np.ndarray) -> dict:
    c = np.cumsum(x)
    pk = np.maximum.accumulate(np.r_[0.0, c])[1:]
    under = c < pk - 1e-12
    longest, cur = 0, 0
    for u in under:
        cur = cur + 1 if u else 0
        longest = max(longest, cur)
    return {"share_days_under_water": float(under.mean()), "longest_days": int(longest)}


def book_stats(x: np.ndarray) -> dict:
    o = Z.summary(x)
    if len(x) >= 20:
        o.update(tuw(x))
        o["cvar1"] = Z.es(x, 0.01)
    return o


def per_coin(z, name: str, base: str, m: np.ndarray) -> dict:
    a, b = z[f"pnl__{name}"], z[f"pnl__{base}"]
    diffs = {}
    for i, s in enumerate(z["syms"]):
        if b[i][m].std() > 0 and a[i][m].std() > 0:
            diffs[str(s)] = Z.sharpe(a[i][m]) - Z.sharpe(b[i][m])
    from scipy.stats import binom

    v = np.array(list(diffs.values()))
    nz = v[np.abs(v) > 1e-12]
    k, n = int((nz > 0).sum()), int(len(nz))
    return {"diffs": diffs, "n_pos": k, "n": n, "p_binom_one": float(binom.sf(k - 1, n, 0.5)) if n else None}


def wf_select(tot: dict[str, np.ndarray], days: np.ndarray) -> dict:
    """Purged walk-forward: each period, pick among A0 and the 18 neighbourhood configs the one with the highest Sharpe
    difference to A0 on book days [2022-01-01, period start - 30 days); apply it in the period."""
    cands = ["A0"] + [vname(*c) if vname(*c) != vname(*PRIMARY) else "G1" for c in NEIGH]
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
    ftot = {n: z[f"fund__{n}"].sum(0) for n in names}
    six = [list(z["syms"]).index(s) for s in D.COINS6]
    tot6 = {n: z[f"pnl__{n}"][six].sum(0) for n in names}
    wf = wf_select(tot, days)
    tot["WF"] = wf["stream"]
    sg = segs(days)
    res = {"ts": datetime.now(UTC).isoformat(timespec="seconds"), "n_trials": [N_TRIALS_MAIN, N_TRIALS_CONS], "wf_picks": wf["picks"], "segments": {}}
    for seg, m in sg.items():
        idx = Z.sb_indices(int(m.sum()), REPS, BLOCK, SEED)
        o = {"books": {}, "vs": {}, "vs6": {}, "funding_R": {n: float(ftot[n][m].sum()) for n in names}}
        for n in tot:
            o["books"][n] = book_stats(tot[n][m])
        base_of = lambda n: "T-A0" if n.startswith("T-") else "A0"  # noqa: E731
        for n in tot:
            if n in ("A0", "T-A0"):
                continue
            b = base_of(n)
            o["vs"][n] = Z.paired(tot[n][m], tot[b][m], Z.sharpe, idx)
            o["vs"][n]["nw_t_diff"] = Z.nw_t(tot[n][m] / tot[n][m].std(ddof=1) - tot[b][m] / tot[b][m].std(ddof=1))
            o["vs"][n]["es5_diff"] = Z.es(tot[n][m]) - Z.es(tot[b][m])
            o["vs"][n]["maxdd_diff"] = Z.max_dd_sum(tot[n][m]) - Z.max_dd_sum(tot[b][m])
            if n in tot6:
                o["vs6"][n] = Z.paired(tot6[n][m], tot6[b][m], Z.sharpe, idx[:1000])
        a0 = Z.sharpe(tot["A0"][m])
        pdist = np.array([Z.sharpe(p[m]) - a0 for p in z["placebo"]])
        real = o["vs"]["G1"]["diff"]
        o["placebo_shuffle"] = {"real": real, "mean": float(pdist.mean()), "q85": float(np.quantile(pdist, 0.85)), "q95": float(np.quantile(pdist, 0.95)),
                                "p": float(np.mean(pdist >= real)), "n": int(len(pdist))}
        o["placebo_shift90"] = Z.sharpe(z["placebo_shift"].sum(0)[m]) - a0
        o["per_coin_G1"] = per_coin(z, "G1", "A0", m)
        o["per_coin_GUARD"] = per_coin(z, "GUARD", "A0", m)
        o["per_coin_O5"] = per_coin(z, "O5", "A0", m)
        res["segments"][seg] = o
    m = sg["llm_in_sample"]
    trials = [n for n in names if n.startswith("G") or n in ("LS", "OI", "O5")]
    srs = np.array([tot[n][m].mean() / tot[n][m].std(ddof=1) for n in trials])
    res["dsr_G1_is"] = {str(N): deflated_sharpe(tot["G1"][m], N, float(srs.var(ddof=1)), periods=365) for N in (N_TRIALS_MAIN, N_TRIALS_CONS)}
    res["dsr_A0_is"] = {str(N): deflated_sharpe(tot["A0"][m], N, float(srs.var(ddof=1)), periods=365) for N in (N_TRIALS_MAIN, N_TRIALS_CONS)}
    res["per_year_sharpe"] = {n: {str(y): Z.sharpe(tot[n][(days >= _d(y)) & (days < min(_d(y + 1), D_END))]) for y in range(2022, 2027)}
                              for n in ("A0", "G1", "G1-drop", "GUARD", "O5", "LS")}
    res["trades"] = trade_diagnostics()
    res["verdicts"] = verdicts(res)
    (OUT / "crypto.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    return res


def _d(y: int) -> int:
    return int(datetime(y, 1, 1, tzinfo=UTC).timestamp() * 1000) // DAY


def trade_diagnostics() -> dict:
    out = {}
    cut = D_CUT * DAY
    lo = D_IS0 * DAY
    a0 = pl.read_parquet(OUT / "trades_A0.parquet").filter(pl.col("closed"))
    o5 = pl.read_parquet(OUT / "trades_O5.parquet").filter(pl.col("closed"))
    g1 = pl.read_parquet(OUT / "trades_G1.parquet").filter(pl.col("closed"))
    ta = pl.read_parquet(OUT / "trades_T-A0.parquet").filter(pl.col("closed"))
    for seg, (a, b) in (("llm_in_sample", (lo, cut)), ("clean_holdout", (cut, D_END * DAY))):
        x = a0.filter((pl.col("entry_ms") >= a) & (pl.col("entry_ms") < b))
        r, f = x["r"].to_numpy(), x["flag_G1"].to_numpy()
        o = {"A0_n": int(x.height), "A0_mean_R": float(r.mean()) if len(r) else None, "winners_G1": B.winners_check(r, f),
             "winners_GUARD": B.winners_check(r, x["flag_GUARD"].to_numpy())}
        # payer measured on trades: funding R per trade, flagged vs not
        fr = x["fund_r"].to_numpy()
        o["funding_R_per_trade"] = {"flagged": float(fr[f].mean()) if f.any() else None, "unflagged": float(fr[~f].mean()) if (~f).any() else None,
                                    "flagged_ex_funding_R": float((r - fr)[f].mean()) if f.any() else None,
                                    "unflagged_ex_funding_R": float((r - fr)[~f].mean()) if (~f).any() else None}
        for side, nm in ((1, "long"), (-1, "short")):
            sm = x["side"].to_numpy() == side
            o[f"G1_{nm}"] = {"n": int(sm.sum()), "n_flag": int((f & sm).sum()), "mean_R_flag": float(r[f & sm].mean()) if (f & sm).any() else None,
                             "mean_R_unflag": float(r[~f & sm].mean()) if (~f & sm).any() else None}
        y = o5.filter((pl.col("entry_ms") >= a) & (pl.col("entry_ms") < b))
        if y.height == x.height:
            o["winners_O5"] = B.winners_check(r, y["cut"].to_numpy())
            o["O5_R_change_on_cut"] = float((y["r"].to_numpy() - r)[y["cut"].to_numpy()].sum())
        gg = g1.filter((pl.col("entry_ms") >= a) & (pl.col("entry_ms") < b))
        o["G1_n"], o["G1_mean_R"] = int(gg.height), float(gg["r"].mean()) if gg.height else None
        # base top-quintile winners whose entry the delay walk removed or moved (no G1 trade with the same sym/side/entry)
        thr = np.quantile(r, 0.8) if len(r) else 0
        wins = x.filter(pl.col("r") >= thr).select("sym", "side", "entry_ms", "r")
        kept = wins.join(gg.select("sym", "side", "entry_ms"), on=["sym", "side", "entry_ms"], how="semi")
        o["G1_base_winners"] = {"n": int(wins.height), "kept_same_entry": int(kept.height), "R_of_winners": float(wins["r"].sum()),
                                "R_of_kept": float(kept["r"].sum())}
        t = ta.filter((pl.col("entry_ms") >= a) & (pl.col("entry_ms") < b))
        o["winners_T_G1"] = B.winners_check(t["r"].to_numpy(), t["flag_G1"].to_numpy())
        out[seg] = o
    return out


def verdicts(res: dict) -> dict:
    I, Hh = res["segments"]["llm_in_sample"], res["segments"]["clean_holdout"]
    out = {}
    v1 = Z.verdict_3a(I["vs"]["G1"], Hh["vs"]["G1"])
    gate = I["placebo_shuffle"]["p"] < 0.15 and I["vs"]["G1"]["diff"] > I["placebo_shift90"]
    if v1["verdict"] == "supports" and not gate:
        v1 = dict(v1, verdict="inconclusive", note="section-3a test passed but the placebo gate failed")
    if v1["llm_in_sample"] == "supports" and not gate:
        v1["llm_in_sample"] = "inconclusive"
    out["H-FUNDR-1"] = dict(v1, placebo_gate=gate)
    for hid, n in (("H-FUNDR-2", "G1-drop"), ("H-FUNDR-3", "G1-cut"), ("H-FUNDR-4", "GUARD"), ("H-FUNDR-5", "LS"), ("H-FUNDR-6", "O5"),
                   ("H-FUNDR-10", "T-G1"), ("H-FUNDR-11", "WF")):
        out[hid] = Z.verdict_3a(I["vs"][n], Hh["vs"][n])
    tw = res["trades"]
    w = {}
    for seg in ("llm_in_sample", "clean_holdout"):
        c = tw[seg]["winners_G1"]
        if "top_share_in_flagged" not in c:
            w[seg] = "inconclusive"
        elif c["top_share_in_flagged"] < 0.2 and c["p_depleted"] < 0.15:
            w[seg] = "supports"
        elif c["top_share_in_flagged"] > 0.2 and c["p_enriched"] < 0.15:
            w[seg] = "contradicts"
        else:
            w[seg] = "inconclusive"
    ov = "supports" if (w["llm_in_sample"] == "supports" and tw["clean_holdout"]["winners_G1"].get("top_share_in_flagged", 1) <= 0.2) else (
        "contradicts" if w["llm_in_sample"] == "contradicts" else "inconclusive")
    out["H-FUNDR-8"] = {"verdict": ov, **w}
    return out


if __name__ == "__main__":
    import sys

    r = analyse() if (len(sys.argv) > 1 and sys.argv[1] == "analyse") else run()
    I, Hh = r["segments"]["llm_in_sample"], r["segments"]["clean_holdout"]
    print(json.dumps({"verdicts": r["verdicts"], "IS": {n: (round(b["sharpe"], 3), round(b["max_dd"], 1)) for n, b in I["books"].items()},
                      "HO": {n: round(b["sharpe"], 3) for n, b in Hh["books"].items()},
                      "IS_vs": {n: (round(v["diff"], 3), round(v["p_le0"], 3)) for n, v in I["vs"].items()},
                      "HO_vs": {n: (round(v["diff"], 3), round(v["p_le0"], 3)) for n, v in Hh["vs"].items()},
                      "placebo": I["placebo_shuffle"], "shift": I["placebo_shift90"], "dsr": r["dsr_G1_is"], "wf": r["wf_picks"]}, indent=1, default=float))
