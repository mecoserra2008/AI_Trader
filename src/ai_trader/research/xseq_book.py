"""XSEQ stage 2 (H-XSEQ-S1): index-hedged quintile L/S on the U_BY names (Bybit US stock perps), fills at the D+1 open.

    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.xseq_book run     # -> data/research/xseq/book.json, book_daily.parquet

Runs only if the registered gate opens (>= 1 llm_in_sample 'supports' among H-XSEQ-1..3; data/research/xseq/stats.json).
Book: EW top / bottom quintile (0.5 / 0.5 gross) of the signal among the U_BY members of U_US at D, hedged with QQQ by the
trailing 252-session beta of the names; daily open-to-open marks inside each holding period; rebalance turnover vs drifted
weights. Costs per side: taker 5.5 bp + DCXT half-spread at the perp's median turnover (maker 2.0 bp, no spread, as a
sensitivity). Funding: realised 8 h prints while the perp exists (long pays, short receives), else 10 %/yr on long notional.
Segments by mark date (llm_in_sample before 2026-07-01). U_US reference: same construction on all U_US names, hedged with the
VW index over the same window (idx_fwd), 5 bp per side, per-period returns. Research only: no orders, never SPY.
"""

from __future__ import annotations

import json
import math
import sys
from datetime import UTC, datetime

import numpy as np
import polars as pl

from ai_trader.research.econ_gate import deflated_sharpe, pbo_cscv, stationary_bootstrap_idx
from ai_trader.research import fundx_data as FD
from ai_trader.research.fundx_panel import ffill
from ai_trader.research.fundx_signals import nw_t
from ai_trader.research.xseq_data import OUT, QQQ_ID
from ai_trader.research.xseq_stats import p_one

TAKER, MAKER = 5.5e-4, 2.0e-4
CARRY = 0.10
CASH = 5e-4
CUT = np.datetime64("2026-07-01")
SIGNALS = ["score", "mom", "resmom", "ind", "rev_idx", "rsi_idx", "rsi_sec"]
REBAL = ["W", "M"]


def sig_sign(stats_: dict) -> dict[str, int]:
    """Direction of each single signal: momentum family long-high (registered); reversal / RSI by their IS FM sign."""
    s = {"score": 1, "mom": 1, "resmom": 1, "ind": 1}
    for k in ("rev_idx", "rsi_idx", "rsi_sec"):
        v = stats_["H-XSEQ-2"]["signals"][k]["llm_in_sample"]["fm"]
        s[k] = 1 if v > 0 else -1
    return s


def funding_table(days: np.ndarray) -> tuple[dict[str, np.ndarray], dict[str, int]]:
    """Per symbol: summed funding rate per open-to-open day interval (days[t-1], days[t]]; launch day index."""
    pc = json.loads((OUT / "perp_costs.json").read_text(encoding="utf-8"))
    f = pl.read_parquet(OUT / "funding.parquet")
    dms = days.astype("datetime64[D]").astype("datetime64[ms]").astype(np.int64) + 13 * 3_600_000 + 30 * 60_000  # ~ US open in UTC
    out, launch = {}, {}
    for s, r in pc["symbols"].items():
        launch[s] = int(np.searchsorted(dms, r["launch_ms"]))
        g = f.filter(pl.col("sym") == s)
        a = np.zeros(len(days))
        if g.height:
            pos = np.searchsorted(dms, g["ts"].to_numpy(), side="left")       # print in (dms[t-1], dms[t]] -> interval t
            ok = (pos > 0) & (pos < len(days))
            np.add.at(a, pos[ok], g["rate"].to_numpy()[ok])
        out[s] = a
    return out, launch


def build_book(rows: pl.DataFrame, sig: str, sign: int, rebal_rows: list[int], lo: np.ndarray, col: dict, qcol: int, days: np.ndarray,
               cost: dict, fund: dict, launch: dict, maker: bool = False) -> dict:
    """Daily marks of one variant. rows: (D-row, security, signal, beta_q, bybit) at the rebalance dates."""
    nd = len(days)
    gross = np.zeros(nd)
    costs = np.zeros(nd)
    fnd = np.zeros(nd)
    active = np.zeros(nd, bool)
    prev_w: dict[str, float] = {}
    prev_h = 0.0
    sym_prev: dict[str, str] = {}
    cal = np.r_[0, np.diff(days.astype("datetime64[D]").astype(np.int64))].astype(float)
    hq = cost["QQQUSDT"]
    rb = rows.filter(pl.col(sig).is_finite())
    by_d = {d: g for (d,), g in rb.group_by(["d_i"])}
    for j, d in enumerate(rebal_rows):
        g = by_d.get(d)
        k0 = d + 1
        k1 = (rebal_rows[j + 1] + 1) if j + 1 < len(rebal_rows) else None
        if k1 is None or k1 >= nd or g is None or g.height < 10:
            continue
        g = g.filter(pl.Series(np.isfinite(lo[k0, [col[s] for s in g["security_id"].to_list()]])))
        if g.height < 10:
            continue
        x = g[sig].to_numpy() * sign
        r = np.argsort(np.argsort(x)) / (len(x) - 1)
        lng, sht = r >= 0.8, r <= 0.2
        sids = g["security_id"].to_numpy()
        syms = g["bybit"].to_numpy()
        w = np.zeros(len(x))
        w[lng] = 0.5 / lng.sum()
        w[sht] = -0.5 / sht.sum()
        bq = g["beta_q"].to_numpy()
        bq = np.where(np.isfinite(bq), bq, np.nanmedian(bq))
        h = -float(w @ bq)
        sel = w != 0
        sids, syms, w = sids[sel], syms[sel], w[sel]
        cc = np.array([col[s] for s in sids])
        path = lo[k0:k1 + 1, cc] - lo[k0, cc][None, :]
        rel = np.exp(path)
        relq = np.exp(lo[k0:k1 + 1, qcol] - lo[k0, qcol])
        V = rel @ w - w.sum() + h * (relq - 1)
        nav = 1 + V
        dret = nav[1:] / nav[:-1] - 1
        gross[k0 + 1:k1 + 1] += dret
        active[k0 + 1:k1 + 1] = True
        # rebalance costs at k0 vs the drifted previous book
        new = dict(zip(sids, w, strict=True))
        names = set(new) | set(prev_w)
        sym_of = sym_prev | dict(zip(sids, syms, strict=True))
        c = 0.0
        for s in names:
            dw = abs(new.get(s, 0.0) - prev_w.get(s, 0.0))
            if dw == 0:
                continue
            hs = 0.0 if maker else cost.get(sym_of.get(s), {}).get("half_spread_bp", np.nan)
            hs = 0.0 if maker else (hs if np.isfinite(hs) else 5.6)
            c += dw * ((MAKER if maker else TAKER) + hs * 1e-4)
        c += abs(h - prev_h) * ((MAKER if maker else TAKER) + (0.0 if maker else hq["half_spread_bp"] * 1e-4))
        costs[k0 + 1] += c
        sym_prev = sym_of
        # funding over each day of the holding period (start weights)
        for i, s in enumerate(syms):
            for t in range(k0 + 1, k1 + 1):
                if t >= launch.get(s, 10**9) and s in fund:
                    fnd[t] -= w[i] * fund[s][t]
                elif w[i] > 0:
                    fnd[t] -= w[i] * CARRY * cal[t] / 365
        for t in range(k0 + 1, k1 + 1):
            if t >= launch.get("QQQUSDT", 10**9):
                fnd[t] -= h * fund["QQQUSDT"][t]
            elif h > 0:
                fnd[t] -= h * CARRY * cal[t] / 365
        drift = w * rel[-1] / nav[-1]
        prev_w = dict(zip(sids, drift, strict=True))
        prev_h = h * relq[-1] / nav[-1]
    net = gross - costs + fnd
    return {"gross": gross, "cost": costs, "funding": fnd, "net": net, "active": active}


def agg(days: np.ndarray, x: np.ndarray, active: np.ndarray, freq: str) -> pl.DataFrame:
    d = pl.DataFrame({"date": days.astype("datetime64[D]"), "x": x, "a": active}).filter(pl.col("a"))
    key = pl.col("date").dt.truncate("1w") if freq == "W" else pl.col("date").dt.truncate("1mo")
    return d.group_by(key.alias("p")).agg(((pl.col("x") + 1).product() - 1).alias("r"), pl.col("date").min().alias("d0")).sort("p")


def seg_stats(w: pl.DataFrame) -> dict:
    out = {}
    for seg, sub in (("llm_in_sample", w.filter(pl.col("d0") < CUT)), ("clean_holdout", w.filter(pl.col("d0") >= CUT))):
        r = sub["r"].to_numpy()
        m, t, n = nw_t(r, 4)
        out[seg] = {"weeks": n, "mean_week": m, "t": t, "p_one": p_one(t, n),
                    "sharpe_ann": float(r.mean() / r.std(ddof=1) * math.sqrt(52)) if n > 2 and r.std() > 0 else float("nan")}
    return out


def paired_boot(a: np.ndarray, b: np.ndarray, B: int = 5000, block: float = 4.0, seed: int = 20261221) -> dict:
    d = a - b
    rng = np.random.default_rng(seed)
    n = len(d)
    ms = np.array([d[stationary_bootstrap_idx(n, block, rng)].mean() for _ in range(B)])
    return {"diff_mean_week": float(d.mean()), "p_le_0": float((ms <= 0).mean()), "n": n}


def us_reference(df: pl.DataFrame, sig: str, sign: int) -> dict:
    """U_US quintile L/S hedged with the VW index (idx_fwd) by beta_i; 5 bp per side on traded weight; per-period returns."""
    rows, prev = [], {}
    for (d,), g in df.filter(pl.col(sig).is_finite() & pl.col("r_fwd").is_finite()).sort("D").group_by(["D"], maintain_order=True):
        if g.height < 100:
            continue
        x = g[sig].to_numpy() * sign
        r = np.argsort(np.argsort(x)) / (len(x) - 1)
        w = np.where(r >= 0.8, 0.5 / (r >= 0.8).sum(), np.where(r <= 0.2, -0.5 / (r <= 0.2).sum(), 0.0))
        R = np.exp(g["r_fwd"].to_numpy()) - 1
        bi = g["beta_i"].to_numpy()
        bi = np.where(np.isfinite(bi), bi, np.nanmedian(bi))
        h = -float(w @ bi)
        ri = math.exp(g["idx_fwd"][0]) - 1
        gross = float(w @ R) + h * ri
        sid = g["security_id"].to_numpy()
        new = {s: v for s, v in zip(sid, w, strict=True) if v != 0}
        to = sum(abs(new.get(s, 0) - prev.get(s, 0)) for s in set(new) | set(prev))
        net = gross - CASH * to
        nav = 1 + gross
        prev = {s: v * (1 + R[i]) / nav for i, (s, v) in enumerate(zip(sid, w, strict=True)) if v != 0}
        rows.append({"D": d, "seg": g["seg"][0], "gross": gross, "net": net, "to": to})
    return {"rows": rows}


def run() -> dict:
    st = json.loads((OUT / "stats.json").read_text(encoding="utf-8"))
    if not st.get("gate_S1"):
        print("S1 gate closed: no llm_in_sample 'supports' among H-XSEQ-1..3; stage 2 not run (registered).")
        return {"gate": False}
    signs = sig_sign(st)
    v3 = st["H-XSEQ-3"]["verdict"]["llm_in_sample"] == "supports"
    if v3:
        primary = "score"
    else:
        cand = []
        for lab, sg in (("a", "mom"), ("b", "resmom"), ("c", "ind")):
            for w in ("vw", "ew"):
                cand.append((st["H-XSEQ-1"]["cells"][f"{lab}_{w}"]["llm_in_sample"]["holm_p"], sg))
        for sg in ("rev_idx", "rev_sec", "rsi_idx", "rsi_sec"):
            cand.append((st["H-XSEQ-2"]["signals"][sg]["llm_in_sample"]["holm_p"], sg))
        primary = min(c for c in cand if c[0] < 0.05)[1]
    cols = ["D", "d_i", "k0", "k1", "seg", "security_id", "bybit", "beta_q", "beta_i", "r_fwd", "idx_fwd"] + [s_ for s_ in SIGNALS if s_ != "score"]
    mon = pl.scan_parquet(OUT / "monthly.parquet").select(cols).filter(pl.col("bybit").is_not_null()).collect()
    wk = pl.scan_parquet(OUT / "weekly.parquet").select(cols).filter(pl.col("bybit").is_not_null()).collect()
    me_all = sorted(pl.scan_parquet(OUT / "monthly.parquet").select("d_i").unique().collect()["d_i"].to_list())
    we_all = sorted(pl.scan_parquet(OUT / "weekly.parquet").select("d_i").unique().collect()["d_i"].to_list())
    z = np.load(FD.OUT / "mats.npz")
    days, ids = z["days"], z["ids"]
    full = {s_: i for i, s_ in enumerate(ids.tolist())}
    by_ids = sorted(set(mon.filter(pl.col("bybit").is_not_null())["security_id"].unique().to_list()) | {QQQ_ID})
    fc = np.array([full[s_] for s_ in by_ids])
    la = ffill(z["ladj"][:, fc])
    del z
    lo_raw = np.load(OUT / "lopen.npy", mmap_mode="r")[:, fc]
    lo = ffill(np.where(np.isfinite(lo_raw), lo_raw, la))
    del lo_raw, la
    col = {s_: i for i, s_ in enumerate(by_ids)}
    qcol = col[QQQ_ID]
    pred = {k: pl.scan_parquet(OUT / f).filter(pl.col("bybit").is_not_null()).select("d_i", "security_id", pl.col("pred").alias("score")).collect()
            for k, f in (("M", "pred_h21.parquet"), ("W", "pred_h5.parquet"))}
    pc = json.loads((OUT / "perp_costs.json").read_text(encoding="utf-8"))["symbols"]
    fund, launch = funding_table(days)
    res = {"primary": primary, "signs": signs, "variants": {}}
    daily = {}
    for rb in REBAL:
        base = (mon if rb == "M" else wk).join(pred[rb], on=["d_i", "security_id"], how="left")
        by = base
        rebal_rows = me_all if rb == "M" else we_all
        for sg in SIGNALS:
            name = f"{sg}_{rb}"
            bk = build_book(by, sg, signs[sg], rebal_rows, lo, col, qcol, days, pc, fund, launch)
            daily[name] = bk
            wser = agg(days, bk["net"], bk["active"], "W")
            res["variants"][name] = {"net": seg_stats(wser),
                                     "gross": seg_stats(agg(days, bk["gross"], bk["active"], "W")),
                                     "decomp_IS_pct_yr": {k: float(bk[k][bk["active"] & (days < CUT)].mean() * 252 * 100) for k in ("gross", "cost", "funding", "net")},
                                     "decomp_HO_pct_yr": {k: float(bk[k][bk["active"] & (days >= CUT)].mean() * 252 * 100) if (bk["active"] & (days >= CUT)).any() else None
                                                          for k in ("gross", "cost", "funding", "net")}}
            if sg == primary:
                mk = build_book(by, sg, signs[sg], rebal_rows, lo, col, qcol, days, pc, fund, launch, maker=True)
                res["variants"][name]["maker_sensitivity"] = seg_stats(agg(days, mk["net"], mk["active"], "W"))
            print(name, res["variants"][name]["net"]["llm_in_sample"], flush=True)
    # baseline: EW U_BY basket hedged with QQQ by beta (monthly rebalance, same costs)
    by_m = mon.filter(pl.col("bybit").is_not_null()).with_columns(pl.lit(1.0).alias("one"))
    base_bk = baseline_book(by_m, me_all, lo, col, qcol, days, pc, fund, launch)
    daily["baseline"] = base_bk
    res["baseline"] = {"net": seg_stats(agg(days, base_bk["net"], base_bk["active"], "W"))}
    # selection statistics on the registered primary (weekly and monthly rebalance both reported; the better IS Sharpe is
    # the selected one and DSR counts all 14 variants)
    names = list(res["variants"])
    wk_is = {n: agg(days, daily[n]["net"], daily[n]["active"], "W").filter(pl.col("d0") < CUT) for n in names}
    srs = np.array([w["r"].mean() / w["r"].std(ddof=1) for w in wk_is.values() if w.height > 20])
    cands = [f"{primary}_W", f"{primary}_M"]
    sel = max(cands, key=lambda n: res["variants"][n]["net"]["llm_in_sample"]["sharpe_ann"])
    x = wk_is[sel]["r"].to_numpy()
    res["dsr"] = deflated_sharpe(x, len(names), float(np.var(srs, ddof=1)), periods=52)
    mo = {n: agg(days, daily[n]["net"], daily[n]["active"], "M").filter(pl.col("d0") < CUT).select("p", pl.col("r").alias(n)) for n in names}
    mm = None
    for n in names:
        mm = mo[n] if mm is None else mm.join(mo[n], on="p", how="inner")
    res["pbo"] = pbo_cscv(mm.drop("p").to_numpy(), blocks=16)
    res["pbo"]["months"] = mm.height
    a = agg(days, daily[sel]["net"], daily[sel]["active"], "W")
    b = agg(days, base_bk["net"], base_bk["active"], "W")
    j = a.join(b, on="p", suffix="_b").filter(pl.col("d0") < CUT)
    res["vs_baseline_IS"] = paired_boot(j["r"].to_numpy(), j["r_b"].to_numpy())
    jh = a.join(b, on="p", suffix="_b").filter(pl.col("d0") >= CUT)
    res["vs_baseline_HO"] = {"diff_mean_week": float((jh["r"] - jh["r_b"]).mean()) if jh.height else None, "weeks": jh.height}
    is_ = res["variants"][sel]["net"]["llm_in_sample"]
    ho = res["variants"][sel]["net"]["clean_holdout"]
    c = {"is_holm": bool(is_["mean_week"] > 0 and is_["p_one"] < 0.05), "dsr": bool(res["dsr"].get("dsr", 0) >= 0.95),
         "pbo": bool(np.isfinite(res["pbo"]["pbo"]) and res["pbo"]["pbo"] < 0.5), "beats": bool(res["vs_baseline_IS"]["p_le_0"] < 0.05),
         "ho": bool(ho["mean_week"] > 0 and np.isfinite(ho["t"]) and ho["t"] >= 1)}
    all_neg_is = all(res["variants"][n]["net"]["llm_in_sample"]["mean_week"] <= 0 for n in names)
    all_neg_ho = all((res["variants"][n]["net"]["clean_holdout"]["mean_week"] or 0) <= 0 for n in names)
    v_is = "supports" if (c["is_holm"] and c["dsr"] and c["pbo"] and c["beats"]) else ("contradicts" if all_neg_is else "inconclusive")
    v_ho = "supports" if (v_is == "supports" and c["ho"]) else ("contradicts" if all_neg_ho else "inconclusive")
    res.update({"selected": sel, "checks": c, "all_variants_is_le_0": all_neg_is, "all_variants_ho_le_0": all_neg_ho,
                "n_variants_is_gt_0": int(sum(res["variants"][n]["net"]["llm_in_sample"]["mean_week"] > 0 for n in names)),
                "verdict": {"llm_in_sample": v_is, "clean_holdout": v_ho}})
    res["generated"] = datetime.now(UTC).isoformat(timespec="seconds")
    out = pl.DataFrame({"date": days.astype("datetime64[D]"), **{f"{n}_{k}": daily[n][k] for n in daily for k in ("net",)}})
    out.write_parquet(OUT / "book_daily.parquet")
    (OUT / "book.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    print("S1", sel, res["verdict"], c, flush=True)
    return res


def reference(rb: str) -> dict:
    """U_US reference of the selected signal (own process for memory); merged into book.json."""
    b = json.loads((OUT / "book.json").read_text(encoding="utf-8"))
    primary, sign = b["primary"], b["signs"][b["primary"]]
    f, pf = ("monthly.parquet", "pred_h21.parquet") if rb == "M" else ("weekly.parquet", "pred_h5.parquet")
    cols = ["D", "d_i", "seg", "security_id", "r_fwd", "idx_fwd", "beta_i"] + ([primary] if primary != "score" else [])
    df = pl.read_parquet(OUT / f, columns=cols)
    if primary == "score":
        df = df.join(pl.read_parquet(OUT / pf, columns=["d_i", "security_id", "pred"]).rename({"pred": "score"}), on=["d_i", "security_id"], how="inner")
    rr = pl.DataFrame(us_reference(df, primary, sign)["rows"])
    del df
    ppy = 12 if rb == "M" else 52
    ref = {}
    for seg in ("llm_in_sample", "clean_holdout"):
        s_ = rr.filter(pl.col("seg") == seg)
        ref[seg] = {"turnover": float(s_["to"].mean()) if s_.height else float("nan")}
        for k in ("gross", "net"):
            m, t, n = nw_t(s_[k].to_numpy(), 3 if rb == "M" else 4)
            v = s_[k].to_numpy()
            ref[seg].update({k: m, f"t_{k}": t, "n": n, f"sharpe_{k}": float(v.mean() / v.std(ddof=1) * math.sqrt(ppy)) if n > 2 else float("nan")})
    b.setdefault("us_reference", {})[rb] = ref
    (OUT / "book.json").write_text(json.dumps(b, indent=1, default=float), encoding="utf-8")
    print("U_US reference", rb, ref, flush=True)
    return ref


def baseline_book(rows: pl.DataFrame, rebal_rows: list[int], lo: np.ndarray, col: dict, qcol: int, days: np.ndarray, cost: dict,
                  fund: dict, launch: dict) -> dict:
    """EW long basket of the U_BY names (gross 1) hedged with QQQ by beta: same marks / costs / funding machinery."""
    rows = rows.with_columns(pl.lit(1.0).alias("_c"))
    nd = len(days)
    out = {k: np.zeros(nd) for k in ("gross", "cost", "funding", "net")}
    out["active"] = np.zeros(nd, bool)
    cal = np.r_[0, np.diff(days.astype("datetime64[D]").astype(np.int64))].astype(float)
    prev_w, prev_h = {}, 0.0
    by_d = {d: g for (d,), g in rows.group_by(["d_i"])}
    hq = cost["QQQUSDT"]["half_spread_bp"]
    for j, d in enumerate(rebal_rows):
        g = by_d.get(d)
        k0 = d + 1
        k1 = (rebal_rows[j + 1] + 1) if j + 1 < len(rebal_rows) else None
        if k1 is None or k1 >= nd or g is None:
            continue
        sids = g["security_id"].to_numpy()
        cc = np.array([col[s] for s in sids])
        ok = np.isfinite(lo[k0, cc])
        sids, cc, syms = sids[ok], cc[ok], g["bybit"].to_numpy()[ok]
        w = np.full(len(cc), 1.0 / len(cc))
        bq = g["beta_q"].to_numpy()[ok]
        h = -float(w @ np.where(np.isfinite(bq), bq, np.nanmedian(bq)))
        rel = np.exp(lo[k0:k1 + 1, cc] - lo[k0, cc][None, :])
        relq = np.exp(lo[k0:k1 + 1, qcol] - lo[k0, qcol])
        nav = 1 + rel @ w - 1 + h * (relq - 1)
        out["gross"][k0 + 1:k1 + 1] += nav[1:] / nav[:-1] - 1
        out["active"][k0 + 1:k1 + 1] = True
        new = dict(zip(sids, w, strict=True))
        sym_of = dict(zip(sids, syms, strict=True))
        c = sum(abs(new.get(s, 0) - prev_w.get(s, 0)) * (TAKER + (cost.get(sym_of.get(s), {}).get("half_spread_bp") or 5.6) * 1e-4)
                for s in set(new) | set(prev_w))
        c += abs(h - prev_h) * (TAKER + hq * 1e-4)
        out["cost"][k0 + 1] += c
        for i, s in enumerate(syms):
            for t in range(k0 + 1, k1 + 1):
                out["funding"][t] -= w[i] * (fund[s][t] if (t >= launch.get(s, 10**9) and s in fund) else CARRY * cal[t] / 365)
        for t in range(k0 + 1, k1 + 1):
            out["funding"][t] -= h * fund["QQQUSDT"][t] if t >= launch.get("QQQUSDT", 10**9) else (h * CARRY * cal[t] / 365 if h > 0 else 0.0)
        prev_w = dict(zip(sids, w * rel[-1] / nav[-1], strict=True))
        prev_h = h * relq[-1] / nav[-1]
    out["net"] = out["gross"] - out["cost"] + out["funding"]
    return out


def main(argv: list[str] | None = None) -> int:
    a = (argv or sys.argv[1:]) or ["run"]
    if a[0] == "run":
        run()
    elif a[0] == "ref":
        reference(a[1])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
