"""OPTW2 section C / P / F statistics: greek books (S35 = G1 cell, G, V, R, W), the perp-only branch P, and the Book v1b test.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.optw2.run [signals|stats]
      -> data/research/optw2/signals.parquet, data/research/optw2/results.json, data/research/optw2/streams.parquet

Weekly P&L in % of CAP per coin (date D = window D 08:00 -> D+1 08:00; week = Friday .. Thursday); pooled = mean over the coins
active that week (BTC 2021-01-08 .., ETH 2024-11-29 ..). Research / paper only; no network.
"""

from __future__ import annotations

import json
import sys
from datetime import date, timedelta

import numpy as np
import polars as pl

from ai_trader.research.optw2 import books as BK
from ai_trader.research.optw2 import cost as CO
from ai_trader.research.optw2 import data as DA
from ai_trader.research.optw2 import stats as ST
from ai_trader.research.optw2 import surface as SF

OUT = SF.OUT
COINS = ("BTC", "ETH")
BIAS, MARGIN = 0.004, 0.005
LAST_DAY = {"BTC": date(2026, 12, 3), "ETH": date(2026, 12, 22)}
LADDER = {"S35", "R35", "W35"}


# ====================================================================== signals per Friday
def signals() -> pl.DataFrame:
    from statistics import NormalDist

    rows = []
    for coin in COINS:
        ctx = BK.Ctx(coin)
        for d in BK.fridays(coin):
            t = BK.ms_of(d, 8)
            S = ctx.S_at(t)
            surf = ctx.surface_for(d, 8)
            r = {"coin": coin, "entry": d}
            if S is None or not surf:
                rows.append(r)
                continue
            _, a7, _ = BK.tenor_metric(surf, S, t, 7.0)
            _, a30, _ = BK.tenor_metric(surf, S, t, 30.0)
            p35, a35, c35 = BK.tenor_metric(surf, S, t, 35.0)
            f2, f0 = ctx.fc.at(t, "M2"), ctx.fc.at(t, "M0")

            def cvol(sig, T):
                if not np.isfinite(sig):
                    return float("nan")
                mid = BK.C.b76(S, S, sig, T / 365, "C")
                vg = BK.C.b76_vega(S, S, sig, T / 365)
                return CO.half(coin, d, mid, S, S, S, T, sig, 8) / vg if vg > 0 else float("nan")

            r.update(atm7=a7, atm30=a30, atm35=a35, rr35=c35 - p35, bf35=0.5 * (c35 + p35) - a35,
                     f24_m2=f2, f24_m0=f0, rv30=ctx.rv.trailing_ann(t, 30),
                     sh_m2=DA.sigma_hat(ctx.fc, ctx.rv, t, "M2"), sh_m0=DA.sigma_hat(ctx.fc, ctx.rv, t, "M0"),
                     c7=cvol(a7, 7.0), c30=cvol(a30, 30.0))
            rows.append(r)
        _ = NormalDist
    s = pl.DataFrame(rows, infer_schema_length=None)
    s.write_parquet(OUT / "signals.parquet")
    return s


# ====================================================================== streams
class Fam:
    """Tranches and daily contributions of one family for both coins."""

    def __init__(self, fam: str):
        self.fam = fam
        self.tr, self.dl = {}, {}
        for c in COINS:
            f = BK.OUT / f"{c}_{fam}_tranches.parquet"
            if f.exists():
                t = pl.read_parquet(f).filter(~pl.col("missing"))
                self.tr[c] = t
                self.dl[c] = pl.read_parquet(BK.OUT / f"{c}_{fam}_daily.parquet")

    def sel(self, c: str, **kw) -> pl.DataFrame:
        t = self.tr.get(c)
        if t is None:
            return pl.DataFrame()
        for k, v in kw.items():
            t = t.filter(pl.col(k) == v)
        return t


def coin_days(c: str) -> list[date]:
    d0 = BK.FIRST_FRI[c]
    return [d0 + timedelta(days=i) for i in range((LAST_DAY[c] - d0).days + 1)]


def daily_series(F: Fam, c: str, picks: pl.DataFrame, cost: str = "tk", what: str = "net", cmult: float = 1.0) -> np.ndarray:
    """Daily % of CAP for the chosen tranches (picks: sid). what: net | cv (gv + vg - costs) | gross."""
    days = coin_days(c)
    out = np.zeros(len(days))
    if picks.height == 0:
        return out
    d = F.dl[c].join(picks.select("sid"), on="sid", how="semi")
    cc = "cost_tk" if cost == "tk" else "cost_mk"
    if what == "net":
        e = pl.col("opt") + pl.col("hedge_pnl") - pl.col("hedge_cost") - pl.col("funding") - cmult * pl.col(cc)
    elif what == "cv":
        e = pl.col("gv") + pl.col("vg") - pl.col("hedge_cost") - pl.col("funding") - cmult * pl.col(cc)
    else:
        e = pl.col("opt") + pl.col("hedge_pnl")
    g = d.group_by("dord").agg(e.sum().alias("v"))
    o0 = days[0].toordinal()
    idx = g["dord"].to_numpy() - o0
    ok = (idx >= 0) & (idx < len(days))
    np.add.at(out, idx[ok], g["v"].to_numpy()[ok])
    return out / BK.CAP * 100.0


def weekly(daily: dict[str, np.ndarray]) -> tuple[np.ndarray, list[date], dict[str, np.ndarray]]:
    """Pooled weekly series: per coin weekly sums, pooled = mean over coins active that week."""
    allw = sorted({ST.week_of(d) for c in daily for d in coin_days(c)})
    per = {}
    for c, x in daily.items():
        w = np.full(len(allw), np.nan)
        wi = {ww: i for i, ww in enumerate(allw)}
        acc: dict = {}
        for d, v in zip(coin_days(c), x, strict=True):
            acc[ST.week_of(d)] = acc.get(ST.week_of(d), 0.0) + v
        for ww, v in acc.items():
            w[wi[ww]] = v
        per[c] = w
    M = np.vstack([per[c] for c in per])
    with np.errstate(all="ignore"):
        pooled = np.nanmean(M, axis=0)
    return pooled, allw, per


def pooled_daily(daily: dict[str, np.ndarray]) -> tuple[np.ndarray, list[date]]:
    alld = sorted({d for c in daily for d in coin_days(c)})
    di = {d: i for i, d in enumerate(alld)}
    M = np.full((len(daily), len(alld)), np.nan)
    for k, (c, x) in enumerate(daily.items()):
        for d, v in zip(coin_days(c), x, strict=True):
            M[k, di[d]] = v
    with np.errstate(all="ignore"):
        return np.nanmean(M, axis=0), alld


# ====================================================================== variant definitions
_SH: dict = {}


def sh_at(c: str, d: date, H: int, which: str = "M2") -> float:
    """Registered forecast vol sigma_hat at the entry hour (RVX origin = entry time)."""
    if c not in _SH:
        _SH[c] = (DA.Forecast(c), DA.RV(c))
    fc, rv = _SH[c]
    return DA.sigma_hat(fc, rv, BK.ms_of(d, H), which)


def gate_s35(t: pl.DataFrame, c: str, m: float = MARGIN) -> pl.DataFrame:
    """Gate in vol points: sigma_impl,v - sigma_hat(entry hour) > c_v + bias + m."""
    if t.height == 0:
        return t
    sh = [sh_at(c, d, h) for d, h in zip(t["entry"].to_list(), t["H"].to_list(), strict=True)]
    s = t.with_columns(pl.Series("sh", sh, dtype=pl.Float64)).with_columns((pl.col("vrp_v") - pl.col("sh") - pl.col("c_v") - BIAS - m).alias("g"))
    return s.filter(pl.col("g").is_not_nan() & (pl.col("g") > 0))


def direction_by_signal(sig: pl.DataFrame, c: str, rule: str, z: float = 1.0, m: float = MARGIN) -> dict[date, int]:
    s = sig.filter(pl.col("coin") == c).sort("entry")
    d = s["entry"].to_list()
    out = {}
    if rule == "G2C":
        x = (s["atm7"] - (365.0 * s["f24_m2"]).sqrt()).to_numpy()
        c7 = s["c7"].to_numpy()
        for i, dd in enumerate(d):
            if np.isfinite(x[i]) and np.isfinite(c7[i]):
                out[dd] = -1 if x[i] > c7[i] + BIAS + m else (1 if x[i] < -(c7[i] + m) else 0)
    elif rule in ("V2", "V2h"):
        x = (s["atm30"] - s["sh_m2" if rule == "V2" else "sh_m0"]).to_numpy()
        c30 = s["c30"].to_numpy()
        for i, dd in enumerate(d):
            if np.isfinite(x[i]) and np.isfinite(c30[i]):
                out[dd] = -1 if x[i] > c30[i] + BIAS + m else (1 if x[i] < -(c30[i] + m) else 0)
    elif rule == "V3":
        zz = ST.zscore_prev(np.log(s["atm7"].to_numpy() / s["atm30"].to_numpy()))
        for i, dd in enumerate(d):
            if np.isfinite(zz[i]):
                out[dd] = -1 if zz[i] > z else (1 if zz[i] < -z else 0)
    elif rule in ("R2", "W2"):
        zz = ST.zscore_prev(s["rr35" if rule == "R2" else "bf35"].to_numpy().astype(float))
        for i, dd in enumerate(d):
            if np.isfinite(zz[i]):
                out[dd] = (1 if zz[i] < -z else (-1 if zz[i] > z else 0))
    return out


def variants() -> list[dict]:
    """Every OPTW2 C variant (headline flagged). Keys: id, fam, family, spec, H, hedge, exe, kind ('always' dir / 'gate' /
    'signal' rule), cost ('tk' / 'mk'), cmult, headline."""
    V = []

    def add(**k):
        k.setdefault("cost", "tk")
        k.setdefault("cmult", 1.0)
        k.setdefault("H", 8)
        k.setdefault("headline", False)
        V.append(k)

    for sch, exe in BK.HEDGES:
        for kind in ("gate", "always"):
            hid = "G1" if kind == "gate" else "G1a"
            head = (sch, exe) == BK.HEAD_HEDGE
            add(id=f"{hid}|strangle25|{sch}-{exe}", hyp=f"H-OPTW2-{hid}", fam="S35", family="G", spec="strangle25", hedge=sch, exe=exe, kind=kind, dir=1, headline=head)
    for kind in ("gate", "always"):
        hid = "G1" if kind == "gate" else "G1a"
        for cm in ("mk",):
            add(id=f"{hid}|strangle25|BAND10-MCHASE|optmaker", hyp=f"H-OPTW2-{hid}", fam="S35", family="G", spec="strangle25", hedge="BAND10", exe="MCHASE", kind=kind, dir=1, cost=cm)
        add(id=f"{hid}|strangle25|BAND10-MCHASE|cost1.4", hyp=f"H-OPTW2-{hid}", fam="S35", family="G", spec="strangle25", hedge="BAND10", exe="MCHASE", kind=kind, dir=1, cmult=1.4)
        for sp in ("straddle", "strangle10", "ladder"):
            add(id=f"{hid}|{sp}|BAND10-MCHASE", hyp=f"H-OPTW2-{hid}", fam="S35", family="G", spec=sp, hedge="BAND10", exe="MCHASE", kind=kind, dir=1)
        for h in (0, 4, 12, 16, 20):
            add(id=f"{hid}|strangle25|BAND10-MCHASE|H{h:02d}", hyp="H-OPTW2-G1h", fam="S35", family="G", spec="strangle25", hedge="BAND10", exe="MCHASE", kind=kind, dir=1, H=h)
    for m in (0.0, 0.01):
        add(id=f"G1|strangle25|BAND10-MCHASE|m{m}", hyp="H-OPTW2-G1", fam="S35", family="G", spec="strangle25", hedge="BAND10", exe="MCHASE", kind="gate", dir=1, margin=m)
    # G2 / V / R / W
    for fam, family, specs, head_spec, ver in (("G", "G", ("b30", "b60"), "b30", (("G2S", "always", -1), ("G2L", "always", 1), ("G2C", "signal", "G2C"))),
                                               ("V", "V", ("b30", "b60"), "b30", (("V1L", "always", 1), ("V1S", "always", -1), ("V2", "signal", "V2"), ("V3", "signal", "V3"))),
                                               ("R", "R", ("35", "35w", "7"), "35", (("R1L", "always", 1), ("R1S", "always", -1), ("R2", "signal", "R2"))),
                                               ("W", "W", ("35", "35w", "7"), "35", (("W1L", "always", 1), ("W1S", "always", -1), ("W2", "signal", "W2")))):
        hmap = {"G2S": "H-OPTW2-G2", "G2L": "H-OPTW2-G2", "G2C": "H-OPTW2-G2", "V1L": "H-OPTW2-V1", "V1S": "H-OPTW2-V1", "V2": "H-OPTW2-V2",
                "V3": "H-OPTW2-V3", "R1L": "H-OPTW2-R1", "R1S": "H-OPTW2-R1", "R2": "H-OPTW2-R2", "W1L": "H-OPTW2-W1", "W1S": "H-OPTW2-W1", "W2": "H-OPTW2-W2"}
        for name, kind, arg in ver:
            for sp in specs:
                hedges = BK.HEDGES if sp == head_spec else [BK.HEAD_HEDGE]
                for sch, exe in hedges:
                    head = sp == head_spec and (sch, exe) == BK.HEAD_HEDGE
                    base = dict(hyp=hmap[name], fam=fam, family=family, spec=sp, hedge=sch, exe=exe, kind=kind)
                    if kind == "always":
                        add(id=f"{name}|{sp}|{sch}-{exe}", dir=arg, headline=head, **base)
                    else:
                        add(id=f"{name}|{sp}|{sch}-{exe}", rule=arg, headline=head, **base)
            hb = dict(hyp=hmap[name], fam=fam, family=family, spec=head_spec, hedge="BAND10", exe="MCHASE", kind=kind)
            if kind == "always":
                add(id=f"{name}|{head_spec}|BAND10-MCHASE|optmaker", dir=arg, cost="mk", **hb)
            else:
                add(id=f"{name}|{head_spec}|BAND10-MCHASE|optmaker", rule=arg, cost="mk", **hb)
                if arg in ("V3", "R2", "W2"):
                    add(id=f"{name}|{head_spec}|BAND10-MCHASE|z1.5", rule=arg, z=1.5, **hb)
                if arg in ("G2C", "V2"):
                    for m in (0.0, 0.01):
                        add(id=f"{name}|{head_spec}|BAND10-MCHASE|m{m}", rule=arg, margin=m, **hb)
                if arg == "V2":
                    add(id="V2|b30|BAND10-MCHASE|HAR", rule="V2h", **hb)
    return V


def picks_for(F: Fam, c: str, v: dict, sig: pl.DataFrame) -> tuple[pl.DataFrame, dict]:
    """Selected tranches for a variant on coin c, and for conditioned variants the per-entry sign map."""
    base = F.sel(c, spec=v["spec"], H=v["H"], hedge=v["hedge"], exe=v["exe"])
    if base.height == 0:
        return base, {}
    if v["kind"] == "always":
        return base.filter(pl.col("dir") == v["dir"]), {}
    if v["kind"] == "gate":
        g = gate_s35(base, c, v.get("margin", MARGIN))
        return g, {d: 1 for d in g["entry"].to_list()}
    dmap = direction_by_signal(sig, c, v["rule"], v.get("z", 1.0), v.get("margin", MARGIN))
    keep = [(d, s) for d, s in dmap.items() if s != 0]
    if not keep:
        return base.head(0), dmap
    k = pl.DataFrame({"entry": [x[0] for x in keep], "dir": [x[1] for x in keep]})
    return base.join(k, on=["entry", "dir"], how="semi"), dmap


def placebos(F: Fam, v: dict, sig: pl.DataFrame) -> dict:
    """Sign-randomised and time-shift placebos on tranche units (coin x entry week), % of CAP, IS entries only."""
    costcol = "opt_cost_tk" if v["cost"] == "tk" else "opt_cost_mk"
    G, Cc, Sg, PB = [], [], [], {1: [], -1: []}
    for c in COINS:
        base = F.sel(c, spec=v["spec"], H=v["H"], hedge=v["hedge"], exe=v["exe"]).filter(pl.col("entry") < ST.CUT)
        if base.height == 0:
            continue
        if v["kind"] == "gate":
            on = set(gate_s35(base, c, v.get("margin", MARGIN))["entry"].to_list())
            b1 = base.sort("entry")
            ent = b1["entry"].to_list()
            net = ((b1["gross"] - b1[costcol] * v["cmult"] - b1["hedge_cost"] - b1["funding"]) / BK.CAP * 100).to_numpy()
            gross = (b1["gross"] / BK.CAP * 100).to_numpy()
            cst = ((b1[costcol] * v["cmult"] + b1["hedge_cost"] + b1["funding"]) / BK.CAP * 100).to_numpy()
            sg = np.array([1 if e in on else 0 for e in ent])
            G.append(gross); Cc.append(cst); Sg.append(sg)
            PB[1].append(net); PB[-1].append(np.zeros(len(net)))          # gate shift: on = trade, off = 0
        else:
            dmap = direction_by_signal(sig, c, v["rule"], v.get("z", 1.0), v.get("margin", MARGIN))
            bp = base.filter(pl.col("dir") == 1).sort("entry")
            bm = base.filter(pl.col("dir") == -1).sort("entry")
            j = bp.join(bm, on="entry", suffix="_m")
            ent = j["entry"].to_list()
            sg = np.array([dmap.get(e, 0) for e in ent])
            g_p = (j["gross"] / BK.CAP * 100).to_numpy()
            cst_p = ((j[costcol] * v["cmult"] + j["hedge_cost"] + j["funding"]) / BK.CAP * 100).to_numpy()
            cst_m = ((j[f"{costcol}_m"] * v["cmult"] + j["hedge_cost_m"] + j["funding_m"]) / BK.CAP * 100).to_numpy()
            net_p = g_p - cst_p
            net_m = (j["gross_m"] / BK.CAP * 100).to_numpy() - cst_m
            G.append(g_p); Cc.append(np.where(sg < 0, cst_m, cst_p)); Sg.append(sg)
            PB[1].append(net_p); PB[-1].append(net_m)
    if not G:
        return {"sign": {"p": float("nan")}, "shift": {"p": float("nan")}}
    g, cst, sg = np.concatenate(G), np.concatenate(Cc), np.concatenate(Sg)
    sp = ST.sign_placebo(g, cst, sg.astype(float))
    sh = ST.shift_placebo({1: np.concatenate(PB[1]), -1: np.concatenate(PB[-1])}, sg)
    return {"sign": sp, "shift": sh}


# ====================================================================== main statistics
def run_books(sig: pl.DataFrame) -> tuple[dict, dict]:
    fams = {f: Fam(f) for f in ("S35", "G", "V", "R", "W")}
    res, streams = {}, {}
    for v in variants():
        F = fams[v["fam"]]
        if not F.tr:
            continue
        daily, dcv, n_tr, info = {}, {}, 0, {}
        for c in COINS:
            if c not in F.tr:
                continue
            p, _ = picks_for(F, c, v, sig)
            n_tr += p.height
            daily[c] = daily_series(F, c, p, v["cost"], "net", v["cmult"])
            if v["headline"]:
                dcv[c] = daily_series(F, c, p, v["cost"], "cv", v["cmult"])
                info[c] = decomposition(p)
        if not daily:
            continue
        lag = 6 if (v["fam"] == "S35" or v["spec"] == "35") else 4
        wk, weeks, per = weekly(daily)
        st = ST.seg_stats(wk, weeks, lag)
        st_c = {c: ST.seg_stats(per[c], weeks, lag) for c in per}
        r = {"v": {k: x for k, x in v.items()}, "stats": st, "per_coin": st_c, "n_tranches": n_tr, "lag": lag}
        if v["kind"] in ("gate", "signal"):
            r["placebo"] = placebos(F, v, sig)
        if v["headline"]:
            wcv, _, _ = weekly(dcv)
            r["cv"] = ST.seg_stats(wcv, weeks, lag)
            r["decomp"] = info
            pdl, alld = pooled_daily(daily)
            streams[v["id"]] = (pdl, alld, wk, weeks)
            r["tails"] = {"worst_week": float(np.nanmin(wk)), "cvar95_wk": float(np.nanmean(np.sort(wk[np.isfinite(wk)])[: max(1, int(0.05 * np.isfinite(wk).sum()))])),
                          "max_dd_pct_cap": ST.max_dd(np.nan_to_num(wk))}
            r["per_year"] = {str(y): float(np.nanmean([x for x, w in zip(wk, weeks, strict=True) if w.year == y])) for y in sorted({w.year for w in weeks})}
        res[v["id"]] = r
        print(v["id"], {s: (round(r["stats"][s]["mean"], 4) if np.isfinite(r["stats"][s]["mean"]) else None, round(r["stats"][s]["t"], 2) if np.isfinite(r["stats"][s]["t"]) else None) for s in ("IS", "HO")}, flush=True)
    return res, streams


def decomposition(p: pl.DataFrame) -> dict:
    """Tranche-level: eps mean test (two-sided NW over entry order), hedge noise vs formula, rebalances per week, min-size."""
    if p.height < 5:
        return {}
    p = p.sort("entry")
    eps = (p["eps"] / BK.CAP * 100).to_numpy()
    pred = (np.sqrt(np.pi / 4) * p["vega_book"] * p["iv_ref"] / np.sqrt(np.maximum(p["n_trades"].to_numpy(), 1)) / BK.CAP * 100).to_numpy()
    ent = p["entry"].to_list()
    out = {}
    for s in ("IS", "HO"):
        m = np.array([ST.seg(e) == s for e in ent])
        if m.sum() < 5:
            continue
        r = ST.nw_mean(eps[m], 6)
        out[s] = {"n": int(m.sum()), "eps_mean": r["mean"], "eps_t": r["t"], "eps_p2": float(2 * min(ST.p_one(r["t"]), 1 - ST.p_one(r["t"]))),
                  "eps_sd": float(np.std(eps[m], ddof=1)), "pred_hedge_sd": float(np.mean(pred[m])),
                  "gv_mean": float(np.mean((p["gv"] / BK.CAP * 100).to_numpy()[m])), "vg_mean": float(np.mean((p["vg"] / BK.CAP * 100).to_numpy()[m]))}
    out["rebal_per_week"] = float(np.mean(p["n_trades"].to_numpy() / (p["nh"].to_numpy() / 168.0)))
    out["share_min_size_dev_gt25"] = float(np.mean(p["min_size_dev"].to_numpy() > 0.25))
    out["rv_missing_share"] = float(p["n_rv_missing"].sum() / p["nh"].sum())
    return out


def g1h_paired(sig: pl.DataFrame) -> dict:
    """H-OPTW2-G1h: tranche-level paired net(H) - net(08) on entries priced at both hours (each side under its own gate for
    the gated version; 0 when gated off), % of CAP, pooled by entry week (mean over coins), NW lag 6."""
    F = Fam("S35")
    out = {}
    for kind in ("gate", "always"):
        for H in (0, 4, 12, 16, 20):
            per = {}
            for c in COINS:
                if c not in F.tr:
                    continue
                t8 = F.sel(c, spec="strangle25", H=8, hedge="BAND10", exe="MCHASE")
                tH = F.sel(c, spec="strangle25", H=H, hedge="BAND10", exe="MCHASE")

                def net(t, kind=kind, c=c):
                    n = t.with_columns(((pl.col("gross") - pl.col("opt_cost_tk") - pl.col("hedge_cost") - pl.col("funding")) / BK.CAP * 100).alias("net"))
                    if kind == "gate":
                        on = set(gate_s35(t, c)["entry"].to_list())
                        n = n.with_columns(pl.when(pl.col("entry").is_in(list(on))).then(pl.col("net")).otherwise(0.0).alias("net"))
                    return n.select("entry", "net")
                j = net(tH).join(net(t8), on="entry", suffix="_8")
                per[c] = j.with_columns((pl.col("net") - pl.col("net_8")).alias("d")).select("entry", "d")
            if not per:
                continue
            allp = pl.concat([p.with_columns(pl.lit(c).alias("coin")) for c, p in per.items()])
            wk = allp.group_by("entry").agg(pl.col("d").mean()).sort("entry")
            st = ST.seg_stats(wk["d"].to_numpy(), wk["entry"].to_list(), 6)
            out[f"{kind}|H{H:02d}"] = {"stats": st, **ST.verdict(st), "n_common": allp.height}
    q = ST.bh({k: v["stats"]["IS"]["p"] for k, v in out.items()})
    for k in out:
        out[k]["bh_q"] = q[k]
    return out


def finalize(res: dict) -> dict:
    """DSR over all variants, BH per family, verdicts (placebos for conditioned)."""
    srs = np.array([r["stats"]["IS"].get("sr_w", np.nan) for r in res.values()])
    var_sr = float(np.nanvar(srs, ddof=1))
    n_trials = ST.N_PRIOR + len(res) * 3                    # pooled + per-coin streams counted
    fam_p: dict = {}
    for k, r in res.items():
        fam_p.setdefault(r["v"]["family"], {})[k] = r["stats"]["IS"]["p"]
    q = {}
    for f, pp in fam_p.items():
        q.update(ST.bh(pp))
    for k, r in res.items():
        pl_ok = None
        if "placebo" in r:
            ps, ph = r["placebo"]["sign"].get("p", np.nan), r["placebo"]["shift"].get("p", np.nan)
            pl_ok = bool(np.isfinite(ps) and np.isfinite(ph) and ps < 0.15 and ph < 0.15)
        r["verdict"] = ST.verdict(r["stats"], pl_ok)
        r["bh_q"] = q.get(k, float("nan"))
        if not r["v"]["headline"] and r["verdict"]["tier_3a"] and not (np.isfinite(r["bh_q"]) and r["bh_q"] < 0.10):
            r["verdict"]["tier_3a_nonheadline_bh_fail"] = True
    return {"n_variants": len(res), "n_trials_dsr": n_trials, "var_sr_weekly": var_sr}


def book_test(streams: dict, res: dict) -> dict:
    v1b = DA.book_v1b()
    bmap = dict(zip(v1b["date"].to_list(), v1b["v1b"].to_list(), strict=True))
    out = {}
    for sid, (pdl, alld, wk, weeks) in streams.items():
        z = ST.vol_scale(pdl)
        d_ok = [i for i, d in enumerate(alld) if d in bmap]
        dd = [alld[i] for i in d_ok]
        r = pdl[d_ok]
        zz = z[d_ok]
        b = np.array([bmap[d] for d in dd])
        # walk-forward gate (half-yearly, on weekly P&L before the gate date)
        gate = np.zeros(len(dd), bool)
        gates = {}
        for i, d in enumerate(dd):
            g0 = date(d.year, 1 if d.month < 7 else 7, 1)
            if g0 not in gates:
                m = np.array([w < g0 for w in weeks]) & np.isfinite(wk)
                x = wk[m]
                if len(x) >= 26:
                    rr = ST.nw_mean(x, 4)
                    gates[g0] = bool(rr["mean"] > 0 and ST.p_one(rr["t"]) < 0.15)
                else:
                    gates[g0] = False
            gate[i] = gates[g0]
        bp_static = b + zz / 3.0
        bp_wf = b + np.where(gate, zz, 0.0) / 3.0
        segs = {"IS": np.array([d < ST.CUT for d in dd]), "HO": np.array([d >= ST.CUT for d in dd])}
        eq = np.cumprod(1 + b)
        ddn = eq / np.maximum.accumulate(eq) - 1 < -0.02
        lo = b <= np.quantile(b, 0.10)
        rz = np.where(np.isfinite(r), r, 0.0)
        lo_z = rz <= np.quantile(rz, 0.10)
        rec = {"n_days": len(dd), "first": str(dd[0]) if dd else None, "gates": {str(k): v for k, v in gates.items()},
               "corr_pearson": float(np.corrcoef(rz, b)[0, 1]), "corr_spearman": _spear(rz, b),
               "corr_IS": float(np.corrcoef(rz[segs["IS"]], b[segs["IS"]])[0, 1]) if segs["IS"].sum() > 30 else float("nan"),
               "corr_HO": float(np.corrcoef(rz[segs["HO"]], b[segs["HO"]])[0, 1]) if segs["HO"].sum() > 30 else float("nan"),
               "corr_v1b_drawdown_days": float(np.corrcoef(rz[ddn], b[ddn])[0, 1]) if ddn.sum() > 30 else float("nan"), "n_dd_days": int(ddn.sum()),
               "corr_lower_tail": float(np.corrcoef(rz[lo], b[lo])[0, 1]) if lo.sum() > 30 else float("nan"),
               "coexceed": float(np.mean(lo_z[lo])), "stream_sharpe_daily": ST.sharpe_d(rz)}
        for s, m in segs.items():
            if m.sum() < 60:
                continue
            rec[f"static_{s}"] = ST.boot_delta(b[m], bp_static[m])
            rec[f"wf_{s}"] = ST.boot_delta(b[m], bp_wf[m])
            rec[f"v1b_sharpe_{s}"] = ST.sharpe_d(b[m])
            rec[f"wf_on_share_{s}"] = float(gate[m].mean())
            rec[f"maxdd_v1b_{s}"] = ST.max_dd(b[m])
            rec[f"maxdd_wf_{s}"] = ST.max_dd(bp_wf[m])
        st = res.get(sid, {})
        t3a = bool(st.get("verdict", {}).get("tier_3a"))
        wi, wh = rec.get("wf_IS", {}), rec.get("wf_HO", {})
        earns = t3a and np.isfinite(wi.get("delta", np.nan)) and wi["delta"] > 0 and wi["p_le0"] < 0.15 and np.isfinite(wh.get("delta", np.nan)) and wh["delta"] > 0
        con = np.isfinite(wi.get("delta", np.nan)) and wi["delta"] < 0 and wi.get("p_ge0", 1) < 0.05
        rec["verdict"] = "supports" if earns else ("contradicts" if con else "inconclusive")
        out[sid] = rec
    return out


def _spear(a: np.ndarray, b: np.ndarray) -> float:
    from scipy.stats import spearmanr

    return float(spearmanr(a, b).statistic)


def run_perp() -> tuple[dict, dict]:
    res, streams = {}, {}
    D = {c: pl.read_parquet(OUT / "perp" / f"{c}_daily.parquet") for c in COINS if (OUT / "perp" / f"{c}_daily.parquet").exists()}
    if not D:
        return res, streams
    for var in ("P1", "P2a", "P2b"):
        daily, units = {}, []
        for c, d in D.items():
            x = d.filter(pl.col("variant") == var).sort("day")
            days = x["day"].to_list()
            arr = (x["net"] / BK.CAP * 100).to_numpy()
            daily[c] = (days, arr)
            units.append(x.filter(pl.col("day") < ST.CUT))
        allw = sorted({ST.week_of(dd) for c in daily for dd in daily[c][0]})
        wi = {w: i for i, w in enumerate(allw)}
        M = np.full((len(daily), len(allw)), np.nan)
        for k, (c, (days, arr)) in enumerate(daily.items()):
            acc: dict = {}
            for dd, v in zip(days, arr, strict=True):
                acc[ST.week_of(dd)] = acc.get(ST.week_of(dd), 0.0) + v
            for w, v in acc.items():
                M[k, wi[w]] = v
        with np.errstate(all="ignore"):
            wk = np.nanmean(M, axis=0)
        st = ST.seg_stats(wk, allw, 4)
        u = pl.concat(units)
        sg = u["side"].to_numpy().astype(float)
        cst = ((u["cost"] + u["funding"]) / BK.CAP * 100).to_numpy()
        ug = (u["unit_long_gross"] / BK.CAP * 100).to_numpy()
        sp = ST.sign_placebo(ug, cst, sg)
        mc = float(np.mean(cst[sg != 0])) if np.any(sg != 0) else 0.0
        sh = ST.shift_placebo({1: ug - mc, -1: -ug - mc}, sg)
        pl_ok = bool(np.isfinite(sp["p"]) and np.isfinite(sh["p"]) and sp["p"] < 0.15 and sh["p"] < 0.15)
        r = {"stats": st, "placebo": {"sign": sp, "shift": sh}, "verdict": ST.verdict(st, pl_ok), "v": {"id": var, "family": "P", "headline": var == "P1"}}
        res[var] = r
        alld = sorted({dd for c in daily for dd in daily[c][0]})
        di = {dd: i for i, dd in enumerate(alld)}
        Md = np.full((len(daily), len(alld)), np.nan)
        for k, (c, (days, arr)) in enumerate(daily.items()):
            for dd, v in zip(days, arr, strict=True):
                Md[k, di[dd]] = v
        with np.errstate(all="ignore"):
            streams[var] = (np.nanmean(Md, axis=0), alld, wk, allw)
    return res, streams


def b6_streams() -> dict:
    """H-OPTW2-BK2 streams of the B6 residual trade (taker): per coin daily SUM of net bp of underlying over qualifying rows
    (1 coin of underlying per trade; window D 07:00 -> D+1 07:00 assigned to D), 0 on days without a trade, pooled = mean over
    coins with options data that day. Units are irrelevant after vol scaling; the weekly 3a gate uses these units."""
    f = OUT / "b6_daily.parquet"
    if not f.exists():
        return {}
    d = pl.read_parquet(f)
    out = {}
    span = {"BTC": (date(2020, 1, 2), date(2026, 12, 3)), "ETH": (date(2024, 11, 21), date(2026, 12, 22))}
    for m in ("svi", "heston", "bates"):
        x = d.filter(pl.col("model") == m)
        alld = sorted({span["BTC"][0] + timedelta(days=i) for i in range((span["ETH"][1] - span["BTC"][0]).days + 1)})
        di = {dd: i for i, dd in enumerate(alld)}
        M = np.full((2, len(alld)), np.nan)
        for k, c in enumerate(("BTC", "ETH")):
            a, b = span[c]
            for dd in alld:
                if a <= dd <= b:
                    M[k, di[dd]] = 0.0
            for r in x.filter(pl.col("coin") == c).iter_rows(named=True):
                if r["cal_day"] in di:
                    M[k, di[r["cal_day"]]] = r["tk_sum"]
        with np.errstate(all="ignore"):
            pdl = np.nanmean(M, axis=0)
        acc: dict = {}
        for dd, v in zip(alld, pdl, strict=True):
            if np.isfinite(v):
                acc[ST.week_of(dd)] = acc.get(ST.week_of(dd), 0.0) + v
        weeks = sorted(acc)
        out[f"B6|{m}|taker"] = (pdl, alld, np.array([acc[w] for w in weeks]), weeks)
    return out


def main(argv: list[str]) -> int:
    what = argv[0] if argv else "stats"
    if what == "signals":
        signals()
        return 0
    sig = pl.read_parquet(OUT / "signals.parquet")
    res, streams = run_books(sig)
    meta = finalize(res)
    pres, pstreams = run_perp()
    res.update(pres)
    streams.update(pstreams)
    b6 = b6_streams()
    fvr = json.loads((OUT / "fv_results.json").read_text()) if (OUT / "fv_results.json").exists() else {}
    for k, v in b6.items():
        m = k.split("|")[1]
        st = ST.seg_stats(v[2], v[3], 4)
        res[k] = {"v": {"id": k, "family": "FV", "headline": False}, "stats": st, "verdict": ST.verdict(st),
                  "fv_daily_verdict": fvr.get("B56", {}).get(m, {}).get("B6_taker", {}).get("verdict")}
        streams[k] = v
    for r in res.values():
        r["dsr"] = None
    # DSR per stream on the IS weekly series
    for k, (pdl, alld, wk, weeks) in streams.items():
        m = np.array([w < ST.CUT for w in weeks]) & np.isfinite(wk)
        res[k]["dsr"] = ST.deflated_sharpe(wk[m], meta["n_trials_dsr"], meta["var_sr_weekly"], 52).get("dsr")
    bt = book_test(streams, res)
    R = {"meta": meta, "variants": res, "book": bt, "G1h_paired": g1h_paired(sig)}
    (OUT / "results.json").write_text(json.dumps(R, indent=1, default=lambda o: str(o) if isinstance(o, date) else float(o)), encoding="utf-8")
    rows = []
    for k, (pdl, alld, wk, weeks) in streams.items():
        rows += [{"stream": k, "date": d, "pct_cap": float(v)} for d, v in zip(alld, pdl, strict=True)]
    pl.DataFrame(rows).write_parquet(OUT / "streams.parquet")
    print("done", meta)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
