"""MACROSP maps, fan charts and the data files for the manim scenes.

    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.macrosp_viz maps      # research/figures/macrosp/*.png
    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.macrosp_viz anim      # data/research/macrosp/anim/*.json

Reads the precomputed outputs (national_current.json, star.json, divfc.json, panels.json, moran.json). State-level monthly
inflation is NOT published: the state inflation map is a model (division CPI + the regional Phillips-curve direct effect of
the state's unemployment gap to its division), labelled MODELLED with its uncertainty.
"""

from __future__ import annotations

import argparse
import json
import math
from datetime import date
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from shapely import affinity  # noqa: E402

from ai_trader.research import macrosp_data as dt  # noqa: E402
from ai_trader.research import macrosp_spatial as sp  # noqa: E402

FIG = dt.FIG
ANIM = dt.D / "anim"
plt.rcParams.update({"figure.dpi": 110, "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
NAMES = {"CPI": "CPI", "CORE_CPI": "Core CPI", "PCE": "PCE", "CORE_PCE": "Core PCE"}


# ====================================================================== geometry


def layout(res: str = "20m", tol: float = 0.0):
    """States in EPSG:5070 with Alaska (scaled 0.35) and Hawaii moved below the lower 48 (map insets)."""
    g = dt.states_gdf(res).to_crs(5070)
    g = g.set_index("abbr")
    ak, hi = g.loc["AK", "geometry"], g.loc["HI", "geometry"]
    ak = affinity.scale(ak, 0.35, 0.35, origin="centroid")
    ak = affinity.translate(ak, xoff=-2.3e6 - ak.centroid.x, yoff=0.45e6 - ak.centroid.y)
    hi = affinity.translate(hi, xoff=-0.85e6 - hi.centroid.x, yoff=0.35e6 - hi.centroid.y)
    g.loc["AK", "geometry"] = ak
    g.loc["HI", "geometry"] = hi
    if tol:
        g["geometry"] = g.geometry.simplify(tol, preserve_topology=True)
    return g.reset_index()


def division_layout(g):
    d = g.assign(div=g.abbr.map(dt.STATE_DIV)).dissolve(by="div").reset_index()
    return d


def _ax_map(ax, title: str):
    ax.set_axis_off()
    ax.set_title(title, fontsize=10)


def choropleth(ax, g, values: dict[str, float], cmap: str, vmin: float, vmax: float, title: str, label: str, fmt: str = "{:.1f}",
               annotate: bool = True, edge: str = "white"):
    v = g.abbr.map(values)
    g.assign(v=v).plot(column="v", cmap=cmap, vmin=vmin, vmax=vmax, ax=ax, edgecolor=edge, linewidth=0.4,
                       missing_kwds={"color": "#dddddd"})
    if annotate:
        for _, r in g.iterrows():
            if r.abbr in values and np.isfinite(values[r.abbr]):
                p = r.geometry.representative_point()
                ax.text(p.x, p.y, fmt.format(values[r.abbr]), ha="center", va="center", fontsize=5.2, color="black")
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(vmin, vmax))
    cb = plt.colorbar(sm, ax=ax, fraction=0.03, pad=0.01)
    cb.set_label(label, fontsize=8)
    _ax_map(ax, title)


# ====================================================================== inputs


def load_inputs() -> dict[str, Any]:
    J = lambda n: json.loads((dt.D / n).read_text())  # noqa: E731
    return {"nat": J("national_current.json"), "star": J("star.json"), "div": J("divfc.json"), "panels": J("panels.json"), "moran": J("moran.json")}


def ur_forecast_model(star: dict[str, Any], h: int) -> str:
    """Exploratory map choice: lowest in-sample RMSE with COVID target months excluded among RW / PANELx / STARx at the
    nearest evaluated horizon (registered verdicts are unaffected)."""
    hh = min((1, 3, 6, 12), key=lambda x: abs(x - h))
    r = star["ex_covid_rmse_exploratory"][str(hh)]
    return min(("RW", "PANELx", "STARx"), key=lambda m: r[m])


def ur_bands(h: int) -> float:
    """Pooled 80% half-width of state UR h-step errors (empirical, in-sample, ex COVID) of the map model -> pp."""
    df = pd.read_parquet(dt.D / "tables" / "star_oos.parquet")
    hh = min((1, 3, 6, 12), key=lambda x: abs(x - h))
    star = json.loads((dt.D / "star.json").read_text())
    m = ur_forecast_model(star, h)
    a = df[(df.h == hh) & (df.model == m) & ~df.month.between(sp.mm.COVID[0], sp.mm.COVID[1]) & (df.month < sp.HOLDOUT)]
    # mse is a cross-state mean per origin; RMSE pooled -> normal-approx 80% half width (1.2816 sd)
    return float(1.2816 * math.sqrt(a.mse.mean()) * math.sqrt(h / hh))


def state_inflation_model(inp: dict[str, Any]) -> dict[str, Any]:
    """MODELLED state headline / core YoY: division YoY + beta_direct * (u_state - u_division) 12 months earlier, with
    sd = sqrt(sigma_within^2 + (se_beta * gap)^2 [+ forecast variance]). sigma_within = sd of metro YoY minus its own
    division's YoY (BLS metros, 2019..latest, llm_in_sample months)."""
    pan = inp["panels"]["division_core"]
    sel = pan["selected"]
    beta = pan["boot"][sel]["direct"]["est"][0]
    se_b = pan["boot"][sel]["direct"]["se"][0]
    dp = sp.division_panel()
    lv = dp["levels"]
    ur = sp.state_ur_latest()
    lf = sp.labour_force().reindex(ur.index).ffill()
    my = sp.metro_yoy()
    divs = list(dt.DIVISIONS)
    head = dp["head"]
    dev = []
    for code, name, *_ in dt.METROS:
        d = next(m[4] for m in dt.METROS if m[0] == code)
        x = (my[name] - head[d].reindex(my.index)).dropna()
        dev.append(x[x.index < sp.HOLDOUT].to_numpy())
    sig_w = float(np.std(np.concatenate(dev)))
    du = dp["u"]
    out: dict[str, Any] = {"beta": beta, "se_beta": se_b, "sigma_within": sig_w, "model": sel}
    for kind, Y in (("head", dp["head"]), ("core", dp["core"])):
        L = int(Y.index.max())
        Lu = L - 12
        vals, sds = {}, {}
        for s in dt.ABBR:
            d = dt.STATE_DIV[s]
            gap = float(ur.loc[Lu, s] - du.loc[Lu, d])
            vals[s] = float(Y.loc[L, d] + beta * gap)
            sds[s] = math.sqrt(sig_w**2 + (se_b * gap) ** 2)
        out[kind] = {"month": dt.im(L).isoformat(), "yoy": vals, "sd": sds}
    out["_lv"] = lv
    out["_ur"] = ur
    out["_du"] = du
    return out


def division_forecasts(inp: dict[str, Any], kind: str = "head") -> dict[str, Any]:
    """Division YoY forecast at h = 1..12 = national model forecast (CPI or core CPI) + phi_h x current division gap to the
    national NSA YoY (pooled no-intercept slope of gap_{k+h} on gap_k, 2018-12..latest). Band sd = sqrt(nat sd^2 +
    sigma_gap,h^2), sigma_gap,h = in-sample RMSE of that gap regression (slightly optimistic). Exploratory model (GAP);
    headline GAP with a national random walk is scored out of sample in divfc.json."""
    nat = inp["nat"]["targets"]["CPI" if kind == "head" else "CORE_CPI"]
    dp = sp.division_panel()
    Y = dp["head"] if kind == "head" else dp["core"]
    lv = dp["levels"]
    if kind == "head":
        nn = 100 * (np.log(lv["CPIAUCNS"]) - np.log(lv["CPIAUCNS"].shift(12)))
    else:  # national core NSA from the four census regions is not available; use the division mean as the anchor
        nn = Y.mean(axis=1)
    G = Y.sub(nn.reindex(Y.index), axis=0)
    L = int(Y.index.max())
    nat_L = dt.mi(date.fromisoformat(nat["last_month"]))
    out = {"last_month": dt.im(L).isoformat(), "divisions": list(dt.DIVISIONS), "last": Y.loc[L].tolist(), "paths": {}}
    for h in range(1, 13):
        k = L + h
        hn = k - nat_L
        if hn < 1 or hn > 12:
            continue
        ks = [i for i in G.index if i + h in G.index]
        a = G.loc[ks].to_numpy().ravel()
        b = G.loc[[i + h for i in ks]].to_numpy().ravel()
        phi = float(a @ b / (a @ a))
        sg = float(np.sqrt(np.mean((b - phi * a) ** 2)))
        q = nat["bands"]["yoy"][hn - 1]
        nat_sd = (q["q90"] - q["q10"]) / (2 * 1.2816)
        out["paths"][h] = {"month": dt.im(k).isoformat(), "yoy": (q["point"] + phi * G.loc[L].to_numpy()).tolist(),
                           "sd": math.sqrt(nat_sd**2 + sg**2), "phi": phi, "sigma_gap": sg, "nat_point": q["point"]}
    return out


# ====================================================================== maps


def fig_unemployment(inp, g) -> list[str]:
    star = inp["star"]
    cur = star["current"]
    u0 = dict(zip(cur["states"], cur["u_last"]))
    files = []
    fig, axs = plt.subplots(2, 2, figsize=(13, 8))
    lo, hi = 2.0, 7.0
    choropleth(axs[0, 0], g, u0, "YlOrRd", lo, hi, f"State unemployment rate, {cur['last_month'][:7]} (latest, %)", "%")
    fc = {}
    for ax, h in ((axs[0, 1], 6), (axs[1, 0], 12)):
        m = ur_forecast_model(star, h)
        f = dict(zip(cur["states"], cur["paths"][str(h)][m]))
        fc[h] = f
        bw = ur_bands(h)
        choropleth(ax, g, f, "YlOrRd", lo, hi, f"Forecast +{h}m ({m}; 80% band about ±{bw:.2f} pp per state)", "%")
    ch = {s: fc[12][s] - u0[s] for s in u0}
    choropleth(axs[1, 1], g, ch, "RdBu_r", -1.0, 1.0, "Forecast change over 12 months (pp)", "pp", fmt="{:+.2f}")
    fig.suptitle("US state unemployment: latest, 6- and 12-month forecasts (ALFRED real-time vintages, space-time panel)", fontsize=11)
    plt.tight_layout()
    p = FIG / "map_unemployment_forecast.png"
    fig.savefig(p, dpi=110)
    plt.close(fig)
    files.append(p.name)
    return files


def fig_lisa(inp, g) -> list[str]:
    mo = inp["moran"]
    cont = mo["contig"]
    cols = {1: "#d7191c", 2: "#abd9e9", 3: "#2c7bb6", 4: "#fdae61", 0: "#eeeeee"}
    lab = {1: "High-High", 2: "Low-High", 3: "Low-Low", 4: "High-Low", 0: "not significant (p >= 0.05)"}
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.8))
    for ax, key, title in ((axs[0], "level", "unemployment rate level"), (axs[1], "d12", "12-month change")):
        L = mo["lisa"][key]
        q = {s: (qq if p < 0.05 else 0) for s, qq, p in zip(cont, L["q"], L["p"])}
        gg = g[g.abbr.isin(cont)].copy()
        gg["c"] = gg.abbr.map(lambda s: cols[q[s]])
        gg.plot(color=gg.c, ax=ax, edgecolor="white", linewidth=0.4)
        for _, r in gg.iterrows():
            p = r.geometry.representative_point()
            ax.text(p.x, p.y, r.abbr, ha="center", va="center", fontsize=5.5)
        gl = L["global"]
        _ax_map(ax, f"LISA clusters, {title}, {mo['last_month'][:7]}\nglobal Moran's I {gl['I']:.2f} (perm. p {gl['p_sim']:.4f}); queen W, 49 units")
    from matplotlib.patches import Patch
    axs[1].legend(handles=[Patch(color=cols[k], label=lab[k]) for k in (1, 3, 4, 2, 0)], loc="lower left", fontsize=7, frameon=False)
    plt.tight_layout()
    p = FIG / "map_lisa_unemployment.png"
    fig.savefig(p, dpi=110)
    plt.close(fig)
    return [p.name]


def fig_divisions(inp, g) -> list[str]:
    d = division_layout(g[~g.abbr.isin(["AK", "HI"])])
    divs = list(dt.DIVISIONS)
    dp = sp.division_panel()
    lv = dp["levels"]
    L = int(dp["head"].index.max())
    # SA m/m approximation: division NSA m/m minus the national seasonal component (US NSA m/m - US SA m/m)
    from ai_trader.research import macro_models as mm
    V = mm.Vintages(["CPIAUCSL"])
    sa = mm.series_asof(V, "CPIAUCSL", mm.utc(date.today()))
    us_seas = 100 * (math.log(lv.loc[L, "CPIAUCNS"] / lv.loc[L - 1, "CPIAUCNS"]) - math.log(sa[L] / sa[L - 1])) if (L in sa and L - 1 in sa) else float("nan")
    mom = {dv: 100 * math.log(lv.loc[L, f"CUUR{dv}SA0"] / lv.loc[L - 1, f"CUUR{dv}SA0"]) - us_seas for dv in divs}
    fh = division_forecasts(inp, "head")
    fc = division_forecasts(inp, "core")
    panels = [("head", dict(zip(divs, dp["head"].loc[L])), f"Headline CPI YoY, {dt.im(L):%b %Y} (%)", "YlOrRd", (1.0, 5.0)),
              ("core", dict(zip(divs, dp["core"].loc[L])), f"Core CPI YoY, {dt.im(L):%b %Y} (%)", "YlOrRd", (1.0, 5.0)),
              ("mom", mom, f"Headline CPI m/m, {dt.im(L):%b %Y} (% , SA approx.)", "RdBu_r", (-0.6, 0.6))]
    for h in (6, 12):
        if h in fh["paths"]:
            panels.append((f"fh{h}", dict(zip(divs, fh["paths"][h]["yoy"])), f"Headline YoY forecast {fh['paths'][h]['month'][:7]} (±{1.2816 * fh['paths'][h]['sd']:.1f} pp, 80%)", "YlOrRd", (1.0, 5.0)))
        if h in fc["paths"]:
            panels.append((f"fc{h}", dict(zip(divs, fc["paths"][h]["yoy"])), f"Core YoY forecast {fc['paths'][h]['month'][:7]} (±{1.2816 * fc['paths'][h]['sd']:.1f} pp, 80%)", "YlOrRd", (1.0, 5.0)))
    n = len(panels)
    fig, axs = plt.subplots(math.ceil(n / 2), 2, figsize=(13, 3.6 * math.ceil(n / 2)))
    axs = axs.ravel()
    for ax, (key, vals, title, cmap, (lo, hi)) in zip(axs, panels):
        dd = d.assign(v=d["div"].map(vals))
        dd.plot(column="v", cmap=cmap, vmin=lo, vmax=hi, ax=ax, edgecolor="white", linewidth=0.6)
        for _, r in dd.iterrows():
            p = r.geometry.representative_point()
            ax.text(p.x, p.y, f"{dt.DIVISIONS[r['div']]}\n{r.v:+.2f}" if key == "mom" else f"{dt.DIVISIONS[r['div']]}\n{r.v:.1f}",
                    ha="center", va="center", fontsize=6.5)
        sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(lo, hi))
        plt.colorbar(sm, ax=ax, fraction=0.03, pad=0.01)
        _ax_map(ax, title)
    for ax in axs[n:]:
        ax.set_axis_off()
    fig.suptitle("BLS CPI by census division (NSA, unrevised; forecasts = national model + shrunk division gap)", fontsize=11)
    plt.tight_layout(rect=(0, 0, 1, 0.98))
    p = FIG / "map_division_inflation.png"
    fig.savefig(p, dpi=110)
    plt.close(fig)
    # metros as bubbles
    my = sp.metro_yoy()
    Lm = int(my.index.max())
    import geopandas as gpd
    pts = gpd.GeoDataFrame({"name": [m[1] for m in dt.METROS], "yoy": my.loc[Lm].to_numpy()},
                           geometry=gpd.points_from_xy([m[3] for m in dt.METROS], [m[2] for m in dt.METROS]), crs=4326).to_crs(5070)
    pts = pts[~pts.name.isin(["Urban Hawaii", "Urban Alaska"])]
    fig, ax = plt.subplots(figsize=(11, 6))
    d.plot(ax=ax, color="#f2f2f2", edgecolor="#999999", linewidth=0.5)
    sc = ax.scatter(pts.geometry.x, pts.geometry.y, c=pts.yoy, cmap="YlOrRd", vmin=1, vmax=5, s=220, edgecolor="k", linewidth=0.5, zorder=3)
    for _, r in pts.iterrows():
        ax.text(r.geometry.x, r.geometry.y + 9e4, f"{r['name']} {r.yoy:.1f}", ha="center", fontsize=6.5, zorder=4)
    plt.colorbar(sc, ax=ax, fraction=0.03, label="YoY %")
    mi = inp["moran"]
    _ax_map(ax, f"Metro CPI YoY, {dt.im(Lm):%b %Y} (bimonthly metros log-interpolated); Moran's I significant in "
                f"{100 * mi['H9']['llm_in_sample']['share']:.0f}% of months")
    plt.tight_layout()
    p2 = FIG / "map_metro_inflation.png"
    fig.savefig(p2, dpi=110)
    plt.close(fig)
    return [p.name, p2.name]


def fig_state_modelled(inp, g) -> list[str]:
    m = state_inflation_model(inp)
    fh = division_forecasts(inp, "head")
    divs = list(dt.DIVISIONS)
    ur = m["_ur"]
    du = m["_du"]
    Lu = int(ur.index.max())
    h12 = max(fh["paths"])
    f12 = dict(zip(divs, fh["paths"][h12]["yoy"]))
    sd_f = fh["paths"][h12]["sd"]
    # forecast for month L+h12 uses u 12 months before the target; target L+h12 needs u at L+h12-12 <= Lu
    tgt = dt.mi(date.fromisoformat(fh["paths"][h12]["month"]))
    ku = min(tgt - 12, Lu)
    fv, fs = {}, {}
    for s in dt.ABBR:
        d = dt.STATE_DIV[s]
        gap = float(ur.loc[ku, s] - du.loc[ku, d])
        fv[s] = f12[d] + m["beta"] * gap
        fs[s] = math.sqrt(m["sigma_within"] ** 2 + (m["se_beta"] * gap) ** 2 + sd_f**2)
    fig, axs = plt.subplots(2, 2, figsize=(13, 8))
    choropleth(axs[0, 0], g, m["head"]["yoy"], "YlOrRd", 1.0, 5.0, f"MODELLED state headline CPI YoY, {m['head']['month'][:7]} (%)", "%")
    choropleth(axs[0, 1], g, m["head"]["sd"], "Greys", 0.0, 2.5, "its uncertainty: 1 sd (pp)", "pp", fmt="{:.1f}")
    choropleth(axs[1, 0], g, fv, "YlOrRd", 1.0, 5.0, f"MODELLED state headline YoY forecast, {fh['paths'][h12]['month'][:7]} (%)", "%")
    choropleth(axs[1, 1], g, fs, "Greys", 0.0, 2.5, "its uncertainty: 1 sd (pp)", "pp", fmt="{:.1f}")
    for ax in axs.ravel():
        ax.text(0.5, 0.02, "MODELLED - BLS does not publish state CPI", transform=ax.transAxes, ha="center", fontsize=9, color="#b00000", weight="bold")
    fig.suptitle(f"State inflation is NOT published monthly. Model: division CPI YoY + {m['beta']:.2f} x (state - division unemployment, 12 months earlier)\n"
                 f"[{m['model'].upper()} direct effect, division panel]; within-division metro dispersion sd {m['sigma_within']:.2f} pp", fontsize=10)
    plt.tight_layout(rect=(0, 0, 1, 0.95))
    p = FIG / "map_state_inflation_MODELLED.png"
    fig.savefig(p, dpi=110)
    plt.close(fig)
    # BEA published state price levels (annual)
    ls = dt.latest_states()
    rpp = ls[ls.series_id.str.endswith("RPPALL")]
    ir = ls[ls.series_id.str.endswith("IRPD")]
    yr = max(o.year for o in rpp.obs)
    r1 = {s[:2]: v for s, o, v in zip(rpp.series_id, rpp.obs, rpp.value) if o.year == yr}
    irp = ir.assign(st=ir.series_id.str[:2], y=[o.year for o in ir.obs]).pivot_table(index="y", columns="st", values="value")
    infl = (100 * np.log(irp.loc[yr] / irp.loc[yr - 1])).to_dict()
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.6))
    choropleth(axs[0], g, r1, "PuOr_r", 85, 115, f"BEA regional price parity, all items, {yr} (US = 100)", "index", fmt="{:.0f}")
    choropleth(axs[1], g, infl, "YlOrRd", 1.0, 4.0, f"BEA implicit regional price deflator, change {yr - 1}-{yr} (%, annual, published)", "%")
    plt.tight_layout()
    p2 = FIG / "map_bea_state_prices.png"
    fig.savefig(p2, dpi=110)
    plt.close(fig)
    return [p.name, p2.name]


def fig_national(inp) -> list[str]:
    nat = inp["nat"]
    files = []
    for q, lab in (("yoy", "YoY %"), ("mom", "m/m %"), ("ann3", "3-month annualised %")):
        fig, axs = plt.subplots(2, 2, figsize=(13, 7.5), sharex=True)
        for ax, (n, t) in zip(axs.ravel(), nat["targets"].items()):
            lv = {date.fromisoformat(k): v for k, v in t["log_levels_x100"].items()}
            ks = sorted(lv)
            mi = {dt.mi(k): v for k, v in lv.items()}
            hist = []
            for k in ks:
                i = dt.mi(k)
                lag = {"yoy": 12, "mom": 1, "ann3": 3}[q]
                if i - lag in mi:
                    d = mi[i] - mi[i - lag]
                    hist.append((k, 100 * (math.exp((d * (12 / lag if q == "ann3" else 1)) / 100) - 1)))
            hx = [pd.Timestamp(a) for a, _ in hist if a.year >= 2018]
            hy = [b for a, b in hist if a.year >= 2018]
            ax.plot(hx, hy, color="#333333", lw=1.4, label="actual (latest vintage)")
            b = pd.DataFrame(t["bands"][q])
            fx = [pd.Timestamp(m) for m in b.month]
            ax.fill_between(fx, b.q05, b.q95, color="#c0392b", alpha=0.15, label="90%")
            ax.fill_between(fx, b.q10, b.q90, color="#c0392b", alpha=0.2, label="80%")
            ax.fill_between(fx, b.q25, b.q75, color="#c0392b", alpha=0.3, label="50%")
            ax.plot([hx[-1]] + fx, [hy[-1]] + list(b.point), color="#c0392b", lw=1.6, label=f"forecast ({t['model']})")
            ax.axhline(2.0, color="#2c7bb6", lw=0.8, ls="--")
            ax.set_title(f"{NAMES[n]} ({t['fred_id']}): last {t['last_month'][:7]}", fontsize=10)
            ax.set_ylabel(lab)
        axs[0, 0].legend(fontsize=7, loc="upper right")
        fig.suptitle(f"US inflation forecasts as of {nat['as_of'][:10]} (FRED-MD vintage {nat['targets']['CPI']['fredmd_vintage'][:7]}; "
                     "bands = Student-t on the model's own real-time errors 2000-2026, COVID targets excluded)", fontsize=10)
        plt.tight_layout()
        p = FIG / f"fan_national_{q}.png"
        fig.savefig(p, dpi=110)
        plt.close(fig)
        files.append(p.name)
    return files


def maps() -> list[str]:
    FIG.mkdir(parents=True, exist_ok=True)
    inp = load_inputs()
    g = layout("20m")
    files = fig_national(inp) + fig_unemployment(inp, g) + fig_lisa(inp, g) + fig_divisions(inp, g) + fig_state_modelled(inp, g)
    (dt.D / "figures.json").write_text(json.dumps(files))
    return files


# ====================================================================== manim data


def _poly_coords(geom, tol: float, scale: float, x0: float, y0: float) -> list[list[list[float]]]:
    geom = geom.simplify(tol, preserve_topology=True)
    polys = list(geom.geoms) if geom.geom_type == "MultiPolygon" else [geom]
    out = []
    big = max(polys, key=lambda q: q.area)
    for p in polys:
        if p.area < 2.5e9 and p is not big:  # drop tiny islands (< 2,500 km2) to keep scenes light; keep each unit's main part
            continue
        xy = np.asarray(p.exterior.coords)[:-1]
        out.append([[round((x - x0) * scale, 4), round((y - y0) * scale, 4)] for x, y in xy])
    return out


def anim_data() -> list[str]:
    ANIM.mkdir(parents=True, exist_ok=True)
    inp = load_inputs()
    g = layout("20m")
    b = g.total_bounds
    x0, y0 = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
    scale = 12.0 / (b[2] - b[0])  # map ~12 manim units wide
    shapes = {r.abbr: _poly_coords(r.geometry, 12000, scale, x0, y0) for _, r in g.iterrows()}
    d = division_layout(g[~g.abbr.isin(["AK", "HI"])])
    dshapes = {r["div"]: _poly_coords(r.geometry, 12000, scale, x0, y0) for _, r in d.iterrows()}
    ur = sp.state_ur_latest()
    star = inp["star"]
    cur = star["current"]
    paths = {}
    for h in range(1, 13):
        m = ur_forecast_model(star, h)
        paths[h] = {"model": m, "u": cur["paths"][str(h)][m], "band80": ur_bands(h)}
    files = []
    p = ANIM / "unemployment.json"
    p.write_text(json.dumps({"states": dt.ABBR, "shapes": shapes, "months": [dt.im(k).isoformat()[:7] for k in ur.index],
                             "u": np.round(ur.to_numpy(), 2).tolist(), "forecast": paths, "last_month": cur["last_month"][:7]}))
    files.append(p.name)
    nat = inp["nat"]
    series = {}
    for n, t in nat["targets"].items():
        lv = {dt.mi(date.fromisoformat(k)): v for k, v in t["log_levels_x100"].items()}
        ks = sorted(k for k in lv if k - 12 in lv)
        series[n] = {"hist": [[dt.im(k).isoformat()[:7], round(100 * (math.exp((lv[k] - lv[k - 12]) / 100) - 1), 3)] for k in ks],
                     "fc": t["bands"]["yoy"], "model": t["model"]}
    p = ANIM / "national.json"
    p.write_text(json.dumps({"as_of": nat["as_of"][:10], "series": series}))
    files.append(p.name)
    dp = sp.division_panel()
    fh = division_forecasts(inp, "head")
    p = ANIM / "divisions.json"
    p.write_text(json.dumps({"divs": list(dt.DIVISIONS), "names": dt.DIVISIONS, "shapes": dshapes,
                             "months": [dt.im(k).isoformat()[:7] for k in dp["head"].index], "yoy": np.round(dp["head"].to_numpy(), 2).tolist(),
                             "forecast": {str(h): v for h, v in fh["paths"].items()}}))
    files.append(p.name)
    return files


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["maps", "anim", "all"])
    a = ap.parse_args(argv)
    if a.cmd in ("maps", "all"):
        print("maps", maps(), flush=True)
    if a.cmd in ("anim", "all"):
        print("anim", anim_data(), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
