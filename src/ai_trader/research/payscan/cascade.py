"""PAYSCAN D-PAY-7 CASC: post-liquidation-cascade overshoot (fade) and continuation, L20 4h (class E).

Cascade bar (CASCADE proxy): pct_doi_90 <= 0.10 and |z_bar| >= 2 at the 4h close t (data/research/cascade/feat). Entry at
the close t; FADE side = -sign(z_bar); payment = side x (C_t+h / C_t - 1) (from the next h / 4h bar log returns, all bars
consecutive; simple return because it is dollar P&L), h = 24 h primary, 4 h sensitivity; also in sigma4_t units (sigma4_t from the FUNDR / MODX frame at the
close t). Cost: taker round trip 15 bp (maker-in / taker-out 10.8 bp as information); funding over the hold = side x
the latest settled rate at t (fundr feat 'last') x h / 8 h. CONT = the sign-flipped trade (same cost and funding rule).
Events at the same close are averaged, then per UTC day; NW lag >= 5.
"""

from __future__ import annotations

import numpy as np
import polars as pl

from ai_trader.research.payscan import common as C

FEAT = C.ROOT / "data" / "research" / "cascade" / "feat"
FFEAT = C.ROOT / "data" / "research" / "fundr" / "feat"
FRAMES = C.ROOT / "data" / "research" / "fundr" / "frames"
Q, K = 0.10, 2.0
COST_TAKER = 2 * C.PERP_TAKER
COST_MIX = C.PERP_MAKER + C.PERP_TAKER
BAR = 4 * C.H


def events(h_bars: int) -> pl.DataFrame:
    from ai_trader.research.fundr.data import L20

    rows = []
    for s in L20:
        f = pl.read_parquet(FEAT / f"{s}.parquet").sort("close_ms")
        g = pl.read_parquet(FFEAT / f"{s}.parquet").select("close_ms", "last")
        sg = pl.read_parquet(FRAMES / f"{s}.parquet").select("close_ms", "sigma4")
        f = f.join(g, on="close_ms", how="left").join(sg, on="close_ms", how="left")
        cms, z, r, pd90, last, s4 = (f[c].to_numpy() for c in ("close_ms", "z_bar", "r_bar", "pct_doi_90", "last", "sigma4"))
        n = len(cms)
        ev = np.where((pd90 <= Q) & (np.abs(z) >= K))[0]
        for i in ev:
            if i + h_bars >= n or cms[i + h_bars] - cms[i] != h_bars * BAR:
                continue
            fr = r[i + 1: i + 1 + h_bars]
            if not np.isfinite(fr).all():
                continue
            sig = s4[i]
            side = -np.sign(z[i])
            ret = float(np.expm1(fr.sum()))          # dollar P&L of the held position: simple return
            rate = float(last[i]) if np.isfinite(last[i]) else 0.0
            fund_cost = side * rate * (h_bars * 4 / 8)
            rows.append({"sym": s, "close_ms": int(cms[i]), "dir": int(np.sign(z[i])), "z": float(z[i]), "fade_ret": side * ret,
                         "sigma": float(sig), "fund_fade": fund_cost, "fund_cont": -fund_cost, "h": h_bars})
    return pl.DataFrame(rows)


def _row(e: pl.DataFrame, which: str, reg: dict, h: int, screened: bool) -> C.Row:
    sgn = 1.0 if which == "FADE" else -1.0
    e = e.with_columns((sgn * pl.col("fade_ret")).alias("g"), pl.col(f"fund_{which.lower()}").alias("fc"))
    e = e.with_columns((pl.col("g") - COST_TAKER - pl.col("fc")).alias("m"))
    per_close = e.group_by("close_ms").agg(pl.col("g").mean(), pl.col("m").mean(), pl.col("fc").mean(), pl.len().alias("k"))
    per_close = per_close.with_columns(((pl.col("close_ms") - C.H) // C.DAY).alias("day"))
    daily = per_close.group_by("day").agg(pl.col("g").mean(), pl.col("m").mean(), pl.col("fc").mean(), pl.col("close_ms").min(), pl.col("k").sum()).sort("day")
    vol, fund, v0 = C.regime_at(reg, daily["close_ms"].to_numpy())
    o = pl.DataFrame({"day": daily["day"].to_numpy(), "vol": vol, "fund": fund, "v0": v0, "gross": daily["g"], "cost": COST_TAKER + daily["fc"],
                      "margin": daily["m"], "cash": np.zeros(daily.height), "events": daily["k"]})
    extra = {"cost_taker_bp": COST_TAKER * 1e4, "cost_mixed_bp": COST_MIX * 1e4}
    for sg in ("IS", "HO"):
        ee = e.filter(((pl.col("close_ms") - C.H) // C.DAY < C.CUT_D) == (sg == "IS"))
        if ee.height:
            zs = (ee["g"] / (ee["sigma"] * np.sqrt(h))).to_numpy()
            extra[sg] = {"events": ee.height, "gross_bp_per_event": float(ee["g"].mean() * 1e4), "margin_bp_per_event": float(ee["m"].mean() * 1e4),
                         "margin_mixed_bp_per_event": float((ee["g"] - COST_MIX - ee["fc"]).mean() * 1e4),
                         "gross_sigma_per_event": float(np.nanmean(zs)), "funding_bp_per_event": float(ee["fc"].mean() * 1e4),
                         "long_flush_gross_bp": float(ee.filter(pl.col("dir") < 0)["g"].mean() * 1e4) if (ee["dir"] < 0).any() else None,
                         "short_squeeze_gross_bp": float(ee.filter(pl.col("dir") > 0)["g"].mean() * 1e4) if (ee["dir"] > 0).any() else None,
                         "long_flush_events": int((ee["dir"] < 0).sum()), "short_squeeze_events": int((ee["dir"] > 0).sum()),
                         "long_flush_gross_sigma": float(np.nanmean(zs[(ee["dir"] < 0).to_numpy()])) if (ee["dir"] < 0).any() else None,
                         "short_squeeze_gross_sigma": float(np.nanmean(zs[(ee["dir"] > 0).to_numpy()])) if (ee["dir"] > 0).any() else None,
                         "median_sigma4": float(np.nanmedian(ee["sigma"].to_numpy()))}
    hrs = h * 4
    return C.Row(f"CASC-{which}-{hrs}H", f"post-cascade {which.lower()} over {hrs} h, L20 4h", "E", "per event-day, fraction (bp x 1e-4)",
                 "event", float(o.height) / max(1.0, (o["day"].max() - o["day"].min()) / 365.25), None, 1.0, 5, o, o["gross"].to_numpy(), "event-day",
                 screened=screened, extra=extra)


def rows() -> list[C.Row]:
    reg = C.load_regimes()
    out = []
    for h, scr in ((6, True), (1, False)):
        e = events(h)
        out.append(_row(e, "FADE", reg, h, scr))
        out.append(_row(e, "CONT", reg, h, scr))
    return out
