"""CRLEAD run (frozen at the premise commit; executed once after registration and the ledger entry): DIR-STOPBURST-BASK.

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.crlead.run

Primary: bursts (K from the premise, dominance 0.75) on EDGE20's Binance universe-L stream; y = -s x 72 h basket move / sigma_72;
M = mean y per cell. Lines per cell = the widest of the premise's fixed placebo families (near and far shifts, raw and centred; premise_nulls.npz) and this
run's centred whole-block bootstrap of the real y (30-day blocks; 1,000 worlds). IS supports iff M > 0 and M > hi; contradicts iff
M < lo. HO supports iff IS supports and M_HO > hi_HO; contradicts iff M_HO < lo_HO. Diagnostics: CR1 t, p_hi / p_lo, shares.
Arms (no verdict weight; each with its own placebo (raw, centred) and bootstrap lines computed here): 24 h / 168 h horizons, no
dominance filter, K = the IS q95 count, long-stop / short-stop bursts alone (side-conditioned), BTC-hedged basket move, first burst
per episode (declustered), net of a taker round trip on every constituent, the Bybit-only stream (BYSTREAM's frozen stream with
SPECLIQ's frozen basket; its own K from its IS counts), raw log units. The forward id (OSA-SHORTBR-TAIL-F) is not read here.
"""

from __future__ import annotations

import json

import numpy as np

from . import common as C
from . import premise as PR


def _cell(P: dict, K: int, c: str, zcol: str = "z72", dom=C.DOM, fixed: dict | None = None, rng=None, subset=None) -> dict:
    Bs = C.burst_set(P, K, dom, zcol, c, with_y=True)
    if subset is not None:
        keep = subset(Bs)
        Bs = {k: (v[keep] if isinstance(v, np.ndarray) and len(v) == len(keep) else v) for k, v in Bs.items()}
        Bs["ep"] = C.episodes(Bs["ib"], C.EXCL_H // 4)
    n = len(Bs["ib"])
    if n < 3:
        return {"n": n, "skipped": True}
    if fixed is not None:
        fam = {"placebo": fixed["placebo"], "placebo_c": fixed["placebo"] - np.nanmean(fixed["placebo"]),
               "placebo_far": fixed["placebo_far"], "placebo_far_c": fixed["placebo_far"] - np.nanmean(fixed["placebo_far"]),
               "blockboot": C.block_boot(Bs["y"], Bs["blk"], rng, C.N_WORLD)}
        extra = {"placebo_source": "premise (fixed)"}
    else:
        nf = C.null_families(P, K, Bs, zcol, rng, dom)
        fam = nf["fam"]
        extra = {"placebo_source": "run", "episodes_without_shift": nf["episodes_without_shift"]}
    L = C.fam_lines(fam)
    M = float(np.mean(Bs["y"]))
    ph, pl = C.pvals(M, fam)
    d = C.mean_cr1(Bs["y"], Bs["blk"])
    r = C.reading(M, L)
    return {"n": n, "episodes": int(len(np.unique(Bs["ep"]))), "M": M, "median": float(np.median(Bs["y"])), "share_pos": float(np.mean(Bs["y"] > 0)),
            "t_cr1": d["t"], "se_cr1": d["se"], "G": d["G"], "hi": L["hi"], "lo": L["lo"], "by_family": L["by_family"],
            "placebo_centre": float(np.nanmean(fam["placebo"])), "p_hi": ph, "p_lo": pl, **r,
            "M_long_stopped": float(np.mean(Bs["y"][Bs["side"] > 0])) if (Bs["side"] > 0).any() else None,
            "M_short_stopped": float(np.mean(Bs["y"][Bs["side"] < 0])) if (Bs["side"] < 0).any() else None,
            "n_long_stopped": int((Bs["side"] > 0).sum()), **extra, "_y": Bs["y"], "_ib": Bs["ib"], "_side": Bs["side"]}


def _plain(d: dict) -> dict:
    return {k: v for k, v in d.items() if not k.startswith("_")}


def _scramble(P: dict, rng) -> None:
    """Smoke mode only: every outcome column replaced by t(3) noise (no real move is read)."""
    for k in [k for k in P if k.startswith("z")]:
        P[k] = np.where(np.isfinite(P[k]), rng.standard_t(3, size=len(P[k])), np.nan)


def main(smoke: bool = False) -> dict:
    """smoke=True: the code paths on scrambled outcomes (premise check; keys only; nothing saved)."""
    if smoke:
        pr = {"K": C.load("premise_census.json")["K"]}
    else:
        pr = C.gate()
    K = int(pr["K"])
    P, X = PR.build_panel()
    if smoke:
        _scramble(P, np.random.default_rng(1))
    elif PR.panel_sha(P) != pr["panel_sha"]:
        raise SystemExit("CRLEAD: the burst panel changed since the premise (RB-1)")
    fz = np.load(C.OUT / "premise_nulls.npz", allow_pickle=False)
    rng = np.random.default_rng(C.SEED + 100)
    res: dict = {"K": K, "version": C.VERSION}
    prim = {}
    for c in C.CELLS:
        key = f"{c}_placebo"
        prim[c] = _cell(P, K, c, fixed={"placebo": fz[key], "placebo_far": fz[f"{c}_placebo_far"]} if key in fz.files else None, rng=rng)
        if not smoke:
            C.log("[primary]", c, json.dumps(_plain(prim[c]), default=str)[:600])
    v = C.seg_verdicts(prim["IS"], prim["HO"] if not prim["HO"].get("skipped") else {})
    res["primary"] = {c: _plain(d) for c, d in prim.items()}
    res["verdicts"] = v
    # ---- arms
    rng = np.random.default_rng(C.SEED + 200)
    arms = {}
    for h in C.ARM_H:
        arms[f"h{h}"] = {c: _plain(_cell(P, K, c, f"z{h}", rng=rng)) for c in ("IS", "HO")}
    arms["no_dominance"] = {c: _plain(_cell(P, K, c, dom=None, rng=rng)) for c in ("IS", "HO")}
    cz = C.load("premise_census.json")
    K95 = int(cz["stop_count_quantiles_IS_bars_with_stop"]["0.95"])
    arms[f"K{K95}"] = {c: _plain(_cell(P, K95, c, rng=rng)) for c in ("IS", "HO")}
    arms["long_stopped_only"] = {c: _plain(_cell(P, K, c, rng=rng, subset=lambda b: b["side"] > 0)) for c in ("IS", "E1", "E2", "E3", "HO")}
    arms["short_stopped_only"] = {c: _plain(_cell(P, K, c, rng=rng, subset=lambda b: b["side"] < 0)) for c in ("IS", "E1", "E2", "E3", "HO")}
    arms["btc_hedged"] = {c: _plain(_cell(P, K, c, "z72_btch", rng=rng)) for c in ("IS", "E1", "E2", "E3", "HO")}

    def first_of_episode(b):
        keep = np.zeros(len(b["ib"]), bool)
        _, i0 = np.unique(b["ep"], return_index=True)
        keep[i0] = True
        return keep

    arms["declustered"] = {c: _plain(_cell(P, K, c, rng=rng, subset=first_of_episode)) for c in ("IS", "HO")}
    # net of a taker round trip on every constituent (cost / sigma_72 at each burst), against the primary's lines
    rt = float(cz["cost"]["round_trip_log"])
    net = {}
    for c in ("IS", "HO"):
        d = prim[c]
        if d.get("skipped"):
            continue
        s72 = P["sig1"][d["_ib"]] * np.sqrt(C.H_TARGET)
        yn = d["_y"] - rt / s72
        net[c] = {"M_net": float(np.mean(yn)), "mean_cost_sigma": float(np.mean(rt / s72)), "hi": d["hi"], "pass_net": bool(np.mean(yn) > max(d["hi"], 0))}
        # raw log units (not sigma-scaled): mean signed basket move and its cost (in smoke mode y x sigma, i.e. noise)
        if smoke:
            raw = d["_y"] * s72
        else:
            raw = -d["_side"] * C.moves(C.level_cs(X["B"]["rb"]), ((P["g"][d["_ib"]] - X["B"]["t0"]) // C.H1), C.H_TARGET,
                                        int((C.BN_END - X["B"]["t0"]) // C.H1))
        net[c]["M_raw_log"] = float(np.nanmean(raw))
        net[c]["M_raw_log_net"] = float(np.nanmean(raw) - rt)
    arms["net_and_raw"] = net
    # Bybit-only stream
    try:
        by = C.by_panel()
        Sb = {"exit_i": by["S"]["exit_i"], "side": np.asarray(by["S"]["side"], np.int64), "why": np.asarray(by["S"]["why"], dtype=object)}
        Pb = C.grid_panel(Sb, by["B"], by["g0"], by["g1"], by["end"])
        if smoke:
            _scramble(Pb, np.random.default_rng(2))
        cut = C.ms(2026, 7, 1)
        Pb["era"] = np.where((Pb["g"] >= C.ms(2025, 2, 1)) & (Pb["g"] < cut), 0, np.where(Pb["g"] >= cut, 3, -1)).astype(np.int64)
        Pb["blk"] = np.where(Pb["era"] == 0, C.E20.block_ids(Pb["g"], C.ms(2025, 2, 1), C.BLOCK_D),
                             np.where(Pb["era"] == 3, 1000 * 3 + C.E20.block_ids(Pb["g"], cut, C.BLOCK_D), -1))
        Kb = int(cz["bybit_arm"]["K"])
        arms["bybit_only"] = {"K": Kb, "IS": _plain(_cell(Pb, Kb, "IS", rng=rng)), "HO": _plain(_cell(Pb, Kb, "HO", rng=rng))}
    except Exception as ex:  # noqa: BLE001
        arms["bybit_only"] = {"error": repr(ex)}
    res["arms"] = arms
    # ---- multiplicity (one historical id in this programme; the forward id reads in 2028)
    p = prim["IS"]["p_hi"]
    nt = {f: C.n_trials(f) for f in ("FORECAST", "PROGRAM")}
    res["multiplicity"] = {"decisive_p": p, "holm": p, "n_trials": nt,
                           "sidak": {f: float(1 - (1 - p) ** n) for f, n in nt.items()}}
    res["tier3a"] = False
    if smoke:
        C.log("[smoke] keys", sorted(res), sorted(res["arms"]), res["verdicts"].keys(), "bybit error:", res["arms"]["bybit_only"].get("error"),
              "skipped:", {a: [c for c, d in v.items() if isinstance(d, dict) and d.get("skipped")] for a, v in res["arms"].items() if isinstance(v, dict)})
        return {"keys": sorted(res)}
    C.save("res.json", res)
    C.log("[run]", v, json.dumps(res["multiplicity"]))
    return res


if __name__ == "__main__":
    import sys

    main(smoke="smoke" in sys.argv[1:])
