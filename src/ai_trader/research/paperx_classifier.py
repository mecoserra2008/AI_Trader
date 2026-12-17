"""PAPERX Phase 1: a replicability prior for papers ("will this paper's result survive for us?").

    uv run python -m ai_trader.research.paperx_classifier      # -> data/research/paperx/classifier.json

Three parts, linear-first (ARCHITECTURE §1.6) and with no tuning on our outcomes:

1. FEATURES: nine binary, ex-ante features of a paper's claim, each with a sign fixed in advance from the meta-research
   literature (sources in FEATURES[*]["basis"]).
2. Calibration on OUR track record: 43 published claims we tested (CALIB), each mapped to the registered hypotheses /
   rules that tested it and to the outcome we got (1 = survived here, 0 = refuted, flipped or a null rule). The features
   were coded twice: BLIND (by a separate agent that saw only the paper and the claim, never our outcomes or repo) and
   by the PAPERX agent (who knew the outcomes, so hindsight-exposed). The blind codes are primary.
   Classifiers: (a) a unit-weight checklist with the a-priori signs (nothing fitted); (b) L2 logistic regression
   (C = 0.5, fixed before fitting) scored leave-one-out. Both are scored by AUC against the outcomes.
3. Scoring of every paper note (docs/paper_notes/*.md) with both, then a low/mid-frequency, venue-implementable shortlist.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "data" / "research" / "paperx"

FEATURES = {
    "mech": {"sign": +1, "def": "economic mechanism with a compensated risk, a constrained/forced counterparty or a structural flow",
             "basis": "Harvey-Liu-Zhu 2016 (economic prior lowers the hurdle); Jensen-Kelly-Pedersen 2023 (themes with economic content replicate); econ_gate.py prior multiplier"},
    "second_moment": {"sign": +1, "def": "claim about volatility / risk / distribution / microstructure law, not the mean",
                      "basis": "volatility clustering is a universal stylised fact (Cont 2001); first-moment predictability is weak and decays (McLean-Pontiff 2016)"},
    "hurdle": {"sign": +1, "def": "original evidence clears t >= 3 or is overwhelming in sample size",
               "basis": "Harvey-Liu-Zhu 2016 (t > 3); Hou-Xue-Zhang 2020 (65 % of 452 anomalies fail |t| 1.96, 82 % fail 2.78)"},
    "replicated": {"sign": +1, "def": "independent replication across markets, countries or decades",
                   "basis": "Jensen-Kelly-Pedersen 2023 (most factors replicate out of sample in 93 countries)"},
    "decay": {"sign": -1, "def": "documented post-publication decay or known out-of-sample failure",
              "basis": "McLean-Pontiff 2016 (returns 26 % lower out of sample, 58 % lower post-publication); Cederburg et al. 2020"},
    "cost_ok": {"sign": +1, "def": "low turnover (hold >= ~1 week), net of realistic costs, or not a trading claim",
                "basis": "Novy-Marx-Velikov 2016 (anomalies with < 50 %/month turnover mostly survive costs, few above)"},
    "venue_match": {"sign": +1, "def": "established on crypto/perps, or its mechanism exists on a 24/7 perp venue",
                    "basis": "mechanism transfer; our TradFi-session failures (R-TF-1..7)"},
    "dof_low": {"sign": +1, "def": "one pre-specified rule/model with few free parameters",
                "basis": "Bailey-Lopez de Prado 2014 (DSR), Bailey et al. 2017 (PBO): selection over many variants inflates results"},
    "hf": {"sign": -1, "def": "depends on sub-hour timing or microstructure",
           "basis": "costs and fill realism scale with frequency (Novy-Marx-Velikov 2016); the user's low/mid-frequency mandate"},
}
FKEYS = list(FEATURES)

# (id, paper, claim, our evidence, outcome y, blind code, PAPERX code); codes are FKEYS order as 0/1 strings
CALIB = [
    ("C01", "Corsi 2009 HAR", "HAR beats EWMA for daily RV", "H-VCL1, H-VOLTF-1 (S/S)", 1, "011101110", "111101110"),
    ("C02", "Bollerslev-Patton-Quaedvlieg 2016 HARQ", "HAR-Q beats level HAR", "R-VOL-23 (B; -5.1 % / -4.7 % QLIKE)", 1, "011101110", "111101110"),
    ("C03", "Patton-Sheppard 2015", "semivariance improves HAR", "H-VCL2, H-VOLTF-2 (X), R-LEV-4", 0, "011101110", "111101010"),
    ("C04", "Black 1976 / Christie 1982", "leverage effect on equity perps", "H-LEV1 (?/X)", 0, "111101010", "111101110"),
    ("C05", "Baur-Dimpfl 2018", "no / inverted leverage effect in crypto", "H-LEV2 (S/S)", 1, "011101110", "010001110"),
    ("C06", "Brandt-Diebold 2006 range estimators", "range inputs improve HAR", "H-VM3 (X/X), R-VOL-24", 0, "011101110", "011101110"),
    ("C07", "Moreira-Muir 2017", "volatility-managed exposure raises Sharpe", "H-VB1 (?/?), R-SIG-1 (B null)", 0, "001111110", "001111110"),
    ("C08", "Bacry-Mastromatteo-Muzy 2015 Hawkes", "Hawkes forecasts 2-sigma exceedances", "H-VB4 (X/X), H-JD2", 0, "010001100", "011101101"),
    ("C09", "Moskowitz-Ooi-Pedersen 2012", "crypto trend ensemble earns net", "H-TR1 (S/X), H-X2b (X/X), R-PX-3", 0, "101111110", "101111110"),
    ("C10", "Liu-Tsyvinski-Wu 2022", "crypto XS momentum", "H-WS08-15, H-XSEW-7, H-SEC1 (X)", 0, "001111110", "001001110"),
    ("C11", "Jegadeesh 1990 / Lehmann 1990", "crypto XS short-term reversal", "H-WS08-16 (X), H-SEC2 (X/S)", 0, "101111110", "101110110"),
    ("C12", "Schmeling-Schrimpf-Todorov 2026", "funding carry is a harvestable premium", "H-C1 (S/S; decayed, R-CARRY-1)", 1, "101111110", "101111110"),
    ("C13", "He-Manela-Ross-von Wachter 2022", "perp basis converges (next-hour)", "H-WS08-3 (S/S)", 1, "101100110", "101110111"),
    ("C14", "Bollerslev-Tauchen-Zhou 2009", "VRP predicts returns", "H-FU2 (X/S), WS08 casualty", 0, "101111010", "100101010"),
    ("C15", "Carr-Wu 2009 (weekend VRP exists)", "implied overprices weekend RV", "H-W7 (S/S)", 1, "111101010", "111101110"),
    ("C16", "Carr-Wu 2009 (harvest)", "selling weekend straddles earns net", "H-OPT1 (X/X)", 0, "101010011", "101000000"),
    ("C17", "Boyarchenko-Larsen-Whelan 2023", "off-hours drift reverts at the open", "H-TP1 (?/X)", 0, "101110011", "101010011"),
    ("C18", "Gao-Han-Li-Zhou 2018", "intraday momentum", "H-TF4 (?/X)", 0, "001110011", "101110011"),
    ("C19", "Zarattini-Aziz 2023", "opening-range breakout", "H-TF3 (?/X)", 0, "000000001", "000000001"),
    ("C20", "Ni-Pearson-Poteshman 2005", "expiry pinning in crypto", "H-NS2 (X/X), R-VOL-28", 0, "111101010", "111101010"),
    ("C21", "Hansen-Kim-Kimbrough 2024", "hour-of-week vol profile", "H-NS4 (S/S), R-VOL-26 (A)", 1, "111001100", "111101111"),
    ("C22", "Ehsani-Linnainmaa 2022", "strategy momentum", "H-PD3 (returns reverse), R-PD-7", 0, "001101110", "001101010"),
    ("C23", "Kelly-Pruitt-Su 2019 IPCA", "IPCA ranks strategies better than trailing Sharpe", "H-PD3 (S/S)", 1, "001101000", "001101000"),
    ("C24", "Fung-Hsieh 2001", "trend P&L is long convexity", "R-PD-2 (B), H-TR-13 (S/?)", 1, "111101110", "111101110"),
    ("C25", "Gatheral-Jaisson-Rosenbaum 2018", "log vol is rough", "H-RFSV1 (S/S), R-ROUGH-1 (A)", 1, "011101110", "011101110"),
    ("C26", "Lillo-Farmer 2004 / Bouchaud", "order signs long memory, transient impact", "H-WS10-11 (S/S)", 1, "111101111", "111101111"),
    ("C27", "Huang-Stoll 1997 / Glosten-Milgrom", "touch makers lose to adverse selection", "R-MMR-1 (B), H-MMR0-2", 1, "111101111", "101101111"),
    ("C28", "Avellaneda-Stoikov 2008 / GLFT 2013", "skewed quotes earn net", "H-WMQ-3 (-/X)", 0, "100000101", "000000101"),
    ("C29", "Osler 2003", "round numbers hold", "H-GEO13 (X/X)", 0, "101100010", "101100011"),
    ("C30", "Lo-MacKinlay 1988", "variance ratio switches trend / MR", "H-RG1 (X), R-PX-5", 0, "000000110", "001110100"),
    ("C31", "Cont-Kukanov-Stoikov 2014", "OFI predicts 5-15 min direction", "H-OF2 (-/X)", 0, "101110111", "101101111"),
    ("C32", "Easley-Lopez de Prado-O'Hara 2012", "VPIN gates quoting", "H-WKMMF-12 (X/X)", 0, "110011111", "110001101"),
    ("C33", "French 1980", "Monday return differs", "H-DOW1 (X/?), R-PX-6", 0, "001111010", "001110010"),
    ("C34", "Ang-Hodrick-Xing-Zhang 2006", "low idio-vol tokens earn more", "H-PAN2 (X/?)", 0, "001111010", "001101010"),
    ("C35", "Blitz-Huij-Martens 2011", "residual momentum", "H-PAN1 (X/?)", 0, "001101110", "001101010"),
    ("C36", "Moskowitz-Grinblatt 1999", "sector momentum", "H-SEC1 (X/X)", 0, "001111010", "001111010"),
    ("C37", "Gatev-Goetzmann-Rouwenhorst 2006", "RV spreads revert profitably at taker cost", "H-RV1-3 (X)", 0, "101110110", "101110100"),
    ("C38", "Christensen-Prabhala 1998 / Blair-Poon-Taylor 2001", "DVOL adds to HAR at 7d", "R-VOL-6 (B), H-WS08-22 (?/S)", 1, "011101110", "111101110"),
    ("C39", "Gu-Kelly-Xiu 2020", "ML forecasts next-day direction", "H-NN2, H-IC1, R-ML-5 (null)", 0, "001100000", "001100000"),
    ("C40", "Kronos 2025 (arXiv)", "zero-shot foundation model beats Student-t CRPS", "H-NNX-12 (X/X)", 0, "010001100", "010001100"),
    ("C41", "Brunnermeier-Pedersen 2009", "asymmetry stronger in drawdowns", "H-LEV3 (?/X)", 0, "111101110", "110001110"),
    ("C42", "Engle-Russell 1998 ACD", "ACD removes duration clustering", "H-MS1 (-/X)", 0, "011101111", "011101101"),
    ("C43", "Andersen-Bollerslev-Diebold-Vega 2003", "macro releases spike variance / jumps", "R-GEO-3 (A), R-WS05-2 (B)", 1, "111101111", "111101111"),
]

# Paper notes (docs/paper_notes/<slug>.md): kind 'empirical' (a testable claim about markets) or 'method' (a tool);
# claim id from CALIB when the note's main claim was in the calibration set, else an explicit code (PAPERX agent's).
NOTES = {
    "arian_norouzi_seco2024_cpcv_vs_walkforward": ("method", None),
    "arroyo_cartea_morenopino_zohren2024_fill_survival": ("method", None),
    "bacry_mastromatteo_muzy2015_hawkes_finance": ("empirical", "C08"),
    "bailey_borwein_lopezdeprado_zhu2017_pbo": ("method", None),
    "bailey_lopezdeprado2014_deflated_sharpe": ("method", None),
    "baltussen_da_lammers_martens2021_hedging_intraday_momentum": ("empirical", "101100011"),
    "boyarchenko_larsen_whelan2023_overnight_drift": ("empirical", "C17"),
    "buehler2020_market_generator_small_data": ("method", None),
    "byrd_hybinette_balch2020_abides": ("method", None),
    "carr_lopezdeprado2014_optimal_trading_rules_synthetic": ("method", None),
    "coletta2021_cgan_market_simulation": ("method", None),
    "cont_stoikov_talreja2010_queue_model": ("method", None),
    "ehsani_linnainmaa2022_factor_momentum": ("empirical", "C22"),
    "fung_hsieh2001_trend_followers": ("empirical", "C24"),
    "gao_han_li_zhou2018_intraday_momentum": ("empirical", "C18"),
    "garcia_seuma2026_liquidation_cascade_ews": ("empirical", "100001101"),
    "gu_kelly_xiu2020_ml_asset_pricing": ("empirical", "C39"),
    "haddad_kozak_santosh2020_factor_timing": ("empirical", "101001000"),
    "hansen_kim_kimbrough2024_crypto_periodicity": ("empirical", "C21"),
    "harvey_liu_zhu2016_cross_section_multiple_testing": ("method", None),
    "he_manela_ross_vonwachter2022_perpetual_futures": ("empirical", "C13"),
    "huang_lehalle_rosenbaum2015_queue_reactive": ("method", None),
    "kelly_pruitt_su2019_ipca": ("empirical", "C23"),
    "koshiyama_firoozye_treleaven2021_gans_strategy_tuning": ("method", None),
    "kyle_obizhaeva2016_microstructure_invariance": ("empirical", "111101110"),
    "liu_tsyvinski_wu2022_crypto_factors": ("empirical", "C10"),
    "lo_mackinlay_zhang2002_limit_order_executions": ("method", None),
    "lou_polk_skouras2019_overnight_intraday": ("empirical", "101100010"),
    "lucca_moench2015_pre_fomc_drift": ("empirical", "101111110"),
    "meucci2009_effective_number_of_bets": ("method", None),
    "morariu_patrichi_pakkanen2022_state_dependent_hawkes": ("method", None),
    "ni_pearson_poteshman2005_expiry_pinning": ("empirical", "C20"),
    "politis_romano1994_stationary_bootstrap": ("method", None),
    "schmeling_schrimpf_todorov2026_crypto_carry": ("empirical", "C12"),
    "sharpe1992_style_analysis": ("method", None),
    "vyetrenko2020_get_real_realism_metrics": ("method", None),
    "wiese2020_quant_gans": ("method", None),
    "zarattini_aziz2023_opening_range_breakout": ("empirical", "C19"),
    # added by PAPERX (2026-12-17)
    "hurst_ooi_pedersen2017_century_trend": ("empirical", "101111110"),
    "mcconnell_xu2008_etula2020_turn_of_month": ("empirical", "101101110"),
    "frazzini_pedersen2014_bab_novymarx_velikov2022": ("empirical", "101111110"),
    "cederburg_odoherty_wang_yan2020_vol_managed": ("method", None),
    "mclean_pontiff2016_post_publication": ("method", None),
    "hou_xue_zhang2020_replicating_anomalies": ("method", None),
    "jensen_kelly_pedersen2023_replication": ("method", None),
    "novymarx_velikov2016_trading_costs": ("method", None),
}
# a claim is a low/mid-frequency directional STRATEGY we could trade (not a vol/microstructure fact or a ranking tool)
STRATEGY = {"C09", "C10", "C11", "C12", "C14", "C16", "C17", "C18", "C19", "C22", "C29", "C30", "C33", "C34", "C35",
            "C36", "C37", "baltussen_da_lammers_martens2021_hedging_intraday_momentum", "garcia_seuma2026_liquidation_cascade_ews",
            "haddad_kozak_santosh2020_factor_timing", "lou_polk_skouras2019_overnight_intraday", "lucca_moench2015_pre_fomc_drift",
            "hurst_ooi_pedersen2017_century_trend", "mcconnell_xu2008_etula2020_turn_of_month",
            "frazzini_pedersen2014_bab_novymarx_velikov2022"}


def parse(code: str) -> np.ndarray:
    return np.array([int(c) for c in code], float)


SIGNS = np.array([FEATURES[k]["sign"] for k in FKEYS], float)


def checklist(x: np.ndarray) -> np.ndarray:
    """Unit weights with a-priori signs; range -2..7."""
    return x @ SIGNS


def auc(score: np.ndarray, y: np.ndarray) -> float:
    pos, neg = score[y == 1], score[y == 0]
    if not len(pos) or not len(neg):
        return float("nan")
    gt = (pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()
    return float(gt / (len(pos) * len(neg)))


def auc_boot_ci(score: np.ndarray, y: np.ndarray, n: int = 2000, seed: int = 7) -> list[float]:
    rng = np.random.default_rng(seed)
    a = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() == y[i].max():
            continue
        a.append(auc(score[i], y[i]))
    return [float(np.quantile(a, 0.025)), float(np.quantile(a, 0.975))]


def logit_loo(X: np.ndarray, y: np.ndarray, C: float = 0.5) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    from sklearn.linear_model import LogisticRegression

    p = np.zeros(len(y))
    for i in range(len(y)):
        m = np.ones(len(y), bool)
        m[i] = False
        clf = LogisticRegression(C=C, max_iter=2000).fit(X[m], y[m])
        p[i] = clf.predict_proba(X[i: i + 1])[0, 1]
    full = LogisticRegression(C=C, max_iter=2000).fit(X, y)
    return p, full.coef_[0], full.intercept_


def fisher_p(a: int, b: int, c: int, d: int) -> float:
    from scipy.stats import fisher_exact

    return float(fisher_exact([[a, b], [c, d]])[1])


def kappa(x1: np.ndarray, x2: np.ndarray) -> float:
    po = (x1 == x2).mean()
    p1, p2 = x1.mean(), x2.mean()
    pe = p1 * p2 + (1 - p1) * (1 - p2)
    return float((po - pe) / (1 - pe)) if pe < 1 else float("nan")


def calibrate() -> dict:
    y = np.array([c[4] for c in CALIB], float)
    Xb = np.vstack([parse(c[5]) for c in CALIB])
    Xm = np.vstack([parse(c[6]) for c in CALIB])
    out = {"n": int(len(y)), "n_survived": int(y.sum()), "base_rate": float(y.mean())}
    for tag, X in (("blind", Xb), ("paperx", Xm)):
        s = checklist(X)
        p, coef, icpt = logit_loo(X, y)
        out[tag] = {"checklist_auc": auc(s, y), "checklist_auc_ci": auc_boot_ci(s, y),
                    "logit_loo_auc": auc(p, y), "logit_loo_brier": float(((p - y) ** 2).mean()),
                    "brier_base_rate": float(((y.mean() - y) ** 2).mean()),
                    "logit_coef": dict(zip(FKEYS, map(float, coef))), "logit_intercept": float(icpt[0]),
                    "survival_by_score": {}, "univariate": {}}
        for k, f in enumerate(FKEYS):
            on, off = y[X[:, k] == 1], y[X[:, k] == 0]
            out[tag]["univariate"][f] = {"n_on": int(len(on)), "surv_on": float(on.mean()) if len(on) else None,
                                         "n_off": int(len(off)), "surv_off": float(off.mean()) if len(off) else None,
                                         "fisher_p": fisher_p(int(on.sum()), int(len(on) - on.sum()), int(off.sum()), int(len(off) - off.sum()))}
        for lo, hi in ((-9, 2), (3, 4), (5, 9)):
            m = (s >= lo) & (s <= hi)
            out[tag]["survival_by_score"][f"{lo}..{hi}"] = {"n": int(m.sum()), "surv": float(y[m].mean()) if m.any() else None}
        # within directional claims only (second_moment == 0): does the checklist still separate?
        d = X[:, 1] == 0
        out[tag]["first_moment_only"] = {"n": int(d.sum()), "surv": float(y[d].mean()), "checklist_auc": auc(s[d], y[d]),
                                         "mech_on": float(y[d & (X[:, 0] == 1)].mean()), "mech_off": float(y[d & (X[:, 0] == 0)].mean())}
        out[tag]["loo_p"] = {c[0]: float(v) for c, v in zip(CALIB, p)}
    out["kappa_blind_vs_paperx"] = {f: kappa(Xb[:, k], Xm[:, k]) for k, f in enumerate(FKEYS)}
    out["claims"] = [{"id": c[0], "paper": c[1], "claim": c[2], "evidence": c[3], "y": c[4], "blind": c[5], "paperx": c[6]} for c in CALIB]
    return out


def score_notes(cal: dict) -> list[dict]:
    from sklearn.linear_model import LogisticRegression

    y = np.array([c[4] for c in CALIB], float)
    Xb = np.vstack([parse(c[5]) for c in CALIB])
    clf = LogisticRegression(C=0.5, max_iter=2000).fit(Xb, y)
    by_id = {c[0]: c[5] for c in CALIB}
    rows = []
    for slug, (kind, ref) in NOTES.items():
        if kind == "method":
            rows.append({"note": slug, "kind": kind})
            continue
        code = by_id.get(ref, ref)
        x = parse(code)
        strat = (ref in STRATEGY) or (slug in STRATEGY)
        rows.append({"note": slug, "kind": kind, "code": code, "claim_ref": ref if ref in by_id else None,
                     "checklist": int(checklist(x[None, :])[0]), "p_logit": float(clf.predict_proba(x[None, :])[0, 1]),
                     "low_mid_freq": bool(x[8] == 0), "venue_match": bool(x[6] == 1), "strategy": strat,
                     "outcome_here": next((c[4] for c in CALIB if c[0] == ref), None)})
    return rows


def main() -> int:
    cal = calibrate()
    notes = score_notes(cal)
    short = sorted([r for r in notes if r["kind"] == "empirical" and r["low_mid_freq"] and r["venue_match"] and r["strategy"]],
                   key=lambda r: (-r["checklist"], -r["p_logit"]))
    res = {"features": FEATURES, "calibration": cal, "notes": notes, "shortlist_low_mid_freq_strategies": short}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "classifier.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    b = cal["blind"]
    print(f"n {cal['n']} base {cal['base_rate']:.2f} | blind checklist AUC {b['checklist_auc']:.2f} {b['checklist_auc_ci']} "
          f"logit LOO AUC {b['logit_loo_auc']:.2f} Brier {b['logit_loo_brier']:.3f} vs {b['brier_base_rate']:.3f} | "
          f"paperx checklist AUC {cal['paperx']['checklist_auc']:.2f} LOO {cal['paperx']['logit_loo_auc']:.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
