"""DESC27 bookkeeping: the three descriptive result rows via hypotheses.record and one diary entry (captured appends).

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.desc27.record [rows|diary]
"""

from __future__ import annotations

import sys

from . import common as C

DIARY_TITLE = "DESC27: core capacity, OI re-leveraging half-life, V11 TS class-mean vs within-class"


def _cell(t: dict, g: str, c: str) -> dict:
    x = t[g][c]
    return {k: x.get(k) for k in ("n", "Rbar", "median_s", "cost_R_at_1usd", "Qstar_0.05", "Qstar", "Qstar_0.25", "risk_usd_at_Qstar")} | {
        "cost_bp_1M": x["curve"]["1000000"]["cost_bp"] if x.get("n") else None, "cost_R_1M": x["curve"]["1000000"]["cost_R"] if x.get("n") else None}


def rows() -> list[dict]:
    cc, rl, xs = C.load("corecap.json"), C.load("relev.json"), C.load("xsts.json")
    T = cc["tables"]
    core_is = T["primary"]["core"]["IS"]
    m_cc = {"rb1": cc["rb1"], "kappa": cc["kappa"], "legs": cc["legs"],
            "primary": {g: {c: _cell(T["primary"], g, c) for c in ("IS", "E1", "E2", "E3", "HO")} for g in ("BTCUSDT", "ETHUSDT", "core")},
            "arms_core_IS_Qstar": {a: T[a]["core"]["IS"]["Qstar"] for a in T},
            "arms_core_HO_Qstar": {a: T[a]["core"]["HO"]["Qstar"] for a in T},
            "beyond_bin_at_core_IS_Qstar": cc["beyond_bin_at_core_IS_Qstar"], "tier3a": False}
    bn, by = rl["bn"]["all"], rl["by"]["all"]
    m_rl = {"rb1_hlaud": {"exact": rl["rb1"]["exact"], "dL": rl["rb1"]["got"]["dL"], "dL_stored": rl["rb1"]["stored"]["dL"]},
            "bn": {k: rl["bn"][k] for k in ("all", "long_flush_y_neg", "short_squeeze_y_pos", "btc_eth", "rest", "IS", "HO", "first_event", "last_event")},
            "bn_by_year": {y: {k: v.get(k) for k in ("n", "km_median_days_oi", "flipped_share", "km_median_days_f_flipped")} for y, v in rl["bn"]["by_year"].items()},
            "by": {k: rl["by"][k] for k in ("all", "long_flush_y_neg", "short_squeeze_y_pos", "btc_eth", "first_event", "last_event")}, "tier3a": False}
    P = xs["primary"]
    m_xs = {"rb1": xs["rb1"], "panel": xs["panel"], "primary": P, "p3_minus_p1": xs["p3_minus_p1"], "p3_minus_p2": xs["p3_minus_p2"],
            "per_class_P3": xs["per_class"]["P3"], "futhz_arm": {L: {c: {k: v[k] for k in ("fe_b", "total", "cm", "allm", "between", "within")} for c, v in d.items()}
                                                                  for L, d in xs["futhz_arm"].items()},
            "identity_max_abs": xs["identity_max_abs"], "tier3a": False}
    out = [
        C.record("D-CORE-CAP", "llm_in_sample", "inconclusive", m_cc,
                 f"DESC27 core capacity (spec A BTC / ETH, BETATR legs, SCALE D25 square-root impact mapped by bn1h hour volume): "
                 f"IS mean net R {core_is['Rbar']:.3f} over {core_is['n']} trades; round trip {core_is['curve']['1000000']['cost_bp']:.1f} bp "
                 f"({core_is['curve']['1000000']['cost_R']:.4f} R) at USD 1M; cost = 0.1 x mean R at USD {core_is['Qstar'] / 1e6:.1f}M per trade "
                 f"(BTC {T['primary']['BTCUSDT']['IS']['Qstar'] / 1e6:.1f}M, ETH {T['primary']['ETHUSDT']['IS']['Qstar'] / 1e6:.1f}M; arms "
                 f"{min(m_cc['arms_core_IS_Qstar'].values()) / 1e6:.1f}-{max(m_cc['arms_core_IS_Qstar'].values()) / 1e6:.0f}M); "
                 f"{cc['beyond_bin_at_core_IS_Qstar']['share_entry_legs']:.0%} of entry legs extrapolated beyond the calibrated bin",
                 data="data/research/desc27/corecap.json"),
        C.record("D-RELEV-HALFLIFE", "llm_in_sample", "inconclusive", m_rl,
                 f"DESC27 OI re-leveraging after flushes (bn1h {bn['n']} events, {bn['symbols']} symbols, {rl['bn']['first_event'][:10]} .. "
                 f"{rl['bn']['last_event'][:10]}): KM median {bn['km_median_days_oi']:.1f} days to half OI recovery "
                 f"({bn['censored_share_oi']:.0%} censored at 90 d); funding flipped within 72 h in {bn['flipped_share']:.0%}, back to its sign "
                 f"in a median {bn['km_median_days_f_flipped']:.1f} days; Bybit 4h arm {by['n']} events, {by['km_median_days_oi']:.1f} days",
                 data="data/research/desc27/relev.json"),
        C.record("D-XSTS-DECOMP", "llm_in_sample", "inconclusive", m_xs,
                 f"DESC27 V11 TS P&L proxy (SIGNAL/10 x next-week z, per market, x52): P3 total {P['P3']['total']['ann']:+.3f} = class-mean "
                 f"{P['P3']['cm']['ann']:+.3f} (all-market {P['P3']['allm']['ann']:+.3f}, between-class {P['P3']['between']['ann']:+.3f}) + within-class "
                 f"{P['P3']['within']['ann']:+.3f}; P1 {P['P1']['total']['ann']:+.3f} ({P['P1']['cm']['ann']:+.3f} / {P['P1']['within']['ann']:+.3f}); "
                 f"FUTHZ 26-week sign term P3 {xs['futhz_arm']['26']['P3']['total']:+.4f} of which class-mean {xs['futhz_arm']['26']['P3']['cm']:+.4f}",
                 data="data/research/desc27/xsts.json"),
    ]
    C.log("[record]", [(r["id"], r["segment"], r["verdict"]) for r in out])
    return out


def diary() -> dict:
    cc, rl, xs = C.load("corecap.json"), C.load("relev.json"), C.load("xsts.json")
    T = cc["tables"]["primary"]
    ci = T["core"]["IS"]
    arms = {a: cc["tables"][a]["core"]["IS"]["Qstar"] for a in cc["tables"]}
    bn, by = rl["bn"], rl["by"]
    P = xs["primary"]
    fz = xs["futhz_arm"]["26"]["P3"]
    body = (
        "Registered 8b21dcc (block DESC27, IDEATION-27 9f38253 section 7 rows 10-12) before any table. All three descriptive; "
        "RB-1 exact for every parent (BETATR core IS Sharpe 1.0345 and counts, SCALE Y 4.3819 and D25 BTC 2.0245 / ETH 2.5547, HLAUD "
        "IS dL 0.0856 from the stored errors, V11SIG panel sha, XSFUT b, FUTHZ b13 / b26 / b52 P3, ROBTIME R and R_w). "
        f"D-CORE-CAP: the core's mean net R is {ci['Rbar']:.2f} per trade (median stop {ci['median_s']:.1%}); under the D25 "
        f"square-root model a round trip costs {ci['curve']['1000000']['cost_bp']:.1f} bp ({ci['curve']['1000000']['cost_R']:.3f} R) at "
        f"USD 1M and reaches 0.1 x mean R at USD {ci['Qstar'] / 1e6:.0f}M per trade (BTC {T['BTCUSDT']['IS']['Qstar'] / 1e6:.0f}M, ETH "
        f"{T['ETHUSDT']['IS']['Qstar'] / 1e6:.0f}M); arms {min(arms.values()) / 1e6:.1f}-{max(arms.values()) / 1e6:.0f}M; "
        f"{cc['beyond_bin_at_core_IS_Qstar']['share_entry_legs']:.0%} of entry legs at that size are beyond the calibrated bin, so "
        "the number is an extrapolation; the core is not capacity-bound at any size the desk will reach. "
        f"D-RELEV-HALFLIFE: {bn['all']['n']} Binance flushes ({bn['first_event'][:7]} on; OI history starts late 2021): half the OI "
        f"drop is rebuilt in a KM median {bn['all']['km_median_days_oi']:.1f} days (long-side flushes {bn['long_flush_y_neg']['km_median_days_oi']:.1f}, "
        f"squeezes {bn['short_squeeze_y_pos']['km_median_days_oi']:.1f}, BTC / ETH {bn['btc_eth']['km_median_days_oi']:.1f}); funding "
        f"flips within 72 h in {bn['all']['flipped_share']:.0%} and is back in a median {bn['all']['km_median_days_f_flipped']:.1f} days. "
        f"Bybit 4h arm ({by['all']['n']} events): {by['all']['km_median_days_oi']:.1f} days. Players line: funding re-normalises within "
        "about a day; OI takes about a week. "
        f"D-XSTS-DECOMP: V11's TS proxy in P3 is {P['P3']['total']['ann']:+.2f} = class-mean {P['P3']['cm']['ann']:+.2f} + within-class "
        f"{P['P3']['within']['ann']:+.2f} (P1 {P['P1']['cm']['ann']:+.2f} / {P['P1']['within']['ann']:+.2f}); FUTHZ's 26-week sign term in P3 "
        f"is {fz['total']:+.4f}, class-mean {fz['cm']:+.4f} (between-class {fz['between']:+.4f}), within {fz['within']:+.4f}. The 2023-26 "
        "reversal is a class-level (between-class and all-market) effect; within-class timing kept its sign, consistent with XSFUT's "
        "within-class term and ROBTIME's class-level reversal. Mistakes: two ungoverned interpreter probes (a bare python3 -c 1 and "
        "an ungoverned .venv python -c 1) were issued by reflex and refused by the permission layer; nothing ran. "
        "Report research/reports/desc27_2027-01-02.md."
    )
    return C.diary("result", DIARY_TITLE, body, hyps=C.IDS)


if __name__ == "__main__":
    what = sys.argv[1:] or ["rows", "diary"]
    if "rows" in what:
        rows()
    if "diary" in what:
        diary()
