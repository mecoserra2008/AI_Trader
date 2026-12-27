"""D-META2-11: candidates fixed in the registration, priors from the updated base-rate table (target x STAGE cell) times a
rule-based evidence multiplier, ranked; the proposed queue = top 3-5 free candidates with prior >= 0.03."""

from __future__ import annotations

from dataclasses import asdict, dataclass

DATA_COST = {"free": 0, "small_free_download": 1, "paid": 2}


@dataclass(frozen=True)
class Candidate:
    key: str
    name: str
    what: str
    target: str
    stage: str
    direction: str | None  # D-META2-9 direction key the candidate belongs to (None = none of them)
    external: bool  # published / practitioner source (charter rule 5)
    extends_survivor: str  # strict survivor of the same target on the same venue it extends ('' = none)
    naive_prior: float  # the analyst's prior before the base-rate rule (cross-check: / 3)
    data: str  # free / small_free_download / paid
    data_need: str


CANDIDATES = [
    Candidate("C1a", "MAKER-MEASURE", "maker fill probability, queue time and markout for spec A / v1c entry and exit signals "
              "on the recorded L2 / flow_3s data", "cost_exec", "measure", None, False,
              "H-EXE1, H-WS10-2 (limit at the touch beats taker on Bybit perps)", 0.50, "free",
              "lake flow_3s + the L2 recorder (Bybit, v1c coins), desk paper / live fills; nothing to download"),
    Candidate("C1b", "MAKER-V1C", "limit-at-touch execution of spec A entries / exits inside Book v1c vs taker; book "
              "Sharpe net of missed fills and adverse selection", "cost_exec", "monetise_overlay", None, False,
              "H-EXE1, H-WS10-2", 0.35, "free", "as C1a, plus the frozen v1c streams; needs C1a's fill model first"),
    Candidate("C2", "VRP-MAKER", "weekly BTC ATM straddle sold with maker execution; forward cost calibration on live "
              "Deribit quotes", "vol_risk", "monetise_standalone", "E3", False, "", 0.20, "free",
              "Deribit quote / trade recorder (running, svix_fwd); forward only; options are not authorised live"),
    Candidate("C3", "FUT-BREADTH", "V11 on the missing liquid futures (bonds, STIRs, VX, more energy / ags) with paid "
              "history", "direction", "monetise_overlay", "E13", False, "", 0.30, "paid",
              "continuous / by-contract daily history 2000-2026 for ~20 markets (CME DataMine, Norgate or similar; "
              "user's call)"),
    Candidate("C4", "SQUEEZE-HEDGE", "cap or hedge the crypto sleeve's shorts when crowding is extreme (v1c's bad weeks "
              "are short squeezes, OPTW3 O9)", "direction", "monetise_overlay", "E8", False, "", 0.15, "free",
              "lake funding / OI / klines; FUNDR and CASCADE features already built"),
    Candidate("C5", "FSKEW-FIN", "financial-futures skewness sort with a mechanism that fits financial futures (INTAKE3 "
              "near-miss)", "relative_value", "monetise_overlay", "E9", True, "", 0.10, "free",
              "cached yfinance futures panel"),
    Candidate("C6", "ETF-FLOW", "US spot BTC ETF creations / NAV premium measured as a payment before any rule",
              "direction", "measure", None, False, "", 0.25, "small_free_download",
              "US BTC ETF daily NAV / shares outstanding (~2 MB, issuer sites; PAYSCAN listed it); download needs "
              "approval"),
    Candidate("C7", "FUNDR-CARRY", "the funding-regime forecast (H-FUNDR-F1/F2) timing spot-hedged carry entries vs "
              "cash", "relative_value", "monetise_standalone", "E2", False, "", 0.15, "free",
              "lake funding + spot klines; CARRYX / PAYSCAN engines"),
    Candidate("C8", "STRANGLE-28D", "forward paper read of the 28-day BTC strangle (the one option row with a positive "
              "IS margin, one HO trade)", "vol_risk", "monetise_standalone", "E3", False, "", 0.15, "free",
              "Deribit recorder (forward only)"),
]


def multiplier(c: Candidate, directions: dict) -> tuple[float, str]:
    """Registered rule: 0.5 if the direction is EXHAUSTED / LOW-YIELD or the source is external; 1.5 only when the
    candidate extends a strict survivor of the same target on the same venue; else 1."""
    if c.direction and directions.get(c.direction, {}).get("classification") in ("EXHAUSTED", "LOW-YIELD"):
        return 0.5, f"direction {c.direction} is {directions[c.direction]['classification']}"
    if c.external:
        return 0.5, "published / external source (charter rule 5)"
    if c.extends_survivor:
        return 1.5, f"extends {c.extends_survivor}"
    return 1.0, "no adjustment"


def score(cells: dict, directions: dict, cap: float = 0.30) -> list[dict]:
    rows = []
    for c in CANDIDATES:
        cell = cells.get(f"{c.target} | {c.stage}")
        base = cell["rate"] if cell else None
        m, why = multiplier(c, directions)
        prior = min(cap, base * m) if base is not None else None
        rows.append({**asdict(c), "cell": f"{c.target} | {c.stage}", "cell_rate": base,
                     "cell_n": cell["n"] if cell else 0, "cell_pooled": cell["pooled_to_target"] if cell else None,
                     "m": m, "m_reason": why, "prior": prior, "naive_div3": c.naive_prior / 3})
    rows.sort(key=lambda r: (-(r["prior"] or 0), DATA_COST[r["data"]]))
    for i, r in enumerate(rows, 1):
        r["rank"] = i
    return rows


def queue(rows: list[dict], k_max: int = 5, min_prior: float = 0.03) -> list[dict]:
    return [r for r in rows if r["data"] != "paid" and (r["prior"] or 0) >= min_prior][:k_max]
