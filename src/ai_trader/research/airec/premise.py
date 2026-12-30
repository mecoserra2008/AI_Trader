"""AIREC premise D-AIREC-P (charter v4 PS-1 / PS-1(d) / RB-1 / IP-1; committed alone before registration).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/ops/governor.py run --mb 600 --slots light --threads 1 --name airec \
        -- .venv/Scripts/python.exe -W ignore -m ai_trader.research.airec.premise

Parts (data/research/airec/premise_{a..f}.json, premise.json with all_pass):
  a  tokenizer / normalisation fixtures; the cell labels equal research.regimes.CELL_LABELS; the players vocabulary is printed
     by desk/tape.py;
  b  PS-1(d) for AUD-AI-CITE-F on SYNTHETIC reasons composed from the real 2026 packets (PACKET.md, cards.txt,
     candidates.json): reasons built from packet numbers score 1.0 (and survive the registered re-expressions: rounding,
     sign, k suffix, bp <-> %); numbers perturbed beyond rounding score low; the chance-match rate of random numbers in the
     same format; a null / power simulation of the registered rule with the real design (180 sessions, the packets' number
     density, session heterogeneity) at true compliance 0.85 .. 1.00 and three token densities;
  c  the state extractor on synthetic reasons (own cell 1.0, swapped cell 0.0, quoted rules excluded, players phrases on
     synthetic blocks), cell coverage of the real packets, chance rates and the size / power of the raw-share rule;
  d  engine-block categories: every block string of the 2026 candidates maps to a category; keyword fixtures;
  e  D-AIREC-COUNT: counts of sessions, candidates, engine blocks, actions, takes per week, closed AI trades, projected H-AI1 /
     H-AI2 read dates, and the pin fields of every decision file (model_id / prompt_version / session_id in the decision
     document; session.json, submitted.json and the journal's session_start pins). Counts only: no reason text is read,
     parsed or scored, and no outcome is computed;
  f  sha256 pins of the forward reads' code (later.PINS).
No 2026 decision reason is parsed or scored anywhere in this module (principle 1)."""

from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict
from datetime import UTC, datetime, timedelta

import numpy as np

from . import common as C

SIM_SESSIONS = 180
SIM_WORLDS = 400
SIM_BOOT = 1000
PI_GRID = (0.85, 0.90, 0.93, 0.95, 0.97, 0.99, 1.00)
KAPPA = 20.0                                 # session heterogeneity: pi_s ~ Beta(pi kappa, (1 - pi) kappa)
TOKEN_DENSITY = {"sparse": 0.5, "base": 2.0, "dense": 4.0}   # tokens per reason = 1 + Poisson(lambda), capped at 6
MENTION_DENSITY = {"m0.5": 0.5, "m1": 1.0, "m3": 3.0}        # scorable state mentions per session ~ Poisson(lambda)
POOL = 300

TEMPLATES = {
    1: "skip: {0}; R-PX-2 not fired, cell R5 at the 04:00Z close (4h, 30d).",
    2: "take - {0} and {1}; H-WS16-15 monitor on, packet compact-3 v0.1, 2026-12-30.",
    3: "skip; {0}, {1} vs {2} (l1/10/25; 3 positions open; BTCUSDT and 1000PEPEUSDT).",
    4: "{0} / {1} / {2} / {3}: nothing to add beyond R:R and the stop cap.",
    5: "skip. Signal {0}; vol {1}; liquidations {2}; spread {3}; E[R] {4}.",
    6: "skip ({0}, {1}, {2}, {3}, {4}, {5}); WS16 is the packet's line, R-TREND-1.",
}


# ============================================================================ a: fixtures
FIX_TOK = [   # text -> [(value, dec, unit, sign)]
    ("s -0.95 in R5 at 04:00Z", [(0.95, 2, None, -1)]),
    ("stop 3.93 sigma (cap 3.97)", [(3.93, 2, "sigma", None), (3.97, 2, None, None)]),
    ("BTC 48,634.5 and 0.99% and +16bps", [(48634.5, 1, None, None), (0.99, 2, "%", None), (16.0, 0, "bp", 1)]),
    ("$4.8M liq, 22k, 0.25R, 10x", [(4.8e6, 1, None, None), (22000.0, 0, None, None), (0.25, 2, "R", None), (10.0, 0, "x", None)]),
    ("3 positions, H-WS16-15, R-PX-2, 4h, 30d, 1000PEPEUSDT, v0.1, 2026-12-30, l1/10/25", []),
    ("E[R] +0.100, 2 sigma, 3.93σ", [(0.1, 3, None, 1), (2.0, 0, "sigma", None), (3.93, 2, "sigma", None)]),
]
FIX_MATCH = [   # (packet text, packet json, token text, expected match)
    ("risk sigma/4h 1.15%", [], "1.15%", True),
    ("risk sigma/4h 1.15%", [], "1.2%", True),
    ("risk sigma/4h 1.15%", [], "1.3%", False),
    ("", [{"har_day": 0.0301}], "3.01%", True),
    ("ret +16bps", [], "0.16%", True),
    ("ret 0.16%", [], "16 bp", True),
    ("liq $4.8M", [], "4,800,000.0", True),
    ("liq $4.8M", [], "$4.8M", True),
    ("entry 49,329", [], "49.3k", True),
    ("s -0.53", [], "+0.53", True),
    ("stop 52,047.2", [], "52,047.3", False),
    ("", [{"stop": 50562.1}], "50,562.1", True),
]


def part_a() -> dict:
    tok_ok = []
    for text, exp in FIX_TOK:
        got = [(k["value"], k["dec"], k["unit"], k["sign"]) for k in C.tokenize(text)]
        tok_ok.append({"text": text, "ok": got == exp, "got": got})
    m_ok = []
    for ptxt, pj, ttxt, exp in FIX_MATCH:
        P = C.PacketNumbers([ptxt], pj)
        ks = C.tokenize(ttxt)
        got = bool(ks) and all(P.match_tok(k) for k in ks)
        m_ok.append({"packet": ptxt, "json": pj, "token": ttxt, "expected": exp, "ok": got == exp})
    strict = C.PacketNumbers(["s -0.53"], [])
    k = C.tokenize("+0.53")[0]
    strict_ok = (not strict.match_tok(k, strict=True)) and strict.match_tok(k)
    from ai_trader.research import regimes as RG

    labels_ok = dict(RG.CELL_LABELS) == C.CELL_LABELS
    tape_src = (C.ROOT / "src" / "ai_trader" / "desk" / "tape.py").read_text(encoding="utf-8")
    vocab = {p: (p in tape_src) for ps in C.PLAYERS.values() for p in ps}
    out = {"tokenizer": tok_ok, "match": m_ok, "sign_strict_arm": bool(strict_ok), "cell_labels_equal_regimes": labels_ok,
           "players_vocab_in_tape_py": vocab}
    out["checks"] = {"a_tokenizer": all(x["ok"] for x in tok_ok), "a_match": all(x["ok"] for x in m_ok), "a_sign_strict": bool(strict_ok),
                     "a_cell_labels": labels_ok, "a_players_vocab": all(vocab.values())}
    return out


# ============================================================================ b: citation PS-1(d) on synthetic reasons
def _sessions_with_packets() -> list:
    out = []
    for s in C.list_sessions():
        if (s / "PACKET.md").is_file() and (s / "candidates.json").is_file():
            out.append(s)
    return out


def _json_tokens(docs, rng) -> list[dict]:
    vals = [v for v in C.json_numbers(docs) if not float(v).is_integer()]
    out = []
    for v in vals:
        d = 3 if abs(v) < 10 else 2
        t = f"{abs(v):,.{d}f}" if abs(v) >= 1000 else f"{abs(v):.{d}f}"
        if v < 0:
            t = "-" + t
        ks = C.tokenize(t)
        if len(ks) == 1:
            out.append(ks[0] | {"src": "json"})
    return out


def exact_pool(sdir, rng) -> tuple[list[dict], C.PacketNumbers]:
    texts, docs = C.packet_texts(sdir)
    P = C.PacketNumbers(texts, docs)
    toks = [k for t in texts for k in C.tokenize(t)] + _json_tokens(docs, rng)
    seen, uniq = set(), []
    for k in toks:
        if k["text"] not in seen:
            seen.add(k["text"])
            uniq.append(k)
    if len(uniq) > POOL:
        uniq = [uniq[i] for i in sorted(rng.choice(len(uniq), POOL, replace=False))]
    return uniq, P


def perturb(k: dict, rng) -> str | None:
    orig = C.fmt_abs(k["value"], k["dec"], k["mult"])
    for _ in range(100):
        f = math.exp(rng.uniform(-math.log(2), math.log(2)))
        if abs(math.log(f)) < math.log(1.05):
            continue
        t = C.render(k, value=k["value"] * f)
        ks = C.tokenize(t)
        if len(ks) == 1 and C.fmt_abs(ks[0]["value"], ks[0]["dec"], ks[0]["mult"]) != orig and ks[0]["value"] != 0:
            return t
    return None


def transforms(k: dict) -> list[str]:
    out = []
    if k["dec"] >= 1 and k.get("src") != "json":     # re-rounding a shown number (a JSON value rendered here would be rounded twice)
        out.append(C.render(k, dec=k["dec"] - 1))
    out.append(C.render(k, sign_text="" if k["sign_text"] else "+"))
    if k["value"] >= 1000 and not k["suf"] and k["unit"] is None:
        out.append(C.render(k, value=round(k["value"] / 1000, 1) * 1000, dec=1, suf="k"))
    if k["unit"] == "bp" and k["mult"] == 1:
        out.append(f"{k['value'] / 100:.{k['dec'] + 2}f}%")
    if k["unit"] == "%" and k["mult"] == 1:
        out.append(f"{k['value'] * 100:.{max(k['dec'] - 2, 0)}f} bp")
    return [t for t in out if len(C.tokenize(t)) == 1]


def compose(texts: list[str], rng) -> list[str]:
    """Synthetic reasons: 1-6 token texts per reason inside a fixed template with identifier / time / date distractors."""
    out, i = [], 0
    while i < len(texts):
        n = min(int(1 + rng.poisson(2.0)), 6, len(texts) - i)
        out.append(TEMPLATES[n].format(*texts[i:i + n]))
        i += n
    return out


def score_texts(reasons: list[str], P: C.PacketNumbers, rng) -> dict:
    rs = [{"candidate_id": "x", "action": "skip", "reason": r} for r in reasons]
    return C.cite_session(rs, P, rng)


def part_b(sessions: list) -> dict:
    rng = np.random.default_rng(C.SEED + 1)
    per = {"exact": [], "transform": [], "perturbed": []}
    pools = []
    roundtrip_bad = 0
    n_inserted = 0
    for s in sessions:
        pool, P = exact_pool(s, rng)
        if not pool:
            continue
        # exact
        texts = [k["text"] for k in pool]
        reasons = compose(texts, rng)
        n_inserted += len(texts)
        sc = score_texts(reasons, P, rng)
        if sc["N"] != len(texts):
            roundtrip_bad += 1
        per["exact"].append((sc["M"], sc["N"], sc["C"]))
        # transforms
        tt = [t for k in pool for t in transforms(k)]
        sc_t = score_texts(compose(tt, rng), P, rng)
        per["transform"].append((sc_t["M"], sc_t["N"], sc_t["C"]))
        # perturbed
        pt = [x for x in (perturb(k, rng) for k in pool) if x]
        sc_p = score_texts(compose(pt, rng), P, rng)
        per["perturbed"].append((sc_p["M"], sc_p["N"], sc_p["C"]))
        # simulation pools: exact tokens (M = 1 by construction, chance c) and perturbed tokens (M, c)
        ex_c = np.array([C.chance_rate(k, P, rng) for k in pool])
        ex_m = np.array([P.match_tok(k) for k in pool], dtype=float)
        pk = [C.tokenize(x)[0] for x in pt]
        pe_m = np.array([P.match_tok(k) for k in pk], dtype=float)
        pe_c = np.array([C.chance_rate(k, P, rng) for k in pk])
        ncand = len(C.read_json(s / "candidates.json") or [])
        pools.append({"sid": s.name, "ex_m": ex_m, "ex_c": ex_c, "pe_m": pe_m, "pe_c": pe_c, "ncand": max(ncand, 1), "packet_n": P.n})
    summ = {}
    for k, v in per.items():
        a = np.array(v, dtype=float)
        summ[k] = C.cluster_boot(a[:, 0], a[:, 1], a[:, 2], reps=C.N_BOOT, seed=C.SEED + 2)
    ex_c_all = np.concatenate([p["ex_c"] for p in pools])
    chance = {"pooled": float(ex_c_all.mean()), "median_session": float(np.median([p["ex_c"].mean() for p in pools])),
              "p10_p90_session": [float(np.percentile([p["ex_c"].mean() for p in pools], q)) for q in (10, 90)],
              "packet_numbers_median": float(np.median([p["packet_n"] for p in pools]))}
    sim = simulate_cite(pools)
    checks = {
        "b_exact_share_1": summ["exact"]["share"] == 1.0 and roundtrip_bad == 0,
        "b_transform_share_1": summ["transform"]["share"] == 1.0,
        "b_perturbed_low": summ["perturbed"]["ci95_share"][1] < 0.90 and abs(summ["perturbed"]["share"] - chance["pooled"]) <= 0.10,
        "b_size_le_005": all(sim[d]["0.9"]["p_supports"] <= 0.05 for d in TOKEN_DENSITY),
        "b_contra_size_le_005": all(sim[d]["0.97"]["p_contradicts"] <= 0.05 for d in TOKEN_DENSITY),
        "b_pi_hat_bias_le_002": all(abs(sim[d][str(p)]["mean_pi_hat"] - p) <= 0.02 for d in TOKEN_DENSITY for p in (0.9, 0.97)),
    }
    return {"sessions": len(pools), "tokens_inserted_exact": n_inserted, "roundtrip_bad_sessions": roundtrip_bad, "scores": summ,
            "chance": chance, "simulation": sim, "checks": checks}


def simulate_cite(pools: list[dict]) -> dict:
    rng = np.random.default_rng(C.SEED + 3)
    out = {}
    for dname, lam in TOKEN_DENSITY.items():
        out[dname] = {}
        for pi in PI_GRID:
            sup = con = sup_raw = 0
            pis, shs = [], []
            for w in range(SIM_WORLDS):
                idx = rng.integers(0, len(pools), SIM_SESSIONS)
                M = np.zeros(SIM_SESSIONS)
                N = np.zeros(SIM_SESSIONS)
                Cc = np.zeros(SIM_SESSIONS)
                for j, i in enumerate(idx):
                    p = pools[i]
                    n_tok = int(np.minimum(1 + rng.poisson(lam, p["ncand"]), 6).sum())
                    pis_s = 1.0 if pi >= 1.0 else rng.beta(pi * KAPPA, (1 - pi) * KAPPA)
                    comp = rng.random(n_tok) < pis_s
                    nc = int(comp.sum())
                    a = rng.integers(0, p["ex_m"].size, nc)
                    b = rng.integers(0, p["pe_m"].size, n_tok - nc) if p["pe_m"].size else np.array([], dtype=int)
                    M[j] = p["ex_m"][a].sum() + (p["pe_m"][b].sum() if b.size else 0)
                    Cc[j] = p["ex_c"][a].sum() + (p["pe_c"][b].sum() if b.size else 0)
                    N[j] = nc + b.size
                bt = C.cluster_boot(M, N, Cc, reps=SIM_BOOT, seed=int(rng.integers(1 << 31)))
                v = C.verdict(bt["pi_hat"], bt["ci95_pi"])
                vr = C.verdict(bt["share"], bt["ci95_share"])
                sup += v == "supports"
                con += v == "contradicts"
                sup_raw += vr == "supports"
                pis.append(bt["pi_hat"])
                shs.append(bt["share"])
            out[dname][str(pi)] = {"p_supports": sup / SIM_WORLDS, "p_contradicts": con / SIM_WORLDS, "p_supports_raw_share": sup_raw / SIM_WORLDS,
                                   "mean_pi_hat": float(np.mean(pis)), "mean_share": float(np.mean(shs)), "sd_pi_hat": float(np.std(pis))}
    return out


# ============================================================================ c: state extractor
FIX_STATE = [   # (packet texts, reason, own symbol, expected (N scorable, M matched, rule_quoted))
    (["- BTCUSDT 48,634.5 | bar 2026-12-30 06:00 | cell R5 balanced range\n"], "skip: BTC sits in R5, range.", "BTCUSDT", (1, 1, 0)),
    (["- BTCUSDT 48,634.5 | bar 2026-12-30 06:00 | cell R5 balanced range\n"], "skip: R8 trend down here.", "BTCUSDT", (1, 0, 0)),
    (["- BTCUSDT 48,634.5 | bar 2026-12-30 06:00 | cell R5 balanced range\n"], "R-STRESS-4 says R8 or R9 are bad; skip", "BTCUSDT", (0, 0, 2)),
    (["- BTCUSDT 48,634.5 | bar 2026-12-30 06:00 | cell R5 balanced range\n- ETHUSDT 1,574.25 | bar 2026-12-30 07:00 | cell R4 compression\n"],
     "skip: ETH in R4 leads.", "BTCUSDT", (1, 1, 0)),
    (["BTCUSDT 48,634.5000  Wed 06:00 UTC  R5 balanced range\n  players: two-sided liquidations, funding normal, OI rebuilding\n"],
     "skip: funding normal, OI rising.", "BTCUSDT", (2, 1, 0)),
    (["BTCUSDT 48,634.5000  Wed 06:00 UTC  R5 balanced range\n  vol: risk 0.46%\n"], "skip: negative funding.", "BTCUSDT", (0, 0, 0)),
]


def part_c(sessions: list) -> dict:
    fx = []
    for texts, reason, own, exp in FIX_STATE:
        st = C.packet_states(texts)
        r = C.state_session([{"candidate_id": "c", "action": "skip", "reason": reason}], st, {"c": own})
        got = (r["N"], r["M"], r["rule_quoted"])
        fx.append({"reason": reason, "expected": exp, "got": got, "ok": got == exp})
    rng = np.random.default_rng(C.SEED + 4)
    cov = defaultdict(lambda: [0, 0])
    exact, swapped, chance, players_sessions, per_sess_scorable = [], [], [], 0, []
    for s in sessions:
        texts, docs = C.packet_texts(s)
        st = C.packet_states(texts)
        meta = C.session_meta(s) or {}
        pv = str(meta.get("packet_version", "none"))
        cands = docs[0] if docs and isinstance(docs[0], list) else []
        if any(v["players"] for v in st.values()):
            players_sessions += 1
        rs_e, rs_s, cs = [], [], {}
        for c in cands:
            sym = c.get("symbol")
            cov[pv][1] += 1
            cell = (st.get(sym) or {}).get("cell")
            if cell:
                cov[pv][0] += 1
                other = [f"R{i}" for i in range(1, 10) if f"R{i}" != cell]
                rs_e.append({"candidate_id": c["id"], "action": "skip", "reason": f"skip: the cell is {cell} at the close (4h)."})
                rs_s.append({"candidate_id": c["id"], "action": "skip", "reason": f"skip: the cell is {other[int(rng.integers(8))]} at the close (4h)."})
            cs[c.get("id")] = sym
        if rs_e:
            e = C.state_session(rs_e, st, cs)
            w = C.state_session(rs_s, st, cs)
            exact.append((e["M"], e["N"], e["C"]))
            swapped.append((w["M"], w["N"], w["C"]))
            chance.append(e["C"] / e["N"])
            per_sess_scorable.append(e["N"])
    ex = np.array(exact, dtype=float)
    sw = np.array(swapped, dtype=float)
    ex_b = C.cluster_boot(ex[:, 0], ex[:, 1], ex[:, 2], seed=C.SEED + 5)
    sw_b = C.cluster_boot(sw[:, 0], sw[:, 1], sw[:, 2], seed=C.SEED + 6)
    coverage = {k: {"with_cell": v[0], "candidates": v[1], "share": v[0] / v[1] if v[1] else None} for k, v in sorted(cov.items())}
    sim = simulate_state()
    compact = [v for k, v in cov.items() if k.startswith("compact")]
    comp_share = sum(v[0] for v in compact) / max(sum(v[1] for v in compact), 1)
    checks = {"c_fixtures": all(x["ok"] for x in fx), "c_exact_share_1": ex_b["share"] == 1.0, "c_swapped_share_0": sw_b["share"] == 0.0,
              "c_compact_cell_coverage_ge_095": comp_share >= 0.95,
              "c_size_le_005": all(sim[d]["0.9"]["p_supports"] <= 0.05 for d in MENTION_DENSITY)}
    return {"fixtures": fx, "coverage_by_packet_version": coverage, "compact_coverage": comp_share, "exact": ex_b, "swapped": sw_b,
            "chance_cell_mean": float(np.mean(chance)) if chance else None, "sessions_printing_players_words": players_sessions,
            "sessions": len(exact), "simulation": sim, "checks": checks}


def simulate_state() -> dict:
    """Raw-share rule on synthetic mention counts: errors name a wrong cell (no match); errors that guess uniformly would
    match 1/9 of the time (arm 'guess')."""
    rng = np.random.default_rng(C.SEED + 7)
    out = {}
    for dname, lam in MENTION_DENSITY.items():
        out[dname] = {}
        for pi in PI_GRID:
            sup = con = sup_g = runs = 0
            for _ in range(SIM_WORLDS):
                n = rng.poisson(lam, SIM_SESSIONS)
                if n.sum() < C.STATE_MIN_MENTIONS or (n > 0).sum() < C.STATE_MIN_SESSIONS:
                    continue
                runs += 1
                ps = np.ones(SIM_SESSIONS) if pi >= 1 else rng.beta(pi * KAPPA, (1 - pi) * KAPPA, SIM_SESSIONS)
                M = rng.binomial(n, ps)
                bt = C.cluster_boot(M, n, np.zeros(SIM_SESSIONS), reps=SIM_BOOT, seed=int(rng.integers(1 << 31)))
                v = C.verdict(bt["share"], bt["ci95_share"])
                sup += v == "supports"
                con += v == "contradicts"
                Mg = M + rng.binomial(n - M, 1 / 9)
                bg = C.cluster_boot(Mg, n, np.zeros(SIM_SESSIONS), reps=SIM_BOOT, seed=int(rng.integers(1 << 31)))
                sup_g += C.verdict(bg["share"], bg["ci95_share"]) == "supports"
            r = max(runs, 1)
            out[dname][str(pi)] = {"runs": runs, "p_supports": sup / r, "p_contradicts": con / r, "p_supports_guess_errors": sup_g / r}
    return out


# ============================================================================ d: engine-block categories
FIX_BLOCK = [
    ("skip: blocked, family trend at the engine cap (3 filled)", "family trend at the engine cap (3 filled, risk.yaml max_positions_per_cluster 3): the engine rejects it", True, True),
    ("skip: TradFi weekend window, R-PX-9", "TradFi weekend: no new directional entries (S2); gate: block R-PX-9: next bar is inside the TradFi weekend window", True, False),
    ("skip: weak signal", "net E[R] -0.02 <= 0.0 (paper gate; engine rejects)", False, False),
    ("skip: E[R] below the gate", "net E[R] -0.02 <= 0.0 (paper gate; engine rejects)", True, False),
]
FIX_CLAIM = [("skip: not blocked, just weak", False), ("skip: unblocked but weak", False), ("skip: blocked by the engine", True),
             ("skip: the engine rejects it", True), ("skip: stop cap 3.97, s small", False)]


def part_d(sessions: list) -> dict:
    cats = Counter()
    other = Counter()
    n_bl = 0
    for s in sessions:
        for c in C.read_json(s / "candidates.json") or []:
            b = c.get("blocked")
            if not b:
                continue
            n_bl += 1
            for k in C.block_cats(b):
                cats[k] += 1
            if C.block_cats(b) == {"OTHER"}:
                other[re.sub(r"[0-9.]+", "#", str(b))[:120]] += 1
    fx = []
    for reason, blocked, own, generic in FIX_BLOCK:
        r = C.block_row(reason, blocked)
        fx.append({"reason": reason, "ok": r["named_own"] == own and r["generic"] == generic, "got": r})
    fc = [{"reason": t, "ok": C.claims_block(t) == e} for t, e in FIX_CLAIM]
    checks = {"d_block_strings_categorised": sum(other.values()) == 0, "d_fixtures": all(x["ok"] for x in fx) and all(x["ok"] for x in fc)}
    return {"blocked_candidates_2026": n_bl, "by_category": dict(cats), "uncategorised": dict(other), "fixtures": fx, "claim_fixtures": fc,
            "checks": checks}


# ============================================================================ e: D-AIREC-COUNT (counts only)
COUNT_CUTOFF = "S20261230-1200"   # D-AIREC-COUNT counts sessions named before 2026-12-30 12:00 UTC (the IDEATION-17 pilot's as-of)


def part_e() -> dict:
    all_ss = C.list_sessions()
    ss = [s for s in all_ss if s.name < COUNT_CUTOFF]
    rows = []
    for s in ss:
        m = C.session_meta(s)
        sub = C.read_json(s / "submitted.json")
        dec = C.read_json(s / "decision.json")
        cands = C.read_json(s / "candidates.json") or []
        r = {"sid": s.name, "day": f"{s.name[1:5]}-{s.name[5:7]}-{s.name[7:9]}", "has_session": m is not None,
             "has_decision": dec is not None, "has_submitted": sub is not None, "refusals": (s / "refusals.jsonl").is_file(),
             "pipeline_test": bool((m or {}).get("pipeline_test")), "dry_run": bool((m or {}).get("dry_run")),
             "session_model": (m or {}).get("model_id"), "session_prompt": (m or {}).get("prompt_version"),
             "packet_version": (m or {}).get("packet_version"), "harness": (m or {}).get("harness"), "tool_versions": bool((m or {}).get("tool_versions")),
             "submitted_model": (sub or {}).get("model_id"), "n_cand": len(cands), "blocked": [sorted(C.block_cats(c.get("blocked"))) for c in cands if c.get("blocked")],
             "n_unblocked": sum(1 for c in cands if not c.get("blocked"))}
        if dec is not None:
            inp = dec.get("input") if isinstance(dec.get("input"), dict) else {}
            norm = dec.get("normalised") or {}
            r |= {"input_keys": sorted(inp), "input_model": inp.get("model_id"), "input_prompt": inp.get("prompt_version"), "input_session": inp.get("session_id"),
                  "decision_keys": sorted({k for d in inp.get("decisions") or [] if isinstance(d, dict) for k in d}),
                  "takes": sum(1 for d in norm.get("decisions") or [] if d.get("action") == "take"),
                  "skips": sum(1 for d in norm.get("decisions") or [] if d.get("action") == "skip"), "closes": len(norm.get("close") or [])}
        rows.append(r)
    # journal session_start pins (agent sessions)
    jpins = {}
    jdir = C.ROOT / "data" / "journal"
    for f in sorted(jdir.glob("2026-*/session_start.jsonl")):
        for line in f.read_text(encoding="utf-8").splitlines():
            if '"session_id"' not in line:
                continue
            try:
                j = json.loads(line)
            except Exception:  # noqa: BLE001
                continue
            if str(j.get("session_id", "")).startswith("S2026"):
                jpins[j["session_id"]] = j.get("model_id")
    dec_rows = [r for r in rows if r["has_decision"]]
    missing = [r for r in dec_rows if not r.get("input_model")]
    real = [r for r in rows if r["has_session"] and not r["pipeline_test"] and not r["dry_run"]]
    month = lambda r: r["day"][:7]  # noqa: E731
    by_month = defaultdict(lambda: Counter())
    for r in rows:
        by_month[month(r)]["sessions"] += 1
        by_month[month(r)]["candidates"] += r["n_cand"]
        if r["has_decision"]:
            by_month[month(r)]["decision_files"] += 1
            by_month[month(r)]["takes"] += r["takes"]
            by_month[month(r)]["skips"] += r["skips"]
            by_month[month(r)]["no_model_id_in_decision"] += int(not r.get("input_model"))
    blocked = Counter(k for r in rows for cs in r["blocked"] for k in cs)
    n_blocked_cands = sum(len(r["blocked"]) for r in rows)
    first = datetime.strptime(rows[0]["day"], "%Y-%m-%d").replace(tzinfo=UTC)
    last = datetime.strptime(rows[-1]["day"], "%Y-%m-%d").replace(tzinfo=UTC)
    days = (last - first).days + 1
    weeks = Counter()
    for r in dec_rows:
        d = datetime.strptime(r["day"], "%Y-%m-%d")
        weeks[f"{d.isocalendar()[0]}-W{d.isocalendar()[1]:02d}"] += r["takes"]
    trades_f = C.BOOK / "paper" / "ai" / "trades.jsonl"
    closed_ai = sum(1 for line in trades_f.read_text(encoding="utf-8").splitlines() if line.strip()) if trades_f.is_file() else None
    ids_f = C.BOOK / "ids.jsonl"
    take_intents = sum(1 for line in ids_f.read_text(encoding="utf-8").splitlines() if '"kind": "take"' in line and '"book_run": "ai"' in line) if ids_f.is_file() else None
    takes = sum(r["takes"] for r in dec_rows)
    unblocked = sum(r["n_unblocked"] for r in dec_rows)
    span_w = days / 7
    as_of = last + timedelta(days=1)
    proj = {}
    if closed_ai is not None and closed_ai > 0:
        rate = closed_ai / span_w
        proj["H-AI1_60_closed_trades"] = {"closed_now": closed_ai, "per_week": rate, "weeks_to_go": (60 - closed_ai) / rate,
                                          "date": (as_of + timedelta(weeks=(60 - closed_ai) / rate)).date().isoformat()}
    if takes:
        rate_t = takes / span_w
        proj["H-AI1_60_takes_if_every_take_closes"] = {"takes_now": takes, "per_week": rate_t, "weeks_to_go": (60 - takes) / rate_t,
                                                       "date": (as_of + timedelta(weeks=(60 - takes) / rate_t)).date().isoformat()}
    if unblocked:
        proj["H-AI2_candidates"] = {"unblocked_decided_now": unblocked, "takes_now": takes,
                                    "note": "H-AI2's 100 resolved non-blocked candidates are reached in count (resolution not checked: no outcome is computed); its taken arm holds the takes only"}
    miss_keys = Counter(tuple(r["input_keys"]) for r in missing)
    pins = {"decision_files": len(dec_rows), "no_model_id_in_decision": len(missing), "no_prompt_version_in_decision": sum(1 for r in dec_rows if not r.get("input_prompt")),
            "no_session_id_in_decision": sum(1 for r in dec_rows if not r.get("input_session")),
            "session_json_model_id": Counter(str(r["session_model"]) for r in rows), "submitted_model_id": Counter(str(r["submitted_model"]) for r in rows if r["has_submitted"]),
            "missing_ids": [r["sid"] for r in missing], "missing_first": missing[0]["sid"] if missing else None, "missing_last": missing[-1]["sid"] if missing else None,
            "missing_days": sorted({r["day"] for r in missing}), "missing_input_keysets": {" ".join(k): v for k, v in miss_keys.items()},
            "missing_decision_keysets": dict(Counter(" ".join(r["decision_keys"]) for r in missing)),
            "missing_harness": dict(Counter(str(r["harness"]) for r in missing)), "missing_packet_version": dict(Counter(str(r["packet_version"]) for r in missing)),
            "missing_takes": sum(r["takes"] for r in missing), "missing_skips": sum(r["skips"] for r in missing), "missing_closes": sum(r["closes"] for r in missing),
            "missing_session_json_model": dict(Counter(str(r["session_model"]) for r in missing)),
            "missing_submitted_model": dict(Counter(str(r["submitted_model"]) for r in missing)),
            "missing_journal_session_start_model": dict(Counter(str(jpins.get(r["sid"])) for r in missing)),
            "present_input_keysets": dict(Counter(" ".join(r["input_keys"]) for r in dec_rows if r.get("input_model"))),
            "sessions_without_decision_file": [{"sid": r["sid"], "has_session": r["has_session"], "refusals": r["refusals"], "pipeline_test": r["pipeline_test"]}
                                               for r in rows if not r["has_decision"]],
            "decided_neighbours": {"before": next((r["sid"] for r in reversed(dec_rows) if missing and r["sid"] < missing[0]["sid"]), None),
                                   "after": next((r["sid"] for r in dec_rows if missing and r["sid"] > missing[-1]["sid"]), None)},
            "harness_by_month": {m: dict(Counter(str(r["harness"]) for r in rows if month(r) == m)) for m in sorted({month(r) for r in rows})}}
    out = {"cutoff": COUNT_CUTOFF, "sessions_after_cutoff_at_run": len(all_ss) - len(ss), "sessions": len(rows), "real_sessions": len(real), "first_day": rows[0]["day"], "last_day": rows[-1]["day"], "days_spanned": days,
           "sessions_per_day": len(rows) / days, "by_month": {k: dict(v) for k, v in sorted(by_month.items())},
           "candidates": sum(r["n_cand"] for r in rows), "candidates_per_session": sum(r["n_cand"] for r in rows) / max(len(rows), 1),
           "candidates_blocked": n_blocked_cands, "blocked_share": n_blocked_cands / max(sum(r["n_cand"] for r in rows), 1),
           "blocked_by_category": dict(blocked), "decisions": sum(r["takes"] + r["skips"] for r in dec_rows), "takes": takes,
           "takes_per_week": dict(sorted(weeks.items())), "closed_ai_trades": closed_ai, "ai_take_intents": take_intents, "projections": proj, "pins": pins,
           "reasons_read": 0, "outcomes_computed": 0}
    out["checks"] = {"e_counts_ok": len(rows) > 0 and len(dec_rows) > 0,
                     "e_pilot_31_of_190_reproduced": len(missing) == 31 and len(dec_rows) == 190}
    return out


# ============================================================================ f: pins
def part_f() -> dict:
    from . import later as L

    return {"pins": L.pins(), "constants": L.constants()}


def run() -> dict:
    C.log("AIREC premise: start")
    ss = _sessions_with_packets()
    parts = {}
    parts["a"] = part_a()
    C.save("premise_a.json", parts["a"])
    C.log("a", parts["a"]["checks"])
    parts["e"] = part_e()
    C.save("premise_e.json", parts["e"])
    C.log("e", parts["e"]["checks"], parts["e"]["pins"]["no_model_id_in_decision"])
    parts["d"] = part_d(ss)
    C.save("premise_d.json", parts["d"])
    C.log("d", parts["d"]["checks"])
    parts["c"] = part_c(ss)
    C.save("premise_c.json", parts["c"])
    C.log("c", parts["c"]["checks"])
    parts["b"] = part_b(ss)
    C.save("premise_b.json", parts["b"])
    C.log("b", parts["b"]["checks"], parts["b"]["chance"])
    parts["f"] = part_f()
    C.save("premise_f.json", parts["f"])
    checks = {k: bool(v) for p in parts.values() for k, v in p.get("checks", {}).items()}
    checks["f_pins_computed"] = bool(parts["f"]["pins"])
    res = {"ts": datetime.now(UTC).isoformat(timespec="seconds"), "version": C.VERSION, "all_pass": all(checks.values()), "checks": checks,
           "n_checks": len(checks), "n_pass": sum(checks.values()), "packet_sessions": len(ss), "reasons_parsed": 0}
    C.save("premise.json", res)
    C.log("premise", res["n_pass"], "/", res["n_checks"], "all_pass", res["all_pass"])
    return res


if __name__ == "__main__":
    run()
