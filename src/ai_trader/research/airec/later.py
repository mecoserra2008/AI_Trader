"""AIREC forward reads, frozen at the AIREC premise commit: AUD-AI-CITE-F, AUD-AI-STATE-F and D-AI-BLOCK-F.

    G=".venv/Scripts/python.exe scripts/ops/governor.py run --mb 600 --slots light --threads 1 --name airec_l --"
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.airec.later run [--allow-changed]
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.airec.later weekly     (D-AI-BLOCK-F only)

PRINCIPLE 1: compliance of the decision record, never outcomes. Only sessions with as_of >= 2027-01-01 00:00 UTC are read
(common.eligible / session_reasons refuse anything earlier). No P&L, R, fill or scorecard value is read.

Window (deterministic, whenever the read is run): eligible sessions (session.json as_of >= START, not pipeline_test /
dry_run, book_run 'ai', decision.json present) with as_of < W_END, where W_END = max(READ_DATE 2027-02-15 00:00 UTC, the
as_of of the 180th eligible session + 1 s). `run` refuses before READ_DATE, refuses while fewer than 180 eligible sessions
exist unless now >= BACKSTOP (2027-04-30), refuses without the premise all_pass (RB-1), and refuses when a pinned source
changed since registration (--allow-changed runs anyway and records every changed pin as a deviation). At the backstop with
fewer than 60 eligible sessions every id is inconclusive with run false (data-failed). A session without PACKET.md or
candidates.json is excluded and counted (data-failed session).

AUD-AI-CITE-F: numeric tokens of every candidate reason (common.tokenize; bare integers excluded) matched to the session's
packet number set (PACKET.md, cards.txt, candidates.json; common.PacketNumbers.match: shown precision, sign-insensitive, %
<-> fraction, bp <-> fraction / percent, k / M / B); chance rate per token from common.chance_rate (20 draws, seed per session);
pi_hat = (share - chance) / (1 - chance); session-cluster bootstrap 2,000 (seed SEED + 100); supports iff pi_hat >= 0.95 and
lb95 > 0.90, contradicts iff ub95 < 0.95. Fewer than 30 sessions with a numeric token: inconclusive, run false.
AUD-AI-STATE-F: scorable state mentions (common.mentions / score_mention: v0 cell codes outside quoted rules, players.v2
phrases and synonyms) whose kind the packet prints for an attributed symbol; raw share; same bootstrap and thresholds;
fewer than 120 scorable mentions or 30 sessions with one: inconclusive, run false.
D-AI-BLOCK-F (descriptive): per ISO week, blocked candidates whose reason names one of the engine's block categories, names
only a generic block, or names none; unblocked candidates whose reason claims a block.
"""

from __future__ import annotations

import hashlib
import json
import sys
from collections import Counter, defaultdict
from datetime import UTC, datetime, timedelta

import numpy as np

from . import common as C

PINS: dict[str, str] = {          # sha256 of the pinned sources at registration (premise_f.json; AIREC premise)
    "airec.common.tokenize": "bbd492558e912e7e36126e99d3b9b29ef5e3e448ac44dc834c721c8f3915f80c",
    "airec.common.json_numbers": "07e3984c5fef9ac8cfe53a4b1941481a18ec9fa04f3e9e8f3e4143ec5d9edfb5",
    "airec.common.PacketNumbers": "dbc8e7de6f53fb04eefc082edb78a273d8b97fa8f208b19dd381dbebbcb349bc",
    "airec.common.fmt_abs": "23a629fb1c9d4e2bd356992233ab456355df703724a254f2f11ecc17198ff105",
    "airec.common.chance_draws": "a5018d3e8e0d8f1a8ce19280357ad20d6dc72431bd03ea9b20ed798c7658c741",
    "airec.common.chance_rate": "f1824f00de5294cdf0110a5b3aefb35f0364e2235356a13d988773c8158b92ec",
    "airec.common.list_sessions": "5b09e86fc13ab7416a80c7b6673a32f3151810502523be20d08f1f0f7dee5b84",
    "airec.common.read_json": "f79d2496567a22124aafb94230eb5765264bc615fed4b6bf12d9929a25439f86",
    "airec.common.session_meta": "c8c9cef49c0918042386d4ffdeab6fb0618352cc25af883f47ec1751edde78f6",
    "airec.common.eligible": "4514552b03ce456985d1a324d8bf166eabf61ae298778db110ffe4bc1b0d132b",
    "airec.common.session_reasons": "fd89e611917569f50ebacadd4ab4d39f349920e1bd091185ef269665d73bbc97",
    "airec.common.packet_texts": "81bcff256f99ed59ca2c77136df30f5ace4ae407c821dae66f2da4c115732d14",
    "airec.common.packet_numbers": "ca065900587a8b1393cccdf108341d30f6a9623ba937c8bf9e3d88a747ee9f26",
    "airec.common.cite_session": "f812a53934a69d3d3b0514bb6667b22c04fcbfc4e07c0220b93e2c6fb223a54d",
    "airec.common.corrected_share": "91699253a4c70ea477be5db033e598152c3db10b6cd24a42c0a7cb4f343fdd33",
    "airec.common.cluster_boot": "0385118fb9655cfb29cfa8913f491eba1edd855481f92c5eee01a3fc223772d7",
    "airec.common.verdict": "ac187a88741bd6ca718c56026b10e8faa3e109a40e85ac8566e2db70cd3fdfd7",
    "airec.common.state_session": "54a66050c6dbe3955ee290d1efa1c191042ae04629663f2b5aa5e4753f05f0aa",
    "airec.common.base_of": "eb89d73bd66ea1419ac43d16c423c0641c7f7a5b6740b71564a139280728a4f6",
    "airec.common.symbol_blocks": "5cf7251214a3f2d166e1e776e34cf5f9c9e630a1b82b48b04c89b8322c013a3d",
    "airec.common.packet_states": "6bebb762715389f519d636b9c500a4a04e034471aefb62d1479655e1cb7b4f90",
    "airec.common.mentions": "173b8efd879e271ba00c69a3261d1d7110de8dd0d17d2c2129b6e1b0313bf65e",
    "airec.common.label_mentions": "56171d9e9a9408a4ec0bc7af42012acbf0e3616fed2a63af23629adfcadd4f2e",
    "airec.common.reason_symbols": "3d0eacae5a94d5ef11fcfc2848e1131a10a760e9d811e77c41d143dff861e1e8",
    "airec.common.score_mention": "3b825c26f859e8041ed1ab1b2e777bd0c9dae0dc4c37be7300caa67e36877f30",
    "airec.common.block_cats": "63e67d1ba5379f4f00e249a28a2af47417e35ca03eb5df9ee07d7b9a390692d5",
    "airec.common.reason_cats": "dfd45b49877fff2b34394a17c2c067afc9cd608b6b24815a1a1778edc3cdc8e9",
    "airec.common.claims_block": "d3bd0533aa0076b45396ecfe02281ee87472176477e3c20110507c7e1fb4aef7",
    "airec.common.block_row": "0c1f1c4af3a170a748063b1fab3ddb0b5c61b2a99298813665ac22a9b7558044",
    "airec.common.utc": "9d9ebf109e34857f562a9890a6a19d4fef18c6fb6920e2dccf333a57a9ca270f",
    "airec.common.gate": "fb4ad5d97b5ca76089b13ee66120ac912a2d159134b3862a674a0e695940d712",
    "airec.later.window": "8627424ff93c2d62d012392c78f6f3ef7470848ddfe9351f5965f4993d1d2c6f",
    "airec.later.collect": "11fb3c6a233acbf6e79224c5089ad6c6c1b92b04ae56bf7173a77e39550584d3",
    "airec.later.read_cite": "1b03a445863ab72153af70c22a355ae3ad2f03720817694c8cafde91c0ebc952",
    "airec.later.read_state": "3fe578aa7d534bed0643e62fc7d1e748c971135111d323e13a6fd39258e729a8",
    "airec.later.block_report": "81d231560a0306eb4eef7e7988172174df10ff8ff6831a8f0dca14ab046fcc83",
    "airec.later.run": "df94dd88430e58b09c7193f5c8aa4d55cf0899b8b6d1ca5324947d88c3127d50",
    "airec.later.weekly": "f90e471031095b28880109c03fc3a6ea002d1260b751e13694be03069a2c5439",
    "airec.later._gate": "670d2b56628bfcdd0673ba98b318a4cd78f8d4149af045493880eb0a46cd4671",
    "airec.later._session_row": "7c6730b3d0668682d277b6da918d2d6fc9f49fba822c08b3eaa755bcd8a800de",
    "airec.later.constants": "c0f113c4241e8d9d43beeb5d7fd5808b940c491c28d010ec408dcbdb1d8e3f5d",
}

_FUNCS = ("tokenize", "json_numbers", "PacketNumbers", "fmt_abs", "chance_draws", "chance_rate", "list_sessions", "read_json", "session_meta",
          "eligible", "session_reasons", "packet_texts", "packet_numbers", "cite_session", "corrected_share", "cluster_boot", "verdict",
          "state_session", "base_of", "symbol_blocks", "packet_states", "mentions", "label_mentions", "reason_symbols", "score_mention",
          "block_cats", "reason_cats", "claims_block", "block_row", "utc", "gate")


def constants() -> dict:
    k = {"START": C.START.isoformat(), "READ_DATE": C.READ_DATE.isoformat(), "MIN_SESSIONS": C.MIN_SESSIONS, "BACKSTOP": C.BACKSTOP.isoformat(),
         "BACKSTOP_MIN": C.BACKSTOP_MIN, "STATE_MIN_MENTIONS": C.STATE_MIN_MENTIONS, "STATE_MIN_SESSIONS": C.STATE_MIN_SESSIONS, "PASS_PT": C.PASS_PT,
         "PASS_LB": C.PASS_LB, "K_CHANCE": C.K_CHANCE, "N_BOOT": C.N_BOOT, "SEED": C.SEED, "CITE_MIN_SESSIONS": CITE_MIN_SESSIONS,
         "re_NUM": C._NUM.pattern, "re_CELL": C._CELL_RE.pattern, "re_RULE": C._RULE_RE.pattern, "re_PHRASE": C._PHRASE_RE.pattern,
         "re_SYMLINE": C._SYMLINE.pattern, "re_CARDHEAD": C._CARDHEAD.pattern, "re_GENERIC": C._GENERIC.pattern, "re_NEG": C._NEG.pattern,
         "SUFFIX": {str(k): v for k, v in C.SUFFIX.items()}, "UNIT": C.UNIT, "SCALES": C.SCALES, "CELL_LABELS": C.CELL_LABELS, "PLAYERS": C.PLAYERS, "SYNONYMS": C.SYNONYMS,
         "BLOCK_CATS": C.BLOCK_CATS, "REASON_CATS": C.REASON_CATS, "QUOTES": C.QUOTES}
    return json.loads(json.dumps(k, sort_keys=True, default=str))


CITE_MIN_SESSIONS = 30


def pins() -> dict:
    out = {f"airec.common.{n}": C.src_sha(getattr(C, n)) for n in _FUNCS}
    for n, f in (("window", window), ("collect", collect), ("read_cite", read_cite), ("read_state", read_state), ("block_report", block_report),
                 ("run", run), ("weekly", weekly), ("_gate", _gate), ("_session_row", _session_row)):
        out[f"airec.later.{n}"] = C.src_sha(f)
    out["airec.later.constants"] = hashlib.sha256(json.dumps(constants(), sort_keys=True).encode()).hexdigest()
    return out


def _frozen_pins() -> dict:
    if PINS:
        return PINS
    p = C.OUT / "premise_f.json"
    return json.loads(p.read_text(encoding="utf-8")).get("pins", {}) if p.exists() else {}


def _pin_diff(allow_changed: bool) -> dict:
    ref = _frozen_pins()
    got = pins()
    changed = {k: [v, got.get(k)] for k, v in ref.items() if got.get(k) != v}
    if not ref:
        changed = {"PINS": ["empty", "not frozen"]}
    if changed and not allow_changed:
        raise SystemExit(f"AIREC forward read: pinned sources changed since registration: {sorted(changed)} (use --allow-changed)")
    return changed


def window(now: datetime) -> dict:
    """Eligible sessions with as_of <= now, the 180th one, and W_END."""
    el, excl = [], Counter()
    for s in C.list_sessions():
        ok, why = C.eligible(s)
        if not ok:
            excl[why] += 1
            continue
        a = C.utc(C.session_meta(s)["as_of"])
        if a <= now:
            el.append((a, s))
    el.sort()
    n180 = el[C.MIN_SESSIONS - 1][0] if len(el) >= C.MIN_SESSIONS else None
    w_end = max(C.READ_DATE, n180 + timedelta(seconds=1)) if n180 else None
    return {"eligible": el, "excluded": dict(excl), "n_eligible": len(el), "as_of_180th": n180, "w_end": w_end}


def _gate(now: datetime, allow_changed: bool) -> dict:
    if now < C.READ_DATE:
        raise SystemExit(f"AIREC forward reads are read on or after {C.READ_DATE.date()}; now {now.isoformat()}")
    W = window(now)
    if W["w_end"] is None and now < C.BACKSTOP:
        raise SystemExit(f"AIREC: {W['n_eligible']} eligible sessions (< {C.MIN_SESSIONS}); read at the 180th or at the {C.BACKSTOP.date()} backstop")
    if W["w_end"] is not None and now < W["w_end"]:
        raise SystemExit(f"AIREC: window ends {W['w_end'].isoformat()}; now {now.isoformat()}")
    C.gate()
    return {"changed_pins": _pin_diff(allow_changed), "W": W}


def _session_row(s) -> dict:
    """Counts for one eligible session (no reason text is stored)."""
    meta = C.session_meta(s) or {}
    if not (s / "PACKET.md").is_file() or not (s / "candidates.json").is_file():
        return {"sid": s.name, "data_failed": True}
    reasons = C.session_reasons(s)
    texts, docs = C.packet_texts(s)
    P = C.PacketNumbers(texts, docs)
    cands = docs[0] if docs and isinstance(docs[0], list) else []
    by_id = {c.get("id"): c for c in cands}
    rng = np.random.default_rng([C.SEED, int("".join(ch for ch in s.name if ch.isdigit()) or 0)])
    cite = C.cite_session(reasons, P, rng)
    bl = [r for r in reasons if (by_id.get(r["candidate_id"]) or {}).get("blocked")]
    ub = [r for r in reasons if not (by_id.get(r["candidate_id"]) or {}).get("blocked")]
    rng2 = np.random.default_rng([C.SEED, 1, int("".join(ch for ch in s.name if ch.isdigit()) or 0)])
    cite_bl, cite_ub = C.cite_session(bl, P, rng2), C.cite_session(ub, P, rng2)
    states = C.packet_states(texts)
    st = C.state_session(reasons, states, {k: (v or {}).get("symbol") for k, v in by_id.items()})
    blocks = [C.block_row(r["reason"], (by_id.get(r["candidate_id"]) or {}).get("blocked")) for r in reasons]
    return {"sid": s.name, "as_of": meta.get("as_of"), "packet_version": meta.get("packet_version"), "harness": meta.get("harness"),
            "model_id": meta.get("model_id"), "prompt_version": meta.get("prompt_version"), "n_reasons": len(reasons),
            "takes": sum(1 for r in reasons if r["action"] == "take"), "cite": cite, "cite_blocked": {k: cite_bl[k] for k in ("N", "M", "C")},
            "cite_unblocked": {k: cite_ub[k] for k in ("N", "M", "C")}, "state": st, "blocks": blocks, "data_failed": False}


def collect(sessions: list) -> list[dict]:
    return [_session_row(s) for s in sessions]


def _boot(rows: list[dict], key, seed: int) -> dict:
    M = np.array([key(r)["M"] for r in rows], dtype=float)
    N = np.array([key(r)["N"] for r in rows], dtype=float)
    Cc = np.array([key(r)["C"] for r in rows], dtype=float)
    return C.cluster_boot(M, N, Cc, reps=C.N_BOOT, seed=seed)


def read_cite(rows: list[dict]) -> dict:
    ok = [r for r in rows if not r["data_failed"]]
    b = _boot(ok, lambda r: r["cite"], C.SEED + 100)
    if b["sessions"] < CITE_MIN_SESSIONS:
        return {"verdict": "inconclusive", "run": False, "why": f"data-failed: {b['sessions']} sessions with a numeric token (< {CITE_MIN_SESSIONS})", "test": b}
    v = C.verdict(b["pi_hat"], b["ci95_pi"])
    arms = {"raw_share_rule": C.verdict(b["share"], b["ci95_share"]),
            "sign_strict_share": sum(r["cite"]["M_strict"] for r in ok) / max(sum(r["cite"]["N"] for r in ok), 1),
            "take": C.corrected_share(*(sum(r["cite"]["by_action"].get("take", {}).get(k, 0) for r in ok) for k in ("M", "N", "C"))),
            "skip": C.corrected_share(*(sum(r["cite"]["by_action"].get("skip", {}).get(k, 0) for r in ok) for k in ("M", "N", "C"))),
            "blocked": _boot(ok, lambda r: r["cite_blocked"], C.SEED + 101), "unblocked": _boot(ok, lambda r: r["cite_unblocked"], C.SEED + 102),
            "by_unit": {u: {"N": sum(r["cite"]["by_unit"].get(u, {}).get("N", 0) for r in ok), "M": sum(r["cite"]["by_unit"].get(u, {}).get("M", 0) for r in ok)}
                        for u in sorted({u for r in ok for u in r["cite"]["by_unit"]})},
            "by_packet_version": dict(Counter(str(r["packet_version"]) for r in ok)), "by_harness": dict(Counter(str(r["harness"]) for r in ok)),
            "by_model_id": dict(Counter(str(r["model_id"]) for r in ok))}
    return {"verdict": v, "run": True, "test": b, "arms": arms}


def read_state(rows: list[dict]) -> dict:
    ok = [r for r in rows if not r["data_failed"]]
    b = _boot(ok, lambda r: r["state"], C.SEED + 110)
    n_sess = sum(1 for r in ok if r["state"]["N"] > 0)
    arms = {"chance_mean": (sum(r["state"]["C"] for r in ok) / max(sum(r["state"]["N"] for r in ok), 1)),
            "rule_quoted": sum(r["state"]["rule_quoted"] for r in ok), "unscorable": sum(r["state"]["unscorable"] for r in ok),
            "by_kind": {k: {x: sum(r["state"]["by_kind"].get(k, {}).get(x, 0) for r in ok) for x in ("N", "M")}
                        for k in sorted({k for r in ok for k in r["state"]["by_kind"]})},
            "label_arm": {x: sum(r["state"]["label_arm"][x] for r in ok) for x in ("N", "M")}}
    if b["tokens"] < C.STATE_MIN_MENTIONS or n_sess < C.STATE_MIN_SESSIONS:
        return {"verdict": "inconclusive", "run": False, "test": b, "arms": arms,
                "why": f"data-failed: {int(b['tokens'])} scorable mentions in {n_sess} sessions (< {C.STATE_MIN_MENTIONS} / {C.STATE_MIN_SESSIONS})"}
    return {"verdict": C.verdict(b["share"], b["ci95_share"]), "run": True, "test": b, "arms": arms}


def block_report(rows: list[dict]) -> dict:
    wk: dict[str, Counter] = defaultdict(Counter)
    for r in rows:
        if r["data_failed"]:
            continue
        a = C.utc(r["as_of"])
        y, w, _ = a.isocalendar()
        key = f"{y}-W{w:02d}"
        for b in r["blocks"]:
            c = wk[key]
            if b["blocked"]:
                c["blocked"] += 1
                c["named_own"] += int(b["named_own"])
                c["generic_only"] += int(not b["named_own"] and b["generic"])
                c["named_none"] += int(not b["named_own"] and not b["generic"])
            else:
                c["unblocked"] += 1
                c["unblocked_claims_block"] += int(b["claims_block"])
    tot = Counter()
    for c in wk.values():
        tot.update(c)
    sh = lambda a, b: (tot[a] / tot[b]) if tot[b] else None  # noqa: E731
    return {"weeks": {k: dict(v) for k, v in sorted(wk.items())}, "total": dict(tot), "share_named_own": sh("named_own", "blocked"),
            "share_generic_only": sh("generic_only", "blocked"), "share_named_none": sh("named_none", "blocked"),
            "share_unblocked_claims_block": sh("unblocked_claims_block", "unblocked"), "verdict": "inconclusive", "descriptive": True}


def run(now: datetime | None = None, allow_changed: bool = False) -> dict:
    now = now or datetime.now(UTC)
    g = _gate(now, allow_changed)
    W = g["W"]
    end = W["w_end"] or now
    sess = [s for a, s in W["eligible"] if a < end]
    res = {"ts": datetime.now(UTC).isoformat(timespec="seconds"), "read_as_of": now.isoformat(timespec="seconds"), "start": C.START.isoformat(),
           "w_end": end.isoformat(), "as_of_180th": W["as_of_180th"].isoformat() if W["as_of_180th"] else None, "sessions": len(sess),
           "excluded": W["excluded"], "changed_pins": g["changed_pins"]}
    if W["w_end"] is None and len(sess) < C.BACKSTOP_MIN:
        why = f"data-failed: {len(sess)} eligible sessions at the backstop (< {C.BACKSTOP_MIN})"
        for k in ("AUD-AI-CITE-F", "AUD-AI-STATE-F", "D-AI-BLOCK-F"):
            res[k] = {"verdict": "inconclusive", "run": False, "why": why}
        C.save("res_later.json", res)
        return res
    rows = collect(sess)
    res["data_failed_sessions"] = [r["sid"] for r in rows if r["data_failed"]]
    res["first_session"], res["last_session"] = (sess[0].name, sess[-1].name) if sess else (None, None)
    res["AUD-AI-CITE-F"] = read_cite(rows)
    res["AUD-AI-STATE-F"] = read_state(rows)
    res["D-AI-BLOCK-F"] = block_report(rows) | {"run": True}
    C.save("res_later.json", res)
    C.save("res_later_rows.json", [{k: v for k, v in r.items() if k != "blocks"} for r in rows])
    return res


def weekly(now: datetime | None = None) -> dict:
    """D-AI-BLOCK-F weekly report on the eligible forward sessions so far (descriptive; nothing about citations or states)."""
    now = now or datetime.now(UTC)
    if now < C.START:
        raise SystemExit(f"D-AI-BLOCK-F starts {C.START.date()}")
    C.gate()
    W = window(now)
    rows = collect([s for _, s in W["eligible"]])
    rep = block_report(rows)
    out = {"ts": datetime.now(UTC).isoformat(timespec="seconds"), "as_of": now.isoformat(timespec="seconds"), "sessions": len(rows), **rep}
    C.save("res_block_weekly.json", out)
    return out


if __name__ == "__main__":
    if sys.argv[1:2] == ["run"]:
        print(json.dumps(C.jsonable(run(allow_changed="--allow-changed" in sys.argv)), indent=1)[:20000])
    elif sys.argv[1:2] == ["weekly"]:
        print(json.dumps(C.jsonable(weekly()), indent=1)[:20000])
