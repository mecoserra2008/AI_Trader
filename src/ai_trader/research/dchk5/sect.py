"""D-SECT-1..4: the sector maps (live engine, desk print, GATEAUD reader, agent/session.py CLUSTER)."""

from __future__ import annotations

import re
from collections import Counter

from ai_trader.research.dchk5 import common as C

ROOT = C.ROOT


def _risk_corr() -> dict:
    import yaml

    r = yaml.safe_load((ROOT / "config" / "risk.yaml").read_text(encoding="utf-8")) or {}

    def find(d):
        if isinstance(d, dict):
            if "sector_file" in d:
                return d
            for v in d.values():
                x = find(v)
                if x:
                    return x
        return None
    return find(r) or {}


def risk_decisions() -> list[dict]:
    rows = []
    for p in sorted(ROOT.glob("data/journal*/**/risk_decision.jsonl")):
        for x in C.jsonl(p):
            x["_file"] = p.relative_to(ROOT).as_posix()
            rows.append(x)
    return rows


def _dec(x: dict) -> dict:
    return x.get("decision") if isinstance(x.get("decision"), dict) else {}


def d_sect_1() -> dict:
    doc = C.sectors_yaml()
    eff = C.live_sector_map(doc)
    cc = _risk_corr()
    ign = tuple(cc.get("ignore_sectors") or ())
    btc_raw, btc_ovr, btc_eff = (doc.get("sectors") or {}).get("BTCUSDT"), (doc.get("overrides") or {}).get("BTCUSDT"), eff.get("BTCUSDT")
    meme_eff = sorted(s for s, v in eff.items() if v == "meme")
    meme_raw = sorted(s for s, v in (doc.get("sectors") or {}).items() if v == "meme" and s != "BTCUSDT")
    rows = risk_decisions()
    btc = [x for x in rows if _dec(x).get("symbol") == "BTCUSDT" or (x.get("intent") or {}).get("symbol") == "BTCUSDT"]
    btc_cl = Counter(tuple(_dec(x).get("clusters") or []) for x in btc)
    btc_meme = sum("sector:meme" in (_dec(x).get("clusters") or []) for x in btc)
    # re-implemented clusters_of on the BTC facts: sector from the effective map; BTC is btc_beta by symbol
    reimpl = C.clusters_of("BTCUSDT", btc_eff, None, threshold=float(cc.get("threshold", 0.7)), ignore=ign)
    btc_rows = []
    for x in btc:
        d = _dec(x)
        btc_rows.append({"ts": x.get("ts"), "file": x["_file"], "intent_id": d.get("intent_id"), "clusters": d.get("clusters"),
                         "decision": d.get("decision"), "env": x.get("environment"), "equals_reimpl": list(d.get("clusters") or []) == reimpl})
    # every journaled symbol whose override label differs from its sectors label
    ovr = {s: v for s, v in (doc.get("overrides") or {}).items() if (doc.get("sectors") or {}).get(s) not in (None, v)}
    ovr_hits = []
    all_cl = Counter()
    for x in rows:
        d = _dec(x)
        s = d.get("symbol")
        for c in d.get("clusters") or []:
            all_cl[c] += 1
        if s in ovr and d.get("clusters") is not None:
            labs = [c for c in d["clusters"] if c.startswith("sector:")]
            ovr_hits.append({"symbol": s, "sectors_label": doc["sectors"][s], "override": ovr[s], "journaled": labs,
                             "override_applied": labs == [f"sector:{ovr[s]}"]})
    alarm_true = btc_meme > 0 or btc_eff == "meme"
    return {"result": "match" if not alarm_true else "mismatch", "bug": False, "alarm_true": alarm_true,
            "sectors_yaml_BTCUSDT": btc_raw, "overrides_BTCUSDT": btc_ovr, "effective_BTCUSDT": btc_eff,
            "meme_symbols_effective": len(meme_eff), "meme_symbols_sectors_key_excl_btc": len(meme_raw),
            "journaled_risk_decisions": len(rows), "journaled_btc_decisions": len(btc), "btc_with_sector_meme": btc_meme,
            "btc_cluster_sets": {"|".join(k): v for k, v in btc_cl.items()}, "reimplemented_clusters_btc": reimpl,
            "btc_rows_with_clusters": sum(r["clusters"] is not None for r in btc_rows),
            "btc_rows_with_clusters_equal_reimpl": sum(bool(r["equals_reimpl"]) for r in btc_rows if r["clusters"] is not None),
            "btc_rows": btc_rows, "override_differs_symbols": len(ovr), "override_journal_hits": len(ovr_hits),
            "override_journal_applied": sum(h["override_applied"] for h in ovr_hits),
            "override_journal_examples": ovr_hits[:12], "sector_cluster_counts": dict(all_cl.most_common()),
            "engine_path": "crates/atx/src/live.rs:976-990 sectors() inserts sectors then overrides (later wins) -> :1050 facts -> "
                           "SymbolFacts.sector (:1075) -> crates/at-risk/src/live.rs:645-654 clusters_of; doc at-risk live.rs:97",
            "gateaud_reader": "research/gateaud/corr.py:168-173 sector_overlap reads `sectors` only"}


def _xs_rows():
    for p, d in C.iter_json(C.xs_files()):
        for t in d.get("tokens", []):
            if t.get("asset_class") == "crypto":
                yield p, d, t


def d_sect_2_3() -> tuple[dict, dict]:
    doc = C.sectors_yaml()
    eff = C.live_sector_map(doc)
    sec, ovr = doc.get("sectors") or {}, doc.get("overrides") or {}
    n = mis = none_rows = 0
    snaps = set()
    by_cause, by_sym, pairs = Counter(), Counter(), Counter()
    printed_syms, unmapped_rows = set(), Counter()
    snap_mis = set()
    for p, _d, t in _xs_rows():
        s, pr = t["symbol"], t.get("sector")
        snaps.add(p.parent.as_posix())
        n += 1
        printed_syms.add(s)
        e = eff.get(s)
        if e is None:
            none_rows += 1
            unmapped_rows[s] += 1
            continue
        if pr != e:
            mis += 1
            by_sym[s] += 1
            pairs[f"{pr}->{e}"] += 1
            snap_mis.add(p.parent.as_posix())
            v3 = (t.get("v3") or {}).get("sector") if isinstance(t.get("v3"), dict) else None
            if s in ovr and pr == sec.get(s):
                by_cause["yaml `sectors` label printed where an override exists"] += 1
            elif v3 and pr == v3:
                by_cause["v3 sector printed (differs from the live map)"] += 1
            else:
                by_cause["other"] += 1
    unmapped = sorted(unmapped_rows)
    r2 = {"result": "mismatch" if mis else "match", "bug": bool(mis), "crypto_token_rows": n, "snapshots": len(snaps),
          "rows_with_effective_label": n - none_rows, "rows_printed_ne_effective": mis,
          "share_of_labelled_rows": mis / max(1, n - none_rows), "share_of_all_crypto_rows": mis / max(1, n),
          "symbols_affected": len(by_sym), "snapshots_affected": len(snap_mis), "by_cause": dict(by_cause),
          "by_symbol": dict(by_sym.most_common()), "pairs_printed_to_live": dict(pairs.most_common()),
          "affected_outputs": "xs.json token.sector, xs.md 'sec' column, xs.json sectors aggregates (desk/xs.py:435-445)"}
    jr = risk_decisions()
    j_unm = [x for x in jr if _dec(x).get("symbol") and _dec(x).get("symbol") not in eff and _dec(x).get("clusters") is not None]
    r3 = {"result": "gap" if unmapped else "match", "bug": False, "printed_crypto_symbols": len(printed_syms),
          "unmapped_symbols": len(unmapped), "unmapped_rows": none_rows, "unmapped_row_share": none_rows / max(1, n),
          "unmapped_list": unmapped, "unmapped_rows_by_symbol_top": dict(unmapped_rows.most_common(25)),
          "sectors_yaml_updated": doc.get("updated"), "journaled_live_decisions_on_unmapped": len(j_unm),
          "journaled_unmapped_symbols": sorted({_dec(x)["symbol"] for x in j_unm})}
    return r2, r3


def d_sect_4() -> dict:
    from ai_trader.agent.session import CLUSTER

    doc = C.sectors_yaml()
    eff = C.live_sector_map(doc)
    alias = {"majors": {"btc", "l1"}}
    rows, diff = [], 0
    for s, lab in CLUSTER.items():
        e = eff.get(s)
        same = lab == e or (lab in alias and e in alias[lab])
        diff += not same
        rows.append({"symbol": s, "session_cluster": lab, "live_sector": e, "same": same})
    # readers of symbol_cluster / the candidate cluster field
    readers = []
    for p in sorted((ROOT / "src").rglob("*.py")):
        if "dchk5" in p.parts:
            continue
        try:
            txt = p.read_text(encoding="utf-8")
        except OSError:
            continue
        for i, ln in enumerate(txt.splitlines(), 1):
            if re.search(r"symbol_cluster|\[\"cluster\"\]|\.cluster\b|CLUSTER\.get|CLUSTER\[", ln):
                readers.append(f"{p.relative_to(ROOT).as_posix()}:{i}: {ln.strip()[:140]}")
    rust = []
    for p in sorted((ROOT / "crates").rglob("*.rs")):
        try:
            txt = p.read_text(encoding="utf-8")
        except OSError:
            continue
        for i, ln in enumerate(txt.splitlines(), 1):
            if "symbol_cluster" in ln:
                rust.append(f"{p.relative_to(ROOT).as_posix()}:{i}: {ln.strip()[:140]}")
    # values in recorded candidates
    vals = Counter()
    for sd in C.session_dirs():
        c = C.read_json(sd / "candidates.json")
        for r in c or []:
            if isinstance(r, dict) and "symbol_cluster" in r:
                vals[f"{r['symbol']}:{r['symbol_cluster']}"] += 1
    return {"result": "mismatch" if diff else "match", "bug": False, "label_only": True, "symbols": len(CLUSTER), "labels_differ": diff,
            "rows": rows, "python_readers": readers, "rust_readers_symbol_cluster": rust, "recorded_symbol_cluster_values": dict(vals.most_common())}
