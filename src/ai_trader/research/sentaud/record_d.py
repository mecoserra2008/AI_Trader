"""SENTAUD exact-check rows (block SENTAUD-D, registered 06fe4d8): one `pooled` row per D-id, verdict `inconclusive` as
the D-id placeholder (as DCHK9), plus one diary result entry. record() checks ids against origin's registry
(SENTAUD_REGISTRY, in memory). Appended bytes are captured under data/research/sentaud/append/.

    SENTAUD_REGISTRY=<origin hypotheses.yaml> PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.sentaud.record_d <registered>
"""

from __future__ import annotations

import sys

from . import common as C

IDS = ("D-SENT-1", "D-SENT-2", "D-SENT-4", "D-NEWS-1", "D-NEWS-2", "D-NEWS-3")


def _pct(x) -> str:
    return "n/a" if x is None else f"{100 * x:.1f} %"


def notes() -> dict[str, tuple[str, str | None, str, str]]:
    """id -> (result, fix_class, impact, note) built from the saved outputs."""
    s1, s2, s4 = C.load("D-SENT-1.json"), C.load("D-SENT-2.json"), C.load("D-SENT-4.json")
    n1, n2, n3 = C.load("D-NEWS-1.json"), C.load("D-NEWS-2.json"), C.load("D-NEWS-3.json")
    h, d = s1["how"], s1["hod"]
    out = {
        "D-SENT-1": ("descriptive", None, "sentiment card label only (no decision weight; H-SENT1 proposed); decides the baseline with AUD-SENT-CLOCK",
                     f"replay of the live label equals the printed label on {s1['replay_agree_rows']:,} / {s1['rows']:,} rows ({s1['snapshots']} snapshots); "
                     f"printed rising {h['rising']['n']}, falling {h['falling']['n']}; an hour-of-week baseline (same 6 h, 1-4 weeks back) changes "
                     f"{h['rising']['flip']} / {h['rising']['n']} rising ({_pct(h['rising']['flip_share'])}) and {h['falling']['flip']} / {h['falling']['n']} falling "
                     f"labels, all to flat, and creates {h['created_from_flat'].get('rising', 0)} rising / {h['created_from_flat'].get('falling', 0)} falling from flat; "
                     f"the hour-of-day companion (same 6 h, 1-7 days back) changes {d['rising']['flip']} / {d['rising']['n']} rising ({_pct(d['rising']['flip_share'])}) "
                     f"and {d['falling']['flip']} / {d['falling']['n']} falling; {s1['insufficient_how_rows']} rows insufficient (the 11-15 snapshots)"),
        "D-SENT-2": ("descriptive", "safe-to-fix-now", "sentiment card label only (no decision weight)",
                     f"{s2['rows']['le2']} / {s2['rows']['n']} printed rising rows ({_pct(s2['rows']['le2_share'])}) rest on <= 2 items in the 6 recent hours "
                     f"(1 item: {s2['rows']['n6_dist'].get('1', 0)}, 2: {s2['rows']['n6_dist'].get('2', 0)}); deduplicated events {s2['events']['le2']} / "
                     f"{s2['events']['n']} ({_pct(s2['events']['le2_share'])}); BTC {s2['rows']['by_group']['BTC']['le2']} / {s2['rows']['by_group']['BTC']['n']}, "
                     f"ETH {s2['rows']['by_group']['ETH']['le2']} / {s2['rows']['by_group']['ETH']['n']}, other tickers {s2['rows']['by_group']['other']['le2']} / "
                     f"{s2['rows']['by_group']['other']['n']}; {s2['tickers_with_rising']} tickers were ever rising. A minimum count (e.g. >= 3 items) removes most labels"),
        "D-SENT-4": ("descriptive", None, "challenge card N_net buckets (0-24 h by knowledge_ts); no live decision (N_net never fired, D-NEWS-2)",
                     f"forward docs (knowledge_ts >= 12-09) {s4['forward']['docs']:,}: knowledge_ts - source_ts median {s4['forward']['lat_knowledge_h']['q50']:.2f} h, "
                     f"p90 {s4['forward']['lat_knowledge_h']['q90']:.1f} h, > 6 h {_pct(s4['forward']['share_gt6h'])}, > 24 h {_pct(s4['forward']['share_gt24h'])}; "
                     f"all {s4['all']['docs']:,} docs median {s4['all']['lat_knowledge_h']['q50']:.2f} h, p90 {s4['all']['lat_knowledge_h']['q90']:.1f} h; "
                     f"desk RSS docs median {s4['by_source_kind']['desk']['lat_knowledge_h']['q50']:.2f} h; extracted_ts - source_ts forward median "
                     f"{s4['forward']['lat_extracted_h']['q50']:.2f} h; in replayed cards {_pct(n2['mean_share_source_older_24h'])} of 0-24 h bucket weight "
                     f"(mean) is news published > 24 h earlier; tuples end {s4['knowledge_ts_range'][1][:16]} (extraction stopped 12-21)"),
        "D-NEWS-1": (n1["result"], "safe-to-fix-now", "news card display (collector line); no decision uses it",
                     f"bug (display): stale flagged on {n1['stale']} / {n1['snapshots']} archived news cards; {n1['stale_alive']} of them ({_pct(n1['rate'])}) had "
                     f"last_collect within 20 min (the collector was polling), {n1['stale_polled_ok_logged']} a logged pass with >= 1 feed OK in the 45 min; "
                     f"{n1['stale_not_alive']} were real stops; minutes since the last new item when stale but polling: median "
                     f"{n1['minutes_since_item_when_stale_alive']['q50']:.0f}, p90 {n1['minutes_since_item_when_stale_alive']['q90']:.0f}. Fix: stale from "
                     f"last_collect (poll success), not item arrival"),
        "D-NEWS-2": (n2["result"], None, "challenge card N_net point (H-CH3D-1 verdict input): no point changes today",
                     f"no N_net point changes without the macro scope-only tuples (0 / {n2['n_net_points_evaluated']} evaluated; printed N_net fired on "
                     f"{n2['printed_n_net_fired']} / {n2['printed_n_net_points']} cards, the -0.25 x side threshold is never crossed). Weight share of the 0-24 h "
                     f"bucket from macro-scope tuples naming neither the asset nor its drivers: median {_pct(n2['weight_share_macro_scope_only']['q50'])}, p90 "
                     f"{_pct(n2['weight_share_macro_scope_only']['q90'])}, max {_pct(n2['weight_share_macro_scope_only']['max'])} ({n2['cards_with_0_24h_tuples']} "
                     f"cards); all scope-only tuples median {_pct(n2['weight_share_scope_only']['q50'])}. Replay as registered equals the printed n / net on "
                     f"{n2['replay_agree']} / {n2['cards']} cards; with tuples extracted by the card's as_of {_pct(n2['pit_sensitivity']['replay_agreement'])} "
                     f"(knowledge_ts <= as_of admits tuples extracted later: a replay hazard, not a live one); same 0 flips"),
        "D-NEWS-3": (n3["result"], "safe-to-fix-now", "news card display (options OI USD); no decision uses it",
                     f"bug (display): the printed underlying differs from each expiry's own underlying by median {n3['abs_err_bp']['q50']:.1f} bp, p90 "
                     f"{n3['abs_err_bp']['q90']:.1f}, max {n3['abs_err_bp']['max']:.1f} bp over {n3['snapshot_expiries']:,} snapshot-expiries "
                     f"({n3['snapshots_matched']} snapshots 12-25..12-28, BTC and ETH); {_pct(n3['share_gt10bp'])} above 10 bp; the printed oi_coins equal the "
                     f"recorder's per-expiry OI (median relative difference {n3['oi_coins_vs_fwd_rel']['q50']:.0e}). Fix: per-expiry underlying_price"),
    }
    return out


def record(registered: str) -> list[dict]:
    C.registry_patch()
    rows = []
    for hid, (res, fix, impact, note) in notes().items():
        r = C.load(f"{hid}.json")
        m = {"registered": registered, "result": res, "bug": bool(r.get("bug", False)), "premise": "confirmed", "fix_class": fix,
             "impact": impact, "rate": r.get("rate"), "descriptive": True}
        if hid == "D-SENT-1":
            m.update({"replay_agreement": r["replay_agreement"], "how": r["how"], "hod": r["hod"]})
        elif hid == "D-SENT-2":
            m.update({"rows": r["rows"], "events": r["events"]})
        elif hid == "D-SENT-4":
            m.update({"forward": r["forward"], "all": r["all"]})
        elif hid == "D-NEWS-1":
            m.update({k: r[k] for k in ("snapshots", "stale", "stale_alive", "stale_polled_ok_logged", "stale_not_alive")})
        elif hid == "D-NEWS-2":
            m.update({k: r[k] for k in ("cards", "replay_agreement", "n_net_points_evaluated", "n_net_points_changed", "printed_n_net_fired",
                                        "weight_share_macro_scope_only", "weight_share_scope_only", "mean_share_source_older_24h")})
            m["pit_sensitivity"] = {k: r["pit_sensitivity"][k] for k in ("replay_agreement", "n_net_points_changed", "weight_share_macro_scope_only")}
        elif hid == "D-NEWS-3":
            m.update({k: r[k] for k in ("snapshot_expiries", "abs_err_bp", "share_gt10bp")})
        rows.append(C.record(hid, "pooled", "inconclusive", m, note=(note if res in ("descriptive", "match") else note), data=f"data/research/sentaud/{hid}.json"))
    return rows


if __name__ == "__main__":
    for row in record(sys.argv[1]):
        print(row["id"], row["metrics"]["result"], row["metrics"]["rate"])
