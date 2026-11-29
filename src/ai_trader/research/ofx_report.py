"""OFX report tables: markdown fragments built from the result files (data/research/ofx/report_tables.md).

    uv run python -m ai_trader.research.ofx_report
"""

from __future__ import annotations

import json

import polars as pl

from ai_trader.research.ofx_data import OUT
from ai_trader.research.ofx_models import MOD


def _f(x, nd=3):
    if x is None:
        return "-"
    try:
        return f"{x:.{nd}f}"
    except (TypeError, ValueError):
        return str(x)


def type_table(names: dict[int, str] | None = None) -> str:
    desc = json.loads((OUT / "types" / "describe.json").read_text(encoding="utf-8"))
    names = names or {}
    h = ("| type | name | prints % FIT / HOLD | notional % FIT / HOLD | median $ | rel size (log10) | fills | multi-level | "
         "impact bp | react ms (<= 5 ms %) | same-side gap ms | round lot | liq ratio | refill | rel 60 s move from pre-trade price bp FIT (t) / HOLD (t) | rel 60 s taker markout from own VWAP bp FIT (t) / HOLD (t) | PART5 rel 60 s mid-to-mid bp FIT (t) / HOLD (t) |")
    lines = [h, "|" + "---|" * 17]
    for d in desc:
        t = d["type"]
        lines.append(
            f"| {t} | {names.get(t, '')} | {100 * d['count_share_fit']:.1f} / {100 * d['count_share_hold']:.1f} | "
            f"{100 * d['notional_share_fit']:.1f} / {100 * d['notional_share_hold']:.1f} | {d['median_notional_usd']:,.0f} | "
            f"{d['median_rel_not']:+.2f} | {d['median_fills']:.0f} | {100 * d['share_multi_level']:.0f}% | {d['median_impact_bp']:.2f} | "
            f"{d['median_react_ms']:,.0f} ({100 * d['share_react_le_5ms']:.0f}%) | {d['median_dt_same_ms']:,.0f} | {100 * d['share_round_lot']:.0f}% | "
            f"{d['liq_ratio']:.2f} | {100 * d['refill_rate']:.1f}% | {d['rel_mm60_FIT']:+.2f} ({d['rel_mm60_t_FIT']:+.1f}) / {d['rel_mm60_HOLD']:+.2f} ({d['rel_mm60_t_HOLD']:+.1f}) | {d['rel_mk60_FIT']:+.2f} ({d['rel_mk60_t_FIT']:+.1f}) / "
            f"{d['rel_mk60_HOLD']:+.2f} ({d['rel_mk60_t_HOLD']:+.1f}) | {d['rel_mid60_FIT']:+.2f} ({d['rel_mid60_t_FIT']:+.1f}) / "
            f"{d['rel_mid60_HOLD']:+.2f} ({d['rel_mid60_t_HOLD']:+.1f}) |")
    return "\n".join(lines)


def side_table(h: str, by: str, k: int, split: str = "HOLD", limit: int | None = None) -> str:
    t = pl.read_parquet(OUT / f"sides_{h}_{by}.parquet").filter(pl.col("split") == split)
    keycols = [c for c in ("symbol", "cell", "vol_state", "move") if c in t.columns]
    head = "| " + " | ".join(keycols) + " | buy frac | " + " | ".join(f"T{j} buy / sell (gap t)" for j in range(k)) + " |"
    lines = [head, "|" + "---|" * (len(keycols) + 1 + k)]
    rows = t.sort(keycols).to_dicts()
    for r in rows[:limit] if limit else rows:
        cells = [str(r[c]) for c in keycols] + [f"{r['buy_frac']:.3f}"]
        for j in range(k):
            gt = r.get(f"gap_t{j}")
            cells.append(f"{100 * r[f'buy_sh{j}']:.1f} / {100 * r[f'sell_sh{j}']:.1f} ({_f(gt, 1)})")
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def score_table(fam: str, h: str) -> str:
    r = json.loads((MOD / f"{fam}_{h}.json").read_text(encoding="utf-8"))
    lines = ["| model | FIT log | FIT RPS | FIT Brier | HOLD log | HOLD RPS | HOLD Brier |", "|---|---|---|---|---|---|---|"]
    for m in r["models"]["HOLD"]:
        if m.startswith("_"):
            continue
        a, b = r["models"]["FIT"].get(m, {}), r["models"]["HOLD"][m]
        lines.append(f"| {m} | {_f(a.get('log'), 4)} | {_f(a.get('rps'), 4)} | {_f(a.get('brier'), 4)} | {_f(b.get('log'), 4)} | "
                     f"{_f(b.get('rps'), 4)} | {_f(b.get('brier'), 4)} |")
    return "\n".join(lines)


def dm_table(fam: str, h: str, keys: list[str] | None = None) -> str:
    r = json.loads((MOD / f"{fam}_{h}.json").read_text(encoding="utf-8"))
    lines = ["| comparison | FIT mean d | FIT t | FIT p | HOLD mean d | HOLD t | HOLD p | HOLD MDE | HOLD rel |", "|---|---|---|---|---|---|---|---|---|"]
    for key in keys or list(r["dm"]["HOLD"]):
        a, b = r["dm"]["FIT"].get(key, {}), r["dm"]["HOLD"].get(key, {})
        lines.append(f"| {key} | {_f(a.get('mean_d'), 5)} | {_f(a.get('t'), 2)} | {_f(a.get('p_one'), 3)} | {_f(b.get('mean_d'), 5)} | "
                     f"{_f(b.get('t'), 2)} | {_f(b.get('p_one'), 3)} | {_f(b.get('mde'), 5)} | {_f(100 * b.get('rel_improvement', float('nan')), 2)}% |")
    return "\n".join(lines)


def reg_table(d: dict, title: str) -> str:
    lines = [f"**{title}**", "", "| model | FIT loss | FIT R2 oos | HOLD loss | HOLD R2 oos |", "|---|---|---|---|---|"]
    for m in d["models"]["HOLD"]:
        if m.startswith("_"):
            continue
        a, b = d["models"]["FIT"][m], d["models"]["HOLD"][m]
        lines.append(f"| {m} | {_f(a['loss'], 5)} | {_f(a.get('r2_oos'), 4)} | {_f(b['loss'], 5)} | {_f(b.get('r2_oos'), 4)} |")
    lines += ["", "| test | FIT mean d | FIT p | HOLD mean d | HOLD t | HOLD p | HOLD MDE |", "|---|---|---|---|---|---|---|"]
    for key in d["dm"]["HOLD"]:
        a, b = d["dm"]["FIT"][key], d["dm"]["HOLD"][key]
        lines.append(f"| {key} | {_f(a.get('mean_d'), 5)} | {_f(a.get('p_one'), 3)} | {_f(b.get('mean_d'), 5)} | {_f(b.get('t'), 2)} | "
                     f"{_f(b.get('p_one'), 3)} | {_f(b.get('mde'), 5)} |")
    return "\n".join(lines)


def build() -> str:
    k = int(json.loads((OUT / "types" / "select.json").read_text(encoding="utf-8"))["k"])
    parts = ["## Types", type_table()]
    for h in ("5m", "1h"):
        parts += [f"## Sides {h} all", side_table(h, "all", k, "FIT"), side_table(h, "all", k, "HOLD"),
                  f"## Sides {h} vol_move HOLD", side_table(h, "vol_move", k), f"## Sides {h} cell HOLD", side_table(h, "cell", k)]
    parts += ["## Sides 5m symbol HOLD", side_table("5m", "symbol", k)]
    for h in ("5m", "1h"):
        parts += [f"## Ordinal {h}", score_table("ordinal", h), dm_table("ordinal", h)]
        parts += [f"## State {h}", score_table("state", h), dm_table("state", h)]
        s = json.loads((MOD / f"state_{h}.json").read_text(encoding="utf-8"))
        parts += [reg_table(s["voljump"]["lnrv"], f"ln RV next {h}"), reg_table(s["voljump"]["jump"], f"jump next {h}")]
        a = json.loads((MOD / f"asym_{h}.json").read_text(encoding="utf-8"))
        parts += [reg_table(a["b2_z"], f"b2 z next {h}"), reg_table(a["b2_lnrv"], f"b2 ln RV next {h}")]
    txt = "\n\n".join(parts)
    (OUT / "report_tables.md").write_text(txt, encoding="utf-8")
    return txt


if __name__ == "__main__":
    build()
