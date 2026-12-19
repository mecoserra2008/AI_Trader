"""Build and execute research/notebooks/altwk/01_altwk.ipynb from the saved ALTWK outputs (no recomputation).

    uv run python -m ai_trader.research.altwk_notebooks
"""

from __future__ import annotations

from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[3]
NB = ROOT / "research" / "notebooks" / "altwk" / "01_altwk.ipynb"

CELLS = [
    ("md", "# ALTWK: weekend alt-perp skew by age / attention / FDV overhang / trend, and four scanned strategies\n\n"
           "Reads `data/research/altwk/{desc,strat}.json` and `trades_backtest.parquet` (written by `altwk_study`). Report: "
           "`research/reports/altwk_2026-12-18.md`. Registration: `research/hypotheses_pending/ALTWK.yaml`. Holdout = weekends "
           "2026-07-03..2026-12-11, read once. Supply data: CoinGecko public API (365 d of market caps, static supply snapshot)."),
    ("code", "import json, pandas as pd, numpy as np\nfrom pathlib import Path\nB = Path('../../../data/research/altwk')\n"
             "Dd = json.loads((B/'desc.json').read_text())\nSt = json.loads((B/'strat.json').read_text())\nT = pd.read_parquet(B/'trades_backtest.parquet')\n"
             "pd.DataFrame(Dd['coverage']).T"),
    ("md", "## 1. Registered tests H-ALTWK-1..9 (two-way clustered by weekend and token, one-sided)"),
    ("code", "rows = []\nfor seg, d in Dd['tests'].items():\n    for h, v in d.items(): rows.append({'seg': seg, 'hyp': h, **{k: v.get(k) for k in ('term', 'coef', 't', 'p_one', 'p_holm', 'n', 'n_win', 'n_tok')}})\n"
             "pd.DataFrame(rows).pivot(index='hyp', columns='seg', values=['coef', 't', 'p_one']).round(4)"),
    ("md", "## 2. Token-weekend outcome tables by age group, trend tercile and KPI quintiles"),
    ("code", "def tab(seg, by):\n    r = [x for x in Dd['tables'][seg] if x['by'] == by]\n"
             "    return pd.DataFrame([{**{k: x[k] for k in ('kind', 'bucket', 'n', 'rsk_mean', 'p_expl_up', 'p_expl_dn', 'p_up20', 'p_dn20', 'vr_mean')}, "
             "'rW_mean_bp': x['rW'].get('mean_bp'), 'rW_q01_bp': x['rW'].get('q01_bp'), 'rW_q99_bp': x['rW'].get('q99_bp'), 'rW_skew': x['rW'].get('skew')} for x in r]).sort_values(['kind', 'bucket']).round(3)\n"
             "tab('llm_in_sample', 'grp')"),
    ("code", "tab('clean_holdout', 'grp')"),
    ("code", "tab('llm_in_sample', 'terc')"),
    ("code", "tab('llm_in_sample', 'z_att')"),
    ("code", "tab('llm_in_sample', 'z_ovh')"),
    ("md", "## 2b. Structure of explosive moves: how much of the excursion is kept by Sunday 20:00 ET"),
    ("code", "pd.DataFrame(Dd['structure']).sort_values(['seg', 'kind', 'event', 'grp']).round(3)"),
    ("md", "## 3. Forward 15m / 1h / 4h log-return distributions on the 4h grid"),
    ("code", "pd.DataFrame([{'seg': r['seg'], 'kind': r['kind'], 'grp': r['grp'], **{f'{h}_{k}': r[h].get(k) for h in ('fr1', 'fr4', 'fr16') if h in r for k in ('n', 'mean_bp', 'sd_bp', 'skew', 'q01_bp', 'q99_bp', 'p_up5', 'p_dn5')}} for r in Dd['bars']['rows']]).sort_values(['seg', 'kind', 'grp']).round(3)"),
    ("md", "## 4. Strategies S1..S4 (net weekend P&L, $300 per name, fill at next 15m close)"),
    ("code", "pd.DataFrame([{'book': k, 'seg': s, **{x: v.get(x) for x in ('mean_usd', 'sharpe_ann', 't_nw1', 'p_one', 'maxdd_usd', 'trades_per_wk', 'gross_mean_usd', 'cost_mean_usd', 'fund_mean_usd')}} for k, b in St['books'].items() for s, v in b.items()]).round(3)"),
    ("code", "pd.DataFrame(St['dsr']).T[['sr_ann', 'sr0_ann', 'psr0', 'dsr', 'T', 'N']].round(3), St['pbo']"),
    ("code", "S5 = json.loads((B/'sens5m.json').read_text())\npd.DataFrame({k: v for k, v in S5.items() if isinstance(v, dict)}).T[['mean_usd', 't_nw1', 'trades_per_wk', 'gross_per_trade_bp', 'net_per_trade_bp']].round(2)"),
    ("code", "w = T.groupby(['book', 'wid']).net_usd.sum().unstack(0).fillna(0).sort_index()\nax = w.cumsum().plot(figsize=(9, 3), title='cumulative net USD per book'); ax.axvline(list(w.index).index('2026-07-03'), color='k', lw=0.8)"),
]


def build() -> Path:
    nb = nbf.v4.new_notebook()
    nb.cells = [nbf.v4.new_markdown_cell(s) if t == "md" else nbf.v4.new_code_cell(s) for t, s in CELLS]
    NB.parent.mkdir(parents=True, exist_ok=True)
    from nbclient import NotebookClient

    NotebookClient(nb, timeout=300, kernel_name="python3", resources={"metadata": {"path": str(NB.parent)}}).execute()
    nbf.write(nb, NB)
    return NB


if __name__ == "__main__":
    print(build())
