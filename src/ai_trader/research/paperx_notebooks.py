"""Build and execute research/notebooks/paperx/01_paperx.ipynb from the saved PAPERX outputs (no recomputation).

    uv run python -m ai_trader.research.paperx_notebooks
"""

from __future__ import annotations

from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[3]
NB = ROOT / "research" / "notebooks" / "paperx" / "01_paperx.ipynb"

CELLS = [
    ("md", "# PAPERX: which papers survive for us, and three low/mid-frequency candidates\n\nReads `data/research/paperx/classifier.json`, `results.json` and `pnl_daily.parquet` (written by `paperx_classifier` and `paperx_study`). Report: `research/reports/paperx_2026-12-17.md`. Holdout = 2026-07-01..2026-12-16, read once."),
    ("code", "import json, pandas as pd, numpy as np\nfrom pathlib import Path\nB = Path('../../../data/research/paperx')\nK = json.loads((B/'classifier.json').read_text())\nR = json.loads((B/'results.json').read_text())\nP = pd.read_parquet(B/'pnl_daily.parquet')"),
    ("md", "## 1. Calibration on our own record (43 claims, blind feature codes)"),
    ("code", "c = K['calibration']\nprint('n', c['n'], 'survived', c['n_survived'], 'base rate', round(c['base_rate'], 2))\nfor tag in ('blind', 'paperx'):\n    b = c[tag]; print(tag, 'checklist AUC', round(b['checklist_auc'], 2), b['checklist_auc_ci'], 'logit LOO AUC', round(b['logit_loo_auc'], 2))\npd.DataFrame(c['blind']['univariate']).T"),
    ("code", "pd.DataFrame(c['blind']['survival_by_score']).T"),
    ("code", "pd.DataFrame(c['claims'])[['id', 'paper', 'claim', 'evidence', 'y', 'blind', 'paperx']]"),
    ("md", "## 2. Paper notes scored; low/mid-frequency strategy shortlist"),
    ("code", "pd.DataFrame([n for n in K['notes'] if n['kind'] == 'empirical']).sort_values(['checklist', 'p_logit'], ascending=False)"),
    ("md", "## 3. Phase 2: net P&L by segment"),
    ("code", "rows = []\nfor k, b in R['ts']['books'].items():\n    for s, v in b['net'].items(): rows.append({'book': 'TS ' + k, 'seg': s, **{x: v.get(x) for x in ('sharpe', 't', 'ann_ret', 'maxdd', 'n')}})\nfor k in ('net', 'net_2x', 'always_long'):\n    for s, v in R['tom']['strategy'][k].items(): rows.append({'book': 'TOM ' + k, 'seg': s, **{x: v.get(x) for x in ('sharpe', 't', 'ann_ret', 'maxdd', 'n')}})\nfor k in ('FP', 'NMV'):\n    for kk in ('net', 'net_2x'):\n        for s, v in R['bab'][k][kk].items(): rows.append({'book': f'BAB {k} {kk}', 'seg': s, **{x: v.get(x) for x in ('sharpe', 't', 'ann_ret', 'maxdd', 'n')}})\npd.DataFrame(rows).round(3)"),
    ("code", "ax = P[['TS_M_all', 'TS_M_longonly_rp']].fillna(0).cumsum().plot(figsize=(9, 3), title='PX-TS net (log units)'); ax.axvline(pd.Timestamp('2026-07-01'), color='k', lw=0.8)"),
    ("code", "ax = P[['BAB_FP', 'BAB_NMV']].dropna(how='all').fillna(0).cumsum().plot(figsize=(9, 3), title='PX-BAB net (log units)'); ax.axvline(pd.Timestamp('2026-07-01'), color='k', lw=0.8)"),
    ("code", "pd.DataFrame(R['tom']['nasdaqcom_by_period']).T[['n', 'b', 't']].assign(b_bp=lambda d: d.b * 1e4)"),
    ("code", "pd.DataFrame({k: {'in-sample': v['llm_in_sample'], 'holdout': v['clean_holdout']} for k, v in R['verdicts'].items()}).T"),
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
