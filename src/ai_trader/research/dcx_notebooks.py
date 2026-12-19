"""Build and execute research/notebooks/dcx/01_dcx.ipynb from the saved DCX outputs (no recomputation).

    uv run python -m ai_trader.research.dcx_notebooks
"""

from __future__ import annotations

from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[3]
NB = ROOT / "research" / "notebooks" / "dcx" / "01_dcx.ipynb"

CELLS = [
    ("md", "# DCX: the Market Precision Engine (DC + CUSUM + overshoot law, Type I / II) on real Bybit perps, T1 -> T5, 1m-4h\n\n"
           "Reads `data/research/dcx/eval/*.json` (written by `dcx_eval`, `dcx_xs`, `dcx_report`). Report: `research/reports/dcx_2026-12-19.md`. "
           "Registration: `research/hypotheses_pending/DCX.yaml`. Holdout = 2026-07-01..2026-12-18, read once. Engine: `crates/at-dcx` (port of the user's page)."),
    ("code", "import json, pandas as pd, numpy as np\nfrom pathlib import Path\nB = Path('../../../data/research/dcx/eval')\n"
             "Sm = json.loads((B/'summary.json').read_text())\n"
             "def ev(st, tf):\n    p = B/f'{st}_{tf}.json'\n    return json.loads(p.read_text()) if p.exists() else None\n"
             "TF = ['1m','5m','15m','1h','4h']\nG = {}\nfor tf in TF:\n    for st in ('T1','ALT'):\n        r = ev(st, tf)\n        if r:\n"
             "            for c, v in r['cells'].items(): G[(c, tf)] = v\nlen(G)"),
    ("md", "## 1. Overshoot law: nu / delta_eff by bucket, real vs sign-randomised null (kL 1.5)"),
    ("code", "rows = []\nfor (c, tf), v in G.items():\n    o = v['overshoot']\n    for seg in ('is','ho'):\n"
             "        r = {'cell': c, 'tf': tf, 'seg': seg}\n        for b in ('aligned','a2','a1','c','all'):\n"
             "            e = o['kl1.5'].get(f'{seg}_{b}', {}); r[f'nu_{b}'] = e.get('nu'); r[f'se_{b}'] = e.get('se')\n"
             "        r['nu_null_aligned'] = o['kl1.5_null'].get(f'{seg}_aligned', {}).get('nu')\n"
             "        r['nu_kl1_aligned'] = o['kl1.0'].get(f'{seg}_aligned', {}).get('nu'); r['nu_kl2_aligned'] = o['kl2.0'].get(f'{seg}_aligned', {}).get('nu')\n"
             "        r['skill_null'] = o['kl1.5'].get(f'{seg}_all', {}).get('skill_null'); r['skill_cf'] = o['kl1.5'].get(f'{seg}_all', {}).get('skill_cf')\n"
             "        rows.append(r)\npd.DataFrame(rows).sort_values(['seg','cell','tf']).round(3)"),
    ("md", "## 2. Registered pooled tests"),
    ("code", "pd.DataFrame({k: {kk: vv for kk, vv in v.items() if not isinstance(vv, dict)} for k, v in Sm.items() if isinstance(v, dict) and k not in ('H10',)}).T"),
    ("md", "## 3. Families by cell: K5 / CPCV / holdout Sharpe, PBO"),
    ("code", "rows = []\nfor (c, tf), v in G.items():\n    for f, x in v['families'].items():\n"
             "        rows.append({'cell': c, 'tf': tf, 'fam': f, 'K5': x['schemes']['K5']['sharpe'], 'K10': x['schemes']['K10']['sharpe'], 'CPCV_med': x['schemes']['CPCV']['median'],\n"
             "                     'WF_A180': x['schemes']['WF-A180/30']['sharpe'], 'WF_R180': x['schemes']['WF-R180/30']['sharpe'], 'PBO': x['pbo'],\n"
             "                     'HO': x['final_ho']['sharpe'], 'HO_trades': x['final_ho']['trades'], 'HO_maxdd': x['final_ho']['maxdd'], 'IS_cost_share': x['final_is'].get('cost_share_gross')})\n"
             "pd.DataFrame(rows).sort_values(['fam','cell','tf']).round(2)"),
    ("md", "## 4. Detection lags (bars from the ex-post DC_H extreme) and time on the wrong side"),
    ("code", "pd.DataFrame([{'cell': c, 'tf': tf, 'seg': s, **d} for (c, tf), v in G.items() for s, d in v['detection'].items()]).round(3)"),
    ("md", "## 5. E0 trade decomposition R = A - eps_e - eps_x (delta_L units), capture, MAE/MFE, triple barrier"),
    ("code", "pd.DataFrame([{'cell': c, 'tf': tf, 'book': k, **{kk: vv for kk, vv in d.items() if kk != 'reasons'}} for (c, tf), v in G.items() for k, d in v['decomp'].items()]).round(3)"),
    ("md", "## 6. Figures"),
    ("code", "from IPython.display import Image, display\nF = Path('../../figures/dcx')\nfor p in sorted(F.glob('*.png')): display(Image(filename=str(p)))"),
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
