"""META2: refresh of the META meta-study with the rows recorded since META's cutoff (block META2, registered 13dae1b).

The primary part is a forward test of META's own claims: META's frozen codebook, outcome rules and fitted M2 model
(scripts/meta_study.py, imported unchanged) are scored on the ids first tested after META's results commit 2c005f0.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.meta2.run      # -> data/research/meta2/
    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.meta2.record   # result rows + diary
"""
