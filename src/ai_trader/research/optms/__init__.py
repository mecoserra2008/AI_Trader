"""Block OPTMS (research/hypotheses_pending/OPTMS.yaml, registered a83abe9): Deribit option market microstructure.

    common   paths, Black-76 helpers, the TCAL / VOLX half-spread models (vectorised), Newey-West, Holm
    prints   the one-pass per-day loop over data/research/deribit_ticks (read-only, one coin-day at a time)
    repro    D-OPTMS-0 reproductions and PIT checks
    stats    tests, verdicts, D-OPTMS-1 cost translation, H-OPTMS-2 (gated)
    f6       H-OPTMS-6 forward read on the deribit_rec recorder (frozen; collect / status / read)
    record   result rows

Derived files live in data/research/optms/ (git-ignored). Research / paper only.
"""
