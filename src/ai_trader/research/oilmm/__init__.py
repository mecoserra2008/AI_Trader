"""OILMM (2026-12-10): WTI CFD vs Bybit CLUSDT basis / lead-lag, and a net-short-only CLUSDT market maker.

Modules: `recorder` (forward tick recorder: Bybit CLUSDT / BZUSDT book, trades, tickers and the CLUSDT / BZUSDT index
components, which carry Pyth's CME-derived WTI / Brent futures prices), `basis` (Part A statistics), `mmeval` (Part B
replay evaluation and scenarios). Report: research/reports/oilmm_2026-12-10.md. Hypotheses: H-OILMM-1..6.
"""
