# On the performance of volatility-managed portfolios (Cederburg, O'Doherty, Wang & Yan, JFE 2020)

- **Citation:** Scott Cederburg, Michael S. O'Doherty, Feifei Wang, Xuemin (Sterling) Yan (2020). *Journal of Financial Economics* 138(1), 95-117, doi 10.1016/j.jfineco.2020.04.015.
- **Verified:** abstract via RePEc and the authors' PDF listing, 2026-12-17.
- **Topic:** replication failure of Moreira-Muir (2017); meta-evidence for the PAPERX `decay` feature.

## Key results (abstract)
- Across **103 equity strategies**, volatility-managed portfolios do not systematically outperform their unmanaged versions.
- The spanning-regression strategies cannot be implemented in real time; reasonable out-of-sample versions earn **lower** certainty-equivalent returns and Sharpe ratios than the unmanaged portfolios.
- The failure comes from **structural instability** of the spanning regressions.

## How we use it here
Independent confirmation of our R-SIG-1 / H-VB1 null (variance-managed exposure does not beat fixed risk). In the PAPERX classifier, Moreira-Muir carries `decay = 1` because of this paper.

## Evidence quality
**Strong** (JFE, 103 strategies, real-time design).
