"""Hand codes for the 2026-12-29 sample (written after reading the reports, so every table built on them is
descriptive). One row per tested hypothesis id: programme, claim type, claim kind, note.

TYPES
  measure   measurement or forecast (no position is taken)
  monetise  a stand-alone trade or execution rule judged by net P&L
  book      a use inside Book v1c or one of its sleeves (overlay, cap, capacity)
  forward   registered today, verdict on future data (no row yet)

KINDS (what the claim asserts)
  incremental   an outside variable or state improves the forecast of Y beyond Y's own history / the incumbent model
  own_history   Y forecast from its own past or a pooled structural prior (HAR vs DCC, age priors, duration)
  event         a conditional effect after an event or flow state on a near-martingale target (direction, OI, payer)
  geometry      levels / candle patterns
  xs_char       a cross-sectional characteristic predicts relative returns
  trait         a persistent per-asset property (tail rate, residual, asymmetry)
  mechanical    a mechanical microstructure measurement (markouts, basis reversion, depth, traded cost, proxy check)
  replication   a prior strict survivor re-tested on a new universe
  lead_retest   a post hoc lead re-tested on new assets or dates
  audit         a check of a number the desk actually uses
  trade / overlay / capacity / execution   monetisation and book kinds
"""

from __future__ import annotations

# id: (programme, type, kind, note)
CODES: dict[str, tuple[str, str, str, str]] = {
    # SURF: option-implied density vs log-HAR-t
    "H-SURF-1": ("SURF", "measure", "incremental", "RND vs HAR-t, 7d log score"),
    "H-SURF-1a": ("SURF", "measure", "incremental", "1d arm"),
    "H-SURF-1b": ("SURF", "measure", "incremental", "CRPS"),
    "H-SURF-1c": ("SURF", "measure", "incremental", "BTC alone"),
    "H-SURF-1d": ("SURF", "measure", "incremental", "ETH alone"),
    "H-SURF-1e": ("SURF", "measure", "incremental", "tail quantile loss"),
    "H-SURF-1g": ("SURF", "measure", "incremental", "touch Brier"),
    "H-SURF-2": ("SURF", "measure", "incremental", "term slope beyond HAR + IV30"),
    "H-SURF-3": ("SURF", "measure", "incremental", "RR25 -> downside share (wrong sign)"),
    # COTRISK
    "H-COTR-1": ("COTRISK", "measure", "incremental", "COT crowding -> semivariance beyond HAR-RS; IS only"),
    "H-COTR-1a": ("COTRISK", "measure", "incremental", "asymmetry; HO only"),
    "H-COTR-1o": ("COTRISK", "measure", "incremental", "out-of-sample QLIKE"),
    "H-COTR-1-EN": ("COTRISK", "measure", "incremental", "class read"),
    "H-COTR-1-ME": ("COTRISK", "measure", "incremental", "class read"),
    "H-COTR-1-GR": ("COTRISK", "measure", "incremental", "class read"),
    "H-COTR-1-SL": ("COTRISK", "measure", "incremental", "class read"),
    "H-COTR-1-EQ": ("COTRISK", "measure", "incremental", "class read"),
    "H-COTR-1-RT": ("COTRISK", "measure", "incremental", "class read"),
    "H-COTR-1-CU": ("COTRISK", "measure", "incremental", "class read; IS only"),
    "H-COTR-2": ("COTRISK", "measure", "incremental", "trend stretch -> left skew; IS t -8.85, HO flat"),
    "H-COTR-3": ("COTRISK", "measure", "event", "aligned crowding -> adverse-move hazard"),
    "H-COTR-4": ("COTRISK", "measure", "incremental", "positioning PC1 -> bad-week AUC"),
    "H-COTR-5": ("COTRISK", "book", "overlay", "crowding cap inside v1c; IS contradicts"),
    "H-COTR-5s": ("COTRISK", "book", "overlay", "crowding cap, futures sleeve alone; tail route"),
    # CORR
    "H-CORR-1": ("CORR", "measure", "own_history", "HAR on Fisher-z (+X) vs EWMA/DCC; gain is long memory"),
    "H-CORR-1b": ("CORR", "measure", "own_history", "own-lag HAR vs EWMA/DCC"),
    "H-CORR-1c": ("CORR", "measure", "incremental", "conditioners beyond HAR-z"),
    "H-CORR-2": ("CORR", "measure", "incremental", "dispersion conditioners beyond HAR"),
    "H-CORR-4": ("CORR", "measure", "incremental", "macro shift of the sleeve DCC; IS contradicts"),
    "H-CORR-6": ("CORR", "book", "overlay", "crypto-cluster correlation cap in v1c"),
    # POSFAC
    "H-POS-1": ("POSFAC", "measure", "incremental", "cross-venue positioning factor beyond FUNDR-F1"),
    "H-POS-1b": ("POSFAC", "measure", "incremental", "24h arm"),
    "H-POS-1P": ("POSFAC", "measure", "incremental", "PCA factor"),
    "H-POS-1L": ("POSFAC", "measure", "incremental", "majors' factor on alts"),
    "H-POS-2": ("POSFAC", "measure", "incremental", "crowding -> 7d RV beyond HAR + DVOL"),
    "H-POS-3": ("POSFAC", "measure", "incremental", "Binance taker imbalance; HO only"),
    "H-POS-4": ("POSFAC", "measure", "incremental", "dRR25 leads funding"),
    "H-POS-5": ("POSFAC", "measure", "incremental", "premium nowcast of the next print"),
    # XMACRO
    **{h: ("XMACRO", "measure", "incremental", note) for h, note in {
        "H-XMAC-1": "crypto weekend RV -> Monday ES+NQ variance; IS only",
        "H-XMAC-1s": "slope form", "H-XMAC-1r": "+ abs return", "H-XMAC-1ES": "ES", "H-XMAC-1NQ": "NQ",
        "H-XMAC-1YM": "YM", "H-XMAC-1RTY": "RTY", "H-XMAC-2": "dNFCI -> futures vol", "H-XMAC-3": "US-close dVIX -> crypto vol",
        "H-XMAC-3e": "+ ES GK", "H-XMAC-4": "VIX term slope -> crypto vol", "H-XMAC-4d": "DM form",
        "H-XMAC-6": "dNFCI -> crypto vol", "H-XMAC-7": "GDELT GRI -> CL/GC vol"}.items()},
    # XSPIT
    "H-LIQ-1": ("XSPIT", "measure", "mechanical", "Abdi-Ranaldo 1h vs measured quoted spread (proxy check)"),
    "H-LIQ-1a": ("XSPIT", "measure", "mechanical", "same vs effective spread"),
    "H-XSP-1": ("XSPIT", "measure", "xs_char", "leverage build-up"),
    "H-XSP-2": ("XSPIT", "measure", "xs_char", "Amihud"),
    "H-XSP-3": ("XSPIT", "measure", "xs_char", "taker chase (opposite sign seen)"),
    "H-XSP-4": ("XSPIT", "measure", "xs_char", "MAX"),
    "H-XSP-5": ("XSPIT", "measure", "xs_char", "skew"),
    "H-XSP-0": ("XSPIT", "measure", "xs_char", "union of the five"),
    "H-PAN3": ("XSPIT", "measure", "xs_char", "within-sector funding crowding"),
    "H-XSP-7": ("XSPIT", "monetise", "trade", "composite L/S book net of cost and funding"),
    # LIQPIT
    "H-LIQ-3": ("LIQPIT", "measure", "incremental", "RV / turnover / funding clock beyond HAR-spread"),
    "H-LIQ-3a": ("LIQPIT", "measure", "incremental", "+ |taker imbalance|"),
    "H-LIQ-4": ("LIQPIT", "measure", "mechanical", "bar-close crowding: shortfall"),
    "H-LIQ-4f": ("LIQPIT", "measure", "mechanical", "bar-close crowding: flow"),
    "H-LIQ-5": ("LIQPIT", "measure", "incremental", "spread commonality -> market vol"),
    "H-AS2": ("LIQPIT", "measure", "mechanical", "moves after liquidity withdrawal"),
    "H-F2": ("LIQPIT", "measure", "incremental", "depth beyond the touch adds to L1 + OFI"),
    # LEADS-1
    "H-LEADS1-TS1": ("LEADS-1", "measure", "lead_retest", "COTR-2 stretch -> skew on 21 crypto alts"),
    # UNTESTED-1
    "H-F3": ("UNTESTED-1", "measure", "event", "spot-perp flow divergence -> perp"),
    "H-F1": ("UNTESTED-1", "measure", "mechanical", "L1 OFI contemporaneous and 5-min prediction"),
    "H-F4": ("UNTESTED-1", "measure", "mechanical", "weekend flow regimes"),
    "H-S3": ("UNTESTED-1", "measure", "event", "calm-cell shocks continue (R-PX-1's test); contradicts"),
    "H-VC7": ("UNTESTED-1", "measure", "geometry", "first 1-sigma move after a vector candle"),
    "H-PAN6": ("UNTESTED-1", "measure", "event", "BTC leads alt sectors"),
    "H-AN1": ("UNTESTED-1", "measure", "own_history", "analog days vs HAR for BTC vol"),
    "H-AN2": ("UNTESTED-1", "measure", "event", "analog days -> sign of next-week BTC return"),
    # UNTESTED-2
    "H-FPT-8": ("UNTESTED-2", "measure", "event", "up-first share after R9"),
    "H-FPT-10": ("UNTESTED-2", "measure", "geometry", "level groups' touch rates vs distance"),
    "H-AS1": ("UNTESTED-2", "measure", "mechanical", "3 s markout after |OFI z| >= 2"),
    "H-RV4": ("UNTESTED-2", "measure", "mechanical", "perp-spot basis spikes revert within the hour"),
    "H-F5": ("UNTESTED-2", "monetise", "execution", "OBI/OFI-timed passive entries vs posting at once"),
    # LIFE
    "H-LIFE-1": ("LIFE", "measure", "incremental", "liquidity / cross-venue / life-cycle features beyond turnover"),
    "H-LIFE-5": ("LIFE", "measure", "own_history", "pooled listing-age vol prior"),
    "H-LIFE-2A": ("LIFE", "measure", "incremental", "OKX/KuCoin notice -> Bybit hazard"),
    "H-LIFE-2B": ("LIFE", "measure", "incremental", "Bybit spot notice -> perp hazard"),
    "H-LIFE-8": ("LIFE", "measure", "incremental", "day-30 trajectory beyond day-30 level"),
    "H-LIFE-10": ("LIFE", "measure", "event", "new-listing funding discount (payer)"),
    "H-LIFE-9": ("LIFE", "measure", "own_history", "age-conditioned beta prior"),
    "H-LIFE-6": ("LIFE", "measure", "mechanical", "liquidity after a delisting notice (window premise wrong)"),
    # OPTMS
    "H-OPTMS-1": ("OPTMS", "measure", "mechanical", "taker cost vs the quote model, against the mark (flag fired)"),
    "H-OPTMS-7": ("OPTMS", "measure", "mechanical", "mark bias in OTM put wings"),
    "H-OPTMS-5": ("OPTMS", "measure", "mechanical", "liquidation-print concession"),
    "H-OPTMS-2": ("OPTMS", "monetise", "trade", "weekly short straddle re-costed, net of T-bill"),
    # SCALE
    "H-SCALE-1": ("SCALE", "measure", "mechanical", "depth from turnover and RV, Nov -> Dec"),
    "H-SCALE-2": ("SCALE", "book", "capacity", "v1c crypto sleeve Sharpe kept at USD 1M per trade"),
    "H-SCALE-4": ("SCALE", "measure", "trait", "spread-model residual persistent per coin"),
    "H-SCALE-5": ("SCALE", "measure", "mechanical", "depth in stress hours below the model"),
    # TAILX
    "H-TAILX-1": ("TAILX", "measure", "trait", "per-coin 1h 4-sigma exceedance rate"),
    "H-TAILX-3": ("TAILX", "measure", "trait", "BTC co-exceedance share; joint tails beyond the copula"),
    "H-TAILX-4": ("TAILX", "measure", "trait", "per-coin tail asymmetry"),
    # FCAP
    "H-FCAP-1": ("FCAP", "measure", "incremental", "flow / price / age beyond own funding for onsets"),
    "H-FCAP-2": ("FCAP", "measure", "replication", "FUNDR-F1 on 655 new perps"),
    "H-FCAP-3": ("FCAP", "measure", "own_history", "duration dependence of extreme episodes"),
    # FIX
    "H-FIX-1": ("FIX", "measure", "mechanical", "payment vs the fixed-interval estimate (ideation's comparator)"),
    "H-FIX-5": ("FIX", "measure", "audit", "payment vs the desk's actual run-rate"),
    "H-FIX-2": ("FIX", "measure", "event", "OI falls after a switch"),
    "H-FIX-3": ("FIX", "measure", "event", "price moves against the payer"),
}

# Tested today but left out of every denominator, with the reason.
EXCLUDED: dict[str, str] = {
    "H-ED-1": "late recording: computed 2026-12-09, recorded today (pooled exploratory row)",
    "H-ED-2": "late recording: computed 2026-12-09, recorded today (pooled exploratory row)",
    "H-ED-3": "late recording: computed 2026-12-09, recorded today (pooled exploratory row)",
    "H-ED-4": "late recording: computed 2026-12-09, recorded today (pooled exploratory row)",
    "H-XSP-B": "gated book step, not run (gate closed)",
    "H-LIFE-4": "gated monetisation, not run (gate closed)",
    "H-FIX-4": "gated monetisation, not run (gate closed); its rows carry tier3a: true",
    "H-LEADS1-VI1": "in-sample-only id by design; its holdout is the later read H-LEADS1-VI1L",
}

# Post-cutoff flow data with an internal Part A / Part B date split (no llm_in_sample segment).
CLEAN_SPLIT = {"H-LIQ-1", "H-LIQ-1a", "H-F3", "H-F1", "H-F4", "H-LIQ-3", "H-LIQ-3a", "H-LIQ-4", "H-LIQ-4f", "H-LIQ-5",
               "H-AS2", "H-F2", "H-AS1", "H-RV4", "H-F5", "H-SCALE-1", "H-SCALE-4", "H-SCALE-5"}
# Forward-only reads from 2026-11-08 with one clean_holdout segment and no internal split.
CLEAN_FWD = {"H-S3", "H-VC7"}

# Strict survivors by the rule whose evidence the record itself removes (one reason each).
AUDIT: dict[str, str] = {
    "H-OPTMS-1": "its registered flag fired: Deribit's mark is not the book mid; against the real mid takers pay the "
                 "full half-spread (0.96-1.00x), so the 'cheap fills' are a selected sample",
    "H-COTR-5s": "a sleeve-level cut that acts as a ~6 % vol cut; the registered book version H-COTR-5 contradicts "
                 "in-sample (dSR -0.057) and the tail-route placebo measures the cut's size as much as its timing",
}

# Priors set by META2 rule 10 when old registered ids were operationalised today (block comments of the pending yamls).
# The registry 'prior' field of these ids still holds the November value.
OP_PRIORS: dict[str, tuple[float, str]] = {
    "H-ED-4": (0.151, "UNTESTED1.yaml"), "H-ED-1": (0.100, "UNTESTED1.yaml"), "H-F4": (0.087, "UNTESTED1.yaml"),
    "H-AN1": (0.083, "UNTESTED1.yaml"), "H-ED-3": (0.067, "UNTESTED1.yaml"), "H-ED-2": (0.050, "UNTESTED1.yaml"),
    "H-S3": (0.049, "UNTESTED1.yaml"), "H-VC7": (0.049, "UNTESTED1.yaml"), "H-F1": (0.047, "UNTESTED1.yaml"),
    "H-F3": (0.047, "UNTESTED1.yaml"), "H-PAN6": (0.047, "UNTESTED1.yaml"), "H-AN2": (0.033, "UNTESTED1.yaml"),
    "H-FPT-8": (0.047, "UNTESTED2.yaml"), "H-FPT-10": (0.047, "UNTESTED2.yaml"),
    "H-F5": (0.108, "UNTESTED2b.yaml"), "H-AS1": (0.087, "UNTESTED2b.yaml"), "H-RV4": (0.200, "UNTESTED2b.yaml"),
    # no META2-rule prior was written for these three; imputed here by rule 10 = min(registered / 3, cell rate)
    "H-F2": (0.049, "imputed: min(0.40/3, direction standalone 0.049)"),
    "H-AS2": (0.087, "imputed: min(0.55/3, cost/execution 0.087)"),
    "H-PAN3": (0.100, "imputed: min(0.30/3, relative value standalone 0.156)"),
}

# Forward registrations of the day (ids registered today whose verdict is a later read).
FORWARD: dict[str, str] = {
    "H-COTR-1L": "COTRISK", "H-XMAC-1L": "XMACRO", "H-LEADS1-VI1L": "LEADS-1", "H-LEADS1-RTYL": "LEADS-1",
    "H-LEADS1-SP1L": "LEADS-1", "H-LEADS1-TK1L": "LEADS-1", "H-LIFE-1L": "LIFE", "H-FWDREG-S3R": "FWDREG",
    "H-FWDREG-OFI5": "FWDREG", "H-FWDREG-F3B": "FWDREG", "H-OPTMS-6": "OPTMS", "H-FIX-1L": "FIX",
    "H-DCAL-1": "DESKCAL", "H-DCAL-2": "DESKCAL", "H-DCAL-3": "DESKCAL", "H-DCAL-4": "DESKCAL",
    "H-PROC-1": "PROC", "H-PROC-2": "PROC", "H-PROC-3": "PROC", "H-PROC-4": "PROC",
    "H-L2-R9F": "LEADS-2", "H-L2-XVD": "LEADS-2",
}

# Registered today, historical, not yet run (LEADS-2 light; results may land after the PROC stamp).
PENDING = {"D-LEADS2-0", "H-L2-R9T", "H-L2-AGE-RV", "H-L2-AGE-B", "H-L2-XVS"}
