"""META: a meta-study of our own research record (block META, H-META-1..9, registered 884953b before any statistic).

Which traits did the hypotheses that survived share, versus those that failed? Codes every tested hypothesis in
research/hypotheses.yaml with deterministic regex rules (plus a logged manual pass run blind to outcomes), resolves the
outcome from research/hypotheses_results.jsonl, and estimates survival rates (Wilson CIs) and L2 logistic models with a
family-cluster bootstrap.

    .venv/Scripts/python.exe scripts/meta_study.py codes      # blind pass: codes only, no outcomes
    .venv/Scripts/python.exe scripts/meta_study.py analyze    # join outcomes, all statistics -> data/research/meta/
"""

from __future__ import annotations

import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
REG = ROOT / "research" / "hypotheses.yaml"
RES = ROOT / "research" / "hypotheses_results.jsonl"
OUT = ROOT / "data" / "research" / "meta"
CODES_CSV = ROOT / "research" / "reports" / "meta_2026-12-26_codes.csv"
SEED = 20261226
B_BOOT = 2000

# ----------------------------------------------------------------------------------------------------------------------
# Registry text
# ----------------------------------------------------------------------------------------------------------------------


def load_registry() -> tuple[dict, dict[str, str], list[str]]:
    """Registry dict, the block comment run preceding each id (used for SOURCE only), and registry order."""
    text = REG.read_text(encoding="utf-8")
    reg = yaml.safe_load(text)["hypotheses"]
    block: dict[str, str] = {}
    cur: list[str] = []
    last_comment: list[str] = []
    in_run = False
    for line in text.splitlines():
        s = line.strip()
        if s.startswith("#"):
            if not in_run:
                cur = []
                in_run = True
            cur.append(s.lstrip("#").strip())
            continue
        if in_run:
            last_comment = cur
            in_run = False
        m = re.match(r"^  (H-[^:\s]+):\s*$", line)
        if m:
            block[m.group(1)] = " ".join(last_comment)
    return reg, block, list(reg.keys())


def cluster_of(family: str) -> str:
    """Registered rule: first token before '-' or '_', upper case."""
    return re.split(r"[-_]", str(family))[0].upper()


# ----------------------------------------------------------------------------------------------------------------------
# Codebook rules (each rule has an id; the hits are logged per hypothesis)
# ----------------------------------------------------------------------------------------------------------------------

I = re.IGNORECASE

DIAG_FAMILIES = {"audit", "data_quality", "simulation", "microstructure_dist", "participants", "dependence", "jumps",
                 "distribution", "ofx_types", "xg_usdc", "gx_settle", "eq_track", "MACROSP_S", "MACROSP_calib",
                 "WKMMQ_calib", "DCX_D", "FUNDX_MACRO_D", "tf_audit", "tf_pbo", "opx_mark", "opx_stop", "opx_vol",
                 "TCAL", "lq2_calibration", "lq2_validation", "ws10_infoshare", "ws10_spread", "hypothesis_mining",
                 "pnl_attribution", "ml_interpretability", "nnx_mi", "nne_mi", "wmn_detector", "RGM_P", "audit_refine"}
RX_DIAG = re.compile(
    r"\bDESCRIPTIVE\b|\bdescriptive\b|assumption (check|card|fix)|diagnostic|data validity|sanity|\breproduc|"
    r"recovers a known DGP|stylised facts|\bscorecard\b|\baudit\b|claim check|model trust|\bis calibrated|"
    r"\bare calibrated|intervals .* calibrated|\bcover(s|age)\b.*nominal|holds? nominal coverage|PBO|not overfit|"
    r"\bfit(s)? best|power[- ]law tail|tail index|is not exponential|not a pure diffusion|co-jumps|spatially clustered|"
    r"\bis stationary|\bare stationary|stationary (around|within)|co-occur|scale invarian|regime is identified|"
    r"is the .* average|tracks? .* (imbalance|index)|labels are stable|split into k|types differ|"
    r"(rankings?|ordering|structure|shape|profile|loadings?) .*(is |are )?stable|persist(s|ent)? (across|beyond)|"
    r"early stopping|restarts matter|data quality|point-in-time violation|bar was written|"
    r"encode(s)? .* (selectively|causally)|align with|interpretable features|named concepts|"
    r"\bsurvives? (Benjamini|BY|BH)|effect-claim supports|only (a |one )?(check|diagnostic)", I)
RX_NULL = re.compile(
    r"\b(do|does|did|will|would) not\b|\bdon't\b|\bdoesn't\b|\bno (edge|effect|leverage|drift|direction|skill|"
    r"asymmetry|lead|gain|information|residual|economically|textbook|tradable|monday)|\(null\)|\bnull\)|expected null|"
    r"non-superiority|non-inferior|\bnothing\b|\bare not special|\bis not special|\bnot beat|"
    r"\bwithout loss\b|as well as the dense|\bat most a tie|\bfail(s)?\b to|\bno better\b|"
    r"\bis negligible|\bnegligible part|\bcan replace\b|\bis invalid\b|\bnot (more|better|higher|larger)", I)
RX_EFFECT = re.compile(
    r"\bearn|\bnet (return|P&L|R\b|R per|Sharpe|positive|> 0|spread|carry)|positive net|profitab|\bbeats?\b|"
    r"better than|\bimprov|\braises?\b|\blowers?\b|\bcuts?\b|\breduc|\bpredict|\bforecast|outperform|\bpays?\b|"
    r"\badds?\b|\bskill\b|\bcontinu|\brevert|mean[- ]revert|reversal|\bleads?\b|\bfill(s)? more|costs? less|\bfade|"
    r"\bfollows?\b|\bexceed|\bovershoot|\bmore often than|\bhigher\b|\blarger\b|\bbelow\b|\babove\b|\blower\b|"
    r"\bless\b|\bmore\b|\battract|\bhold more|\bhold less|\bselect better|\bharvest|\bpremium|\bdiffer|"
    r"> 0|\bpositive\b|neighbourhood|stays? positive|\bpasses\b|discovery|\bbounce|\bdrift\b|"
    r"carr(y|ies) (information|excess|worse)|\bfalls?\b|\brises?\b|underperform|selector|persists? into|"
    r"\bbeyond\b|\bexcess\b|tradeable|tradable|\bprimary\b|\bworse\b|\bnet of costs|marginal contribution", I)

RX_COST = re.compile(
    r"\bfill(s|ed|ing)?\b|\bmaker\b|taker order|\blimit (order|entr)|\bpegged|slippage|\bexecution\b|\bqueue|"
    r"\blatency|markout|adverse selection|costs? less|cost per|round trip cost|price impact|own price impact|"
    r"\bimpact\b|half-spread|quoted spread|realized spread|stop fills|\bfees?\b(?! and funding)|"
    r"market[- ]making|\bquot(e|es|ing|er|ers)\b|\bMM\b|\bladder|passive quot|spread capture|\bmaker-maker|"
    r"\blegging|hedge frequency|maker hedge|maker perp hedge", I)
RX_MM = re.compile(r"market[- ]making|\bquot(e|es|ing|er|ers)\b|\bMM\b|\bladder|grid G\*|passive quot|book D\b|"
                   r"\bG\*|\bgrid (trading|book|quoter)|Bollinger grid|session-open grid|downside grid|dynamic grid|"
                   r"make the|net-short-only|R\*", I)
RX_NET_OF = re.compile(r"net of (\w+ ){0,3}(costs|fees)|after (\w+ ){0,3}(fees|costs)|(by )?more than (\w+ ){0,2}(costs|fees)|"
                       r"beyond (all[- ]taker |all |the )?(costs|fees)|at (maker|taker)[\w/ -]{0,12} costs?|(maker|taker) costs", I)
# blind pass 2026-12-26: a cost / execution claim must be ABOUT execution (the word 'fill' or 'execution' alone was too loose)
RX_COST_CLAIM = re.compile(
    r"costs? less|cheaper|cost per|markout|adverse selection|toxic|slippage|\bimpact\b|\bqueue|latency|fill rate|"
    r"fill intensity|fills? (exceed|more|within|are available)|maker saving|\bsaving|execution|pegged|"
    r"limit (order|entry|entries) .*(beat|cost)|beats? (a |an )?(immediate )?(market|taker) order|half-spread|"
    r"quoted spread|realized spread|stop fills|hedge frequency|maker hedge|legging|maker-maker|fills taken|"
    r"under queue|tick \+ queue|fill model|fills? (are|is) more", I)
RX_RV_STRONG = re.compile(
    r"\bpairs?\b|\bspread(s)? (z|trade|book|revert|mean)|log[- ]ratio|log\(P_|long[- /]short|\bL/S\b|cross[- ]section|"
    r"beta[- ]neutral|\bbasis\b|relative return|\bdeciles?\b|\bquintiles?\b|winners|losers|arbitrage|convergence trade|"
    r"market[- ]neutral", I)
RX_VOL_STRONG = re.compile(r"QLIKE|densit|log score|\bCRPS|pinball|quantile score|realised variance|realized variance|"
                           r"\bRV\b|log RV|realised vol|realized vol|mark-IV", I)
RX_NEG = re.compile(r"\bloses?\b|negative net|net mean is negative|have a negative|has a negative|is a net cost|not earnable|"
                    r"\bfails?\b|does not survive|below zero|negative carry|flatters", I)
MACRO_CLUSTERS = {"MACROSP"}
MACRO_FAMILIES = {"macro_models"}
RX_RV = re.compile(
    r"\bspread(s)?\b|\bpair(s|ed)?\b|log[- ]ratio|log\(|\bbasis\b|residual|long[- /]short|\bL/S\b|cross[- ]section|"
    r"\bXS\b|XS-|beta[- ]neutral|relative (return|value|strength|underperform|outperform)|arbitrage|convergence|"
    r"calendar spread|winners|losers|\bdecile|\bquintile|\brank(s|ed|ing)?\b|rank IC|\bBAB\b|betting against beta|"
    r"crossings|\bgap(s)? between|differential|\bvs\b .* perp|dispersion", I)
RX_VOL = re.compile(
    r"volatil|variance|\bRV\b|\blog RV|QLIKE|densit|quantile|log score|\bCRPS|pinball|coverage|\bVaR\b|CVaR|"
    r"drawdown|tail risk|jump (risk|intensity)|\bDVOL|implied vol|\bIV\b|\bvol\b|vol-of-vol|\bvega|straddle|"
    r"strangle|butterfly|risk reversal|\bVRP\b|variance risk premium|short vol|long vol|\bsigma\b.*(stops?|sized|band)|"
    r"stops sized|vol target|risk input|\bvega\b|touch (log )?score|first-passage|touch probabilit|"
    r"move size|\bvol\b forecast|\bbands?\b cover|tail dependence|tail spillover|\btails?\b|skew", I)
RX_VOL_TRADE = re.compile(r"straddle|strangle|butterfly|risk reversal|short vol|long vol|\bVRP\b|calendar spread|"
                          r"IV calendar|gamma-neutral calendar|front-vs-back|"
                          r"\bvega\b|backspread|\bBWB\b|options? (sleeve|book|volatility pays)|long ATM", I)
RX_RISK_USE = re.compile(r"stops sized|vol target|sizing|risk[- ]unit book|raise(s)? the book Sharpe|"
                         r"variance-managed|vol-managed|cut(s)? (its )?drawdown|risk use|exposure", I)
RX_FORECASTY = re.compile(r"forecast|predict|\bscore\b|Brier|next[- ]bar|QLIKE|densit|quantile|CRPS|pinball|"
                          r"log score|\bAUC\b|\bIC\b", I)

RX_INTRA = re.compile(
    r"\b\d+\s?(ms|s|sec|second|seconds|m|min|mins|minute|minutes)\b|\b1m\b|\b5m\b|\b15m\b|\b3s\b|\btick|"
    r"next[- ]minute|next[- ]hour|\b1h\b|\bhour(ly)?\b|intraday|scalp|market[- ]making|\bquot(e|es|ing|er)\b|"
    r"\bMM\b|session open|first hour|lead[- ]lag|\blatency|sub-second|order[- ]flow|\bL2\b|order book|\b60 s\b|"
    r"\bminute|\bORB\b|opening range|cash open|\bprint(s)?\b", I)
RX_4H = re.compile(r"\b4h\b|\b4-hour", I)
RX_DAILY = re.compile(r"\bdaily\b|\b1d\b|\bday\b|\bweek|\bweekend|\b[2-9]d\b|\b1[0-9]d\b|next-day|overnight|"
                      r"\bMonday|\bFriday|\b[1-9] days?\b|1-3 days|3-10 days|10-21 days|5-21 days", I)
RX_MONTH = re.compile(r"\bmonth|\bquarter|\bannual|\byear(s|ly)?\b|\bh = (3|6|12)\b|12-month|\b(20|21|30|60|63|90|252|256)"
                      r"[- ]?d(ay)?s?\b|20-day|5-year|\bYoY|30-45 d|\b26 weeks", I)

RX_LLM = re.compile(r"\bLLM\b|Claude|language model|\bGPT", I)
RX_NEURAL = re.compile(
    r"neural|network|\bMLP\b|\bCNN\b|LSTM|\bGRU\b|transformer|self-attention|cross-token attention|attention layer|JEPA|autoencoder|\bSAE\b|TabM|NLinear|"
    r"sequence model|sequence branch|\bPNN\b|\bKAN\b|Kolmogorov|\bdeep\b|NNX|NNE-|Kronos|lottery ticket|"
    r"\bencoder|embedding|mixture of (quantile )?experts|distill|polynomial-neuron|\bNN\b|nonlinear models|architecture", I)
RX_TREE = re.compile(r"XGBoost|\bXGB|LightGBM|gradient[- ]boost|random forest|\btrees?\b|classifier|\bSVM\b|LINSVM|"
                     r"machine learning|\bML\b|\bGMM\b|k-means|softmax", I)
RX_SS = re.compile(r"\bHMM\b|hidden Markov|Kalman|state[- ]space|Markov[- ]switching|MS-VAR|TVTP|regime[- ]switching|"
                   r"threshold VAR|smooth[- ]transition|Hawkes|particle filter|local-linear-trend|latent (state|flow)|"
                   r"Fokker|Markov chain|t-HMM|filtered state|hidden state", I)
RX_LIN = re.compile(r"regress|\bHAR\b|log-HAR|HAR-|GARCH|\bVAR\b|VECM|\bECM\b|\bAR\b|\bAR\(|BVAR|ridge|lasso|logit|"
                    r"logistic|\bGLM\b|\bPCA\b|\bPLS\b|factor model|\bOLS\b|IPCA|quantile autoregression|"
                    r"linear|cointegrat|bridge|diffusion index|space-time AR|spatial lag|Kyle lambda|Fama|"
                    r"FAVECM|Phillips curve|power-law-kernel|RFSV|rough-kernel|probit|ordinal|panel", I)
RX_TUNED = re.compile(r"\bselect(ed|ion)?\b|\bchosen\b|\bchoose|\btuned|optimi[sz]|\bgrid\b|\bsearch|\bfitted|"
                      r"\bfit\b|\btrained|\btrain|\blearn|walk[- ]forward|in-fold|calibrated|best (variant|cell|config|"
                      r"single)|champion|stability selection|multiverse|\bestimated|\bMLE\b|IS-selected|"
                      r"fold-selected|reselected|G\*|R\*", I)
RX_FIXED = re.compile(r"\bfrozen\b|\bfixed\b|exact rules|faithful|\bdefault\b|\bunchanged\b|a priori|no selection|"
                      r"\bE0\b|always-on|unfiltered|ungated", I)
RX_GRID = re.compile(r"(\d[\d,]*)\s*(?:-\s*)?(variants|cells|configs|configurations|combinations|specs|specifications|"
                     r"rules|models|books|parameter sets|grid points|candidates|streams|architectures|cell)\b", I)
RX_GRID_N = re.compile(r"\bN\s*=\s*(\d+)")

RX_PAYER = re.compile(  # blind pass: weak words (liquidation, crowding, auction, flows into, settlement...) removed
    r"premium|\bcarry\b|funding (carry|receiv|harvest|differential)|receiv\w* (the )?funding|collects? funding|insurance|"
    r"hedg(ing|er)s?[- ](demand|pressure|flow)|hedging pressure|liquidity (provision|provider|premium)|"
    r"spread capture|capture the spread|earn(s)? (the |a )?(positive )?(held )?spread|forced (sell|buy|liquidat|flow)|"
    r"liquidation cascade|deleverag|rebalanc|index (flow|inclusion)|ETF flow|roll yield|backwardation|contango|"
    r"\bbasis\b|arbitrage|same underlying|compensat|who pays|\bpayer|pays for|risk transfer|crowding unwind|"
    r"coupon|Treasury auction|month-end|window dressing|\bdealer|hedger|leverage constraint|\bBAB\b|"
    r"betting against beta|\bvalue\b premium|dry powder", I)
RX_PAYER_RAT = re.compile(r"risk premium|\bcarry\b|insurance|hedging (pressure|demand)|liquidity (provision|premium)|"
                          r"forced (sell|buy|liquidat)|who pays|compensation for|\bpayer\b|rebalancing (flow|demand)", I)
RX_STRIP_FUND = re.compile(r"net of [\w ,]*funding|and funding|\+ funding|incl(uding|\.)? funding|ex-funding|after funding", I)
RX_BEHAV = re.compile(r"underreact|overreact|herding|\battention|anchoring|disposition|lottery|behaviou?ral|"
                      r"sentiment|\bFOMO|panic|capitulation", I)

RX_CROSS = re.compile(r"cross[- ]asset|cross[- ]class|multi[- ]asset|crypto and TradFi|TradFi and crypto|crypto \+ TradFi|"
                      r"\b4[0-9] (sourceable )?(futures|markets|ETF)|futures (universe|panel|book)|asset classes|"
                      r"every class|all classes|per CLASS|40-ETF|equities \+ metals|\b(8|9|1[0-9]|[2-9][0-9]) markets|"
                      r"crypto and (equit|gold|oil|metals)|9 assets|U14|both classes|crypto or TradFi", I)
RX_MULTI = re.compile(r"\b\d+\s*(perps|symbols|coins|tokens|alts|stocks|pairs|names|instruments|assets|markets|ETFs|"
                      r"futures|majors|series)\b|universe|\bpooled|\bpanel|\balts?\b|cross[- ]section|"
                      r"across (perps|symbols|tokens|coins|alts|assets)|per[- ](asset|symbol|coin|token|pair)|majors|"
                      r"basket|\bbook\b|long[- ]short|\bXS\b|TradFi perps|crypto perps|equity perps|stock perps|"
                      r"\bpairs\b|\bdeciles?\b|BTC/ETH|BTC / ETH|BTC and ETH|BTC, ETH|BTC \+ ETH|all symbols", I)
RX_SINGLE = re.compile(r"\bBTC|\bETH\b|single asset|single-asset|\bXAUT|\bQQQ\b|NAS100|KAVA|\bS&P\b|\bSPX|\bgold\b|"
                       r"\boil\b|\bWTI\b|\bBrent\b|\bCL(USDT)?\b|TSLA|SPCX|\bIVV\b|\bNVDA|\bXAU|\bPAXG|core PCE|\bCPI\b|"
                       r"single symbol|one asset|on one", I)

FAM_SOURCE = {  # family -> source (manual, from the registry block comments; logged in the report)
    "INTAKE1": "external_strategy", "INTAKE2": "external_strategy", "INTAKE1F": "external_strategy",
    "tf_geo": "external_strategy", "tf_champ": "external_strategy", "tf_book": "external_strategy",
    "tf_audit": "external_strategy", "tf_pbo": "external_strategy", "tf_opt": "external_strategy",
    "AUD2": "external_strategy", "opx_pnl": "external_strategy", "opx_mark": "external_strategy",
    "opx_stop": "external_strategy", "opx_vol": "external_strategy",
    "COMPA": "academic", "COMPA_F": "academic", "PAPERX_TS": "academic", "PAPERX_TOM": "academic",
    "PAPERX_BAB": "academic", "PAPERX_F": "academic",
    "COMPB": "practitioner_social", "COMPB_F": "practitioner_social",
    "trend_breakout": "practitioner_social", "auction": "practitioner_social", "microstructure": "practitioner_social",
}
FAM_SOURCE.update({  # blind pass 2026-12-26: from the block heads (the generic block-comment regex was too noisy)
    "xsect": "academic", "XSEQ-S1": "academic", "XSEQ-S2": "academic", "FUNDX_SIG": "academic",
    "FUNDX_MACRO": "academic", "FUNDX_MACRO_D": "academic", "FUNDX_PORT": "academic", "rough_vol": "academic",
    "vol_signal": "academic", "macro_models": "academic", "levels": "practitioner_social",
})
FAM_SOURCE_PREFIX = {"TRENDSR": "external_strategy", "XVB": "external_strategy", "XBWB": "external_strategy",
                     "MACROSP": "academic", "COTX": "academic", "PAPERX": "academic"}
# the idea came from the user (sub-code of internal): the user's indicator / spec / view / idea named in the block head
FAM_USER = {"trend", "vecopen", "post_cascade", "bos_regime", "confluence", "TSX2", "WKD", "SRZ", "VVX", "SPRGB",
            "SPRFX", "RGM", "tvtp", "VOLS", "GX", "OILMM", "BLEND", "spreadsc", "scalp_flow", "tape_footprints",
            "cross_venue_flow", "WKMMR", "WKMMT", "MMATTR", "IX", "FPT", "WKMM"}
RX_EXTERNAL = re.compile(r"\bfolder\b|faithful (engine|replication)|the author|author's|\bX1 default|public[- ]strateg|"
                         r"replication of the trends-research|external strateg|CrackingMarkets|\bX[2-6]\b", I)
RX_PRACT = re.compile(r"\blore\b|trader lore|forum|Twitter|\bX post|TradingView|Market Cipher|practitioner|crypto-native|"
                      r"CryptoSlate|CoinDesk|\bblog|widely held|80 percent rule|market profile|value area|floor pivots|"
                      r"vector[- ]candle|smart money|\bICT\b|order block|Kaiko|analyst notes|\bCME gaps? (always )?fill", I)
RX_ACAD = re.compile(r"et al|\(\d{4}\)|\b(19|20)\d\d\)|\bJFE?\b|\bRFS\b|arXiv|\bliterature|academic|Moreira|Muir|Frazzini|"
                     r"Pedersen|Asness|Moskowitz|Avellaneda|Stoikov|GLFT|Kyle-Obizhaeva|Obizhaeva|Lo-MacKinlay|"
                     r"Novy-Marx|HOP 2017|Corsi|Bollerslev|Andersen|Lee-Mykland|Barndorff|Omori|Amihud|Roll's|LeBaron|"
                     r"Gatheral|\bCarver\b|\bFama\b|Lustig|Hartley|Lou-Yan|Baltussen|Hurst|textbook|classic", I)
RX_USER = re.compile(r"\buser\b|user's|\(own hypothesis\)", I)

RX_HIGH_TO = re.compile(r"market[- ]making|\bquot(e|es|ing|er|ers)\b|\bMM\b|scalp|\b(1|3|5|15)m\b|\bminute|\btick|"
                        r"\bgrid\b|intraday|lead[- ]lag|session open|sub-second|\b60 s\b|maker legs|\bladder|first hour|"
                        r"\bORB\b|opening range|next[- ]minute|5-15 min|\b15 min|\b3 minutes|R\*|\bG\*", I)
RX_LOW_TO = re.compile(r"\bmonth|\bquarter|weekly rebalanc|\bannual|\bcarry\b|overlay|\bfutures\b|TSMOM|time-series momentum|"
                       r"\bvalue\b|buy[- ]and[- ]hold|\bB&H|hold(ing|s)? to (expiry|delivery)|30-45 d|book-level|"
                       r"vol target|risk parity|\b(20|21)[- ]day|10-21 days|5-21 days|\bdaily futures|\bETF\b.*daily|"
                       r"\bfund|cash-and-carry|EWMAC|Carver|26 weeks|60/40|allocation", I)
RX_PREMIUM = re.compile(r"premium|\bcarry\b|funding (carry|receiv|harvest|differential)|receiv\w* (the )?funding|"
                        r"collects? funding|insurance|roll yield|backwardation|contango|\bbasis\b|\bVRP\b|"
                        r"hedging (pressure|demand)|\bBAB\b|betting against beta|\bvalue\b", I)
RX_TRENDY = re.compile(r"trend|momentum|TSMOM|EWMAC|breakout|\bDonchian|spec A|zoo|tsmom", I)


def _grid_n(text: str) -> int | None:
    ns = []
    for m in RX_GRID.finditer(text):
        try:
            ns.append(int(m.group(1).replace(",", "")))
        except ValueError:
            pass
    for m in RX_GRID_N.finditer(text):
        ns.append(int(m.group(1)))
    ns = [n for n in ns if 1 < n < 100000]
    return max(ns) if ns else None


def code_one(hid: str, h: dict, block: str) -> dict:
    title = str(h.get("title", ""))
    stmt = str(h.get("statement", ""))
    rat = str(h.get("rationale", ""))
    test = str(h.get("test", ""))
    succ = str(h.get("success", ""))
    mech = str(h.get("mechanism", "") or "")
    fam = str(h.get("family", ""))
    claim = f"{title} || {stmt}"
    allt = f"{claim} || {rat} || {test} || {succ} || {mech}"
    hits: list[str] = []

    # claim type
    if fam in DIAG_FAMILIES:
        ctype = "diagnostic"
        hits.append("CT1:diag_family")
    elif RX_DIAG.search(title) or (RX_DIAG.search(stmt) and not RX_EFFECT.search(title)):
        ctype = "diagnostic"
        hits.append("CT2:diag_text")
    elif RX_NULL.search(title) or re.search(r"(^|: )No\b", title):
        ctype = "null"
        hits.append("CT3:null_title")
    elif RX_NEG.search(title):
        ctype = "null"  # a claim that a rule LOSES: 'supports' means no edge (same polarity as a null)
        hits.append("CT3b:negative_claim")
    elif RX_EFFECT.search(title) or RX_EFFECT.search(stmt):
        ctype = "effect"
        hits.append("CT4:effect_text")
    else:
        ctype = "diagnostic"
        hits.append("CT5:default_diag")

    # target (title first; statement as fallback); 'net of costs' does not make a claim a cost claim
    title_nc = RX_NET_OF.sub("", title)
    stmt_nc = RX_NET_OF.sub("", stmt)
    detail = ""
    if re.search(r"volatil|variance|QLIKE|RV", title, I) and not RX_MM.search(title_nc):
        target = "vol_risk"
        detail = "vol_trading" if RX_VOL_TRADE.search(claim) else ("risk_use" if RX_RISK_USE.search(claim) else "vol_forecast")
        hits.append("TG0:vol_word_title")
    elif RX_COST_CLAIM.search(title_nc) or RX_MM.search(title_nc):
        target = "cost_exec"
        detail = "market_making" if RX_MM.search(claim) else "execution"
        hits.append("TG1:cost")
    elif RX_VOL.search(title):
        target = "vol_risk"
        if RX_VOL_TRADE.search(claim):
            detail = "vol_trading"
        elif RX_RISK_USE.search(claim):
            detail = "risk_use"
        else:
            detail = "vol_forecast"
        hits.append("TG2:vol_title")
    elif RX_RV.search(title):
        target = "relative_value"
        hits.append("TG3:rv_title")
    elif RX_COST_CLAIM.search(stmt_nc) and not RX_VOL.search(stmt) and not RX_RV_STRONG.search(stmt) and \
            not re.search(r"\bearns?\b|net (return|R|mean|P&L)|positive", title, I):
        target = "cost_exec"
        detail = "market_making" if RX_MM.search(claim) else "execution"
        hits.append("TG4:cost_stmt")
    elif (RX_VOL.search(stmt) or RX_VOL_STRONG.search(test)) and \
            not re.search(r"return|P&L|earn|profit|direction|sign|Sharpe|net R", title, I):
        target = "vol_risk"
        detail = "vol_trading" if RX_VOL_TRADE.search(claim) else ("risk_use" if RX_RISK_USE.search(claim) else "vol_forecast")
        hits.append("TG5:vol_stmt")
    elif RX_RV_STRONG.search(stmt) and not re.search(r"\bBTC\b.*return|direction", title, I):
        target = "relative_value"
        hits.append("TG6:rv_stmt")
    else:
        target = "direction"
        hits.append("TG7:direction_default")
    if fam in MACRO_FAMILIES or cluster_of(fam) in MACRO_CLUSTERS:
        detail = "macro"
        hits.append("TG8:macro_nonprice")
    if ctype == "diagnostic" or detail == "macro":
        target_eff = "descriptive"
    else:
        target_eff = target

    # horizon
    forecasty = bool(RX_FORECASTY.search(claim)) and (target == "vol_risk" or bool(RX_FORECASTY.search(title)))
    if RX_INTRA.search(claim) and not RX_DAILY.search(title) and not RX_MONTH.search(title):
        horizon = "intraday"
        hits.append("HZ1:intraday")
    elif RX_4H.search(claim) and forecasty and not RX_DAILY.search(title):
        horizon = "intraday"
        hits.append("HZ2:4h_forecast")
    elif RX_MONTH.search(title) or (RX_MONTH.search(stmt) and not RX_DAILY.search(title) and not RX_INTRA.search(title)):
        horizon = "monthly_plus"
        hits.append("HZ3:monthly")
    elif RX_DAILY.search(claim) or RX_4H.search(claim):
        horizon = "daily_weekly"
        hits.append("HZ4:daily")
    elif RX_INTRA.search(f"{claim} {test}"):
        horizon = "intraday"
        hits.append("HZ5:intraday_test")
    else:
        horizon = "daily_weekly"
        hits.append("HZ6:default_daily")

    # model class, tuned, grid
    mtext = claim  # blind pass: the claim's model, not the test statistic (tests often say 'regression' for simple rules)
    if RX_LLM.search(mtext):
        mclass = "llm"
    elif RX_NEURAL.search(mtext):
        mclass = "neural"
    elif RX_TREE.search(mtext):
        mclass = "tree_ml"
    elif RX_SS.search(mtext):
        mclass = "state_space"
    elif RX_LIN.search(mtext):
        mclass = "linear"
    else:
        mclass = "simple_rule"
    hits.append(f"MC:{mclass}")
    rank = {"simple_rule": 0, "linear": 1, "state_space": 2, "tree_ml": 3, "neural": 3, "llm": 3}[mclass]
    if mclass != "simple_rule":
        tuned = 1
        hits.append("TU1:fitted_class")
    elif RX_TUNED.search(f"{claim} || {test}") and not RX_FIXED.search(claim):
        tuned = 1
        hits.append("TU2:tuned_text")
    else:
        tuned = 0
    gn = _grid_n(f"{claim} || {test} || {succ}")
    cscore = rank + tuned + int(bool(gn and gn >= 20))
    ctier = "low" if cscore <= 1 else ("mid" if cscore == 2 else "high")

    # mechanism
    trading = ctype == "effect" and (target in ("direction", "relative_value", "cost_exec")
                                     or (target == "vol_risk" and detail in ("vol_trading", "risk_use")))
    if target_eff in ("descriptive",) or (target == "vol_risk" and detail == "vol_forecast") or \
            (target == "vol_risk" and detail == "risk_use"):
        mechanism = "na"
    elif RX_PAYER.search(RX_STRIP_FUND.sub("", f"{claim} || {mech}")) or RX_PAYER_RAT.search(rat):
        mechanism = "payer"
        hits.append("ME1:payer")
    elif RX_BEHAV.search(f"{claim} || {rat} || {mech}"):
        mechanism = "pattern"  # behavioural story without a payer: sub-coded
        hits.append("ME2:behavioural")
    else:
        mechanism = "pattern"
        hits.append("ME3:pattern")
    mech_detail = "behavioural" if "ME2:behavioural" in hits else ""

    # breadth
    btext = f"{claim} || {test}"
    if RX_CROSS.search(btext):
        breadth = "cross_class"
        hits.append("BR1:cross")
    elif RX_MULTI.search(btext):
        breadth = "multi_same_class"
        hits.append("BR2:multi")
    elif RX_SINGLE.search(btext):
        breadth = "single"
        hits.append("BR3:single")
    else:
        breadth = "multi_same_class"
        hits.append("BR4:default_multi")

    # source
    src_detail = ""
    pref = re.split(r"[-_]", fam)[0]
    if fam in FAM_SOURCE:
        source = FAM_SOURCE[fam]
        hits.append("SO1:family")
    elif pref in FAM_SOURCE_PREFIX:
        source = FAM_SOURCE_PREFIX[pref]
        hits.append("SO1:family_prefix")
    elif RX_EXTERNAL.search(f"{claim} || {rat}"):
        source = "external_strategy"
        hits.append("SO2:external_text")
    elif RX_PRACT.search(f"{claim} || {rat}"):
        source = "practitioner_social"
        hits.append("SO3:practitioner_text")
    elif RX_ACAD.search(f"{claim} || {rat}"):
        source = "academic"
        hits.append("SO4:academic_text")
    elif RX_USER.search(f"{claim} || {rat}"):
        source = "internal"
        src_detail = "user"
        hits.append("SO5:user")
    else:
        source = "internal"
        hits.append("SO9:internal_default")
    if source == "internal" and (fam in FAM_USER or pref.upper() in {x.upper() for x in FAM_USER}):
        src_detail = "user"

    # turnover
    if not trading:
        turnover = "na"
    elif RX_HIGH_TO.search(f"{claim}") or (target == "cost_exec" and detail == "market_making"):
        turnover = "high"
        hits.append("TO1:high")
    elif RX_LOW_TO.search(f"{claim}") or horizon == "monthly_plus":
        turnover = "low"
        hits.append("TO2:low")
    elif horizon == "intraday" and RX_HIGH_TO.search(test):
        turnover = "high"
        hits.append("TO3:high_test")
    else:
        turnover = "medium"
        hits.append("TO4:medium_default")

    # persistence of the target
    if target_eff == "descriptive":
        persistence = "na"
    elif target == "vol_risk":
        persistence = "persistent"
    elif target == "cost_exec":
        persistence = "mixed" if detail == "market_making" else "persistent"
    elif mechanism == "payer" and RX_PREMIUM.search(RX_STRIP_FUND.sub("", f"{claim} || {mech}")):
        persistence = "persistent"  # carry and premia are persistent whether held outright or as a spread (registered list)
    elif target == "relative_value":
        persistence = "mixed"
    elif horizon == "monthly_plus" or RX_TRENDY.search(claim):
        persistence = "mixed"
    else:
        persistence = "near_martingale"

    return {
        "id": hid, "family": fam, "cluster": cluster_of(fam), "title": title[:200], "prior": h.get("prior"),
        "claim_type": ctype, "target": target_eff, "target_raw": target, "target_detail": detail,
        "horizon": horizon, "model_class": mclass, "tuned": tuned, "grid_n": gn, "complexity": cscore,
        "complexity_tier": ctier, "mechanism": mechanism, "mechanism_detail": mech_detail, "breadth": breadth,
        "source": source, "source_detail": src_detail, "turnover": turnover, "persistence": persistence,
        "trading": int(trading), "rules": ";".join(hits),
    }


# ----------------------------------------------------------------------------------------------------------------------
# Manual pass (blind to outcomes). Each override: id -> {field: value}, with a reason. Filled during the blind review.
# ----------------------------------------------------------------------------------------------------------------------

MANUAL: dict[str, tuple[dict, str]] = {
    # claim type: the null regex fired on a parenthesis or a sub-clause; the claim itself asserts an effect
    "H-WS08-22": ({"claim_type": "effect"}, "null regex hit the sub-clause; main claim: DVOL improves RV forecasts"),
    "H-DCX-1": ({"claim_type": "effect"}, "'> null' is the comparison, the claim is an overshoot effect"),
    "H-WMQ-9": ({"claim_type": "effect"}, "'do not add' is the rule's wording; claim: the pull improves quoters"),
    "H-WKMM-9": ({"claim_type": "effect"}, "'(no drift)' describes the anchor; claim: P_ref anchoring beats the mid"),
    "H-MODX-41": ({"claim_type": "effect"}, "'geometric null' is the baseline; claim: a hold-rate contrast"),
    "H-FUNDX-20": ({"claim_type": "effect"}, "main claim: the linear composite beats every single signal OOS"),
    "H-OPTW2-P1": ({"target": "direction", "target_detail": ""}, "'maker execution only' is the fill rule; target is perp direction"),
    "H-SB-7": ({"target": "relative_value", "target_detail": ""}, "a spread strategy surviving real quoted spreads"),
    "H-NNX-9": ({"model_class": "neural", "tuned": 1}, "residual head on the NNX-Q network (named in the test)"),
    "H-NNX-15": ({"model_class": "neural", "tuned": 1}, "TTM-r2 is a pre-trained neural time-series model"),
    "H-MODX-62": ({"model_class": "tree_ml", "tuned": 1}, "book on the LINSVM / XGB direction cells (H-MODX-61)"),
    "H-HFFX-0": ({"claim_type": "diagnostic", "target": "descriptive"}, "bid-ask bounce: a mechanical fact, not an edge"),
    "H-SB-5": ({"claim_type": "diagnostic", "target": "descriptive"}, "method-validity check on controls"),
    "H-TRB-1": ({"claim_type": "diagnostic", "target": "descriptive"}, "correlation / diversification fact, not an edge"),
    "H-BLEND-3": ({"target": "direction", "persistence": "mixed"}, "book of 60/40 + trend overlays: a return claim, not RV"),
    "H-OPX2": ({"target": "direction"}, "same-delta option structure vs perp: a directional P&L comparison"),
    "H-WS04-5": ({"target_detail": "vol_forecast"}, "weekend scaling of the vol forecast; not a vol trade"),
    "H-IN1-05": ({"target": "direction", "target_detail": "", "mechanism": "pattern", "persistence": "near_martingale",
                  "turnover": "high", "trading": 1}, "a low-vol FILTER on an intraday breakout: the target is trade P&L"),
}


def apply_manual(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["manual"] = ""
    for hid, (fields, reason) in MANUAL.items():
        if hid not in set(df["id"]):
            continue
        for k, v in fields.items():
            df.loc[df["id"] == hid, k] = v
        df.loc[df["id"] == hid, "manual"] = reason
    # recompute the derived fields after overrides
    rank = df["model_class"].map({"simple_rule": 0, "linear": 1, "state_space": 2, "tree_ml": 3, "neural": 3, "llm": 3})
    df["complexity"] = rank + df["tuned"].astype(int) + (df["grid_n"].fillna(0).astype(float) >= 20).astype(int)
    df["complexity_tier"] = np.where(df["complexity"] <= 1, "low", np.where(df["complexity"] == 2, "mid", "high"))
    return df


# ----------------------------------------------------------------------------------------------------------------------
# Outcomes
# ----------------------------------------------------------------------------------------------------------------------


def norm_verdict(v: str) -> tuple[str | None, bool]:
    s = str(v).strip().lower()
    if s.startswith("supports"):
        return "supports", "3a" in s
    if s.startswith("contradicts"):
        return "contradicts", False
    if s.startswith("inconclusive"):
        return "inconclusive", False
    return None, False


def _flag(metrics: dict, keys: tuple[str, ...]) -> bool | None:
    if not isinstance(metrics, dict):
        return None
    out = None
    for d in (metrics, metrics.get("verdict_detail") if isinstance(metrics.get("verdict_detail"), dict) else {}):
        for k in keys:
            if k in d and isinstance(d[k], bool):
                out = d[k] if out is None else (out or d[k])
    return out


def resolve_outcomes(correction_override: bool = False) -> pd.DataFrame:
    rows = [json.loads(line) for line in RES.read_text(encoding="utf-8").splitlines() if line.strip()]
    latest: dict[tuple[str, str], dict] = {}
    corr: dict[tuple[str, str], dict] = {}
    for r in rows:
        seg = r["segment"]
        if seg.startswith("exploratory"):
            continue
        segs = ["llm_in_sample", "clean_holdout"] if seg == "llm_in_sample+clean_holdout" else [seg]
        for s in segs:
            key = (r["id"], s)
            if seg == "llm_in_sample+clean_holdout" and key in latest and latest[key]["segment"] != seg:
                continue  # an own-segment row wins over the combined row
            latest[key] = r
            if str(r.get("note", "")).startswith("CORRECTION"):
                corr[key] = r
    if correction_override:
        for k, r in corr.items():
            latest[k] = r
    ids = sorted({k[0] for k in latest})
    out = []
    for hid in ids:
        rec = {"id": hid}
        flags3a = []
        same_sign_false = False
        for seg, tag in (("llm_in_sample", "is"), ("clean_holdout", "ho"), ("pooled", "pooled")):
            r = latest.get((hid, seg))
            if r is None:
                rec[tag] = None
                continue
            v, f3 = norm_verdict(r["verdict"])
            rec[tag] = v
            m = r.get("metrics") if isinstance(r.get("metrics"), dict) else {}
            t3 = _flag(m, ("tier3a", "tier_3a", "tier_3a_is"))
            flags3a.append(bool(f3 or t3))
            ss = _flag(m, ("same_sign", "ho_same_sign", "registered_holdout_same_sign", "kept_sign_holdout"))
            if ss is False:
                same_sign_false = True
        tier3a = any(flags3a) and rec.get("ho") != "contradicts" and not same_sign_false
        rec["tier3a"] = int(tier3a)
        defined = (rec.get("is") is not None and rec.get("ho") is not None) or tier3a
        rec["y_strict"] = (int((rec.get("is") == "supports" and rec.get("ho") == "supports") or tier3a)
                           if defined else np.nan)
        rec["y_soft"] = int(rec["ho"] == "supports") if rec.get("ho") is not None else np.nan
        out.append(rec)
    return pd.DataFrame(out)


# ----------------------------------------------------------------------------------------------------------------------
# Statistics
# ----------------------------------------------------------------------------------------------------------------------


def wilson(k: float, n: float, z: float = 1.959964) -> tuple[float, float, float]:
    if n == 0:
        return (np.nan, np.nan, np.nan)
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (p, max(0.0, c - h), min(1.0, c + h))


def rate_table(df: pd.DataFrame, col: str, y: str) -> list[dict]:
    out = []
    for lev, g in df.groupby(col, dropna=False):
        g = g[g[y].notna()]
        n = len(g)
        k = int(g[y].sum())
        p, lo, hi = wilson(k, n)
        out.append({"feature": col, "level": str(lev), "n": n, "k": k, "rate": p, "lo": lo, "hi": hi,
                    "clusters": int(g["cluster"].nunique())})
    return sorted(out, key=lambda r: -r["n"])


def design(df: pd.DataFrame, spec: str) -> tuple[np.ndarray, list[str]]:
    cols: dict[str, np.ndarray] = {}
    cz = (df["complexity"] - df["complexity"].mean()) / (df["complexity"].std(ddof=0) or 1.0)
    cols["C"] = cz.to_numpy(float)
    if spec == "M0":
        pass
    else:
        if spec in ("M2", "M3", "M2_trade"):
            cols["persistent"] = (df["persistence"] == "persistent").to_numpy(float)
            cols["mixed"] = (df["persistence"] == "mixed").to_numpy(float)
        if spec == "M1":
            for t in ("vol_risk", "cost_exec", "relative_value"):
                cols[f"target_{t}"] = (df["target"] == t).to_numpy(float)
        cols["intraday"] = (df["horizon"] == "intraday").to_numpy(float)
        cols["monthly_plus"] = (df["horizon"] == "monthly_plus").to_numpy(float)
        cols["payer"] = (df["mechanism"] == "payer").to_numpy(float)
        cols["breadth_nonsingle"] = (df["breadth"] != "single").to_numpy(float)
        cols["source_external"] = df["source"].isin(["practitioner_social", "external_strategy"]).to_numpy(float)
        cols["turnover_high"] = (df["turnover"] == "high").to_numpy(float)
        if spec != "M2_trade":
            cols["turnover_na"] = (df["turnover"] == "na").to_numpy(float)
        if spec == "M3":
            cols["C_x_near_martingale"] = cols["C"] * (df["persistence"] == "near_martingale").to_numpy(float)
    names = list(cols)
    return np.column_stack([cols[k] for k in names]), names


def fit_l2(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    from sklearn.linear_model import LogisticRegression

    if len(np.unique(y)) < 2:
        return np.full(X.shape[1], np.nan)
    m = LogisticRegression(C=1.0, penalty="l2", solver="lbfgs", max_iter=5000)
    m.fit(X, y)
    return m.coef_[0]


def cluster_boot(df: pd.DataFrame, spec: str, y: str, B: int = B_BOOT, seed: int = SEED) -> dict:
    df = df[df[y].notna()].reset_index(drop=True)
    X, names = design(df, spec)
    yy = df[y].to_numpy(int)
    est = fit_l2(X, yy)
    cl = df["cluster"].to_numpy()
    uniq = np.unique(cl)
    idx_by = {c: np.where(cl == c)[0] for c in uniq}
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(B):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        ii = np.concatenate([idx_by[c] for c in pick])
        # standardisation of C is part of the estimator: redo it within the draw
        Xb, _ = design(df.iloc[ii].reset_index(drop=True), spec)
        draws.append(fit_l2(Xb, yy[ii]))
    D = np.array(draws)
    out = {"spec": spec, "y": y, "n": int(len(df)), "clusters": int(len(uniq)), "coef": {}}
    for j, nm in enumerate(names):
        d = D[:, j]
        d = d[np.isfinite(d)]
        out["coef"][nm] = {"est": float(est[j]), "lo": float(np.percentile(d, 2.5)), "hi": float(np.percentile(d, 97.5)),
                           "p_neg": float(np.mean(d >= 0)), "p_pos": float(np.mean(d <= 0)), "draws": len(d)}
    out["_draws"] = D
    out["_names"] = names
    return out


def glm_sensitivity(df: pd.DataFrame, spec: str, y: str) -> dict:
    import statsmodels.api as sm

    df = df[df[y].notna()].reset_index(drop=True)
    X, names = design(df, spec)
    keep = [j for j in range(X.shape[1]) if X[:, j].std() > 0]
    Xc = sm.add_constant(X[:, keep])
    try:
        codes = pd.factorize(df["cluster"])[0]
        r = sm.Logit(df[y].to_numpy(int), Xc).fit(disp=0, maxiter=200, cov_type="cluster", cov_kwds={"groups": codes})
        return {names[j]: {"coef": float(r.params[i + 1]), "se": float(r.bse[i + 1]), "p_two": float(r.pvalues[i + 1])}
                for i, j in enumerate(keep)}
    except Exception as e:  # separation etc.
        return {"error": repr(e)}


def icc_binary(df: pd.DataFrame, y: str) -> dict:
    d = df[df[y].notna()]
    g = d.groupby("cluster")[y]
    k = g.ngroups
    n = len(d)
    ni = g.size().to_numpy(float)
    m_bar = (n - (ni ** 2).sum() / n) / (k - 1)
    grand = d[y].mean()
    msb = (ni * (g.mean().to_numpy() - grand) ** 2).sum() / (k - 1)
    msw = (g.apply(lambda s: ((s - s.mean()) ** 2).sum()).sum()) / (n - k)
    icc = (msb - msw) / (msb + (m_bar - 1) * msw) if (msb + (m_bar - 1) * msw) > 0 else np.nan
    kish = ni.sum() ** 2 / (ni ** 2).sum()
    mean_m = ni.mean()
    n_eff = n / (1 + (mean_m - 1) * max(icc, 0)) if np.isfinite(icc) else np.nan
    return {"n": int(n), "clusters": int(k), "icc": float(icc), "kish_n_eff_clusters": float(kish),
            "mean_cluster_size": float(mean_m), "n_eff_design": float(n_eff)}


def prior_calibration(df: pd.DataFrame, y: str, seed: int = SEED) -> dict:
    from sklearn.metrics import roc_auc_score
    import statsmodels.api as sm

    d = df[df[y].notna() & df["prior"].notna()].reset_index(drop=True)
    p = d["prior"].astype(float).clip(0.01, 0.99).to_numpy()
    yy = d[y].to_numpy(int)
    auc = roc_auc_score(yy, p) if len(np.unique(yy)) > 1 else np.nan
    gap = float(p.mean() - yy.mean())
    brier = float(np.mean((p - yy) ** 2))
    brier0 = float(np.mean((yy.mean() - yy) ** 2))
    lp = np.log(p / (1 - p))
    try:
        r = sm.Logit(yy, sm.add_constant(lp)).fit(disp=0)
        cal = {"intercept": float(r.params[0]), "slope": float(r.params[1]), "slope_se": float(r.bse[1])}
    except Exception as e:
        cal = {"error": repr(e)}
    cl = d["cluster"].to_numpy()
    uniq = np.unique(cl)
    idx_by = {c: np.where(cl == c)[0] for c in uniq}
    rng = np.random.default_rng(seed + 7)
    aucs, gaps = [], []
    for _ in range(B_BOOT):
        ii = np.concatenate([idx_by[c] for c in rng.choice(uniq, size=len(uniq), replace=True)])
        if len(np.unique(yy[ii])) > 1:
            aucs.append(roc_auc_score(yy[ii], p[ii]))
        gaps.append(p[ii].mean() - yy[ii].mean())
    aucs, gaps = np.array(aucs), np.array(gaps)
    bins = [0, 0.2, 0.3, 0.4, 0.5, 0.6, 1.0001]
    rel = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        mk = (p >= lo) & (p < hi)
        if mk.sum():
            k = int(yy[mk].sum())
            w = wilson(k, int(mk.sum()))
            rel.append({"bin": f"[{lo:.1f},{min(hi, 1):.1f})", "n": int(mk.sum()), "mean_prior": float(p[mk].mean()),
                        "rate": w[0], "lo": w[1], "hi": w[2]})
    thirds = []
    for t, g in d.groupby("reg_third"):
        thirds.append({"third": int(t), "n": len(g), "mean_prior": float(g["prior"].mean()), "rate": float(g[y].mean()),
                       "gap": float(g["prior"].mean() - g[y].mean())})
    return {"n": int(len(d)), "clusters": int(len(uniq)), "auc": float(auc), "auc_lo": float(np.percentile(aucs, 2.5)),
            "auc_hi": float(np.percentile(aucs, 97.5)), "p_auc_le_half": float(np.mean(aucs <= 0.5)),
            "mean_prior": float(p.mean()), "rate": float(yy.mean()), "gap": gap,
            "gap_lo": float(np.percentile(gaps, 2.5)), "gap_hi": float(np.percentile(gaps, 97.5)),
            "p_gap_le0": float(np.mean(gaps <= 0)), "ratio": float(p.mean() / max(yy.mean(), 1e-9)),
            "brier_prior": brier, "brier_base_rate": brier0, "brier_skill": float(1 - brier / brier0),
            "calibration": cal, "reliability": rel, "by_third": thirds}


def verdict_from(p_dir: float, p_opp: float) -> str:
    if p_dir < 0.05:
        return "supports"
    if p_opp < 0.05:
        return "contradicts"
    return "inconclusive"


# ----------------------------------------------------------------------------------------------------------------------
# Main steps
# ----------------------------------------------------------------------------------------------------------------------


def build_codes() -> pd.DataFrame:
    reg, block, order = load_registry()
    res_ids = {json.loads(line)["id"] for line in RES.read_text(encoding="utf-8").splitlines() if line.strip()}
    pos = {h: i for i, h in enumerate(order)}
    rows = [code_one(h, reg[h], block.get(h, "")) for h in order if h in res_ids]
    df = pd.DataFrame(rows)
    df["reg_pos"] = df["id"].map(pos)
    df = apply_manual(df)
    df = df.sort_values("reg_pos").reset_index(drop=True)
    df["reg_third"] = pd.qcut(df["reg_pos"].rank(method="first"), 3, labels=[1, 2, 3]).astype(int)
    return df


def cmd_codes() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    df = build_codes()
    df.to_csv(OUT / "codes_blind.csv", index=False, encoding="utf-8")
    for c in ("claim_type", "target", "target_detail", "horizon", "model_class", "complexity_tier", "mechanism",
              "breadth", "source", "turnover", "persistence"):
        print(c, dict(Counter(df[c])))
    rule_counts = Counter(r for rs in df["rules"] for r in rs.split(";"))
    print(dict(sorted(rule_counts.items())))
    print(f"{len(df)} coded -> {OUT / 'codes_blind.csv'}")


def cmd_analyze() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    codes = build_codes()
    oc = resolve_outcomes(False)
    oc_corr = resolve_outcomes(True)
    df = codes.merge(oc, on="id", how="left")
    res: dict = {"n_tested": int(len(df)), "n_registered": len(load_registry()[0])}

    # sample definitions
    res["claim_types"] = rate_table(df, "claim_type", "y_strict")
    res["claim_types_soft"] = rate_table(df, "claim_type", "y_soft")
    eff = df[(df["claim_type"] == "effect") & (df["target"] != "descriptive")]
    S = eff[eff["y_strict"].notna()].copy()
    S_ho = eff[eff["y_soft"].notna()].copy()
    res["n_S"] = int(len(S))
    res["n_S_ho"] = int(len(S_ho))
    res["S_rate"] = wilson(int(S["y_strict"].sum()), len(S))
    res["S_ho_rate"] = wilson(int(S_ho["y_soft"].sum()), len(S_ho))
    res["verdict_combos_S"] = Counter(f"{a}|{b}" for a, b in zip(S["is"], S["ho"])).most_common()

    feats = ["target", "target_detail", "persistence", "horizon", "model_class", "tuned", "complexity", "complexity_tier",
             "mechanism", "mechanism_detail", "breadth", "source", "source_detail", "turnover"]
    res["rates_strict"] = {f: rate_table(S, f, "y_strict") for f in feats}
    res["rates_soft"] = {f: rate_table(S_ho, f, "y_soft") for f in feats}
    # interactions: complexity tier x target / persistence
    S["tier_x_target"] = S["complexity_tier"] + " | " + S["target"]
    S["tier_x_persist"] = S["complexity_tier"] + " | " + S["persistence"]
    S["class_x_persist"] = S["model_class"] + " | " + S["persistence"]
    res["rates_strict"]["tier_x_target"] = rate_table(S, "tier_x_target", "y_strict")
    res["rates_strict"]["tier_x_persist"] = rate_table(S, "tier_x_persist", "y_strict")
    res["rates_strict"]["class_x_persist"] = rate_table(S, "class_x_persist", "y_strict")
    S_ho["tier_x_persist"] = S_ho["complexity_tier"] + " | " + S_ho["persistence"]
    res["rates_soft"]["tier_x_persist"] = rate_table(S_ho, "tier_x_persist", "y_soft")

    # descriptive / null claims reported separately
    res["non_strategy"] = {ct: {"n_strict": int(df[(df["claim_type"] == ct) & df["y_strict"].notna()].shape[0]),
                                "rate_strict": wilson(int(df[(df["claim_type"] == ct)]["y_strict"].sum()),
                                                      int(df[(df["claim_type"] == ct) & df["y_strict"].notna()].shape[0]))}
                           for ct in ("null", "diagnostic")}

    # effective number of families
    res["eff_families_S"] = icc_binary(S, "y_strict")
    res["eff_families_all"] = {"clusters_all_tested": int(df["cluster"].nunique()),
                               "families_all_tested": int(df["family"].nunique())}

    # models
    boots = {}
    for spec in ("M0", "M1", "M2", "M3"):
        boots[spec] = cluster_boot(S, spec, "y_strict")
    trade = S[S["turnover"] != "na"]
    boots["M2_trade"] = cluster_boot(trade, "M2_trade", "y_strict")
    boots["M0_soft"] = cluster_boot(S_ho, "M0", "y_soft")
    boots["M2_soft"] = cluster_boot(S_ho, "M2", "y_soft")
    boots["M3_soft"] = cluster_boot(S_ho, "M3", "y_soft")
    for stratum in ("persistent", "mixed", "near_martingale"):
        sub = S[S["persistence"] == stratum]
        if sub["y_strict"].nunique() > 1 and len(sub) > 20:
            boots[f"M0_{stratum}"] = cluster_boot(sub, "M0", "y_strict")
    # attenuation of C from M0 to M2 (same cluster draws: same seed and same rows)
    b0, b2 = boots["M0"], boots["M2"]
    i0, i2 = b0["_names"].index("C"), b2["_names"].index("C")
    d0, d2 = b0["_draws"][:, i0], b2["_draws"][:, i2]
    ok = np.isfinite(d0) & np.isfinite(d2) & (np.abs(d0) > 1e-6)
    att = 1 - d2[ok] / d0[ok]
    res["attenuation_C_M0_to_M2"] = {"est": float(1 - b2["coef"]["C"]["est"] / b0["coef"]["C"]["est"]),
                                     "lo": float(np.percentile(att, 2.5)), "hi": float(np.percentile(att, 97.5))}
    res["models"] = {k: {kk: vv for kk, vv in v.items() if not kk.startswith("_")} for k, v in boots.items()}
    res["glm_sensitivity"] = {"M0": glm_sensitivity(S, "M0", "y_strict"), "M2": glm_sensitivity(S, "M2", "y_strict"),
                              "M3": glm_sensitivity(S, "M3", "y_strict")}
    # correction-override sensitivity of the outcome
    dfc = codes.merge(oc_corr, on="id", how="left")
    Sc = dfc[(dfc["claim_type"] == "effect") & (dfc["target"] != "descriptive") & dfc["y_strict"].notna()]
    mm = S[["id", "y_strict"]].merge(Sc[["id", "y_strict"]], on="id", how="outer", suffixes=("", "_corr"))
    res["correction_sensitivity"] = {"n_S": int(len(Sc)), "rate": wilson(int(Sc["y_strict"].sum()), len(Sc)),
                                     "changed_ids": sorted(mm.loc[mm["y_strict"].fillna(-1) != mm["y_strict_corr"].fillna(-1), "id"])}
    import hashlib
    res["codes_blind_sha256"] = hashlib.sha256((OUT / "codes_blind.csv").read_bytes()).hexdigest() \
        if (OUT / "codes_blind.csv").is_file() else None
    res["models"]["M2_corr"] = {k: v for k, v in cluster_boot(Sc, "M2", "y_strict", B=500).items() if not k.startswith("_")}

    # prior calibration
    res["prior_S"] = prior_calibration(S, "y_strict")
    alld = df[df["y_strict"].notna()]
    res["prior_all"] = prior_calibration(alld, "y_strict")
    res["prior_by_target"] = {t: {"n": int(len(g)), "mean_prior": float(g["prior"].mean()), "rate": float(g["y_strict"].mean())}
                              for t, g in S.groupby("target")}
    res["prior_by_tier"] = {t: {"n": int(len(g)), "mean_prior": float(g["prior"].mean()), "rate": float(g["y_strict"].mean())}
                            for t, g in S.groupby("complexity_tier")}

    # pseudo-replication by registration order (first 2/3 vs last 1/3)
    cut = S["reg_pos"].quantile(2 / 3)
    early, late = S[S["reg_pos"] <= cut], S[S["reg_pos"] > cut]
    rep = {}
    for part, d in (("early", early), ("late", late)):
        X, names = design(d.reset_index(drop=True), "M2")
        rep[part] = dict(zip(names, fit_l2(X, d["y_strict"].to_numpy(int)).tolist()))
        rep[part + "_n"] = int(len(d))
        rep[part + "_rate"] = float(d["y_strict"].mean())
    keys9 = ["C", "persistent", "payer", "source_external", "turnover_high", "breadth_nonsingle"]
    rep["agree"] = {k: bool(np.sign(rep["early"][k]) == np.sign(rep["late"][k])) for k in keys9}
    rep["n_agree"] = int(sum(rep["agree"].values()))
    res["replication"] = rep

    # verdicts (registered rules)
    m0, m2, m3, mt = res["models"]["M0"]["coef"], res["models"]["M2"]["coef"], res["models"]["M3"]["coef"], res["models"]["M2_trade"]["coef"]
    pc = res["prior_S"]
    V = {
        "H-META-1": verdict_from(m0["C"]["p_neg"], m0["C"]["p_pos"]),
        "H-META-2": verdict_from(m2["persistent"]["p_pos"], m2["persistent"]["p_neg"]),
        "H-META-3": verdict_from(m3["C_x_near_martingale"]["p_neg"], m3["C_x_near_martingale"]["p_pos"]),
        "H-META-4": verdict_from(mt["payer"]["p_pos"], mt["payer"]["p_neg"]),
        "H-META-5": verdict_from(m2["source_external"]["p_neg"], m2["source_external"]["p_pos"]),
        "H-META-6": verdict_from(mt["turnover_high"]["p_neg"], mt["turnover_high"]["p_pos"]),
        "H-META-7": verdict_from(m2["breadth_nonsingle"]["p_pos"], m2["breadth_nonsingle"]["p_neg"]),
        "H-META-8": ("supports" if pc["p_auc_le_half"] < 0.05 and pc["p_gap_le0"] < 0.05 else
                     ("contradicts" if pc["auc"] <= 0.5 or (1 - pc["p_gap_le0"]) < 0.05 and pc["gap"] < 0 else "inconclusive")),
        "H-META-9": "supports" if rep["n_agree"] >= 5 else ("contradicts" if rep["n_agree"] <= 2 else "inconclusive"),
    }
    res["verdicts"] = V
    (OUT / "results.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    keep = ["id", "family", "cluster", "reg_pos", "reg_third", "prior", "claim_type", "target", "target_detail",
            "horizon", "model_class", "tuned", "grid_n", "complexity", "complexity_tier", "mechanism",
            "mechanism_detail", "breadth", "source", "source_detail", "turnover", "persistence", "trading", "rules",
            "manual", "is", "ho", "pooled", "tier3a", "y_strict", "y_soft", "title"]
    df[keep].to_csv(CODES_CSV, index=False, encoding="utf-8")
    print(json.dumps({"n_S": res["n_S"], "S_rate": res["S_rate"], "verdicts": V,
                      "C_M0": m0["C"], "C_M2": m2["C"], "CxNM": m3["C_x_near_martingale"]}, indent=1, default=float))


def cmd_explore() -> None:
    """EXPLORATORY (not registered, written after the registered results): split survival into 'passes in-sample'
    and 'replicates in the holdout given an in-sample pass', the part that speaks to non-stationarity / overfitting."""
    df = pd.read_csv(CODES_CSV)
    S = df[(df["claim_type"] == "effect") & (df["target"] != "descriptive") & df["y_strict"].notna()].copy()
    S = S[S["is"].notna() & S["ho"].notna()]
    out: dict = {"n": int(len(S))}

    def block(col: str) -> list[dict]:
        rows = []
        for lev, g in S.groupby(col):
            n = len(g)
            k_is = int((g["is"] == "supports").sum())
            gi = g[g["is"] == "supports"]
            k_rep = int((gi["ho"] == "supports").sum())
            k_flip = int((gi["ho"] == "contradicts").sum())
            gn = g[g["is"] != "supports"]
            rows.append({"level": str(lev), "n": n, "is_pass": wilson(k_is, n), "n_is_pass": k_is,
                         "rep_given_is": wilson(k_rep, k_is) if k_is else (np.nan,) * 3,
                         "flip_given_is": wilson(k_flip, k_is) if k_is else (np.nan,) * 3,
                         "ho_inconclusive_all": float((g["ho"] == "inconclusive").mean()),
                         "ho_support_given_is_fail": wilson(int((gn["ho"] == "supports").sum()), len(gn))})
        return sorted(rows, key=lambda r: -r["n"])

    S["tier_x_persist"] = S["complexity_tier"] + " | " + S["persistence"]
    S["class_x_target"] = S["model_class"] + " | " + S["target"]
    for col in ("complexity_tier", "model_class", "persistence", "target", "target_detail", "horizon", "source",
                "turnover", "mechanism", "breadth", "tier_x_persist"):
        out[col] = block(col)
    # survivors: what they share
    surv = S[S["y_strict"] == 1]
    out["survivors_by_cluster"] = surv["cluster"].value_counts().to_dict()
    out["survivors_by_target_detail"] = (surv["target"] + "/" + surv["target_detail"].fillna("")).value_counts().to_dict()
    out["survivor_trading"] = surv[surv["turnover"] != "na"][["id", "cluster", "target", "persistence", "model_class",
                                                               "source", "turnover", "title"]].to_dict("records")
    out["survivor_clusters_n"] = int(surv["cluster"].nunique())
    # concentration: share of survivors in the top clusters
    vc = surv["cluster"].value_counts()
    out["survivor_top5_share"] = float(vc.head(5).sum() / max(len(surv), 1))
    (OUT / "exploratory.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    for col in ("complexity_tier", "persistence", "target", "tier_x_persist", "horizon", "source"):
        print("--", col)
        for r in out[col]:
            print(f"   {r['level']:<28} n={r['n']:<4} IS-pass {r['is_pass'][0]:.3f}  rep|IS {r['rep_given_is'][0]:.3f} "
                  f"(n_is={r['n_is_pass']})  flip|IS {r['flip_given_is'][0]:.3f}  HO-inc {r['ho_inconclusive_all']:.2f}")
    print(out["survivors_by_cluster"])
    print(out["survivors_by_target_detail"], out["survivor_clusters_n"], out["survivor_top5_share"])


if __name__ == "__main__":
    {"codes": cmd_codes, "analyze": cmd_analyze, "explore": cmd_explore}[sys.argv[1] if len(sys.argv) > 1 else "codes"]()
