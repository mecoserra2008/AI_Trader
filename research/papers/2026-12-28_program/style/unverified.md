# Unverified references and verification log

Program paper (2026-12-28). Companion to `references.bib`, which contains **only verified entries (49)**.

## 1. Unverified items

**None.** All 43 requested items (23 in batch 1, 20 in batch 2) were verified, giving 49 BibLaTeX entries. Some items have two citable versions, and some optional extras were added.

## 2. Residual caveats (verified entries with one inferred or weakly sourced field)

| Key | Field | Caveat |
|---|---|---|
| bailey2014pseudo | pages | Crossref gives only the start page (458). The end page 471 is inferred from the 14-page extent in the EconBiz record. |
| lopezdeprado2018 | location | "Hoboken, NJ" is Wiley's standard US imprint. The publisher page checked does not print it. APA 7 omits the publisher location anyway. |
| baltas2020 | editor | The title page says "By Stephen Satchell and Andrew Grant", but the volume has chapters by other authors, so they are entered as editors. Switch to `@inbook` + `bookauthor` to follow the title page literally. |
| baltas2012 | year | Crossref dates the SSRN DOI to 2011 (first version 10 Dec 2011). The entry uses the June 2012 version. |
| bailey2017pbo | year | Online September 2016, in print J. Comput. Finance 20(4), April 2017. The DOI contains "2016". The entry uses 2017 (print). |
| glasserman2024 | year | Crossref "issued" is 2023-12-16 (online first). The issue (JFDS 6(1)) is dated 2024. APA cites the issue year. |
| christin2023 | number | A working paper with no series number, SSRN DOI or journal version. Its source is the version dated 14 Apr 2023 on the Western Finance portal. |
| fernandezperez2018 | author | Crossref spells "Joelle Miffre". The diacritic form "Joëlle" appears elsewhere. Pick one consistently. |
| sarkar2024 | venue | SSRN working paper 4754678. Also an ICML 2025 *workshop* poster, not a main-track or journal paper. |
| he2022perp | status | Still a preprint (arXiv 2212.06888 v7, Sep 2026; SSRN 4301150). No journal version found. |

## 3. Access limits (no paywall bypass)

- **NBER** full texts (w20592 Harvey–Liu–Zhu, w24877 Liu–Tsyvinski, w25882 Liu–Tsyvinski–Wu) returned HTTP 403. Later attempts to fetch author-hosted copies (Duke, AQR) were refused by the session's permission policy and were **not retried**. These works are therefore **not used as style exemplars**. Their bibliographic entries come from Crossref metadata and the publishers' abstract pages only.
- **SSRN** abstract pages returned 403 to automated access. SSRN-hosted items (baltas2012, sarkar2024, SSRN IDs in notes) were verified through Crossref's SSRN DOI records and the authors' PDFs.

## 4. Corrections against the originally requested list

- **Levine & Pedersen (2016):** *Financial Analysts Journal* **72(3)**, 51–66 (issue 3, not 4). DOI 10.2469/faj.v72.n3.3. The guessed n4 DOI resolves to a different paper.
- **Baltas & Kosowski:** there are two citable items. (a) The SSRN WP "Momentum Strategies in Futures Markets and Trend-Following Funds" (2012). (b) "Demystifying Time-Series Momentum Strategies..." in *Market Momentum: Theory and Practice* (Wiley, 2020), ch. 3, pp. 30–67. The SSRN predecessor of (b) was first titled "Improving Time-Series Momentum Strategies: The Role of Trading Signals and Volatility Estimators".
- **Bailey & López de Prado (2014):** the full title carries the subtitle "Correcting for Selection Bias, Backtest Overfitting, and Non-Normality". JPM 40(5), 94–107.
- **Bailey, Borwein, López de Prado & Zhu:** J. Comput. Finance 20(4), 39–69 (2017). The companion paper "Pseudo-mathematics and financial charlatanism" is in Notices AMS 61(5), 458–471 (2014).
- **Schmeling, Schrimpf & Todorov, "Crypto carry":** BIS Working Paper **No 1087** (2023). **Now published in *Management Science* 72(12), 11042–11059 (2026)**, DOI 10.1287/mnsc.2024.05069. Cite the journal version.
- **Lopez-Lira & Tang:** **now published in the *Journal of Financial Economics* 184, 104335 (2026)**, DOI 10.1016/j.jfineco.2026.104335 (arXiv 2304.07619; SSRN 4412788).
- **Glasserman & Lin:** *Journal of Financial Data Science* 6(1), 25–42 (**2024**), DOI 10.3905/jfds.2023.1.143.
- **Levy, "Caution Ahead":** *Journal of Accounting Research* 64(3), 1139–1188 (2026), DOI 10.1111/1475-679x.70058.
- **He, Lv, Manela & Wu, "Chronologically consistent large language models":** JFE 185, 104374 (2026), DOI 10.1016/j.jfineco.2026.104374.
- **Christin, Routledge, Soska & Zetlin-Jones, "The Crypto Carry Trade":** the latest dated version is 2023, not 2022.
- Full official titles were adopted for Newey & West (1987), Benjamini & Hochberg (1995), Diebold & Mariano (1995), Dickey & Fuller (1979), KPSS (1992; subtitle "How Sure Are We That Economic Time Series Have a Unit Root?") and Harvey, Liu & Zhu (2016; the title begins with an ellipsis).
- Holm (1979) has no DOI. Use JSTOR stable ID 4615733.

Spot-check by the coordinating agent: the five post-2023 journal records (schmeling2026, lopezlira2026, he2026chrono, levy2026, glasserman2024) were re-queried on Crossref on 2026-12-28, and volume, issue, pages/article number and authors match. `biber --tool --validate-datamodel` runs on references.bib with no warnings.

## 5. Verification log (per item)

### Batch 1
| # | Key | Status | Source(s) | Corrections / remarks |
|---|-----|--------|-----------|------------------------|
| 1 | moskowitz2012 | VERIFIED | https://api.crossref.org/works/10.1016/j.jfineco.2011.11.003 | none. JFE 104(2):228–250 |
| 2 | hurst2017 | VERIFIED | https://api.crossref.org/works/10.3905/jpm.2017.44.1.015 | none. JPM 44(1):15–29 (Fall 2017 issue, online 2017-10-31) |
| 3a | baltas2012 | VERIFIED | Crossref search hit 10.2139/ssrn.1968996, plus the title page of the full paper at https://efmaefm.org/0EFMAMEETINGS/EFMA%20ANNUAL%20MEETINGS/2012-Barcelona/papers/BK_MOMF_Full.pdf | SSRN working paper, never published in a journal as far as I found. Authors as printed: Akindynos-Nikolaos Baltas and Robert Kosowski (Imperial College Business School). First version 10 Dec 2011, version used 11 Jun 2012. Crossref dates the SSRN DOI to 2011, so cite it as 2011 if you prefer the posting date. The SSRN page itself returned 403, so the URL in the entry is the canonical abstract URL and I could not fetch it. |
| 3b | baltas2020 | VERIFIED | https://api.crossref.org/works/10.1002/9781119599364.ch3 and .../10.1002/9781119599364, the book's title page and contents (hbz-nrw TOC PDF), the BL catalogue https://eld.bl.uk/catalog/019938830 | Citable version of "Demystifying…": Chapter 3, pp. 30–67, in *Market Momentum: Theory and Practice* (Wiley, 2020; print date 2020-11-16, online 2021-04-08; some catalogues say 2021). The title page reads "By Stephen Satchell and Andrew Grant" and Crossref lists them as authors, but the book is a collection with chapters by other contributors. I put them in the `editor` field; switch to `bookauthor` + `@inbook` if you want to follow the title page literally. Chapter authors appear as "Nick Baltas". The earlier SSRN version (abstract 2140091, DOI 10.2139/ssrn.2140091) is registered in Crossref under its original title, "Improving Time-Series Momentum Strategies: The Role of Trading Signals and Volatility Estimators" (2012), and was later renamed "Demystifying…". I did not include it as a separate entry. |
| 4 | levine2016 | VERIFIED | Crossref search, giving 10.2469/faj.v72.n3.3 | **Correction:** the issue is **3** (May/June 2016), not 4. FAJ 72(3):51–66. |
| 5 | liu2021 | VERIFIED | https://api.crossref.org/works/10.1093/rfs/hhaa113 | none. RFS 34(6):2689–2727 |
| 6 | liu2022 | VERIFIED | https://api.crossref.org/works/10.1111/jofi.13119 | none. JF 77(2):1133–1177 |
| 7 | bailey2014deflated | VERIFIED | https://api.crossref.org/works/10.3905/jpm.2014.40.5.094 | The full published title has a subtitle: "…: Correcting for Selection Bias, Backtest Overfitting, and Non-Normality". JPM 40(5):94–107 |
| 8a | bailey2017pbo | VERIFIED | Crossref 10.21314/JCF.2016.322 (no vol/pages there), plus https://www.risk.net/journal-of-computational-finance/2471206/the-probability-of-backtest-overfitting | **Year note:** published online Sep 2016 but appears in print in J. Comput. Finance 20(4), April 2017, pp. 39–69. I used 2017, matching your list. The DOI string contains "2016". |
| 8b | bailey2014pseudo | VERIFIED | https://api.crossref.org/works/10.1090/noti1105 (start page 458) | End page 471 inferred from the 14-page extent in the EconBiz record. Notices AMS 61(5):458–471, May 2014 |
| 9 | harvey2016 | VERIFIED | https://api.crossref.org/works/10.1093/rfs/hhv059 | The title begins with an ellipsis: "… and the Cross-Section of Expected Returns". RFS 29(1):5–68 |
| 10 | harvey2015 | VERIFIED | https://api.crossref.org/works/10.3905/jpm.2015.42.1.013 | none. JPM 42(1):13–28 (Fall 2015) |
| 11 | white2000 | VERIFIED | https://api.crossref.org/works/10.1111/1468-0262.00152 | none. 68(5):1097–1126 |
| 12 | hansen2005 | VERIFIED | https://api.crossref.org/works/10.1198/073500105000000063 | none. JBES 23(4):365–380 |
| 13 | romano2005 | VERIFIED | https://api.crossref.org/works/10.1111/j.1468-0262.2005.00615.x | none. 73(4):1237–1282 |
| 14 | benjamini1995 | VERIFIED | https://api.crossref.org/works/10.1111/j.2517-6161.1995.tb02031.x | Title: "Controlling the False Discovery Rate: A Practical and Powerful Approach to Multiple Testing". 57(1):289–300 |
| 15 | holm1979 | VERIFIED | Web search, which agreed across Wikipedia, bibbase and JSTOR stable id 4615733 | No DOI found in Crossref, so the entry uses JSTOR eprint 4615733. Author's full first name is Sture. 6(2):65–70 |
| 16 | newey1987 | VERIFIED | https://api.crossref.org/works/10.2307/1913610 (start page only), plus RePEc https://ideas.repec.org/a/ecm/emetrp/v55y1987i3p703-08.html | Title: "A Simple, Positive Semi-Definite, Heteroskedasticity and Autocorrelation Consistent Covariance Matrix". 55(3):703–708 |
| 17 | andrews1991 | VERIFIED | https://api.crossref.org/works/10.2307/2938229, plus RePEc v59y1991i3p817-58 | none. 59(3):817–858 |
| 18 | politis1994 | VERIFIED | https://api.crossref.org/works/10.1080/01621459.1994.10476870 | none. JASA 89(428):1303–1313 |
| 19 | lo2002 | VERIFIED | https://api.crossref.org/works/10.2469/faj.v58.n4.2453 | none. FAJ 58(4):36–52 |
| 20 | ledoit2008 | VERIFIED | https://api.crossref.org/works/10.1016/j.jempfin.2008.03.002 | Crossref spells the first author "Oliver" Ledoit, as published. 15(5):850–859 |
| 21 | diebold1995 | VERIFIED | https://api.crossref.org/works/10.1080/07350015.1995.10524599 | Title: "Comparing Predictive Accuracy". JBES 13(3):253–263 |
| 22 | dickey1979 | VERIFIED | https://api.crossref.org/works/10.1080/01621459.1979.10482531 | Title: "Distribution of the Estimators for Autoregressive Time Series with a Unit Root". JASA 74(366a):427–431. The issue is "366a" in Crossref; some styles print just 366. |
| 23 | kwiatkowski1992 | VERIFIED | https://api.crossref.org/works/10.1016/0304-4076(92)90104-Y, plus EconBiz record for the subtitle | The full title includes the subtitle "How Sure Are We That Economic Time Series Have a Unit Root?". J. Econometrics 54(1–3):159–178 |


### Batch 2
| # | Key | Status | Source | Corrections / notes |
|---|-----|--------|--------|---------------------|
| 1 | lopezdeprado2018 | VERIFIED | https://www.wiley-vch.de/en/areas-interest/finance-economics-law/advances-in-financial-machine-learning-978-1-119-48208-6 ; O'Reilly record 9781119482086 | John Wiley & Sons, May 2018, hardcover, ISBN 978-1-119-48208-6, 1st ed. Location Hoboken, NJ is Wiley's standard US imprint (not printed on the page I checked). |
| 2 | arnott2019 | VERIFIED | Crossref 10.3905/jfds.2019.1.064 | JFDS 1(1):64–74. First author published as "Rob Arnott". |
| 3 | nosek2018 | VERIFIED | Crossref 10.1073/pnas.1708274114 | PNAS 115(11):2600–2606. |
| 4 | hou2020 | VERIFIED | Crossref 10.1093/rfs/hhy131 | RFS 33(5):2019–2133. |
| 5 | mclean2016 | VERIFIED | Crossref 10.1111/jofi.12365 | JF 71(1):5–32. Author "R. David McLean". |
| 6 | koijen2018 | VERIFIED | Crossref 10.1016/j.jfineco.2017.11.002 | JFE 127(2):197–225. |
| 7 | schmeling2026 / schmeling2023bis | VERIFIED | Crossref 10.1287/mnsc.2024.05069 ; https://www.bis.org/publ/work1087.htm ; https://ideas.repec.org/p/bis/biswps/1087.html | BIS Working Papers **No 1087**, April 2023 (revised October 2025). **Now published: Management Science 72(12):11042–11059, December 2026**, title capitalised "Crypto Carry". Cite the journal version. Also SSRN 4268371 and CEPR DP 20719. |
| 8a | he2022perp | VERIFIED | arXiv API 2212.06888 ; Crossref SSRN 10.2139/ssrn.4301150 | arXiv:2212.06888 [q-fin.PR], first posted 13 Dec 2022, v7 17 Sep 2026. No journal-ref on arXiv and no journal version found in Crossref, so it is cited as a preprint (still listed on the AEA 2026 program). |
| 8b | christin2023 | VERIFIED (working paper) | Title page of PDF from https://westernfinance-portal.org/viewpaper?n=853216 | Christin, Routledge, Soska and Zetlin-Jones (CMU; Soska at Illinois), version dated **April 14, 2023** (an earlier v1.0 from 2022 sits at andrew.cmu.edu/user/azj/files/CarryTrade.v1.0.pdf; that host refused the connection, so it is not cited). No series number, SSRN DOI or journal version found. |
| 9 | carr2009 | VERIFIED | Crossref 10.1093/rfs/hhn038 | RFS 22(3):1311–1341. |
| 10 | bollen2004 | VERIFIED | Crossref 10.1111/j.1540-6261.2004.00647.x | JF 59(2):711–753. |
| 11 | ni2021 | VERIFIED | Crossref 10.1093/rfs/hhaa082 | RFS 34(4):1952–1986. |
| 12 | lucca2015 | VERIFIED | Crossref 10.1111/jofi.12196 | JF 70(1):329–371. |
| 13 | fernandezperez2018 | VERIFIED | Crossref 10.1016/j.jbankfin.2017.06.015 | JBF vol 86 (Jan 2018), 143–158, no issue number. Crossref spells "Joelle Miffre" (the diacritic form "Joëlle" also appears in other sources, so pick one in the final paper). |
| 14 | moreira2017 | VERIFIED | Crossref 10.1111/jofi.12513 | JF 72(4):1611–1644. |
| 15 | cederburg2020 | VERIFIED | Crossref 10.1016/j.jfineco.2020.04.015 | JFE 138(1):95–117. Fourth author "Xuemin (Sterling) Yan". |
| 16a | malinova2015 | VERIFIED | Crossref 10.1111/jofi.12230 | JF 70(2):509–536. |
| 16b | colliard2012 | VERIFIED | Crossref 10.1093/rfs/hhs089 | RFS 25(11):3389–3421. |
| 17 | lopezlira2026 | VERIFIED | Crossref 10.1016/j.jfineco.2026.104335 ; arXiv API 2304.07619 ; Crossref SSRN 10.2139/ssrn.4412788 | **Correction: now published in Journal of Financial Economics 184, article 104335 (October 2026).** Preprint arXiv:2304.07619 [q-fin.ST] (v6), SSRN 4412788 (2023). Cite the JFE version. |
| 18 | glasserman2024 | VERIFIED | Crossref 10.3905/jfds.2023.1.143 ; arXiv API 2309.17322 | JFDS 6(1):25–42. Online 16 Dec 2023, issue dated 2024, so it is cited as 2024. arXiv:2309.17322 [q-fin.GN]. Published title uses "by" (arXiv/SSRN use "By"). |
| 19 | sarkar2024 | VERIFIED | Crossref 10.2139/ssrn.4754678 ; https://icml.cc/virtual/2025/48685 ; NBER conference PDF (conference.nber.org/conf_papers/f205530/f205530.pdf, dated 28 Jun 2024) | SSRN 4754678 (2024). Also an ICML 2025 **workshop** poster (DataWorld workshop), not a main-track paper. No journal version found. The SSRN page itself returned 403, so the metadata comes from Crossref. NBER PDF gives "Suproteem K. Sarkar". |
| 20a | levy2026 | VERIFIED | Crossref 10.1111/1475-679x.70058 ; Crossref SSRN 10.2139/ssrn.5082861 | **Now published: Journal of Accounting Research 64(3):1139–1188**, online 6 May 2026 (June 2026 issue). SSRN version 2025. |
| 20b | he2026chrono | VERIFIED | Crossref 10.1016/j.jfineco.2026.104374 ; arXiv API 2502.21206 ; Crossref SSRN 10.2139/ssrn.5159615 | Authors: Songrun He, Linying Lv, Asaf Manela, Jimmy Wu. **Now published: Journal of Financial Economics 185, article 104374 (November 2026).** arXiv:2502.21206 (v3), SSRN 5159615 (2025). |

