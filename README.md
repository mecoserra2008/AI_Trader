<p align="center">
  <img src="docs/assets/readme/hero.svg" width="100%" alt="AI_TRADER: an autonomous algorithmic trading research desk">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/decision_layer-Claude_Opus_5.5-8b5cf6?style=for-the-badge&labelColor=0b1224&logo=anthropic&logoColor=white" alt="Decision layer: Claude Opus 5.5">
  <img src="https://img.shields.io/badge/hot_path-Rust-22d3ee?style=for-the-badge&labelColor=0b1224&logo=rust&logoColor=white" alt="Hot path: Rust">
  <img src="https://img.shields.io/badge/research-Python_3.13-38bdf8?style=for-the-badge&labelColor=0b1224&logo=python&logoColor=white" alt="Research: Python 3.13">
  <img src="https://img.shields.io/badge/point--in--time-DuckDB-fbbf24?style=for-the-badge&labelColor=0b1224&logo=duckdb&logoColor=white" alt="Point-in-time reads: DuckDB">
  <a href="research/papers/2026-12-28_program/thesis/main.pdf"><img src="https://img.shields.io/badge/paper-PDF-34d399?style=for-the-badge&labelColor=0b1224&logo=adobeacrobatreader&logoColor=white" alt="Read the paper (PDF)"></a>
</p>

<p align="center">
  <a href="#-the-idea"><b>Idea</b></a> &nbsp;·&nbsp;
  <a href="#-how-it-decides"><b>How it decides</b></a> &nbsp;·&nbsp;
  <a href="#-how-it-researches"><b>How it researches</b></a> &nbsp;·&nbsp;
  <a href="#-what-the-evidence-says"><b>Evidence</b></a> &nbsp;·&nbsp;
  <a href="#-inside-the-repository"><b>Repository</b></a> &nbsp;·&nbsp;
  <a href="#-quickstart"><b>Quickstart</b></a> &nbsp;·&nbsp;
  <a href="#-read-more"><b>Read more</b></a>
</p>

<img src="docs/assets/readme/divider.svg" width="100%" alt="">

## ◆ The idea

> **A language model has read about the past, so it cannot be trusted to judge a backtest of it.**
> AI_Trader is built around that fact. Claude acts as the desk's decision-maker and research agent, but every number it sees comes from deterministic, tested code, every position size comes from a risk engine it cannot override, and every hypothesis it proposes is written down and committed **before** it is tested, then judged separately on data from before and after the model's training cutoff.

The result is a trading research desk that runs continuously: it ingests market data, measures, proposes and tests ideas, keeps every result (including the failures), and only lets a strategy near capital once it has survived data the model could never have read about.

<p align="center">
  <img src="docs/assets/readme/stats.svg" width="100%" alt="Research ledger: 2,729 hypotheses registered, 2,403 tested, 4,646 results logged, 395 forward reads, 196 supported in both segments">
</p>

<img src="docs/assets/readme/divider.svg" width="100%" alt="">

## ◆ How it decides

<p align="center">
  <img src="docs/assets/readme/pipeline.svg" width="100%" alt="Decision pipeline from the point-in-time data lake to the journal">
</p>

| | Principle | What it means in the code |
|:-:|---|---|
| **01** | **The LLM is never backtested** | Its decisions are measured only forward, after the knowledge cutoff, against paired baselines on the same candidate list. |
| **02** | **Everything else is deterministic** | Data, tools, screener and risk engine are code that can be, and is, validated on history with walk-forward and purged cross-validation. |
| **03** | **Point-in-time everything** | Every data and tool call takes `as_of`; the lake is bitemporal, and returning anything known after `as_of` is treated as a bug. |
| **04** | **The LLM interprets, it does not compute or size** | Numbers come from tools; size comes from fixed risk per trade in a Rust engine with hard limits the model cannot change. |
| **05** | **House statistics** | Log returns, volatility-standardised; Student-t by default; ADF + KPSS; HAC / clustered errors; calibrated probabilities; a linear-first complexity budget. |
| **06** | **Pin and log** | Model ID, prompt version and tool versions are logged per session; changing any of them starts a new track record. Full transcripts are journaled. |

<details>
<summary><b>Show the full architecture</b></summary>
<br>

```mermaid
%%{init: {'theme':'base','themeVariables':{'primaryColor':'#0b1224','primaryTextColor':'#e2e8f0','primaryBorderColor':'#22d3ee','lineColor':'#a78bfa','secondaryColor':'#111a33','tertiaryColor':'#0b1224','fontFamily':'ui-monospace, Consolas, monospace'}}}%%
flowchart LR
  subgraph RUST["Rust · always-on, per-bar, touches money"]
    direction TB
    ING["Ingestion<br/>Bybit REST + WebSocket<br/>Deribit · alt data"]
    FLOW["Order-flow collector<br/>L2 books + trades → 3 s candles"]
    LAKE[("Bitemporal Parquet lake<br/>schema contract")]
    FILT["Recursive filters<br/>EWMA · GARCH-t · level chain"]
    RISK["Risk engine<br/>fixed R incl. costs · net E[R] gate"]
    EXEC["Execution<br/>pegged limits · exchange-side stops"]
    ING --> LAKE
    FLOW --> LAKE
  end
  subgraph PY["Python · fitting, research, orchestration"]
    direction TB
    PIT["Lake.read_asof<br/>DuckDB point-in-time"]
    FIT["Model fitting<br/>statsmodels · arch"]
    RES["Research engine<br/>registry · ledger · reports"]
    CARDS["State cards<br/>priors → posteriors"]
  end
  subgraph LLM["Decision layer"]
    CL["Claude<br/>bounded views + reasons"]
  end
  LAKE --> PIT --> FIT
  FIT -- "params as JSON" --> FILT
  PIT --> CARDS --> CL
  FILT --> CARDS
  PIT --> RES
  CL -- "take / skip + tilt" --> RISK --> EXEC
  EXEC --> J[("Journal<br/>append-only")]
```

Pattern: **fit in Python, filter in Rust**, with parameters handed over as JSON. Details in [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

</details>

<img src="docs/assets/readme/divider.svg" width="100%" alt="">

## ◆ How it researches

Every study follows the same loop, and the loop is enforced by tooling, not by good intentions: the results file rejects identifiers that were never registered, registrations are committed on their own before any statistic is computed, and a git guard checks every research commit (allowed paths, append-only files, parent commit).

```mermaid
%%{init: {'theme':'base','themeVariables':{'primaryColor':'#0b1224','primaryTextColor':'#e2e8f0','primaryBorderColor':'#a78bfa','lineColor':'#22d3ee','fontFamily':'ui-monospace, Consolas, monospace'}}}%%
flowchart LR
  A["01 · Idea<br/>from data already on disk"] --> B["02 · Premise<br/>counts and mechanics only"]
  B --> C["03 · Register<br/>committed before any statistic"]
  C --> D["04 · In-sample<br/>before the model's cutoff"]
  D --> E["05 · Clean holdout<br/>data the model never saw"]
  E --> F["06 · Record everything<br/>append-only, failures kept"]
  F --> G["07 · Deflate<br/>trial ledger · DSR · Holm"]
  G --> H["08 · Later reads<br/>fixed dates in 2027"]
  H --> I["09 · Meta-study<br/>recalibrate the priors"]
  I --> A
```

<details>
<summary><b>The rules behind each step</b></summary>
<br>

- **Premise first.** Before registering, a study reproduces every number it builds on from the original code and counts its sample. No outcome is looked at.
- **Priors by claim kind.** Each hypothesis carries a prior that is capped by what kind of claim it is. The caps come from meta-studies of the programme's own track record: claims that a strategy beats the market are priced at a few percent; measurement claims are priced from their observed survival rate.
- **Two segments.** `llm_in_sample` (before 1 July 2026) is weak evidence, because the model has read about it. `clean_holdout` (after) is the real test, and it grows every day.
- **Deflation.** Trial counts are kept in a ledger, so every Sharpe ratio is deflated by how many things were tried in its family.
- **Later reads.** When a holdout is too short to decide, the test is registered again with frozen code and a fixed read date, and the code refuses to run before that date.
- **Diary.** Observations, decisions and mistakes are logged as they happen in [`research/diary/`](research/diary/), and past entries are never edited.

Full protocol: [`docs/RESEARCH_PROTOCOL.md`](docs/RESEARCH_PROTOCOL.md).

</details>

<img src="docs/assets/readme/divider.svg" width="100%" alt="">

## ◆ What the evidence says

The honest summary so far, from the registry, the results file and the [paper](research/papers/2026-12-28_program/thesis/main.pdf):

| Question | Answer so far |
|---|---|
| Do claims about the **direction** of prices survive? | Rarely, about 5 % of the time. Claims about **volatility** and **relative value** survive three to four times as often. |
| Do carry, option premia, scheduled flows or market making pay at our costs? | No. They are measurable, but every way of collecting them loses once real costs are included. |
| What directional effect survives in tradeable form? | The **trend premium**, the effect with the longest record in the literature. |
| How good is the book built on it? | Backtested Sharpe **1.40**. Removing the measurable hindsight in its coins, markets and parameters brings the honest expectation to about **0.9**. |
| How will that be decided? | A frozen forward evaluation that ends in **June 2027**, registered in advance with its odds stated. |
| What about the many measurement findings? | Execution costs, liquidation prints, session effects and per-asset traits are measured carefully and often hold up, but a measurement that survives is **not an edge**. They feed costs, stops and limits, not trades. |

<details>
<summary><b>Examples of findings feeding desk decisions</b></summary>
<br>

- **Liquidation prints are bankruptcy prices**, about one maintenance margin beyond the market, not traded levels; maps built on them are shifted accordingly.
- **Stock and ETF perpetuals carry two to two and a half times the house variance in US cash hours**, and much less when the market is closed; the risk concentrates at the 09:30 ET open, which shapes how TradFi stops are placed.
- **The trend sleeves' original kill rule would stop a working sleeve far too often**, because the first trades to close are the quick stop-outs while the long winners are still open. Alternatives with measured operating characteristics are under review.
- **The printed funding cost overstated the typical cost about twofold**; a refitted decay constant is median-calibrated, though it understates the total, so both figures matter.

Each item links back to a registered identifier, a report in [`research/reports/`](research/reports/) and a commit.

</details>

<img src="docs/assets/readme/divider.svg" width="100%" alt="">

## ◆ Inside the repository

<details>
<summary><b>Show the layout</b></summary>
<br>

```text
config/            settings.yaml · risk.yaml · schema.yaml (lake contract shared by Rust and Python)
crates/            Rust workspace: the hot path
  at-core            time, look-ahead guard, domain types, exact tick and lot rounding
  at-store           bitemporal Parquet lake writer, validated against schema.yaml
  at-bybit           Bybit v5: signed REST, WebSocket, market data, trade archive, trading
  at-flow            live order-flow collector: L2 books + trades -> 3 s candles
  at-filters         O(1) filters: EWMA, GARCH-t, range vol, first passage, level chain
  at-risk            deterministic risk engine: fixed R incl. costs, caps, halts, net E[R] gate
  at-exec            broker trait: exchange broker and a conservative paper broker
  at-match           deterministic limit order book and match simulator
  at-deribit         forward recorder of Deribit options trades and books
  at-alt             alt data: Fear & Greed, DVOL, stablecoins, FRED/ALFRED vintages
  atx                the command line
  ...                plus study-specific engines (at-voltf, at-xsx, at-shmm, at-part, ...)
src/ai_trader/     Python: point-in-time reads, fitting, research, desk, LLM orchestration
  storage            Lake.read_asof on DuckDB
  research           registry, ledger, studies, meta-studies, diary
  strategies         deterministic signal generators
  desk               the desk's snapshot cards: tape, geometry, cross-section, news
  agent              decision sessions and the paper book
research/          hypotheses.yaml · hypotheses_results.jsonl · ledger/ · reports/ · diary/ · papers/
docs/              plan, architecture, research protocol, schema, data sources, execution
tests/             look-ahead invariance, point-in-time revisions, cross-language reads, studies
```

</details>

<img src="docs/assets/readme/divider.svg" width="100%" alt="">

## ◆ Quickstart

<details>
<summary><b>Set up and run the tools</b></summary>
<br>

```bash
uv sync                      # Python 3.13 environment in .venv
cargo build --release        # Rust workspace -> target/release/atx
cp .env.example .env         # keys are optional for public data; never grant withdrawal rights
```

```bash
atx check                                          # every endpoint, credentials and the lake
atx klines  --symbols BTCUSDT,ETHUSDT --freq 1h --start 2024-01-01
atx funding --symbols BTCUSDT --start 2022-01-01
atx oi      --symbols BTCUSDT --interval 1h --start 2024-01-01
atx collect --minutes 30                           # live order flow -> flow_3s
atx update  --loop                                 # live bars, funding, OI, DVOL -> lake
```

```bash
cargo test --workspace && cargo clippy --workspace --all-targets
uv run pytest
```

</details>

<img src="docs/assets/readme/divider.svg" width="100%" alt="">

## ◆ Read more

| | |
|---|---|
| 📄 **Paper** | [*An Autonomous Algorithmic Trading Research Desk*](research/papers/2026-12-28_program/thesis/main.pdf): hypothesis testing and strategy backtesting in a knowledge-cutoff research programme |
| 🧭 **Plan** | [`docs/PLAN.md`](docs/PLAN.md): goals, evaluation and roadmap |
| 🏗 **Architecture** | [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md): statistical house rules, belief state, tool catalogue |
| 🔬 **Protocol** | [`docs/RESEARCH_PROTOCOL.md`](docs/RESEARCH_PROTOCOL.md): how a hypothesis is registered, tested and recorded |
| 📚 **Book** | [`docs/BOOK_V1.md`](docs/BOOK_V1.md): the trend book under forward evaluation |

<br>

<p align="center">
  <sub>Research software. Nothing here is investment advice. Live execution runs at micro size under hard, engine-enforced limits, and the language model's own trading record is measured forward only.</sub>
</p>
