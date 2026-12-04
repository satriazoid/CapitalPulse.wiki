# CapitalPulse - Master Technical & Quantitative Wiki

> **Document Version:** 1.0.0  
> **Repository:** `satriazoid/capital-pulse`  
> **Domain:** Quantitative Corporate Finance, Intrinsic Valuation & Risk Modeling  

---

## Table of Contents
1. [System Overview & Design Philosophy](#1-system-overview--design-philosophy)
2. [End-to-End System Architecture](#2-end-to-end-system-architecture)
3. [Repository Topology & Module Responsibilities](#3-repository-topology--module-responsibilities)
4. [Data Engineering, Schema Contracts & Pipeline Hygiene](#4-data-engineering-schema-contracts--pipeline-hygiene)
5. [Quantitative Financial Methodology & Mathematical Specifications](#5-quantitative-financial-methodology--mathematical-specifications)
6. [Risk, Volatility & Monte Carlo Simulation Engine](#6-risk-volatility--monte-carlo-simulation-engine)
7. [Remote Compute & SSH Execution Workflow (Colab / Orca)](#7-remote-compute--ssh-execution-workflow-colab--orca)
8. [Testing, Validation & Quality Assurance](#8-testing-validation--quality-assurance)
9. [Operational Runbooks & Git Governance](#9-operational-runbooks--git-governance)

---

## 1. System Overview & Design Philosophy

**CapitalPulse** is an end-to-end quantitative financial analysis and capital intelligence system engineered to evaluate corporate financial health, compute multi-method intrinsic valuations, and quantify downside risk across global equities (including IDX/Jakarta Stock Exchange and US markets).

### Architectural Principles
1. **Strict Separation of Concerns (Research vs. Production):**
   Exploratory analysis, hypothesis testing, and ad-hoc plotting reside exclusively in `notebooks/`. Once an analytical routine is validated, it is refactored into deterministic, type-annotated, unit-tested Python modules inside `src/`.
2. **Deterministic Mathematical Core:**
   Every ratio, cash flow projection, discount factor, and statistical metric is computed deterministically using `numpy`, `pandas`, and `scipy`. No opaque heuristics or unverified approximations are permitted in the valuation layer.
3. **Immutable Data Lineage:**
   Raw financial statements and market price series ingested from external providers are persisted unmodified in `data/raw/`. All currency normalizations, fiscal calendar alignments, and missing-value imputations generate versioned artifacts in `data/processed/`.
4. **Configuration-Driven Modeling:**
   Macroeconomic assumptions (risk-free rates, equity risk premiums, terminal growth caps, tax regimes) are decoupled from source code and managed via YAML configuration profiles (`config/`).

---

## 2. End-to-End System Architecture

Data flows strictly unidirectionally from external ingestion sources through validation, transformation, quantitative modeling, and automated report generation:

1. **Ingestion Layer (`src/ingestion/`):** Pulls historical OHLCV market data, quarterly/annual financial statements (Income Statement, Balance Sheet, Cash Flow Statement), and macroeconomic yield curves.
2. **Validation & Normalization Layer (`src/processing/`):** Enforces strict schema contracts, aligns fiscal quarters (TTM / LTM calculations), handles stock splits/dividends, and standardizes currency units.
3. **Analytical & Valuation Core (`src/analytics/` & `src/valuation/`):**
   * **Fundamental Diagnostics:** Profitability, liquidity, solvency, capital efficiency, and earnings quality (Beneish M-Score, Altman Z-Score).
   * **Intrinsic Valuation:** Multi-stage Discounted Cash Flow (DCF), Residual Income Model (RIM), and Dividend Discount Model (DDM).
   * **Relative Valuation:** Peer-group multiples (`EV/EBITDA`, `P/E`, `P/FCF`, `EV/Sales`) adjusted for growth and ROIC.
4. **Stochastic & Risk Layer (`src/risk/`):** Monte Carlo DCF simulations, Historical/Parametric Value at Risk (VaR), Conditional VaR (CVaR), and Fama-French factor regressions.
5. **Presentation & Reporting Layer (`src/reporting/`):** Exports publication-grade Markdown executive memos, LaTeX/PDF tear sheets, and high-DPI Matplotlib/Plotly visualizations into `reports/`.

---

## 3. Repository Topology & Module Responsibilities

```text
capital-pulse/
├── .venv/                          # Centralized Python virtual environment (gitignored)
├── config/                         # Environment & macroeconomic model parameters
│   ├── assumptions_idx.yaml        # Risk-free rate (SBN 10Y), IDX ERP, corporate tax rate
│   ├── assumptions_us.yaml         # US Treasury 10Y, Damodaran ERP, statutory tax rate
│   └── logging.yaml                # Structured JSON/console logging configuration
├── data/                           # Local storage (strictly gitignored)
│   ├── raw/                        # Immutable source dumps (Parquet / CSV / JSON)
│   ├── processed/                  # Cleaned, schema-validated analytical datasets
│   └── cache/                      # Temporary API response cache with TTL
├── notebooks/                      # Jupyter notebooks for exploratory research
│   ├── 01_eda_financials.ipynb     # Statement quality & accounting anomaly checks
│   ├── 02_dcf_calibration.ipynb    # WACC & terminal growth sensitivity prototyping
│   └── 03_monte_carlo_risk.ipynb   # Stochastic distribution fitting
├── src/                            # Core production package
│   ├── __init__.py
│   ├── schemas.py                  # Pydantic/Pandera data contracts & type definitions
│   ├── ingestion/
│   │   ├── market_data.py          # Equity price, volume, beta & benchmark fetchers
│   │   └── fundamentals.py         # Financial statement parsers & TTM aggregators
│   ├── processing/
│   │   ├── cleaner.py              # Outlier handling, fiscal alignment, currency FX
│   │   └── features.py             # Derived accounting metrics (NOPAT, Invested Capital, FCF)
│   ├── analytics/
│   │   ├── ratios.py               # Profitability, liquidity, leverage & efficiency ratios
│   │   └── forensic.py             # Altman Z-Score, Beneish M-Score, Piotroski F-Score
│   ├── valuation/
│   │   ├── wacc.py                 # CAPM Cost of Equity, synthetic Debt rating & WACC
│   │   ├── dcf.py                  # Multi-stage FCFF & FCFE Discounted Cash Flow engine
│   │   ├── multiples.py            # Cross-sectional peer valuation & regression multiples
│   │   └── sensitivity.py          # 2D WACC vs. Terminal Growth & Margin sensitivity grids
│   ├── risk/
│   │   ├── monte_carlo.py          # Correlated stochastic DCF simulation engine
│   │   └── market_risk.py          # Rolling volatility, Sharpe, Sortino, Max Drawdown, VaR
│   └── reporting/
│       ├── charts.py               # Standardized financial visualization templates
│       └── generator.py            # Automated Markdown & PDF tear-sheet compiler
├── tests/                          # Pytest unit & integration test suite
│   ├── test_ratios.py
│   ├── test_dcf.py
│   └── test_schemas.py
├── reports/                        # Generated executive reports & exported visuals
├── .env                            # API keys & credentials (gitignored)
├── .env.example                    # Template for required environment variables
├── .gitignore
├── pyproject.toml                  # Build system, linter (Ruff/Black), & dependency metadata
├── requirements.txt                # Locked production dependencies
└── README.md                       # Repository entry point & quickstart
```

---

## 4. Data Engineering, Schema Contracts & Pipeline Hygiene

### 4.1 Financial Statement Normalization Schema
All ingested financial statements must pass validation in `src/schemas.py` before entering the analytical engine. All monetary figures are converted to base reporting units (e.g., full IDR or USD, never mixed millions/billions) and indexed by timezone-naive ISO-8601 `period_end_date`.

| Field Name | Type | Sign Convention | Accounting Definition |
| :--- | :--- | :--- | :--- |
| `ticker` | `str` | Uppercase | Exchange-qualified ticker (`BBCA.JK`, `MSFT`) |
| `period_end_date` | `datetime64[ns]` | Ascending | Fiscal period closing date (`YYYY-MM-DD`) |
| `period_type` | `str` | Enum | `FY` (Annual), `Q1`–`Q4` (Quarterly), `TTM` (Trailing 12M) |
| `currency` | `str` | ISO 4217 | Reporting currency (`IDR`, `USD`, `SGD`) |
| `revenue` | `float64` | Positive | Gross operating revenue net of returns/discounts |
| `cogs` | `float64` | Positive | Cost of goods sold / direct cost of revenue |
| `ebitda` | `float64` | Signed | Operating income + Depreciation & Amortization |
| `ebit` | `float64` | Signed | Operating income (Earnings Before Interest & Taxes) |
| `interest_expense` | `float64` | Positive | Gross interest expense on debt obligations |
| `tax_expense` | `float64` | Signed | Income tax provision |
| `net_income` | `float64` | Signed | Net profit attributable to common shareholders |
| `cash_and_equivalents` | `float64` | Positive | Unrestricted cash + short-term marketable securities |
| `total_current_assets` | `float64` | Positive | Cash, receivables, inventory, prepaid expenses |
| `total_assets` | `float64` | Positive | Total balance sheet assets |
| `total_current_liabilities`| `float64` | Positive | Payables, short-term debt, accrued liabilities |
| `total_debt` | `float64` | Positive | Short-term borrowings + Current portion + Long-term debt |
| `total_equity` | `float64` | Signed | Total shareholders' equity (excluding minority interest) |
| `operating_cash_flow` | `float64` | Signed | Cash flow from operating activities (CFO) |
| `capex` | `float64` | Positive | Capital expenditures on PP&E and intangibles |
| `dividends_paid` | `float64` | Positive | Cash dividends distributed to common equity |

### 4.2 Trailing Twelve Months (TTM) Construction Rules
For quarterly filings, flow items (Income Statement and Cash Flow Statement) are aggregated across the four most recent consecutive quarters, while stock items (Balance Sheet) take the point-in-time value of the latest quarter:

$$\text{Flow}_{\text{TTM}, t} = \sum_{k=0}^{3} \text{Flow}_{t-k}, \qquad \text{Stock}_{\text{TTM}, t} = \text{Stock}_{t}$$

---

## 5. Quantitative Financial Methodology & Mathematical Specifications

### 5.1 Core Cash Flow & Capital Definitions (`src/processing/features.py`)

* **Effective Tax Rate ($\tau_{\text{eff}}$):**
  $$\tau_{\text{eff}} = \text{clip}\left(\frac{\text{Tax Expense}}{\text{EBT}}, \; 0.0, \; \tau_{\text{marginal}}\right)$$
* **Net Operating Profit After Tax ($\text{NOPAT}$):**
  $$\text{NOPAT} = \text{EBIT} \times (1 - \tau_{\text{eff}})$$
* **Invested Capital ($\text{IC}$):**
  $$\text{IC} = \text{Total Debt} + \text{Total Equity} + \text{Minority Interest} - \text{Cash \& Equivalents}$$
* **Free Cash Flow to the Firm ($\text{FCFF}$):**
  $$\text{FCFF} = \text{NOPAT} + \text{D\&A} - \text{CapEx} - \Delta \text{Non-Cash Working Capital}$$
* **Free Cash Flow to Equity ($\text{FCFE}$):**
  $$\text{FCFE} = \text{Operating Cash Flow} - \text{CapEx} + \text{Net Borrowing}$$

---

### 5.2 Fundamental & Forensic Scoring (`src/analytics/`)

#### Capital Efficiency & Profitability
* **Return on Invested Capital ($\text{ROIC}$):**
  $$\text{ROIC}_t = \frac{\text{NOPAT}_t}{\frac{1}{2}(\text{IC}_t + \text{IC}_{t-1})}$$
* **Economic Value Added ($\text{EVA}$):**
  $$\text{EVA} = (\text{ROIC} - \text{WACC}) \times \text{Invested Capital}_{t-1}$$
* **DuPont 5-Factor Decomposition:**
  $$\text{ROE} = \underbrace{\frac{\text{Net Income}}{\text{EBT}}}_{\text{Tax Burden}} \times \underbrace{\frac{\text{EBT}}{\text{EBIT}}}_{\text{Interest Burden}} \times \underbrace{\frac{\text{EBIT}}{\text{Revenue}}}_{\text{Operating Margin}} \times \underbrace{\frac{\text{Revenue}}{\text{Avg Assets}}}_{\text{Asset Turnover}} \times \underbrace{\frac{\text{Avg Assets}}{\text{Avg Equity}}}_{\text{Equity Multiplier}}$$

#### Forensic Accounting & Distress Models
1. **Altman Z-Score (Manufacturing / Non-Financials):**
   $$Z = 1.2 X_1 + 1.4 X_2 + 3.3 X_3 + 0.6 X_4 + 1.0 X_5$$
   * $X_1 = \frac{\text{Working Capital}}{\text{Total Assets}}$, $X_2 = \frac{\text{Retained Earnings}}{\text{Total Assets}}$, $X_3 = \frac{\text{EBIT}}{\text{Total Assets}}$, $X_4 = \frac{\text{Market Cap}}{\text{Total Liabilities}}$, $X_5 = \frac{\text{Revenue}}{\text{Total Assets}}$.
   * *Thresholds:* $Z > 2.99$ (Safe Zone), $1.81 \le Z \le 2.99$ (Grey Zone), $Z < 1.81$ (Distress Zone).
2. **Piotroski F-Score (0–9 Scale):**
   Evaluates 9 binary signals across Profitability (4 pts), Leverage/Liquidity (3 pts), and Operating Efficiency (2 pts). Scores $\ge 8$ indicate strong fundamental momentum; scores $\le 2$ indicate value traps.

---

### 5.3 Cost of Capital & Intrinsic Valuation (`src/valuation/`)

#### Weighted Average Cost of Capital ($\text{WACC}$)
$$\text{WACC} = \left(\frac{E}{V} \times K_e\right) + \left(\frac{D}{V} \times K_d \times (1 - \tau_{\text{marginal}})\right)$$

* **Cost of Equity ($K_e$) via CAPM + Country Risk:**
  $$K_e = R_f + \beta_{\text{adjusted}} \times (\text{ERP}_{\text{mature}} + \text{CRP})$$
  Where Blume-adjusted beta is computed as:
  $$\beta_{\text{adjusted}} = \frac{2}{3}\beta_{\text{raw}} + \frac{1}{3}(1.0)$$
* **Pre-Tax Cost of Debt ($K_d$):**
  Derived either from effective yield on outstanding debt or synthetic credit spread mapping via the Interest Coverage Ratio ($\frac{\text{EBIT}}{\text{Interest Expense}}$):
  $$K_d = R_f + \text{Default Spread}_{\text{synthetic}}$$

#### Multi-Stage Discounted Cash Flow ($\text{DCF}$)
Explicit forecast horizon $t = 1 \dots N$ (typically $N = 5$ or $10$ years) followed by a steady-state terminal phase:

$$\text{Enterprise Value} = \sum_{t=1}^{N} \frac{\text{FCFF}_t}{(1 + \text{WACC})^t} + \frac{\text{TV}_N}{(1 + \text{WACC})^N}$$

* **Gordon Growth Terminal Value ($\text{TV}_N$):**
  $$\text{TV}_N = \frac{\text{FCFF}_N \times (1 + g_{\infty})}{\text{WACC} - g_{\infty}}, \qquad \text{subject to } g_{\infty} \le R_f$$
* **Implied Intrinsic Equity Value per Share:**
  $$P_0 = \frac{\text{Enterprise Value} + \text{Cash \& Equivalents} - \text{Total Debt} - \text{Minority Interest} - \text{Preferred Stock}}{\text{Diluted Shares Outstanding}}$$

---

## 6. Risk, Volatility & Monte Carlo Simulation Engine

To eliminate single-point estimation bias in deterministic DCF models, `src/risk/monte_carlo.py` executes $M = 10,000$ stochastic trials per valuation run:

1. **Parameter Distributions:**
   * **Revenue CAGR ($g_{\text{rev}}$):** Perturbed via Triangular or Normal distribution $\mathcal{N}(\mu_g, \sigma_g^2)$.
   * **Operating Margin ($\text{EBIT}\%$):** Modeled via Beta-PERT distribution bounded by historical min/max industry margins.
   * **WACC:** Sampled from $\mathcal{N}(\mu_{\text{WACC}}, \sigma_{\text{WACC}}^2)$ truncated at $g_{\infty} + 1.5\%$ to prevent terminal denominator singularities.
2. **Cholesky Correlation Structure:**
   Correlated random draws are generated via Cholesky decomposition ($\mathbf{L}\mathbf{L}^T = \mathbf{\Sigma}$) so that high-growth scenarios realistically reflect capital reinvestment requirements.
3. **Output Percentiles & Tail Risk Metrics:**
   * Reports 10th, 25th, 50th (Median), 75th, and 90th percentile intrinsic share prices alongside the probability of margin-of-safety violation ($P(P_0 < P_{\text{market}})$).
   * Computes Historical & Parametric **Value at Risk ($\text{VaR}_{95\%}$)** and **Expected Shortfall ($\text{CVaR}_{95\%}$)** on daily log returns $r_t = \ln(P_t / P_{t-1})$.

---

## 7. Remote Compute & SSH Execution Workflow (Colab / Orca)

For heavy Monte Carlo simulations or multi-ticker batch backtests, CapitalPulse supports remote execution on cloud GPUs/CPUs while maintaining local IDE editing via SSH tunneling.

### Cloud Host Initialization (Google Colab / Remote Container)
```bash
# Install OpenSSH and Cloudflare Tunnel binary
apt-get update -qq && apt-get install -y -qq openssh-server
wget -q https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 -O /usr/local/bin/cloudflared
chmod +x /usr/local/bin/cloudflared

# Configure SSH daemon and start reverse tunnel
mkdir -p /var/run/sshd
echo 'root:<YOUR_STRONG_PASSWORD>' | chpasswd
sed -i 's/#PermitRootLogin prohibit-password/PermitRootLogin yes/' /etc/ssh/sshd_config
service ssh start
cloudflared tunnel --url ssh://localhost:22
```

### Local SSH Client Configuration (`~/.ssh/config`)
```text
Host capitalpulse-remote
    HostName <GENERATED_ID>.trycloudflare.com
    User root
    ProxyCommand cloudflared access ssh --hostname %h
    ServerAliveInterval 30
    ServerAliveCountMax 5
```

### Persistent Workspace Sync
Mount persistent storage or clone directly inside the remote workspace, ensuring `data/` and `.env` remain excluded from version control:
```bash
git clone https://github.com/satriazoid/capital-pulse.git
cd capital-pulse
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

---

## 8. Testing, Validation & Quality Assurance

All core financial modules in `src/` are verified using `pytest` before merging into `main`:

* **Accounting Identity Checks (`tests/test_schemas.py`):** Asserts $\text{Assets} = \text{Liabilities} + \text{Equity}$ within floating-point tolerance ($\epsilon = 10^{-4}$) on all ingested balance sheets.
* **Known-Value Valuation Benchmarks (`tests/test_dcf.py`):** Validates `dcf.py` and `wacc.py` against textbook corporate finance test cases (e.g., Damodaran reference spreadsheets) to guarantee zero formula drift.
* **Boundary & Edge-Case Guards (`tests/test_ratios.py`):** Verifies graceful handling of negative book equity, zero interest expense (debt-free firms), and negative earnings without `ZeroDivisionError` or silent `NaN` propagation.

Run the full verification suite:
```bash
pytest -v --cov=src --cov-report=term-missing
```

---

## 9. Operational Runbooks & Git Governance

### 9.1 Standard Execution Pipeline
```bash
# 1. Activate centralized environment
source .venv/bin/activate

# 2. Run full valuation & Monte Carlo pipeline for a target ticker
python -m src.main --ticker BBCA.JK --config config/assumptions_idx.yaml --simulations 10000 --export-pdf
```

### 9.2 Conventional Commit Specification
All commits to `satriazoid/capital-pulse` must adhere to scoped Conventional Commits:
* `feat(valuation): implement residual income model alongside FCFF DCF`
* `feat(risk): add Cholesky-correlated Monte Carlo parameter sampling`
* `fix(processing): resolve TTM alignment for companies with non-December fiscal year-end`
* `perf(monte-carlo): vectorize 10k DCF trial discounting in NumPy`
* `test(ratios): add edge-case tests for negative shareholders equity`
* `docs(wiki): formalize WACC synthetic credit spread lookup table`

### 9.3 Release & Artifact Policy
* Never commit `.venv/`, `data/raw/`, `data/processed/`, `.env`, or large binary `.pkl`/`.parquet` artifacts.
* Only final, lightweight executive summaries (`.md`) and static publication figures (`.png`/`.svg`) intended for portfolio presentation may be tracked inside `reports/`.
