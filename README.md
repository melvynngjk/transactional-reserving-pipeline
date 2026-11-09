# Transactional Reserving Pipeline & IBNR Estimation Engine

A P&C claims reserving engine built from scratch in Python: **raw claim transactions → validated data → loss triangles → Chain Ladder and Bornhuetter-Ferguson → reserves and IBNR**.

It is tested twice: on simulated Singapore commercial motor data where the true answer is known, and on real US commercial auto data where the actual outcome is known. Singapore market context comes from MAS insurance statistics.

**→ Start with the walkthrough notebook: [`notebooks/reserving_walkthrough.ipynb`](notebooks/reserving_walkthrough.ipynb)**

---

## Headline results

| Test | Result |
|---|---|
| **Mock Singapore commercial motor** (2,880 claims, true reserve known) | Selected reserve within **+1.3%** of the truth. The paid Chain Ladder alone was **−38%** |
| **Real US commercial auto** (CAS / NAIC Schedule P, 1998–2007) | Bornhuetter-Ferguson within **−7%** of the actual outcome. The insurer's own booked reserve was **−37%** |
| **Validation** | From-scratch Chain Ladder matches the `chainladder` Python package exactly |
| **Singapore context** (MAS, 2021–2025) | Motor is ~20% of general insurance premiums, with an incurred loss ratio of ~63% (all lines ~50%) |

![Method comparison](outputs/method_comparison.png)

---

## The business problem

An insurer must hold money today for claims it will pay in the future, including accidents that have already happened but have not yet been reported (**IBNR**), and reported claims whose cost is still under-estimated (**IBNER**). Estimating that reserve is the core task of a P&C reserving actuary.

Key identities used throughout:

| Identity | Meaning |
|---|---|
| Incurred − Paid | Case reserves held on known claims |
| Ultimate − Incurred | IBNR (unreported claims + under-estimated reported claims) |
| Ultimate − Paid | Total reserve still to pay |

---

## Pipeline

```mermaid
flowchart LR
    A[Raw claim transactions<br/>dates as text] --> B[Validate & parse<br/>prepare_data.py]
    B --> C[Paid & incurred triangles<br/>triangles.py]
    C --> D[Chain Ladder · BF · selection<br/>chain_ladder.py]
    D --> E[Reserves, IBNR, charts<br/>charts.py]
    F[CAS Schedule P triangles] --> C
    G[MAS industry statistics] --> H[Market context &<br/>expected loss ratio]
    H --> D
```

The engine has **two entry points**: transaction-level data (the mock claims system export) and already-aggregated triangles (the CAS data). The same functions are used for both, unchanged.

---

## Data

### 1. Simulated Singapore commercial motor book (`src/generate_mock_data.py`)

Each claim's **full life** is simulated, including payments after the valuation date (31 Dec 2025). Everything after that date is then hidden, so the reserving methods see only what an insurer would know, and their estimates can be marked against the **true** answer.

| Assumption | Value |
|---|---|
| Accident years | 2018–2025 (8×8 triangle), valued 31 Dec 2025 |
| Claim counts | Poisson; 300 expected in 2018, growing 5% a year |
| Reporting delay | Mixture: 90% routine (exponential, mean 20 days), 10% late-notified (mean 180 days) |
| Claim size | Lognormal (median $5,000, σ = 1.0); 2% large losses × 10–20 |
| Initial case reserve | Ultimate × lognormal factor (median 0.85) → reserves start ~11% too low |
| Settlement | Exponential from report date: mean 180 days (ordinary), 900 days (large) |
| Payments | 1–3 instalments (ordinary), 3–4 (large); split randomly, reconciled to the cent |
| Segment | 60% Fleet, 40% Non-Fleet |

The data uses a **claims table + transactions table** structure, like a real claims system. Case reserves are stored as movements, so the sum of all rows is incurred and the sum of payment rows is paid. A fixed random seed makes every number reproducible.

**Result:** 2,880 claims, 13,219 known transactions, 32 claims unreported at the valuation date. True total reserve: **$3.66M**.

### 2. Real data: CAS Loss Reserve Database (US commercial auto)

NAIC Schedule P data compiled by the Casualty Actuarial Society, accident years 1998–2007, with 10 years of development per accident year. The upper triangle is what was known at end-2007; the rest shows what was actually paid later.

### 3. Singapore market context: MAS insurance statistics

MAS General Industry Data 2025 (tables AG 2 and AG 5). MAS publishes **calendar-year** totals by line of business, not accident-year development data, and motor is a single line. So no Singapore triangle can be built from public data. The MAS figures are used for market context and as the source of the 63% expected loss ratio in the BF method.

---

## Method

1. **Data preparation:** parse dates with an explicit format, run data quality checks (missing dates, report before accident, transaction before report, future-dated transactions, negative payments), and assign each transaction an accident year and development year (calendar-year convention, so each diagonal is a year-end valuation).
2. **Triangles:** pivot to accident year × development year, complete the grid, accumulate, then blank out future cells. A past cell with no activity is a **known zero**; a future cell is **unknown**.
3. **Chain Ladder:** vectorised link ratios, volume-weighted age-to-age factors, cumulative development factors, ultimates = latest diagonal × CDF. Run on both paid and incurred triangles.
4. **Bornhuetter-Ferguson:** ultimate = actual to date + premium × expected loss ratio × (1 − 1/CDF).
5. **Selection:** one method per accident year, chosen by diagnostics rather than by matching the answer.
6. **Large vs attritional split:** claims with incurred above $50k reserved separately, presented as a range.

---

## Results on the mock data

| Method | Total reserve | Error vs truth |
|---|---|---|
| Paid Chain Ladder | $2.27M | −38.0% |
| Incurred Chain Ladder | $3.91M | +7.0% |
| Paid BF | $2.53M | −30.7% |
| Incurred BF | $3.91M | +6.8% |
| **Selected** (incurred CL 2018–2024, paid BF 2025) | **$3.70M** | **+1.3%** |
| True | $3.66M | |

**Why the paid Chain Ladder failed:** for 2022–2024 its reserve fell *below* the case reserves the handlers already held. Recent years had more money tied up in open (mostly large) claims than older years had at the same age, and paid data cannot see open claims. The incurred Chain Ladder uses the handlers' case reserves, so it can.

### How the method was chosen for each accident year

| Question | Why it matters | In this data |
|---|---|---|
| How mature is the year? | Little data → Chain Ladder magnifies noise | 2025 → BF |
| Is case reserving consistent? | The incurred Chain Ladder relies on it | Handlers consistently ~11% low → incurred works |
| Has payment speed changed? | The paid Chain Ladder relies on it | Recent 1→2 ratios jumped; paid reserves below case O/S → avoid paid CL |
| Is the development pattern stable? | Volatile ratios → weaker averages | 3→4 ratios range 1.001–1.079 |
| Large or unusual claims? | One claim can distort a factor | AY2022 → reserve large claims separately |
| How reliable is the expected loss ratio? | BF is only as good as its ELR | 63% from MAS; actual years ranged 55–68% |
| Do the methods agree? | If not, investigate before selecting | Paid vs incurred differed by $1.6M → led to the case reserve finding |

*Honesty note:* the incurred-over-paid choice for 2018–2024 is justified without hindsight. Choosing paid BF over incurred BF for 2025 is not clear-cut ($2.03M vs $2.25M); with hindsight, paid BF was closer.

![Development curves](outputs/development_curves.png)

![Link ratios](outputs/link_ratios.png)

### Large vs attritional claims

A $50,000 threshold separates **62 claims (2.2% of claims, 26% of incurred)**.

- Without them, development is much smoother: paid growth from age 3→4 falls from 2.4% to 0.5%. Most late development comes from large claims.
- Attritional reserve (incurred Chain Ladder): $2.01M. Large claims: **$1.50M–$1.94M** (low = case reserves only; high = incurred Chain Ladder on thin data). Total range **$3.50M–$3.95M** brackets the true $3.66M. The conclusion holds at a $100k threshold too.
- **AY2022 is under-reserved by every method** (~$0.18M vs $0.34M true): some large claims' case reserves ran out while the claims were still open. No triangle method can see money that is not recorded; in practice this is caught by individual review of open large claims.

---

## Results on real data (US commercial auto)

**Data quality:** only **17 of 157** insurers (11%) passed basic checks (complete 10×10 data, premium in every year, cumulative paid that never falls). The analysis uses the largest clean insurer, State Farm Mutual Group.

Commercial auto here has a much **longer tail** than the mock motor book: only ~33% of 10-year paid emerges in year 1 (mock: ~58%), and it is still developing at year 10, because liability claims take years to settle.

| Estimate at end-2007 | Total reserve ($M) | Error vs actual |
|---|---|---|
| Paid Chain Ladder | 335.9 | −16.4% |
| Incurred Chain Ladder | 347.3 | −13.6% |
| Paid BF (ELR 68.9% from own 1998–2002 experience) | 372.5 | −7.3% |
| Incurred BF | 372.7 | −7.2% |
| Insurer's booked reserve (case + IBNR) | 253.1 | −37.0% |
| **Actual** (paid by year 10) | **401.7** | |

**Interpretation:** every estimate fell short, so later development was worse than the historical pattern. Volume growth does not explain this, since the Chain Ladder works on ratios; plausible causes include claims inflation, slower settlement and weakening case reserve adequacy. BF did best because its expected loss ratio anchored the youngest years. The booked reserve looks low with hindsight, but the 2007 triangle gave no warning and reserves are estimated within a range; the data shows the outcome, not the reasons for it.

---

## Singapore motor market (MAS)

| Year | Motor gross premiums ($M) | Share of general premiums | Motor loss ratio | All lines loss ratio |
|---|---|---|---|---|
| 2021 | 1,159 | 24.6% | 57.9% | 50.2% |
| 2022 | 1,067 | 20.6% | 65.7% | 47.9% |
| 2023 | 1,091 | 19.6% | 63.1% | 48.6% |
| 2024 | 1,208 | 20.3% | 62.4% | 51.7% |
| 2025 | 1,279 | 19.6% | 63.0% | 50.3% |

![Singapore motor context](outputs/mas_motor_context.png)

---

## Controls and validation

- **Known-answer testing:** the mock data's hidden future gives a true reserve to mark every method against.
- **Package cross-check:** paid Chain Ladder ultimates match `chainladder.Chainladder()` exactly.
- **Reconciliations (automated `assert` checks):** every claim's payments equal its ultimate cost; case reserves net to zero on settlement; claims hidden by the valuation cut equal the IBNR claim count; triangle diagonals equal paid and incurred to date.
- **Step-by-step build:** logic tested on one hand-worked claim, then packaged into functions and regression-tested against the step-by-step result.
- **Reproducibility:** fixed random seed, pinned `requirements.txt`, virtual environment.

---

## Limitations

- The mock data is simplified: no claims inflation, reopened claims, recoveries, or mid-life case reserve increases (so a reserve can run out while a claim is open). Parameters are illustrative, not calibrated to Singapore data.
- Large claims are classified using incurred at the valuation date; claims that become large later stay in the attritional group.
- Development factors at the oldest ages rest on one or two accident years; a tail factor of 1.0 is assumed for the mock data.
- For the CAS data, "actual" is paid after 10 years, not the final cost.
- MAS public data allows market context only, not accident-year development analysis.

**Possible extensions:** Cape Cod and Benktander methods, Mack's model for reserve uncertainty, claims inflation and reopened claims in the simulator, and the remaining clean CAS insurers.

---

## Repository structure

```
transactional-reserving-pipeline/
├── README.md
├── requirements.txt
├── notebooks/
│   └── reserving_walkthrough.ipynb   ← the full analysis as a story
├── src/
│   ├── generate_mock_data.py         ← claim simulator and true reserves
│   ├── prepare_data.py               ← load, validate, label transactions
│   ├── triangles.py                  ← paid / incurred triangles, reconciliation
│   ├── chain_ladder.py               ← Chain Ladder, BF, selection, large-claim split
│   ├── charts.py                     ← diagnostic charts
│   └── real_data.py                  ← CAS commercial auto + MAS context
├── data/
│   ├── mock_transactions.csv
│   └── true_reserves_by_ay.csv
└── outputs/                          ← triangles, factors, reserves, charts
```

---

## How to run

Requires **Python 3.11**.

```bash
git clone https://github.com/melvynngjk/transactional-reserving-pipeline.git
cd transactional-reserving-pipeline
python -m venv .venv
.venv\Scripts\activate            # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
```

Run the pipeline in order:

```bash
python src/generate_mock_data.py   # simulate claims, save data/ and true reserves
python src/prepare_data.py         # data quality report
python src/triangles.py            # build and reconcile triangles
python src/chain_ladder.py         # reserves by method, selection, large-claim split
python src/charts.py               # save charts to outputs/
python src/real_data.py            # CAS and MAS analysis (needs the files below)
```

**External data** (not stored in this repository; download from the official sources):

| File | Save as | Source |
|---|---|---|
| Commercial Auto data set, 1998–2007 | `data/cas/comauto_pos_98-07.csv` | [CAS Loss Reserving Data (NAIC Schedule P)](https://www.casact.org/publications-research/research/research-resources/loss-reserving-data-pulled-naic-schedule-p) |
| General Industry Data 2025 | `data/mas/General_Industry_Data_2025.xlsx` | [MAS Insurance Statistics 2021–2025](https://www.mas.gov.sg/statistics/insurance-statistics/annual-statistics/insurance-statistics-2021-2025) |

---

## References

- Friedland, J. *Estimating Unpaid Claims Using Basic Techniques*. Casualty Actuarial Society.
- Casualty Actuarial Society, *Loss Reserving Data Pulled from NAIC Schedule P*.
- Monetary Authority of Singapore, *Insurance Statistics*.
- [`chainladder-python`](https://github.com/casact/chainladder-python), used for validation.

---

*Melvyn Ng Jun Kang · Actuarial candidate (SOA Exam P passed, SOA Exam FM in progress), Singapore · [LinkedIn](https://www.linkedin.com/)*
