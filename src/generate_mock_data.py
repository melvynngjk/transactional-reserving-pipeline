"""
Generate a mock transactional claims dataset for Singapore Commercial Motor.

Simulates the full lifecycle of each claim (reporting, case reserves, payments),
then keeps only the transactions known at the valuation date. The hidden full
history is used to record the true reserves for validating the Chain Ladder.

Outputs:
    data/mock_transactions.csv    - known transactions as at the valuation date
    data/true_reserves_by_ay.csv  - true ultimates and reserves by accident year
"""

from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Assumptions (version 1)
# ---------------------------------------------------------------------------
SEED = 2026
FIRST_ACCIDENT_YEAR = 2018
LAST_ACCIDENT_YEAR = 2025
VALUATION_DATE = pd.Timestamp("2025-12-31")

BASE_CLAIM_COUNT = 300            # expected claims in the first accident year
ANNUAL_GROWTH = 1.05              # expected claim count grows 5% a year

LATE_REPORT_PROB = 0.10           # share of claims notified late
ROUTINE_REPORT_MEAN_DAYS = 20
LATE_REPORT_MEAN_DAYS = 180

FLEET_PROB = 0.60

SEVERITY_MEDIAN = 5000            # lognormal median claim size
SEVERITY_SIGMA = 1.0
LARGE_LOSS_PROB = 0.02
LARGE_MULTIPLIER_RANGE = (10, 20)

RESERVE_FACTOR_MEDIAN = 0.85      # initial case reserve / ultimate (median)
RESERVE_FACTOR_SIGMA = 0.3

SETTLE_MEAN_DAYS = 180            # report to settlement, ordinary claims
LARGE_SETTLE_MEAN_DAYS = 900      # report to settlement, large claims
PAYMENTS_RANGE = (1, 4)           # ordinary claims: 1 to 3 payments
LARGE_PAYMENTS_RANGE = (3, 5)     # large claims: 3 to 4 payments

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


# ---------------------------------------------------------------------------
# Step 1: claims table (one row per claim)
# ---------------------------------------------------------------------------
def build_claims(rng):
    """Create one row per claim: timing, segment, true cost and payment plan."""
    # Claim counts by accident year: Poisson around a growing expected count
    accident_years = np.arange(FIRST_ACCIDENT_YEAR, LAST_ACCIDENT_YEAR + 1)
    expected_claims = BASE_CLAIM_COUNT * ANNUAL_GROWTH ** (accident_years - FIRST_ACCIDENT_YEAR)
    claim_counts = rng.poisson(expected_claims)
    n_claims = claim_counts.sum()

    claims = pd.DataFrame({
        "Claim_ID": [f"C{i:05d}" for i in range(1, n_claims + 1)],
        "Accident_Year": np.repeat(accident_years, claim_counts),
    })

    # Accident date: uniform within the accident year (leap days ignored)
    day_offsets = rng.integers(0, 365, size=n_claims)
    year_start = pd.to_datetime(claims["Accident_Year"].astype(str) + "-01-01", format="%Y-%m-%d")
    claims["Accident_Date"] = year_start + pd.to_timedelta(day_offsets, unit="D")

    # Reporting delay: mixture of routine and late-notified claims
    is_late = rng.random(n_claims) < LATE_REPORT_PROB
    report_delay = np.where(
        is_late,
        rng.exponential(LATE_REPORT_MEAN_DAYS, size=n_claims),
        rng.exponential(ROUTINE_REPORT_MEAN_DAYS, size=n_claims),
    ).round().astype(int)
    claims["Report_Date"] = claims["Accident_Date"] + pd.to_timedelta(report_delay, unit="D")

    # Segment
    claims["Segment"] = np.where(rng.random(n_claims) < FLEET_PROB, "Fleet", "Non-Fleet")

    # True ultimate cost: lognormal severity plus a large-loss group
    base_cost = rng.lognormal(np.log(SEVERITY_MEDIAN), SEVERITY_SIGMA, size=n_claims)
    is_large = rng.random(n_claims) < LARGE_LOSS_PROB
    multiplier = rng.uniform(*LARGE_MULTIPLIER_RANGE, size=n_claims)
    claims["Ultimate_Cost"] = np.where(is_large, base_cost * multiplier, base_cost).round(2)

    # Initial case reserve: handler's first estimate, biased low on average
    estimate_factor = rng.lognormal(np.log(RESERVE_FACTOR_MEDIAN), RESERVE_FACTOR_SIGMA, size=n_claims)
    claims["Initial_Reserve"] = (claims["Ultimate_Cost"] * estimate_factor).round(2)

    # Settlement date and number of payments: large claims settle slower, in more instalments
    settle_delay = np.where(
        is_large,
        rng.exponential(LARGE_SETTLE_MEAN_DAYS, size=n_claims),
        rng.exponential(SETTLE_MEAN_DAYS, size=n_claims),
    ).round().astype(int)
    claims["Settlement_Date"] = claims["Report_Date"] + pd.to_timedelta(settle_delay, unit="D")

    claims["N_Payments"] = np.where(
        is_large,
        rng.integers(*LARGE_PAYMENTS_RANGE, size=n_claims),
        rng.integers(*PAYMENTS_RANGE, size=n_claims),
    )
    return claims


# ---------------------------------------------------------------------------
# Step 2: transactions (one row per payment or case reserve movement)
# ---------------------------------------------------------------------------
TRANSACTION_COLUMNS = ["Claim_ID", "Accident_Date", "Report_Date", "Transaction_Date",
                       "Transaction_Type", "Transaction_Amount", "Segment"]


def generate_transactions(claim, rng):
    """Turn one claim's profile into its full sequence of reserve and payment rows."""
    n = claim["N_Payments"]

    # Payment dates: spread between report and settlement; final payment on settlement date
    fractions = np.sort(rng.uniform(0, 1, size=n - 1))
    fractions = np.append(fractions, 1.0)
    total_days = (claim["Settlement_Date"] - claim["Report_Date"]).days
    payment_dates = claim["Report_Date"] + pd.to_timedelta((fractions * total_days).round(), unit="D")

    # Payment amounts: random split of the ultimate cost, reconciled exactly to the cent
    shares = rng.dirichlet(np.ones(n))
    payment_amounts = (shares * claim["Ultimate_Cost"]).round(2)
    payment_amounts[-1] = round(claim["Ultimate_Cost"] - payment_amounts[:-1].sum(), 2)

    # Rows: reserve set at report date; each payment reduces the reserve (floored at zero);
    # the final payment releases any remaining reserve
    base = {
        "Claim_ID": claim["Claim_ID"],
        "Accident_Date": claim["Accident_Date"],
        "Report_Date": claim["Report_Date"],
        "Segment": claim["Segment"],
    }
    rows = []
    outstanding = claim["Initial_Reserve"]
    rows.append({**base, "Transaction_Date": claim["Report_Date"],
                 "Transaction_Type": "Case_Reserve", "Transaction_Amount": outstanding})

    for i in range(n):
        pay_amount = payment_amounts[i]
        rows.append({**base, "Transaction_Date": payment_dates[i],
                     "Transaction_Type": "Payment", "Transaction_Amount": pay_amount})

        if i == n - 1:
            reserve_change = -outstanding
        else:
            reserve_change = -min(pay_amount, outstanding)
        reserve_change = round(reserve_change, 2)

        if reserve_change != 0:
            rows.append({**base, "Transaction_Date": payment_dates[i],
                         "Transaction_Type": "Case_Reserve", "Transaction_Amount": reserve_change})
        outstanding = round(outstanding + reserve_change, 2)

    return rows


def build_transactions(claims, rng):
    """Generate the full transaction history (including the future) for every claim."""
    all_rows = []
    for _, claim in claims.iterrows():
        all_rows.extend(generate_transactions(claim, rng))
    return pd.DataFrame(all_rows)[TRANSACTION_COLUMNS]


# ---------------------------------------------------------------------------
# Step 3: control checks
# ---------------------------------------------------------------------------
def run_checks(claims, transactions_full, transactions):
    """Reconcile the generated data; stop with an error if anything is wrong."""
    is_pay = transactions_full["Transaction_Type"] == "Payment"
    paid_by_claim = transactions_full.loc[is_pay].groupby("Claim_ID")["Transaction_Amount"].sum()
    reserve_by_claim = transactions_full.loc[~is_pay].groupby("Claim_ID")["Transaction_Amount"].sum()
    true_ultimate = claims.set_index("Claim_ID")["Ultimate_Cost"]

    assert transactions_full["Claim_ID"].nunique() == len(claims), "Some claims are missing"
    assert ((paid_by_claim - true_ultimate).abs() < 0.01).all(), "Paid doesn't match ultimate"
    assert (reserve_by_claim.abs() < 0.01).all(), "Reserves not fully released"

    n_ibnr = (claims["Report_Date"] > VALUATION_DATE).sum()
    n_hidden = transactions_full["Claim_ID"].nunique() - transactions["Claim_ID"].nunique()
    assert n_hidden == n_ibnr, "Hidden claims don't match IBNR count"


# ---------------------------------------------------------------------------
# Step 4: true reserves by accident year (the answers the Chain Ladder is marked against)
# ---------------------------------------------------------------------------
def build_truth(claims, transactions):
    """Summarise true ultimate, paid, incurred and reserves by accident year."""
    known = transactions.assign(Accident_Year=transactions["Accident_Date"].dt.year)
    is_pay = known["Transaction_Type"] == "Payment"

    truth = pd.DataFrame({
        "True_Ultimate":    claims.groupby("Accident_Year")["Ultimate_Cost"].sum(),
        "Paid_to_Date":     known.loc[is_pay].groupby("Accident_Year")["Transaction_Amount"].sum(),
        "Incurred_to_Date": known.groupby("Accident_Year")["Transaction_Amount"].sum(),
    })
    truth["Case_Outstanding"] = truth["Incurred_to_Date"] - truth["Paid_to_Date"]
    truth["True_IBNR"] = truth["True_Ultimate"] - truth["Incurred_to_Date"]
    truth["True_Total_Reserve"] = truth["True_Ultimate"] - truth["Paid_to_Date"]

    truth = truth.round(0)
    truth.loc["Total"] = truth.sum()
    return truth


# ---------------------------------------------------------------------------
# Run the pipeline
# ---------------------------------------------------------------------------
def main():
    rng = np.random.default_rng(SEED)

    claims = build_claims(rng)
    transactions_full = build_transactions(claims, rng)
    transactions = transactions_full.loc[transactions_full["Transaction_Date"] <= VALUATION_DATE]

    run_checks(claims, transactions_full, transactions)
    truth = build_truth(claims, transactions)

    DATA_DIR.mkdir(exist_ok=True)
    transactions.to_csv(DATA_DIR / "mock_transactions.csv", index=False, date_format="%Y-%m-%d")
    truth.to_csv(DATA_DIR / "true_reserves_by_ay.csv")

    print(f"Claims generated:        {len(claims):,}")
    print(f"Transactions (full):     {len(transactions_full):,}")
    print(f"Transactions (known):    {len(transactions):,}")
    print(f"True total reserve:      {truth.loc['Total', 'True_Total_Reserve']:,.0f}")
    print("All checks passed. Files saved to", DATA_DIR)


if __name__ == "__main__":
    main()