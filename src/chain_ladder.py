"""
Project ultimate claims and reserves with the Chain Ladder and Bornhuetter-Ferguson methods.

Steps:
    1. Build paid and incurred triangles (prepare_data.py, triangles.py).
    2. Chain Ladder (volume-weighted, all years) on both triangles.
    3. Bornhuetter-Ferguson on both, using premium x expected loss ratio.
    4. Select one method per accident year; compare with the true reserves (mock data only).
    5. Split large vs attritional claims; give a reserve range (low = case O/S, high = CL).
    6. Save development factors, the reserve summary and the large-claim split to outputs/.
"""

import numpy as np
import pandas as pd

from generate_mock_data import (ANNUAL_GROWTH, BASE_CLAIM_COUNT, FIRST_ACCIDENT_YEAR,
                                LARGE_LOSS_PROB, LARGE_MULTIPLIER_RANGE,
                                SEVERITY_MEDIAN, SEVERITY_SIGMA)
from prepare_data import DATA_DIR, add_development_periods, load_transactions, validate
from triangles import OUTPUT_DIR, build_triangle, latest_diagonal

ELR = 0.63                             # Singapore motor incurred loss ratio, MAS table AG 5 (2022-2025: ~62-66%)
TAIL = 1.0                             # no development beyond the last observed age (short-tail motor)
DEFAULT_METHOD = "Inc_CL"              # incurred CL: uses case reserve knowledge on open claims
SELECTION_OVERRIDES = {2025: "Paid_BF"}  # least mature year: BF avoids magnifying sparse data
LARGE_THRESHOLD = 50_000               # claim incurred to date; near a natural break (62 claims, ~26% of incurred)


def chain_ladder(tri, tail=TAIL):
    """Volume-weighted Chain Ladder on a cumulative triangle. Returns (factors, cdf, results)."""
    dev = tri.columns

    factors = {}
    for d in dev[:-1]:
        has_next = tri[d + 1].notna()
        factors[d] = tri.loc[has_next, d + 1].sum() / tri.loc[has_next, d].sum()
    factors = pd.Series(factors)

    cdf = factors[::-1].cumprod()[::-1] * tail
    cdf[dev[-1]] = tail

    latest = latest_diagonal(tri)
    age = tri.notna().sum(axis=1)
    results = pd.DataFrame({"Latest": latest, "Age": age, "CDF": age.map(cdf)})
    results["Ultimate"] = results["Latest"] * results["CDF"]
    return factors, cdf, results


def bornhuetter_ferguson(latest, cdf_by_year, premium, elr=ELR):
    """BF ultimate = latest actual + premium x ELR x (1 - 1/CDF)."""
    return latest + premium * elr * (1 - 1 / cdf_by_year)


def mock_premium(accident_years, elr=ELR):
    """Earned premium priced so the expected loss ratio equals ELR (mock data only)."""
    expected_severity = SEVERITY_MEDIAN * np.exp(SEVERITY_SIGMA ** 2 / 2) * (
        (1 - LARGE_LOSS_PROB) + LARGE_LOSS_PROB * np.mean(LARGE_MULTIPLIER_RANGE))
    expected_count = BASE_CLAIM_COUNT * ANNUAL_GROWTH ** (np.asarray(accident_years) - FIRST_ACCIDENT_YEAR)
    return pd.Series(expected_count * expected_severity / elr, index=accident_years)


def run_methods(paid_tri, inc_tri, premium):
    """Reserves (ultimate - paid) by method, plus the selected reserve per accident year."""
    paid_latest = latest_diagonal(paid_tri)
    f_paid, _, res_paid = chain_ladder(paid_tri)
    f_inc, _, res_inc = chain_ladder(inc_tri)

    reserves = pd.DataFrame({
        "Paid_CL": res_paid["Ultimate"] - paid_latest,
        "Inc_CL":  res_inc["Ultimate"] - paid_latest,
        "Paid_BF": bornhuetter_ferguson(paid_latest, res_paid["CDF"], premium) - paid_latest,
        "Inc_BF":  bornhuetter_ferguson(res_inc["Latest"], res_inc["CDF"], premium) - paid_latest,
    })

    method = pd.Series(DEFAULT_METHOD, index=reserves.index)
    for ay, m in SELECTION_OVERRIDES.items():
        method[ay] = m
    reserves["Selected"] = [reserves.loc[ay, m] for ay, m in method.items()]

    factors = pd.DataFrame({"Paid": f_paid, "Incurred": f_inc})
    return reserves, method, factors


def large_attritional_split(df, threshold=LARGE_THRESHOLD):
    """Attritional reserve (incurred CL) plus a low-high range for large claims.

    Low  = large-claim case O/S only; High = incurred CL on large claims (thin data).
    Claims are classified by incurred as at the valuation date.
    """
    claim_incurred = df.groupby("Claim_ID")["Transaction_Amount"].sum()
    is_large = df["Claim_ID"].isin(claim_incurred.index[claim_incurred > threshold])

    parts = {}
    for name, data in [("Att", df.loc[~is_large]), ("Lrg", df.loc[is_large])]:
        paid_latest = latest_diagonal(build_triangle(data.loc[data["Transaction_Type"] == "Payment"]))
        _, _, res = chain_ladder(build_triangle(data))
        parts[name] = {"CL": res["Ultimate"] - paid_latest, "OS": res["Latest"] - paid_latest}

    split = pd.DataFrame({
        "Attritional": parts["Att"]["CL"],
        "Large_Low":   parts["Lrg"]["OS"],
        "Large_High":  parts["Lrg"]["CL"],
    })
    split["Total_Low"] = split["Attritional"] + split["Large_Low"]
    split["Total_High"] = split["Attritional"] + split["Large_High"]
    return split


def main():
    df = load_transactions()
    validate(df)
    df = add_development_periods(df)

    paid_tri = build_triangle(df.loc[df["Transaction_Type"] == "Payment"])
    inc_tri = build_triangle(df)
    premium = mock_premium(paid_tri.index)

    reserves, method, factors = run_methods(paid_tri, inc_tri, premium)

    truth = pd.read_csv(DATA_DIR / "true_reserves_by_ay.csv", index_col=0).drop("Total")
    truth.index = truth.index.astype(int)
    reserves["True"] = truth["True_Total_Reserve"]

    OUTPUT_DIR.mkdir(exist_ok=True)
    factors.round(6).to_csv(OUTPUT_DIR / "development_factors.csv")
    reserves.assign(Selected_Method=method).round(2).to_csv(OUTPUT_DIR / "reserve_summary.csv")

    table = reserves / 1000
    table.loc["Total"] = table.sum()
    totals = reserves.sum()
    error_pct = ((totals - totals["True"]) / totals["True"] * 100).drop("True")

    print("Volume-weighted development factors:")
    print(factors.round(4).to_string())
    print("\nReserves by method ($000s):")
    print(table.round(0).to_string())
    print(f"\nSelection: {DEFAULT_METHOD} for all years, overrides {SELECTION_OVERRIDES}")
    print("Total reserve error vs truth (%):")
    print(error_pct.round(1).to_string())

    split = large_attritional_split(df)
    split["True"] = truth["True_Total_Reserve"]
    split.round(2).to_csv(OUTPUT_DIR / "large_claim_split.csv")
    print(f"\nLarge vs attritional split (threshold ${LARGE_THRESHOLD:,}), totals $000s:")
    print((split.sum() / 1000).round(0).to_string())


if __name__ == "__main__":
    main()