"""
Build cumulative paid and incurred loss triangles from labelled claims transactions.

Steps:
    1. Load, validate and label transactions (prepare_data.py).
    2. Paid triangle from payment rows; incurred triangle from all rows
       (payments + case reserve movements).
    3. Reconcile each latest diagonal to the true position (mock data only).
    4. Save both triangles to outputs/.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from prepare_data import DATA_DIR, add_development_periods, load_transactions, validate

OUTPUT_DIR = Path(__file__).resolve().parent.parent / "outputs"
FIRST_AY = 2018
LAST_AY = 2025


def build_triangle(data, first_ay=FIRST_AY, last_ay=LAST_AY):
    """Cumulative AY x Dev triangle from labelled transactions; future cells are NaN.

    Assumes the valuation date is the end of last_ay (calendar-year development).
    """
    accident_years = range(first_ay, last_ay + 1)
    dev_years = range(1, last_ay - first_ay + 2)

    incr = data.pivot_table(index="Accident_Year", columns="Dev_Year",
                            values="Transaction_Amount", aggfunc="sum")
    incr = incr.reindex(index=accident_years, columns=dev_years).fillna(0)
    cum = incr.cumsum(axis=1)

    calendar_year = np.array(accident_years)[:, None] + np.array(dev_years)[None, :] - 1
    return cum.mask(calendar_year > last_ay)


def latest_diagonal(tri):
    """Most recent known value for each accident year (the valuation-date position)."""
    return tri.ffill(axis=1).iloc[:, -1]


def reconcile(paid_tri, inc_tri, truth_path=DATA_DIR / "true_reserves_by_ay.csv"):
    """Check latest diagonals against the generator's true position (mock data only)."""
    truth = pd.read_csv(truth_path, index_col=0).drop("Total")
    truth.index = truth.index.astype(int)

    recon = pd.DataFrame({
        "Paid_Triangle":     latest_diagonal(paid_tri),
        "Paid_Truth":        truth["Paid_to_Date"],
        "Incurred_Triangle": latest_diagonal(inc_tri),
        "Incurred_Truth":    truth["Incurred_to_Date"],
    }).round(0)

    assert ((recon["Paid_Triangle"] - recon["Paid_Truth"]).abs() <= 1).all(), "Paid diagonal mismatch"
    assert ((recon["Incurred_Triangle"] - recon["Incurred_Truth"]).abs() <= 1).all(), "Incurred diagonal mismatch"
    return recon


def main():
    df = load_transactions()
    validate(df)
    df = add_development_periods(df)

    paid_tri = build_triangle(df.loc[df["Transaction_Type"] == "Payment"])
    inc_tri = build_triangle(df)
    reconcile(paid_tri, inc_tri)

    OUTPUT_DIR.mkdir(exist_ok=True)
    paid_tri.round(2).to_csv(OUTPUT_DIR / "paid_triangle.csv")
    inc_tri.round(2).to_csv(OUTPUT_DIR / "incurred_triangle.csv")

    print("Cumulative paid triangle ($000s):")
    print((paid_tri / 1000).round(0).to_string())
    print("\nCumulative incurred triangle ($000s):")
    print((inc_tri / 1000).round(0).to_string())
    print("\nLatest diagonals reconcile to the true position. Triangles saved to", OUTPUT_DIR)


if __name__ == "__main__":
    main()


