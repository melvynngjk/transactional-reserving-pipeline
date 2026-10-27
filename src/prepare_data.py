"""
Load and validate raw claims transactions, then assign triangle coordinates.

Steps:
    1. Load the raw CSV (dates arrive as text).
    2. Parse dates with an explicit format; unreadable dates become NaT.
    3. Run data quality checks (missing dates, date logic, future transactions).
    4. Add Accident_Year and Dev_Year (calendar-year development convention),
       plus report and transaction lags in days as diagnostics.
"""

from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
RAW_FILE = DATA_DIR / "mock_transactions.csv"
VALUATION_DATE = pd.Timestamp("2025-12-31")
DATE_COLS = ["Accident_Date", "Report_Date", "Transaction_Date"]
DATE_FORMAT = "%Y-%m-%d"


def load_transactions(path=RAW_FILE):
    """Load the raw CSV and parse the date columns."""
    df = pd.read_csv(path)
    for col in DATE_COLS:
        df[col] = pd.to_datetime(df[col], format=DATE_FORMAT, errors="coerce")
    return df


def validate(df, valuation_date=VALUATION_DATE):
    """Return a data quality report; stop with an error if any check fails."""
    is_pay = df["Transaction_Type"] == "Payment"
    report = pd.Series({
        "Missing or unreadable dates": int(df[DATE_COLS].isna().sum().sum()),
        "Report before accident":      int((df["Report_Date"] < df["Accident_Date"]).sum()),
        "Transaction before report":   int((df["Transaction_Date"] < df["Report_Date"]).sum()),
        "Transaction after valuation": int((df["Transaction_Date"] > valuation_date).sum()),
        "Negative payments":           int((is_pay & (df["Transaction_Amount"] < 0)).sum()),
    })
    failed = report[report > 0]
    assert failed.empty, f"Data quality checks failed:\n{failed}"
    return report


def add_development_periods(df):
    """Add accident year, development year (calendar convention) and lags in days."""
    df = df.copy()
    df["Accident_Year"] = df["Accident_Date"].dt.year
    df["Dev_Year"] = df["Transaction_Date"].dt.year - df["Accident_Year"] + 1
    df["Report_Lag_Days"] = (df["Report_Date"] - df["Accident_Date"]).dt.days
    df["Txn_Lag_Days"] = (df["Transaction_Date"] - df["Accident_Date"]).dt.days
    return df


def main():
    df = load_transactions()
    report = validate(df)
    df = add_development_periods(df)

    print("Data quality report:")
    print(report.to_string())
    print(f"\nRows: {len(df):,}   Claims: {df['Claim_ID'].nunique():,}")
    print("\nTransactions by development year:")
    print(df["Dev_Year"].value_counts().sort_index().to_string())


if __name__ == "__main__":
    main()
