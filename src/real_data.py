"""
Apply the reserving engine to real data, and summarise the Singapore motor market.

1. CAS Loss Reserve Database (NAIC Schedule P), US commercial auto, accident years 1998-2007:
   screen insurers for data quality, build one insurer's triangles with the same functions
   used on the mock data, and mark every method against what was actually paid by lag 10.
2. MAS General Industry Data: Singapore motor premiums and loss ratios, 2021-2025 (context).

Raw data files are not stored in the repo; download them first (see README):
    data/cas/comauto_pos_98-07.csv
    data/mas/General_Industry_Data_2025.xlsx
"""

import matplotlib.pyplot as plt
import pandas as pd

from chain_ladder import bornhuetter_ferguson, chain_ladder
from charts import INK, INK_2, MUTED, apply_style
from prepare_data import DATA_DIR
from triangles import OUTPUT_DIR, build_triangle, latest_diagonal

CAS_FILE = DATA_DIR / "cas" / "comauto_pos_98-07.csv"
MAS_FILE = DATA_DIR / "mas" / "General_Industry_Data_2025.xlsx"
INSURER = 1767                     # State Farm Mut Grp: largest insurer passing all data checks
FIRST_AY, LAST_AY = 1998, 2007
MATURE_YEARS = range(1998, 2003)   # oldest five accident years: source of the BF expected loss ratio
MOCK_ELR = 0.63                    # ELR used for the mock-data BF (Singapore motor, MAS AG 5)


# ---------------------------------------------------------------------------
# CAS: data quality screen and triangles
# ---------------------------------------------------------------------------
def screen_insurers(raw):
    """Keep insurers with complete 10x10 data, premium > 0 every year and paid that never falls."""
    rows = raw.groupby("GRCODE").size()
    d = raw[raw["GRCODE"].isin(rows.index[rows == 100])]
    d = d.sort_values(["GRCODE", "AccidentYear", "DevelopmentLag"])

    paid_step = d.groupby(["GRCODE", "AccidentYear"])["CumPaidLoss"].diff()
    paid_falls = d.loc[paid_step < 0, "GRCODE"].unique()

    lag1 = d[d["DevelopmentLag"] == 1]
    screen = pd.DataFrame({
        "Name":          lag1.groupby("GRCODE")["GRNAME"].first(),
        "Total_Premium": lag1.groupby("GRCODE")["EarnedPremNet"].sum(),
        "Min_Premium":   lag1.groupby("GRCODE")["EarnedPremNet"].min(),
    })
    screen["Paid_Never_Falls"] = ~screen.index.isin(paid_falls)
    clean = screen[(screen["Min_Premium"] > 0) & screen["Paid_Never_Falls"]]
    return d, clean.sort_values("Total_Premium", ascending=False)


def to_incremental(data, value_col):
    """Turn a cumulative CAS column into incremental amounts in build_triangle's format."""
    out = data[["AccidentYear", "DevelopmentLag"]].rename(
        columns={"AccidentYear": "Accident_Year", "DevelopmentLag": "Dev_Year"})
    out["Transaction_Amount"] = data.groupby("AccidentYear")[value_col].diff().fillna(data[value_col])
    return out


def evaluate_insurer(d, grcode):
    """Run every method on one insurer's triangles; compare with the actual outcome and booked reserve."""
    ins = d[d["GRCODE"] == grcode].copy()
    ins["CaseIncurred"] = ins["IncurredLosses"] - ins["BulkLoss"]   # remove the company's own IBNR

    def tri(col):
        return build_triangle(to_incremental(ins, col), first_ay=FIRST_AY, last_ay=LAST_AY)

    paid_tri, case_tri = tri("CumPaidLoss"), tri("CaseIncurred")
    paid_latest = latest_diagonal(paid_tri)
    premium = ins[ins["DevelopmentLag"] == 1].set_index("AccidentYear")["EarnedPremNet"]

    _, _, r_paid = chain_ladder(paid_tri)
    _, _, r_case = chain_ladder(case_tri)
    elr = r_paid.loc[MATURE_YEARS, "Ultimate"].sum() / premium.loc[MATURE_YEARS].sum()
    actual = ins.pivot_table(index="AccidentYear", columns="DevelopmentLag", values="CumPaidLoss")[10]

    results = pd.DataFrame({
        "Paid_CL":        r_paid["Ultimate"] - paid_latest,
        "Inc_CL":         r_case["Ultimate"] - paid_latest,
        "Paid_BF":        bornhuetter_ferguson(paid_latest, r_paid["CDF"], premium, elr) - paid_latest,
        "Inc_BF":         bornhuetter_ferguson(r_case["Latest"], r_case["CDF"], premium, elr) - paid_latest,
        "Company_Booked": latest_diagonal(tri("IncurredLosses")) - paid_latest,
        "Actual":         actual - paid_latest,
    })
    return results, elr


# ---------------------------------------------------------------------------
# MAS: Singapore motor market context
# ---------------------------------------------------------------------------
def read_ag(sheet, path=MAS_FILE):
    """Read the INDUSTRY block (2021-2025) from an MAS AG table, one row per year."""
    t = pd.read_excel(path, sheet_name=sheet, header=3, usecols="B:Q", nrows=7)
    years = pd.to_numeric(t["Year"], errors="coerce")
    keep = years.between(2021, 2025)
    t = t[keep].drop(columns="Year").astype(float)
    t.index = years[keep].astype(int)
    return t


def mas_context(path=MAS_FILE):
    premiums, loss_ratios = read_ag("AG 2", path), read_ag("AG 5", path)
    return pd.DataFrame({
        "Motor_Premium_m": premiums["Motor"],
        "Motor_Share":     premiums["Motor"] / premiums["Total"],
        "Motor_LR":        loss_ratios["Motor"] / 100,
        "All_Lines_LR":    loss_ratios["Total"] / 100,
    })


def plot_mas_context(mas):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    ax1.bar(mas.index, mas["Motor_Premium_m"], color="#2a78d6", width=0.6, zorder=3)
    for year, v in mas["Motor_Premium_m"].items():
        ax1.text(year, v, f"{v:,.0f}", ha="center", va="bottom", color=INK)
    ax1.set_title("Singapore motor gross premiums ($ millions)")
    ax1.set_xticks(mas.index)

    ax2.plot(mas.index, mas["Motor_LR"] * 100, marker="o", color="#2a78d6", label="Motor")
    ax2.plot(mas.index, mas["All_Lines_LR"] * 100, marker="o", color=MUTED, label="All general lines")
    ax2.axhline(MOCK_ELR * 100, color=INK_2, linestyle="--", linewidth=1,
                label=f"ELR used for mock BF ({MOCK_ELR:.0%})")
    ax2.set_title("Incurred loss ratio (%)")
    ax2.set_xticks(mas.index)
    ax2.set_ylim(40, 70)
    ax2.legend(frameon=False, loc="lower right")

    fig.text(0.01, -0.02, "Source: MAS Insurance Statistics, General Industry Data 2025 (tables AG 2, AG 5), "
             "Singapore Insurance Fund, industry.", color=MUTED, fontsize=8)
    fig.tight_layout()
    return fig


def main():
    plt.switch_backend("Agg")
    apply_style()

    raw = pd.read_csv(CAS_FILE)
    d, clean = screen_insurers(raw)
    results, elr = evaluate_insurer(d, INSURER)

    table = results / 1000
    table.loc["Total"] = table.sum()
    total = results.sum()
    error = ((total - total["Actual"]) / total["Actual"] * 100).drop("Actual")

    print(f"CAS commercial auto insurers: {raw['GRCODE'].nunique()}, passing data checks: {len(clean)}")
    print(f"\n{clean.loc[INSURER, 'Name']} (GRCODE {INSURER}), "
          f"ELR from AY{MATURE_YEARS[0]}-{MATURE_YEARS[-1]}: {elr:.1%}")
    print("Reserves at end-2007 vs actual paid by lag 10 ($ millions):")
    print(table.round(1).to_string())
    print("\nTotal error vs actual (%):")
    print(error.round(1).to_string())

    mas = mas_context()
    print("\nSingapore motor market (MAS, industry):")
    print(mas.round(3).to_string())

    OUTPUT_DIR.mkdir(exist_ok=True)
    results.round(0).to_csv(OUTPUT_DIR / "cas_commercial_auto_results.csv")
    mas.round(4).to_csv(OUTPUT_DIR / "mas_motor_context.csv")
    fig = plot_mas_context(mas)
    fig.savefig(OUTPUT_DIR / "mas_motor_context.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()