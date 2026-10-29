"""
Diagnostic charts for the reserving pipeline, saved as PNGs to outputs/.

    development_curves.png  - cumulative paid and incurred by accident year
    link_ratios.png         - paid link ratios against the selected factors
    method_comparison.png   - reserves by method vs the true reserves (mock data only)
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from chain_ladder import mock_premium, run_methods
from prepare_data import DATA_DIR, add_development_periods, load_transactions, validate
from triangles import OUTPUT_DIR, build_triangle

# Accident-year colours (fixed order, colour-blind-checked) and chart chrome
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100",
          "#e87ba4", "#008300", "#6250d6", "#e34948"]
INK, INK_2, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#fcfcfb"
UNDER, OVER = "#e34948", "#2a78d6"


def apply_style():
    """Set a consistent, recessive chart style for every figure."""
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
        "axes.edgecolor": GRID, "axes.labelcolor": INK_2, "text.color": INK,
        "xtick.color": MUTED, "ytick.color": MUTED,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False,
        "font.size": 10, "axes.titlesize": 12, "axes.titleweight": "bold",
        "lines.linewidth": 2,
    })


def plot_development_curves(paid_tri, inc_tri):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    for ax, tri, title in zip(axes, [paid_tri, inc_tri], ["Cumulative paid", "Cumulative incurred"]):
        for i, ay in enumerate(tri.index):
            ax.plot(tri.columns, tri.loc[ay] / 1e6, marker="o", markersize=5,
                    color=SERIES[i], label=str(ay))
        ax.set_title(title)
        ax.set_xlabel("Development year")
        ax.set_xticks(tri.columns)
    axes[0].set_ylabel("$ millions")
    axes[1].legend(title="Accident year", frameon=False, loc="lower right", ncol=2)
    fig.tight_layout()
    return fig


def plot_link_ratios(paid_tri, factors):
    link = (paid_tri.shift(-1, axis=1) / paid_tri).iloc[:, :-1]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5), gridspec_kw={"width_ratios": [1, 2]})

    for i, ay in enumerate(link.index):
        ax1.scatter(ay, link.loc[ay, 1], s=60, color=SERIES[i], zorder=3)
    ax1.axhline(factors.loc[1, "Paid"], color=INK_2, linestyle="--", linewidth=1.5)
    ax1.text(link.index[0], factors.loc[1, "Paid"], f" Selected {factors.loc[1, 'Paid']:.3f}",
             va="bottom", color=INK_2)
    ax1.set_title("Paid link ratio, age 1 → 2")
    ax1.set_xlabel("Accident year")
    ax1.set_ylabel("Link ratio")

    for i, ay in enumerate(link.index[:-1]):
        x = np.arange(2, 8) + (i - 3.5) * 0.08
        ax2.scatter(x, link.loc[ay, 2:7], s=40, color=SERIES[i], label=str(ay), zorder=3)
    for d in range(2, 8):
        ax2.hlines(factors.loc[d, "Paid"], d - 0.35, d + 0.35, color=INK, linewidth=2)
    ax2.annotate("AY2022: large claims", xy=(3.04, link.loc[2022, 3]), xytext=(4.2, 1.07),
                 arrowprops=dict(arrowstyle="->", color=INK_2), color=INK_2)
    ax2.set_xticks(range(2, 8), [f"{d}→{d+1}" for d in range(2, 8)])
    ax2.set_title("Paid link ratios, later ages (black bar = selected factor)")
    ax2.set_xlabel("Development period")
    ax2.legend(title="Accident year", frameon=False, ncol=2)
    fig.tight_layout()
    return fig


def plot_method_comparison(reserves):
    show = reserves.loc[2022:2025] / 1e6
    bars = [("Paid_CL", "Paid CL", "#c3c2b7"),
            ("Inc_CL", "Incurred CL", "#898781"),
            ("Paid_BF", "Paid BF", "#2a78d6")]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5), gridspec_kw={"width_ratios": [3, 2]})

    x = np.arange(len(show))
    w = 0.25
    for k, (col, name, colour) in enumerate(bars):
        ax1.bar(x + (k - 1) * w, show[col], width=w * 0.92, color=colour, label=name, zorder=3)
    ax1.hlines(show["True"], x - 0.4, x + 0.4, color=INK, linewidth=2.5, label="True reserve", zorder=4)
    ax1.set_xticks(x, show.index.astype(str))
    ax1.set_xlabel("Accident year")
    ax1.set_ylabel("$ millions")
    ax1.set_title("Reserve by accident year vs truth")
    ax1.legend(frameon=False)

    totals = reserves.sum()
    error = ((totals - totals["True"]) / totals["True"] * 100).drop("True")
    names = {"Paid_CL": "Paid CL", "Inc_CL": "Incurred CL", "Paid_BF": "Paid BF",
             "Inc_BF": "Incurred BF", "Selected": "Selected"}
    ax2.barh([names[m] for m in error.index], error,
             color=np.where(error < 0, UNDER, OVER), zorder=3)
    ax2.axvline(0, color=INK_2, linewidth=1)
    for y, v in enumerate(error):
        ax2.text(v + (1 if v >= 0 else -1), y, f"{v:+.1f}%", va="center",
                 ha="left" if v >= 0 else "right", color=INK)
    ax2.invert_yaxis()
    ax2.set_xlim(-48, 20)
    ax2.grid(axis="y", visible=False)
    ax2.set_title("Total reserve error vs truth")
    ax2.set_xlabel("% error (red = under-reserved)")
    fig.tight_layout()
    return fig


def main():
    apply_style()

    df = load_transactions()
    validate(df)
    df = add_development_periods(df)
    paid_tri = build_triangle(df.loc[df["Transaction_Type"] == "Payment"])
    inc_tri = build_triangle(df)
    reserves, _, factors = run_methods(paid_tri, inc_tri, mock_premium(paid_tri.index))

    truth = pd.read_csv(DATA_DIR / "true_reserves_by_ay.csv", index_col=0).drop("Total")
    truth.index = truth.index.astype(int)
    reserves["True"] = truth["True_Total_Reserve"]

    OUTPUT_DIR.mkdir(exist_ok=True)
    charts = {
        "development_curves.png": plot_development_curves(paid_tri, inc_tri),
        "link_ratios.png":        plot_link_ratios(paid_tri, factors),
        "method_comparison.png":  plot_method_comparison(reserves),
    }
    for filename, fig in charts.items():
        fig.savefig(OUTPUT_DIR / filename, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print("Saved", OUTPUT_DIR / filename)


if __name__ == "__main__":
    main()