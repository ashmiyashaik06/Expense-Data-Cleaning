"""
Expense Data Cleaning & Exploratory Analysis
Run: python expense_analysis.py
Dependencies: pandas, numpy, matplotlib
"""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE_DIR = Path(__file__).resolve().parent

def clean_expenses(input_path, output_path):
    """Clean raw expense records and save the cleaned dataset.

    Rules:
    1. Remove duplicate business transactions (Date, Category, Description, Amount).
    2. Standardize category text (trim spaces and title case).
    3. Replace missing categories with 'Uncategorized'.
    4. Convert dates and amounts to usable data types.
    5. Remove rows with invalid/missing dates or negative/missing-unrecoverable amounts.
    6. Fill missing amounts with the median of valid, non-negative amounts.
       Zero is accepted as a valid boundary value.
    """
    df = pd.read_csv(input_path)

    required = {"Expense_ID", "Date", "Category", "Description", "Amount"}
    missing_columns = required - set(df.columns)
    if missing_columns:
        raise ValueError(f"Missing required columns: {sorted(missing_columns)}")

    original_count = len(df)
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df["Amount"] = pd.to_numeric(df["Amount"], errors="coerce")
    df["Category"] = df["Category"].fillna("Uncategorized").astype(str).str.strip()
    df["Category"] = df["Category"].replace("", "Uncategorized").str.title()
    df["Description"] = df["Description"].fillna("No description").astype(str).str.strip()

    # Drop duplicate transactions, ignoring the unique record ID.
    duplicate_subset = ["Date", "Category", "Description", "Amount"]
    duplicate_count = int(df.duplicated(subset=duplicate_subset, keep="first").sum())
    df = df.drop_duplicates(subset=duplicate_subset, keep="first").copy()

    # Missing amount is imputed with median from valid non-negative values.
    valid_amounts = df.loc[df["Amount"].notna() & (df["Amount"] >= 0), "Amount"]
    if valid_amounts.empty:
        raise ValueError("No valid non-negative amounts available for median imputation.")
    median_amount = float(valid_amounts.median())
    missing_amount_count = int(df["Amount"].isna().sum())
    df["Amount"] = df["Amount"].fillna(median_amount)

    # Invalid or missing dates and negative amounts are not valid expense records.
    invalid_date_count = int(df["Date"].isna().sum())
    negative_amount_count = int((df["Amount"] < 0).sum())
    df = df.dropna(subset=["Date"])
    df = df.loc[df["Amount"] >= 0].copy()

    df["Amount"] = df["Amount"].astype(float)
    df = df.sort_values(["Date", "Expense_ID"]).reset_index(drop=True)
    df.to_csv(output_path, index=False, date_format="%Y-%m-%d")

    report = {
        "original_records": original_count,
        "duplicates_removed": duplicate_count,
        "missing_amounts_imputed": missing_amount_count,
        "invalid_or_missing_dates_removed": invalid_date_count,
        "negative_amount_records_removed": negative_amount_count,
        "cleaned_records": len(df),
        "median_used_for_amount_imputation": median_amount,
    }
    return df, report

def create_category_summary(clean_df, output_csv, chart_path):
    """Create category totals and a labelled bar chart."""
    summary = (clean_df.groupby("Category", as_index=False)["Amount"]
               .sum()
               .sort_values("Amount", ascending=False))
    summary["Amount"] = summary["Amount"].round(2)
    summary.to_csv(output_csv, index=False)

    fig, ax = plt.subplots(figsize=(9, 5.5))
    bars = ax.bar(summary["Category"], summary["Amount"])
    ax.set_title("Total Expenses by Category")
    ax.set_xlabel("Expense Category")
    ax.set_ylabel("Total Amount")
    ax.tick_params(axis="x", rotation=25)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    for bar, value in zip(bars, summary["Amount"]):
        ax.annotate(f"{value:.2f}",
                    (bar.get_x() + bar.get_width()/2, bar.get_height()),
                    ha="center", va="bottom", fontsize=9,
                    xytext=(0, 3), textcoords="offset points")
    fig.tight_layout()
    fig.savefig(chart_path, dpi=160)
    plt.close(fig)
    return summary

def main():
    parser = argparse.ArgumentParser(description="Clean and analyze fictional expense data.")
    parser.add_argument("--input", default=str(BASE_DIR / "expenses.csv"))
    parser.add_argument("--output", default=str(BASE_DIR / "clean.csv"))
    args = parser.parse_args()

    clean_df, report = clean_expenses(args.input, args.output)
    summary = create_category_summary(
        clean_df,
        BASE_DIR / "category_totals.csv",
        BASE_DIR / "category_expenses.png"
    )
    print("CLEANING REPORT")
    for key, value in report.items():
        print(f"{key}: {value}")
    print("\nCATEGORY TOTALS")
    print(summary.to_string(index=False))
    print(f"\nSaved cleaned data to: {args.output}")
    print(f"Saved chart to: {BASE_DIR / 'category_expenses.png'}")

if __name__ == "__main__":
    main()
