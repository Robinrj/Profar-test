"""
convert_projections.py
Converts projections.xlsx (PECOTA) into a clean CSV.
Uses the 50th-percentile (median) sheet as the primary projection.
"""

import pandas as pd

INPUT = "data/projections.xlsx"
OUTPUT = "data/projections.csv"

# Columns too complex for flat CSV; drop them
DROP_COLS = ["comparables", "drp_str"]

def main():
    print(f"Reading {INPUT} ...")
    df = pd.read_excel(INPUT, sheet_name="50", engine="openpyxl")

    # Drop columns that don't translate cleanly to CSV
    df = df.drop(columns=[c for c in DROP_COLS if c in df.columns])

    # Parse datetime if it came in as a string
    if "model_timestamp" in df.columns:
        df["model_timestamp"] = pd.to_datetime(df["model_timestamp"]).dt.date

    print(f"Shape: {df.shape}")
    print(f"Columns: {df.columns.tolist()}")
    df.to_csv(OUTPUT, index=False)
    print(f"Saved: {OUTPUT}")

if __name__ == "__main__":
    main()
