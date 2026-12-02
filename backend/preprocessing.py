from pathlib import Path

import numpy as np
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "Dataset" / "cycles.csv"

OUTPUT_PATH = BASE_DIR / "Dataset" / "processed_data.csv"

EOL_THRESHOLD = 80.0


FEATURES = [
    "cycle",
    "charge_ah",
    "discharge_ah",
    "v_max",
    "v_min",
    "duration_s",
    "temperature",
    "test_current",
    "soh",
    "capacity_change"
]


def preprocess_data():

    df = pd.read_csv(DATA_PATH)

    print("Original dataset shape:", df.shape)

    # Remove columns that are not required
    df = df.drop(
        columns=[
            "charge_ah_reported",
            "discharge_ah_reported",
            "coulombic_efficiency"
        ]
    )

    # Remove duplicate cell-cycle records
    df = df.drop_duplicates(
        subset=["cell", "cycle"]
    )

    # Remove charge-only records
    df = df[
        ~df["label"].str.contains(
            "no discharge|charge only",
            case=False,
            na=False
        )
    ].copy()

    # Extract test temperature from the label
    df["temperature"] = pd.to_numeric(
        df["label"].str.extract(
            r"(-?\d+(?:\.\d+)?)\s*C\b"
        )[0],
        errors="coerce"
    )

    # Extract discharge test current
    df["test_current"] = pd.to_numeric(
        df["label"].str.extract(
            r"discharge\s+(\d+(?:\.\d+)?)\s*A",
            flags=2
        )[0],
        errors="coerce"
    )

    # Basic experimental data quality filters
    df = df[
        (df["discharge_ah"] >= 0.5) &
        (df["discharge_ah"] <= 2.5) &
        (df["charge_ah"] > 0) &
        (df["v_max"].between(3.5, 4.5)) &
        (df["v_min"].between(0, 4.5)) &
        (df["v_min"] < df["v_max"]) &
        (df["duration_s"] > 0)
    ].copy()

    df = df.dropna(
        subset=["temperature", "test_current"]
    )

    df = df.sort_values(
        ["cell", "cycle"]
    ).reset_index(drop=True)

    processed_cells = []

    for cell_id, group in df.groupby("cell"):

        group = group.copy()

        # Require enough observations
        if len(group) < 10:
            continue

        # Reference capacity from the first five
        # retained observations
        reference_capacity = (
            group["discharge_ah"].head(5).median()
        )

        group["reference_capacity"] = reference_capacity

        # Current State of Health
        group["soh"] = (
            group["discharge_ah"] /
            reference_capacity
        ) * 100

        # Change compared with previous observation
        group["capacity_change"] = (
            group["discharge_ah"]
            .diff()
            .fillna(0)
        )

        # Target: health at the next recorded cycle
        group["next_soh"] = group["soh"].shift(-1)

        # Only train on consecutive recorded cycles
        next_cycle = group["cycle"].shift(-1)

        group.loc[
            next_cycle != group["cycle"] + 1,
            "next_soh"
        ] = np.nan

        # Find a sustained threshold crossing:
        # three consecutive retained observations
        # below the end-of-life threshold
        below = group["soh"] <= EOL_THRESHOLD

        sustained = (
            below &
            below.shift(-1, fill_value=False) &
            below.shift(-2, fill_value=False) &
            (group["cycle"].shift(-1) ==
             group["cycle"] + 1) &
            (group["cycle"].shift(-2) ==
             group["cycle"] + 2)
        )

        # Do not label incomplete tests as failures
        group["rul"] = np.nan

        if sustained.any():

            eol_cycle = group.loc[
                sustained, "cycle"
            ].iloc[0]

            group["rul"] = (
                eol_cycle - group["cycle"]
            ).clip(lower=0)

        # Reference requires five observations,
        # so exclude the first four from ML use
        group = group.iloc[4:].copy()

        processed_cells.append(group)

    if not processed_cells:
        raise ValueError("No usable battery data found.")

    final_df = pd.concat(
        processed_cells,
        ignore_index=True
    )

    final_df.to_csv(OUTPUT_PATH, index=False)

    print("\nPreprocessing completed successfully!")
    print("Processed shape:", final_df.shape)
    print("Usable cells:", final_df["cell"].nunique())

    print(
        "Cells with RUL targets:",
        final_df.dropna(subset=["rul"])["cell"].nunique()
    )

    print("Saved to:", OUTPUT_PATH)

    return final_df


if __name__ == "__main__":
    preprocess_data()