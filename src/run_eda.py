"""Create patient-grouped splits and aggregate exploratory outputs."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.model_selection import StratifiedGroupKFold


PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_DIR / "data" / "derived" / "modeling_cohort.parquet"
SPLIT_PATH = PROJECT_DIR / "data" / "derived" / "split_assignments.parquet"
FIGURE_DIR = PROJECT_DIR / "outputs" / "figures"
TABLE_DIR = PROJECT_DIR / "outputs" / "tables"

LABS = [
    "bicarbonate",
    "calcium",
    "chloride",
    "creatinine",
    "glucose",
    "hemoglobin",
    "platelets",
    "potassium",
    "sodium",
    "bun",
    "wbc",
]


def make_grouped_split(df: pd.DataFrame) -> pd.Series:
    """Return deterministic 60/20/20 assignments with patient isolation."""
    y = df["nonhome_discharge"]
    groups = df["subject_id"]

    outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    train_val_idx, test_idx = next(outer.split(df, y, groups))

    train_val = df.iloc[train_val_idx]
    inner = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=43)
    train_rel, val_rel = next(
        inner.split(
            train_val,
            train_val["nonhome_discharge"],
            train_val["subject_id"],
        )
    )

    split = pd.Series(index=df.index, dtype="string")
    split.iloc[test_idx] = "test"
    split.iloc[train_val_idx[train_rel]] = "train"
    split.iloc[train_val_idx[val_rel]] = "validation"
    if split.isna().any():
        raise RuntimeError("At least one hospitalization was not assigned a split.")
    return split


def verify_patient_isolation(df: pd.DataFrame) -> None:
    per_patient = df.groupby("subject_id")["split"].nunique()
    if per_patient.max() != 1:
        raise RuntimeError("A patient appears in more than one data split.")


def save_summary_tables(df: pd.DataFrame) -> None:
    split_summary = (
        df.groupby("split", observed=True)
        .agg(
            hospitalizations=("hadm_id", "size"),
            patients=("subject_id", "nunique"),
            nonhome_cases=("nonhome_discharge", "sum"),
            nonhome_rate=("nonhome_discharge", "mean"),
        )
        .reset_index()
    )
    split_summary["nonhome_rate"] *= 100
    split_summary.to_csv(TABLE_DIR / "split_summary.csv", index=False)

    cohort_summary = (
        df.groupby("nonhome_discharge")
        .agg(
            hospitalizations=("hadm_id", "size"),
            patients=("subject_id", "nunique"),
            age_mean=("age", "mean"),
            age_median=("age", "median"),
            female_percent=("gender", lambda x: 100 * (x == "F").mean()),
        )
        .rename(index={0: "Home", 1: "Non-home"})
        .reset_index(names="outcome")
    )
    cohort_summary.to_csv(TABLE_DIR / "cohort_summary.csv", index=False)

    feature_columns = [
        "age",
        "gender",
        "race",
        "admission_type",
        "admission_location",
        "insurance",
        "marital_status",
    ] + [f"{lab}_first" for lab in LABS]
    missing = pd.DataFrame(
        {
            "feature": feature_columns,
            "missing_count": [df[c].isna().sum() for c in feature_columns],
            "missing_percent": [100 * df[c].isna().mean() for c in feature_columns],
        }
    ).sort_values("missing_percent", ascending=False)
    missing.to_csv(TABLE_DIR / "missingness_summary.csv", index=False)

    categorical_rows = []
    for column in ["gender", "race", "admission_type", "admission_location"]:
        grouped = (
            df.groupby(column, dropna=False)["nonhome_discharge"]
            .agg(["size", "mean"])
            .reset_index()
        )
        grouped.insert(0, "feature", column)
        grouped = grouped.rename(
            columns={column: "category", "size": "count", "mean": "nonhome_rate"}
        )
        grouped["nonhome_rate"] *= 100
        categorical_rows.append(grouped)
    pd.concat(categorical_rows, ignore_index=True).to_csv(
        TABLE_DIR / "categorical_outcome_rates.csv", index=False
    )


def save_figures(df: pd.DataFrame) -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    colors = ["#2878B5", "#D9534F"]

    outcome_counts = (
        df["nonhome_discharge"].map({0: "Home", 1: "Non-home"}).value_counts()
    )
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    sns.barplot(x=outcome_counts.index, y=outcome_counts.values, hue=outcome_counts.index,
                palette=colors, legend=False, ax=ax)
    ax.set(xlabel="Discharge outcome", ylabel="Hospitalizations", title="Outcome distribution")
    for patch, value in zip(ax.patches, outcome_counts.values):
        ax.text(patch.get_x() + patch.get_width() / 2, value, f"{value:,}",
                ha="center", va="bottom")
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "outcome_distribution.png", dpi=180)
    plt.close(fig)

    plot_df = df[["age", "nonhome_discharge"]].copy()
    plot_df["Outcome"] = plot_df["nonhome_discharge"].map({0: "Home", 1: "Non-home"})
    fig, ax = plt.subplots(figsize=(7.2, 4.5))
    sns.histplot(data=plot_df, x="age", hue="Outcome", bins=36, stat="density",
                 common_norm=False, element="step", fill=False, palette=colors, ax=ax)
    ax.set(xlabel="Age at admission (capped at 90)", ylabel="Density",
           title="Age distribution by outcome")
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "age_by_outcome.png", dpi=180)
    plt.close(fig)

    missing = pd.read_csv(TABLE_DIR / "missingness_summary.csv").head(15)
    fig, ax = plt.subplots(figsize=(8.2, 5.2))
    sns.barplot(data=missing, y="feature", x="missing_percent", color="#4C956C", ax=ax)
    ax.set(xlabel="Missing (%)", ylabel="", title="Missingness in candidate predictors")
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "feature_missingness.png", dpi=180)
    plt.close(fig)

    lab_long = df.sample(n=min(60_000, len(df)), random_state=42).melt(
        id_vars="nonhome_discharge",
        value_vars=["creatinine_first", "hemoglobin_first", "wbc_first", "sodium_first"],
        var_name="Laboratory test",
        value_name="First value",
    ).dropna()
    lab_long["Outcome"] = lab_long["nonhome_discharge"].map({0: "Home", 1: "Non-home"})
    lab_long["Laboratory test"] = lab_long["Laboratory test"].str.replace("_first", "")
    # Plot within the central 98% so rare extreme measurements do not flatten the boxes.
    lab_long["Plot value"] = lab_long.groupby("Laboratory test")["First value"].transform(
        lambda x: x.clip(x.quantile(0.01), x.quantile(0.99))
    )
    grid = sns.catplot(
        data=lab_long,
        x="Outcome",
        y="Plot value",
        hue="Outcome",
        col="Laboratory test",
        kind="box",
        palette=colors,
        legend=False,
        sharey=False,
        height=3.6,
        aspect=0.82,
        fliersize=0,
    )
    grid.set_axis_labels("", "First value (plot-clipped)")
    grid.figure.subplots_adjust(top=0.82)
    grid.figure.suptitle("Selected first laboratory values by outcome")
    grid.figure.savefig(FIGURE_DIR / "selected_labs_by_outcome.png", dpi=180)
    plt.close(grid.figure)


def main() -> None:
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(DATA_PATH)
    df["split"] = make_grouped_split(df)
    verify_patient_isolation(df)
    df[["subject_id", "hadm_id", "split"]].to_parquet(SPLIT_PATH, index=False)
    save_summary_tables(df)
    save_figures(df)

    print(pd.read_csv(TABLE_DIR / "split_summary.csv").to_string(index=False))
    print("Patient overlap check: 0 patients cross splits")


if __name__ == "__main__":
    main()
