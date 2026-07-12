"""Explain the final models and summarize descriptive subgroup performance."""

from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.metrics import confusion_matrix, precision_score, recall_score, roc_auc_score

from train_models import CATEGORICAL_FEATURES, DATA_PATH, FEATURES, SPLIT_PATH, TARGET


PROJECT_DIR = Path(__file__).resolve().parents[1]
MODEL_DIR = PROJECT_DIR / "models"
FIGURE_DIR = PROJECT_DIR / "outputs" / "figures"
TABLE_DIR = PROJECT_DIR / "outputs" / "tables"


def broad_race(value: str) -> str:
    value = str(value).upper()
    if value.startswith("WHITE"):
        return "White"
    if value.startswith("BLACK"):
        return "Black"
    if value.startswith("ASIAN"):
        return "Asian"
    if "HISPANIC" in value or "LATINO" in value:
        return "Hispanic/Latino"
    if value in {"UNKNOWN", "UNABLE TO OBTAIN", "PATIENT DECLINED TO ANSWER"}:
        return "Unknown/not recorded"
    return "Other recorded group"


def subgroup_row(group_type: str, group: str, y: pd.Series, probability: np.ndarray,
                 threshold: float) -> dict:
    prediction = (probability >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, prediction, labels=[0, 1]).ravel()
    return {
        "subgroup_type": group_type,
        "subgroup": group,
        "n": len(y),
        "outcome_rate": y.mean(),
        "roc_auc": roc_auc_score(y, probability) if y.nunique() == 2 else np.nan,
        "precision": precision_score(y, prediction, zero_division=0),
        "sensitivity": recall_score(y, prediction, zero_division=0),
        "specificity": tn / (tn + fp) if (tn + fp) else np.nan,
    }


def save_subgroups(test: pd.DataFrame, model, threshold: float) -> None:
    probability = model.predict_proba(test[FEATURES])[:, 1]
    groups = {
        "Gender": test["gender"].map({"F": "Female", "M": "Male"}).fillna("Missing"),
        "Age": pd.cut(test["age"], [17, 44, 64, 74, 89, np.inf],
                      labels=["18-44", "45-64", "65-74", "75-89", "90+"]),
        "Recorded race": test["race"].map(broad_race),
    }
    rows = []
    preferred_order = {
        "Gender": ["Female", "Male", "Missing"],
        "Age": ["18-44", "45-64", "65-74", "75-89", "90+"],
    }
    for group_type, labels in groups.items():
        observed = [str(value) for value in labels.dropna().unique()]
        order = preferred_order.get(group_type, observed)
        for group in order:
            if group not in observed:
                continue
            mask = labels == group
            if mask.sum() >= 500:
                rows.append(subgroup_row(group_type, str(group), test.loc[mask, TARGET],
                                         probability[mask.to_numpy()], threshold))
    table = pd.DataFrame(rows)
    table.to_csv(TABLE_DIR / "subgroup_metrics.csv", index=False)

    plot = table.loc[table["subgroup_type"].isin(["Gender", "Age"])].copy()
    fig, ax = plt.subplots(figsize=(9, 4.8))
    x = np.arange(len(plot))
    ax.plot(x, plot["sensitivity"], marker="o", label="Sensitivity", color="#D9534F")
    ax.plot(x, plot["specificity"], marker="o", label="Specificity", color="#2878B5")
    ax.set_xticks(x, plot["subgroup"], rotation=30, ha="right")
    ax.set_ylim(0, 1)
    ax.set(ylabel="Metric", title="Descriptive test performance by subgroup")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "subgroup_performance.png", dpi=180)
    plt.close(fig)


def save_logistic_coefficients(model) -> None:
    names = model.named_steps["preprocessor"].get_feature_names_out()
    coefficients = model.named_steps["classifier"].coef_[0]
    table = pd.DataFrame({"feature": names, "coefficient": coefficients})
    table["absolute_coefficient"] = table["coefficient"].abs()
    table = table.sort_values("absolute_coefficient", ascending=False)
    table.to_csv(TABLE_DIR / "logistic_coefficients.csv", index=False)

    top = table.head(15).sort_values("coefficient")
    colors = np.where(top["coefficient"] >= 0, "#D9534F", "#2878B5")
    fig, ax = plt.subplots(figsize=(8.5, 6))
    ax.barh(top["feature"].str.replace("categorical__", "", regex=False)
            .str.replace("numeric__", "", regex=False), top["coefficient"], color=colors)
    ax.axvline(0, color="#555555", linewidth=1)
    ax.set(xlabel="Log-odds coefficient", ylabel="",
           title="Largest logistic regression coefficients")
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "logistic_coefficients.png", dpi=180)
    plt.close(fig)


def save_shap(test: pd.DataFrame, model) -> None:
    sample = test.sample(n=min(2_000, len(test)), random_state=42)
    preprocessor = model.named_steps["preprocessor"]
    classifier = model.named_steps["classifier"]
    transformed = preprocessor.transform(sample[FEATURES])
    names = preprocessor.get_feature_names_out()

    explainer = shap.TreeExplainer(classifier)
    values = explainer.shap_values(transformed)
    if isinstance(values, list):
        values = values[-1]
    importance = pd.DataFrame(
        {"feature": names, "mean_abs_shap": np.abs(values).mean(axis=0)}
    ).sort_values("mean_abs_shap", ascending=False)
    importance.to_csv(TABLE_DIR / "shap_importance.csv", index=False)

    top = importance.head(15).sort_values("mean_abs_shap")
    fig, ax = plt.subplots(figsize=(8.2, 6))
    ax.barh(top["feature"], top["mean_abs_shap"], color="#4C956C")
    ax.set(xlabel="Mean absolute SHAP value", ylabel="",
           title="Global gradient boosting feature importance")
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "shap_global_importance.png", dpi=180)
    plt.close(fig)

    shap.summary_plot(values, transformed, feature_names=names, max_display=15,
                      show=False, plot_size=(9, 6))
    plt.title("SHAP summary: direction and magnitude")
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "shap_beeswarm.png", dpi=180, bbox_inches="tight")
    plt.close()


def main() -> None:
    df = pd.read_parquet(DATA_PATH).merge(
        pd.read_parquet(SPLIT_PATH), on=["subject_id", "hadm_id"], how="inner"
    )
    test = df.loc[df["split"] == "test"].copy()
    metrics = pd.read_csv(TABLE_DIR / "model_metrics.csv")
    threshold = float(metrics.loc[
        (metrics["model"] == "Gradient Boosting") & (metrics["split"] == "test"),
        "threshold",
    ].iloc[0])
    boosting = joblib.load(MODEL_DIR / "gradient_boosting.joblib")
    logistic = joblib.load(MODEL_DIR / "logistic.joblib")
    save_logistic_coefficients(logistic)
    save_subgroups(test, boosting, threshold)
    save_shap(test, boosting)
    print(pd.read_csv(TABLE_DIR / "shap_importance.csv").head(15).to_string(index=False))
    print(pd.read_csv(TABLE_DIR / "subgroup_metrics.csv").to_string(index=False))


if __name__ == "__main__":
    main()
