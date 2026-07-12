"""Train, select, and evaluate two reproducible discharge models."""

from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, RobustScaler


PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_DIR / "data" / "derived" / "modeling_cohort.parquet"
SPLIT_PATH = PROJECT_DIR / "data" / "derived" / "split_assignments.parquet"
MODEL_DIR = PROJECT_DIR / "models"
FIGURE_DIR = PROJECT_DIR / "outputs" / "figures"
TABLE_DIR = PROJECT_DIR / "outputs" / "tables"

LABS = [
    "bicarbonate", "calcium", "chloride", "creatinine", "glucose",
    "hemoglobin", "platelets", "potassium", "sodium", "bun", "wbc",
]
NUMERIC_FEATURES = ["age"] + [
    f"{lab}_{summary}" for lab in LABS for summary in ("first", "min", "max")
]
CATEGORICAL_FEATURES = [
    "gender", "race", "admission_type", "admission_location", "insurance",
    "marital_status",
]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET = "nonhome_discharge"


def load_data() -> dict[str, tuple[pd.DataFrame, pd.Series]]:
    df = pd.read_parquet(DATA_PATH).merge(
        pd.read_parquet(SPLIT_PATH), on=["subject_id", "hadm_id"], how="inner"
    )
    result = {}
    for split in ("train", "validation", "test"):
        part = df.loc[df["split"] == split]
        result[split] = (part[FEATURES].copy(), part[TARGET].astype(int).copy())
    return result


def make_logistic_pipeline() -> Pipeline:
    numeric = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
            ("scaler", RobustScaler()),
        ]
    )
    categorical = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", min_frequency=100)),
        ]
    )
    preprocessor = ColumnTransformer(
        [("numeric", numeric, NUMERIC_FEATURES),
         ("categorical", categorical, CATEGORICAL_FEATURES)]
    )
    return Pipeline(
        [
            ("preprocessor", preprocessor),
            ("classifier", LogisticRegression(max_iter=1_000, solver="lbfgs",
                                               random_state=42)),
        ]
    )


def make_boosting_pipeline() -> Pipeline:
    numeric = SimpleImputer(strategy="median", add_indicator=True)
    categorical = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("ordinal", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)),
        ]
    )
    preprocessor = ColumnTransformer(
        [("numeric", numeric, NUMERIC_FEATURES),
         ("categorical", categorical, CATEGORICAL_FEATURES)],
        verbose_feature_names_out=False,
    )
    return Pipeline(
        [
            ("preprocessor", preprocessor),
            (
                "classifier",
                HistGradientBoostingClassifier(
                    learning_rate=0.08,
                    max_iter=250,
                    max_leaf_nodes=31,
                    min_samples_leaf=40,
                    l2_regularization=1.0,
                    early_stopping=True,
                    validation_fraction=0.1,
                    n_iter_no_change=20,
                    random_state=42,
                ),
            ),
        ]
    )


def best_f1_threshold(y_true: pd.Series, probability: np.ndarray) -> float:
    precision, recall, thresholds = precision_recall_curve(y_true, probability)
    scores = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-12)
    return float(thresholds[np.nanargmax(scores)])


def metric_row(model: str, split: str, y: pd.Series, probability: np.ndarray,
               threshold: float) -> dict[str, float | str]:
    prediction = (probability >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, prediction, labels=[0, 1]).ravel()
    return {
        "model": model,
        "split": split,
        "threshold": threshold,
        "roc_auc": roc_auc_score(y, probability),
        "pr_auc": average_precision_score(y, probability),
        "brier_score": brier_score_loss(y, probability),
        "accuracy": accuracy_score(y, prediction),
        "precision": precision_score(y, prediction, zero_division=0),
        "recall_sensitivity": recall_score(y, prediction),
        "specificity": tn / (tn + fp),
        "f1": f1_score(y, prediction),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def save_performance_plots(predictions: dict, test_y: pd.Series) -> None:
    colors = {"Logistic Regression": "#2878B5", "Gradient Boosting": "#D9534F"}
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for name, values in predictions.items():
        probability = values["test_probability"]
        fpr, tpr, _ = roc_curve(test_y, probability)
        axes[0].plot(fpr, tpr, color=colors[name],
                     label=f"{name} (AUC {roc_auc_score(test_y, probability):.3f})")
        precision, recall, _ = precision_recall_curve(test_y, probability)
        axes[1].plot(recall, precision, color=colors[name],
                     label=f"{name} (AP {average_precision_score(test_y, probability):.3f})")
        observed, predicted = calibration_curve(test_y, probability, n_bins=10,
                                                strategy="quantile")
        axes[2].plot(predicted, observed, marker="o", color=colors[name], label=name)
    axes[0].plot([0, 1], [0, 1], linestyle="--", color="#777777")
    axes[0].set(xlabel="False positive rate", ylabel="True positive rate", title="ROC curve")
    axes[1].axhline(test_y.mean(), linestyle="--", color="#777777")
    axes[1].set(xlabel="Recall", ylabel="Precision", title="Precision-recall curve")
    axes[2].plot([0, 1], [0, 1], linestyle="--", color="#777777")
    axes[2].set(xlabel="Mean predicted probability", ylabel="Observed frequency",
                title="Calibration")
    for ax in axes:
        ax.legend(fontsize=8)
        ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "model_performance.png", dpi=180)
    plt.close(fig)


def main() -> None:
    MODEL_DIR.mkdir(exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    data = load_data()
    models = {
        "Logistic Regression": make_logistic_pipeline(),
        "Gradient Boosting": make_boosting_pipeline(),
    }
    rows = []
    predictions = {}
    for name, model in models.items():
        print(f"Training {name}...")
        train_x, train_y = data["train"]
        model.fit(train_x, train_y)
        val_probability = model.predict_proba(data["validation"][0])[:, 1]
        threshold = best_f1_threshold(data["validation"][1], val_probability)
        rows.append(metric_row(name, "validation", data["validation"][1],
                               val_probability, threshold))

        # Test evaluation occurs once, after preprocessing, model, and threshold
        # have all been fixed using training and validation data.
        test_probability = model.predict_proba(data["test"][0])[:, 1]
        rows.append(metric_row(name, "test", data["test"][1], test_probability, threshold))
        predictions[name] = {
            "threshold": threshold,
            "test_probability": test_probability,
        }
        joblib.dump(model, MODEL_DIR / ("logistic.joblib" if name.startswith("Logistic")
                                        else "gradient_boosting.joblib"))

    metrics = pd.DataFrame(rows)
    metrics.to_csv(TABLE_DIR / "model_metrics.csv", index=False)
    save_performance_plots(predictions, data["test"][1])
    print(metrics.to_string(index=False))


if __name__ == "__main__":
    main()
